// Qwen4-35B-A3B's routed experts in NVFP4 on the decode route, A16 on the tensor cores
// (ignis_moe_nvfp4_experts_decode_mma) -- OURS (GitHub #849, spec #842).
//
//   records     the host's NVFP4 record (docs/formats/flash-next-layout.md §15.1, as moe_nvfp4_host.h
//               lays it out) held to the bytes the layout pins (crates/artifact/src/flash_next/
//               nvfp4.rs's tests): the swizzled block scales of a 256 x 128 matrix, where its weight
//               divisor and scale sit, and the dequantization of the codes 0xD5 under the block scale
//               0x38 and the weight scale 0.25 (0.75 and -0.75), so the fp64 reference below does not
//               rest on the host header's own reading of the layout.
//   reference   1 to 8 rows against the fp64 product of the records' weights, e2m1 x e4m3 x s_w, the
//               activations A16 and h rounded to BF16 as the arithmetic says. No record's divisor is
//               its scale's reciprocal (each is 7 / s_w), so a kernel that scaled by the divisor would
//               be off by 49 times. Block scales include zeros, E4M3 subnormals and the largest
//               finite; the codes take every value, -0 included.
//   oracle      the same eight rows through #847's reference kernel (ignis_moe_nvfp4_experts_decode,
//               the arithmetic's definition on the CUDA cores, its sums in another order): each row
//               within the reference tolerance below of it.
//   widths      eight rows, the first sharing all of its experts with one row, some with two, none
//               with the others: each row's accumulator at every width 1..8 and every position in
//               its call, with the workspace sized for eight rows and for the call's own width, is
//               bit for bit the eight-row call's. This is what ADR 0056's near-tie rule needs of a
//               verify round.
//   lists       the longest and the shortest list of distinct experts an eight-row call makes: 64,
//               every row its own eight, and eight, every row the same in an order of its own. Each
//               row is within the reference tolerance of fp64, and its bits are those of the row
//               called alone.
//   determinism the same call twice, the records placed in another order (other slot addresses),
//               and the call captured in a CUDA graph and replayed twice: the same bits.
//   chain       GitHub #981: the router's two launches and the experts behind a launch that writes x
//               and has let its dependents start long before it writes: six calls of other rows one
//               after another in a replayed graph, at 1, 3 and 8 rows, each with the bits of the same
//               launches run one at a time. The router reads x, and the experts x and the selection,
//               before the launches ahead are done unless each waits where it must.
//   verify      GitHub #983: the verify route (ignis_moe_nvfp4_experts_verify_mma) at 1 to 64 rows, held
//               to this kernel's bits in launches of 8, row by row: rows that share experts as a
//               round's do, every row the same eight (an expert's rows fill eight items), and every
//               expert selected (the longest list); over a workspace whose prefill regions hold another
//               call's bytes, at the smallest prefill chunk a load takes, twice, and replayed from a
//               graph behind a late x and the router's selection. Its refusals: 0 and 65 rows, an
//               unaligned x, another geometry.
//   refusals    another model's geometry, 0 rows, more rows than the workspace holds, an x that is
//               not 16-byte aligned: -1 with the reason, nothing launched.
//   traps       (argv[1], one process each, as test_moe_slot_trap) trap-tag: a selected expert's
//               slot holds a trellis record's tag; trap-null: its record is NULL. The kernel traps
//               (cudaErrorLaunchFailure) rather than read either as NVFP4 weights.
//
// Tolerance. Every product the kernel forms is exact (e2m1 x e4m3 is a BF16, its product with a
// BF16 activation exact in FP32); it rounds only where it sums, in FP32 over 2048 (gate/up) and 512
// (down) columns, about 2^-24 sqrt(n) ~ 3e-6 relative, and at h's BF16, which the reference rounds
// at the same point. Where the two sums fall on either side of a BF16 rounding boundary, one entry
// of h differs by one BF16 unit (2^-8 relative); at the FP32 sums' error that is about one entry in
// a thousand, a few a row, each moving the row's output by about 2^-8 / sqrt(512) ~ 2e-4 of its
// norm. Asserted per row: relative L2 error <= 1e-3 and max error <= 1e-2 of the row's largest
// output; the measured figures are printed. A wrong block scale, nibble or plane moves a row by
// order one.
//
// ADR 0006 / docs/agents/testing.md: no SKIP_RETURN_CODE; a missing GPU fails. Built for the
// sm_120a set alone, as the kernel is (ctest -LE sm120a-only leaves it out elsewhere).

#include "ignis_moe.h"
#include "moe_experts_common.h"
#include "moe_fixture.h"
#include "moe_nvfp4_host.h"

#include "../src/pdl_launch.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

using namespace moe_test;

namespace {

constexpr double kRelL2 = 1e-3;
constexpr double kRelMax = 1e-2;
constexpr int kNvfp4Records = 8;  // physical records of each projection; expert ids map onto them
constexpr int kRows = IGNIS_MOE_DECODE_MAX_TOKENS;

// One NVFP4 matrix [rows][cols] as its words: codes row-major, two a byte, the even column low;
// block scales in their natural order [rows][cols / 16]; the weight scale and the divisor stored
// beside it. Its record is moe_nvfp4_host.h's layout.
struct Nvfp4Matrix {
  int rows = 0, cols = 0;
  std::vector<uint8_t> codes, scales;
  float scale = 0.0f, divisor = 0.0f;

  // e2m1 x e4m3 of (row, col), without the weight scale.
  float weight(int row, int col) const {
    const uint8_t byte = codes[(static_cast<std::size_t>(row) * cols + col) / 2];
    const uint8_t code = col % 2 == 0 ? byte & 15 : byte >> 4;
    return nvfp4::e2m1_values()[code] * e4m3_to_f32(scales[static_cast<std::size_t>(row) * (cols / 16) + col / 16]);
  }

  std::vector<uint8_t> bytes() const {
    const nvfp4::Shape s{rows, cols};
    std::vector<uint8_t> b(s.bytes(), 0);
    std::memcpy(b.data(), codes.data(), codes.size());
    for (int r = 0; r < rows; ++r) {
      for (int g = 0; g < cols / 16; ++g) {
        b[s.scales() + s.scale_byte(r, g)] = scales[static_cast<std::size_t>(r) * (cols / 16) + g];
      }
    }
    std::memcpy(b.data() + s.divisor(), &divisor, 4);
    std::memcpy(b.data() + s.weight_scale(), &scale, 4);
    return b;
  }
};

// The layout's pinned bytes (nvfp4.rs: a_record_is_the_27b_encoders_payload_then_its_scale and
// an_element_dequantizes_as_the_checkpoints_tool_does).
void layout_arm() {
  Nvfp4Matrix m;
  m.rows = 256;
  m.cols = 128;
  for (int r = 0; r < 256; ++r) {
    for (int c = 0; c < 64; ++c) m.codes.push_back(static_cast<uint8_t>((r * 31 + c * 7) % 256));
  }
  for (int r = 0; r < 256; ++r) {
    for (int g = 0; g < 8; ++g) m.scales.push_back(static_cast<uint8_t>((r + g * 5) % 127));
  }
  m.scale = 1.25f;
  m.divisor = 0.75f;
  const std::vector<uint8_t> record = m.bytes();
  check(record.size() == 18688, "a 256 x 128 record is 18,688 bytes, got " + std::to_string(record.size()));
  const uint8_t tile[8] = {0, 5, 10, 15, 32, 37, 42, 47};
  check(std::memcmp(record.data() + 16384, tile, 8) == 0, "the first scale tile holds row 0's groups 0..3, then row 32's");
  float divisor = 0.0f, scale = 0.0f;
  std::memcpy(&divisor, record.data() + 18432, 4);
  std::memcpy(&scale, record.data() + 18436, 4);
  check(divisor == 0.75f && scale == 1.25f, "the divisor at 18,432 and the weight scale at 18,436");
  check(std::all_of(record.begin() + 18440, record.end(), [](uint8_t b) { return b == 0; }), "zeros to 256");

  Nvfp4Matrix d;
  d.rows = 128;
  d.cols = 64;
  d.codes.assign(4096, 0xD5);
  d.scales.assign(512, 0x38);
  d.scale = 0.25f;
  check(d.weight(0, 0) * d.scale == 0.75f && d.weight(0, 1) * d.scale == -0.75f,
        "0xD5 under the block scale 0x38 and the weight scale 0.25 is 0.75, then -0.75");
  std::printf("  layout: the record's scale tile, divisor, scale and padding, and the pinned dequantization\n");
}

// A record of `rows` x `cols` from the counter hash: every code byte; block scales mostly across the
// upper E4M3 range, with zeros, subnormals and 448 among them; s_w as amax / 2688 of a matrix whose
// largest weight is about `amax`; the divisor 7 / s_w, which is no reciprocal of it.
Nvfp4Matrix make_matrix(uint32_t stream, int rows, int cols, float amax) {
  Nvfp4Matrix m;
  m.rows = rows;
  m.cols = cols;
  m.codes.resize(static_cast<std::size_t>(rows) * cols / 2);
  for (std::size_t i = 0; i < m.codes.size(); ++i) m.codes[i] = static_cast<uint8_t>(hash_u32(stream, i) >> 24);
  m.scales.resize(static_cast<std::size_t>(rows) * cols / 16);
  for (std::size_t i = 0; i < m.scales.size(); ++i) {
    const uint32_t h = hash_u32(stream + 1, i);
    uint8_t s = static_cast<uint8_t>(0x50 + (h >> 8) % (0x7E - 0x50 + 1));  // 8 .. 448
    if (h % 97 == 0) s = 0x00;
    if (h % 89 == 0) s = static_cast<uint8_t>(1 + (h >> 16) % 7);  // subnormal
    if (h % 83 == 0) s = 0x7E;                                     // 448
    m.scales[i] = s;
  }
  m.scale = amax / 2688.0f;
  m.divisor = 7.0f / m.scale;
  return m;
}

struct Fixture {
  std::vector<Nvfp4Matrix> gu, dn;                // kNvfp4Records each
  std::vector<std::vector<float>> gu_w, dn_w;     // their e2m1 x e4m3, [rows][cols]
  std::unique_ptr<DeviceBytes> buffer;
  DeviceBytes d_slots{static_cast<std::size_t>(kE) * 2 * sizeof(ignis_moe_slot)};

  static int gu_record(int expert) { return expert % kNvfp4Records; }
  static int dn_record(int expert) { return (expert * 3 + 1) % kNvfp4Records; }

  Fixture() {
    for (int r = 0; r < kNvfp4Records; ++r) {
      gu.push_back(make_matrix(7000 + 8 * r, 2 * kI, kH, 0.2f + 0.05f * r));
      dn.push_back(make_matrix(8000 + 8 * r, kH, kI, 0.3f + 0.04f * r));
    }
    for (auto *set : {&gu, &dn}) {
      auto &w = set == &gu ? gu_w : dn_w;
      for (const Nvfp4Matrix &m : *set) {
        std::vector<float> v(static_cast<std::size_t>(m.rows) * m.cols);
        for (int r = 0; r < m.rows; ++r) {
          for (int c = 0; c < m.cols; ++c) v[static_cast<std::size_t>(r) * m.cols + c] = m.weight(r, c);
        }
        w.push_back(std::move(v));
      }
    }
  }

  // Every record in one device buffer in `order` (a permutation of 0..2 kNvfp4Records - 1, gate/up's
  // then down's), each at a multiple of 256 as the residency places them, and every expert's slots
  // pointed at them.
  void place(const std::vector<int> &order) {
    std::vector<std::vector<uint8_t>> blobs;
    for (const Nvfp4Matrix &m : gu) blobs.push_back(m.bytes());
    for (const Nvfp4Matrix &m : dn) blobs.push_back(m.bytes());
    std::size_t total = 0;
    for (const auto &b : blobs) total += b.size();
    buffer = std::make_unique<DeviceBytes>(total);
    std::vector<std::size_t> offset(blobs.size());
    std::size_t at = 0;
    for (int idx : order) {
      offset[idx] = at;
      MOE_CUDA(cudaMemcpy(static_cast<char *>(buffer->p) + at, blobs[idx].data(), blobs[idx].size(), cudaMemcpyHostToDevice));
      at += blobs[idx].size();
    }
    std::vector<ignis_moe_slot> slots(static_cast<std::size_t>(kE) * 2);
    for (int e = 0; e < kE; ++e) {
      slots[e * 2 + IGNIS_MOE_PROJ_GATE_UP] = {static_cast<char *>(buffer->p) + offset[gu_record(e)], IGNIS_MOE_SLOT_NVFP4, 0};
      slots[e * 2 + IGNIS_MOE_PROJ_DOWN] = {static_cast<char *>(buffer->p) + offset[kNvfp4Records + dn_record(e)],
                                            IGNIS_MOE_SLOT_NVFP4, 0};
    }
    upload(d_slots, slots);
  }
};

// One row through one expert in fp64: s_w(down) . bf16(silu(gate) x up), gate and up s_w(gate/up)
// times their rows' products.
std::vector<double> expert_f64(const Fixture &f, int expert, const std::vector<double> &x) {
  const Nvfp4Matrix &gu = f.gu[Fixture::gu_record(expert)];
  const std::vector<float> &wg = f.gu_w[Fixture::gu_record(expert)];
  std::vector<double> y(2 * kI);
  for (int r = 0; r < 2 * kI; ++r) {
    double sum = 0.0;
    const float *row = wg.data() + static_cast<std::size_t>(r) * kH;
    for (int k = 0; k < kH; ++k) sum += static_cast<double>(row[k]) * x[k];
    y[r] = sum * gu.scale;
  }
  std::vector<double> h(kI);
  for (int j = 0; j < kI; ++j) h[j] = bf16_to_f32(f32_to_bf16(static_cast<float>(silu(y[j]) * y[kI + j])));
  const Nvfp4Matrix &dn = f.dn[Fixture::dn_record(expert)];
  const std::vector<float> &wd = f.dn_w[Fixture::dn_record(expert)];
  std::vector<double> out(kH);
  for (int r = 0; r < kH; ++r) {
    double sum = 0.0;
    const float *row = wd.data() + static_cast<std::size_t>(r) * kI;
    for (int k = 0; k < kI; ++k) sum += static_cast<double>(row[k]) * h[k];
    out[r] = sum * dn.scale;
  }
  return out;
}

std::vector<double> routed_f64(const Fixture &f, const int32_t *ids, const float *weights, const std::vector<double> &x) {
  std::vector<double> y(kH, 0.0);
  for (int r = 0; r < kTop; ++r) {
    const std::vector<double> o = expert_f64(f, ids[r], x);
    for (int j = 0; j < kH; ++j) y[j] += static_cast<double>(weights[r]) * o[j];
  }
  return y;
}

// Eight rows: row 0's experts are A; row 1 is A in another order, row 2 shares four of A, row 4 one,
// rows 3 and 5 share all of B and none of A, rows 6 and 7 share three with the row before. Each
// row's weights positive, summing to about one, BF16 values; x's magnitude differs from row to row,
// and row 7 has an outlier entry.
struct Rows {
  std::vector<uint16_t> x;
  std::vector<int32_t> ids;
  std::vector<float> weights;
};

Rows make_rows(uint32_t stream) {
  Rows rows;
  std::vector<int32_t> unused_w_ids;
  std::vector<float> w;
  make_routing(kRows, stream, 3, unused_w_ids, w);
  rows.weights = w;
  std::vector<int32_t> pool;
  for (uint64_t i = 0; pool.size() < 6 * static_cast<std::size_t>(kTop); ++i) {
    const int32_t e = static_cast<int32_t>(hash_u32(stream + 2, i) % kE);
    if (std::find(pool.begin(), pool.end(), e) == pool.end()) pool.push_back(e);
  }
  auto take = [&](int from, int n) { return std::vector<int32_t>(pool.begin() + from, pool.begin() + from + n); };
  const std::vector<int32_t> a = take(0, kTop), b = take(kTop, kTop);
  std::vector<std::vector<int32_t>> sets(kRows);
  sets[0] = a;
  sets[1] = std::vector<int32_t>(a.rbegin(), a.rend());
  sets[2] = take(0, 4);
  for (int32_t e : take(2 * kTop, 4)) sets[2].push_back(e);
  sets[3] = b;
  sets[4] = {a[5]};
  for (int32_t e : take(2 * kTop + 4, 7)) sets[4].push_back(e);
  sets[5] = std::vector<int32_t>(b.begin() + 3, b.end());
  for (int i = 0; i < 3; ++i) sets[5].push_back(b[i]);
  sets[6] = take(3 * kTop + 3, kTop);
  for (int i = 0; i < 3; ++i) sets[6][i] = sets[5][i];
  sets[7] = take(4 * kTop + 3, kTop);
  for (int i = 0; i < 3; ++i) sets[7][kTop - 1 - i] = sets[6][kTop - 1 - i];
  for (int t = 0; t < kRows; ++t) {
    check(static_cast<int>(sets[t].size()) == kTop, "row " + std::to_string(t) + " selects top_k experts");
    for (int r = 0; r < kTop; ++r) rows.ids.push_back(sets[t][r]);
  }
  rows.x.resize(static_cast<std::size_t>(kRows) * kH);
  for (int t = 0; t < kRows; ++t) {
    const float amplitude = std::ldexp(1.0f, t % 4 - 1);
    for (int k = 0; k < kH; ++k) {
      rows.x[static_cast<std::size_t>(t) * kH + k] = f32_to_bf16(hash_uniform(stream + 3, static_cast<uint64_t>(t) * kH + k, amplitude));
    }
  }
  rows.x[static_cast<std::size_t>(7) * kH + 17] = f32_to_bf16(96.0f);
  return rows;
}

struct Buffers {
  DeviceBytes workspace;
  DeviceBytes acc{static_cast<std::size_t>(64) * kH * 8};  // ignis_moe_workspace_init zeroes max(decode, prefill) rows
  DeviceBytes dx{static_cast<std::size_t>(kRows) * kH * 2 + 16};
  DeviceBytes dids{static_cast<std::size_t>(kRows) * kTop * 4};
  DeviceBytes dw{static_cast<std::size_t>(kRows) * kTop * 4};
  ignis_moe_workspace ws{};
  explicit Buffers(uint32_t decode_tokens)
      : workspace(ignis_moe_workspace_bytes(&kGeometry, decode_tokens, 64)),
        ws{workspace.p, decode_tokens, 64, IGNIS_MOE_DECODE_SELECTED, kGeometry} {
    MOE_RC(ignis_moe_workspace_init(&ws, acc.as<int64_t>(), nullptr));
    MOE_CUDA(cudaDeviceSynchronize());
  }
};

// Rows `order` of `rows` as one call, in that order; the accumulator rows it leaves.
std::vector<int64_t> run(Buffers &b, const Fixture &f, const Rows &rows, const std::vector<int> &order) {
  const int n = static_cast<int>(order.size());
  std::vector<uint16_t> x;
  std::vector<int32_t> ids;
  std::vector<float> w;
  for (int t : order) {
    x.insert(x.end(), rows.x.begin() + static_cast<std::ptrdiff_t>(t) * kH, rows.x.begin() + static_cast<std::ptrdiff_t>(t + 1) * kH);
    ids.insert(ids.end(), rows.ids.begin() + t * kTop, rows.ids.begin() + (t + 1) * kTop);
    w.insert(w.end(), rows.weights.begin() + t * kTop, rows.weights.begin() + (t + 1) * kTop);
  }
  upload(b.dx, x);
  upload(b.dids, ids);
  upload(b.dw, w);
  MOE_CUDA(cudaMemset(b.acc.p, 0, static_cast<std::size_t>(kRows) * kH * 8));
  MOE_RC(ignis_moe_nvfp4_experts_decode_mma(b.dx.p, n, b.dids.as<int32_t>(), b.dw.as<float>(), f.d_slots.as<ignis_moe_slot>(),
                                            &b.ws, b.acc.as<int64_t>(), nullptr));
  MOE_CUDA(cudaDeviceSynchronize());
  return download<int64_t>(b.acc.p, static_cast<std::size_t>(n) * kH);
}

void reference_arm(const Fixture &f, const Rows &rows, const std::vector<int64_t> &acc, const char *what) {
  double worst_l2 = 0.0, worst_max = 0.0;
  for (int t = 0; t < kRows; ++t) {
    const std::vector<double> ref = routed_f64(f, &rows.ids[static_cast<std::size_t>(t) * kTop],
                                               &rows.weights[static_cast<std::size_t>(t) * kTop], token_f64(rows.x, t));
    double l2 = 0.0, mx = 0.0;
    rel_errors(fixed_to_f64(acc, t), ref, &l2, &mx);
    worst_l2 = std::max(worst_l2, l2);
    worst_max = std::max(worst_max, mx);
    check(l2 <= kRelL2, std::string(what) + ": row " + std::to_string(t) + " relative L2 error " + std::to_string(l2));
    check(mx <= kRelMax, std::string(what) + ": row " + std::to_string(t) + " relative max error " + std::to_string(mx));
  }
  std::printf("  reference (%s): %d rows against fp64: worst relative L2 %.2e, worst relative max %.2e\n", what, kRows,
              worst_l2, worst_max);
}

// The reference kernel on the same call: each row within the tolerance of it.
void oracle_arm(const Fixture &f, Buffers &b, const std::vector<int64_t> &all) {
  MOE_CUDA(cudaMemset(b.acc.p, 0, static_cast<std::size_t>(kRows) * kH * 8));
  MOE_RC(ignis_moe_nvfp4_experts_decode(b.dx.p, kRows, b.dids.as<int32_t>(), b.dw.as<float>(), f.d_slots.as<ignis_moe_slot>(),
                                        &b.ws, b.acc.as<int64_t>(), nullptr));
  MOE_CUDA(cudaDeviceSynchronize());
  const std::vector<int64_t> reference = download<int64_t>(b.acc.p, static_cast<std::size_t>(kRows) * kH);
  double worst_l2 = 0.0, worst_max = 0.0;
  for (int t = 0; t < kRows; ++t) {
    double l2 = 0.0, mx = 0.0;
    rel_errors(fixed_to_f64(all, t), fixed_to_f64(reference, t), &l2, &mx);
    worst_l2 = std::max(worst_l2, l2);
    worst_max = std::max(worst_max, mx);
    check(l2 <= kRelL2, "oracle: row " + std::to_string(t) + " relative L2 error to the reference kernel " + std::to_string(l2));
    check(mx <= kRelMax, "oracle: row " + std::to_string(t) + " relative max error to the reference kernel " + std::to_string(mx));
  }
  std::printf("  oracle: %d rows against the reference kernel: worst relative L2 %.2e, worst relative max %.2e\n", kRows,
              worst_l2, worst_max);
}

// Every width 1..8 at every start 0..7 (the rows taken cyclically, so each row sits at every
// position), with the workspace for eight rows and for the call's width: each row's accumulator
// is the eight-row call's, bit for bit.
void widths_arm(const Fixture &f, const Rows &rows, Buffers &eight, const std::vector<int64_t> &all) {
  int compared = 0;
  for (int width = 1; width <= kRows; ++width) {
    Buffers own(static_cast<uint32_t>(width));
    for (int start = 0; start < kRows; ++start) {
      std::vector<int> order(width);
      for (int i = 0; i < width; ++i) order[i] = (start + i) % kRows;
      for (Buffers *b : {&eight, &own}) {
        const std::vector<int64_t> got = run(*b, f, rows, order);
        for (int i = 0; i < width; ++i) {
          const int t = order[i];
          const bool same = std::equal(got.begin() + static_cast<std::ptrdiff_t>(i) * kH, got.begin() + static_cast<std::ptrdiff_t>(i + 1) * kH,
                                       all.begin() + static_cast<std::ptrdiff_t>(t) * kH);
          check(same, "row " + std::to_string(t) + " at position " + std::to_string(i) + " of a width-" + std::to_string(width) +
                          " call (workspace for " + std::to_string(b->ws.decode_tokens) + ") is the eight-row call's bits");
          ++compared;
        }
      }
    }
  }
  std::printf("  widths: %d rows at widths 1..8, every position, two workspace sizes: bit for bit the eight-row call\n", compared);
}

// Eight rows that select 64 distinct experts, and eight rows that select the same eight, row t's in
// the order rotated by t.
void lists_arm(const Fixture &f, Buffers &b, const Rows &rows) {
  static_assert(kRows * kTop <= kE, "eight rows can select distinct experts");
  std::vector<int> order(kRows);
  std::iota(order.begin(), order.end(), 0);
  for (bool distinct : {true, false}) {
    const char *what = distinct ? "64 distinct experts" : "the same eight experts";
    Rows listed = rows;
    for (int t = 0; t < kRows; ++t) {
      for (int k = 0; k < kTop; ++k) {
        // 37 is prime to the model's 256 experts, so distinct places are distinct experts.
        listed.ids[static_cast<std::size_t>(t) * kTop + k] = (distinct ? t * kTop + k : (t + k) % kTop) * 37 % kE;
      }
    }
    const std::vector<int64_t> all = run(b, f, listed, order);
    reference_arm(f, listed, all, what);
    for (int t = 0; t < kRows; ++t) {
      const std::vector<int64_t> alone = run(b, f, listed, {t});
      check(std::equal(alone.begin(), alone.end(), all.begin() + static_cast<std::ptrdiff_t>(t) * kH),
            std::string(what) + ": row " + std::to_string(t) + " has the bits of the row called alone");
    }
  }
  std::printf("  lists: 64 distinct experts and the same eight: each row bit for bit the row called alone\n");
}

void determinism_arm(Fixture &f, const Rows &rows, Buffers &b, const std::vector<int64_t> &all) {
  std::vector<int> order(kRows);
  std::iota(order.begin(), order.end(), 0);
  check(run(b, f, rows, order) == all, "a second run agrees bit for bit");
  std::vector<int> reverse(2 * kNvfp4Records);
  std::iota(reverse.rbegin(), reverse.rend(), 0);
  f.place(reverse);
  check(run(b, f, rows, order) == all, "records in other slots agree bit for bit");
  cudaStream_t stream;
  MOE_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  MOE_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  MOE_CUDA(cudaMemsetAsync(b.acc.p, 0, static_cast<std::size_t>(kRows) * kH * 8, stream));
  MOE_RC(ignis_moe_nvfp4_experts_decode_mma(b.dx.p, kRows, b.dids.as<int32_t>(), b.dw.as<float>(), f.d_slots.as<ignis_moe_slot>(),
                                            &b.ws, b.acc.as<int64_t>(), stream));
  MOE_CUDA(cudaStreamEndCapture(stream, &graph));
  MOE_CUDA(cudaGraphInstantiate(&exec, graph, 0));
  for (int replay = 0; replay < 2; ++replay) {
    MOE_CUDA(cudaGraphLaunch(exec, stream));
    MOE_CUDA(cudaStreamSynchronize(stream));
    check(download<int64_t>(b.acc.p, static_cast<std::size_t>(kRows) * kH) == all,
          "graph replay " + std::to_string(replay + 1) + " agrees bit for bit");
  }
  MOE_CUDA(cudaGraphExecDestroy(exec));
  MOE_CUDA(cudaGraphDestroy(graph));
  MOE_CUDA(cudaStreamDestroy(stream));
  std::vector<int> identity(2 * kNvfp4Records);
  std::iota(identity.begin(), identity.end(), 0);
  f.place(identity);
  std::printf("  determinism: rerun, other slots and two graph replays compared bit for bit\n");
}

// Writes a call's x late: its dependents may start at once, and it waits 20 us before it writes.
__global__ void late_x_kernel(const uint4 *src, uint4 *dst, int n) {
  ignis::pdl::launch_dependents();
  for (int i = 0; i < 20; ++i) __nanosleep(1000);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = src[i];
}

void chain_arm(const Fixture &f, Buffers &b) {
  constexpr int kCalls = 6;
  std::vector<uint16_t> router(static_cast<std::size_t>(kE) * kH);
  for (std::size_t i = 0; i < router.size(); ++i) router[i] = f32_to_bf16(hash_uniform(5200, i, 0.05f));
  DeviceBytes drouter(router.size() * 2);
  upload(drouter, router);
  cudaStream_t stream;
  MOE_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  for (int rows : {1, 3, kRows}) {
    const std::size_t entries = static_cast<std::size_t>(rows) * kH;
    const std::vector<uint16_t> xs = make_tokens(kCalls * rows, 5300 + static_cast<uint32_t>(rows), 2.0f);
    DeviceBytes dxs(xs.size() * 2), logits(static_cast<std::size_t>(rows) * kE * 4), out(kCalls * entries * 8);
    upload(dxs, xs);
    // An upload may return before its last bytes are on the device, and a non-blocking stream waits for none.
    MOE_CUDA(cudaDeviceSynchronize());
    const auto chain = [&](bool alone) {
      const auto step = [&] {
        if (alone) MOE_CUDA(cudaStreamSynchronize(stream));
      };
      for (int c = 0; c < kCalls; ++c) {
        MOE_CUDA(cudaMemsetAsync(b.acc.p, 0, entries * 8, stream));
        step();
        late_x_kernel<<<32, 128, 0, stream>>>(dxs.as<uint4>() + c * entries / 8, b.dx.as<uint4>(), static_cast<int>(entries / 8));
        step();
        MOE_RC(ignis_moe_router(&kGeometry, b.dx.p, rows, drouter.p, b.dids.as<int32_t>(), b.dw.as<float>(),
                                logits.as<float>(), stream));
        step();
        MOE_RC(ignis_moe_nvfp4_experts_decode_mma(b.dx.p, rows, b.dids.as<int32_t>(), b.dw.as<float>(),
                                                  f.d_slots.as<ignis_moe_slot>(), &b.ws, b.acc.as<int64_t>(), stream));
        step();
        MOE_CUDA(cudaMemcpyAsync(out.as<int64_t>() + c * entries, b.acc.p, entries * 8, cudaMemcpyDeviceToDevice, stream));
        step();
      }
    };
    chain(true);
    MOE_CUDA(cudaStreamSynchronize(stream));
    const std::vector<int64_t> alone = download<int64_t>(out.p, kCalls * entries);
    for (int c = 1; c < kCalls; ++c) {
      check(!std::equal(alone.begin() + c * entries, alone.begin() + (c + 1) * entries, alone.begin() + (c - 1) * entries),
            "call " + std::to_string(c) + " differs from the one before it, so a stale read would show");
    }
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    MOE_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    chain(false);
    MOE_CUDA(cudaStreamEndCapture(stream, &graph));
    MOE_CUDA(cudaGraphInstantiate(&exec, graph, 0));
    for (int replay = 0; replay < 3; ++replay) {
      MOE_CUDA(cudaMemsetAsync(out.p, 0, kCalls * entries * 8, stream));
      MOE_CUDA(cudaGraphLaunch(exec, stream));
      MOE_CUDA(cudaStreamSynchronize(stream));
      check(download<int64_t>(out.p, kCalls * entries) == alone,
            "replay " + std::to_string(replay + 1) + " of six calls of " + std::to_string(rows) +
                " rows behind a late x has the bits of its launches one at a time");
    }
    MOE_CUDA(cudaGraphExecDestroy(exec));
    MOE_CUDA(cudaGraphDestroy(graph));
  }
  MOE_CUDA(cudaStreamDestroy(stream));
  std::printf("  chain: x written late, the router and the experts behind it: bit for bit the launches one at a time\n");
}

// The verify route's calls: 64 rows of make_rows' sharing, eight at a time, two of the eight sets on one
// stream so that rows far apart share every expert; `kind` 1, every row the same eight experts in an
// order of its own; 2, the rows' selections over all the experts.
Rows verify_rows(int kind) {
  Rows all;
  for (int set = 0; set < IGNIS_MOE_NVFP4_VERIFY_MAX_TOKENS / kRows; ++set) {
    const Rows r = make_rows(6100 + 10 * static_cast<uint32_t>(set == 5 ? 0 : set));
    all.x.insert(all.x.end(), r.x.begin(), r.x.end());
    all.ids.insert(all.ids.end(), r.ids.begin(), r.ids.end());
    all.weights.insert(all.weights.end(), r.weights.begin(), r.weights.end());
  }
  // The shared set's x is its own: the same experts, other activations.
  for (std::size_t i = 0; i < static_cast<std::size_t>(kRows) * kH; ++i) {
    all.x[static_cast<std::size_t>(5) * kRows * kH + i] = f32_to_bf16(hash_uniform(6190, i, 1.5f));
  }
  if (kind != 0) {
    for (std::size_t i = 0; i < all.ids.size(); ++i) {
      const int t = static_cast<int>(i) / kTop, k = static_cast<int>(i) % kTop;
      all.ids[i] = (kind == 1 ? (t + k) % kTop : static_cast<int>(i)) * 37 % kE;
    }
  }
  return all;
}

void verify_arm(const Fixture &f) {
  constexpr int kMost = IGNIS_MOE_NVFP4_VERIFY_MAX_TOKENS;
  constexpr uint32_t kPrefill = 128;  // the smallest chunk a load takes
  DeviceBytes workspace(ignis_moe_workspace_bytes(&kGeometry, kRows, kPrefill));
  DeviceBytes acc(static_cast<std::size_t>(kPrefill) * kH * 8), dx(static_cast<std::size_t>(kMost) * kH * 2 + 16);
  DeviceBytes dids(static_cast<std::size_t>(kMost) * kTop * 4), dw(static_cast<std::size_t>(kMost) * kTop * 4);
  const ignis_moe_workspace ws{workspace.p, kRows, kPrefill, IGNIS_MOE_DECODE_SELECTED, kGeometry};
  MOE_RC(ignis_moe_workspace_init(&ws, acc.as<int64_t>(), nullptr));
  MOE_CUDA(cudaDeviceSynchronize());
  // The workspace's prefill regions are its last bytes; a one-row workspace's decode regions come with them.
  const std::size_t decode_bytes =
      ignis_moe_workspace_bytes(&kGeometry, kRows, kPrefill) - ignis_moe_workspace_bytes(&kGeometry, 1, kPrefill);
  const auto zero = [&](cudaStream_t s) { MOE_CUDA(cudaMemsetAsync(acc.p, 0, static_cast<std::size_t>(kMost) * kH * 8, s)); };
  const auto verify = [&](int rows, cudaStream_t s) {
    MOE_RC(ignis_moe_nvfp4_experts_verify_mma(dx.p, rows, dids.as<int32_t>(), dw.as<float>(), f.d_slots.as<ignis_moe_slot>(),
                                              &ws, acc.as<int64_t>(), s));
  };
  int compared = 0;
  for (int kind = 0; kind < 3; ++kind) {
    const char *what = kind == 0 ? "shared experts" : kind == 1 ? "the same eight experts" : "every expert";
    const Rows rows = verify_rows(kind);
    upload(dx, rows.x);
    upload(dids, rows.ids);
    upload(dw, rows.weights);
    zero(nullptr);
    for (int t = 0; t < kMost; t += kRows) {
      MOE_RC(ignis_moe_nvfp4_experts_decode_mma(dx.as<uint16_t>() + static_cast<std::size_t>(t) * kH, kRows,
                                                dids.as<int32_t>() + t * kTop, dw.as<float>() + t * kTop,
                                                f.d_slots.as<ignis_moe_slot>(), &ws,
                                                acc.as<int64_t>() + static_cast<std::size_t>(t) * kH, nullptr));
    }
    MOE_CUDA(cudaDeviceSynchronize());
    const std::vector<int64_t> want = download<int64_t>(acc.p, static_cast<std::size_t>(kMost) * kH);
    for (int n : {1, 8, 9, 15, 16, 17, 24, 32, 47, 64}) {
      for (int again = 0; again < 2; ++again) {
        // A prompt chunk's bytes, whatever they are: the route reads none it did not write.
        MOE_CUDA(cudaMemset(static_cast<char *>(workspace.p) + decode_bytes, 0xA5, workspace.bytes - decode_bytes));
        zero(nullptr);
        verify(n, nullptr);
        MOE_CUDA(cudaDeviceSynchronize());
        const std::vector<int64_t> got = download<int64_t>(acc.p, static_cast<std::size_t>(kMost) * kH);
        const auto end = static_cast<std::ptrdiff_t>(n) * kH;
        check(std::equal(got.begin(), got.begin() + end, want.begin()),
              std::string("verify: ") + std::to_string(n) + " rows of " + what + ", the bits of launches of 8");
        check(std::all_of(got.begin() + end, got.end(), [](int64_t v) { return v == 0; }),
              std::string("verify: ") + std::to_string(n) + " rows of " + what + " write no row past them");
        compared += n;
      }
    }
  }
  // Six calls of 32 rows in a replayed graph, each behind a late writer of x and the router.
  constexpr int kCalls = 6, kWide = 32;
  constexpr std::size_t kEntries = static_cast<std::size_t>(kWide) * kH;
  std::vector<uint16_t> router(static_cast<std::size_t>(kE) * kH);
  for (std::size_t i = 0; i < router.size(); ++i) router[i] = f32_to_bf16(hash_uniform(5200, i, 0.05f));
  const std::vector<uint16_t> xs = make_tokens(kCalls * kWide, 6300, 2.0f);
  DeviceBytes drouter(router.size() * 2), dxs(xs.size() * 2), logits(static_cast<std::size_t>(kWide) * kE * 4), out(kCalls * kEntries * 8);
  upload(drouter, router);
  upload(dxs, xs);
  MOE_CUDA(cudaDeviceSynchronize());
  cudaStream_t stream;
  MOE_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  const auto chain = [&](bool alone) {
    const auto step = [&] {
      if (alone) MOE_CUDA(cudaStreamSynchronize(stream));
    };
    for (int c = 0; c < kCalls; ++c) {
      zero(stream);
      step();
      late_x_kernel<<<32, 128, 0, stream>>>(dxs.as<uint4>() + c * kEntries / 8, dx.as<uint4>(), static_cast<int>(kEntries / 8));
      step();
      MOE_RC(ignis_moe_router(&kGeometry, dx.p, kWide, drouter.p, dids.as<int32_t>(), dw.as<float>(), logits.as<float>(), stream));
      step();
      if (alone) {
        for (int t = 0; t < kWide; t += kRows) {
          MOE_RC(ignis_moe_nvfp4_experts_decode_mma(dx.as<uint16_t>() + static_cast<std::size_t>(t) * kH, kRows,
                                                    dids.as<int32_t>() + t * kTop, dw.as<float>() + t * kTop,
                                                    f.d_slots.as<ignis_moe_slot>(), &ws,
                                                    acc.as<int64_t>() + static_cast<std::size_t>(t) * kH, stream));
          step();
        }
      } else {
        verify(kWide, stream);
      }
      MOE_CUDA(cudaMemcpyAsync(out.as<int64_t>() + c * kEntries, acc.p, kEntries * 8, cudaMemcpyDeviceToDevice, stream));
      step();
    }
  };
  chain(true);
  MOE_CUDA(cudaStreamSynchronize(stream));
  const std::vector<int64_t> alone = download<int64_t>(out.p, kCalls * kEntries);
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  MOE_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  chain(false);
  MOE_CUDA(cudaStreamEndCapture(stream, &graph));
  MOE_CUDA(cudaGraphInstantiate(&exec, graph, 0));
  for (int replay = 0; replay < 3; ++replay) {
    MOE_CUDA(cudaMemsetAsync(out.p, 0, kCalls * kEntries * 8, stream));
    MOE_CUDA(cudaGraphLaunch(exec, stream));
    MOE_CUDA(cudaStreamSynchronize(stream));
    check(download<int64_t>(out.p, kCalls * kEntries) == alone,
          "verify: replay " + std::to_string(replay + 1) + " of six calls of 32 rows behind a late x, the bits of launches of 8");
  }
  MOE_CUDA(cudaGraphExecDestroy(exec));
  MOE_CUDA(cudaGraphDestroy(graph));
  MOE_CUDA(cudaStreamDestroy(stream));
  auto refused = [&](const char *what, const void *x, uint32_t tokens, const ignis_moe_workspace &w, const char *reason) {
    const int32_t rc = ignis_moe_nvfp4_experts_verify_mma(x, tokens, dids.as<int32_t>(), dw.as<float>(),
                                                          f.d_slots.as<ignis_moe_slot>(), &w, acc.as<int64_t>(), nullptr);
    const std::string message = ignis_moe_last_error();
    check(rc == -1 && message.find(reason) != std::string::npos,
          std::string("verify: ") + what + " is refused naming \"" + reason + "\", got " + std::to_string(rc) + ": " + message);
  };
  ignis_moe_workspace other = ws;
  other.geometry = IGNIS_MOE_FLASH_NEXT;
  refused("Flash-Next's geometry", dx.p, 16, other, "Qwen4-35B-A3B");
  refused("0 rows", dx.p, 0, ws, "tokens must be 1..64");
  refused("65 rows", dx.p, 65, ws, "tokens must be 1..64");
  refused("an unaligned x", static_cast<const char *>(dx.p) + 2, 16, ws, "16-byte aligned");
  ignis_moe_workspace small = ws;
  small.prefill_tokens = 16;
  refused("a workspace whose prefill regions do not hold the list", dx.p, 16, small, "do not hold the call's list");
  MOE_CUDA(cudaDeviceSynchronize());
  std::printf("  verify: %d rows at 1 to 64 a call and three graph replays, bit for bit the launches of 8; five refusals\n", compared);
}

void refusals_arm(const Fixture &f, Buffers &b) {
  auto refused = [&](const char *what, const void *x, uint32_t tokens, const ignis_moe_workspace &ws, const char *reason) {
    const int32_t rc = ignis_moe_nvfp4_experts_decode_mma(x, tokens, b.dids.as<int32_t>(), b.dw.as<float>(),
                                                          f.d_slots.as<ignis_moe_slot>(), &ws, b.acc.as<int64_t>(), nullptr);
    const std::string message = ignis_moe_last_error();
    check(rc == -1 && message.find(reason) != std::string::npos,
          std::string(what) + " is refused naming \"" + reason + "\", got " + std::to_string(rc) + ": " + message);
  };
  ignis_moe_workspace other = b.ws;
  other.geometry = IGNIS_MOE_FLASH_NEXT;
  refused("Flash-Next's geometry", b.dx.p, 1, other, "Qwen4-35B-A3B");
  refused("0 rows", b.dx.p, 0, b.ws, "tokens must be 1..8");
  refused("9 rows", b.dx.p, 9, b.ws, "tokens must be 1..8");
  refused("an unaligned x", static_cast<const char *>(b.dx.p) + 2, 1, b.ws, "16-byte aligned");
  MOE_CUDA(cudaDeviceSynchronize());
  std::printf("  refusals: another geometry, 0 and 9 rows, an unaligned x\n");
}

// One row whose first expert's gate/up slot is not an NVFP4 record: the kernel must trap.
int trap_mode(const std::string &mode) {
  Fixture f;
  std::vector<int> identity(2 * kNvfp4Records);
  std::iota(identity.begin(), identity.end(), 0);
  f.place(identity);
  Buffers b(1);
  const Rows rows = make_rows(4900);
  std::vector<ignis_moe_slot> slots = download<ignis_moe_slot>(f.d_slots.p, static_cast<std::size_t>(kE) * 2);
  ignis_moe_slot &victim = slots[rows.ids[0] * 2 + IGNIS_MOE_PROJ_GATE_UP];
  if (mode == "trap-tag") {
    victim.k2 = 4;  // a trellis K
  } else {
    victim.record = nullptr;
  }
  upload(f.d_slots, slots);
  upload(b.dx, std::vector<uint16_t>(rows.x.begin(), rows.x.begin() + kH));
  upload(b.dids, std::vector<int32_t>(rows.ids.begin(), rows.ids.begin() + kTop));
  upload(b.dw, std::vector<float>(rows.weights.begin(), rows.weights.begin() + kTop));
  const int32_t rc = ignis_moe_nvfp4_experts_decode_mma(b.dx.p, 1, b.dids.as<int32_t>(), b.dw.as<float>(),
                                                        f.d_slots.as<ignis_moe_slot>(), &b.ws, b.acc.as<int64_t>(), nullptr);
  const cudaError_t err = cudaDeviceSynchronize();
  const std::string op_error = rc != 0 ? ignis_moe_last_error() : "";
  std::fprintf(stderr, "trap (%s): launch rc %d%s%s, synchronize: %s (%d)\n", mode.c_str(), rc, op_error.empty() ? "" : ": ",
               op_error.c_str(), cudaGetErrorString(err), static_cast<int>(err));
  // As test_moe_slot_trap: the op's own launch check may report the trap first (GitHub #424).
  const std::string launch_failure = std::string("launch failed: ") + cudaGetErrorString(cudaErrorLaunchFailure);
  const bool trap_at_launch = rc != 0 && op_error.find(launch_failure) != std::string::npos;
  if ((rc != 0 && !trap_at_launch) || err != cudaErrorLaunchFailure) {
    std::fprintf(stderr, "test_moe_nvfp4_decode (%s): expected the launch to trap (cudaErrorLaunchFailure)\n", mode.c_str());
    std::fflush(stderr);
    std::_Exit(1);
  }
  std::printf("test_moe_nvfp4_decode (%s): OK, trap seen by %s\n", mode.c_str(),
              trap_at_launch ? "the op's launch check" : "the synchronize");
  std::fflush(stdout);
  std::_Exit(0);
}

}  // namespace

int main(int argc, char **argv) {
  int devices = 0;
  MOE_CUDA(cudaGetDeviceCount(&devices));
  if (argc > 1) {
    const std::string mode = argv[1];
    if (mode != "trap-tag" && mode != "trap-null") {
      std::fprintf(stderr, "test_moe_nvfp4_decode: unknown mode %s (trap-tag, trap-null)\n", mode.c_str());
      return 1;
    }
    return trap_mode(mode);
  }
  std::printf("routed experts in NVFP4, A16 on the decode route, at %d / %d / %d x top-%d\n", kH, kI, kE, kTop);
  layout_arm();
  Fixture f;
  std::vector<int> identity(2 * kNvfp4Records);
  std::iota(identity.begin(), identity.end(), 0);
  f.place(identity);
  Buffers eight(kRows);
  const Rows rows = make_rows(4900);
  std::vector<int> order(kRows);
  std::iota(order.begin(), order.end(), 0);
  const std::vector<int64_t> all = run(eight, f, rows, order);
  reference_arm(f, rows, all, "eight rows");
  oracle_arm(f, eight, all);
  widths_arm(f, rows, eight, all);
  lists_arm(f, eight, rows);
  determinism_arm(f, rows, eight, all);
  chain_arm(f, eight);
  verify_arm(f);
  refusals_arm(f, eight);
  if (g_failed != 0) {
    std::fprintf(stderr, "test_moe_nvfp4_decode: %d failure(s)\n", g_failed);
    return 1;
  }
  std::printf("test_moe_nvfp4_decode: OK\n");
  return 0;
}
