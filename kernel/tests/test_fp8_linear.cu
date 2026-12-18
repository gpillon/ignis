// The FP8 row-scale linear (spec flash-next/04's op, written for spec 02's shared expert) at
// Flash-Next's shapes -- OURS (GitHub #300).
//
//   linear   [640][2560] and [2560][640] (the shared expert's projections) and [48][2560] (the
//            GDN gating rows, narrower than a tile) at 1, 3, 8 tokens (GEMV route) and 9..2048
//            (tensor-core route), fp32 and BF16 outputs, against fp64.
//   swiglu   the shared expert's gate/up pair, silu(g) * u in BF16, against fp64.
//   grouped  (GitHub #306) GDN's four projections in one grouped GEMV launch against one linear
//            each, bit for bit, 1..8 tokens; and its refusals.
//   paired   (GitHub #678) the grouped GEMV's paired form against its one-row form, bit for bit,
//            1..8 tokens, at the 27B's q | k | gate | v and at four other column widths; and its
//            refusal past 6144 columns. GitHub #819: at Flash-Next's and Qwen4-35B-A3B's grouped
//            projections and one-segment widths, which the form's sized kernels take (2, 5 or 8
//            chunks a lane); and ignis_fp8_linear's and ignis_fp8_linear_swiglu's GEMV route, whose
//            paired form, where it takes the columns, is held to the one-row form byte for byte, the
//            paired launches counted, whatever IGNIS_FP8_GEMV_PAIRED (the 27B's switch) says.
//   dependent (GitHub #874) the sized kernels as programmatic dependents: a producer on a created
//            stream lets its dependent launch at entry and writes x some microseconds later, over
//            the poison the stream wrote first; this model's decode GEMVs (the indexer's
//            projection, q|k|v, GDN's four, o_proj, the shared expert's gate|up then down, which
//            reads gate|up's output) read x as the one-row form does, byte for byte, 1..8 tokens,
//            launched as dependents and plainly (ignis_fp8_linear_set_dependent), eagerly and
//            replaying a captured graph, each output read back by a copy launched as the GEMV's
//            own programmatic dependent, which the GEMV releases before it is done (the copy reads
//            after its wait); and a test kernel launched as the producer's dependent
//            that reads x before any wait sees the poison in the graph (the window the arm checks
//            is open; eagerly the card may not open it, which the arm prints). GitHub #956, round 3:
//            the persistent form behind a late producer of x and of its weights (as a six-bit matrix's
//            staging writes them), eager and graph, read back by its dependent, the portable form's bytes.
//            GitHub #956 (the review of spec #954): its call captured twice over other stack bytes, the
//            same graph to prefill_graph.cu's graph_difference (every argument byte the call's); and
//            GDN's qkv|z|a|b, q|k|v and out at 8,192 tokens, 7,000 times behind a copy of x from one of
//            two inputs, every output the portable form's bytes (a warp once gave its stage back under its
//            last read of it: a race, which a run may miss).
//   add      (GitHub #341) the residual add on both routes against BF16(residual + the fp32
//            linear), bit for bit.
//   quantize (GitHub #341) a BF16 weight to the row-scale-v1 payload, every code and scale
//            against the contract; and its refusals.
//   tiled    (GitHub #822) the tensor-core route's tiled form against its portable form, byte for
//            byte, at this model's dense prefill shapes (the GDN, attention, indexer, shared expert
//            and hyper-connection products) and the 27B's, widths 9..4100, every output form, at
//            the route the call picks, at each tile and on the equal-share form (GitHub #956); the
//            tiled launches counted; on a card with no image of the tiled form, the portable form
//            taken and the tiled entries refused. GitHub #956: the shared expert's SwiGLU, as the
//            call picks and on the equal-share form, against its portable form, byte for byte,
//            9..6000 tokens; ignis_fp8_linear_segments (the products of one x in one launch: the
//            GDN's qkv|z|a|b, the attention's q|k|v, a ragged set whose segments end inside a
//            column tile) against the portable form on each weight, byte for byte, one launch where
//            the card holds the form; its refusals. GitHub #956, round 3: the persistent form
//            (ignis_fp8_linear_persistent) on every BF16 call and every set of segments above, byte for
//            byte, one launch; refused on a card with no image of it. GitHub #971: the portable form
//            itself on each of the three tiles and at its plan's pick, against its 128 x 128 tile (the
//            reference of every form above), byte for byte, on any card.
//   verify   (GitHub #983) the verify route (ignis_fp8_linear_verify and its SwiGLU) at 1 to 64 tokens
//            (GitHub #987: within the GEMV's 8 too), at
//            Qwen4-35B-A3B's products of a round: within the bound below of fp64; each token's bits the
//            64-token call's, whatever the call's tokens, the token's place and the segments beside it;
//            no byte written past the call's tokens; behind a late producer of x, eager and graph, read
//            back by its dependent; its refusals. On a card without the route, refused by name.
//   routes   (GitHub #862) IGNIS_SM120A_ROUTES at a prepare: `0` keeps every call on the portable
//            form, as on a card with no image of the tiled form; `1` gives the card its own; any
//            other value refuses the prepare, naming the variable.
//
// Tolerance: E4M3 x BF16 products are exact in fp32, so the error is fp32 accumulation, bounded
// by (cols / 8 + 64) u sum|terms| (fp8_test_common.h), plus the output's own rounding: one fp32
// rounding of the scaled sum, or BF16's half ulp (at most 2^-8 relative). Every output is checked; for
// the widest calls a fixed sample of tokens. Each call also runs twice and must agree bit for
// bit.
//
// ADR 0006 / docs/agents/testing.md: no SKIP_RETURN_CODE; a missing GPU fails.

#include "fp8_test_common.h"
#include "ignis_fp8_linear.h"

#include <string>

// prefill_graph.h's (the leaf's kernel/src/flash_next): the prefill graphs' readiness check, held here to
// the persistent form's captures.
namespace ignis::flash_next {
std::string graph_difference(cudaGraph_t a, cudaGraph_t b);
}
#include "ignis_moe.h"
#include "moe_fixture.h"

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

using namespace moe_test;

namespace {

std::vector<int> sample_tokens(int tokens) {
  std::vector<int> s;
  const int step = tokens > 256 ? tokens / 97 : 1;
  for (int t = 0; t < tokens; t += step) s.push_back(t);
  if (s.back() != tokens - 1) s.push_back(tokens - 1);
  return s;
}

std::vector<double> token_row(const std::vector<uint16_t> &x, int t, int cols) {
  std::vector<double> v(cols);
  for (int c = 0; c < cols; ++c) v[c] = bf16_to_f32(x[static_cast<std::size_t>(t) * cols + c]);
  return v;
}

void linear_arm(int rows, int cols, int tokens, bool f32_out) {
  const Fp8Matrix m = make_fp8(static_cast<uint32_t>(1000 + rows + cols), rows, cols, 0.004f);
  std::vector<uint16_t> x(static_cast<std::size_t>(tokens) * cols);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = f32_to_bf16(hash_uniform(77, i, 2.0f));
  DeviceBytes dw(m.payload.size()), dx(x.size() * 2), dy(static_cast<std::size_t>(tokens) * rows * 4);
  upload(dw, m.payload);
  upload(dx, x);
  MOE_RC(ignis_fp8_linear(dw.p, rows, cols, dx.p, tokens, dy.p, f32_out ? 1 : 0, nullptr));
  MOE_CUDA(cudaDeviceSynchronize());
  const std::size_t n = static_cast<std::size_t>(tokens) * rows;
  std::vector<float> y(n);
  if (f32_out) {
    y = download<float>(dy.p, n);
  } else {
    const auto b = download<uint16_t>(dy.p, n);
    for (std::size_t i = 0; i < n; ++i) y[i] = bf16_to_f32(b[i]);
  }
  const auto first = download<uint8_t>(dy.p, n * (f32_out ? 4 : 2));
  MOE_RC(ignis_fp8_linear(dw.p, rows, cols, dx.p, tokens, dy.p, f32_out ? 1 : 0, nullptr));
  MOE_CUDA(cudaDeviceSynchronize());
  check(download<uint8_t>(dy.p, n * (f32_out ? 4 : 2)) == first, "fp8 linear: a second run agrees bit for bit");

  int bad = 0;
  double worst = 0.0;
  for (int t : sample_tokens(tokens)) {
    const std::vector<double> xr = token_row(x, t, cols);
    for (int r = 0; r < rows; ++r) {
      double ref = 0.0, abs_sum = 0.0;
      fp8_row_f64(m, r, xr.data(), &ref, &abs_sum);
      const double got = y[static_cast<std::size_t>(t) * rows + r];
      const double tol = fp8_sum_bound(cols, abs_sum) + std::fabs(ref) * (f32_out ? 0x1p-24 : 0x1p-8) + 1e-30;
      const double err = std::fabs(got - ref);
      worst = std::max(worst, err / tol);
      if (err > tol) ++bad;
    }
  }
  std::printf("  linear [%5d][%5d] x %4d tokens, %s out: worst error %.2f of bound, %d over\n", rows, cols, tokens,
              f32_out ? "fp32" : "bf16", worst, bad);
  check(bad == 0, "fp8 linear [" + std::to_string(rows) + "][" + std::to_string(cols) + "] x " + std::to_string(tokens) +
                      " within the fp32 accumulation bound of fp64");
}

void swiglu_arm(int tokens) {
  const int rows = kGeometry.intermediate, cols = kGeometry.hidden;
  const Fp8Matrix g = make_fp8(3001, rows, cols, 0.003f), u = make_fp8(3002, rows, cols, 0.003f);
  std::vector<uint16_t> x(static_cast<std::size_t>(tokens) * cols);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = f32_to_bf16(hash_uniform(78, i, 2.0f));
  DeviceBytes dg(g.payload.size()), du(u.payload.size()), dx(x.size() * 2), dh(static_cast<std::size_t>(tokens) * rows * 2);
  upload(dg, g.payload);
  upload(du, u.payload);
  upload(dx, x);
  MOE_RC(ignis_fp8_linear_swiglu(dg.p, du.p, rows, cols, dx.p, tokens, dh.p, nullptr));
  MOE_CUDA(cudaDeviceSynchronize());
  const auto h = download<uint16_t>(dh.p, static_cast<std::size_t>(tokens) * rows);
  MOE_RC(ignis_fp8_linear_swiglu(dg.p, du.p, rows, cols, dx.p, tokens, dh.p, nullptr));
  MOE_CUDA(cudaDeviceSynchronize());
  check(download<uint16_t>(dh.p, h.size()) == h, "fp8 swiglu: a second run agrees bit for bit");
  int bad = 0;
  double worst = 0.0;
  for (int t : sample_tokens(tokens)) {
    const std::vector<double> xr = token_row(x, t, cols);
    for (int r = 0; r < rows; ++r) {
      double gv, ga, uv, ua;
      fp8_row_f64(g, r, xr.data(), &gv, &ga);
      fp8_row_f64(u, r, xr.data(), &uv, &ua);
      const double ref = silu(gv) * uv;
      // Propagated accumulation error (silu' <= 1.1), the fp32 epilogue, and BF16's half ulp.
      const double tol = 1.1 * std::fabs(uv) * fp8_sum_bound(cols, ga) + std::fabs(silu(gv)) * fp8_sum_bound(cols, ua) +
                         std::fabs(ref) * (0x1p-8 + 0x1p-20) + 1e-30;
      const double err = std::fabs(bf16_to_f32(h[static_cast<std::size_t>(t) * rows + r]) - ref);
      worst = std::max(worst, err / tol);
      if (err > tol) ++bad;
    }
  }
  std::printf("  swiglu [%d][%d] x %4d tokens: worst error %.2f of bound, %d over\n", rows, cols, tokens, worst, bad);
  check(bad == 0, "fp8 swiglu x " + std::to_string(tokens) + " within bound of fp64");
}

// GitHub #306: the grouped GEMV (ignis_fp8_linear_grouped) against one ignis_fp8_linear call per
// segment, bit for bit -- GDN's four projections of one input at Flash-Next's shapes, every
// output poisoned first -- and what it refuses.
void grouped_arm(int tokens, bool f32_out) {
  const int cols = kGeometry.hidden;
  const int shapes[4] = {10240, 6144, 48, 48};
  const std::size_t out_bytes = f32_out ? 4 : 2;
  std::vector<uint16_t> x(static_cast<std::size_t>(tokens) * cols);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = f32_to_bf16(hash_uniform(79, i, 2.0f));
  DeviceBytes dx(x.size() * 2);
  upload(dx, x);
  std::vector<std::unique_ptr<DeviceBytes>> w, y_one, y_grouped;
  ignis_fp8_segment segments[4];
  for (int i = 0; i < 4; ++i) {
    const Fp8Matrix m = make_fp8(static_cast<uint32_t>(4000 + i), shapes[i], cols, 0.004f);
    w.push_back(std::make_unique<DeviceBytes>(m.payload.size()));
    upload(*w.back(), m.payload);
    for (auto *ys : {&y_one, &y_grouped}) {
      ys->push_back(std::make_unique<DeviceBytes>(static_cast<std::size_t>(tokens) * shapes[i] * out_bytes));
      MOE_CUDA(cudaMemset(ys->back()->p, 0xFF, ys->back()->bytes));
    }
    MOE_RC(ignis_fp8_linear(w[i]->p, shapes[i], cols, dx.p, tokens, y_one[i]->p, f32_out ? 1 : 0, nullptr));
    segments[i] = ignis_fp8_segment{w[i]->p, static_cast<uint32_t>(shapes[i]), y_grouped[i]->p};
  }
  MOE_RC(ignis_fp8_linear_grouped(segments, 4, cols, dx.p, tokens, f32_out ? 1 : 0, nullptr));
  MOE_CUDA(cudaDeviceSynchronize());
  bool same = true;
  for (int i = 0; i < 4; ++i) {
    same = same && download<uint8_t>(y_grouped[i]->p, y_grouped[i]->bytes) ==
                       download<uint8_t>(y_one[i]->p, y_one[i]->bytes);
  }
  check(same, "fp8 grouped GEMV x " + std::to_string(tokens) + (f32_out ? " (fp32)" : " (bf16)") +
                  ": every segment is its own linear's, bit for bit");
  if (tokens == 1) {
    check(ignis_fp8_linear_grouped(segments, 4, cols, dx.p, 9, 0, nullptr) != 0, "fp8 grouped GEMV: 9 tokens refused");
    check(ignis_fp8_linear_grouped(segments, 5, cols, dx.p, 1, 0, nullptr) != 0, "fp8 grouped GEMV: 5 segments refused");
    ignis_fp8_segment odd = segments[2];
    odd.rows = 40;
    check(ignis_fp8_linear_grouped(&odd, 1, cols, dx.p, 1, 0, nullptr) != 0,
          "fp8 grouped GEMV: rows off a multiple of 16 refused");
    odd = segments[2];
    odd.weight = static_cast<const char *>(segments[2].weight) + 8;
    check(ignis_fp8_linear_grouped(&odd, 1, cols, dx.p, 1, 0, nullptr) != 0,
          "fp8 grouped GEMV: a weight off 16 bytes refused");
  }
}

// GitHub #678: the grouped GEMV's paired form (ignis_fp8_linear_grouped_paired) against its one-row
// form (ignis_fp8_linear_grouped), bit for bit at 1..8 tokens, every output poisoned first, for
// segments of `rows` over `cols` columns; fp32 outputs at even token counts, BF16 at odd ones.
void paired_arm(const std::vector<int> &rows, int cols, const std::string &what) {
  const int count = static_cast<int>(rows.size());
  std::vector<std::unique_ptr<DeviceBytes>> w;
  for (int i = 0; i < count; ++i) {
    const Fp8Matrix m = make_fp8(static_cast<uint32_t>(5200 + 16 * i + cols), rows[i], cols, 0.004f);
    w.push_back(std::make_unique<DeviceBytes>(m.payload.size()));
    upload(*w.back(), m.payload);
  }
  for (int tokens = 1; tokens <= IGNIS_FP8_GEMV_MAX_TOKENS; ++tokens) {
    const bool f32_out = tokens % 2 == 0;
    std::vector<uint16_t> x(static_cast<std::size_t>(tokens) * cols);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = f32_to_bf16(hash_uniform(84, i, 2.0f));
    DeviceBytes dx(x.size() * 2);
    upload(dx, x);
    std::vector<std::unique_ptr<DeviceBytes>> y_one, y_paired;
    std::vector<ignis_fp8_segment> one(count), paired(count);
    for (int i = 0; i < count; ++i) {
      for (auto *ys : {&y_one, &y_paired}) {
        ys->push_back(std::make_unique<DeviceBytes>(static_cast<std::size_t>(tokens) * rows[i] * (f32_out ? 4 : 2)));
        MOE_CUDA(cudaMemset(ys->back()->p, 0xFF, ys->back()->bytes));
      }
      one[i] = ignis_fp8_segment{w[i]->p, static_cast<uint32_t>(rows[i]), y_one[i]->p};
      paired[i] = ignis_fp8_segment{w[i]->p, static_cast<uint32_t>(rows[i]), y_paired[i]->p};
    }
    MOE_RC(ignis_fp8_linear_grouped(one.data(), count, cols, dx.p, tokens, f32_out ? 1 : 0, nullptr));
    MOE_RC(ignis_fp8_linear_grouped_paired(paired.data(), count, cols, dx.p, tokens, f32_out ? 1 : 0, nullptr));
    MOE_CUDA(cudaDeviceSynchronize());
    bool same = true;
    for (int i = 0; i < count; ++i) {
      same = same && download<uint8_t>(y_paired[i]->p, y_paired[i]->bytes) ==
                         download<uint8_t>(y_one[i]->p, y_one[i]->bytes);
    }
    check(same, "fp8 grouped GEMV paired " + what + " x " + std::to_string(tokens) + (f32_out ? " (fp32)" : " (bf16)") +
                    ": the one-row form's bytes");
  }
  std::printf("  grouped paired %s x 1..8 tokens: compared with the one-row form byte for byte\n", what.c_str());
}

// GitHub #678: what the paired form refuses beyond the grouped call's own limits: past 6144 columns.
void paired_refusal() {
  const Fp8Matrix m = make_fp8(5300, 64, 7168, 0.004f);
  DeviceBytes dw(m.payload.size()), dx(7168 * 2), dy(64 * 2);
  upload(dw, m.payload);
  const ignis_fp8_segment one{dw.p, 64, dy.p};
  check(ignis_fp8_linear_grouped_paired(&one, 1, 7168, dx.p, 1, 0, nullptr) != 0,
        "fp8 grouped GEMV paired: 7168 columns refused");
}

// Sets (or, with null, removes) a variable in the operating system's environment, where the leaf's
// measurement switches are read (process_environment.h).
void set_environment(const char *name, const char *value) {
#ifdef _WIN32
  SetEnvironmentVariableA(name, value);
#else
  if (value != nullptr) {
    setenv(name, value, 1);
  } else {
    unsetenv(name);
  }
#endif
}

// GitHub #819: ignis_fp8_linear (`swiglu` false) or ignis_fp8_linear_swiglu over [rows][cols] at
// 1..8 tokens, the GEMV route's paired form against its one-row form, byte for byte, every output
// poisoned first: the linear's one-row form as ignis_fp8_linear_grouped writes one segment, SwiGLU's
// as ignis_fp8_linear_swiglu_one_row does; fp32 outputs at even token counts for the linear. Each
// call runs with IGNIS_FP8_GEMV_PAIRED unset, `0` and a value it does not know: the 27B's
// projection's switch, which these calls do not read. `paired`: whether the paired form takes these
// columns (one paired launch a call), else no run launches it.
void paired_route_arm(int rows, int cols, bool swiglu, bool paired, const std::string &what) {
  const Fp8Matrix g = make_fp8(static_cast<uint32_t>(6100 + cols), rows, cols, 0.004f);
  const Fp8Matrix u = make_fp8(static_cast<uint32_t>(6200 + cols), rows, cols, 0.004f);
  DeviceBytes dg(g.payload.size()), du(u.payload.size());
  upload(dg, g.payload);
  upload(du, u.payload);
  for (int tokens = 1; tokens <= IGNIS_FP8_GEMV_MAX_TOKENS; ++tokens) {
    const bool f32_out = !swiglu && tokens % 2 == 0;
    std::vector<uint16_t> x(static_cast<std::size_t>(tokens) * cols);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = f32_to_bf16(hash_uniform(86, i, 2.0f));
    DeviceBytes dx(x.size() * 2);
    upload(dx, x);
    const std::size_t bytes = static_cast<std::size_t>(tokens) * rows * (f32_out ? 4 : 2);
    const std::string name = what + " x " + std::to_string(tokens) + (f32_out ? " (fp32)" : " (bf16)");
    DeviceBytes dref(bytes);
    MOE_CUDA(cudaMemset(dref.p, 0xFF, bytes));
    const uint64_t before_ref = ignis_fp8_linear_paired_launches();
    if (swiglu) {
      MOE_RC(ignis_fp8_linear_swiglu_one_row(dg.p, du.p, rows, cols, dx.p, tokens, dref.p, nullptr));
    } else {
      const ignis_fp8_segment one{dg.p, static_cast<uint32_t>(rows), dref.p};
      MOE_RC(ignis_fp8_linear_grouped(&one, 1, cols, dx.p, tokens, f32_out ? 1 : 0, nullptr));
    }
    check(ignis_fp8_linear_paired_launches() == before_ref, name + ": the one-row reference launches no paired kernel");
    MOE_CUDA(cudaDeviceSynchronize());
    const std::vector<uint8_t> reference = download<uint8_t>(dref.p, bytes);
    for (const char *spelling : {static_cast<const char *>(nullptr), "0", "yes"}) {
      set_environment("IGNIS_FP8_GEMV_PAIRED", spelling);
      const std::string under =
          name + (spelling == nullptr ? std::string(", the switch unset") : std::string(", IGNIS_FP8_GEMV_PAIRED=") + spelling);
      DeviceBytes dy(bytes);
      MOE_CUDA(cudaMemset(dy.p, 0xFF, bytes));
      const uint64_t before = ignis_fp8_linear_paired_launches();
      const int32_t rc = swiglu ? ignis_fp8_linear_swiglu(dg.p, du.p, rows, cols, dx.p, tokens, dy.p, nullptr)
                                : ignis_fp8_linear(dg.p, rows, cols, dx.p, tokens, dy.p, f32_out ? 1 : 0, nullptr);
      const uint64_t launches = ignis_fp8_linear_paired_launches() - before;
      MOE_CUDA(cudaDeviceSynchronize());
      check(rc == 0, under + ": runs (" + (rc == 0 ? std::string("ok") : std::string(ignis_fp8_linear_last_error())) + ")");
      check(download<uint8_t>(dy.p, bytes) == reference, under + ": the bytes are the one-row form's");
      check(launches == (paired ? 1U : 0U), under + ": " + (paired ? "one paired launch" : "no paired launch") + " (got " +
                                                std::to_string(launches) + ")");
    }
    set_environment("IGNIS_FP8_GEMV_PAIRED", nullptr);
  }
  std::printf("  %s route %s x 1..8 tokens: against the one-row form, byte for byte, the switch unset, 0 and yes (%s)\n",
              swiglu ? "swiglu" : "linear", what.c_str(), paired ? "paired" : "one-row");
}

// GitHub #822: a hash of each index, on the device: E4M3 codes with no NaN (|value| < 2) and BF16
// row scales of 2^-7 in a row-scale-v1 payload of `codes` codes, or BF16 values in [-2, 2).
__global__ void fill_hash(uint8_t *p, size_t codes, size_t total, uint32_t seed, bool bf16) {
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < total; i += gridDim.x * static_cast<size_t>(blockDim.x)) {
    uint32_t h = static_cast<uint32_t>(i) * 2654435761u ^ seed;
    h ^= h >> 15;
    h *= 2246822519u;
    h ^= h >> 13;
    if (bf16) {
      if (i % 2 == 0) {
        const float v = static_cast<float>(h & 0xFFFFu) / 16384.0f - 2.0f;
        *reinterpret_cast<uint16_t *>(p + i) = static_cast<uint16_t>(__float_as_uint(v) >> 16);
      }
    } else {
      p[i] = i < codes ? static_cast<uint8_t>(h) & 0xBF : (i & 1) ? 0x3C : 0x00;
    }
  }
}

void device_hash(DeviceBytes &d, size_t codes, uint32_t seed, bool bf16) {
  fill_hash<<<1024, 256>>>(static_cast<uint8_t *>(d.p), codes, d.bytes, seed, bf16);
  MOE_CUDA(cudaGetLastError());
}

// GitHub #822: ignis_fp8_linear (`y_mode` BF16 or fp32) or ignis_fp8_linear_add (the residual add)
// over [rows][cols] at `tokens`, and ignis_fp8_linear_tiled at each tile, against the portable
// form on its 128 x 128 tile, byte for byte, every output poisoned first (the add's residual the
// same hash in each). Where the device holds the tiled form the call takes it, one tiled launch;
// elsewhere none, and the tiled entry refuses. GitHub #971: ignis_fp8_linear_portable (on the tile
// its plan picks) and the portable form on each tile (ignis_fp8_linear_portable_at), on any card.
void tiled_arm(int rows, int cols, int tokens, uint32_t y_mode, const std::string &what) {
  DeviceBytes dw(ignis_fp8_payload_bytes(rows, cols)), dx(static_cast<size_t>(tokens) * cols * 2);
  device_hash(dw, static_cast<size_t>(rows) * cols, static_cast<uint32_t>(rows * 31 + cols), false);
  device_hash(dx, 0, static_cast<uint32_t>(tokens * 17 + cols), true);
  const size_t bytes = static_cast<size_t>(tokens) * rows * (y_mode == IGNIS_FP8_Y_F32 ? 4 : 2);
  const std::string form = y_mode == IGNIS_FP8_Y_ADD ? "add" : y_mode == IGNIS_FP8_Y_F32 ? "fp32" : "bf16";
  const std::string name = "fp8 tiled " + what + " [" + std::to_string(rows) + "][" + std::to_string(cols) + "] x " +
                           std::to_string(tokens) + " (" + form + ")";
  auto fresh = [&](DeviceBytes &y) {
    if (y_mode == IGNIS_FP8_Y_ADD) {
      device_hash(y, 0, 0x822u + static_cast<uint32_t>(tokens), true);
    } else {
      MOE_CUDA(cudaMemset(y.p, 0xFF, y.bytes));
    }
  };
  DeviceBytes dref(bytes), dy(bytes);
  fresh(dref);
  const uint64_t before_ref = ignis_fp8_linear_tiled_launches();
  MOE_RC(ignis_fp8_linear_portable_at(dw.p, rows, cols, dx.p, tokens, dref.p, y_mode, 0, nullptr));
  MOE_CUDA(cudaDeviceSynchronize());
  check(ignis_fp8_linear_tiled_launches() == before_ref, name + ": the portable reference launches no tiled kernel");
  const std::vector<uint8_t> reference = download<uint8_t>(dref.p, bytes);
  // GitHub #971: the portable form at its plan's tile and at each tile, the 128 x 128 tile's bytes.
  fresh(dy);
  MOE_RC(ignis_fp8_linear_portable(dw.p, rows, cols, dx.p, tokens, dy.p, y_mode, nullptr));
  MOE_CUDA(cudaDeviceSynchronize());
  check(download<uint8_t>(dy.p, bytes) == reference, name + ": the portable call's bytes (its plan's tile) are the 128 x 128 tile's");
  for (uint32_t tile = 1; tile < IGNIS_FP8_TILES; ++tile) {
    fresh(dy);
    const int32_t rc = ignis_fp8_linear_portable_at(dw.p, rows, cols, dx.p, tokens, dy.p, y_mode, tile, nullptr);
    MOE_CUDA(cudaDeviceSynchronize());
    check(rc == 0, name + ": the portable form on tile " + std::to_string(tile) + " runs (" +
                       (rc == 0 ? std::string("ok") : ignis_fp8_linear_last_error()) + ")");
    check(download<uint8_t>(dy.p, bytes) == reference,
          name + ": the portable form on tile " + std::to_string(tile) + " gives the 128 x 128 tile's bytes");
  }

  const bool here = ignis_fp8_linear_tiled_here() != 0;
  fresh(dy);
  const uint64_t before = ignis_fp8_linear_tiled_launches();
  MOE_RC(y_mode == IGNIS_FP8_Y_ADD ? ignis_fp8_linear_add(dw.p, rows, cols, dx.p, tokens, dy.p, nullptr)
                                   : ignis_fp8_linear(dw.p, rows, cols, dx.p, tokens, dy.p, y_mode, nullptr));
  MOE_CUDA(cudaDeviceSynchronize());
  const uint64_t launches = ignis_fp8_linear_tiled_launches() - before;
  check(launches == (here ? 1U : 0U), name + ": " + (here ? "the call takes the tiled form" : "the call keeps the portable form") +
                                          " (" + std::to_string(launches) + " tiled launches)");
  check(download<uint8_t>(dy.p, bytes) == reference, name + ": the call's bytes are the portable form's");
  for (uint32_t tile = 0; tile < IGNIS_FP8_TILES; ++tile) {
    fresh(dy);
    const int32_t rc = ignis_fp8_linear_tiled(dw.p, rows, cols, dx.p, tokens, dy.p, y_mode, tile, nullptr);
    MOE_CUDA(cudaDeviceSynchronize());
    if (!here) {
      check(rc != 0, name + ": tile " + std::to_string(tile) + " refused where the device holds no tiled image");
      continue;
    }
    check(rc == 0, name + ": tile " + std::to_string(tile) + " runs (" + (rc == 0 ? std::string("ok") : ignis_fp8_linear_last_error()) + ")");
    check(download<uint8_t>(dy.p, bytes) == reference, name + ": tile " + std::to_string(tile) + "'s bytes are the portable form's");
  }
  // GitHub #956: the equal-share form.
  fresh(dy);
  const int32_t shares = ignis_fp8_linear_shares(dw.p, rows, cols, dx.p, tokens, dy.p, y_mode, nullptr);
  MOE_CUDA(cudaDeviceSynchronize());
  if (!here) {
    check(shares != 0, name + ": the equal-share form refused where the device holds no tiled image");
  } else {
    check(shares == 0, name + ": the equal-share form runs (" + (shares == 0 ? std::string("ok") : ignis_fp8_linear_last_error()) + ")");
    check(download<uint8_t>(dy.p, bytes) == reference, name + ": the equal-share form's bytes are the portable form's");
  }
  // GitHub #956, round 3: the persistent form (BF16 out), one launch.
  if (y_mode == IGNIS_FP8_Y_BF16) {
    fresh(dy);
    const ignis_fp8_segment seg{dw.p, static_cast<uint32_t>(rows), dy.p};
    const uint64_t at = ignis_fp8_linear_tiled_launches();
    const int32_t rc = ignis_fp8_linear_persistent(&seg, 1, cols, dx.p, tokens, nullptr);
    MOE_CUDA(cudaDeviceSynchronize());
    if (!here) {
      check(rc != 0, name + ": the persistent form refused where the device holds no tiled image");
    } else {
      check(rc == 0 && ignis_fp8_linear_tiled_launches() - at == 1U,
            name + ": the persistent form runs, one launch (" + (rc == 0 ? std::string("ok") : ignis_fp8_linear_last_error()) + ")");
      check(download<uint8_t>(dy.p, bytes) == reference, name + ": the persistent form's bytes are the portable form's");
    }
  }
  std::printf("  %s: %s\n", name.c_str(),
              here ? "the portable form on every tile, the call, every tiled tile, the equal shares and the persistent form "
                     "against the portable form's 128 x 128 tile, byte for byte"
                   : "the portable form on every tile against its 128 x 128 tile, byte for byte; portable form kept");
}

// GitHub #956: ignis_fp8_linear_swiglu over the shared expert's gate and up at `tokens`, and
// ignis_fp8_linear_swiglu_shares (the equal-share form whatever the plan picks), against
// ignis_fp8_linear_swiglu_portable, byte for byte, every output poisoned first; the call launches at
// most one tiled kernel, the form exactly one where the device holds it, and is refused elsewhere.
void swiglu_tiled_arm(int rows, int cols, int tokens) {
  DeviceBytes dg(ignis_fp8_payload_bytes(rows, cols)), du(ignis_fp8_payload_bytes(rows, cols)),
      dx(static_cast<size_t>(tokens) * cols * 2);
  device_hash(dg, static_cast<size_t>(rows) * cols, static_cast<uint32_t>(rows * 37 + cols), false);
  device_hash(du, static_cast<size_t>(rows) * cols, static_cast<uint32_t>(rows * 41 + cols), false);
  device_hash(dx, 0, static_cast<uint32_t>(tokens * 19 + cols), true);
  const size_t bytes = static_cast<size_t>(tokens) * rows * 2;
  const std::string name = "fp8 tiled swiglu [" + std::to_string(rows) + "][" + std::to_string(cols) + "] x " +
                           std::to_string(tokens);
  DeviceBytes dref(bytes), dh(bytes);
  MOE_CUDA(cudaMemset(dref.p, 0xFF, bytes));
  MOE_CUDA(cudaMemset(dh.p, 0xFF, bytes));
  const uint64_t before_ref = ignis_fp8_linear_tiled_launches();
  MOE_RC(ignis_fp8_linear_swiglu_portable(dg.p, du.p, rows, cols, dx.p, tokens, dref.p, nullptr));
  MOE_CUDA(cudaDeviceSynchronize());
  check(ignis_fp8_linear_tiled_launches() == before_ref, name + ": the portable reference launches no tiled kernel");
  const std::vector<uint8_t> reference = download<uint8_t>(dref.p, bytes);
  const bool here = ignis_fp8_linear_tiled_here() != 0;
  uint64_t before = ignis_fp8_linear_tiled_launches();
  MOE_RC(ignis_fp8_linear_swiglu(dg.p, du.p, rows, cols, dx.p, tokens, dh.p, nullptr));
  MOE_CUDA(cudaDeviceSynchronize());
  const uint64_t launches = ignis_fp8_linear_tiled_launches() - before;
  check(launches <= (here ? 1U : 0U), name + ": the call launches " + std::to_string(launches) + " tiled kernels");
  check(download<uint8_t>(dh.p, bytes) == reference, name + ": the call's bytes are the portable form's");
  MOE_CUDA(cudaMemset(dh.p, 0xFF, bytes));
  before = ignis_fp8_linear_tiled_launches();
  const int32_t rc = ignis_fp8_linear_swiglu_shares(dg.p, du.p, rows, cols, dx.p, tokens, dh.p, nullptr);
  MOE_CUDA(cudaDeviceSynchronize());
  if (!here) {
    check(rc != 0, name + ": the equal-share form refused where the device holds no tiled image");
  } else {
    check(rc == 0 && ignis_fp8_linear_tiled_launches() - before == 1U, name + ": the equal-share form runs, one launch");
    check(download<uint8_t>(dh.p, bytes) == reference, name + ": the equal-share form's bytes are the portable form's");
  }
  std::printf("  %s: %s (%s)\n", name.c_str(),
              here ? "the call and the equal shares against the portable form, byte for byte" : "portable form kept",
              launches != 0 ? "the call on the equal shares" : "the call on the portable form");
}

// GitHub #956: ignis_fp8_linear_segments over `rows` (the weights side by side) at `tokens` against
// ignis_fp8_linear_portable on each, byte for byte, every output poisoned first; one tiled launch
// where the device holds the form, else one launch each on ignis_fp8_linear's route.
void segments_arm(const std::vector<int> &rows, int cols, int tokens, const std::string &what) {
  const int count = static_cast<int>(rows.size());
  std::vector<DeviceBytes> dw, dref, dy;
  DeviceBytes dx(static_cast<size_t>(tokens) * cols * 2);
  device_hash(dx, 0, static_cast<uint32_t>(tokens * 23 + cols), true);
  std::vector<ignis_fp8_segment> segments;
  for (int i = 0; i < count; ++i) {
    dw.emplace_back(ignis_fp8_payload_bytes(rows[i], cols));
    device_hash(dw.back(), static_cast<size_t>(rows[i]) * cols, static_cast<uint32_t>(rows[i] * 43 + cols + i), false);
    dref.emplace_back(static_cast<size_t>(tokens) * rows[i] * 2);
    dy.emplace_back(static_cast<size_t>(tokens) * rows[i] * 2);
    MOE_CUDA(cudaMemset(dref.back().p, 0xFF, dref.back().bytes));
    MOE_CUDA(cudaMemset(dy.back().p, 0xFF, dy.back().bytes));
  }
  for (int i = 0; i < count; ++i) {
    MOE_RC(ignis_fp8_linear_portable(dw[i].p, rows[i], cols, dx.p, tokens, dref[i].p, IGNIS_FP8_Y_BF16, nullptr));
    segments.push_back({dw[i].p, static_cast<uint32_t>(rows[i]), dy[i].p});
  }
  MOE_CUDA(cudaDeviceSynchronize());
  const std::string name = "fp8 segments " + what + " x " + std::to_string(tokens);
  const bool here = ignis_fp8_linear_tiled_here() != 0;
  const uint64_t before = ignis_fp8_linear_tiled_launches();
  MOE_RC(ignis_fp8_linear_segments(segments.data(), count, cols, dx.p, tokens, nullptr));
  MOE_CUDA(cudaDeviceSynchronize());
  const uint64_t launches = ignis_fp8_linear_tiled_launches() - before;
  check(!here || launches == 1U, name + ": one tiled launch for every segment (" + std::to_string(launches) + ")");
  for (int i = 0; i < count; ++i) {
    check(download<uint8_t>(dy[i].p, dy[i].bytes) == download<uint8_t>(dref[i].p, dref[i].bytes),
          name + ": segment " + std::to_string(i) + "'s bytes are the portable form's");
  }
  // GitHub #956, round 3: the persistent form on the same segments, one launch.
  for (int i = 0; i < count; ++i) MOE_CUDA(cudaMemset(dy[i].p, 0xFF, dy[i].bytes));
  const uint64_t at = ignis_fp8_linear_tiled_launches();
  const int32_t rc = ignis_fp8_linear_persistent(segments.data(), count, cols, dx.p, tokens, nullptr);
  MOE_CUDA(cudaDeviceSynchronize());
  if (!here) {
    check(rc != 0, name + ": the persistent form refused where the device holds no tiled image");
  } else {
    check(rc == 0 && ignis_fp8_linear_tiled_launches() - at == 1U,
          name + ": the persistent form runs, one launch (" + (rc == 0 ? std::string("ok") : ignis_fp8_linear_last_error()) + ")");
    for (int i = 0; i < count; ++i) {
      check(download<uint8_t>(dy[i].p, dy[i].bytes) == download<uint8_t>(dref[i].p, dref[i].bytes),
            name + ": segment " + std::to_string(i) + "'s bytes on the persistent form are the portable form's");
    }
  }
  std::printf("  %s: every segment, and on the persistent form, against the portable form, byte for byte (%s)\n", name.c_str(),
              here ? "one launch" : "a launch each");
}

// GitHub #956: what ignis_fp8_linear_segments refuses.
void segments_refusal() {
  const int cols = kGeometry.hidden, rows = 64, tokens = 9;
  DeviceBytes dw(ignis_fp8_payload_bytes(rows, cols)), dx(static_cast<size_t>(tokens) * cols * 2),
      dy(static_cast<size_t>(tokens) * rows * 2);
  const ignis_fp8_segment seg{dw.p, static_cast<uint32_t>(rows), dy.p};
  const ignis_fp8_segment five[5] = {seg, seg, seg, seg, seg};
  check(ignis_fp8_linear_segments(&seg, 0, cols, dx.p, tokens, nullptr) != 0, "fp8 segments: no segment is refused");
  check(ignis_fp8_linear_segments(five, 5, cols, dx.p, tokens, nullptr) != 0, "fp8 segments: five segments are refused");
  check(ignis_fp8_linear_segments(&seg, 1, cols, dx.p, IGNIS_FP8_GEMV_MAX_TOKENS, nullptr) != 0,
        "fp8 segments: the GEMV route's widths are refused");
  const ignis_fp8_segment odd{dw.p, 24, dy.p};
  check(ignis_fp8_linear_segments(&odd, 1, cols, dx.p, tokens, nullptr) != 0, "fp8 segments: rows off 16 are refused");
}

// GitHub #971: what ignis_fp8_linear_portable_at refuses: a tile that is none of the three, and the GEMV
// route's widths.
void portable_at_refusal() {
  const int cols = kGeometry.hidden, rows = 64, tokens = 9;
  DeviceBytes dw(ignis_fp8_payload_bytes(rows, cols)), dx(static_cast<size_t>(tokens) * cols * 2),
      dy(static_cast<size_t>(tokens) * rows * 2);
  check(ignis_fp8_linear_portable_at(dw.p, rows, cols, dx.p, tokens, dy.p, IGNIS_FP8_Y_BF16, IGNIS_FP8_TILES, nullptr) != 0,
        "fp8 portable at a tile: a fourth tile is refused");
  check(ignis_fp8_linear_portable_at(dw.p, rows, cols, dx.p, IGNIS_FP8_GEMV_MAX_TOKENS, dy.p, IGNIS_FP8_Y_BF16, 2, nullptr) != 0,
        "fp8 portable at a tile: the GEMV route's widths are refused");
}

// GitHub #822: this model's dense prefill shapes (GDN's in and out projections, attention's q, k, v
// and o, the indexer's, the shared expert's down, the hyper-connection mix's down and up products of
// rank hidden / 8 over four streams) and the 27B's FP8 exception shapes, through tiled_arm.
void tiled_shapes() {
  const int h = kGeometry.hidden, shared = kGeometry.intermediate;
  const bool qwen4 = h == 2048;
  const int value = qwen4 ? 4096 : 6144, conv = 2 * 2048 + value, ab = qwen4 ? 32 : 48, q = qwen4 ? 8192 : 12288;
  const int rank = h / 8, streams = 4 * h;
  tiled_arm(conv, h, 2048, IGNIS_FP8_Y_BF16, "GDN qkv");
  tiled_arm(conv, h, 4100, IGNIS_FP8_Y_BF16, "GDN qkv");
  tiled_arm(conv, h, 9, IGNIS_FP8_Y_F32, "GDN qkv");
  tiled_arm(value, h, 600, IGNIS_FP8_Y_BF16, "GDN z");
  tiled_arm(ab, h, 2048, IGNIS_FP8_Y_BF16, "GDN a");
  tiled_arm(ab, h, 17, IGNIS_FP8_Y_BF16, "GDN b");
  tiled_arm(h, value, 2048, IGNIS_FP8_Y_BF16, "GDN out");
  tiled_arm(h, value, 48, IGNIS_FP8_Y_F32, "GDN out");
  tiled_arm(q, h, 129, IGNIS_FP8_Y_BF16, "QSA q");
  tiled_arm(512, h, 1024, IGNIS_FP8_Y_BF16, "QSA k");
  tiled_arm(640, h, 300, IGNIS_FP8_Y_BF16, "indexer qk");
  tiled_arm(h, shared, 2048, IGNIS_FP8_Y_F32, "shared down");
  tiled_arm(rank, streams, 1024, IGNIS_FP8_Y_BF16, "HC mix down");
  tiled_arm(rank, streams, 605, IGNIS_FP8_Y_BF16, "HC mix down");
  tiled_arm(streams, rank, 1024, IGNIS_FP8_Y_BF16, "HC mix up");
  tiled_arm(5120, 6144, 200, IGNIS_FP8_Y_ADD, "27B output");
  tiled_arm(5120, 6144, 2048, IGNIS_FP8_Y_ADD, "27B output");
  tiled_arm(6144, 5120, 128, IGNIS_FP8_Y_BF16, "27B q");
  // GitHub #971: fewer steps over the columns than a tile's pipeline has stages (2 and 4 steps of 32, 3 and 4
  // stages), 6 steps, and outputs that end inside a tile in the fp32 and the adding forms.
  tiled_arm(rank, 64, 300, IGNIS_FP8_Y_BF16, "2 steps");
  tiled_arm(ab, 128, 100, IGNIS_FP8_Y_F32, "4 steps, ragged outputs");
  tiled_arm(112, 192, 77, IGNIS_FP8_Y_ADD, "6 steps, ragged outputs");
  portable_at_refusal();
  // GitHub #956: the shared expert's gate and up; the products of one x in one launch -- the GDN's
  // four and the attention's three -- and a ragged set whose segments end inside a column tile.
  for (int tokens : {9, 48, 600, 2048, 4100, 6000}) swiglu_tiled_arm(shared, h, tokens);
  for (int tokens : {9, 70, 600, 2048, 4100}) segments_arm({conv, value, ab, ab}, h, tokens, "GDN qkv|z|a|b");
  for (int tokens : {17, 2048}) segments_arm({q, 512, 512}, h, tokens, "QSA q|k|v");
  if (qwen4) {
    // The widest chunks a prompt is served at.
    for (int tokens : {12288, 16384}) segments_arm({conv, value, ab, ab}, h, tokens, "GDN qkv|z|a|b");
    segments_arm({q, 512, 512}, h, 16384, "QSA q|k|v");
    tiled_arm(h, value, 16384, IGNIS_FP8_Y_BF16, "GDN out");
  }
  segments_arm({208, 48, 16, 240}, h, 300, "ragged [208|48|16|240]");
  segments_refusal();
}

// GitHub #862: the prepare under IGNIS_SM120A_ROUTES, a 200-token call (the tiled form's, where the
// card holds it) counted under each value, the variable removed at the end.
void routes_switch() {
  const int rows = kGeometry.intermediate, cols = kGeometry.hidden, tokens = 200;
  const bool image = ignis_fp8_linear_tiled_here() != 0;
  const Fp8Matrix m = make_fp8(8620, rows, cols, 0.004f);
  DeviceBytes dw(m.payload.size()), dx(static_cast<std::size_t>(tokens) * cols * 2), dy(static_cast<std::size_t>(tokens) * rows * 2);
  upload(dw, m.payload);
  MOE_CUDA(cudaMemset(dx.p, 0, dx.bytes));
  auto tiled_launches = [&]() {
    const uint64_t before = ignis_fp8_linear_tiled_launches();
    MOE_RC(ignis_fp8_linear(dw.p, rows, cols, dx.p, tokens, dy.p, 0, nullptr));
    MOE_CUDA(cudaDeviceSynchronize());
    return ignis_fp8_linear_tiled_launches() - before;
  };
  set_environment("IGNIS_SM120A_ROUTES", "0");
  MOE_RC(ignis_fp8_linear_prepare());
  check(ignis_fp8_linear_tiled_here() == 0, "IGNIS_SM120A_ROUTES=0: the tiled form is not here");
  check(tiled_launches() == 0, "IGNIS_SM120A_ROUTES=0: a 200-token call keeps the portable form");
  check(ignis_fp8_linear_verify_here() != 0, "IGNIS_SM120A_ROUTES=0: the verify route, every card's, stays");
  set_environment("IGNIS_SM120A_ROUTES", "2");
  const int32_t refused = ignis_fp8_linear_prepare();
  check(refused != 0 && std::string(ignis_fp8_linear_last_error()).find("IGNIS_SM120A_ROUTES") != std::string::npos,
        "IGNIS_SM120A_ROUTES=2: the prepare is refused, naming the variable");
  set_environment("IGNIS_SM120A_ROUTES", "1");
  MOE_RC(ignis_fp8_linear_prepare());
  check((ignis_fp8_linear_tiled_here() != 0) == image, "IGNIS_SM120A_ROUTES=1: the card's own form");
  check(tiled_launches() == (image ? 1U : 0U), "IGNIS_SM120A_ROUTES=1: a 200-token call takes the card's own form");
  set_environment("IGNIS_SM120A_ROUTES", nullptr);
  // GitHub #986: the verify route's own switch.
  set_environment("IGNIS_FP8_VERIFY", "0");
  MOE_RC(ignis_fp8_linear_prepare());
  check(ignis_fp8_linear_verify_here() == 0, "IGNIS_FP8_VERIFY=0: the verify route is not here");
  set_environment("IGNIS_FP8_VERIFY", "2");
  check(ignis_fp8_linear_prepare() != 0 && std::string(ignis_fp8_linear_last_error()).find("IGNIS_FP8_VERIFY") != std::string::npos,
        "IGNIS_FP8_VERIFY=2: the prepare is refused, naming the variable");
  set_environment("IGNIS_FP8_VERIFY", nullptr);
  MOE_RC(ignis_fp8_linear_prepare());
}

// GitHub #341: the residual add against the fp32 linear plus the add on the host, bit for bit, on
// both routes.
void linear_add_arm(int tokens) {
  const int rows = 5120, cols = 6144;
  const Fp8Matrix m = make_fp8(4100, rows, cols, 0.004f);
  std::vector<uint16_t> x(static_cast<std::size_t>(tokens) * cols), res(static_cast<std::size_t>(tokens) * rows);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = f32_to_bf16(hash_uniform(79, i, 2.0f));
  for (std::size_t i = 0; i < res.size(); ++i) res[i] = f32_to_bf16(hash_uniform(80, i, 3.0f));
  DeviceBytes dw(m.payload.size()), dx(x.size() * 2), dyf(res.size() * 4), dr(res.size() * 2);
  upload(dw, m.payload);
  upload(dx, x);
  upload(dr, res);
  MOE_RC(ignis_fp8_linear(dw.p, rows, cols, dx.p, tokens, dyf.p, 1, nullptr));
  MOE_RC(ignis_fp8_linear_add(dw.p, rows, cols, dx.p, tokens, dr.p, nullptr));
  MOE_CUDA(cudaDeviceSynchronize());
  const auto yf = download<float>(dyf.p, res.size());
  const auto got = download<uint16_t>(dr.p, res.size());
  std::size_t off = 0;
  for (std::size_t i = 0; i < res.size(); ++i) off += got[i] != f32_to_bf16(bf16_to_f32(res[i]) + yf[i]);
  std::printf("  linear add [%d][%d] x %d tokens: %zu of %zu outputs off BF16(residual + y)\n", rows, cols, tokens, off,
              res.size());
  check(off == 0, "fp8 linear add x " + std::to_string(tokens) + " is BF16(residual + y) bit for bit");
}

// The E4M3FN code nearest to v (ties to the even code), saturated to +-448, the sign kept on a
// zero: what cvt.rn.satfinite gives for a finite fp32. By search over the 127 magnitudes, so it shares no arithmetic with the
// kernel.
uint8_t e4m3_nearest(float v) {
  const float a = std::fabs(v);
  uint8_t best = 0;
  float best_err = a;
  for (uint8_t c = 1; c < 0x7F; ++c) {
    const float err = std::fabs(e4m3_to_f32(c) - a);
    if (err < best_err || (err == best_err && (c & 1) == 0)) {
      best = c;
      best_err = err;
    }
  }
  return static_cast<uint8_t>(best | (std::signbit(v) ? 0x80 : 0));
}

// The least BF16 >= q (q finite and positive).
uint16_t bf16_at_least(float q) {
  uint16_t b = f32_to_bf16(q);
  if (bf16_to_f32(b) < q) ++b;
  return b;
}

// GitHub #341: a BF16 weight to the row-scale-v1 payload, every code and scale against the host's
// own reading of the contract -- scale = the least BF16 >= fl32(amax / 448) (1 for an all-zero
// row), code = E4M3(fl32(w / scale)), nearest even, saturated. Rows of very different magnitude, an
// all-zero row and a row of one outlier; a second run agrees bit for bit; and its refusals.
void quantize_arm(int rows, int cols) {
  std::vector<uint16_t> w(static_cast<std::size_t>(rows) * cols);
  for (int r = 0; r < rows; ++r) {
    const float mag = std::ldexp(1.0f, (r % 13) - 9);
    for (int c = 0; c < cols; ++c) {
      const std::size_t i = static_cast<std::size_t>(r) * cols + c;
      w[i] = f32_to_bf16(r == 1 ? 0.0f : r == 2 ? (c == 77 ? 3.5f : hash_uniform(91, i, 0.01f)) : hash_uniform(90, i, mag));
    }
  }
  const uint64_t bytes = ignis_fp8_payload_bytes(rows, cols);
  const std::size_t scale_at = (static_cast<std::size_t>(rows) * cols + 255) / 256 * 256;
  check(bytes == scale_at + static_cast<uint64_t>(rows) * 2, "fp8 payload bytes: codes, padding to 256, BF16 scales");
  DeviceBytes dw(w.size() * 2), dp(bytes);
  upload(dw, w);
  MOE_CUDA(cudaMemset(dp.p, 0xA5, bytes));
  MOE_RC(ignis_fp8_quantize_rows(dw.p, rows, cols, dp.p, nullptr));
  MOE_CUDA(cudaDeviceSynchronize());
  const auto got = download<uint8_t>(dp.p, bytes);
  MOE_CUDA(cudaMemset(dp.p, 0x5A, bytes));
  MOE_RC(ignis_fp8_quantize_rows(dw.p, rows, cols, dp.p, nullptr));
  MOE_CUDA(cudaDeviceSynchronize());
  check(download<uint8_t>(dp.p, bytes) == got, "fp8 quantize: a second run agrees bit for bit");

  int bad_codes = 0, bad_scales = 0;
  for (int r = 0; r < rows; ++r) {
    float amax = 0.0f;
    for (int c = 0; c < cols; ++c) amax = std::max(amax, std::fabs(bf16_to_f32(w[static_cast<std::size_t>(r) * cols + c])));
    const uint16_t scale = amax == 0.0f ? f32_to_bf16(1.0f) : bf16_at_least(amax / 448.0f);
    uint16_t have;
    std::memcpy(&have, &got[scale_at + 2 * static_cast<std::size_t>(r)], 2);
    if (have != scale) ++bad_scales;
    for (int c = 0; c < cols; ++c) {
      const std::size_t i = static_cast<std::size_t>(r) * cols + c;
      if (got[i] != e4m3_nearest(bf16_to_f32(w[i]) / bf16_to_f32(scale))) ++bad_codes;
    }
  }
  std::printf("  quantize [%5d][%5d]: %d scale(s) and %d code(s) off the contract\n", rows, cols, bad_scales, bad_codes);
  check(bad_scales == 0 && bad_codes == 0, "fp8 quantize [" + std::to_string(rows) + "][" + std::to_string(cols) + "] matches the contract");
  check(std::all_of(got.begin() + static_cast<std::ptrdiff_t>(rows) * cols, got.begin() + static_cast<std::ptrdiff_t>(scale_at),
                    [](uint8_t b) { return b == 0; }),
        "fp8 quantize: the padding before the scales is zero");
  if (rows == 64) {
    check(ignis_fp8_quantize_rows(dw.p, rows, 100, dp.p, nullptr) != 0, "fp8 quantize: cols off 16 refused");
    check(ignis_fp8_quantize_rows(dw.p, 0, cols, dp.p, nullptr) != 0, "fp8 quantize: zero rows refused");
    check(ignis_fp8_quantize_rows(static_cast<const char *>(dw.p) + 2, rows, cols, dp.p, nullptr) != 0,
          "fp8 quantize: a weight off 16 bytes refused");
  }
}

// GitHub #874: a producer that lets its dependent launch at entry, waits `wait_ns` on the global
// timer, then copies `n` BF16 words of `src` into `x`: a dependent that read x before its wait would
// read the poison the stream wrote before the producer.
__global__ void late_producer(const uint16_t *src, uint16_t *x, size_t n, unsigned long long wait_ns) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  unsigned long long start = 0, now = 0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
  do {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
  } while (now - start < wait_ns);
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += gridDim.x * static_cast<size_t>(blockDim.x)) {
    x[i] = src[i];
  }
}

// The arm's power: x's first word as a dependent sees it before any wait.
__global__ void early_reader(const uint16_t *x, uint16_t *seen) {
  if (threadIdx.x == 0) seen[0] = *reinterpret_cast<const volatile uint16_t *>(x);
}

constexpr unsigned long long kLateNs = 100000;  // the producer's 100 us

// The GEMV's output read back by its programmatic dependent: `n` bytes of `src` into `dst`, after
// the wait, which returns once the GEMV is done (the sized GEMV releases its dependents earlier).
__global__ void dependent_copy(const uint8_t *src, uint8_t *dst, size_t n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += gridDim.x * static_cast<size_t>(blockDim.x)) {
    dst[i] = src[i];
  }
}

// dependent_copy on `st`, as the launch before it's programmatic dependent from compute capability
// 9.0 (`programmatic`), else plainly.
void launch_dependent_copy(const void *src, void *dst, size_t n, cudaStream_t st, bool programmatic) {
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(8);
  cfg.blockDim = dim3(256);
  cfg.stream = st;
  cfg.attrs = &attr;
  cfg.numAttrs = programmatic ? 1 : 0;
  MOE_CUDA(cudaLaunchKernelEx(&cfg, dependent_copy, static_cast<const uint8_t *>(src), static_cast<uint8_t *>(dst), n));
}

// One decode GEMV call of the arm: `run` enqueues it on a stream, reading x (and gate|up's h) and
// writing its outputs; `outs` the buffers it writes, compared with `want`.
struct DependentCase {
  std::string what;
  int cols;
  std::function<void(int tokens, const void *x, cudaStream_t st)> run;
  std::function<void(int tokens, const void *x)> reference;  // the one-row form, on the legacy stream
  std::vector<std::pair<void *, std::size_t>> outs;           // bytes per token
};

void dependent_case(DependentCase &c) {
  constexpr int kIterations = 3;
  int device = 0, major = 0;
  MOE_CUDA(cudaGetDevice(&device));
  MOE_CUDA(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  cudaStream_t st = nullptr;
  MOE_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  for (int tokens = 1; tokens <= IGNIS_FP8_GEMV_MAX_TOKENS; ++tokens) {
    const std::size_t xn = static_cast<std::size_t>(tokens) * c.cols;
    std::vector<std::unique_ptr<DeviceBytes>> src;
    for (int i = 0; i < kIterations; ++i) {
      std::vector<uint16_t> x(xn);
      for (std::size_t k = 0; k < xn; ++k) x[k] = f32_to_bf16(hash_uniform(static_cast<uint32_t>(87 + 7 * i + tokens), k, 2.0f));
      src.push_back(std::make_unique<DeviceBytes>(xn * 2));
      upload(*src.back(), x);
    }
    DeviceBytes dx(xn * 2);
    // The one-row form's bytes for each input.
    std::vector<std::vector<std::vector<uint8_t>>> want(kIterations);
    for (int i = 0; i < kIterations; ++i) {
      for (auto &o : c.outs) MOE_CUDA(cudaMemset(o.first, 0xFF, o.second * tokens));
      c.reference(tokens, src[static_cast<std::size_t>(i)]->p);
      MOE_CUDA(cudaDeviceSynchronize());
      for (auto &o : c.outs) want[static_cast<std::size_t>(i)].push_back(download<uint8_t>(o.first, o.second * tokens));
    }
    for (const int dependent : {1, 0}) {
      ignis_fp8_linear_set_dependent(dependent);
      for (const bool graph : {false, true}) {
        std::vector<std::unique_ptr<DeviceBytes>> got;
        for (int i = 0; i < kIterations; ++i) {
          for (auto &o : c.outs) {
            got.push_back(std::make_unique<DeviceBytes>(o.second * tokens));
            MOE_CUDA(cudaMemset(got.back()->p, 0xFF, got.back()->bytes));
          }
        }
        MOE_CUDA(cudaDeviceSynchronize());
        if (graph) MOE_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < kIterations; ++i) {
          MOE_CUDA(cudaMemsetAsync(dx.p, 0xFF, dx.bytes, st));
          for (auto &o : c.outs) MOE_CUDA(cudaMemsetAsync(o.first, 0xFF, o.second * tokens, st));
          late_producer<<<4, 256, 0, st>>>(src[static_cast<std::size_t>(i)]->as<uint16_t>(), dx.as<uint16_t>(), xn, kLateNs);
          MOE_CUDA(cudaGetLastError());
          c.run(tokens, dx.p, st);
          for (std::size_t k = 0; k < c.outs.size(); ++k) {
            DeviceBytes &g = *got[static_cast<std::size_t>(i) * c.outs.size() + k];
            launch_dependent_copy(c.outs[k].first, g.p, g.bytes, st, major >= 9);
          }
        }
        if (graph) {
          cudaGraph_t captured = nullptr;
          MOE_CUDA(cudaStreamEndCapture(st, &captured));
          cudaGraphExec_t exec = nullptr;
          MOE_CUDA(cudaGraphInstantiate(&exec, captured, 0));
          MOE_CUDA(cudaGraphLaunch(exec, st));
          MOE_CUDA(cudaStreamSynchronize(st));
          MOE_CUDA(cudaGraphExecDestroy(exec));
          MOE_CUDA(cudaGraphDestroy(captured));
        }
        MOE_CUDA(cudaStreamSynchronize(st));
        bool same = true;
        for (int i = 0; i < kIterations; ++i) {
          for (std::size_t k = 0; k < c.outs.size(); ++k) {
            same = same && download<uint8_t>(got[static_cast<std::size_t>(i) * c.outs.size() + k]->p,
                                             c.outs[k].second * tokens) == want[static_cast<std::size_t>(i)][k];
          }
        }
        check(same, "fp8 dependent " + c.what + " x " + std::to_string(tokens) +
                        (dependent != 0 ? ", as a dependent" : ", launched plainly") + (graph ? " (graph)" : " (eager)") +
                        ": the one-row form's bytes");
      }
    }
    ignis_fp8_linear_set_dependent(1);
  }
  MOE_CUDA(cudaStreamDestroy(st));
  std::printf("  dependent %s x 1..8 tokens: behind a late producer, as a dependent and plainly, eager and graph, "
              "read back by its dependent, against the one-row form byte for byte\n", c.what.c_str());
}

// The window: a dependent of late_producer that reads x before any wait sees the stream's poison,
// replaying a captured graph (the decode rounds' form). Eagerly the card may start the dependent
// only once the producer is done (it did on the RTX 5090 under Windows, as test_flash_next_gdn's
// probe saw): printed, not checked, so the arm's eager rows hold the bytes but not the overlap.
void dependent_window() {
  int device = 0, major = 0;
  MOE_CUDA(cudaGetDevice(&device));
  MOE_CUDA(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  if (major < 9) {
    std::printf("  dependent window: compute capability %d, no programmatic launch\n", major);
    return;
  }
  cudaStream_t st = nullptr;
  MOE_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  DeviceBytes src(4096 * 2), dx(4096 * 2), seen(2);
  MOE_CUDA(cudaMemset(src.p, 0, src.bytes));
  for (const bool graph : {false, true}) {
    MOE_CUDA(cudaMemset(seen.p, 0, seen.bytes));
    MOE_CUDA(cudaDeviceSynchronize());
    if (graph) MOE_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    MOE_CUDA(cudaMemsetAsync(dx.p, 0xFF, dx.bytes, st));
    late_producer<<<4, 256, 0, st>>>(src.as<uint16_t>(), dx.as<uint16_t>(), 4096, kLateNs);
    MOE_CUDA(cudaGetLastError());
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(1);
    cfg.blockDim = dim3(32);
    cfg.stream = st;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    MOE_CUDA(cudaLaunchKernelEx(&cfg, early_reader, static_cast<const uint16_t *>(dx.as<uint16_t>()), seen.as<uint16_t>()));
    cudaGraph_t captured = nullptr;
    cudaGraphExec_t exec = nullptr;
    if (graph) {
      MOE_CUDA(cudaStreamEndCapture(st, &captured));
      MOE_CUDA(cudaGraphInstantiate(&exec, captured, 0));
      MOE_CUDA(cudaGraphLaunch(exec, st));
    }
    MOE_CUDA(cudaStreamSynchronize(st));
    if (graph) {
      MOE_CUDA(cudaGraphExecDestroy(exec));
      MOE_CUDA(cudaGraphDestroy(captured));
    }
    const uint16_t got = download<uint16_t>(seen.p, 1)[0];
    if (graph) {
      check(got == 0xFFFF, "fp8 dependent window (graph): a dependent that does not wait reads the poison (read " +
                               std::to_string(got) + ")");
    } else {
      std::printf("  dependent window (eager): a dependent that does not wait read %s\n",
                  got == 0xFFFF ? "the poison: the card starts it early" : "the producer's words: no early start seen");
    }
  }
  MOE_CUDA(cudaStreamDestroy(st));
}

// GitHub #956, round 3: up to 4 copies of `n[i]` BF16 words of `src[i]` into `dst[i]`, late_producer's way:
// its dependent let launch at entry, the copies after `wait_ns`.
struct LateCopies {
  const uint16_t *src[5];
  uint16_t *dst[5];
  size_t n[5];
  int count;
};
__global__ void late_copies(LateCopies c, unsigned long long wait_ns) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  unsigned long long start = 0, now = 0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
  do {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
  } while (now - start < wait_ns);
  for (int k = 0; k < c.count; ++k) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < c.n[k]; i += gridDim.x * static_cast<size_t>(blockDim.x)) {
      c.dst[k][i] = c.src[k][i];
    }
  }
}

// GitHub #956, round 3: the persistent form as a programmatic dependent of a late producer that writes
// both x and every segment's weight (as a six-bit matrix's staging writes its 8-bit codes) over the poison
// the stream wrote first; each output read back by dependent_copy; eagerly and replaying a captured graph,
// against the portable form, byte for byte. Where the device has no image of the form, nothing to run.
void persistent_dependent(const std::vector<int> &rows, int cols, int tokens, const std::string &what) {
  if (ignis_fp8_linear_tiled_here() == 0) {
    std::printf("  persistent dependent %s: no image of the form\n", what.c_str());
    return;
  }
  const int count = static_cast<int>(rows.size());
  cudaStream_t st = nullptr;
  MOE_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  DeviceBytes srcx(static_cast<size_t>(tokens) * cols * 2), dx(srcx.bytes);
  device_hash(srcx, 0, static_cast<uint32_t>(tokens * 29 + cols), true);
  std::vector<DeviceBytes> srcw, dw, dref, dy, got;
  std::vector<ignis_fp8_segment> segments;
  LateCopies copies{};
  copies.src[0] = srcx.as<uint16_t>();
  copies.dst[0] = dx.as<uint16_t>();
  copies.n[0] = srcx.bytes / 2;
  for (int i = 0; i < count; ++i) {
    srcw.emplace_back(ignis_fp8_payload_bytes(rows[i], cols));
    dw.emplace_back(srcw.back().bytes);
    device_hash(srcw.back(), static_cast<size_t>(rows[i]) * cols, static_cast<uint32_t>(rows[i] * 47 + cols + i), false);
    dref.emplace_back(static_cast<size_t>(tokens) * rows[i] * 2);
    dy.emplace_back(dref.back().bytes);
    got.emplace_back(dref.back().bytes);
  }
  for (int i = 0; i < count; ++i) {
    MOE_RC(ignis_fp8_linear_portable(srcw[i].p, rows[i], cols, srcx.p, tokens, dref[i].p, IGNIS_FP8_Y_BF16, nullptr));
    segments.push_back({dw[i].p, static_cast<uint32_t>(rows[i]), dy[i].p});
    copies.src[i + 1] = srcw[i].as<uint16_t>();
    copies.dst[i + 1] = dw[i].as<uint16_t>();
    copies.n[i + 1] = srcw[i].bytes / 2;
  }
  copies.count = count + 1;
  MOE_CUDA(cudaDeviceSynchronize());
  for (const bool graph : {false, true}) {
    for (int i = 0; i < count; ++i) MOE_CUDA(cudaMemset(got[i].p, 0xFF, got[i].bytes));
    MOE_CUDA(cudaDeviceSynchronize());
    if (graph) MOE_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    MOE_CUDA(cudaMemsetAsync(dx.p, 0xFF, dx.bytes, st));
    for (int i = 0; i < count; ++i) {
      MOE_CUDA(cudaMemsetAsync(dw[i].p, 0xFF, dw[i].bytes, st));
      MOE_CUDA(cudaMemsetAsync(dy[i].p, 0xFF, dy[i].bytes, st));
    }
    late_copies<<<8, 256, 0, st>>>(copies, kLateNs);
    MOE_CUDA(cudaGetLastError());
    MOE_RC(ignis_fp8_linear_persistent(segments.data(), count, cols, dx.p, tokens, st));
    for (int i = 0; i < count; ++i) launch_dependent_copy(dy[i].p, got[i].p, got[i].bytes, st, true);
    if (graph) {
      cudaGraph_t captured = nullptr;
      MOE_CUDA(cudaStreamEndCapture(st, &captured));
      cudaGraphExec_t exec = nullptr;
      MOE_CUDA(cudaGraphInstantiate(&exec, captured, 0));
      MOE_CUDA(cudaGraphLaunch(exec, st));
      MOE_CUDA(cudaStreamSynchronize(st));
      MOE_CUDA(cudaGraphExecDestroy(exec));
      MOE_CUDA(cudaGraphDestroy(captured));
    }
    MOE_CUDA(cudaStreamSynchronize(st));
    for (int i = 0; i < count; ++i) {
      check(download<uint8_t>(got[i].p, got[i].bytes) == download<uint8_t>(dref[i].p, dref[i].bytes),
            "fp8 persistent dependent " + what + " x " + std::to_string(tokens) + (graph ? " (graph)" : " (eager)") +
                ": segment " + std::to_string(i) + " behind a late producer of x and its weight, the portable form's bytes");
    }
  }
  MOE_CUDA(cudaStreamDestroy(st));
  std::printf("  persistent dependent %s x %d: behind a late producer of x and the weights, eager and graph, read back by "
              "its dependent, against the portable form byte for byte\n", what.c_str(), tokens);
}

// GitHub #983: the verify route on the linears `rows` of one x of `cols` columns (one `swiglu` pair where
// asked), BF16 or fp32 out.
void verify_arm(const std::vector<int> &rows, int cols, bool f32_out, bool swiglu, const std::string &what) {
  constexpr int kMost = IGNIS_FP8_VERIFY_MAX_TOKENS;
  const int count = static_cast<int>(rows.size());
  const int size = f32_out ? 4 : 2;
  std::vector<Fp8Matrix> m;
  std::vector<DeviceBytes> dw, dy;
  for (int i = 0; i < count + (swiglu ? 1 : 0); ++i) {
    m.push_back(make_fp8(static_cast<uint32_t>(9830 + cols + i), rows[swiglu ? 0 : i], cols, 0.004f));
    dw.emplace_back(m.back().payload.size());
    upload(dw.back(), m.back().payload);
  }
  for (int i = 0; i < count; ++i) dy.emplace_back(static_cast<std::size_t>(kMost) * rows[i] * size);
  std::vector<uint16_t> x(static_cast<std::size_t>(kMost) * cols);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = f32_to_bf16(hash_uniform(79, i, 2.0f));
  DeviceBytes dx(x.size() * 2);
  upload(dx, x);
  // `tokens` of x from `first` on, the segments from `from` to `to`.
  const auto call = [&](const void *at, int first, int tokens, int from, int to, cudaStream_t st) {
    const void *xs = static_cast<const uint16_t *>(at) + static_cast<std::size_t>(first) * cols;
    if (swiglu) return ignis_fp8_linear_verify_swiglu(dw[0].p, dw[1].p, rows[0], cols, xs, tokens, dy[0].p, st);
    std::vector<ignis_fp8_segment> s;
    for (int i = from; i < to; ++i) s.push_back({dw[i].p, static_cast<uint32_t>(rows[i]), dy[i].p});
    return ignis_fp8_linear_verify(s.data(), static_cast<uint32_t>(s.size()), cols, xs, tokens, f32_out ? 1 : 0, st);
  };
  if (ignis_fp8_linear_verify_here() == 0) {
    check(call(dx.p, 0, 16, 0, count, nullptr) != 0 &&
              std::string(ignis_fp8_linear_last_error()).find("no verify route") != std::string::npos,
          "fp8 verify " + what + ": refused on a card without the route");
    return;
  }
  const uint64_t launches = ignis_fp8_linear_verify_launches();
  MOE_RC(call(dx.p, 0, kMost, 0, count, nullptr));
  MOE_CUDA(cudaDeviceSynchronize());
  check(ignis_fp8_linear_verify_launches() == launches + 1, "fp8 verify " + what + ": one launch");
  std::vector<std::vector<uint8_t>> all;
  for (int i = 0; i < count; ++i) all.push_back(download<uint8_t>(dy[i].p, dy[i].bytes));
  // The first 8 tokens on the GEMV, the kernel a call past 8 runs in launches of 8 without the route.
  if (swiglu) {
    MOE_RC(ignis_fp8_linear_swiglu(dw[0].p, dw[1].p, rows[0], cols, dx.p, 8, dy[0].p, nullptr));
  } else {
    std::vector<ignis_fp8_segment> s;
    for (int i = 0; i < count; ++i) s.push_back({dw[i].p, static_cast<uint32_t>(rows[i]), dy[i].p});
    MOE_RC(ignis_fp8_linear_grouped(s.data(), static_cast<uint32_t>(count), cols, dx.p, 8, f32_out ? 1 : 0, nullptr));
  }
  MOE_CUDA(cudaDeviceSynchronize());
  std::vector<std::vector<uint8_t>> gemv;
  for (int i = 0; i < count; ++i) gemv.push_back(download<uint8_t>(dy[i].p, static_cast<std::size_t>(8) * rows[i] * size));
  const auto value = [&](const uint8_t *at) {
    if (f32_out) {
      float v;
      std::memcpy(&v, at, 4);
      return static_cast<double>(v);
    }
    uint16_t v;
    std::memcpy(&v, at, 2);
    return static_cast<double>(bf16_to_f32(v));
  };
  int bad = 0, apart = 0;
  double worst = 0.0;
  for (int t : {0, 7, 8, 21, 63}) {
    const std::vector<double> xr = token_row(x, t, cols);
    for (int i = 0; i < count; ++i) {
      for (int r = 0; r < rows[i]; ++r) {
        double ref = 0.0, abs_sum = 0.0;
        fp8_row_f64(m[i], r, xr.data(), &ref, &abs_sum);
        double tol = fp8_sum_bound(cols, abs_sum) + std::fabs(ref) * (f32_out ? 0x1p-24 : 0x1p-8) + 1e-30;
        if (swiglu) {
          double uv = 0.0, ua = 0.0;
          fp8_row_f64(m[1], r, xr.data(), &uv, &ua);
          const double gv = ref;
          ref = silu(gv) * uv;
          tol = 1.1 * std::fabs(uv) * fp8_sum_bound(cols, abs_sum) + std::fabs(silu(gv)) * fp8_sum_bound(cols, ua) +
                std::fabs(ref) * (0x1p-8 + 0x1p-20) + 1e-30;
        }
        const std::size_t at = (static_cast<std::size_t>(t) * rows[i] + r) * size;
        const double got = value(all[i].data() + at);
        // Each is within `tol` of the product, so the two are within twice it.
        if (t < 8 && std::fabs(got - value(gemv[i].data() + at)) > 2.0 * tol) ++apart;
        worst = std::max(worst, std::fabs(got - ref) / tol);
        if (std::fabs(got - ref) > tol) ++bad;
      }
    }
  }
  check(bad == 0, "fp8 verify " + what + " within the fp32 accumulation bound of fp64");
  check(apart == 0, "fp8 verify " + what + " within twice that bound of the 8-token GEMV");
  // Each token as in the 64-token call, in other calls, at other places, alone or beside its segments.
  const auto same = [&](int first, int tokens, int from, int to, const std::string &how) {
    for (int i = from; i < to; ++i) {
      const std::size_t row = static_cast<std::size_t>(rows[i]) * size;
      const std::vector<uint8_t> got = download<uint8_t>(dy[i].p, dy[i].bytes);
      check(std::equal(got.begin(), got.begin() + static_cast<std::ptrdiff_t>(tokens * row),
                       all[i].begin() + static_cast<std::ptrdiff_t>(first * row)),
            "fp8 verify " + what + " x " + std::to_string(tokens) + " from " + std::to_string(first) + how + ": segment " +
                std::to_string(i) + ", each token's bits the 64-token call's");
      check(std::all_of(got.begin() + static_cast<std::ptrdiff_t>(tokens * row), got.end(), [](uint8_t b) { return b == 0xFF; }),
            "fp8 verify " + what + " x " + std::to_string(tokens) + how + ": no byte past the call's tokens");
    }
  };
  const auto poison = [&]() {
    for (DeviceBytes &y : dy) MOE_CUDA(cudaMemset(y.p, 0xFF, y.bytes));
  };
  // GitHub #987: within the GEMV's 8 tokens too.
  for (const auto &[first, tokens] : std::vector<std::pair<int, int>>{{4, 1}, {9, 2}, {20, 5}, {40, 8}, {0, 9}, {3, 12}, {5, 16}, {1, 17}, {11, 24}, {32, 32}, {7, 33}}) {
    poison();
    MOE_RC(call(dx.p, first, tokens, 0, count, nullptr));
    MOE_CUDA(cudaDeviceSynchronize());
    same(first, tokens, 0, count, "");
  }
  for (int i = 0; count > 1 && i < count; ++i) {
    poison();
    MOE_RC(call(dx.p, 2, 20, i, i + 1, nullptr));
    MOE_CUDA(cudaDeviceSynchronize());
    same(2, 20, i, i + 1, " alone");
  }
  // Behind a late producer of x, the outputs read back by the launch's own dependents.
  cudaStream_t st = nullptr;
  MOE_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  DeviceBytes late(dx.bytes);
  std::vector<DeviceBytes> got;
  for (const DeviceBytes &y : dy) got.emplace_back(y.bytes);
  for (const bool graph : {false, true}) {
    for (DeviceBytes &g : got) MOE_CUDA(cudaMemset(g.p, 0, g.bytes));
    MOE_CUDA(cudaDeviceSynchronize());
    if (graph) MOE_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    MOE_CUDA(cudaMemsetAsync(late.p, 0xFF, late.bytes, st));
    for (DeviceBytes &y : dy) MOE_CUDA(cudaMemsetAsync(y.p, 0xFF, y.bytes, st));
    late_producer<<<8, 256, 0, st>>>(dx.as<uint16_t>(), late.as<uint16_t>(), late.bytes / 2, kLateNs);
    MOE_CUDA(cudaGetLastError());
    MOE_RC(call(late.p, 0, kMost, 0, count, st));
    for (int i = 0; i < count; ++i) launch_dependent_copy(dy[i].p, got[i].p, got[i].bytes, st, true);
    if (graph) {
      cudaGraph_t captured = nullptr;
      MOE_CUDA(cudaStreamEndCapture(st, &captured));
      cudaGraphExec_t exec = nullptr;
      MOE_CUDA(cudaGraphInstantiate(&exec, captured, 0));
      MOE_CUDA(cudaGraphLaunch(exec, st));
      MOE_CUDA(cudaStreamSynchronize(st));
      MOE_CUDA(cudaGraphExecDestroy(exec));
      MOE_CUDA(cudaGraphDestroy(captured));
    }
    MOE_CUDA(cudaStreamSynchronize(st));
    for (int i = 0; i < count; ++i) {
      check(download<uint8_t>(got[i].p, got[i].bytes) == all[i],
            "fp8 verify " + what + (graph ? " (graph)" : " (eager)") + ": segment " + std::to_string(i) + " behind a late producer of x");
    }
  }
  MOE_CUDA(cudaStreamDestroy(st));
  std::printf("  verify %s: worst error %.2f of bound, %d over; eleven widths and places, the bits of the 64-token call; behind a late x\n",
              what.c_str(), worst, bad);
}

void verify_refusals() {
  if (ignis_fp8_linear_verify_here() == 0) return;
  DeviceBytes b(1 << 20);
  const auto refused = [&](const char *what, const ignis_fp8_segment &s, uint32_t count, uint32_t cols, const void *x, uint32_t tokens,
                           const char *reason) {
    const int32_t rc = ignis_fp8_linear_verify(&s, count, cols, x, tokens, 0, nullptr);
    const std::string message = ignis_fp8_linear_last_error();
    check(rc != 0 && message.find(reason) != std::string::npos, std::string("fp8 verify: ") + what + " refused, got " + message);
  };
  const ignis_fp8_segment ok{b.p, 16, b.p};
  refused("no token", ok, 1, 512, b.p, 0, "1..64 tokens");
  refused("65 tokens", ok, 1, 512, b.p, 65, "1..64 tokens");
  refused("576 columns", ok, 1, 576, b.p, 16, "multiple of 512");
  refused("no segment", ok, 0, 512, b.p, 16, "segments");
  refused("24 rows", {b.p, 24, b.p}, 1, 512, b.p, 16, "multiple of 16");
  refused("a NULL weight", {nullptr, 16, b.p}, 1, 512, b.p, 16, "NULL pointer");
  refused("an unaligned x", ok, 1, 512, b.as<char>() + 2, 16, "16-byte aligned");
}

// GitHub #956 (the review of spec #954): the bytes of `pattern` over the stack below the caller, so a
// frame the next call builds there reads them wherever it writes nothing (a struct's padding).
__noinline__ void poison_stack(unsigned char pattern) {
  volatile unsigned char block[64 * 1024];
  for (std::size_t i = 0; i < sizeof(block); ++i) block[i] = pattern;
}

// GitHub #956 (the review of spec #954): the persistent form's call captured twice, the stack below it
// holding other bytes each time, gives two graphs prefill_graph.cu's graph_difference finds the same:
// every argument byte of its launch is the call's, as the prefill graphs' readiness check (a chunk's exec
// readied ahead held to the chunk's own capture) needs. Its argument once held four bytes of padding,
// which the launch's copy carried from whatever the stack held.
void persistent_captures_alike(const std::vector<int> &rows, int cols, int tokens, const std::string &what) {
  if (ignis_fp8_linear_tiled_here() == 0) {
    std::printf("  persistent captures %s: no image of the form\n", what.c_str());
    return;
  }
  cudaStream_t st = nullptr;
  MOE_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  DeviceBytes dx(static_cast<size_t>(tokens) * cols * 2);
  std::vector<DeviceBytes> dw, dy;
  std::vector<ignis_fp8_segment> segments;
  for (const int r : rows) {
    dw.emplace_back(ignis_fp8_payload_bytes(r, cols));
    dy.emplace_back(static_cast<size_t>(tokens) * r * 2);
  }
  for (std::size_t i = 0; i < rows.size(); ++i) segments.push_back({dw[i].p, static_cast<uint32_t>(rows[i]), dy[i].p});
  cudaGraph_t graphs[2] = {nullptr, nullptr};
  const unsigned char patterns[2] = {0x00, 0xFF};
  for (int i = 0; i < 2; ++i) {
    MOE_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    poison_stack(patterns[i]);
    const int32_t rc = ignis_fp8_linear_persistent(segments.data(), static_cast<uint32_t>(rows.size()), cols, dx.p, tokens, st);
    MOE_CUDA(cudaStreamEndCapture(st, &graphs[i]));
    MOE_RC(rc);
  }
  const std::string difference = ignis::flash_next::graph_difference(graphs[0], graphs[1]);
  check(difference.empty(), "fp8 persistent captures " + what + ": the same call captured twice differs: " + difference);
  for (cudaGraph_t g : graphs) MOE_CUDA(cudaGraphDestroy(g));
  MOE_CUDA(cudaStreamDestroy(st));
  if (difference.empty()) {
    std::printf("  persistent captures %s x %d: the call captured twice over other stack bytes, the same graph\n",
                what.c_str(), tokens);
  }
}

// Words of `a` and `b` that differ, added to *count.
__global__ void count_differing_words(const uint32_t *a, const uint32_t *b, size_t words, unsigned long long *count) {
  unsigned long long n = 0;
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < words; i += gridDim.x * static_cast<size_t>(blockDim.x)) {
    n += a[i] != b[i] ? 1 : 0;
  }
  if (n != 0) atomicAdd(count, n);
}

// GitHub #956 (the review of spec #954): a prefill's persistent products `iterations` times on one
// stream (GDN's qkv|z|a|b and the attention's q|k|v on one x, the out projection on another), each
// iteration's x written first by a copy that waits 0, 20 or 40 us, from one of two inputs in turn; every
// output compared on the card with the portable form's on that input. A multiplying warp once gave its
// stage back before its last ldmatrix of it had landed, and the loader's next boxes overwrote the rows
// under the read: one warp's 16 tokens x 32 outputs wrong, about 2 to 9 times in 7,000 iterations, in
// all 6 runs of that kernel (as a dependent, plainly, with PDL off), almost all in qkv|z|a|b. A race:
// this arm, red on that kernel in every run seen, cannot promise to be red in every one.
void persistent_back_to_back(const std::vector<int> &qkvzab, const std::vector<int> &qkv, int out_rows, int cols, int out_cols,
                             int tokens, int iterations) {
  if (ignis_fp8_linear_tiled_here() == 0) {
    std::printf("  persistent back to back: no image of the form\n");
    return;
  }
  struct Call {
    std::vector<int> rows;
    int cols;
  };
  const std::vector<Call> calls = {{qkvzab, cols}, {qkv, cols}, {{out_rows}, out_cols}};
  cudaStream_t st = nullptr;
  MOE_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  // Each width's x and its two inputs.
  DeviceBytes xa_in(static_cast<size_t>(tokens) * cols * 2), xb_in(xa_in.bytes), xa(xa_in.bytes);
  DeviceBytes oa_in(static_cast<size_t>(tokens) * out_cols * 2), ob_in(oa_in.bytes), xo(oa_in.bytes);
  device_hash(xa_in, 0, 9561, true);
  device_hash(xb_in, 0, 9562, true);
  device_hash(oa_in, 0, 9563, true);
  device_hash(ob_in, 0, 9564, true);
  std::vector<std::vector<DeviceBytes>> w(calls.size()), y(calls.size()), ref[2] = {decltype(y)(calls.size()), decltype(y)(calls.size())};
  std::vector<std::vector<ignis_fp8_segment>> segments(calls.size());
  for (std::size_t c = 0; c < calls.size(); ++c) {
    const int k = calls[c].cols;
    const void *in[2] = {k == cols ? xa_in.p : oa_in.p, k == cols ? xb_in.p : ob_in.p};
    for (std::size_t i = 0; i < calls[c].rows.size(); ++i) {
      const int r = calls[c].rows[i];
      w[c].emplace_back(ignis_fp8_payload_bytes(r, k));
      device_hash(w[c].back(), static_cast<size_t>(r) * k, static_cast<uint32_t>(9570 + 16 * c + i), false);
      y[c].emplace_back(static_cast<size_t>(tokens) * r * 2);
      for (int h = 0; h < 2; ++h) {
        ref[h][c].emplace_back(y[c].back().bytes);
        MOE_RC(ignis_fp8_linear_portable(w[c][i].p, r, k, in[h], tokens, ref[h][c][i].p, IGNIS_FP8_Y_BF16, nullptr));
      }
      segments[c].push_back({w[c][i].p, static_cast<uint32_t>(r), y[c][i].p});
    }
  }
  DeviceBytes count(sizeof(unsigned long long));
  MOE_CUDA(cudaMemset(count.p, 0, count.bytes));
  MOE_CUDA(cudaDeviceSynchronize());
  for (int it = 0; it < iterations; ++it) {
    const int h = it & 1;
    LateCopies copies{};
    copies.src[0] = (h == 0 ? xa_in : xb_in).as<uint16_t>();
    copies.dst[0] = xa.as<uint16_t>();
    copies.n[0] = xa.bytes / 2;
    copies.src[1] = (h == 0 ? oa_in : ob_in).as<uint16_t>();
    copies.dst[1] = xo.as<uint16_t>();
    copies.n[1] = xo.bytes / 2;
    copies.count = 2;
    late_copies<<<170, 256, 0, st>>>(copies, (it % 3) * 20000ull);
    MOE_CUDA(cudaGetLastError());
    for (std::size_t c = 0; c < calls.size(); ++c) {
      MOE_RC(ignis_fp8_linear_persistent(segments[c].data(), static_cast<uint32_t>(segments[c].size()), calls[c].cols,
                                         calls[c].cols == cols ? xa.p : xo.p, tokens, st));
    }
    for (std::size_t c = 0; c < calls.size(); ++c) {
      for (std::size_t i = 0; i < segments[c].size(); ++i) {
        count_differing_words<<<340, 256, 0, st>>>(y[c][i].as<uint32_t>(), ref[h][c][i].as<uint32_t>(), y[c][i].bytes / 4,
                                                    static_cast<unsigned long long *>(count.p));
      }
    }
  }
  MOE_CUDA(cudaStreamSynchronize(st));
  MOE_CUDA(cudaGetLastError());
  const unsigned long long differing = download<unsigned long long>(count.p, 1)[0];
  check(differing == 0, "fp8 persistent back to back: " + std::to_string(differing) + " words of " +
                            std::to_string(iterations) + " iterations differ from the portable form");
  MOE_CUDA(cudaStreamDestroy(st));
  if (differing == 0) {
    std::printf("  persistent back to back x %d: %d iterations of GDN qkv|z|a|b, q|k|v and out behind a copy of x, "
                "every output the portable form's bytes\n", tokens, iterations);
  }
}

// This model's decode GEMVs, each behind a late producer.
void dependent_shapes() {
  const int h = kGeometry.hidden, inter = kGeometry.intermediate;
  const bool qwen4 = h == 2048;
  const int q = qwen4 ? 8192 : 12288, o_cols = qwen4 ? 4096 : 6144;
  const int conv = qwen4 ? 8192 : 10240, value = qwen4 ? 4096 : 6144, heads = qwen4 ? 32 : 48;
  dependent_window();
  // GitHub #956, round 3: the persistent form behind a late producer of x and its weights.
  persistent_dependent({conv, value, heads, heads}, h, 300, "GDN qkv|z|a|b");
  persistent_dependent({h}, o_cols, 2048, "GDN out");
  persistent_captures_alike({conv, value, heads, heads}, h, 2048, "GDN qkv|z|a|b");
  persistent_captures_alike({h}, o_cols, 8192, "GDN out");
  if (qwen4) persistent_back_to_back({conv, value, heads, heads}, {q, 512, 512}, h, h, o_cols, 8192, 7000);  // where it raced
  // One linear of [rows][cols] into BF16 (or fp32) y.
  const auto linear_case = [&](const std::string &what, int rows, int cols, uint32_t f32) {
    const Fp8Matrix m = make_fp8(static_cast<uint32_t>(7100 + rows + cols), rows, cols, 0.004f);
    auto w = std::make_shared<DeviceBytes>(m.payload.size());
    upload(*w, m.payload);
    const std::size_t per = static_cast<std::size_t>(rows) * (f32 != 0 ? 4 : 2);
    auto y = std::make_shared<DeviceBytes>(per * IGNIS_FP8_GEMV_MAX_TOKENS);
    DependentCase c;
    c.what = what;
    c.cols = cols;
    c.run = [=](int tokens, const void *x, cudaStream_t st) {
      MOE_RC(ignis_fp8_linear(w->p, rows, cols, x, tokens, y->p, f32, st));
    };
    c.reference = [=](int tokens, const void *x) {
      const ignis_fp8_segment one{w->p, static_cast<uint32_t>(rows), y->p};
      MOE_RC(ignis_fp8_linear_grouped(&one, 1, cols, x, tokens, f32, nullptr));
    };
    c.outs = {{y->p, per}};
    dependent_case(c);
  };
  // Segments of `rows` over `cols` in one grouped paired call.
  const auto grouped_case = [&](const std::string &what, const std::vector<int> &rows, int cols) {
    std::vector<std::shared_ptr<DeviceBytes>> w, y;
    DependentCase c;
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const Fp8Matrix m = make_fp8(static_cast<uint32_t>(7300 + 16 * i + cols), rows[i], cols, 0.004f);
      w.push_back(std::make_shared<DeviceBytes>(m.payload.size()));
      upload(*w.back(), m.payload);
      y.push_back(std::make_shared<DeviceBytes>(static_cast<std::size_t>(rows[i]) * 2 * IGNIS_FP8_GEMV_MAX_TOKENS));
      c.outs.push_back({y.back()->p, static_cast<std::size_t>(rows[i]) * 2});
    }
    const auto segments = [=]() {
      std::vector<ignis_fp8_segment> s;
      for (std::size_t i = 0; i < rows.size(); ++i) s.push_back({w[i]->p, static_cast<uint32_t>(rows[i]), y[i]->p});
      return s;
    };
    const auto count = static_cast<uint32_t>(rows.size());
    c.what = what;
    c.cols = cols;
    c.run = [=](int tokens, const void *x, cudaStream_t st) {
      MOE_RC(ignis_fp8_linear_grouped_paired(segments().data(), count, cols, x, tokens, 0, st));
    };
    c.reference = [=](int tokens, const void *x) {
      MOE_RC(ignis_fp8_linear_grouped(segments().data(), count, cols, x, tokens, 0, nullptr));
    };
    dependent_case(c);
  };
  linear_case("indexer [640][" + std::to_string(h) + "]", 640, h, 0);
  grouped_case("q|k|v", {q, 512, 512}, h);
  grouped_case("GDN", {conv, value, heads, heads}, h);
  linear_case("o_proj [" + std::to_string(h) + "][" + std::to_string(o_cols) + "]", h, o_cols, 0);
  // The shared expert: gate|up into h, then down from h into fp32, each a dependent of the one before.
  {
    const Fp8Matrix g = make_fp8(7500, inter, h, 0.004f), u = make_fp8(7501, inter, h, 0.004f);
    const Fp8Matrix d = make_fp8(7502, h, inter, 0.004f);
    auto dg = std::make_shared<DeviceBytes>(g.payload.size()), du = std::make_shared<DeviceBytes>(u.payload.size());
    auto dd = std::make_shared<DeviceBytes>(d.payload.size());
    upload(*dg, g.payload);
    upload(*du, u.payload);
    upload(*dd, d.payload);
    auto hb = std::make_shared<DeviceBytes>(static_cast<std::size_t>(inter) * 2 * IGNIS_FP8_GEMV_MAX_TOKENS);
    auto y = std::make_shared<DeviceBytes>(static_cast<std::size_t>(h) * 4 * IGNIS_FP8_GEMV_MAX_TOKENS);
    DependentCase c;
    c.what = "shared gate|up then down";
    c.cols = h;
    c.run = [=](int tokens, const void *x, cudaStream_t st) {
      MOE_RC(ignis_fp8_linear_swiglu(dg->p, du->p, inter, h, x, tokens, hb->p, st));
      MOE_RC(ignis_fp8_linear(dd->p, h, inter, hb->p, tokens, y->p, 1, st));
    };
    c.reference = [=](int tokens, const void *x) {
      MOE_RC(ignis_fp8_linear_swiglu_one_row(dg->p, du->p, inter, h, x, tokens, hb->p, nullptr));
      const ignis_fp8_segment one{dd->p, static_cast<uint32_t>(h), y->p};
      MOE_RC(ignis_fp8_linear_grouped(&one, 1, inter, hb->p, tokens, 1, nullptr));
    };
    c.outs = {{hb->p, static_cast<std::size_t>(inter) * 2}, {y->p, static_cast<std::size_t>(h) * 4}};
    dependent_case(c);
  }
}

}  // namespace

int main() {
  int devices = 0;
  MOE_CUDA(cudaGetDeviceCount(&devices));
  MOE_RC(ignis_fp8_linear_prepare());
  std::printf("FP8 row-scale linear (E4M3 + BF16 row scale), BF16 activations, fp32 accumulation\n");
  for (int tokens : {1, 3, 8, 9, 200, 2048}) linear_arm(kGeometry.intermediate, kGeometry.hidden, tokens, tokens % 2 == 1);
  for (int tokens : {1, 8, 129, 1000}) linear_arm(kGeometry.hidden, kGeometry.intermediate, tokens, true);
  for (int tokens : {2, 300}) linear_arm(48, 2560, tokens, false);
  // GitHub #341: the 27B's exception shapes, on both routes.
  for (int tokens : {8, 9, 128, 200}) linear_arm(5120, 6144, tokens, tokens % 2 == 0);
  for (int tokens : {1, 9, 128}) linear_arm(6144, 5120, tokens, false);
  for (int tokens : {1, 3, 8, 64, 1024}) swiglu_arm(tokens);
  for (int tokens : {1, 2, 3, 5, 8}) grouped_arm(tokens, tokens == 3);
  for (int tokens : {1, 3, 8, 9, 200}) linear_add_arm(tokens);
  // GitHub #678: the paired form at the 27B's q | k | gate | v [14336][5120] and at the widths a
  // lane's chunks take past or up to a row's end: Flash-Next GDN's four projections at 2560, and one
  // segment at 640, 4096 and 6144 columns.
  paired_arm({6144, 1024, 6144, 1024}, 5120, "q|k|gate|v [14336][5120]");
  paired_arm({10240, 6144, 48, 48}, kGeometry.hidden, "GDN [16480][2560]");
  paired_arm({2560}, 640, "[2560][640]");
  paired_arm({512}, 4096, "[512][4096]");
  paired_arm({5120}, 6144, "[5120][6144]");
  // GitHub #819: the grouped projections of Flash-Next's and Qwen4-35B-A3B's decode rounds (GDN's four,
  // QSA's three) and their one-segment widths on the sized kernels (2048, 2560, 4096 columns; the
  // shared expert's down projection at 512 and 640).
  paired_arm({10240, 6144, 48, 48}, 2560, "Flash-Next GDN [16480][2560]");
  paired_arm({8192, 4096, 32, 32}, 2048, "Qwen4 GDN [12352][2048]");
  paired_arm({12288, 512, 512}, 2560, "Flash-Next q|k|v [13312][2560]");
  paired_arm({8192, 512, 512}, 2048, "Qwen4 q|k|v [9216][2048]");
  paired_arm({2048}, 4096, "[2048][4096]");
  paired_arm({2048}, 512, "[2048][512]");
  paired_refusal();
  // ignis_fp8_linear's and ignis_fp8_linear_swiglu's GEMV route: this model's shared expert (gate
  // and up over hidden, down over the intermediate), its out projections (6144 / 4096 columns),
  // the 27B's 5120-wide rows, and widths the paired form leaves to the one-row route.
  paired_route_arm(kGeometry.intermediate, kGeometry.hidden, false, true, "shared up");
  paired_route_arm(kGeometry.hidden, kGeometry.intermediate, false, true, "shared down");
  paired_route_arm(kGeometry.hidden, 6144, false, true, "[hidden][6144]");
  paired_route_arm(kGeometry.hidden, 4096, false, true, "[hidden][4096]");
  paired_route_arm(1024, 5120, false, true, "[1024][5120]");
  // Rows whose last batch runs past them: 2048 and 1088 columns in the 5-chunk kernel, 3072 and
  // 4032 in the 8-chunk one, whose second batch of 6 holds 0 and 2 chunks of the row; 1088 and 4032
  // end in a chunk only some lanes hold.
  paired_route_arm(256, 2048, false, true, "[256][2048]");
  paired_route_arm(128, 1088, false, true, "[128][1088]");
  paired_route_arm(256, 3072, false, true, "[256][3072]");
  paired_route_arm(128, 4032, false, true, "[128][4032]");
  paired_route_arm(64, 7168, false, false, "[64][7168]");
  paired_route_arm(kGeometry.intermediate, kGeometry.hidden, true, true, "shared gate|up");
  paired_route_arm(256, 640, true, false, "[256][640]");
  paired_route_arm(256, 3072, true, false, "[256][3072]");
  dependent_shapes();
  quantize_arm(64, 5120);
  quantize_arm(16, 6144);
  quantize_arm(3, 2560);
  tiled_shapes();
  // GitHub #983: a Qwen4-35B-A3B verify round's products.
  verify_arm({8192, 4096, 32, 32}, 2048, false, false, "GDN [12352][2048]");
  verify_arm({8192, 512, 512}, 2048, false, false, "q|k|v [9216][2048]");
  verify_arm({2048}, 4096, false, false, "out [2048][4096]");
  verify_arm({640}, 2048, false, false, "indexer [640][2048]");
  verify_arm({512}, 2048, false, true, "shared gate|up [512][2048]");
  verify_arm({2048}, 512, true, false, "shared down [2048][512]");
  verify_refusals();
  routes_switch();
  if (g_failed != 0) {
    std::fprintf(stderr, "test_fp8_linear: %d failure(s)\n", g_failed);
    return 1;
  }
  std::printf("test_fp8_linear: OK\n");
  return 0;
}
