// The Flash-Next QSA indexer (spec flash-next/04, GitHub #302, slice S3) at real geometry --
// OURS (ADR 0043): hidden 2560 (2048 in the Qwen4-35B-A3B build), 4 query heads of 128 and one key head, compress 4, budget 2048
// (512 blocks), rotary 64 at theta 1e7, against the checkpoint's own Qwen4ExpTextQSAIndexer
// (fixtures/flash_next_indexer/record_indexer.py, which asserted the module's selected-token mask
// equal to its op-for-op re-derivation before writing).
//
// Two sequences of 4100 tokens through the real stages -- kern's FP8 linear for the projection,
// then append_keys, prepare_queries, score, select_blocks -- in the shapes the program runs them:
//   lane 0 (slot 0): prefill chunks [0,1023) [1023,2050) [2050,2051) [2051,4096), so blocks
//                    complete across chunk boundaries from the tail, then decode 4096..4099;
//   lane 1 (slot 1): the TIE sequence (hundreds of blocks score exactly 0 for its recorded rows),
//                    prefill [0,4096) in one call, then decode 4096..4099 beside lane 0;
//   lane 0 again (slot 2): [0,4099) in one call -- its block keys and tail must equal slot 0's
//                    after decode 4098 bit for bit, and its rows 4096..4098 select what decode did.
//
// Checked:
// - the projection is the exact sum (the fixture's inputs make every fp32 partial sum exact), so
//   the indexer's own arithmetic is all that is compared;
// - block keys (all 1025 of both lanes) and queries of the recorded rows against the module's,
//   element by element within the bound ElementCheck derives (one BF16 ulp, plus the rotary
//   pair's carry for rope dims);
// - scores of the recorded rows against the module's, each within the bound score_bound derives
//   from the actual query and key differences and fp32 accumulation;
// - selection: every recorded row's blocks equal the MODULE's own selection except at DOCUMENTED
//   TIES: a block in one set and not the other must score within the two blocks' bounds of the
//   module's k-th block (an exact tie, the zero scores relu makes, is a zero gap); rows with at
//   most 512 blocks list every visible token; the tail tokens follow the blocks;
// - the tie rule exactly: every sparse row's selection equals "the k largest of OUR scores,
//   lowest block index first among equal ones" recomputed on the host from the downloaded scores;
// - the wave driver (select) writes what the staged calls wrote; a dense call (max_visible <=
//   2051) sets Selection::dense and writes nothing;
// - a decode call captured in a CUDA graph and replayed equals its eager run;
// - GitHub #986: a verify call of several lanes, every lane in one launch a stage (score's tile a lane), against
//   a lane at a time: every score row, token and count bit for bit, the wave driver in three launches;
// - the checks bite: a block key roped one block late (positions shifted by 4 into a spare slot)
//   and a query roped one position late (a shifted batch) each fail the element check;
// - fn_indexer_select, the program's entry point, on a real seq pool with indexer sections
//   (attention layer 1 of 2, its arena exactly fn_indexer_select_scratch_bytes): a dense chunk
//   [0, 2000) sets Selection::dense, then the sparse chunk [2000, 4096) selects what the stages'
//   one-shot run selected, and the pool's layer-1 section holds the stages' block keys;
// - GitHub #306: the decode score's own kernel (16-byte key staging, a capped grid striding over
//   the visible blocks) gives the unfused kernel's scores bit for bit (synthetic keys, up to
//   75,001 blocks a row);
// - GitHub #931: the prompt route (Batch::indexer_mma, the scores on BF16 tensor cores) on both
//   sparse prefill calls: the recorded rows hold the module's scores within the bound of the
//   route's accumulation (kMmaAcc) and its selection but at documented ties, the wave driver
//   selects what the staged stages do, and every row holds the CUDA cores' route -- scores within
//   both routes' bound, no column past a row's blocks written, the selections equal but at
//   near-ties, whose count is printed (the routes' near-tie report). The same at length on
//   synthetic keys (prompt_route_at_length): two lanes past 20,000 tokens on a page table whose
//   unused entries fault, the scores the same bits under other cuts and grids, and a decode-shaped
//   call kept on the CUDA cores' route under the flag. The sections above run the CUDA cores'
//   route, the oracle. GitHub #926, the full-rate rule (kernel/src/full_rate.h): the prompt route
//   runs from compute capability 12.0, so on an older card these arms check that the route is
//   refused by name and the CUDA cores' route runs alone.
//
// ADR 0006 / docs/agents/testing.md: no SKIP_RETURN_CODE; a missing GPU fails.

#include "../src/flash_next/fusion.h"
#include "../src/flash_next/indexer.h"
#include "../src/full_rate.h"
#include "../src/launch_plan.h"

#include "ignis_moe.h"
#include "ignis_seq_internal.h"
#include "flash_next_test_geometry.h"
#include "indexer_digest.cuh"
#include "moe_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <vector>

using namespace moe_test;
namespace fn = ignis::flash_next;
namespace ix = ignis::flash_next::indexer;

namespace {

// GitHub #926: whether this card runs the prompt route (full_rate.h: compute capability 12.0 and up).
bool g_tensor_cores = false;

constexpr int kHidden = test_geometry::kHidden;
constexpr int kHeads = 4;
constexpr int kHd = 128;
constexpr int kQk = (kHeads + 1) * kHd;
constexpr int kT = 4100;
constexpr int kBlockTopk = 512;
constexpr int kWidth = 2051;
constexpr int kSlots = 4;  // lane 0 chunked, lane 1, lane 0 one-shot, the mutation arm
constexpr int kLogicalPages = 72;
constexpr int kPhysicalPages = kSlots * kLogicalPages;
constexpr int kRotary = 64;

constexpr uint32_t kCodes = 0x1D00, kScale = 0x1D01, kQNorm = 0x1D02, kKNorm = 0x1D03;
constexpr uint32_t kX0 = 0x1D10, kX1 = 0x1D11, kXQ = 0x1D12;

#define IX_OK(expr)                                                                                \
  do {                                                                                             \
    const ix::Status st_ = (expr);                                                                 \
    if (st_ != nullptr) {                                                                          \
      std::fprintf(stderr, "FATAL: %s: %s\n", #expr, st_);                                         \
      std::exit(EXIT_FAILURE);                                                                     \
    }                                                                                              \
  } while (0)

fn::Geometry geometry() {
  fn::Geometry g;
  g.hidden = kHidden;
  g.head_dim = 256;
  g.rotary_dim = 64;
  g.indexer_heads = kHeads;
  g.indexer_head_dim = kHd;
  g.indexer_kv_heads = 1;
  g.compress_ratio = 4;
  g.indexer_budget = 2048;
  g.rms_norm_eps = 1e-6F;
  return g;
}

// record_indexer.py's synthetic weights: FP8 codes of magnitude 0.125..1.875, power-of-two row
// scales, (1 + w) norm weights on a 1/128 grid.
struct Weights {
  std::vector<uint8_t> payload;
  std::vector<double> code_value;
  std::vector<double> scale;
  std::vector<uint16_t> q_norm, k_norm;
};

Weights make_weights() {
  Weights w;
  const std::size_t codes = static_cast<std::size_t>(kQk) * kHidden;
  const std::size_t scale_at = (codes + 255) / 256 * 256;
  w.payload.assign(scale_at + kQk * 2, 0);
  w.code_value.resize(codes);
  for (std::size_t i = 0; i < codes; ++i) {
    const uint32_t h = hash_u32(kCodes, i);
    const uint8_t c = static_cast<uint8_t>((((h >> 5) & 1U) << 7) | ((4U + (h & 3U)) << 3) | ((h >> 2) & 7U));
    w.payload[i] = c;
    w.code_value[i] = e4m3_to_f32(c);
  }
  w.scale.resize(kQk);
  for (int r = 0; r < kQk; ++r) {
    const float s = std::ldexp(1.0F, -static_cast<int>(2 + hash_u32(kScale, r) % 4));
    const uint16_t b = f32_to_bf16(s);
    std::memcpy(&w.payload[scale_at + 2 * static_cast<std::size_t>(r)], &b, 2);
    w.scale[r] = s;
  }
  for (int d = 0; d < kHd; ++d) {
    w.q_norm.push_back(f32_to_bf16(static_cast<float>(static_cast<int>(hash_u32(kQNorm, d) % 65) - 32) / 128.0F));
    w.k_norm.push_back(f32_to_bf16(static_cast<float>(static_cast<int>(hash_u32(kKNorm, d) % 65) - 32) / 128.0F));
  }
  return w;
}

void grid_token(uint32_t stream, int t, uint16_t *out) {
  for (int c = 0; c < kHidden; ++c) {
    const uint32_t h = hash_u32(stream, static_cast<uint64_t>(t) * kHidden + c);
    out[c] = f32_to_bf16(static_cast<float>(static_cast<int>(h % 17) - 8) / 16.0F);
  }
}

// The fixture's per-row record.
struct Row {
  int lane = 0, position = 0;
  std::vector<uint16_t> q;              // [4][128] BF16, the module's
  std::vector<float> scores;            // [blocks], the module's
  std::vector<int32_t> module_select;  // ascending blocks the module's own mask keeps
};

// One BF16 ulp at |v| (the smallest normal's below it).
double ulp_bf16(double v) {
  const double a = std::fabs(v);
  return a < 0x1p-126 ? 0x1p-133 : std::ldexp(1.0, std::ilogb(a) - 7);
}

// A 128-wide normed + roped row (a query head or a block key) against the module's, element by
// element. The one step whose arithmetic differs from torch's is the RMSNorm's fp32 sum of
// squares (another order), so a normed value x may land one BF16 ulp away; the pooled mean of
// four BF16 values in fp32 is exact either way. A dimension past the rotary 64 is that x: one
// ulp. A rotary dimension is bf16(bf16(x1 c) + bf16(-+x2 s)) for its pair (x1, x2): a product
// moves by at most ulp(x) from x, ulp(x) more if c or s (fp32 cos/sin rounded to BF16) sits on the
// other side of a BF16 rounding boundary, and ulp(x) from its own rounding; the sum by those two
// terms plus both sides' final rounding (ulp(y), and ulp(r) for a cancelling sum that grew), so
// |diff| <= 6 ulp(r) + ulp(y), r = |(y1, y2)| = |(x1, x2)| (the rotation keeps the pair's norm).
// That bound is what lets a near-zero rotary output -- torch's cancelling sum, hundreds of the
// output's own ulps away after a one-ulp input difference -- pass. A rope angle off by more than
// ~0.05 rad (one position on the first seven pairs, one block on the first ten) fails it.
struct ElementCheck {
  std::size_t exact = 0, total = 0, violations = 0;
  // Dimensions [first_dim, 128) of each row.
  void add(const uint16_t *got, const uint16_t *want, std::size_t n, int first_dim = 0) {
    for (std::size_t r = 0; r < n; r += kHd) {
      for (int i = first_dim; i < kHd; ++i) {
        const double w = bf16_to_f32(want[r + i]);
        double bound = ulp_bf16(w);
        if (i < kRotary) {
          const int pair = i % (kRotary / 2);
          const double y1 = bf16_to_f32(want[r + pair]), y2 = bf16_to_f32(want[r + pair + kRotary / 2]);
          bound += 6.0 * ulp_bf16(std::sqrt(y1 * y1 + y2 * y2));
        }
        exact += got[r + i] == want[r + i];
        violations += !(std::fabs(bf16_to_f32(got[r + i]) - w) <= bound);
        ++total;
      }
    }
  }
};

// The bound on |our score - the module's| for one block: the first-order effect of the actual
// differences of the queries (dq) and the key (dk), |dq| |k| + |q| |dk| + |dq| |dk| over the four
// heads (relu moves no score further than its argument), plus both sides' fp32 accumulation --
// 128 exact BF16 products summed in any order, at most 127 u sum|q k| each, u = 2^-24 -- and the
// relu sum and scale (5 u of the score), all divided by sqrt(128) like the score. `ours_acc` is our
// side's accumulation coefficient: 127 u summed in order, kMmaAcc on the tensor cores (GitHub #931).
constexpr double kOrderAcc = 127.0 * 0x1p-24;
// GitHub #931: one m16n8k16 instruction adds its 16 exact BF16 products and its accumulator input
// in the tensor core's own order, each addend losing at most 2^-23 of the step's largest (truncation
// to fp32's 24 bits; bench_mma_peak's accumulation probes measure what a card keeps), and rounds its
// result once: a step adds at most 17 * 2^-23 + 2^-24 = 35 u of the absolute sums it holds, and the
// 128 dimensions are 8 steps, so at most 8 * 35 u = 280 u sum|q k|.
constexpr double kMmaAcc = 280.0 * 0x1p-24;
double score_bound(const uint16_t *q_ours, const uint16_t *q_mod, const uint16_t *k_ours, const uint16_t *k_mod,
                   double score, double ours_acc = kOrderAcc) {
  double first = 0.0, terms = 0.0;
  for (int h = 0; h < kHeads; ++h) {
    for (int dd = 0; dd < kHd; ++dd) {
      const double qm = bf16_to_f32(q_mod[h * kHd + dd]), km = bf16_to_f32(k_mod[dd]);
      const double dq = std::fabs(bf16_to_f32(q_ours[h * kHd + dd]) - qm);
      const double dk = std::fabs(bf16_to_f32(k_ours[dd]) - km);
      first += dq * std::fabs(km) + std::fabs(qm) * dk + dq * dk;
      terms += std::fabs(qm * km);
    }
  }
  return (first + (kOrderAcc + ours_acc) * terms) / std::sqrt(static_cast<double>(kHd)) + 5.0 * 0x1p-24 * std::fabs(score);
}

// The documented rule on a score row: the k largest, ties by lowest block index; ascending.
std::vector<int32_t> rule(const std::vector<float> &s, int k) {
  std::vector<int32_t> order(s.size());
  for (std::size_t i = 0; i < s.size(); ++i) order[i] = static_cast<int32_t>(i);
  std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
    const float sa = s[a] > 0.0F ? s[a] : 0.0F, sb = s[b] > 0.0F ? s[b] : 0.0F;
    return sa > sb;
  });
  order.resize(k);
  std::sort(order.begin(), order.end());
  return order;
}

// What the recorded rows add up to.
struct Stats {
  int rows_checked = 0;
  int documented_ties = 0;       // blocks in one selection and not the other
  double worst_score = 0.0;      // the largest |our score - the module's| / its bound
  ElementCheck queries;
};

constexpr std::size_t kPayloadBytes = (static_cast<std::size_t>(kQk) * kHidden + 255) / 256 * 256 + kQk * 2;
constexpr int32_t kScoreStride = 2048;  // the decode calls' bound: max_visible 8192 / 4

struct Device {
  DeviceBytes w{kPayloadBytes};
  DeviceBytes q_norm{kHd * 2}, k_norm{kHd * 2};
  DeviceBytes xin{static_cast<std::size_t>(kT) * kHidden * 2};
  DeviceBytes qk{static_cast<std::size_t>(kT) * kQk * 2};
  DeviceBytes q{static_cast<std::size_t>(kT) * kHeads * kHd * 2};
  DeviceBytes scores{static_cast<std::size_t>(kT) * kScoreStride * 4};
  DeviceBytes tok_a{static_cast<std::size_t>(kT) * kWidth * 4}, tok_b{static_cast<std::size_t>(kT) * kWidth * 4};
  DeviceBytes cnt_a{kT * 4}, cnt_b{kT * 4};
  DeviceBytes tables{kPhysicalPages * 4};
  DeviceBytes keys{static_cast<std::size_t>(kPhysicalPages) * 16 * kHd * 2};
  DeviceBytes tail{static_cast<std::size_t>(kSlots) * 3 * kHd * 2};
  DeviceBytes slots{16}, positions{16};
  int32_t score_stride = kScoreStride;
  cudaStream_t stream = nullptr;
};

ix::Paged paged_of(const Device &d) {
  ix::Paged p;
  p.block_tables = d.tables.as<int32_t>();
  p.logical_pages = kLogicalPages;
  p.block_keys = d.keys.as<__nv_bfloat16>();
  p.tail_keys = d.tail.as<__nv_bfloat16>();
  return p;
}

// One call of the program's shape: the projection, the key append, and -- unless dense -- the
// staged selection into tok_a/cnt_a, the wave driver into tok_b/cnt_b, and the two compared.
struct CallResult {
  bool dense = false;
  int rows = 0, max_blocks = 0;
};

CallResult run_call(Device &d, const fn::Geometry &g, const ix::Rope &rope, ninfer::DeviceArena &arena,
                    const std::vector<int32_t> &slots, const std::vector<int32_t> &positions, int tokens,
                    int max_visible, const std::string &what) {
  fn::Batch b;
  b.lanes = static_cast<int32_t>(slots.size());
  b.tokens = tokens;
  b.slots = d.slots.as<int32_t>();
  b.positions = d.positions.as<int32_t>();
  b.max_visible = max_visible;
  MOE_CUDA(cudaMemcpyAsync(d.slots.p, slots.data(), slots.size() * 4, cudaMemcpyHostToDevice, d.stream));
  MOE_CUDA(cudaMemcpyAsync(d.positions.p, positions.data(), positions.size() * 4, cudaMemcpyHostToDevice, d.stream));
  const int rows = b.rows();
  if (ignis_fp8_linear(d.w.p, kQk, kHidden, d.xin.p, rows, d.qk.p, 0, d.stream) != 0) {
    std::fprintf(stderr, "FATAL: ignis_fp8_linear: %s\n", ignis_fp8_linear_last_error());
    std::exit(EXIT_FAILURE);
  }
  const ix::Paged paged = paged_of(d);
  IX_OK(ix::append_keys(g, paged, rope, d.k_norm.p, b, d.qk.p, d.stream));
  CallResult res;
  res.rows = rows;
  res.max_blocks = max_visible / 4;
  fn::Selection sel_b{d.tok_b.as<int32_t>(), d.cnt_b.as<int32_t>()};
  IX_OK(ix::select(g, paged, rope, d.q_norm.p, b, d.qk.p, sel_b, arena, d.stream));
  res.dense = sel_b.dense;
  if (res.dense) {
    MOE_CUDA(cudaStreamSynchronize(d.stream));
    return res;
  }
  IX_OK(ix::prepare_queries(g, rope, d.q_norm.p, b, 0, rows, d.qk.p, d.q.as<__nv_bfloat16>(), d.stream));
  IX_OK(ix::score(g, paged, b, 0, rows, d.q.as<__nv_bfloat16>(), res.max_blocks, d.scores.as<float>(),
                  d.score_stride, d.stream));
  IX_OK(ix::select_blocks(g, b, 0, rows, d.scores.as<float>(), d.score_stride, d.tok_a.as<int32_t>(),
                          d.cnt_a.as<int32_t>(), d.stream));
  MOE_CUDA(cudaStreamSynchronize(d.stream));
  const auto ta = download<int32_t>(d.tok_a.p, static_cast<std::size_t>(rows) * kWidth);
  const auto tb = download<int32_t>(d.tok_b.p, static_cast<std::size_t>(rows) * kWidth);
  const auto ca = download<int32_t>(d.cnt_a.p, rows);
  const auto cb = download<int32_t>(d.cnt_b.p, rows);
  check(ta == tb && ca == cb, what + ": the wave driver's selection differs from the staged one");
  // Rows with at most 512 complete blocks list every visible token, sparse call or not.
  bool dense_rows = true;
  for (int row = 0; row < rows && dense_rows; ++row) {
    const int p = positions[row / tokens] + row % tokens;
    if ((p + 1) / 4 > kBlockTopk) continue;
    dense_rows = ca[row] == p + 1;
    for (int i = 0; i < kWidth && dense_rows; ++i) dense_rows = ta[static_cast<std::size_t>(row) * kWidth + i] == (i <= p ? i : -1);
  }
  check(dense_rows, what + ": a row with at most 512 blocks does not list every visible token");
  return res;
}

std::vector<uint16_t> slot_block_keys(const Device &d, int slot, int blocks) {
  const auto tables = download<int32_t>(d.tables.p, static_cast<std::size_t>(kPhysicalPages));
  std::vector<uint16_t> out(static_cast<std::size_t>(blocks) * kHd);
  for (int b = 0; b < blocks; ++b) {
    const int page = tables[slot * kLogicalPages + (4 * b) / 64];
    const std::size_t at = (static_cast<std::size_t>(page) * 16 + ((4 * b) % 64) / 4) * kHd;
    MOE_CUDA(cudaMemcpy(&out[static_cast<std::size_t>(b) * kHd], d.keys.as<uint16_t>() + at, kHd * 2,
                        cudaMemcpyDeviceToHost));
  }
  return out;
}

// Checks the recorded rows that fall in a sparse call: batch lane l is fixture lane
// fixture_lanes[l] in slot slots[l], its first token at positions[l]; module_keys[lane] are the
// module's block keys of fixture lane `lane`.
void check_rows(const Device &d, const std::vector<Row> &recorded, const std::vector<int> &fixture_lanes,
                const std::vector<int32_t> &slots, const std::vector<int32_t> &positions, int tokens,
                const std::vector<uint16_t> (&module_keys)[2], const std::string &what, Stats *st,
                double ours_acc = kOrderAcc) {
  for (std::size_t l = 0; l < positions.size(); ++l) {
    std::vector<uint16_t> keys;  // this lane's block keys, read once
    for (const Row &rec : recorded) {
      const int t = rec.position - positions[l];
      if (fixture_lanes[l] != rec.lane || t < 0 || t >= tokens) continue;
      const int row = static_cast<int>(l) * tokens + t;
      const std::string tag = what + " lane " + std::to_string(rec.lane) + " row " + std::to_string(rec.position);
      ++st->rows_checked;
      const int blocks = (rec.position + 1) / 4;
      const auto tokens_row = download<int32_t>(d.tok_a.as<int32_t>() + static_cast<std::size_t>(row) * kWidth, kWidth);
      const int32_t count = download<int32_t>(d.cnt_a.as<int32_t>() + row, 1)[0];
      if (blocks <= kBlockTopk) {
        bool ok = count == rec.position + 1;
        for (int i = 0; i < kWidth; ++i) ok = ok && tokens_row[i] == (i <= rec.position ? i : -1);
        check(ok, tag + ": a dense row must list every visible token");
        continue;
      }
      if (keys.empty()) keys = slot_block_keys(d, slots[l], (kT + 3) / 4);
      const uint16_t *mk = module_keys[rec.lane].data();
      // queries
      const auto q = download<uint16_t>(d.q.as<__nv_bfloat16>() + static_cast<std::size_t>(row) * kHeads * kHd, kHeads * kHd);
      st->queries.add(q.data(), rec.q.data(), q.size());
      // scores, each within its derived bound
      const auto s = download<float>(d.scores.as<float>() + static_cast<std::size_t>(row) * d.score_stride, blocks);
      std::vector<double> bound(blocks);
      bool scores_ok = true;
      for (int b = 0; b < blocks; ++b) {
        bound[b] = score_bound(q.data(), rec.q.data(), &keys[static_cast<std::size_t>(b) * kHd],
                               &mk[static_cast<std::size_t>(b) * kHd], rec.scores[b], ours_acc);
        const double dev = std::fabs(static_cast<double>(s[b]) - rec.scores[b]);
        st->worst_score = std::max(st->worst_score, dev / bound[b]);
        scores_ok = scores_ok && dev <= bound[b];
      }
      check(scores_ok, tag + ": a score differs from the module's past its derived bound");
      // the list's shape
      std::vector<int32_t> ours;
      bool shape = count == kBlockTopk * 4 + (rec.position + 1 - blocks * 4);
      for (int i = 0; i < kBlockTopk; ++i) {
        const int32_t b0 = tokens_row[4 * i] / 4;
        for (int j = 0; j < 4; ++j) shape = shape && tokens_row[4 * i + j] == 4 * b0 + j;
        shape = shape && (i == 0 || b0 > ours.back()) && b0 < blocks;
        ours.push_back(b0);
      }
      for (int i = kBlockTopk * 4; i < kWidth; ++i) {
        shape = shape && tokens_row[i] == (i < count ? blocks * 4 + (i - kBlockTopk * 4) : -1);
      }
      check(shape, tag + ": the list is not 512 ascending blocks then the tail");
      // the tie rule, exactly, on our own scores
      check(ours == rule(s, kBlockTopk), tag + ": selection differs from the tie rule on its own scores");
      // against the module's own selection: a block in only one of the two must tie with the
      // module's k-th block within the two blocks' score bounds (an exact tie is a zero gap)
      std::vector<int32_t> by_score(blocks);
      for (int b = 0; b < blocks; ++b) by_score[b] = b;
      std::stable_sort(by_score.begin(), by_score.end(),
                       [&](int32_t a, int32_t b) { return rec.scores[a] > rec.scores[b]; });
      const int32_t kth = by_score[kBlockTopk - 1];
      std::set<int32_t> a(ours.begin(), ours.end()), m(rec.module_select.begin(), rec.module_select.end());
      bool at_ties = true;
      for (const auto &[one, other] : {std::make_pair(&a, &m), std::make_pair(&m, &a)}) {
        for (int32_t b : *one) {
          if (other->count(b) != 0) continue;
          ++st->documented_ties;
          at_ties = at_ties && std::fabs(static_cast<double>(rec.scores[b]) - rec.scores[kth]) <= bound[b] + bound[kth];
        }
      }
      check(at_ties, tag + ": a selected block differs from the module's away from a score tie");
    }
  }
}


// GitHub #931: what one (row, block) score may differ by between the two routes: both sides'
// accumulation (kOrderAcc + kMmaAcc) of sum_h sum|q_h k|, at most sum_h |q_h| |k| (Cauchy-Schwarz),
// divided by sqrt(128) like the score, plus both sides' relu sum and scale (8 u of the score).
double route_bound(const double (&qn)[kHeads], double kn, double score) {
  double terms = 0.0;
  for (int h = 0; h < kHeads; ++h) terms += qn[h] * kn;
  return (kOrderAcc + kMmaAcc) * terms / std::sqrt(static_cast<double>(kHd)) + 8.0 * 0x1p-24 * std::fabs(score);
}

double norm128(const uint16_t *v) {
  double ss = 0.0;
  for (int i = 0; i < kHd; ++i) {
    const double x = bf16_to_f32(v[i]);
    ss += x * x;
  }
  return std::sqrt(ss);
}

float as_float(uint32_t bits) {
  float f = 0.0F;
  std::memcpy(&f, &bits, 4);
  return f;
}

// The k-th block of a score row under the tie rule: the k largest, the lowest index first among equal ones.
int32_t kth_block(const std::vector<float> &s, int k) {
  std::vector<int32_t> order(s.size());
  for (std::size_t i = 0; i < s.size(); ++i) order[i] = static_cast<int32_t>(i);
  const auto key = [&](int32_t b) { return s[b] > 0.0F ? s[b] : 0.0F; };
  std::nth_element(order.begin(), order.begin() + (k - 1), order.end(),
                   [&](int32_t a, int32_t b) { return key(a) > key(b) || (key(a) == key(b) && a < b); });
  return order[k - 1];
}

// What the two routes' comparisons add up to.
struct RouteStats {
  int rows = 0, rows_changed = 0, blocks_changed = 0;
  double worst = 0.0;  // the largest |difference| / its route_bound
};

// One call's rows under both routes (GitHub #931): scores [rows][stride] as bits, 0xFFFFFFFF where
// unwritten; token lists [rows][kWidth]; the rows' queries [rows][4][128], positions and lanes;
// kn[lane][block] the lane's block keys' norms. Every score within route_bound of the other
// route's; every column of [blocks, cols) left alone by both; and every block one route selects and
// the other does not within its bound of the CUDA cores' k-th score -- plus the widest bound among
// the row's changed blocks and the k-th, standing for the block it displaced.
void compare_routes(const std::vector<uint32_t> &fma, const std::vector<uint32_t> &mma, int32_t stride, int32_t cols,
                    const std::vector<int32_t> &tok_fma, const std::vector<int32_t> &tok_mma,
                    const std::vector<uint16_t> &q, const std::vector<int32_t> &position, const std::vector<int> &lane,
                    const std::vector<std::vector<double>> &kn, const std::string &what, RouteStats *st) {
  bool within = true, untouched = true, at_ties = true;
  std::vector<double> bound;
  std::vector<float> sf;
  for (std::size_t row = 0; row < position.size(); ++row) {
    ++st->rows;
    const int blocks = (position[row] + 1) / 4;
    const uint32_t *f = &fma[row * stride];
    const uint32_t *m = &mma[row * stride];
    double qn[kHeads];
    for (int h = 0; h < kHeads; ++h) qn[h] = norm128(&q[(row * kHeads + h) * kHd]);
    bound.assign(blocks, 0.0);
    sf.assign(blocks, 0.0F);
    for (int b = 0; b < blocks; ++b) {
      sf[b] = as_float(f[b]);
      const double sm = as_float(m[b]);
      bound[b] = route_bound(qn, kn[lane[row]][b], std::max(std::fabs(static_cast<double>(sf[b])), std::fabs(sm)));
      const double dev = std::fabs(sf[b] - sm);
      st->worst = std::max(st->worst, dev / bound[b]);
      within = within && dev <= bound[b];
    }
    for (int c = blocks; c < cols; ++c) untouched = untouched && f[c] == 0xFFFFFFFFU && m[c] == 0xFFFFFFFFU;
    if (blocks <= kBlockTopk) continue;
    std::set<int32_t> ours_fma, ours_mma;
    for (int i = 0; i < kBlockTopk; ++i) {
      ours_fma.insert(tok_fma[row * kWidth + 4 * i] / 4);
      ours_mma.insert(tok_mma[row * kWidth + 4 * i] / 4);
    }
    if (ours_fma == ours_mma) continue;
    std::vector<int32_t> changed;
    for (int32_t b : ours_fma) {
      if (ours_mma.count(b) == 0) changed.push_back(b);
    }
    for (int32_t b : ours_mma) {
      if (ours_fma.count(b) == 0) changed.push_back(b);
    }
    const int32_t kth = kth_block(sf, kBlockTopk);
    double widest = bound[kth];
    for (int32_t b : changed) widest = std::max(widest, bound[b]);
    for (int32_t b : changed) at_ties = at_ties && std::fabs(static_cast<double>(sf[b]) - sf[kth]) <= bound[b] + widest;
    ++st->rows_changed;
    st->blocks_changed += static_cast<int>(changed.size());
  }
  check(within, what + ": a prompt-route score differs from the CUDA cores' past its derived bound");
  check(untouched, what + ": a column past a row's blocks was written");
  check(at_ties, what + ": a block the two routes select differently is not at a near-tie");
}

// GitHub #931: the sparse prompt call run_call just ran, scored again by both routes on its state
// (its slots, positions and projection still on the device): the wave driver selects what the
// staged stages do on the prompt route too; the recorded rows hold the module's scores within the
// prompt route's bound and its selection but at documented ties (`st`, kMmaAcc); every row holds
// the CUDA cores' route (compare_routes, `routes`).
void route_arm(Device &d, const fn::Geometry &g, const ix::Rope &rope, ninfer::DeviceArena &arena,
               const std::vector<Row> &recorded, int fixture_lane, int32_t slot, int32_t position, int tokens,
               const std::vector<uint16_t> (&module_keys)[2], const std::string &what, Stats *st, RouteStats *routes) {
  fn::Batch b;
  b.lanes = 1;
  b.tokens = tokens;
  b.slots = d.slots.as<int32_t>();
  b.positions = d.positions.as<int32_t>();
  b.max_visible = position + tokens;
  const int rows = b.rows();
  const int max_blocks = b.max_visible / 4;
  const ix::Paged paged = paged_of(d);
  std::vector<uint32_t> scores[2];
  std::vector<int32_t> lists[2];
  for (int route = 0; route < 2; ++route) {
    b.indexer_mma = route == 1;
    if (b.indexer_mma) {
      fn::Selection sel_b{d.tok_b.as<int32_t>(), d.cnt_b.as<int32_t>()};
      IX_OK(ix::select(g, paged, rope, d.q_norm.p, b, d.qk.p, sel_b, arena, d.stream));
    }
    MOE_CUDA(cudaMemsetAsync(d.scores.p, 0xFF, d.scores.bytes, d.stream));
    IX_OK(ix::prepare_queries(g, rope, d.q_norm.p, b, 0, rows, d.qk.p, d.q.as<__nv_bfloat16>(), d.stream));
    IX_OK(ix::score(g, paged, b, 0, rows, d.q.as<__nv_bfloat16>(), max_blocks, d.scores.as<float>(), d.score_stride,
                    d.stream));
    IX_OK(ix::select_blocks(g, b, 0, rows, d.scores.as<float>(), d.score_stride, d.tok_a.as<int32_t>(),
                            d.cnt_a.as<int32_t>(), d.stream));
    MOE_CUDA(cudaStreamSynchronize(d.stream));
    scores[route] = download<uint32_t>(d.scores.p, static_cast<std::size_t>(rows) * d.score_stride);
    lists[route] = download<int32_t>(d.tok_a.p, static_cast<std::size_t>(rows) * kWidth);
  }
  check(download<int32_t>(d.tok_b.p, static_cast<std::size_t>(rows) * kWidth) == lists[1] &&
            download<int32_t>(d.cnt_b.p, rows) == download<int32_t>(d.cnt_a.p, rows),
        what + ": on the prompt route the wave driver's selection differs from the staged one");
  check_rows(d, recorded, {fixture_lane}, {slot}, {position}, tokens, module_keys, what + " (prompt route)", st, kMmaAcc);
  const auto keys = slot_block_keys(d, slot, max_blocks);
  std::vector<std::vector<double>> kn(1, std::vector<double>(max_blocks));
  for (int bk = 0; bk < max_blocks; ++bk) kn[0][bk] = norm128(&keys[static_cast<std::size_t>(bk) * kHd]);
  std::vector<int32_t> positions(rows);
  for (int t = 0; t < rows; ++t) positions[t] = position + t;
  compare_routes(scores[0], scores[1], d.score_stride, d.score_stride, lists[0], lists[1],
                 download<uint16_t>(d.q.p, static_cast<std::size_t>(rows) * kHeads * kHd), positions,
                 std::vector<int>(rows, 0), kn, what + " (prompt route against the CUDA cores')", routes);
}

// GitHub #931: the prompt route at length, on synthetic keys and queries (hash_uniform, as #306's
// section): two lanes of 1,111 rows, lane 0 at positions 38,001.. (9,778 blocks at its last row) and
// lane 1 at 20,503.., scored a lane per call as select does, on a permuted page table whose entries
// past each lane's pages name no page (a read there faults):
// - every score within route_bound of the CUDA cores' route, columns past a row's blocks (to an odd
//   stride) left alone by both; selections equal but at near-ties (compare_routes, `routes`);
// - the scores do not depend on the cut: lane 0's rows scored in calls of 77 and 1,034 rows on a
//   grid bounded by twice the blocks, its last 500 rows as a chunk of their own, and its last row
//   as a one-token chunk, give the same bits;
// - a decode-shaped call (two lanes of one token) keeps the CUDA cores' route under the flag.
void prompt_route_at_length(const fn::Geometry &g, cudaStream_t stream, RouteStats *routes) {
  constexpr int kLanes = 2;
  constexpr int kTokens = 1111;
  constexpr int kRows = kLanes * kTokens;
  const std::vector<int32_t> first = {38001, 20503};
  constexpr int32_t kVisible = 38001 + kTokens;
  constexpr int32_t kMaxBlocks = kVisible / 4;
  constexpr int32_t kStride = kMaxBlocks + 5;
  constexpr int32_t kWide = 2 * kMaxBlocks + 13;
  constexpr int kLogical = 640;
  constexpr int32_t kNoPage = 0x3FFFFFFF;
  constexpr int kQ = kHeads * kHd;
  int need[kLanes] = {}, physical = 0;
  for (int l = 0; l < kLanes; ++l) {
    need[l] = ((first[l] + kTokens) / 4 + ix::kBlocksPerPage - 1) / ix::kBlocksPerPage;
    physical += need[l];
  }
  std::vector<int32_t> table(static_cast<std::size_t>(kLanes) * kLogical, kNoPage);
  for (int l = 0, next = 0; l < kLanes; ++l) {
    for (int p = 0; p < need[l]; ++p, ++next) table[l * kLogical + p] = static_cast<int32_t>((static_cast<int64_t>(next) * 7919) % physical);
  }
  std::vector<uint16_t> keys(static_cast<std::size_t>(physical) * ix::kBlocksPerPage * kHd);
  for (std::size_t i = 0; i < keys.size(); ++i) keys[i] = f32_to_bf16(hash_uniform(0x931A, i, 1.0F));
  std::vector<uint16_t> q(static_cast<std::size_t>(kRows) * kQ);
  for (std::size_t i = 0; i < q.size(); ++i) q[i] = f32_to_bf16(hash_uniform(0x931B, i, 1.0F));
  DeviceBytes d_table(table.size() * 4), d_keys(keys.size() * 2), d_q(q.size() * 2);
  DeviceBytes d_slots(kLanes * 4), d_pos(kLanes * 4), d_one(kLanes * 4);
  DeviceBytes d_scores(static_cast<std::size_t>(kRows) * kStride * 4), d_wide(static_cast<std::size_t>(kTokens) * kWide * 4);
  DeviceBytes d_tok(static_cast<std::size_t>(kRows) * kWidth * 4), d_cnt(kRows * 4);
  upload(d_table, table);
  upload(d_keys, keys);
  upload(d_q, q);
  upload(d_slots, std::vector<int32_t>{0, 1});
  upload(d_pos, first);
  ix::Paged paged;
  paged.block_tables = d_table.as<int32_t>();
  paged.logical_pages = kLogical;
  paged.block_keys = d_keys.as<__nv_bfloat16>();
  const auto *dq = d_q.as<__nv_bfloat16>();
  fn::Batch b;
  b.lanes = kLanes;
  b.tokens = kTokens;
  b.slots = d_slots.as<int32_t>();
  b.positions = d_pos.as<int32_t>();
  b.max_visible = kVisible;

  std::vector<uint32_t> scores[2];
  std::vector<int32_t> lists[2];
  for (int route = 0; route < 2; ++route) {
    b.indexer_mma = route == 1;
    MOE_CUDA(cudaMemsetAsync(d_scores.p, 0xFF, d_scores.bytes, stream));
    for (int l = 0; l < kLanes; ++l) {
      float *out = d_scores.as<float>() + static_cast<std::size_t>(l) * kTokens * kStride;
      IX_OK(ix::score(g, paged, b, l * kTokens, kTokens, dq + static_cast<std::size_t>(l) * kTokens * kQ, kMaxBlocks,
                      out, kStride, stream));
      IX_OK(ix::select_blocks(g, b, l * kTokens, kTokens, out, kStride, d_tok.as<int32_t>(), d_cnt.as<int32_t>(),
                              stream));
    }
    MOE_CUDA(cudaStreamSynchronize(stream));
    scores[route] = download<uint32_t>(d_scores.p, static_cast<std::size_t>(kRows) * kStride);
    lists[route] = download<int32_t>(d_tok.p, static_cast<std::size_t>(kRows) * kWidth);
  }
  std::vector<std::vector<double>> kn(kLanes);
  std::vector<int32_t> positions(kRows);
  std::vector<int> lane(kRows);
  for (int l = 0; l < kLanes; ++l) {
    const int blocks = (first[l] + kTokens) / 4;
    kn[l].resize(blocks);
    for (int bk = 0; bk < blocks; ++bk) {
      const int page = table[l * kLogical + bk / ix::kBlocksPerPage];
      kn[l][bk] = norm128(&keys[(static_cast<std::size_t>(page) * ix::kBlocksPerPage + bk % ix::kBlocksPerPage) * kHd]);
    }
    for (int t = 0; t < kTokens; ++t) {
      positions[l * kTokens + t] = first[l] + t;
      lane[l * kTokens + t] = l;
    }
  }
  compare_routes(scores[0], scores[1], kStride, kStride, lists[0], lists[1], q, positions, lane, kn,
                 "at length", routes);

  // The cut: lane 0's rows on the prompt route, scored other ways, against scores[1] bit for bit.
  const auto same_rows = [&](const std::vector<uint32_t> &got, int32_t stride, int first_row, int rows) {
    bool same = true;
    for (int r = 0; r < rows && same; ++r) {
      const int blocks = (first[0] + first_row + r + 1) / 4;
      same = std::equal(got.begin() + static_cast<std::size_t>(r) * stride,
                        got.begin() + static_cast<std::size_t>(r) * stride + blocks,
                        scores[1].begin() + static_cast<std::size_t>(first_row + r) * kStride);
    }
    return same;
  };
  fn::Batch wide = b;  // a bound of twice the visible tokens: another grid
  wide.max_visible = 2 * kVisible;
  wide.indexer_mma = true;
  IX_OK(ix::score(g, paged, wide, 0, 77, dq, kWide, d_wide.as<float>(), kWide, stream));
  IX_OK(ix::score(g, paged, wide, 77, kTokens - 77, dq + 77 * kQ, kWide, d_wide.as<float>() + 77 * kWide, kWide,
                  stream));
  MOE_CUDA(cudaStreamSynchronize(stream));
  check(same_rows(download<uint32_t>(d_wide.p, static_cast<std::size_t>(kTokens) * kWide), kWide, 0, kTokens),
        "at length: lane 0's scores in calls of 77 and 1,034 rows on a wider grid differ from one call's");
  for (const int tail : {500, 1}) {
    fn::Batch c;
    c.lanes = 1;
    c.tokens = tail;
    c.slots = d_slots.as<int32_t>();
    c.positions = d_one.as<int32_t>();
    c.max_visible = kVisible;
    c.indexer_mma = true;
    upload(d_one, std::vector<int32_t>{kVisible - tail});
    IX_OK(ix::score(g, paged, c, 0, tail, dq + static_cast<std::size_t>(kTokens - tail) * kQ, kMaxBlocks,
                    d_wide.as<float>(), kStride, stream));
    MOE_CUDA(cudaStreamSynchronize(stream));
    check(same_rows(download<uint32_t>(d_wide.p, static_cast<std::size_t>(tail) * kStride), kStride, kTokens - tail, tail),
          "at length: lane 0's last " + std::to_string(tail) + " row(s) as a chunk of their own score differently");
  }
  // A decode-shaped call keeps the CUDA cores' route under the flag.
  {
    std::vector<uint16_t> last(2 * kQ);
    std::copy(q.begin() + static_cast<std::size_t>(kTokens - 1) * kQ, q.begin() + static_cast<std::size_t>(kTokens) * kQ,
              last.begin());
    std::copy(q.begin() + static_cast<std::size_t>(kRows - 1) * kQ, q.end(), last.begin() + kQ);
    DeviceBytes d_last(last.size() * 2);
    upload(d_last, last);
    upload(d_one, std::vector<int32_t>{first[0] + kTokens - 1, first[1] + kTokens - 1});
    fn::Batch decode;
    decode.lanes = kLanes;
    decode.tokens = 1;
    decode.slots = d_slots.as<int32_t>();
    decode.positions = d_one.as<int32_t>();
    decode.max_visible = kVisible;
    std::vector<uint32_t> got[2];
    for (int flag = 0; flag < 2; ++flag) {
      decode.indexer_mma = flag == 1;
      MOE_CUDA(cudaMemsetAsync(d_wide.p, 0xFF, static_cast<std::size_t>(kLanes) * kStride * 4, stream));
      IX_OK(ix::score(g, paged, decode, 0, kLanes, d_last.as<__nv_bfloat16>(), kMaxBlocks, d_wide.as<float>(), kStride,
                      stream));
      MOE_CUDA(cudaStreamSynchronize(stream));
      got[flag] = download<uint32_t>(d_wide.p, static_cast<std::size_t>(kLanes) * kStride);
    }
    check(got[1] == got[0], "at length: a decode-shaped call under the flag leaves the CUDA cores' route");
  }
}

// GitHub #950: the prompt route's bits are #931's whatever the card's waves and the score's tile. Cold
// reads of 16,384, 65,536 and 253,952 tokens on the indexer bench's synthetic state, in waves of the
// plan's rows (this card's) in each of the score's tiles (launch_plan.h kIndexerScoreTile) and in waves
// of 64 rows in the plan's tile: every score's bits and every row's selection digested
// (kernel/tests/indexer_digest.cuh) equal the digests 9dd6d52d's bench printed for its waves of 256
// rows (#931's score kernel and five-pass select). The digests carry 64 bits each; a test's own
// derivation could not give them, so they are the recorded output of the build before.
void prompt_route_as_931(cudaStream_t stream) {
  struct Recorded {
    int32_t tokens;
    unsigned long long scores, selection;
  };
  // 9dd6d52d's ignis_kernel_flash_next_indexer_prompt_bench 1 digest, on the RTX 5090, 2026-12-11.
  constexpr Recorded kRecorded[] = {{16384, 0xccb0fa14aa9ba383ULL, 0xe4e289c32d201137ULL},
                                    {65536, 0xaed32acc2ecef211ULL, 0x429b90522ed56674ULL},
                                    {253952, 0x18c25b26dd2df445ULL, 0xc199e2be98c77e95ULL}};
  indexer_digest::Synthetic synthetic;
  for (const Recorded &r : kRecorded) {
    const auto plan = [&](int32_t tokens, int32_t max_blocks) {
      return ix::prompt_wave_rows(synthetic.g, tokens, max_blocks);
    };
    const auto small = [](int32_t tokens, int32_t) { return std::min<int32_t>(tokens, 64); };
    struct Arm {
      const char *name;
      std::function<int32_t(int32_t, int32_t)> wave;
      int32_t tile;
    };
    const Arm arms[] = {{"the plan's waves, the 64 x 32 tile", plan, ignis::launch_plan::kIndexerScoreTile64x32},
                        {"the plan's waves, the 64 x 64 tile", plan, ignis::launch_plan::kIndexerScoreTile64x64},
                        {"the plan's waves, the 32 x 32 tile", plan, ignis::launch_plan::kIndexerScoreTile32x32},
                        {"the plan's waves, the 64 x 32 tile overlapped", plan,
                         ignis::launch_plan::kIndexerScoreTile64x32Overlapped},
                        {"waves of 64 rows, the plan's tile", small, ix::kScoreTilePlan}};
    for (const Arm &arm : arms) {
      const indexer_digest::Digests got = indexer_digest::cold_read(synthetic, r.tokens, arm.wave, stream, arm.tile);
      const char *name = arm.name;
      char line[220];
      std::snprintf(line, sizeof(line), "%d tokens in %s: scores %016llx, selection %016llx; #931's %016llx, %016llx",
                    r.tokens, name, got.scores, got.selection, r.scores, r.selection);
      std::printf("  prompt route as #931's: %s\n", line);
      check(got.scores == r.scores && got.selection == r.selection,
            std::string("prompt route: ") + line + ": not #931's bits");
    }
  }
}

// GitHub #950: the prompt select's one read against today's five passes (select_blocks_passes, the
// oracle), token lists and counts bit for bit, on synthetic score rows built to reach each of its
// ways (ix::SelectPath): rows held in shared memory and rows listed above a sampled threshold, near
// the boundary between them and at 65,536 blocks on an odd stride; a sample that misjudges its row
// (its sampled pieces, ix::select_sample_block, hold the row's highest scores, or its lowest while
// higher ones sit elsewhere) and the counts that recover it; a k-th largest of zero (an all-zero row,
// fewer positive scores than the budget); more than the list's room of exactly equal scores; ties at
// the k-th; NaN, -0 and negative scores (key 0); and columns past a row's blocks holding scores that
// would be selected if read; a listed row up to the last block its selection's bitmap holds and one past
// it, which sorts its selection instead (round 2). Each way must be reached.
void select_one_read(const fn::Geometry &g, cudaStream_t stream) {
  struct Case {
    const char *what;
    int32_t position, rows, stride_pad;
    int kind;
  };
  enum Kind { Random, Locality, AllZero, FewPositive, EightLevels, DiscreteTies, SampleHigh, SampleLow };
  const Case cases[] = {
      {"just past the budget", 2051, 16, 0, Random},
      {"held, 4,000 blocks", 16000, 8, 0, Random},
      {"held, eight levels", 16000, 8, 0, EightLevels},
      {"held, all zero", 12000, 4, 0, AllZero},
      {"across the held bound", 32757, 16, 0, Random},
      {"listed, 20,000 blocks", 80000, 8, 0, Random},
      {"listed, 65,536 blocks on an odd stride", 262140, 4, 5, Random},
      {"listed, the high scores at the end", 120000, 4, 0, Locality},
      {"listed, all zero", 80000, 4, 0, AllZero},
      {"listed, 300 positive", 80000, 4, 0, FewPositive},
      {"listed, eight levels", 80000, 4, 0, EightLevels},
      {"listed, ties at the k-th", 80000, 8, 0, DiscreteTies},
      {"listed, the sample holds the highest", 80000, 4, 0, SampleHigh},
      {"listed, the sample holds the lowest", 80000, 4, 0, SampleLow},
      // Round 2: a listed row orders its selection on a bitmap of its blocks in shared memory
      // (ix::kSelectBitmapBlocks); a longer row sorts it instead.
      {"listed, the bitmap's last block", 4 * ix::kSelectBitmapBlocks - 2, 4, 0, Random},
      {"listed, past the bitmap's room", 4 * ix::kSelectBitmapBlocks + 4000, 4, 3, Locality},
  };
  int32_t max_rows = 0, max_stride = 0;
  for (const Case &c : cases) {
    max_rows = std::max(max_rows, c.rows);
    max_stride = std::max(max_stride, (c.position + c.rows) / 4 + c.stride_pad);
  }
  DeviceBytes d_scores(static_cast<std::size_t>(max_rows) * max_stride * 4);
  DeviceBytes d_tok[2] = {DeviceBytes(static_cast<std::size_t>(max_rows) * kWidth * 4),
                          DeviceBytes(static_cast<std::size_t>(max_rows) * kWidth * 4)};
  DeviceBytes d_cnt[2] = {DeviceBytes(max_rows * 4), DeviceBytes(max_rows * 4)};
  DeviceBytes d_pos(4), d_slot(4), d_paths(ix::kSelectPaths * 4);
  upload(d_slot, std::vector<int32_t>{0});
  MOE_CUDA(cudaMemset(d_paths.p, 0, d_paths.bytes));
  uint64_t seed = 0;
  for (const Case &c : cases) {
    const int32_t stride = (c.position + c.rows) / 4 + c.stride_pad;
    std::vector<float> s(static_cast<std::size_t>(c.rows) * stride, 3.0e38F);  // past a row's blocks: never read
    for (int32_t r = 0; r < c.rows; ++r) {
      const int32_t blocks = (c.position + r + 1) / 4;
      float *row = &s[static_cast<std::size_t>(r) * stride];
      const auto u = [&](int32_t b) { return 0.5F * (hash_uniform(0x950A, ++seed + b, 1.0F) + 1.0F); };  // [0, 1)
      std::vector<bool> sampled(blocks, false);
      if (blocks > ix::kResidentBlocks) {
        const int32_t pieces = ix::select_sample_pieces(blocks);
        for (int32_t i = 0; i < pieces; ++i) {
          for (int32_t e = 0; e < ix::kSamplePiece; ++e) sampled[ix::select_sample_block(i, pieces, blocks) + e] = true;
        }
      }
      for (int32_t b = 0; b < blocks; ++b) {
        const float v = u(b);
        switch (c.kind) {
        case Random: {  // relu's zeros, and a few scores the key reads as 0
          const uint32_t h = hash_u32(0x950B, seed + b) % 1000;
          row[b] = h < 60 ? 0.0F : h == 60 ? -0.0F : h == 61 ? std::nanf("") : h == 62 ? -v : v * 8.0F;
          break;
        }
        case Locality: row[b] = b >= blocks - 2000 ? 4.0F + v : v; break;
        case AllZero: row[b] = 0.0F; break;
        case FewPositive: row[b] = hash_u32(0x950C, seed + b) % blocks < 300 ? v + 0.01F : 0.0F; break;
        case EightLevels: row[b] = static_cast<float>(hash_u32(0x950D, seed + b) % 8); break;
        case DiscreteTies: row[b] = static_cast<float>(hash_u32(0x950E, seed + b) % 5000) * 0.001F; break;
        case SampleHigh: row[b] = sampled[b] && b % ix::kSamplePiece < 4 ? 100.0F + 100.0F * v : v; break;
        case SampleLow: row[b] = !sampled[b] && hash_u32(0x950F, seed + b) % 6 == 0 ? 100.0F + 0.5F * v : v; break;
        default: break;
        }
      }
    }
    upload(d_scores, s);
    upload(d_pos, std::vector<int32_t>{c.position});
    fn::Batch b;
    b.lanes = 1;
    b.tokens = c.rows;
    b.slots = d_slot.as<int32_t>();
    b.positions = d_pos.as<int32_t>();
    b.max_visible = c.position + c.rows;
    std::vector<int32_t> tok[2], cnt[2];
    for (int form = 0; form < 2; ++form) {
      MOE_CUDA(cudaMemsetAsync(d_tok[form].p, 0x5A, d_tok[form].bytes, stream));
      if (form == 0) {
        IX_OK(ix::select_blocks_passes(g, b, 0, c.rows, d_scores.as<float>(), stride, d_tok[0].as<int32_t>(),
                                       d_cnt[0].as<int32_t>(), stream));
      } else {
        IX_OK(ix::select_blocks(g, b, 0, c.rows, d_scores.as<float>(), stride, d_tok[1].as<int32_t>(),
                                d_cnt[1].as<int32_t>(), stream, d_paths.as<int32_t>()));
      }
      MOE_CUDA(cudaStreamSynchronize(stream));
      tok[form] = download<int32_t>(d_tok[form].p, static_cast<std::size_t>(c.rows) * kWidth);
      cnt[form] = download<int32_t>(d_cnt[form].p, c.rows);
    }
    check(tok[1] == tok[0] && cnt[1] == cnt[0],
          std::string("one-read select, ") + c.what + ": the token lists or counts differ from the five passes'");
  }
  const auto paths = download<int32_t>(d_paths.p, ix::kSelectPaths);
  const char *names[ix::kSelectPaths] = {"held",        "listed",           "underflow",        "overflow",
                                         "k-th zero",   "listed at level 1", "listed at level 2", "k-th at level 3"};
  std::string line, missing;
  for (int p = 0; p < ix::kSelectPaths; ++p) {
    line += std::string(p == 0 ? "" : ", ") + names[p] + " " + std::to_string(paths[p]);
    if (paths[p] == 0) missing += std::string(" ") + names[p];
  }
  std::printf("  one-read select against the five passes: rows by way: %s\n", line.c_str());
  check(missing.empty(), "one-read select: no row went the way(s):" + missing);
}

// GitHub #986: a verify call of several lanes on the stores the fixture's calls filled (slots 0 and 1 to position
// 4099), its rows' qk the projection of `x`'s: every lane in one launch a stage against a lane at a time, as select
// ran it before (prepare_queries, score and select_blocks on each lane's rows, its five passes). score's rows of
// every lane in one launch, a tile a lane, every score row the same bits; select's tokens and counts the same, in
// the driver's three launches. Four lanes of 8 columns (two on each slot) and two of 7.
void every_lane_case(Device &d, const fn::Geometry &g, const ix::Rope &rope, ninfer::DeviceArena &arena,
                     const std::vector<uint16_t> &x) {
  struct Call {
    std::vector<int32_t> slots, positions;
    int tokens;
  };
  const ix::Paged paged = paged_of(d);
  for (const Call &c : {Call{{0, 1, 0, 1}, {4092, 4092, 4088, 4090}, 8}, Call{{1, 0}, {4093, 4089}, 7}}) {
    const int lanes = static_cast<int>(c.slots.size()), rows = lanes * c.tokens;
    const std::string what = "every lane, " + std::to_string(lanes) + " lanes of " + std::to_string(c.tokens) + ": ";
    fn::VerifyRecords records;
    records.rows = rows;
    fn::Batch b;
    b.lanes = lanes;
    b.tokens = c.tokens;
    b.slots = d.slots.as<int32_t>();
    b.positions = d.positions.as<int32_t>();
    b.max_visible = 8192;
    b.verify = &records;
    MOE_CUDA(cudaMemcpyAsync(d.slots.p, c.slots.data(), c.slots.size() * 4, cudaMemcpyHostToDevice, d.stream));
    MOE_CUDA(cudaMemcpyAsync(d.positions.p, c.positions.data(), c.positions.size() * 4, cudaMemcpyHostToDevice, d.stream));
    MOE_CUDA(cudaMemcpyAsync(d.xin.p, &x[static_cast<std::size_t>(4060) * kHidden], static_cast<std::size_t>(rows) * kHidden * 2,
                             cudaMemcpyHostToDevice, d.stream));
    if (ignis_fp8_linear(d.w.p, kQk, kHidden, d.xin.p, rows, d.qk.p, 0, d.stream) != 0) {
      std::fprintf(stderr, "FATAL: ignis_fp8_linear: %s\n", ignis_fp8_linear_last_error());
      std::exit(EXIT_FAILURE);
    }
    const int32_t max_blocks = b.max_visible / 4;
    const std::size_t q_row = static_cast<std::size_t>(kHeads) * kHd, score_n = static_cast<std::size_t>(rows) * d.score_stride;
    auto *q = d.q.as<__nv_bfloat16>();
    auto *scores = d.scores.as<float>();
    // The scores: every lane in one call, then a lane a call.
    IX_OK(ix::prepare_queries(g, rope, d.q_norm.p, b, 0, rows, d.qk.p, q, d.stream));
    MOE_CUDA(cudaMemsetAsync(d.scores.p, 0xFF, score_n * 4, d.stream));
    IX_OK(ix::score(g, paged, b, 0, rows, q, max_blocks, scores, d.score_stride, d.stream));
    MOE_CUDA(cudaStreamSynchronize(d.stream));
    const auto together = download<uint32_t>(d.scores.p, score_n);
    MOE_CUDA(cudaMemsetAsync(d.scores.p, 0xFF, score_n * 4, d.stream));
    for (int l = 0; l < lanes; ++l) {
      const int32_t first = l * c.tokens;
      IX_OK(ix::score(g, paged, b, first, c.tokens, q + first * q_row, max_blocks, scores + static_cast<std::size_t>(first) * d.score_stride,
                      d.score_stride, d.stream));
    }
    MOE_CUDA(cudaStreamSynchronize(d.stream));
    check(download<uint32_t>(d.scores.p, score_n) == together, what + "every score row a lane's call's, bit for bit");
    // The selection: the driver, then a lane at a time.
    MOE_CUDA(cudaMemsetAsync(d.tok_b.p, 0x7F, static_cast<std::size_t>(rows) * kWidth * 4, d.stream));
    fn::Selection sel{d.tok_b.as<int32_t>(), d.cnt_b.as<int32_t>()};
    IX_OK(ix::select(g, paged, rope, d.q_norm.p, b, d.qk.p, sel, arena, d.stream));
    MOE_CUDA(cudaMemsetAsync(d.tok_a.p, 0x7F, static_cast<std::size_t>(rows) * kWidth * 4, d.stream));
    for (int l = 0; l < lanes; ++l) {
      const int32_t first = l * c.tokens;
      IX_OK(ix::prepare_queries(g, rope, d.q_norm.p, b, first, c.tokens, d.qk.p, q, d.stream));
      IX_OK(ix::score(g, paged, b, first, c.tokens, q, max_blocks, scores, d.score_stride, d.stream));
      IX_OK(ix::select_blocks(g, b, first, c.tokens, scores, d.score_stride, d.tok_a.as<int32_t>(), d.cnt_a.as<int32_t>(),
                              d.stream));
    }
    MOE_CUDA(cudaStreamSynchronize(d.stream));
    const auto tb = download<int32_t>(d.tok_b.p, static_cast<std::size_t>(rows) * kWidth);
    const auto cb = download<int32_t>(d.cnt_b.p, rows);
    check(!sel.dense && tb == download<int32_t>(d.tok_a.p, tb.size()) && cb == download<int32_t>(d.cnt_a.p, rows),
          what + "the driver's tokens and counts a lane at a time's, bit for bit");
    check(std::all_of(cb.begin(), cb.end(), [](int32_t n) { return n >= kBlockTopk * 4 && n <= kWidth; }),
          what + "every row lists its selected blocks, past every visible token");
    // The driver's launches: the queries, the score and the selection, once.
    cudaGraph_t graph = nullptr;
    MOE_CUDA(cudaStreamBeginCapture(d.stream, cudaStreamCaptureModeThreadLocal));
    const ix::Status st = ix::select(g, paged, rope, d.q_norm.p, b, d.qk.p, sel, arena, d.stream);
    MOE_CUDA(cudaStreamEndCapture(d.stream, &graph));
    IX_OK(st);
    std::size_t nodes = 0;
    MOE_CUDA(cudaGraphGetNodes(graph, nullptr, &nodes));
    MOE_CUDA(cudaGraphDestroy(graph));
    check(nodes == 3, what + "the driver takes three launches (got " + std::to_string(nodes) + ")");
    std::printf("  %sscores and selection a lane at a time's, bit for bit, in three launches\n", what.c_str());
  }
}

}  // namespace

int main() {
  int devices = 0;
  MOE_CUDA(cudaGetDeviceCount(&devices));
  if (ignis_fp8_linear_prepare() != 0) {
    std::fprintf(stderr, "FATAL: ignis_fp8_linear_prepare: %s\n", ignis_fp8_linear_last_error());
    return 1;
  }
  const auto fx = read_fixture(IGNIS_FLASH_NEXT_INDEXER_FIXTURE);
  const fn::Geometry g = geometry();
  std::printf("Flash-Next QSA indexer: 4 x 128 queries, one key, compress 4, top 512 blocks, rotary 64\n");
  g_tensor_cores = ignis::full_rate::f32_accumulate_here();
  std::printf("  the prompt route on the tensor cores %s\n",
              g_tensor_cores ? "runs here" : "runs from compute capability 12.0: refused here, the CUDA cores' alone");

  // Rope: the checkpoint's fp32 table from the load's double table.
  const ix::Rope rope = ix::rope_from(ninfer::ops::rope_linear_frequencies(1e7F, 64));
  const auto inv = need(fx, "inv_freq").as<float>();
  bool rope_ok = inv.size() == 32;
  for (int i = 0; i < 32 && rope_ok; ++i) rope_ok = rope.inv_freq[i] == inv[i];
  check(rope_ok, "rope_from does not give the checkpoint's fp32 inv_freq table");

  // Inputs.
  const Weights w = make_weights();
  std::vector<uint16_t> x0(static_cast<std::size_t>(kT) * kHidden), x1(x0.size()), xq(kHidden);
  for (int t = 0; t < kT; ++t) {
    grid_token(kX0, t, &x0[static_cast<std::size_t>(t) * kHidden]);
    grid_token(kX1, t, &x1[static_cast<std::size_t>(t) * kHidden]);
  }
  grid_token(kXQ, 0, xq.data());
  const auto x_rep = need(fx, "x_rep").as<uint16_t>();
  const auto lane0_rows = need(fx, "lane0.rows").as<int32_t>();
  const auto lane1_rows = need(fx, "lane1.rows").as<int32_t>();
  for (int t = 0; t < kT; ++t) {
    if ((t / 4) % 4 != 0) std::memcpy(&x1[static_cast<std::size_t>(t) * kHidden], x_rep.data(), kHidden * 2);
  }
  for (int32_t r : lane1_rows) std::memcpy(&x1[static_cast<std::size_t>(r) * kHidden], xq.data(), kHidden * 2);

  const std::vector<uint16_t> module_keys[2] = {need(fx, "lane0.block_keys").as<uint16_t>(),
                                                need(fx, "lane1.block_keys").as<uint16_t>()};
  std::vector<Row> recorded;
  for (int lane = 0; lane < 2; ++lane) {
    for (int32_t r : (lane == 0 ? lane0_rows : lane1_rows)) {
      const std::string p = "lane" + std::to_string(lane) + ".row" + std::to_string(r) + ".";
      Row row;
      row.lane = lane;
      row.position = r;
      row.q = need(fx, p + "q").as<uint16_t>();
      row.scores = need(fx, p + "scores").as<float>();
      row.module_select = need(fx, p + "module_select").as<int32_t>();
      recorded.push_back(std::move(row));
    }
  }

  Device d;
  MOE_CUDA(cudaStreamCreateWithFlags(&d.stream, cudaStreamNonBlocking));
  upload(d.w, w.payload);
  upload(d.q_norm, w.q_norm);
  upload(d.k_norm, w.k_norm);
  std::vector<int32_t> tables(kPhysicalPages);
  for (int i = 0; i < kPhysicalPages; ++i) tables[i] = (i * 173 + 29) % kPhysicalPages;  // a permutation of 288
  upload(d.tables, tables);
  MOE_CUDA(cudaMemsetAsync(d.keys.p, 0, d.keys.bytes, d.stream));
  MOE_CUDA(cudaMemsetAsync(d.tail.p, 0, d.tail.bytes, d.stream));
  ninfer::DeviceArena arena(ix::select_scratch_bytes(g, kT, 8192) + (1 << 20));

  // The exactness premise: the device projection equals the exact sum, bit for bit.
  {
    MOE_CUDA(cudaMemcpyAsync(d.xin.p, x0.data(), 3 * kHidden * 2, cudaMemcpyHostToDevice, d.stream));
    if (ignis_fp8_linear(d.w.p, kQk, kHidden, d.xin.p, 3, d.qk.p, 0, d.stream) != 0) return 1;
    MOE_CUDA(cudaStreamSynchronize(d.stream));
    const auto qk = download<uint16_t>(d.qk.p, 3 * kQk);
    bool exact = true;
    for (int t = 0; t < 3; ++t) {
      for (int r = 0; r < kQk; ++r) {
        double s = 0.0;
        for (int c = 0; c < kHidden; ++c) {
          s += w.code_value[static_cast<std::size_t>(r) * kHidden + c] * bf16_to_f32(x0[static_cast<std::size_t>(t) * kHidden + c]);
        }
        exact = exact && qk[t * kQk + r] == f32_to_bf16(static_cast<float>(s * w.scale[r]));
      }
    }
    check(exact, "the FP8 projection of grid inputs is not the exact sum");
  }

  Stats st;
  Stats st_mma;            // GitHub #931: the recorded rows on the prompt route
  RouteStats fixture_routes;  // and every row of those calls against the CUDA cores' route
  auto load_rows = [&](const std::vector<uint16_t> &x, int first, int n) {
    MOE_CUDA(cudaMemcpyAsync(d.xin.p, &x[static_cast<std::size_t>(first) * kHidden],
                             static_cast<std::size_t>(n) * kHidden * 2, cudaMemcpyHostToDevice, d.stream));
  };

  // Lane 0, slot 0: prefill chunks whose boundaries split blocks.
  const int chunks[][2] = {{0, 1023}, {1023, 2050}, {2050, 2051}, {2051, 4096}};
  for (const auto &c : chunks) {
    const int n = c[1] - c[0];
    load_rows(x0, c[0], n);
    const std::string what = "prefill [" + std::to_string(c[0]) + "," + std::to_string(c[1]) + ")";
    const CallResult res = run_call(d, g, rope, arena, {0}, {c[0]}, n, c[1], what);
    check(res.dense == (c[1] <= 2051), what + ": Selection::dense is wrong");
    if (!res.dense) check_rows(d, recorded, {0}, {0}, {c[0]}, n, module_keys, what, &st);
    if (!res.dense && g_tensor_cores) {
      route_arm(d, g, rope, arena, recorded, 0, 0, c[0], n, module_keys, what, &st_mma, &fixture_routes);
    }
  }
  // Lane 1, slot 1: one prefill call.
  {
    load_rows(x1, 0, 4096);
    const CallResult res = run_call(d, g, rope, arena, {1}, {0}, 4096, 4096, "lane 1 prefill");
    check(!res.dense, "lane 1 prefill: a 4096-token call is not dense");
    check_rows(d, recorded, {1}, {1}, {0}, 4096, module_keys, "lane 1 prefill", &st);
    if (g_tensor_cores) {
      route_arm(d, g, rope, arena, recorded, 1, 1, 0, 4096, module_keys, "lane 1 prefill", &st_mma, &fixture_routes);
    }
  }
  // Decode 4096..4099, both lanes in one call; the graph bound 8192 stands for max_visible.
  std::vector<int32_t> decode_lists[3];
  std::vector<uint16_t> keys_after_4098, tail_after_4098;
  for (int p = 4096; p < 4100; ++p) {
    MOE_CUDA(cudaMemcpyAsync(d.xin.p, &x0[static_cast<std::size_t>(p) * kHidden], kHidden * 2, cudaMemcpyHostToDevice,
                             d.stream));
    MOE_CUDA(cudaMemcpyAsync(d.xin.as<uint16_t>() + kHidden, &x1[static_cast<std::size_t>(p) * kHidden], kHidden * 2,
                             cudaMemcpyHostToDevice, d.stream));
    const std::string what = "decode " + std::to_string(p);
    run_call(d, g, rope, arena, {0, 1}, {p, p}, 1, 8192, what);
    check_rows(d, recorded, {0, 1}, {0, 1}, {p, p}, 1, module_keys, what, &st);
    if (p < 4099) decode_lists[p - 4096] = download<int32_t>(d.tok_a.p, kWidth);
    if (p == 4098) {
      keys_after_4098 = slot_block_keys(d, 0, 1024);
      tail_after_4098 = download<uint16_t>(d.tail.p, 3 * kHd);
    }
  }

  // A decode call captured in a graph and replayed equals its eager run (re-appending block 1024
  // writes the same key).
  {
    const auto eager = download<int32_t>(d.tok_a.p, 2 * kWidth);
    fn::Batch b;
    b.lanes = 2;
    b.tokens = 1;
    b.slots = d.slots.as<int32_t>();
    b.positions = d.positions.as<int32_t>();
    b.max_visible = 8192;
    fn::Selection sel{d.tok_b.as<int32_t>(), d.cnt_b.as<int32_t>()};
    MOE_CUDA(cudaMemsetAsync(d.tok_b.p, 0x7F, 2 * kWidth * 4, d.stream));
    cudaGraph_t graph = nullptr;
    MOE_CUDA(cudaStreamBeginCapture(d.stream, cudaStreamCaptureModeThreadLocal));
    if (ignis_fp8_linear(d.w.p, kQk, kHidden, d.xin.p, 2, d.qk.p, 0, d.stream) != 0) return 1;
    IX_OK(ix::append_keys(g, paged_of(d), rope, d.k_norm.p, b, d.qk.p, d.stream));
    IX_OK(ix::select(g, paged_of(d), rope, d.q_norm.p, b, d.qk.p, sel, arena, d.stream));
    MOE_CUDA(cudaStreamEndCapture(d.stream, &graph));
    cudaGraphExec_t exec = nullptr;
    MOE_CUDA(cudaGraphInstantiate(&exec, graph, 0));
    MOE_CUDA(cudaGraphLaunch(exec, d.stream));
    MOE_CUDA(cudaStreamSynchronize(d.stream));
    check(download<int32_t>(d.tok_b.p, 2 * kWidth) == eager, "decode 4099: the graph replay differs from eager");
    MOE_CUDA(cudaGraphExecDestroy(exec));
    MOE_CUDA(cudaGraphDestroy(graph));
  }

  // GitHub #986: a verify call of every lane in one launch a stage.
  every_lane_case(d, g, rope, arena, x0);

  // Both lanes' block keys against the module's, all 1025 blocks.
  for (int lane = 0; lane < 2; ++lane) {
    ElementCheck keys;
    keys.add(slot_block_keys(d, lane, 1025).data(), module_keys[lane].data(), module_keys[lane].size());
    std::printf("  lane %d block keys: %zu / %zu bit-exact with the module, %zu past the element bound\n", lane,
                keys.exact, keys.total, keys.violations);
    check(keys.violations == 0, "lane " + std::to_string(lane) + " block keys differ from the module's past the bound");
  }

  // Lane 0 again in one call, slot 2: the same state and the same selections as chunks + decode.
  std::vector<int32_t> one_shot_lists;
  {
    load_rows(x0, 0, 4099);
    run_call(d, g, rope, arena, {2}, {0}, 4099, 4099, "one-shot [0,4099)");
    one_shot_lists = download<int32_t>(d.tok_a.p, static_cast<std::size_t>(4096) * kWidth);
    check(slot_block_keys(d, 2, 1024) == keys_after_4098, "one-shot block keys differ from chunked + decode");
    check(download<uint16_t>(d.tail.as<uint16_t>() + 2 * 3 * kHd, 3 * kHd) == tail_after_4098,
          "one-shot tail differs from chunked + decode");
    for (int p = 4096; p < 4099; ++p) {
      check(download<int32_t>(d.tok_a.as<int32_t>() + static_cast<std::size_t>(p) * kWidth, kWidth) == decode_lists[p - 4096],
            "one-shot row " + std::to_string(p) + " selects differently from decode");
    }
  }

  // fn_indexer_select on a seq pool: attention layer 1 of 2, lane 0's tokens.
  {
    ignis_seq_pool_spec spec{};
    spec.num_kv_heads = 2;
    spec.head_dim = 256;
    spec.kv_format = IGNIS_KV_FORMAT_BF16;
    spec.kv_page_group_count = 80;
    spec.max_context_tokens = 4160;
    spec.slot_count = 1;
    spec.gdn_num_layers = 1;
    spec.gdn_conv_channels = 10240;
    spec.gdn_value_heads = 48;
    spec.gdn_head_dim = 128;
    spec.vocab = 1024;
    spec.kv_num_layers = 2;
    spec.indexer_key_dim = kHd;
    spec.indexer_compress_tokens = 4;
    ignis_seq_pool *pool = nullptr;
    ignis_seq *seq = nullptr;
    if (ignis_seq_pool_create(&spec, &pool) != 0 || ignis_seq_alloc(pool, 4096, &seq) != 0) {
      std::fprintf(stderr, "FATAL: seq pool: %s\n", ignis_seq_last_error());
      return 1;
    }
    fn::IndexerLayerState layers[2];
    for (int l = 0; l < 2; ++l) {
      layers[l].block_keys = pool->indexer_block_keys(l);
      layers[l].blocks_per_page = ix::kBlocksPerPage;
      layers[l].tail_keys = pool->indexer_tail_keys(l);
    }
    fn::Context ctx;
    ctx.g = g;
    ctx.kv_format = IGNIS_KV_FORMAT_BF16;
    ctx.rope = ninfer::ops::rope_linear_frequencies(1e7F, 64);
    ctx.pool = pool;
    ctx.indexer = layers;
    fn::IndexerWeights wts;
    wts.qk_proj = fn::Linear{d.w.p, kQk, kHidden, fn::WeightFormat::Fp8RowScale};
    wts.q_norm = d.q_norm.p;
    wts.k_norm = d.k_norm.p;
    const std::vector<int32_t> slot = {seq->slot};
    bool ok = true;
    for (const auto &c : {std::pair<int, int>{0, 2000}, std::pair<int, int>{2000, 4096}}) {
      const int n = c.second - c.first;
      load_rows(x0, c.first, n);
      const std::vector<int32_t> first = {c.first};
      MOE_CUDA(cudaMemcpyAsync(d.slots.p, slot.data(), 4, cudaMemcpyHostToDevice, d.stream));
      MOE_CUDA(cudaMemcpyAsync(d.positions.p, first.data(), 4, cudaMemcpyHostToDevice, d.stream));
      fn::Batch b;
      b.lanes = 1;
      b.tokens = n;
      b.slots = d.slots.as<int32_t>();
      b.positions = d.positions.as<int32_t>();
      b.max_visible = c.second;
      ninfer::DeviceArena exact_arena(fn::fn_indexer_select_scratch_bytes(g, n, c.second));
      fn::Selection out{d.tok_b.as<int32_t>(), d.cnt_b.as<int32_t>()};
      if (fn::fn_indexer_select(ctx, 1, wts, b, d.xin.p, out, exact_arena, d.stream) != 0) {
        std::fprintf(stderr, "FATAL: fn_indexer_select: %s\n", fn::fn_last_error());
        return 1;
      }
      MOE_CUDA(cudaStreamSynchronize(d.stream));
      if (c.first == 0) {
        check(out.dense, "fn_indexer_select: a call up to 2000 visible tokens must set Selection::dense");
        continue;
      }
      check(!out.dense, "fn_indexer_select: a call up to 4096 visible tokens is not dense");
      const auto got = download<int32_t>(d.tok_b.p, static_cast<std::size_t>(n) * kWidth);
      ok = ok && std::equal(got.begin(), got.end(), one_shot_lists.begin() + static_cast<std::size_t>(c.first) * kWidth);
    }
    check(ok, "fn_indexer_select: the sparse chunk selects differently from the stages' one-shot run");
    // The pool's layer-1 section against the stages' keys (slot 0, chunked + decode).
    const auto row = download<int32_t>(pool->kv_pool.block_table_row(seq->slot).data, 64);
    bool keys_equal = true;
    for (int bk = 0; bk < 1024 && keys_equal; ++bk) {
      const std::size_t at = (static_cast<std::size_t>(row[bk / 16]) * ix::kBlocksPerPage + bk % 16) * kHd;
      const auto key = download<uint16_t>(static_cast<uint16_t *>(layers[1].block_keys) + at, kHd);
      keys_equal = std::equal(key.begin(), key.end(), keys_after_4098.begin() + static_cast<std::size_t>(bk) * kHd);
    }
    check(keys_equal, "fn_indexer_select: the pool's layer-1 block keys differ from the stages'");
    // A verify call wider than its records is refused by name before it writes them (#307).
    {
      fn::VerifyRecords records;
      records.rows = 1;
      fn::Batch b;
      b.lanes = 1;
      b.tokens = 2;
      b.slots = d.slots.as<int32_t>();
      b.positions = d.positions.as<int32_t>();
      b.max_visible = 4098;
      b.verify = &records;
      ninfer::DeviceArena unused(256);
      fn::Selection out{d.tok_b.as<int32_t>(), d.cnt_b.as<int32_t>()};
      check(fn::fn_indexer_select(ctx, 1, wts, b, d.xin.p, out, unused, d.stream) != 0 &&
                std::string(fn::fn_last_error()).find("2 rows overruns its records' 1") != std::string::npos,
            "fn_indexer_select: a verify call of 2 rows on records of 1 must be refused by name");
    }
    ignis_seq_release(pool, seq);
    ignis_seq_pool_free(pool);
  }

  // The checks bite. A block key roped one block late: the first 64 tokens appended as if they
  // started at position 4, into the spare slot, so block b + 1 holds block b's pooled, normed key
  // roped at 4 (b + 1). Its non-rotary half must still pass the element check; the whole rows
  // must not.
  {
    load_rows(x0, 0, 64);
    run_call(d, g, rope, arena, {3}, {4}, 64, 68, "mutation: keys roped one block late");
    const auto late = slot_block_keys(d, 3, 17);
    ElementCheck mutated;
    mutated.add(&late[kHd], module_keys[0].data(), 16 * kHd);
    ElementCheck nope;
    nope.add(&late[kHd], module_keys[0].data(), 16 * kHd, kRotary);
    std::printf("  mutation, keys roped one block late: %zu of %zu values past the element bound\n", mutated.violations,
                mutated.total);
    check(nope.violations == 0, "mutation arm: the late-roped keys' non-rotary half should pass the element check");
    check(mutated.violations > 0, "mutation arm: the element check misses keys roped one block late");
  }
  // A query roped one position late: lane 0's row 4099 prepared as if at 4100.
  {
    load_rows(x0, 4099, 1);
    if (ignis_fp8_linear(d.w.p, kQk, kHidden, d.xin.p, 1, d.qk.p, 0, d.stream) != 0) return 1;
    const std::vector<int32_t> late_slot = {0}, late_pos = {4100};
    MOE_CUDA(cudaMemcpyAsync(d.slots.p, late_slot.data(), 4, cudaMemcpyHostToDevice, d.stream));
    MOE_CUDA(cudaMemcpyAsync(d.positions.p, late_pos.data(), 4, cudaMemcpyHostToDevice, d.stream));
    fn::Batch b;
    b.lanes = 1;
    b.tokens = 1;
    b.slots = d.slots.as<int32_t>();
    b.positions = d.positions.as<int32_t>();
    b.max_visible = 4101;
    IX_OK(ix::prepare_queries(g, rope, d.q_norm.p, b, 0, 1, d.qk.p, d.q.as<__nv_bfloat16>(), d.stream));
    MOE_CUDA(cudaStreamSynchronize(d.stream));
    const auto late = download<uint16_t>(d.q.p, kHeads * kHd);
    const auto it = std::find_if(recorded.begin(), recorded.end(),
                                 [](const Row &r) { return r.lane == 0 && r.position == 4099; });
    ElementCheck mutated;
    mutated.add(late.data(), it->q.data(), late.size());
    std::printf("  mutation, query roped one position late: %zu of %zu values past the element bound\n",
                mutated.violations, mutated.total);
    check(mutated.violations > 0, "mutation arm: the element check misses a query roped one position late");
  }

  // GitHub #306, step 3 (fusion.h's Score): a decode call's score by score_decode_kernel (each
  // key staged in 16-byte loads behind one page lookup, at most 1,024 CTAs a row striding over
  // the row's visible blocks) against score_kernel<1, 1>'s CTA per 64 blocks of the bound. A bound
  // of 524,288 tokens (2,048 CTAs a row unfused) and three lanes of 1, 512 and 75,001 blocks (past
  // 1,024 x 64: the stride), on a permuted page table: every score row bit for bit, columns past a
  // row's blocks left alone by both; the captured grids 2,048 and 1,024 wide, different kernels.
  {
    constexpr int kLanes = 3;
    constexpr int32_t kBound = 524288;
    constexpr int kMaxBlocks = kBound / 4;
    const std::vector<int32_t> lane_position = {4, 2050, 300003};
    const int logical = 300004 / 64 + 1;
    const int physical = kLanes * logical;
    std::vector<int32_t> table(static_cast<std::size_t>(kLanes) * logical);
    for (int i = 0; i < physical; ++i) table[i] = static_cast<int32_t>((static_cast<int64_t>(i) * 7919) % physical);
    std::vector<uint16_t> keys(static_cast<std::size_t>(physical) * ix::kBlocksPerPage * kHd);
    for (std::size_t i = 0; i < keys.size(); ++i) keys[i] = f32_to_bf16(hash_uniform(0x5C0, i, 1.0F));
    std::vector<uint16_t> queries(static_cast<std::size_t>(kLanes) * kHeads * kHd);
    for (std::size_t i = 0; i < queries.size(); ++i) queries[i] = f32_to_bf16(hash_uniform(0x5C1, i, 1.0F));
    DeviceBytes d_table(table.size() * 4), d_keys(keys.size() * 2), d_q(queries.size() * 2);
    DeviceBytes d_slots3(kLanes * 4), d_pos3(kLanes * 4), d_scores(static_cast<std::size_t>(kLanes) * kMaxBlocks * 4);
    upload(d_table, table);
    upload(d_keys, keys);
    upload(d_q, queries);
    upload(d_slots3, std::vector<int32_t>{0, 1, 2});
    upload(d_pos3, lane_position);
    ix::Paged paged;
    paged.block_tables = d_table.as<int32_t>();
    paged.logical_pages = logical;
    paged.block_keys = d_keys.as<__nv_bfloat16>();
    fn::Batch b;
    b.lanes = kLanes;
    b.tokens = 1;
    b.slots = d_slots3.as<int32_t>();
    b.positions = d_pos3.as<int32_t>();
    b.max_visible = kBound;
    std::vector<uint32_t> scores[2];
    unsigned grid[2] = {};
    void *func[2] = {};
    for (int fused = 0; fused < 2; ++fused) {
      fn::set_fused(fn::Fusion::Score, fused == 1);
      // On the score's stream (GitHub #324): a non-blocking stream does not wait for the legacy one.
      MOE_CUDA(cudaMemsetAsync(d_scores.p, 0xFF, d_scores.bytes, d.stream));
      IX_OK(ix::score(g, paged, b, 0, kLanes, d_q.as<__nv_bfloat16>(), kMaxBlocks, d_scores.as<float>(), kMaxBlocks,
                      d.stream));
      MOE_CUDA(cudaStreamSynchronize(d.stream));
      scores[fused] = download<uint32_t>(d_scores.p, static_cast<std::size_t>(kLanes) * kMaxBlocks);
      cudaGraph_t graph = nullptr;
      MOE_CUDA(cudaStreamBeginCapture(d.stream, cudaStreamCaptureModeThreadLocal));
      const ix::Status st = ix::score(g, paged, b, 0, kLanes, d_q.as<__nv_bfloat16>(), kMaxBlocks,
                                      d_scores.as<float>(), kMaxBlocks, d.stream);
      MOE_CUDA(cudaStreamEndCapture(d.stream, &graph));
      IX_OK(st);
      std::size_t count = 1;
      cudaGraphNode_t node = nullptr;
      MOE_CUDA(cudaGraphGetNodes(graph, &node, &count));
      cudaKernelNodeParams params{};
      MOE_CUDA(cudaGraphKernelNodeGetParams(node, &params));
      grid[fused] = params.gridDim.x;
      func[fused] = params.func;
      MOE_CUDA(cudaGraphDestroy(graph));
    }
    fn::set_fused(fn::Fusion::Score, true);
    bool finite = true;
    for (int r = 0; r < kLanes; ++r) {
      const int blocks = (lane_position[r] + 1) / 4;
      for (int c = 0; c < kMaxBlocks; ++c) {
        const uint32_t v = scores[0][static_cast<std::size_t>(r) * kMaxBlocks + c];
        finite = finite && (c < blocks ? (v & 0x7F800000U) != 0x7F800000U : v == 0xFFFFFFFFU);
      }
    }
    check(finite, "score over the visible blocks: the unfused scores are finite where visible, untouched past");
    check(scores[1] == scores[0], "score over the visible blocks: every score row the unfused kernel's, bit for bit");
    check(grid[0] == kMaxBlocks / 64 && grid[1] == 1024 && func[0] != func[1],
          "score over the visible blocks: grids of 2,048 and 1,024 CTAs a row, two kernels (got " +
              std::to_string(grid[0]) + ", " + std::to_string(grid[1]) + ")");
  }

  // GitHub #931: the prompt route on the tensor cores -- against the module on the prefill calls'
  // recorded rows, against the CUDA cores' route on every row of those calls and at length -- and
  // the near-tie report: the blocks the two routes select differently. GitHub #926: below compute
  // capability 12.0 a prompt call under the flag is refused by name instead.
  if (g_tensor_cores) {
    RouteStats length_routes;
    prompt_route_at_length(g, d.stream, &length_routes);
    prompt_route_as_931(d.stream);
    int prompt_rows = 0;
    for (const Row &rec : recorded) prompt_rows += rec.position < 4096 && (rec.lane == 1 || rec.position >= 2051);
    std::printf("  prompt route: %d recorded rows checked; scores within %.2f of their derived bounds; %d block(s) differ "
                "from the module, all at documented ties\n",
                st_mma.rows_checked, st_mma.worst_score, st_mma.documented_ties);
    for (const auto &[name, rs] : {std::make_pair("fixture prefill calls", &fixture_routes),
                                   std::make_pair("at length (two lanes past 20,000 tokens)", &length_routes)}) {
      std::printf("  prompt route against the CUDA cores', %s: %d rows, scores within %.3f of their bounds; %d block(s) "
                  "in %d row(s) selected differently, all at near-ties\n",
                  name, rs->rows, rs->worst, rs->blocks_changed, rs->rows_changed);
    }
    check(st_mma.rows_checked == prompt_rows && prompt_rows > 0,
          "prompt route: not every recorded row of the prefill calls was checked: " + std::to_string(st_mma.rows_checked));
    check(fixture_routes.rows == 2045 + 4096 && length_routes.rows == 2222,
          "prompt route: not every row was compared with the CUDA cores' route");
  } else {
    fn::Batch b;
    b.lanes = 1;
    b.tokens = 2;
    b.slots = d.slots.as<int32_t>();
    b.positions = d.positions.as<int32_t>();
    b.max_visible = 4096;
    b.indexer_mma = true;
    const char *refused = ix::score(g, paged_of(d), b, 0, 2, d.q.as<__nv_bfloat16>(), 1, d.scores.as<float>(),
                                    d.score_stride, d.stream);
    check(refused != nullptr && std::string(refused).find("compute capability 12.0") != std::string::npos,
          "below compute capability 12.0 a prompt call under the flag is refused by name");
  }

  // GitHub #950: the prompt select's one read, on rows built to reach each of its ways.
  select_one_read(g, d.stream);

  std::printf("  %d recorded rows checked; scores within %.2f of their derived bounds; queries %zu / %zu bit-exact, "
              "%zu past the element bound; %d block(s) differ from the module, all at documented ties\n",
              st.rows_checked, st.worst_score, st.queries.exact, st.queries.total, st.queries.violations,
              st.documented_ties);
  check(st.rows_checked == static_cast<int>(recorded.size()) - 2,  // rows 2049 and 2050 sit in dense calls
        "not every recorded row was checked: " + std::to_string(st.rows_checked));
  check(st.queries.violations == 0, "queries differ from the module's past the element bound");
  MOE_CUDA(cudaStreamDestroy(d.stream));
  if (g_failed != 0) {
    std::fprintf(stderr, "test_flash_next_indexer: %d failure(s)\n", g_failed);
    return 1;
  }
  std::printf("test_flash_next_indexer: OK\n");
  return 0;
}
