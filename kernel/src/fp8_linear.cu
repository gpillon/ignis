// ignis kernel leaf: the FP8 row-scale linear (spec flash-next/04's, written for spec 02's shared
// expert) -- OURS (kernel/include/ignis_moe.h, ADR 0043; no port claim).
//
// The weight is the container's FP8_E4M3FN_ROW_BF16S / row-scale-v1 payload (flash-next-layout.md §6.1):
// E4M3FN codes [rows][cols], then BF16 scales [rows] at the next multiple of 256 bytes. Every
// product of an E4M3 code (4 significant bits) and a BF16 activation (8) is exact in fp32, so the
// only rounding is fp32 accumulation and the output's own; the row scale is applied once to the
// sum.
//
//   GEMV route, 1..8 tokens: one warp per output row, each lane streaming 16 codes at a time
//            and accumulating every token in registers in a fixed order, then a fixed butterfly.
//            Its paired form (GitHub #678, ignis_fp8_linear_grouped_paired; up to 6144 columns):
//            two rows a warp, every code load of a batch issued before its first FMA, each output
//            in the same order and so the same bits (fp8_gemv_rows.cuh). Since GitHub #819 the
//            single calls' GEMV route takes it too up to 6144 columns and the SwiGLU calls' at
//            1025..2560, a call of up to 4096 columns on a kernel sized to them; wider calls and
//            the residual add keep the one-row form. Since GitHub #874 that sized kernel launches
//            as a programmatic dependent of the launch before it, its weights loaded before its
//            wait, on a grid of at least the device's SM count where the call's rows allow it, and
//            releases its own dependents once its last weights are loading.
//   MMA route, more tokens: 128 x 128 tiles on BF16 tensor cores (m16n8k16, fp32 accumulate),
//            the codes widened to BF16 exactly in registers; a three-stage cp.async pipeline. Since
//            GitHub #822 the single calls and the residual add take its tiled form
//            (fp8_linear_tiled.cu) wherever the device holds that form's image (the sm_120a set):
//            each output's instructions in the same order, so the same bits, on a tile sized to the
//            call; since GitHub #956 its equal-share form, the SwiGLU's too, where a call has a wave
//            of the card's passes or more. This kernel is the portable route: every call on any other
//            card, the SwiGLU below that wave, and the references ignis_fp8_linear_portable and
//            ignis_fp8_linear_swiglu_portable run.
//
// The SwiGLU form runs the gate and up weights in the same CTA and writes silu(g) * u in BF16.
// The row quantizer (GitHub #341) writes that payload from a BF16 weight on the device, for the 27B's
// BF16 exception matrices converted at load.
// Both routes are deterministic: no atomics, fixed summation order per output.

#include "ignis_fp8_linear.h"
#include "fp8_gemv_rows.cuh"
#include "fp8_linear_internal.cuh"
#include "launch_plan.h"
#include "moe_common.cuh"
#include "pdl_launch.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ignis_moe {
namespace {

constexpr int kGemvMaxTokens = IGNIS_FP8_GEMV_MAX_TOKENS;

// ---- GEMV route -----------------------------------------------------------------------------

// Sum over one row of codes against every token: acc[t] = sum_c e4m3(code[c]) * x[t][c].
__device__ __forceinline__ void gemv_row(const uint8_t *row, const __nv_bfloat16 *x, int tokens, int cols,
                                         float (&acc)[kGemvMaxTokens]) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int t = 0; t < kGemvMaxTokens; ++t) acc[t] = 0.0f;
  for (int c = lane; c < cols / 16; c += 32) {
    const uint4 codes = __ldcs(reinterpret_cast<const uint4 *>(row) + c);
    const uint16_t *cp = reinterpret_cast<const uint16_t *>(&codes);
    float2 w[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = e4m3x2_to_float2(cp[i]);
#pragma unroll
    for (int t = 0; t < kGemvMaxTokens; ++t) {
      if (t < tokens) {
        const uint4 *xr = reinterpret_cast<const uint4 *>(x + static_cast<size_t>(t) * cols) + 2 * c;
        const uint4 x0 = __ldg(xr), x1 = __ldg(xr + 1);
        const __nv_bfloat162 *xb0 = reinterpret_cast<const __nv_bfloat162 *>(&x0);
        const __nv_bfloat162 *xb1 = reinterpret_cast<const __nv_bfloat162 *>(&x1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 a = __bfloat1622float2(xb0[i]);
          acc[t] = fmaf(w[i].x, a.x, acc[t]);
          acc[t] = fmaf(w[i].y, a.y, acc[t]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 a = __bfloat1622float2(xb1[i]);
          acc[t] = fmaf(w[4 + i].x, a.x, acc[t]);
          acc[t] = fmaf(w[4 + i].y, a.y, acc[t]);
        }
      }
    }
  }
#pragma unroll
  for (int t = 0; t < kGemvMaxTokens; ++t) acc[t] = warp_sum(acc[t]);
}

// Both routes' output: y_f32 = 0 BF16, 1 fp32, kGemvAdd (GitHub #341) BF16 added to what y holds.
constexpr int kGemvAdd = 2;

// y[t][r] = scale * acc[t] (fp32 or BF16; or y[t][r] = BF16(y[t][r] + that)) of a `rows`-row
// output, lane t writing token t.
__device__ __forceinline__ void store_scaled(const float (&acc)[kGemvMaxTokens], float scale, void *y, int rows,
                                             int r, int tokens, int y_f32) {
  const int lane = threadIdx.x & 31;
  if (lane < tokens) {
    float v = 0.0f;
#pragma unroll
    for (int t = 0; t < kGemvMaxTokens; ++t) v = t == lane ? acc[t] * scale : v;
    const size_t at = static_cast<size_t>(lane) * rows + r;
    if (y_f32 == kGemvAdd) {
      __nv_bfloat16 *yp = static_cast<__nv_bfloat16 *>(y) + at;
      *yp = __float2bfloat16_rn(__fadd_rn(__bfloat162float(*yp), v));
    } else if (y_f32) {
      static_cast<float *>(y)[at] = v;
    } else {
      static_cast<__nv_bfloat16 *>(y)[at] = __float2bfloat16_rn(v);
    }
  }
}

// MODE 0: y[t][r] = scale[r] * acc (fp32 or BF16). MODE 1: h[t][r] = silu(gate) * up in BF16.
template <int MODE>
__global__ void fp8_gemv_kernel(const __nv_bfloat16 *__restrict__ x, int tokens, int rows, int cols,
                                Fp8Weight w0, Fp8Weight w1, void *y, int y_f32) {
  const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (r >= rows) return;
  const int lane = threadIdx.x & 31;
  float a0[kGemvMaxTokens];
  gemv_row(w0.codes + static_cast<size_t>(r) * cols, x, tokens, cols, a0);
  const float s0 = __bfloat162float(w0.scales[r]);
  if (MODE == 0) {
    store_scaled(a0, s0, y, rows, r, tokens, y_f32);
  } else {
    float a1[kGemvMaxTokens];
    gemv_row(w1.codes + static_cast<size_t>(r) * cols, x, tokens, cols, a1);
    const float s1 = __bfloat162float(w1.scales[r]);
    if (lane < tokens) {
      float g = 0.0f, u = 0.0f;
#pragma unroll
      for (int t = 0; t < kGemvMaxTokens; ++t) {
        g = t == lane ? a0[t] * s0 : g;
        u = t == lane ? a1[t] * s1 : u;
      }
      static_cast<__nv_bfloat16 *>(y)[static_cast<size_t>(lane) * rows + r] = __float2bfloat16_rn(silu(g) * u);
    }
  }
}

// The grouped GEMV (GitHub #306): the segments' rows one after another, a warp per row as
// fp8_gemv_kernel<0> takes them; a row's sum and store are that kernel's, so its bits are.
struct Segments {
  Fp8Weight w[IGNIS_FP8_MAX_SEGMENTS];
  int first[IGNIS_FP8_MAX_SEGMENTS + 1];  // the segments' first rows in the launch; first[count] = all
  int unused0 = 0;  // padding, written: every byte of a captured node is the call's (spec #954)
  void *y[IGNIS_FP8_MAX_SEGMENTS];
  int count;
  int unused1 = 0;  // padding, written: every byte of a captured node is the call's (spec #954)
};
static_assert(std::has_unique_object_representations_v<Fp8Weight> &&
                  std::has_unique_object_representations_v<Segments>,
              "no padding in a launch argument: every byte of a captured node is the call's");

__global__ void fp8_gemv_grouped_kernel(const __nv_bfloat16 *__restrict__ x, int tokens, int cols, Segments s,
                                        int y_f32) {
  const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (row >= s.first[s.count]) return;
  int i = 0;
  while (row >= s.first[i + 1]) ++i;
  const int r = row - s.first[i];
  const int rows = s.first[i + 1] - s.first[i];
  float a0[kGemvMaxTokens];
  gemv_row(s.w[i].codes + static_cast<size_t>(r) * cols, x, tokens, cols, a0);
  store_scaled(a0, __bfloat162float(s.w[i].scales[r]), s.y[i], rows, r, tokens, y_f32);
}

// ---- the grouped GEMV's paired form (GitHub #678) ----------------------------------------------
//
// Two output rows a warp and two warps a CTA, the rows summed by fp8_gemv_rows.cuh: the code
// vectors of the warp's rows loaded a batch at a time, all of a batch before its first FMA, each
// activation vector loaded once for both rows, the token count fixed at compile time, the segment
// table read from the grid constants (fp8_gemv_grouped_kernel copies its table to local memory).
// gemv_row's order for every output, so fp8_gemv_grouped_kernel's bits: test_fp8_linear holds the
// two to each other. A lane sums at most kPairChunks 16-code chunks of a row, so the form takes up
// to kPairChunks * 512 columns: the bound the 27B's 5120 were measured at.
constexpr int kPairRows = 2;
constexpr int kPairWarps = 2;
static_assert(kPairWarps == ignis::launch_plan::kPairedGemvWarps, "launch_plan.h kPairedGemvWarps");
constexpr int kPairChunks = 12;
constexpr uint32_t kPairMaxCols = kPairChunks * 512;
static_assert(kPairMaxCols == IGNIS_FP8_PAIRED_MAX_COLS, "the header names the paired form's columns");

template <int TOK>
__global__ void __launch_bounds__(kPairWarps * 32) fp8_gemv_paired_kernel(const __nv_bfloat16 *__restrict__ x, int cols,
                                                                         const __grid_constant__ Segments s, int y_f32) {
  namespace fr = ignis::fp8_rows;
  const int lane = threadIdx.x & 31;
  const int row = (blockIdx.x * kPairWarps + (threadIdx.x >> 5)) * kPairRows;
  if (row >= s.first[s.count]) return;
  // The rows' segment, by constant indices only (kPairRows divides every segment's rows).
  Fp8Weight w = s.w[0];
  void *y = s.y[0];
  int first = 0, rows = s.first[1];
#pragma unroll
  for (int j = 1; j < IGNIS_FP8_MAX_SEGMENTS; ++j) {
    if (j < s.count && row >= s.first[j]) {
      w = s.w[j];
      y = s.y[j];
      first = s.first[j];
      rows = s.first[j + 1] - s.first[j];
    }
  }
  const int r0 = row - first;
  constexpr int kBatch = fr::batch_chunks(kPairRows, kPairChunks);
  const uint8_t *rows_at[kPairRows];
#pragma unroll
  for (int i = 0; i < kPairRows; ++i) rows_at[i] = w.codes + static_cast<size_t>(r0 + i) * cols;
  float acc[kPairRows][TOK];
  fr::start(acc);
#pragma unroll
  for (int j0 = 0; j0 < kPairChunks; j0 += kBatch) {
    uint4 codes[kPairRows][kBatch];
    fr::load_batch(rows_at, cols, lane, j0, codes);
    fr::hold();
    fr::accumulate<true>(codes, x, cols, lane, j0, acc);
  }
  fr::finish(acc);
  // Lane l stores row l / TOK's sum against token l % TOK, scaled and rounded as store_scaled does.
  if (lane >= kPairRows * TOK) return;
  const int r = r0 + lane / TOK;
  const int t = lane % TOK;
  const float v = fr::pick(acc, lane) * __bfloat162float(w.scales[r]);
  const size_t at = static_cast<size_t>(t) * rows + r;
  if (y_f32) {
    static_cast<float *>(y)[at] = v;
  } else {
    static_cast<__nv_bfloat16 *>(y)[at] = __float2bfloat16_rn(v);
  }
}

std::atomic<uint64_t> g_paired_launches{0};

void launch_paired(int tokens, cudaStream_t st, const __nv_bfloat16 *x, int cols, const Segments &s, int y_f32) {
  const int warps = s.first[s.count] / kPairRows;
  const unsigned ctas = static_cast<unsigned>((warps + kPairWarps - 1) / kPairWarps);
  const unsigned threads = kPairWarps * 32;
  switch (tokens) {
  case 1: fp8_gemv_paired_kernel<1><<<ctas, threads, 0, st>>>(x, cols, s, y_f32); break;
  case 2: fp8_gemv_paired_kernel<2><<<ctas, threads, 0, st>>>(x, cols, s, y_f32); break;
  case 3: fp8_gemv_paired_kernel<3><<<ctas, threads, 0, st>>>(x, cols, s, y_f32); break;
  case 4: fp8_gemv_paired_kernel<4><<<ctas, threads, 0, st>>>(x, cols, s, y_f32); break;
  case 5: fp8_gemv_paired_kernel<5><<<ctas, threads, 0, st>>>(x, cols, s, y_f32); break;
  case 6: fp8_gemv_paired_kernel<6><<<ctas, threads, 0, st>>>(x, cols, s, y_f32); break;
  case 7: fp8_gemv_paired_kernel<7><<<ctas, threads, 0, st>>>(x, cols, s, y_f32); break;
  default: fp8_gemv_paired_kernel<8><<<ctas, threads, 0, st>>>(x, cols, s, y_f32); break;
  }
  g_paired_launches.fetch_add(1, std::memory_order_relaxed);
}

// ---- the paired form sized to the call (GitHub #819) ------------------------------------------
//
// fp8_gemv_paired_kernel's rows, order and bits in a kernel built for the call's columns: CHUNKS
// bounds a lane's 16-code chunks (cols <= CHUNKS * 512), 2, 5 or 8, so a 2560-column row of
// Flash-Next or a 2048-column one of Qwen4-35B-A3B runs no idle batch (the research of GitHub #580
// measured these bounds on Flash-Next's decode GEMVs). MODE 0 takes up to four segments (a single
// linear is one); MODE 1 SwiGLU's gate (the one segment) and up (`up`) weights as four rows of one
// warp, h = bf16(silu(gate) * up) as fp8_gemv_kernel<1> stores it. A MODE 0 call past 8 chunks
// takes fp8_gemv_paired_kernel above, built for 12, the 27B's projection's own kernel.
// GitHub #874: one or two warps a CTA (the launch's block), so that a call of few rows still spans
// the card's SMs; and a programmatic dependent of the launch before it (pdl_launch.cuh): the
// weights' first batch and scales are loaded before ignis::pdl::wait, the activations, which the
// launch before may write, only after it and with plain loads. Launched plainly, the wait returns
// at once. Past its wait and its last weight batch's loads it releases the launch after it
// (ignis::pdl::launch_dependents), which may then start and load what is not this launch's output;
// that one reads this launch's output only after its own wait, which returns once this launch is
// done. After the wait, so that nothing the launch before writes is read early by the launch after.
// Either way each output's instructions are the ones above, in the same order.
// GitHub #980: TOK is a warp's tokens, TOKS the call's. At 4 to 8 tokens a pair of rows may take two warps
// side by side in a CTA, each summing half of the tokens (launch_plan.h paired_gemv_shape): the tokens' sums
// are independent, so a row's chain of multiply-adds, one warp's alone before, halves, and both warps ask for
// the same codes. With an odd TOKS the second warp sums the middle token again and does not store it.
template <int MODE, int TOKS, int CHUNKS, int TOK>
__global__ void __launch_bounds__((TOK == TOKS ? kPairWarps : ignis::launch_plan::kSplitGemvWarps) * 32)
    fp8_gemv_paired_sized_kernel(const __nv_bfloat16 *__restrict__ x, int cols, const __grid_constant__ Segments s,
                                 Fp8Weight up, int y_f32) {
  namespace fr = ignis::fp8_rows;
  const int lane = threadIdx.x & 31;
  static_assert(TOK == TOKS || (TOK < TOKS && 2 * TOK >= TOKS), "one warp or two hold the call's tokens");
  constexpr int kShare = TOK == TOKS ? 1 : 2;
  const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int row = warp / kShare * kPairRows;
  const bool second = warp % kShare != 0;
  const int t0 = second ? TOKS - TOK : 0;  // the warp's first token
  if (row >= s.first[s.count]) return;
  // The rows' segment, by constant indices only (kPairRows divides every segment's rows).
  Fp8Weight w = s.w[0];
  void *y = s.y[0];
  int first = 0, rows = s.first[1];
#pragma unroll
  for (int j = 1; j < IGNIS_FP8_MAX_SEGMENTS; ++j) {
    if (j < s.count && row >= s.first[j]) {
      w = s.w[j];
      y = s.y[j];
      first = s.first[j];
      rows = s.first[j + 1] - s.first[j];
    }
  }
  const int r0 = row - first;
  constexpr int kRows = MODE == 0 ? kPairRows : 2 * kPairRows;
  constexpr int kBatch = fr::batch_chunks(kRows, CHUNKS);
  const uint8_t *rows_at[kRows];
#pragma unroll
  for (int i = 0; i < kRows; ++i) {
    rows_at[i] = (MODE == 1 && i >= kPairRows ? up.codes : w.codes) + static_cast<size_t>(r0 + i % kPairRows) * cols;
  }
  // The first batch of codes and the row's scales, before the wait: neither is the producer's.
  uint4 codes[kRows][kBatch];
  fr::load_batch(rows_at, cols, lane, 0, codes);
  const bool holds = lane < kPairRows * TOK;
  const int rr = holds ? lane / TOK : 0;
  const int t = lane - rr * TOK;
  const int r = r0 + rr;
  const float scale = __bfloat162float(w.scales[r]);
  const float up_scale = MODE == 1 ? __bfloat162float(up.scales[r]) : 0.0f;
  fr::hold();
  ignis::pdl::wait();
  if constexpr (kBatch >= CHUNKS) ignis::pdl::launch_dependents();
  const __nv_bfloat16 *xs = x + static_cast<size_t>(t0) * cols;
  float acc[kRows][TOK];
  fr::start(acc);
  fr::accumulate<false>(codes, xs, cols, lane, 0, acc);
#pragma unroll
  for (int j0 = kBatch; j0 < CHUNKS; j0 += kBatch) {
    fr::load_batch(rows_at, cols, lane, j0, codes);
    if (j0 + kBatch >= CHUNKS) ignis::pdl::launch_dependents();
    fr::hold();
    fr::accumulate<false>(codes, xs, cols, lane, j0, acc);
  }
  fr::finish(acc);
  // Lane l stores row l / TOK's sum against token l % TOK, scaled and rounded as the one-row form does.
  if (!holds || (second && t0 + t < TOK)) return;
  const size_t at = static_cast<size_t>(t0 + t) * rows + r;
  if constexpr (MODE == 0) {
    const float v = fr::pick(acc, lane) * scale;
    if (y_f32) {
      static_cast<float *>(y)[at] = v;
    } else {
      static_cast<__nv_bfloat16 *>(y)[at] = __float2bfloat16_rn(v);
    }
  } else {
    // Gate row rr's sum against token t is acc[rr][t], up's acc[kPairRows + rr][t].
    float g = 0.0f, u = 0.0f;
#pragma unroll
    for (int i = 0; i < kPairRows; ++i)
#pragma unroll
      for (int k = 0; k < TOK; ++k) {
        g = i == rr && k == t ? acc[i][k] : g;
        u = i == rr && k == t ? acc[kPairRows + i][k] : u;
      }
    g *= scale;
    u *= up_scale;
    static_cast<__nv_bfloat16 *>(y)[at] = __float2bfloat16_rn(silu(g) * u);
  }
}

// The sized form's chunk bound for `cols`: 2, 5 or 8, 0 past 4096 columns. SwiGLU's kernel is built
// for 5 alone, so it takes 1025..2560 columns (Flash-Next's and Qwen4-35B-A3B's hidden widths).
int sized_chunks(uint32_t cols, int mode) {
  const uint32_t need = (cols + 511) / 512;
  const int chunks = need <= 2 ? 2 : need <= 5 ? 5 : need <= 8 ? 8 : 0;
  return mode == 1 && chunks != 5 ? 0 : chunks;
}

// GitHub #874: whether the sized form launches as a programmatic dependent of the launch before it
// (ignis_fp8_linear_set_dependent: the tests' and the bench's other form). The form's grid is held to
// the device's SM count (launch_plan.h paired_gemv_warps_per_cta).
std::atomic<bool> g_sized_dependent{true};
// PROTOTYPE: calls of 14 and 16 tokens on the sized form (ignis_fp8_proto_wide).
std::atomic<int> g_proto_wide{0};
bool proto_wide(uint32_t tokens) { return g_proto_wide.load(std::memory_order_relaxed) != 0 && (tokens == 14 || tokens == 16); }

template <int MODE, int TOK, int WARP_TOK = TOK>
cudaError_t launch_sized_tok(int chunks, dim3 grid, dim3 block, bool dependent, cudaStream_t st,
                             const __nv_bfloat16 *x, int cols, const Segments &s, Fp8Weight up, int y_f32) {
  if constexpr (MODE == 1) {
    return ignis::pdl::launch(fp8_gemv_paired_sized_kernel<1, TOK, 5, WARP_TOK>, grid, block, 0, st, dependent, x,
                              cols, s, up, y_f32);
  } else if (chunks == 2) {
    return ignis::pdl::launch(fp8_gemv_paired_sized_kernel<0, TOK, 2, WARP_TOK>, grid, block, 0, st, dependent, x,
                              cols, s, up, y_f32);
  } else if (chunks == 5) {
    return ignis::pdl::launch(fp8_gemv_paired_sized_kernel<0, TOK, 5, WARP_TOK>, grid, block, 0, st, dependent, x,
                              cols, s, up, y_f32);
  } else {
    return ignis::pdl::launch(fp8_gemv_paired_sized_kernel<0, TOK, 8, WARP_TOK>, grid, block, 0, st, dependent, x,
                              cols, s, up, y_f32);
  }
}

// The sized form for a call sized_chunks takes: `s` the segments (one for a single linear or
// SwiGLU's gate), `up` SwiGLU's up weight. Its tokens a warp and its warps a CTA are the launch plan's
// (launch_plan.h paired_gemv_shape).
template <int MODE>
cudaError_t launch_sized(int tokens, int chunks, cudaStream_t st, const __nv_bfloat16 *x, int cols, const Segments &s,
                         Fp8Weight up, int y_f32) {
  ignis::launch_plan::DeviceRecord card;
  (void)ignis::launch_plan::current_device_record(&card);
  const ignis::launch_plan::PairedGemvShape shape =
      ignis::launch_plan::paired_gemv_shape(card, s.first[s.count] / kPairRows, cols, tokens);
  const dim3 grid(static_cast<unsigned>(shape.ctas)), block(static_cast<unsigned>(shape.warps_per_cta * 32));
  const bool split = shape.warp_tokens < tokens;
  // PROTOTYPE: mode 2 takes one warp a pair at every call, 1 the launch plan's shape.
  if (tokens > kGemvMaxTokens) {
    const bool one = !split || g_proto_wide.load(std::memory_order_relaxed) == 2;
    const int pairs = s.first[s.count] / kPairRows;
    const int warps = one ? ignis::launch_plan::paired_gemv_warps_per_cta(card, pairs) : shape.warps_per_cta;
    const dim3 g(static_cast<unsigned>(one ? (pairs + warps - 1) / warps : shape.ctas)), b(static_cast<unsigned>(warps * 32));
    const bool dep = g_sized_dependent.load(std::memory_order_relaxed);
    if (tokens == 14) {
      return one ? launch_sized_tok<MODE, 14>(chunks, g, b, dep, st, x, cols, s, up, y_f32)
                 : launch_sized_tok<MODE, 14, 7>(chunks, g, b, dep, st, x, cols, s, up, y_f32);
    }
    return one ? launch_sized_tok<MODE, 16>(chunks, g, b, dep, st, x, cols, s, up, y_f32)
               : launch_sized_tok<MODE, 16, 8>(chunks, g, b, dep, st, x, cols, s, up, y_f32);
  }
  const bool dependent = g_sized_dependent.load(std::memory_order_relaxed);
  cudaError_t err = cudaSuccess;
  switch (tokens) {
  case 1: err = launch_sized_tok<MODE, 1>(chunks, grid, block, dependent, st, x, cols, s, up, y_f32); break;
  case 2: err = launch_sized_tok<MODE, 2>(chunks, grid, block, dependent, st, x, cols, s, up, y_f32); break;
  case 3: err = launch_sized_tok<MODE, 3>(chunks, grid, block, dependent, st, x, cols, s, up, y_f32); break;
  case 4:
    err = split ? launch_sized_tok<MODE, 4, 2>(chunks, grid, block, dependent, st, x, cols, s, up, y_f32)
                : launch_sized_tok<MODE, 4>(chunks, grid, block, dependent, st, x, cols, s, up, y_f32);
    break;
  case 5:
    err = split ? launch_sized_tok<MODE, 5, 3>(chunks, grid, block, dependent, st, x, cols, s, up, y_f32)
                : launch_sized_tok<MODE, 5>(chunks, grid, block, dependent, st, x, cols, s, up, y_f32);
    break;
  case 6:
    err = split ? launch_sized_tok<MODE, 6, 3>(chunks, grid, block, dependent, st, x, cols, s, up, y_f32)
                : launch_sized_tok<MODE, 6>(chunks, grid, block, dependent, st, x, cols, s, up, y_f32);
    break;
  case 7:
    err = split ? launch_sized_tok<MODE, 7, 4>(chunks, grid, block, dependent, st, x, cols, s, up, y_f32)
                : launch_sized_tok<MODE, 7>(chunks, grid, block, dependent, st, x, cols, s, up, y_f32);
    break;
  default:
    err = split ? launch_sized_tok<MODE, 8, 4>(chunks, grid, block, dependent, st, x, cols, s, up, y_f32)
                : launch_sized_tok<MODE, 8>(chunks, grid, block, dependent, st, x, cols, s, up, y_f32);
    break;
  }
  g_paired_launches.fetch_add(1, std::memory_order_relaxed);
  return err;
}

// The paired form of a grouped MODE 0 call of at most kPairMaxCols columns: the sized kernel up to
// 8 chunks a lane, fp8_gemv_paired_kernel past them.
cudaError_t launch_paired_any(int tokens, cudaStream_t st, const __nv_bfloat16 *x, int cols, const Segments &s,
                              int y_f32) {
  const int chunks = sized_chunks(static_cast<uint32_t>(cols), 0);
  if (chunks != 0) return launch_sized<0>(tokens, chunks, st, x, cols, s, s.w[0], y_f32);
  launch_paired(tokens, st, x, cols, s, y_f32);
  return cudaSuccess;
}

// A single linear's segment table.
Segments one_segment(Fp8Weight w, uint32_t rows, void *y) {
  Segments one{};
  one.w[0] = w;
  one.y[0] = y;
  one.first[0] = 0;
  one.first[1] = static_cast<int>(rows);
  one.count = 1;
  return one;
}

// ---- MMA route ------------------------------------------------------------------------------

// GitHub #971: the portable form's tiles, the tiled form's three (launch_plan.h's kFp8LinearTile*): tokens
// (BM) x outputs (BN) a CTA on WM x WN warps. Every output is the same chain on each -- acc = 0, then for k =
// 0, 32, ..: the two mma.m16n8k16 of the stage, its A fragment from ldmatrix and its B pair widened from the
// codes as below, then acc * scale and the output's rounding -- so the same bits; only which warp of which
// CTA runs it differs. The 128 x 128 tile is the form of before, one CTA an SM (the SwiGLU epilogue's tile
// sizes its shared memory), and the SwiGLU form's only tile; the smaller ones run single products.
template <int BM_, int BN_, int WM_, int WN_, int STAGES_> struct MmaTile {
  static constexpr int BM = BM_, BN = BN_, WM = WM_, WN = WN_, STAGES = STAGES_;
  static constexpr int THREADS = WM * WN * 32;
  static constexpr int WARP_M = BM / WM, WARP_N = BN / WN;
  static constexpr int MI = WARP_M / 16, NI = WARP_N / 8;
  static_assert(WARP_M % 16 == 0 && WARP_N % 8 == 0 && MI >= 1 && NI >= 1, "a warp tile is m16 x n8 tiles");
};
using MmaTile128 = MmaTile<128, 128, 2, 4, 3>;
using MmaTile64 = MmaTile<64, 64, 2, 2, 4>;
using MmaTile32 = MmaTile<32, 64, 2, 2, 4>;
static_assert(MmaTile128::BM == ignis::launch_plan::kFp8LinearPortableTokens &&
                  MmaTile128::BN == ignis::launch_plan::kFp8LinearPortableOutputs,
              "the portable form's widest CTA, as its launch plan reads it (launch_plan.h)");
static_assert(MmaTile128::BM == ignis::launch_plan::kFp8LinearTileTokens[ignis::launch_plan::kFp8LinearTile128x128] &&
                  MmaTile128::BN == ignis::launch_plan::kFp8LinearTileOutputs[ignis::launch_plan::kFp8LinearTile128x128] &&
                  MmaTile64::BM == ignis::launch_plan::kFp8LinearTileTokens[ignis::launch_plan::kFp8LinearTile64x64] &&
                  MmaTile64::BN == ignis::launch_plan::kFp8LinearTileOutputs[ignis::launch_plan::kFp8LinearTile64x64] &&
                  MmaTile32::BM == ignis::launch_plan::kFp8LinearTileTokens[ignis::launch_plan::kFp8LinearTile32x64] &&
                  MmaTile32::BN == ignis::launch_plan::kFp8LinearTileOutputs[ignis::launch_plan::kFp8LinearTile32x64],
              "the portable form's tiles, as its launch plan picks them (launch_plan.h's fp8_linear_portable_tile)");
static_assert(MmaTile128::THREADS == 256, "the 128 x 128 tile's eight warps, as before #971");
constexpr int kBK = 32;      // inputs per stage
constexpr int kAPad = kBK + 8;   // BF16 per A row in shared memory
constexpr int kBPad = kBK + 16;  // code bytes per B row in shared memory

// A tile's stage in shared memory: its A rows (BF16) then its B rows (codes).
template <class T> __host__ __device__ constexpr size_t mma_stage_bytes() {
  return static_cast<size_t>(T::BM) * kAPad * sizeof(__nv_bfloat16) + static_cast<size_t>(T::BN) * kBPad;
}

__device__ __forceinline__ void cp_async16_zfill(void *smem, const void *gmem, bool valid) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const int bytes = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(bytes));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void *smem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(s));
}

template <int MODE, class T = MmaTile128>
__global__ void __launch_bounds__(T::THREADS) fp8_mma_kernel(const __nv_bfloat16 *__restrict__ x, int tokens, int rows,
                                                             int cols, Fp8Weight w0, Fp8Weight w1, void *y, int y_f32) {
  static_assert(MODE == 0 || (T::BM == 128 && T::BN == 128 && T::THREADS == 256),
                "the SwiGLU form runs on the 128 x 128 tile alone: its epilogue meets gate and up in its shared memory");
  constexpr int kBM = T::BM, kBN = T::BN, kStages = T::STAGES, kThreads = T::THREADS;
  static_assert(kBM * 4 % kThreads == 0 && kBN * 2 % kThreads == 0, "a stage's chunks spread evenly over the threads");
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto a_at = [&](int stage, int row, int col) {
    return reinterpret_cast<__nv_bfloat16 *>(smem_raw + stage * mma_stage_bytes<T>()) + row * kAPad + col;
  };
  auto b_at = [&](int stage, int row, int col) {
    return smem_raw + stage * mma_stage_bytes<T>() + static_cast<size_t>(kBM) * kAPad * sizeof(__nv_bfloat16) + row * kBPad +
           col;
  };
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warp_m = warp / T::WN;  // T::WARP_M tokens each
  const int warp_n = warp % T::WN;  // T::WARP_N columns each
  const int m0 = blockIdx.y * kBM;
  // Output column block: MODE 0 covers weight rows [n0, n0 + kBN); MODE 1 covers gate rows
  // [n0, n0 + 64) as tile columns 0..63 and up rows [n0, n0 + 64) as 64..127.
  const int n0 = blockIdx.x * (MODE == 0 ? kBN : kBN / 2);

  auto b_row_ptr = [&](int j) -> const uint8_t * {
    int row;
    const uint8_t *codes;
    if (MODE == 0) {
      row = n0 + j;
      codes = w0.codes;
    } else {
      row = n0 + (j & 63);
      codes = j < 64 ? w0.codes : w1.codes;
    }
    return row < rows ? codes + static_cast<size_t>(row) * cols : nullptr;
  };

  auto load_stage = [&](int stage, int k0) {
    // A: kBM rows x 64 bytes, 16-byte chunks, every thread the same number of them.
#pragma unroll
    for (int i = 0; i < kBM * 4 / kThreads; ++i) {
      const int chunk = tid + i * kThreads;
      const int row = chunk >> 2;
      const int part = chunk & 3;
      const bool valid = m0 + row < tokens;
      const __nv_bfloat16 *src = x + static_cast<size_t>(valid ? m0 + row : 0) * cols + k0 + part * 8;
      cp_async16_zfill(a_at(stage, row, part * 8), src, valid);
    }
    // B: kBN rows x 32 code bytes.
#pragma unroll
    for (int i = 0; i < kBN * 2 / kThreads; ++i) {
      const int chunk = tid + i * kThreads;
      const int row = chunk >> 1;
      const int part = chunk & 1;
      const uint8_t *r = b_row_ptr(row);
      cp_async16_zfill(b_at(stage, row, part * 16), r != nullptr ? r + k0 + part * 16 : w0.codes, r != nullptr);
    }
  };

  float acc[T::MI][T::NI][4] = {};
  const int k_steps = cols / kBK;
#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (s < k_steps) load_stage(s, s * kBK);
    cp_async_commit();
  }
  for (int ks = 0; ks < k_steps; ++ks) {
    cp_async_wait<kStages - 2>();
    __syncthreads();
    const int next = ks + kStages - 1;
    if (next < k_steps) load_stage(next % kStages, next * kBK);
    cp_async_commit();
    const int st = ks % kStages;
#pragma unroll
    for (int kk = 0; kk < kBK; kk += 16) {
      uint32_t af[T::MI][4];
#pragma unroll
      for (int mi = 0; mi < T::MI; ++mi) {
        const int r = warp_m * T::WARP_M + mi * 16 + (lane & 15);
        const int c = kk + (lane >> 4) * 8;
        ldmatrix_x4(af[mi], a_at(st, r, c));
      }
#pragma unroll
      for (int ni = 0; ni < T::NI; ++ni) {
        const int n = warp_n * T::WARP_N + ni * 8 + (lane >> 2);
        const int k = kk + 2 * (lane & 3);
        const uint32_t b0 = e4m3x2_to_bf16x2(*reinterpret_cast<const uint16_t *>(b_at(st, n, k)));
        const uint32_t b1 = e4m3x2_to_bf16x2(*reinterpret_cast<const uint16_t *>(b_at(st, n, k + 8)));
#pragma unroll
        for (int mi = 0; mi < T::MI; ++mi) mma_bf16(acc[mi][ni], af[mi], b0, b1);
      }
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  const int g = lane >> 2;
  const int c = lane & 3;
  if (MODE == 0) {
#pragma unroll
    for (int ni = 0; ni < T::NI; ++ni) {
      const int col = n0 + warp_n * T::WARP_N + ni * 8 + 2 * c;
      if (col >= rows) continue;
      const float s0 = __bfloat162float(w0.scales[col]);
      const float s1 = __bfloat162float(w0.scales[col + 1]);
#pragma unroll
      for (int mi = 0; mi < T::MI; ++mi) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int t = m0 + warp_m * T::WARP_M + mi * 16 + g + hh * 8;
          if (t >= tokens) continue;
          const float v0 = acc[mi][ni][2 * hh] * s0;
          const float v1 = acc[mi][ni][2 * hh + 1] * s1;
          const size_t at = static_cast<size_t>(t) * rows + col;
          if (y_f32 == kGemvAdd) {
            __nv_bfloat162 *yp = reinterpret_cast<__nv_bfloat162 *>(static_cast<__nv_bfloat16 *>(y) + at);
            const float2 r = __bfloat1622float2(*yp);
            *yp = __floats2bfloat162_rn(__fadd_rn(r.x, v0), __fadd_rn(r.y, v1));
          } else if (y_f32) {
            *reinterpret_cast<float2 *>(static_cast<float *>(y) + at) = make_float2(v0, v1);
          } else {
            *reinterpret_cast<__nv_bfloat162 *>(static_cast<__nv_bfloat16 *>(y) + at) = __floats2bfloat162_rn(v0, v1);
          }
        }
      }
    }
  } else {
    // Gate and up of one output sit in different warps: meet in shared memory.
    float *tile = reinterpret_cast<float *>(smem_raw);  // [128][129]
#pragma unroll
    for (int ni = 0; ni < T::NI; ++ni) {
      const int j = warp_n * T::WARP_N + ni * 8 + 2 * c;
      const int row = n0 + (j & 63);
      const Fp8Weight &w = j < 64 ? w0 : w1;
      const float s0 = row < rows ? __bfloat162float(w.scales[row]) : 0.0f;
      const float s1 = row + 1 < rows ? __bfloat162float(w.scales[row + 1]) : 0.0f;
#pragma unroll
      for (int mi = 0; mi < T::MI; ++mi) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const int t = warp_m * T::WARP_M + mi * 16 + g + hh * 8;
          tile[t * 129 + j] = acc[mi][ni][2 * hh] * s0;
          tile[t * 129 + j + 1] = acc[mi][ni][2 * hh + 1] * s1;
        }
      }
    }
    __syncthreads();
    for (int i = tid; i < kBM * 64; i += kThreads) {
      const int t = i >> 6;
      const int j = i & 63;
      if (m0 + t >= tokens || n0 + j >= rows) continue;
      const float h = silu(tile[t * 129 + j]) * tile[t * 129 + 64 + j];
      static_cast<__nv_bfloat16 *>(y)[static_cast<size_t>(m0 + t) * rows + n0 + j] = __float2bfloat16_rn(h);
    }
  }
}

// The 128 x 128 tile's shared memory: its stages, or the SwiGLU epilogue's [128][129] fp32 tile, the larger
// (one CTA an SM); a smaller tile's, its stages.
constexpr size_t kMmaSmem = MmaTile128::STAGES * mma_stage_bytes<MmaTile128>() > sizeof(float) * 128 * 129
                                ? MmaTile128::STAGES * mma_stage_bytes<MmaTile128>()
                                : sizeof(float) * 128 * 129;
template <class T> constexpr size_t mma_smem() {
  return T::BM == 128 && T::BN == 128 ? kMmaSmem : T::STAGES * mma_stage_bytes<T>();
}
static_assert(mma_smem<MmaTile64>() <= 48 * 1024 && mma_smem<MmaTile32>() <= 48 * 1024,
              "the smaller tiles launch with no shared-memory attribute set");

// GitHub #971: the portable form of a call on `tile` (launch_plan.h's kFp8LinearTile*): a single product's on any
// of the three, the SwiGLU's on 128 x 128 alone (the caller's plan never names another for it).
template <int MODE>
void launch_portable(int32_t tile, const __nv_bfloat16 *x, uint32_t tokens, uint32_t rows, uint32_t cols, Fp8Weight w0,
                     Fp8Weight w1, void *y, uint32_t y_f32, cudaStream_t s) {
  namespace lp = ignis::launch_plan;
  if (MODE != 0) tile = lp::kFp8LinearTile128x128;
  const lp::Grid g = lp::fp8_linear_portable_tile_grid(tile, MODE != 0, rows, tokens);
  const dim3 grid(g.x, g.y);
  const int t = static_cast<int>(tokens), r = static_cast<int>(rows), c = static_cast<int>(cols), f = static_cast<int>(y_f32);
  if (MODE == 0 && tile == lp::kFp8LinearTile64x64) {
    fp8_mma_kernel<0, MmaTile64><<<grid, MmaTile64::THREADS, mma_smem<MmaTile64>(), s>>>(x, t, r, c, w0, w1, y, f);
  } else if (MODE == 0 && tile == lp::kFp8LinearTile32x64) {
    fp8_mma_kernel<0, MmaTile32><<<grid, MmaTile32::THREADS, mma_smem<MmaTile32>(), s>>>(x, t, r, c, w0, w1, y, f);
  } else {
    fp8_mma_kernel<MODE, MmaTile128><<<grid, MmaTile128::THREADS, kMmaSmem, s>>>(x, t, r, c, w0, w1, y, f);
  }
}

// ---- the row quantizer (GitHub #341) ---------------------------------------------------------

// One CTA per row: the row's amax (fmaxf, exact in any order), then its BF16 scale rounded up from
// amax / 448 so no code saturates, then the codes, eight at a time.
__global__ void __launch_bounds__(256) fp8_quantize_rows_kernel(const __nv_bfloat16 *__restrict__ w, int cols,
                                                                uint8_t *__restrict__ codes,
                                                                __nv_bfloat16 *__restrict__ scales) {
  __shared__ float warp_max[8];
  __shared__ float row_scale;
  const size_t r = blockIdx.x;
  const uint4 *row = reinterpret_cast<const uint4 *>(w + r * cols);
  const int chunks = cols / 8;
  float m = 0.0f;
  for (int c = threadIdx.x; c < chunks; c += blockDim.x) {
    const uint4 v = __ldg(row + c);
    const __nv_bfloat162 *b = reinterpret_cast<const __nv_bfloat162 *>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(b[i]);
      m = fmaxf(m, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
  if ((threadIdx.x & 31) == 0) warp_max[threadIdx.x >> 5] = m;
  __syncthreads();
  if (threadIdx.x == 0) {
    float amax = 0.0f;
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, warp_max[i]);
    const __nv_bfloat16 s = amax == 0.0f ? __float2bfloat16(1.0f) : __float2bfloat16_ru(__fdiv_rn(amax, 448.0f));
    scales[r] = s;
    row_scale = __bfloat162float(s);
  }
  __syncthreads();
  const float s = row_scale;
  uint2 *out = reinterpret_cast<uint2 *>(codes + r * cols);
  for (int c = threadIdx.x; c < chunks; c += blockDim.x) {
    const uint4 v = __ldg(row + c);
    const __nv_bfloat162 *b = reinterpret_cast<const __nv_bfloat162 *>(&v);
    uint16_t q[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(b[i]);
      q[i] = __nv_cvt_float2_to_fp8x2(make_float2(__fdiv_rn(f.x, s), __fdiv_rn(f.y, s)), __NV_SATFINITE, __NV_E4M3);
    }
    out[c] = make_uint2(static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 16),
                        static_cast<uint32_t>(q[2]) | (static_cast<uint32_t>(q[3]) << 16));
  }
}

std::atomic<bool> g_prepared[kMaxDevices];

int32_t require_fp8_prepared(const char *op) {
  int device = 0;
  const cudaError_t err = cudaGetDevice(&device);
  if (err != cudaSuccess) return fail(std::string(op) + ": " + cudaGetErrorString(err));
  if (device < 0 || device >= kMaxDevices || !g_prepared[device].load()) {
    return fail(std::string(op) + ": device " + std::to_string(device) +
                " is not prepared; call ignis_fp8_linear_prepare (or ignis_moe_prepare) at load");
  }
  return 0;
}

// GitHub #956: the equal-share form's plan for a call of `b_rows` B rows (a SwiGLU's gate and up rows
// together) on `device`, which holds the tiled form; no CTA where the form does not take the call (its
// offsets into x and its unit count past 32 bits, or a prepare that read no occupancy for it).
Fp8SharesPlan shares_plan_for(int device, uint64_t b_rows, uint64_t cols, uint64_t tokens, bool swiglu = false) {
  if (tokens * cols > 0x7FFFFFFFull || (b_rows + 127) / 128 * ((tokens + 15) / 16) > 0x7FFFFFFFull) {
    return Fp8SharesPlan{};
  }
  return fp8_shares_plan(device, static_cast<uint32_t>(b_rows), static_cast<uint32_t>(cols), static_cast<uint32_t>(tokens),
                         swiglu);
}

// The form's table of one weight (`w1` unread), or of a SwiGLU's gate `w0` and up `w1` into `y`.
Fp8Shares shares_of(Fp8Weight w0, Fp8Weight w1, uint32_t rows, void *y, bool swiglu) {
  Fp8Shares s{};
  s.codes[0] = w0.codes;
  s.scales[0] = w0.scales;
  if (swiglu) {
    s.codes[1] = w1.codes;
    s.scales[1] = w1.scales;
  }
  s.y[0] = y;
  s.first[1] = static_cast<int>(rows);
  s.count = 1;
  return s;
}

// GitHub #956, round 3: a BF16-out call of `s`'s segments (the products of one x side by side where
// `one_launch`) on the persistent form, where the switch lets it and its plan's time is no more than round
// 2's (`r2`, the equal-share form's plan of the same call): 1 launched, 0 not taken, -1 with the error
// recorded as `op`'s.
int32_t persistent_route(const char *op, int device, const __nv_bfloat16 *x, uint32_t tokens, uint32_t cols,
                         const Fp8Shares &s, const Fp8SharesPlan &r2, bool one_launch, cudaStream_t stream) {
  Fp8PersistentSwitch on = Fp8PersistentSwitch::kOn;
  try {
    on = fp8_persistent_switch();
  } catch (const std::invalid_argument &e) {
    return fail(std::string(op) + ": " + e.what());
  }
  if (on == Fp8PersistentSwitch::kOff || ignis::launch_plan::fp8_linear_persistent_r2_time(r2, one_launch) == 0) return 0;
  uint32_t rows[kShareSegments] = {};
  for (int i = 0; i < s.count; ++i) rows[i] = static_cast<uint32_t>(s.first[i + 1] - s.first[i]);
  const Fp8LinearPersistentPlan plan = fp8_persistent_plan(device, tokens, static_cast<uint32_t>(s.count), rows, true);
  if (!ignis::launch_plan::fp8_linear_persistent_takes(plan, r2, cols, one_launch)) return 0;
  const char *why = on == Fp8PersistentSwitch::kAtoms
                        ? fp8_persistent_launch(fp8_persistent_plan(device, tokens, static_cast<uint32_t>(s.count), rows, false),
                                                x, static_cast<int>(tokens), static_cast<int>(cols), s, stream)
                        : fp8_persistent_launch(plan, x, static_cast<int>(tokens), static_cast<int>(cols), s, stream);
  if (why != nullptr) return fail(std::string(op) + ": " + why);
  return check_launch(op) == 0 ? 1 : -1;
}

// `one_row`: the GEMV route's one-row form at every width (ignis_fp8_linear_swiglu_one_row's).
// `portable`: past the GEMV route, this file's MMA kernel whatever the device holds
// (ignis_fp8_linear_portable's).
template <int MODE>
int32_t launch(const char *op, Fp8Weight w0, Fp8Weight w1, uint32_t rows, uint32_t cols, const void *x,
               uint32_t tokens, void *y, uint32_t y_f32, cudaStream_t s, bool one_row = false, bool portable = false) {
  if (require_fp8_prepared(op) != 0) return -1;
  const __nv_bfloat16 *xb = static_cast<const __nv_bfloat16 *>(x);
  if ((tokens <= static_cast<uint32_t>(kGemvMaxTokens) || proto_wide(tokens)) && y_f32 != static_cast<uint32_t>(kGemvAdd) && !one_row) {
    // GitHub #819: the paired form wherever it takes the columns; the residual add keeps the
    // one-row form, which measured faster there (GitHub #678).
    const int chunks = sized_chunks(cols, MODE);
    if (chunks != 0) {
      const cudaError_t err = launch_sized<MODE>(static_cast<int>(tokens), chunks, s, xb, static_cast<int>(cols),
                                                 one_segment(w0, rows, y), w1, static_cast<int>(y_f32));
      if (err != cudaSuccess) return fail(std::string(op) + ": " + cudaGetErrorString(err));
      return check_launch(op);
    }
    if (MODE == 0 && cols <= kPairMaxCols) {
      launch_paired(static_cast<int>(tokens), s, xb, static_cast<int>(cols), one_segment(w0, rows, y),
                    static_cast<int>(y_f32));
      return check_launch(op);
    }
  }
  if (tokens <= static_cast<uint32_t>(kGemvMaxTokens)) {
    const int warps = 8;
    fp8_gemv_kernel<MODE><<<(rows + warps - 1) / warps, warps * 32, 0, s>>>(xb, static_cast<int>(tokens), static_cast<int>(rows),
                                                                          static_cast<int>(cols), w0, w1, y, static_cast<int>(y_f32));
  } else if (int device = 0; !portable && cudaGetDevice(&device) == cudaSuccess && fp8_tiled_here(device) &&
                             (MODE == 0 || shares_plan_for(device, 2ull * rows, cols, tokens, true).takes)) {
    const Fp8YMode mode = y_f32 == static_cast<uint32_t>(kGemvAdd) ? kYAdd : y_f32 != 0 ? kYF32 : kYBf16;
    const uint64_t b_rows = MODE == 0 ? rows : 2ull * rows;
    const Fp8SharesPlan plan = shares_plan_for(device, b_rows, cols, tokens, MODE != 0);
    if (MODE == 0 && mode == kYBf16) {
      // GitHub #956, round 3: the persistent form where its plan takes the call.
      const int32_t taken = persistent_route(op, device, xb, tokens, cols, shares_of(w0, w1, rows, y, false), plan, false, s);
      if (taken != 0) return taken > 0 ? 0 : -1;
    }
    if (plan.takes) {
      // GitHub #956: the equal-share form where its plan takes the call (launch_plan.h's
      // fp8_linear_shares_plan), the same bits, every SM at work until its end.
      fp8_shares_launch(plan, MODE == 0 ? static_cast<int>(mode) : kFp8Swiglu, xb, static_cast<int>(tokens),
                        static_cast<int>(cols), shares_of(w0, w1, rows, y, MODE != 0), s);
    } else {
      // GitHub #822: the tiled form, the same bits on a tile sized to the call.
      fp8_tiled_launch(fp8_tiled_pick(device, rows, tokens), mode, xb, static_cast<int>(tokens), static_cast<int>(rows),
                       static_cast<int>(cols), w0.codes, w0.scales, y, s);
    }
  } else {
    // GitHub #955: the portable form's grid, its launch plan's (launch_plan.h); GitHub #971: on the tile it
    // picks, the same bits on each.
    ignis::launch_plan::DeviceRecord card;
    if (const char *why = ignis::launch_plan::current_device_record(&card)) return fail(std::string(op) + ": " + why);
    launch_portable<MODE>(ignis::launch_plan::fp8_linear_portable_tile(card, MODE != 0, rows, tokens), xb, tokens, rows,
                          cols, w0, w1, y, y_f32, s);
  }
  return check_launch(op);
}

int32_t validate(const char *op, uint32_t rows, uint32_t cols, uint32_t tokens, const void *y) {
  // The MMA route stores two outputs at a time (float2 / bf16x2).
  if ((reinterpret_cast<uintptr_t>(y) & 7) != 0) return fail(std::string(op) + ": the output must be 8-byte aligned");
  if (rows == 0 || rows % 16 != 0) return fail(std::string(op) + ": rows must be a positive multiple of 16");
  if (cols == 0 || cols % 64 != 0) return fail(std::string(op) + ": cols must be a positive multiple of 64");
  if (tokens == 0) return fail(std::string(op) + ": tokens must be at least 1");
  return 0;
}

// The grouped calls' checks and their segment table `s` (GitHub #306), for `op`.
int32_t grouped_segments(const char *op, const ignis_fp8_segment *segments, uint32_t count, uint32_t cols,
                         const void *x, uint32_t tokens, Segments &s) {
  if (segments == nullptr || x == nullptr) return fail(std::string(op) + ": NULL pointer");
  if (count == 0 || count > IGNIS_FP8_MAX_SEGMENTS) {
    return fail(std::string(op) + ": 1.." + std::to_string(IGNIS_FP8_MAX_SEGMENTS) + " segments");
  }
  if (tokens == 0 || (tokens > static_cast<uint32_t>(kGemvMaxTokens) && !proto_wide(tokens))) {
    return fail(std::string(op) + ": the GEMV route's 1.." + std::to_string(kGemvMaxTokens) + " tokens");
  }
  if (reinterpret_cast<uintptr_t>(x) & 15) return fail(std::string(op) + ": x must be 16-byte aligned");
  s = Segments{};
  s.count = static_cast<int>(count);
  uint32_t total = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const ignis_fp8_segment &seg = segments[i];
    if (seg.weight == nullptr || seg.y == nullptr) return fail(std::string(op) + ": NULL pointer");
    if (validate(op, seg.rows, cols, tokens, seg.y) != 0) return -1;
    if (reinterpret_cast<uintptr_t>(seg.weight) & 15) {
      return fail(std::string(op) + ": every weight must be 16-byte aligned");
    }
    s.w[i] = fp8_weight(seg.weight, seg.rows, cols);
    s.y[i] = seg.y;
    s.first[i] = static_cast<int>(total);
    total += seg.rows;
  }
  s.first[count] = static_cast<int>(total);
  return require_fp8_prepared(op);
}

}  // namespace

}  // namespace ignis_moe

using namespace ignis_moe;

extern "C" int32_t ignis_fp8_linear_prepare(void) {
  int device = 0;
  cudaError_t err = cudaGetDevice(&device);
  if (err == cudaSuccess) {
    err = cudaFuncSetAttribute(fp8_mma_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kMmaSmem));
  }
  if (err == cudaSuccess) {
    err = cudaFuncSetAttribute(fp8_mma_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kMmaSmem));
  }
  if (err != cudaSuccess) return fail(std::string("ignis_fp8_linear_prepare: ") + cudaGetErrorString(err));
  if (device < 0 || device >= kMaxDevices) return fail("ignis_fp8_linear_prepare: device id out of range");
  // The review of spec #954: IGNIS_FP8_LINEAR_PERSISTENT read here, at load, and kept for the calls.
  try {
    read_fp8_persistent_switch();
  } catch (const std::invalid_argument &e) {
    return fail(std::string("ignis_fp8_linear_prepare: ") + e.what());
  }
  // GitHub #874: the SM count the sized GEMV's grid and the tiled route's tile are held to, the device
  // record's (GitHub #955), read here first so that no launch reads the card.
  ignis::launch_plan::DeviceRecord card;
  if (const char *why = ignis::launch_plan::device_record(device, &card)) {
    return fail(std::string("ignis_fp8_linear_prepare: ") + why);
  }
  // GitHub #822: the tiled route, where the device holds its image.
  bool tiled = false;
  if (fp8_tiled_prepare(device, tiled) != 0) return -1;
  g_prepared[device].store(true);
  return 0;
}

extern "C" const char *ignis_fp8_linear_last_error(void) { return last_error_cstr(); }

extern "C" int32_t ignis_fp8_linear(const void *weight, uint32_t rows, uint32_t cols, const void *x,
                                    uint32_t tokens, void *y, uint32_t y_f32, void *stream) {
  if (weight == nullptr || x == nullptr || y == nullptr) return fail("ignis_fp8_linear: NULL pointer");
  if (validate("ignis_fp8_linear", rows, cols, tokens, y) != 0) return -1;
  if ((reinterpret_cast<uintptr_t>(weight) | reinterpret_cast<uintptr_t>(x)) & 15) {
    return fail("ignis_fp8_linear: weight and x must be 16-byte aligned");
  }
  const Fp8Weight w = fp8_weight(weight, rows, cols);
  // The public flag is fp32 or BF16; the routes' third output (kGemvAdd) is ignis_fp8_linear_add's.
  return launch<0>("ignis_fp8_linear", w, w, rows, cols, x, tokens, y, y_f32 != 0 ? 1 : 0,
                   static_cast<cudaStream_t>(stream));
}

extern "C" int32_t ignis_fp8_linear_grouped(const ignis_fp8_segment *segments, uint32_t count, uint32_t cols,
                                            const void *x, uint32_t tokens, uint32_t y_f32, void *stream) {
  Segments s{};
  if (grouped_segments("ignis_fp8_linear_grouped", segments, count, cols, x, tokens, s) != 0) return -1;
  const int total = s.first[s.count];
  const int warps = 8;
  fp8_gemv_grouped_kernel<<<(total + warps - 1) / warps, warps * 32, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16 *>(x), static_cast<int>(tokens), static_cast<int>(cols), s,
      y_f32 != 0 ? 1 : 0);
  return check_launch("ignis_fp8_linear_grouped");
}

extern "C" int32_t ignis_fp8_linear_grouped_paired(const ignis_fp8_segment *segments, uint32_t count, uint32_t cols,
                                                   const void *x, uint32_t tokens, uint32_t y_f32, void *stream) {
  const char *op = "ignis_fp8_linear_grouped_paired";
  if (cols > kPairMaxCols) return fail(std::string(op) + ": at most " + std::to_string(kPairMaxCols) + " columns");
  Segments s{};
  if (grouped_segments(op, segments, count, cols, x, tokens, s) != 0) return -1;
  const cudaError_t err = launch_paired_any(static_cast<int>(tokens), static_cast<cudaStream_t>(stream),
                                            static_cast<const __nv_bfloat16 *>(x), static_cast<int>(cols), s,
                                            y_f32 != 0 ? 1 : 0);
  if (err != cudaSuccess) return fail(std::string(op) + ": " + cudaGetErrorString(err));
  return check_launch(op);
}

extern "C" uint64_t ignis_fp8_linear_paired_launches(void) { return g_paired_launches.load(std::memory_order_relaxed); }

extern "C" void ignis_fp8_proto_wide(int32_t mode) { g_proto_wide.store(mode, std::memory_order_relaxed); }

extern "C" void ignis_fp8_linear_set_dependent(int32_t on) {
  g_sized_dependent.store(on != 0, std::memory_order_relaxed);
}

extern "C" int32_t ignis_fp8_linear_add(const void *weight, uint32_t rows, uint32_t cols, const void *x,
                                        uint32_t tokens, void *residual, void *stream) {
  const char *op = "ignis_fp8_linear_add";
  if (weight == nullptr || x == nullptr || residual == nullptr) return fail(std::string(op) + ": NULL pointer");
  if (validate(op, rows, cols, tokens, residual) != 0) return -1;
  if ((reinterpret_cast<uintptr_t>(weight) | reinterpret_cast<uintptr_t>(x)) & 15) {
    return fail(std::string(op) + ": weight and x must be 16-byte aligned");
  }
  const Fp8Weight w = fp8_weight(weight, rows, cols);
  return launch<0>(op, w, w, rows, cols, x, tokens, residual, kGemvAdd, static_cast<cudaStream_t>(stream));
}

extern "C" uint64_t ignis_fp8_payload_bytes(uint32_t rows, uint32_t cols) {
  return scale_offset(rows, cols) + static_cast<uint64_t>(rows) * 2;
}

extern "C" int32_t ignis_fp8_quantize_rows(const void *w, uint32_t rows, uint32_t cols, void *payload, void *stream) {
  const char *op = "ignis_fp8_quantize_rows";
  if (w == nullptr || payload == nullptr) return fail(std::string(op) + ": NULL pointer");
  if (rows == 0 || rows > 0x7FFFFFFFu) return fail(std::string(op) + ": rows must be positive");
  if (cols == 0 || cols % 16 != 0 || cols > 0x7FFFFFFFu) return fail(std::string(op) + ": cols must be a positive multiple of 16");
  if ((reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(payload)) & 15) {
    return fail(std::string(op) + ": w and payload must be 16-byte aligned");
  }
  const cudaStream_t s = static_cast<cudaStream_t>(stream);
  uint8_t *p = static_cast<uint8_t *>(payload);
  const size_t codes = static_cast<size_t>(rows) * cols;
  const size_t scale_at = scale_offset(rows, cols);
  if (scale_at > codes) {
    const cudaError_t err = cudaMemsetAsync(p + codes, 0, scale_at - codes, s);
    if (err != cudaSuccess) return fail(std::string(op) + ": " + cudaGetErrorString(err));
  }
  fp8_quantize_rows_kernel<<<rows, 256, 0, s>>>(static_cast<const __nv_bfloat16 *>(w), static_cast<int>(cols), p,
                                                reinterpret_cast<__nv_bfloat16 *>(p + scale_at));
  return check_launch(op);
}

extern "C" int32_t ignis_fp8_linear_swiglu(const void *gate, const void *up, uint32_t rows, uint32_t cols,
                                           const void *x, uint32_t tokens, void *h, void *stream) {
  if (gate == nullptr || up == nullptr || x == nullptr || h == nullptr) return fail("ignis_fp8_linear_swiglu: NULL pointer");
  if (validate("ignis_fp8_linear_swiglu", rows, cols, tokens, h) != 0) return -1;
  if ((reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(up) | reinterpret_cast<uintptr_t>(x)) & 15) {
    return fail("ignis_fp8_linear_swiglu: weights and x must be 16-byte aligned");
  }
  return launch<1>("ignis_fp8_linear_swiglu", fp8_weight(gate, rows, cols), fp8_weight(up, rows, cols), rows, cols, x,
                   tokens, h, 0, static_cast<cudaStream_t>(stream));
}

extern "C" int32_t ignis_fp8_linear_swiglu_one_row(const void *gate, const void *up, uint32_t rows, uint32_t cols,
                                                   const void *x, uint32_t tokens, void *h, void *stream) {
  const char *op = "ignis_fp8_linear_swiglu_one_row";
  if (gate == nullptr || up == nullptr || x == nullptr || h == nullptr) return fail(std::string(op) + ": NULL pointer");
  if (validate(op, rows, cols, tokens, h) != 0) return -1;
  if (tokens > static_cast<uint32_t>(kGemvMaxTokens)) {
    return fail(std::string(op) + ": the GEMV route's 1.." + std::to_string(kGemvMaxTokens) + " tokens");
  }
  if ((reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(up) | reinterpret_cast<uintptr_t>(x)) & 15) {
    return fail(std::string(op) + ": weights and x must be 16-byte aligned");
  }
  return launch<1>(op, fp8_weight(gate, rows, cols), fp8_weight(up, rows, cols), rows, cols, x, tokens, h, 0,
                   static_cast<cudaStream_t>(stream), true);
}

// ---- GitHub #822: the tensor-core route's two forms, for the tests and the bench ----------------

static_assert(IGNIS_FP8_Y_BF16 == kYBf16 && IGNIS_FP8_Y_F32 == kYF32 && IGNIS_FP8_Y_ADD == kYAdd,
              "the header's output forms are the tiled route's");
static_assert(IGNIS_FP8_TILES == kTileCount, "the header counts the tiled route's tiles");
static_assert(IGNIS_FP8_MAX_SEGMENTS == kShareSegments, "the equal-share form takes the grouped calls' segments");

namespace {

// The single linear's and the residual add's checks, then `run` on the weight.
template <class Run>
int32_t checked(const char *op, const void *weight, uint32_t rows, uint32_t cols, const void *x, uint32_t tokens, void *y,
                uint32_t y_mode, Run run) {
  if (weight == nullptr || x == nullptr || y == nullptr) return fail(std::string(op) + ": NULL pointer");
  if (y_mode > IGNIS_FP8_Y_ADD) return fail(std::string(op) + ": y_mode is 0 (BF16), 1 (fp32) or 2 (the residual add)");
  if (validate(op, rows, cols, tokens, y) != 0) return -1;
  if ((reinterpret_cast<uintptr_t>(weight) | reinterpret_cast<uintptr_t>(x)) & 15) {
    return fail(std::string(op) + ": weight and x must be 16-byte aligned");
  }
  return run(fp8_weight(weight, rows, cols));
}

}  // namespace

extern "C" int32_t ignis_fp8_linear_portable(const void *weight, uint32_t rows, uint32_t cols, const void *x,
                                             uint32_t tokens, void *y, uint32_t y_mode, void *stream) {
  const char *op = "ignis_fp8_linear_portable";
  return checked(op, weight, rows, cols, x, tokens, y, y_mode, [&](Fp8Weight w) {
    if (tokens <= static_cast<uint32_t>(kGemvMaxTokens)) {
      return fail(std::string(op) + ": the tensor-core route's widths, past " + std::to_string(kGemvMaxTokens) + " tokens");
    }
    const uint32_t y_f32 = y_mode == IGNIS_FP8_Y_ADD ? static_cast<uint32_t>(kGemvAdd) : y_mode;
    return launch<0>(op, w, w, rows, cols, x, tokens, y, y_f32, static_cast<cudaStream_t>(stream), false, true);
  });
}

extern "C" int32_t ignis_fp8_linear_portable_at(const void *weight, uint32_t rows, uint32_t cols, const void *x,
                                                uint32_t tokens, void *y, uint32_t y_mode, uint32_t tile, void *stream) {
  const char *op = "ignis_fp8_linear_portable_at";
  return checked(op, weight, rows, cols, x, tokens, y, y_mode, [&](Fp8Weight w) {
    if (tokens <= static_cast<uint32_t>(kGemvMaxTokens)) {
      return fail(std::string(op) + ": the tensor-core route's widths, past " + std::to_string(kGemvMaxTokens) + " tokens");
    }
    if (tile >= IGNIS_FP8_TILES) {
      return fail(std::string(op) + ": tile " + std::to_string(tile) + " is none of the " + std::to_string(IGNIS_FP8_TILES));
    }
    if (require_fp8_prepared(op) != 0) return -1;
    const uint32_t y_f32 = y_mode == IGNIS_FP8_Y_ADD ? static_cast<uint32_t>(kGemvAdd) : y_mode;
    launch_portable<0>(static_cast<int32_t>(tile), static_cast<const __nv_bfloat16 *>(x), tokens, rows, cols, w, w, y, y_f32,
                       static_cast<cudaStream_t>(stream));
    return check_launch(op);
  });
}

extern "C" int32_t ignis_fp8_linear_tiled(const void *weight, uint32_t rows, uint32_t cols, const void *x, uint32_t tokens,
                                          void *y, uint32_t y_mode, uint32_t tile, void *stream) {
  const char *op = "ignis_fp8_linear_tiled";
  return checked(op, weight, rows, cols, x, tokens, y, y_mode, [&](Fp8Weight w) {
    if (tile >= IGNIS_FP8_TILES) {
      return fail(std::string(op) + ": tile " + std::to_string(tile) + " of 0.." + std::to_string(IGNIS_FP8_TILES - 1));
    }
    if (require_fp8_prepared(op) != 0) return -1;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || !fp8_tiled_here(device)) {
      return fail(std::string(op) + ": this device holds no image of the tiled route (the sm_120a set)");
    }
    fp8_tiled_launch(static_cast<Fp8Tile>(tile), static_cast<Fp8YMode>(y_mode), static_cast<const __nv_bfloat16 *>(x),
                     static_cast<int>(tokens), static_cast<int>(rows), static_cast<int>(cols), w.codes, w.scales, y,
                     static_cast<cudaStream_t>(stream));
    return check_launch(op);
  });
}

extern "C" int32_t ignis_fp8_linear_tiled_here(void) {
  int device = 0;
  return cudaGetDevice(&device) == cudaSuccess && fp8_tiled_here(device) ? 1 : 0;
}

extern "C" uint64_t ignis_fp8_linear_tiled_launches(void) { return fp8_tiled_launches(); }

// ---- GitHub #956: the equal-share form ------------------------------------------------------------

namespace {

// Where the current device holds the tiled route's image: its id, else -1 with the error recorded
// as `op`'s.
int tiled_device(const char *op) {
  if (require_fp8_prepared(op) != 0) return -1;
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || !fp8_tiled_here(device)) {
    fail(std::string(op) + ": this device holds no image of the tiled route (the sm_120a set)");
    return -1;
  }
  return device;
}

}  // namespace

extern "C" int32_t ignis_fp8_linear_shares(const void *weight, uint32_t rows, uint32_t cols, const void *x,
                                           uint32_t tokens, void *y, uint32_t y_mode, void *stream) {
  const char *op = "ignis_fp8_linear_shares";
  return checked(op, weight, rows, cols, x, tokens, y, y_mode, [&](Fp8Weight w) {
    if (tokens <= static_cast<uint32_t>(kGemvMaxTokens)) {
      return fail(std::string(op) + ": the tensor-core route's widths, past " + std::to_string(kGemvMaxTokens) + " tokens");
    }
    const int device = tiled_device(op);
    if (device < 0) return -1;
    const Fp8SharesPlan plan = shares_plan_for(device, rows, cols, tokens);
    if (plan.ctas <= 0) return fail(std::string(op) + ": the call is past the form's 32-bit offsets");
    fp8_shares_launch(plan, static_cast<int>(y_mode), static_cast<const __nv_bfloat16 *>(x), static_cast<int>(tokens),
                      static_cast<int>(cols), shares_of(w, w, rows, y, false), static_cast<cudaStream_t>(stream));
    return check_launch(op);
  });
}

extern "C" int32_t ignis_fp8_linear_swiglu_portable(const void *gate, const void *up, uint32_t rows, uint32_t cols,
                                                    const void *x, uint32_t tokens, void *h, void *stream) {
  const char *op = "ignis_fp8_linear_swiglu_portable";
  if (gate == nullptr || up == nullptr || x == nullptr || h == nullptr) return fail(std::string(op) + ": NULL pointer");
  if (validate(op, rows, cols, tokens, h) != 0) return -1;
  if (tokens <= static_cast<uint32_t>(kGemvMaxTokens)) {
    return fail(std::string(op) + ": the tensor-core route's widths, past " + std::to_string(kGemvMaxTokens) + " tokens");
  }
  if ((reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(up) | reinterpret_cast<uintptr_t>(x)) & 15) {
    return fail(std::string(op) + ": weights and x must be 16-byte aligned");
  }
  return launch<1>(op, fp8_weight(gate, rows, cols), fp8_weight(up, rows, cols), rows, cols, x, tokens, h, 0,
                   static_cast<cudaStream_t>(stream), false, true);
}

extern "C" int32_t ignis_fp8_linear_swiglu_shares(const void *gate, const void *up, uint32_t rows, uint32_t cols,
                                                  const void *x, uint32_t tokens, void *h, void *stream) {
  const char *op = "ignis_fp8_linear_swiglu_shares";
  if (gate == nullptr || up == nullptr || x == nullptr || h == nullptr) return fail(std::string(op) + ": NULL pointer");
  if (validate(op, rows, cols, tokens, h) != 0) return -1;
  if (tokens <= static_cast<uint32_t>(kGemvMaxTokens)) {
    return fail(std::string(op) + ": the tensor-core route's widths, past " + std::to_string(kGemvMaxTokens) + " tokens");
  }
  if ((reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(up) | reinterpret_cast<uintptr_t>(x)) & 15) {
    return fail(std::string(op) + ": weights and x must be 16-byte aligned");
  }
  const int device = tiled_device(op);
  if (device < 0) return -1;
  const Fp8SharesPlan plan = shares_plan_for(device, 2ull * rows, cols, tokens, true);
  if (plan.ctas <= 0) return fail(std::string(op) + ": the call is past the form's 32-bit offsets");
  fp8_shares_launch(plan, kFp8Swiglu, static_cast<const __nv_bfloat16 *>(x), static_cast<int>(tokens), static_cast<int>(cols),
                    shares_of(fp8_weight(gate, rows, cols), fp8_weight(up, rows, cols), rows, h, true),
                    static_cast<cudaStream_t>(stream));
  return check_launch(op);
}

extern "C" int32_t ignis_fp8_linear_segments(const ignis_fp8_segment *segments, uint32_t count, uint32_t cols,
                                             const void *x, uint32_t tokens, void *stream) {
  const char *op = "ignis_fp8_linear_segments";
  if (segments == nullptr || x == nullptr) return fail(std::string(op) + ": NULL pointer");
  if (count == 0 || count > IGNIS_FP8_MAX_SEGMENTS) {
    return fail(std::string(op) + ": 1.." + std::to_string(IGNIS_FP8_MAX_SEGMENTS) + " segments");
  }
  if (tokens <= static_cast<uint32_t>(kGemvMaxTokens)) {
    return fail(std::string(op) + ": the tensor-core route's widths, past " + std::to_string(kGemvMaxTokens) + " tokens");
  }
  if (reinterpret_cast<uintptr_t>(x) & 15) return fail(std::string(op) + ": x must be 16-byte aligned");
  uint64_t total = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const ignis_fp8_segment &seg = segments[i];
    if (seg.weight == nullptr || seg.y == nullptr) return fail(std::string(op) + ": NULL pointer");
    if (validate(op, seg.rows, cols, tokens, seg.y) != 0) return -1;
    if (reinterpret_cast<uintptr_t>(seg.weight) & 15) return fail(std::string(op) + ": every weight must be 16-byte aligned");
    total += seg.rows;
  }
  if (total > 0x7FFFFFFFu) return fail(std::string(op) + ": more than 2^31 - 1 rows");
  if (require_fp8_prepared(op) != 0) return -1;
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  int device = 0;
  const bool here = cudaGetDevice(&device) == cudaSuccess && fp8_tiled_here(device);
  const Fp8SharesPlan plan = here ? shares_plan_for(device, total, cols, tokens) : Fp8SharesPlan{};
  Fp8Shares s{};
  for (uint32_t i = 0; i < count; ++i) {
    const Fp8Weight w = fp8_weight(segments[i].weight, segments[i].rows, cols);
    s.codes[i] = w.codes;
    s.scales[i] = w.scales;
    s.y[i] = segments[i].y;
    s.first[i + 1] = s.first[i] + static_cast<int>(segments[i].rows);
  }
  s.count = static_cast<int>(count);
  if (here) {
    // GitHub #956, round 3: the persistent form where its plan takes the call.
    const int32_t taken = persistent_route(op, device, static_cast<const __nv_bfloat16 *>(x), tokens, cols, s, plan, true, st);
    if (taken != 0) return taken > 0 ? 0 : -1;
  }
  if (plan.ctas <= 0) {
    // No image of the form (or a call past its offsets): each segment on ignis_fp8_linear's route.
    for (uint32_t i = 0; i < count; ++i) {
      const Fp8Weight w = fp8_weight(segments[i].weight, segments[i].rows, cols);
      if (launch<0>(op, w, w, segments[i].rows, cols, x, tokens, segments[i].y, 0, st) != 0) return -1;
    }
    return 0;
  }
  fp8_shares_launch(plan, kYBf16, static_cast<const __nv_bfloat16 *>(x), static_cast<int>(tokens), static_cast<int>(cols), s,
                    st);
  return check_launch(op);
}

extern "C" int32_t ignis_fp8_linear_persistent(const ignis_fp8_segment *segments, uint32_t count, uint32_t cols,
                                               const void *x, uint32_t tokens, void *stream) {
  const char *op = "ignis_fp8_linear_persistent";
  if (segments == nullptr || x == nullptr) return fail(std::string(op) + ": NULL pointer");
  if (count == 0 || count > IGNIS_FP8_MAX_SEGMENTS) {
    return fail(std::string(op) + ": 1.." + std::to_string(IGNIS_FP8_MAX_SEGMENTS) + " segments");
  }
  if (tokens <= static_cast<uint32_t>(kGemvMaxTokens)) {
    return fail(std::string(op) + ": the tensor-core route's widths, past " + std::to_string(kGemvMaxTokens) + " tokens");
  }
  if (reinterpret_cast<uintptr_t>(x) & 15) return fail(std::string(op) + ": x must be 16-byte aligned");
  Fp8Shares s{};
  uint32_t rows[IGNIS_FP8_MAX_SEGMENTS] = {};
  for (uint32_t i = 0; i < count; ++i) {
    const ignis_fp8_segment &seg = segments[i];
    if (seg.weight == nullptr || seg.y == nullptr) return fail(std::string(op) + ": NULL pointer");
    if (validate(op, seg.rows, cols, tokens, seg.y) != 0) return -1;
    if (reinterpret_cast<uintptr_t>(seg.weight) & 15) return fail(std::string(op) + ": every weight must be 16-byte aligned");
    const Fp8Weight w = fp8_weight(seg.weight, seg.rows, cols);
    s.codes[i] = w.codes;
    s.scales[i] = w.scales;
    s.y[i] = seg.y;
    s.first[i + 1] = s.first[i] + static_cast<int>(seg.rows);
    rows[i] = seg.rows;
  }
  s.count = static_cast<int>(count);
  const int device = tiled_device(op);
  if (device < 0) return -1;
  bool atoms = false;
  try {
    atoms = fp8_persistent_switch() == Fp8PersistentSwitch::kAtoms;
  } catch (const std::invalid_argument &e) {
    return fail(std::string(op) + ": " + e.what());
  }
  const Fp8LinearPersistentPlan plan = fp8_persistent_plan(device, tokens, count, rows, !atoms);
  if (plan.ctas == 0) return fail(std::string(op) + ": the device holds no room for the form, or the call is past its 32-bit atoms");
  if (const char *why = fp8_persistent_launch(plan, static_cast<const __nv_bfloat16 *>(x), static_cast<int>(tokens),
                                              static_cast<int>(cols), s, static_cast<cudaStream_t>(stream))) {
    return fail(std::string(op) + ": " + why);
  }
  return check_launch(op);
}
