// ignis kernel leaf: the work units of the trellis decode kernels -- OURS (moe_decode.cu, which
// describes them, and moe_decode_verify.cu, GitHub #986). Leaf-internal.
//
// A unit is an expert's block of output columns over a unit's rows. `S` is the kernel's shared state
// (UnitScratch and what the kernel adds), `Rows` the unit's rows:
//
//   count        rows of the unit, at most kDecodeMaxTokens
//   token(i)     the call's token of row i
//   keeps(i)     whether that token selected the expert (a row that did not reaches no output)
//   weight(i)    its routing weight for it
//   gate_up(), h()        the rows' fixed-point sums, zero between calls, and SwiGLU outputs, row after row
//   arrivals(), ready()   the expert's counters: one a gate/up block, and the blocks of h done
//   index()      what a trace names the expert by
#ifndef IGNIS_MOE_DECODE_UNITS_CUH
#define IGNIS_MOE_DECODE_UNITS_CUH

#include "moe_decode_common.cuh"
#include "moe_trace.h"
#include "trellis_decode.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace ignis_moe::IGNIS_MOE_SET {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kSplitK = kHidden / kDecodeSplits;  // the k range of every unit, both kinds (640 on Flash-Next)
static_assert(kSplitK == kInter, "gate/up and down units are one shape");
constexpr int kKTiles = kSplitK / 16;              // 40 on Flash-Next
constexpr int kAStride = kSplitK + 8;              // fp16 per A row, padded off the bank stride

// The units' part of a kernel's shared state.
struct UnitScratch {
  int is_last;
  float scale[kDecodeMaxTokens];
  float blockmax[kDecodeMaxTokens][kSplitK / 128];
  float xh[kDecodeMaxTokens][kSplitK];  // rotated rows; the epilogues' scratch afterwards
  __half a[kDecodeMaxTokens][kAStride];
};

// Rotate `tokens` rows of 640 inputs (input `in(t, k)` times suh[k]) into s.a as fp16, each
// row scaled by its own power of two (s.scale) so its largest entry sits in [2^13, 2^14).
template <typename S, typename In>
__device__ void prepare_a(S &s, int tokens, const __half *suh, In in) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  for (int p = warp; p < tokens * (kSplitK / 128); p += kWarps) {
    const int t = p / (kSplitK / 128);
    const int blk = p % (kSplitK / 128);
    float v[4];
    float m = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int k = blk * 128 + 4 * lane + q;
      v[q] = in(t, k) * __half2float(suh[k]);
    }
    warp_hadamard128(v);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      s.xh[t][blk * 128 + 4 * lane + q] = v[q];
      m = fmaxf(m, fabsf(v[q]));
    }
    m = warp_max(m);
    if (lane == 0) s.blockmax[t][blk] = m;
  }
  __syncthreads();
  if (threadIdx.x < tokens) {
    float m = 0.0f;
    for (int blk = 0; blk < kSplitK / 128; ++blk) m = fmaxf(m, s.blockmax[threadIdx.x][blk]);
    s.scale[threadIdx.x] = fp16_operand_scale(m);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < tokens * kSplitK; i += blockDim.x) {
    const int t = i / kSplitK;
    const int k = i % kSplitK;
    s.a[t][k] = __float2half_rn(s.xh[t][k] * s.scale[t]);
  }
  __syncthreads();
}

// The lane's word of each of the warp's 40 tiles, tile kt at base + kt * stride u32 words.
template <int K2>
__device__ __forceinline__ void load_tiles(const uint32_t *base, int stride, uint32_t (&words)[kKTiles]) {
  constexpr int tile_words = ignis_trellis::tile_words(K2);
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int kt = 0; kt < kKTiles; ++kt) words[kt] = lane < tile_words ? __ldg(base + kt * stride + lane) : 0u;
}

// acc += A(tokens x 640) . W(640 x 16) for the warp's tile, from the words load_tiles fetched.
template <int K2, typename S>
__device__ __forceinline__ void mma_tiles(const S &s, int tokens, const uint32_t (&words)[kKTiles],
                                          float (&acc)[2][4]) {
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int c = lane & 3;
  const bool row = g < tokens;
  const ignis_trellis::LanePlan plan = ignis_trellis::lane_plan(K2, lane);
#pragma unroll
  for (int kt = 0; kt < kKTiles; ++kt) {
    const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, words[kt], plan.w0);
    const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, words[kt], plan.w1);
    uint32_t frag[4];
    ignis_trellis::decode_fragment<K2>(w0, w1, plan, frag);
    const int k = kt * 16 + 2 * c;
    uint32_t a[4] = {0u, 0u, 0u, 0u};
    if (row) {
      a[0] = *reinterpret_cast<const uint32_t *>(&s.a[g][k]);
      a[2] = *reinterpret_cast<const uint32_t *>(&s.a[g][k + 8]);
    }
    mma_f16(acc[0], a, frag[0], frag[1]);
    mma_f16(acc[1], a, frag[2], frag[3]);
  }
}

template <int K2, bool kTrace, typename S, typename Rows>
__device__ void gate_up_unit(S &s, const Rows &rows, const __nv_bfloat16 *x, unsigned long long *trace, int ticket, int cb,
                             int split, const ignis_moe_slot &slot) {
  UnitStamps st;
  if constexpr (kTrace) st.begin = global_ns();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int tokens = rows.count;
  const RecordPlanes planes = record_planes(slot, kHidden, kGateUpOut, K2);
  const uint32_t *trellis = planes.trellis;
  const __half *suh = planes.suh;
  const __half *svh = planes.svh;
  const int k0 = split * kSplitK;
  constexpr int words = ignis_trellis::tile_words(K2);
  constexpr int tiles_n = kGateUpOut / 16;

  // Every weight load of the unit first; the rotation overlaps them.
  uint32_t w[kKTiles];
  load_tiles<K2>(trellis + (static_cast<size_t>(k0 / 16) * tiles_n + 8 * cb + warp) * words, tiles_n * words, w);
  prepare_a(s, tokens, suh + k0, [&](int t, int k) {
    return __bfloat162float(x[static_cast<size_t>(rows.token(t)) * kHidden + k0 + k]);
  });
  if constexpr (kTrace) st.ready = global_ns();
  float acc[2][4] = {};
  mma_tiles<K2>(s, tokens, w, acc);
  if constexpr (kTrace) st.mma = global_ns();

  const int g = lane >> 2;
  const int c = lane & 3;
  if (g < tokens) {
    const float inv = 1.0f / s.scale[g];
    long long *dst = rows.gate_up() + static_cast<size_t>(g) * kGateUpOut + 128 * cb + warp * 16 + 2 * c;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      add_fixed(dst + hf * 8, acc[hf][0] * inv);
      add_fixed(dst + hf * 8 + 1, acc[hf][1] * inv);
    }
  }
  __threadfence();
  __syncthreads();
  const int b = cb % kGateUpBlocks;
  if (threadIdx.x == 0) {
    const uint32_t before = atomicAdd(rows.arrivals() + b, 1u);
    s.is_last = before == 2 * kDecodeSplits - 1;
  }
  __syncthreads();
  if (!s.is_last) {
    if constexpr (kTrace) {
      st.end = global_ns();
      trace_unit(trace, ticket, 0, rows.index(), cb, split, st);
    }
    return;
  }

  // Eighth arrival for the expert's block b: read gate and up back, rotate, scale, SwiGLU; zero what was read.
  __threadfence();
  float(*y)[256] = reinterpret_cast<float(*)[256]>(&s.xh[0][0]);
  long long *row = rows.gate_up();
  for (int i = threadIdx.x; i < tokens * 256; i += blockDim.x) {
    const int t = i / 256;
    const int col = i % 256;
    long long *at = row + static_cast<size_t>(t) * kGateUpOut + (col < 128 ? 0 : kInter) + 128 * b + (col & 127);
    y[t][col] = from_fixed(__ldcg(at));
    *at = 0;
  }
  __syncthreads();
  for (int q2 = warp; q2 < 2 * tokens; q2 += kWarps) {
    const int t = q2 >> 1;
    const int half = q2 & 1;
    float v[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) v[q] = y[t][half * 128 + 4 * lane + q];
    warp_hadamard128(v);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int col = (half ? kInter : 0) + 128 * b + 4 * lane + q;
      y[t][half * 128 + 4 * lane + q] = v[q] * __half2float(svh[col]);
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < tokens * 128; i += blockDim.x) {
    const int t = i / 128;
    const int j = i % 128;
    rows.h()[static_cast<size_t>(t) * kInter + 128 * b + j] = silu(y[t][j]) * y[t][128 + j];
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    rows.arrivals()[b] = 0;
    __threadfence();
    atomicAdd(rows.ready(), 1u);
  }
  if constexpr (kTrace) {
    st.end = global_ns();
    st.extra = 1;
    trace_unit(trace, ticket, 0, rows.index(), cb, split, st);
  }
}

template <int K2, bool kTrace, typename S, typename Rows>
__device__ void down_unit(S &s, const Rows &rows, long long *out, unsigned long long *trace, int ticket, int cb,
                          const ignis_moe_slot &slot) {
  UnitStamps st;
  if constexpr (kTrace) st.begin = global_ns();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int tokens = rows.count;
  const RecordPlanes planes = record_planes(slot, kInter, kHidden, K2);
  const uint32_t *trellis = planes.trellis;
  const __half *suh = planes.suh;
  const __half *svh = planes.svh;
  constexpr int words = ignis_trellis::tile_words(K2);
  constexpr int tiles_n = kHidden / 16;

  // The weights do not depend on h: their loads are in flight while the unit waits for it.
  uint32_t w[kKTiles];
  load_tiles<K2>(trellis + static_cast<size_t>(8 * cb + warp) * words, tiles_n * words, w);
  if (threadIdx.x == 0) {
    unsigned long long w0 = 0;
    if constexpr (kTrace) w0 = global_ns();
    while (ld_acquire(rows.ready()) < static_cast<uint32_t>(kGateUpBlocks)) __nanosleep(64);
    if constexpr (kTrace) st.extra = global_ns() - w0;
  }
  __syncthreads();
  const float *h = rows.h();
  prepare_a(s, tokens, suh, [&](int t, int k) { return __ldcg(h + static_cast<size_t>(t) * kInter + k); });
  if constexpr (kTrace) st.ready = global_ns();
  float acc[2][4] = {};
  mma_tiles<K2>(s, tokens, w, acc);
  if constexpr (kTrace) st.mma = global_ns();

  float(*y)[128] = reinterpret_cast<float(*)[128]>(&s.xh[0][0]);
  const int g = lane >> 2;
  const int c = lane & 3;
  __syncthreads();  // every warp is done reading s.xh's rotated rows before y reuses them
  if (g < tokens) {
    const float inv = 1.0f / s.scale[g];
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int col = warp * 16 + hf * 8 + 2 * c;
      y[g][col] = acc[hf][0] * inv;
      y[g][col + 1] = acc[hf][1] * inv;
    }
  }
  __syncthreads();
  if (warp < tokens && rows.keeps(warp)) {
    float v[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) v[q] = y[warp][4 * lane + q];
    warp_hadamard128(v);
    const float wt = rows.weight(warp);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int col = 128 * cb + 4 * lane + q;
      add_fixed(out + static_cast<size_t>(rows.token(warp)) * kHidden + col, wt * (v[q] * __half2float(svh[col])));
    }
  }
  __syncthreads();
  if constexpr (kTrace) {
    st.end = global_ns();
    trace_unit(trace, ticket, 1, rows.index(), cb, 0, st);
  }
}

}  // namespace
}  // namespace ignis_moe::IGNIS_MOE_SET

#endif  // IGNIS_MOE_DECODE_UNITS_CUH
