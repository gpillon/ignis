// ignis kernel leaf: the routed experts of a prefill chunk on the integer MMA -- OURS
// (kernel/include/ignis_moe.h, IGNIS_MOE_PREFILL_W8A8, GitHub #825).
//
// The grouping of moe_prefill.cu and its items of up to 64 rows of one expert; a CTA an item x
// 256 output columns, its 8 warps along the columns over every m16 block of the item's rows, so
// every weight tile is decoded once per CTA; multiplied in the forms a GeForce card runs at full
// rate on every architecture it is built for (ADR 0080): s8 x u8 -> s32 `mma.sync` m16n8k32.
//
//   weights  The codebook value of a trellis step is c (1024 + s) + b, s the byte sum of the
//            hashed state, an integer in [0, 1020], c = fp16 0x1EEE and b = fp16 0xC931. Here
//            it is taken as w' = 4c u + d with u = (s + 2) >> 2 in [0, 255] and d = 1024 c + b:
//            one DP4A with weights 64 and accumulator 128 gives 64 (s + 2), whose byte 1 is u,
//            and three PRMTs pack four. |w' - w| <= 2c plus w's own fp16 rounding (the codebook's
//            standard deviation is 1).
//            A lane's 8 states of tile (kt) and of tile (kt + 1) are its two B registers of the
//            m16n8k32 MMAs of the tile's two n8 halves, once the k order inside every 16 inputs
//            is read as MMA position 4 t + i <-> input 2 t + {0, 1, 8, 9}[i]. The activations
//            are written in that order, so the product is the same sum.
//   inputs   Rotated as the F16 route rotates them (x o suh, the 128-wide Hadamard), then one
//            int8 scale per (row, 128 inputs): q = rn(a / s), s = max |a| / 127. A k-block's s32
//            sums fold into fp32 accumulators times the row's s; the w' offset is one term per row,
//            d sum_b s_b sum_k q, so a column's value is 4c acc + d term.
//   gate/up  Its epilogue rotates back, applies svh and SwiGLU, and makes down's input block b:
//            times down's suh, rotated, int8 per (row, b), with s and s sum q kept per (row, b).
//   down     Reads that block by cp.async; its epilogue rotates back, applies svh and the routing
//            weight, and adds into the fixed-point accumulator with lanes on consecutive int64s.
// A row's result depends on that row only (its scales, its sums, an MMA row's independence):
// the rows beside it in a call, and so where a prompt is cut into calls, move no bit.

#include "int8_quant.cuh"
#include "moe_workspace.cuh"
#include "trellis_decode.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace ignis_moe::IGNIS_MOE_SET {
namespace {

constexpr int kThreads = 512;
constexpr int kWarps = kThreads / 32;
constexpr int kTilesPerWarp = 16 / kWarps;  // 16-column trellis tiles of the CTA's 256 columns, a warp
constexpr int kA8Stride = 128 + 16;  // int8 per A row of one k-block, padded off the bank stride
static_assert(kHidden % 256 == 0 && kInter % 128 == 0, "the CTA tiles");

// The two constants of the codebook's affine map, as the trellis decode reads them.
__device__ __forceinline__ float codebook_c() { return __half2float(__ushort_as_half(0x1EEE)); }
__device__ __forceinline__ float codebook_d() { return 1024.0f * codebook_c() + __half2float(__ushort_as_half(0xC931)); }

__device__ __forceinline__ void mma_s8u8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// A lane's eight u of one tile, as two B registers: states 0-3 (n8 half 0) and 4-7 (half 1).
template <int K2>
__device__ __forceinline__ void decode_u8(uint32_t word0, uint32_t word1, const ignis_trellis::LanePlan &plan,
                                          uint32_t &half0, uint32_t &half1) {
  const uint64_t window = ((static_cast<uint64_t>(word0) << 32) | word1) << plan.off;
  const uint32_t hi = static_cast<uint32_t>(window >> 32), lo = static_cast<uint32_t>(window);
  uint32_t d[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int sh = ignis_trellis::state_shift(K2, j);
    const uint32_t raw = sh >= 32 ? hi >> (sh - 32) : __funnelshift_r(lo, hi, sh);
    d[j] = __dp4a((raw & 0xFFFFu) * ignis_trellis::kMul1, 0x40404040u, 128u);  // 64 (s + 2): u in byte 1
  }
  half0 = __byte_perm(__byte_perm(d[0], d[1], 0x0051), __byte_perm(d[2], d[3], 0x0051), 0x5410);
  half1 = __byte_perm(__byte_perm(d[4], d[5], 0x0051), __byte_perm(d[6], d[7], 0x0051), 0x5410);
}

// Byte offset, inside its 16 inputs, of the pair (2 j, 2 j + 1): MMA positions 4 (j % 4) + 2 (j / 4).
__device__ __forceinline__ int pair_offset(int j) { return 4 * (j & 3) + 2 * (j >> 2); }

// Quantizes a lane's 4 rotated inputs (128 * blk + 4 lane + q) of one row into `dst` (the row's
// 128 bytes of this block, in MMA order); returns the row's scale s and sets `sum_q` (warp-wide).
// An input that is not finite traps, as a non-finite contribution does on the F16 route: as an
// int8 code it would become a finite wrong number. The block's scale and codes are int8_quant.cuh's
// A8 rule, every input finite.
__device__ __forceinline__ float quantize_block(const float (&v)[4], int8_t *dst, int &sum_q) {
  const int lane = threadIdx.x & 31;
  const bool finite = ignis_int8::finite(v[0]) && ignis_int8::finite(v[1]) && ignis_int8::finite(v[2]) &&
                      ignis_int8::finite(v[3]);
  if (!__all_sync(0xFFFFFFFFu, finite)) { __trap(); }
  const float amax = warp_max(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
  const ignis_int8::Scale rs = ignis_int8::row_scale(amax, true);
  int q[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) q[i] = ignis_int8::code(v[i], rs.inverse);
  int s = q[0] + q[1] + q[2] + q[3];
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, m);
  sum_q = s;
  const int group = 16 * (lane >> 2);
  const int j = 2 * (lane & 3);  // this lane's pairs: j and j + 1 of its 16
  *reinterpret_cast<uint16_t *>(dst + group + pair_offset(j)) =
      static_cast<uint16_t>((q[0] & 0xFF) | ((q[1] & 0xFF) << 8));
  *reinterpret_cast<uint16_t *>(dst + group + pair_offset(j + 1)) =
      static_cast<uint16_t>((q[2] & 0xFF) | ((q[3] & 0xFF) << 8));
  return rs.scale;
}

struct Params {
  const __nv_bfloat16 *x;
  const float *weights;
  const ignis_moe_slot *slots;
  const uint32_t *offset;
  const uint32_t *item_count;
  const int2 *items;
  const int32_t *sorted;
  int8_t *h8;       // [sorted row][kInter]: down's input, int8 in MMA order
  float *h_scale;   // [sorted row][kGateUpBlocks]: its s per block
  float *h_term;    // [sorted row][kGateUpBlocks]: its s sum q per block
  long long *acc;
};

// Shared memory, carved by hand: A (one k-block), two weight stages and a second A (down's
// double buffer), the epilogue's fp32 tile over the same bytes, then the rows' metadata.
constexpr int kStageWordsMax = 8 * 16 * ignis_trellis::tile_words(8);
constexpr size_t kABytes = sizeof(int8_t) * kTileRows * kA8Stride;      // 9,216
constexpr size_t kBBytes = sizeof(uint32_t) * 2 * kStageWordsMax;       // 32,768
constexpr int kYStride = 256 + 4;
constexpr size_t kYBytes = sizeof(float) * kTileRows * kYStride;        // 66,560
constexpr size_t kMetaOffset = (2 * kABytes + kBBytes > kYBytes ? 2 * kABytes + kBBytes : kYBytes);
constexpr size_t kSmemBytes = kMetaOffset + 5 * sizeof(float) * kTileRows;

struct Tile {
  int8_t (*a)[kA8Stride];
  int8_t (*a2)[kA8Stride];  // down's second A buffer
  uint32_t *b;
  float (*y)[kYStride];
  float *scale;  // the rows' s of the current k-block (down: of even k-blocks)
  float *scale2; // down: of odd k-blocks
  float *term;   // the rows' d-term sum, sum_b s_b sum q
  int *token;
  float *weight;
};

__device__ __forceinline__ Tile carve(unsigned char *smem) {
  Tile t;
  t.a = reinterpret_cast<int8_t(*)[kA8Stride]>(smem);
  t.b = reinterpret_cast<uint32_t *>(smem + kABytes);
  t.a2 = reinterpret_cast<int8_t(*)[kA8Stride]>(smem + kABytes + kBBytes);
  t.y = reinterpret_cast<float(*)[kYStride]>(smem);
  t.scale = reinterpret_cast<float *>(smem + kMetaOffset);
  t.scale2 = t.scale + kTileRows;
  t.term = t.scale2 + kTileRows;
  t.token = reinterpret_cast<int *>(t.term + kTileRows);
  t.weight = reinterpret_cast<float *>(t.token + kTileRows);
  return t;
}

__device__ __forceinline__ int item_rows(const Params &p, int e, int r0) {
  return min(kTileRows, static_cast<int>(p.offset[e + 1] - p.offset[e]) - r0);
}

// Stage the weight tiles of k-block `kb`: two runs of 8 consecutive tiles (columns run_start[r]),
// into stage slots kt * 16 + 8 r.
template <int K2>
__device__ __forceinline__ void stage_weights(uint32_t *stage, const uint32_t *trellis, int tiles_n, int kb,
                                              const int (&run_start)[2]) {
  constexpr int words = ignis_trellis::tile_words(K2);
  constexpr int chunks_per_run = 8 * words / 4;
  constexpr int total = 8 * 2 * chunks_per_run;
  for (int c = threadIdx.x; c < total; c += kThreads) {
    const int run = c / chunks_per_run;
    const int within = c % chunks_per_run;
    const int kt = run / 2;
    const int r = run % 2;
    const uint32_t *src = trellis + (static_cast<size_t>(kb * 8 + kt) * tiles_n + run_start[r]) * words + within * 4;
    uint32_t *dst = stage + (kt * 16 + 8 * r) * words + within * 4;
    cp_async16(dst, src);
  }
}

// One k-block for a warp: its tiles (stage slots slot0 ..) decoded once into B registers, then
// every m16 block's s32 sums folded into the fp32 accumulators times the row's s.
template <int K2>
__device__ __forceinline__ void mma_block(int8_t (*a)[kA8Stride], const float *scale, const uint32_t *stage, int slot0,
                                          int mblocks, const ignis_trellis::LanePlan &plan, float (&acc)[4][kTilesPerWarp][2][4]) {
  constexpr int words = ignis_trellis::tile_words(K2);
  const int lane = threadIdx.x & 31;
  uint32_t bf[4][kTilesPerWarp][2][2];  // [k32 step][tile][n8 half][k half]
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
    for (int n = 0; n < kTilesPerWarp; ++n) {
#pragma unroll
      for (int kh = 0; kh < 2; ++kh) {
        const uint32_t *tile = stage + ((2 * ks + kh) * 16 + slot0 + n) * words;
        decode_u8<K2>(tile[plan.w0], tile[plan.w1], plan, bf[ks][n][0][kh], bf[ks][n][1][kh]);
      }
    }
  }
  const int g = lane >> 2;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    if (mi >= mblocks) break;
    int sums[kTilesPerWarp][2][4] = {};
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t af[4];
      ldmatrix_x4(af, &a[mi * 16 + (lane & 15)][ks * 32 + (lane >> 4) * 16]);
#pragma unroll
      for (int n = 0; n < kTilesPerWarp; ++n) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) mma_s8u8(sums[n][hf], af, bf[ks][n][hf][0], bf[ks][n][hf][1]);
      }
    }
    const float s0 = scale[mi * 16 + g], s1 = scale[mi * 16 + g + 8];
#pragma unroll
    for (int n = 0; n < kTilesPerWarp; ++n) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        acc[mi][n][hf][0] = fmaf(s0, static_cast<float>(sums[n][hf][0]), acc[mi][n][hf][0]);
        acc[mi][n][hf][1] = fmaf(s0, static_cast<float>(sums[n][hf][1]), acc[mi][n][hf][1]);
        acc[mi][n][hf][2] = fmaf(s1, static_cast<float>(sums[n][hf][2]), acc[mi][n][hf][2]);
        acc[mi][n][hf][3] = fmaf(s1, static_cast<float>(sums[n][hf][3]), acc[mi][n][hf][3]);
      }
    }
  }
}

// The columns' values, 4c acc + d term, into t.y: row mi * 16 + ..., column (slot0 + n) * 16 + ...
__device__ __forceinline__ void store_cols(const Tile &t, int slot0, int mblocks, const float (&acc)[4][kTilesPerWarp][2][4]) {
  const int lane = threadIdx.x & 31;
  const int g = lane >> 2;
  const int c = lane & 3;
  const float c4 = 4.0f * codebook_c(), d = codebook_d();
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    if (mi >= mblocks) break;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int r = mi * 16 + g + hh * 8;
      const float term = d * t.term[r];
#pragma unroll
      for (int n = 0; n < kTilesPerWarp; ++n) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int col = (slot0 + n) * 16 + hf * 8 + 2 * c;
          t.y[r][col] = fmaf(c4, acc[mi][n][hf][2 * hh], term);
          t.y[r][col + 1] = fmaf(c4, acc[mi][n][hf][2 * hh + 1], term);
        }
      }
    }
  }
}

template <int K2>
__device__ void gate_up_tile(const Tile &t, const Params &p, int e, int r0, int b, const ignis_moe_slot &slot,
                             const ignis_moe_slot &down) {
  constexpr int words = ignis_trellis::tile_words(K2);
  constexpr int stage_words = 8 * 16 * words;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int rows = item_rows(p, e, r0);
  const int mblocks = (rows + 15) / 16;
  const uint32_t first_row = p.offset[e] + r0;
  const RecordPlanes planes = record_planes(slot, kHidden, kGateUpOut, K2);
  const __half *suh = planes.suh;
  const __half *svh = planes.svh;
  const __half *suh_down = record_planes(down, kInter, kHidden, down.k2).suh;

  if (threadIdx.x < kTileRows) {
    t.token[threadIdx.x] = threadIdx.x < rows ? p.sorted[first_row + threadIdx.x] / kTopK : 0;
  }
  __syncthreads();

  const int run_start[2] = {8 * b, kInter / 16 + 8 * b};
  stage_weights<K2>(t.b, planes.trellis, kGateUpOut / 16, 0, run_start);
  cp_async_commit();
  const ignis_trellis::LanePlan plan = ignis_trellis::lane_plan(K2, lane);
  float acc[4][kTilesPerWarp][2][4] = {};
  float term[kTileRows / (kThreads / 32)] = {};  // this warp's rows' d-term sums (lane 0's are used)
  constexpr int kBlocks = kHidden / 128;
  for (int kb = 0; kb < kBlocks; ++kb) {
    __syncthreads();
    if (kb + 1 < kBlocks) stage_weights<K2>(t.b + ((kb + 1) & 1) * stage_words, planes.trellis, kGateUpOut / 16, kb + 1, run_start);
    cp_async_commit();
    // Rows of this k-block: rotated, quantized, in MMA order.
#pragma unroll
    for (int i = 0; i < kTileRows / (kThreads / 32); ++i) {
      const int r = warp + i * (kThreads / 32);
      if (r >= rows) break;
      const uint2 xr = *reinterpret_cast<const uint2 *>(p.x + static_cast<size_t>(t.token[r]) * kHidden + kb * 128 + 4 * lane);
      const uint2 sr = *reinterpret_cast<const uint2 *>(suh + kb * 128 + 4 * lane);
      const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&xr.x));
      const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&xr.y));
      const float2 s01 = __half22float2(*reinterpret_cast<const __half2 *>(&sr.x));
      const float2 s23 = __half22float2(*reinterpret_cast<const __half2 *>(&sr.y));
      float v[4] = {x01.x * s01.x, x01.y * s01.y, x23.x * s23.x, x23.y * s23.y};
      warp_hadamard128(v);
      int sum_q = 0;
      const float s = quantize_block(v, &t.a[r][0], sum_q);
      if (lane == 0) t.scale[r] = s;
      term[i] = fmaf(s, static_cast<float>(sum_q), term[i]);
    }
    cp_async_wait<1>();
    __syncthreads();
    mma_block<K2>(t.a, t.scale, t.b + (kb & 1) * stage_words, kTilesPerWarp * warp, mblocks, plan, acc);
  }
  cp_async_wait<0>();
#pragma unroll
  for (int i = 0; i < kTileRows / (kThreads / 32); ++i) {
    const int r = warp + i * (kThreads / 32);
    if (r < kTileRows && lane == 0) t.term[r] = term[i];
  }
  __syncthreads();

  store_cols(t, kTilesPerWarp * warp, mblocks, acc);
  __syncthreads();
  for (int r = warp; r < rows; r += kThreads / 32) {
    float gv[4], uv[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      gv[q] = t.y[r][4 * lane + q];
      uv[q] = t.y[r][128 + 4 * lane + q];
    }
    warp_hadamard128(gv);
    warp_hadamard128(uv);
    float v[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int j = 128 * b + 4 * lane + q;
      v[q] = silu(gv[q] * __half2float(svh[j])) * (uv[q] * __half2float(svh[kInter + j])) * __half2float(suh_down[j]);
    }
    warp_hadamard128(v);
    const size_t row = first_row + r;
    int sum_q = 0;
    const float s = quantize_block(v, p.h8 + row * kInter + 128 * b, sum_q);
    if (lane == 0) {
      p.h_scale[row * kGateUpBlocks + b] = s;
      p.h_term[row * kGateUpBlocks + b] = s * static_cast<float>(sum_q);
    }
  }
}

template <int K2>
__device__ void down_tile(const Tile &t, const Params &p, int e, int r0, int cb, const ignis_moe_slot &slot) {
  constexpr int words = ignis_trellis::tile_words(K2);
  constexpr int stage_words = 8 * 16 * words;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int rows = item_rows(p, e, r0);
  const int mblocks = (rows + 15) / 16;
  const uint32_t first_row = p.offset[e] + r0;
  const RecordPlanes planes = record_planes(slot, kInter, kHidden, K2);
  const __half *svh = planes.svh;

  if (threadIdx.x < kTileRows) {
    const int a = threadIdx.x < rows ? p.sorted[first_row + threadIdx.x] : 0;
    t.token[threadIdx.x] = a / kTopK;
    t.weight[threadIdx.x] = threadIdx.x < rows ? p.weights[a] : 0.0f;
    float term = 0.0f;
    if (threadIdx.x < rows) {
      for (int blk = 0; blk < kGateUpBlocks; ++blk) term += p.h_term[(first_row + threadIdx.x) * kGateUpBlocks + blk];
    }
    t.term[threadIdx.x] = term;
  }
  // A k-block of the rows' int8 input (128 bytes a row, 8 chunks of 16) and its scales, into
  // buffer kb & 1.
  auto stage_a = [&](int kb) {
    int8_t(*a)[kA8Stride] = (kb & 1) ? t.a2 : t.a;
    for (int c = threadIdx.x; c < mblocks * 16 * 8; c += kThreads) {
      const int r = c >> 3;
      const int chunk = c & 7;
      if (r < rows) cp_async16(&a[r][16 * chunk], p.h8 + static_cast<size_t>(first_row + r) * kInter + kb * 128 + 16 * chunk);
    }
    if (threadIdx.x < kTileRows) {
      ((kb & 1) ? t.scale2 : t.scale)[threadIdx.x] =
          threadIdx.x < rows ? p.h_scale[(first_row + threadIdx.x) * kGateUpBlocks + kb] : 0.0f;
    }
  };

  const int run_start[2] = {16 * cb, 16 * cb + 8};
  stage_weights<K2>(t.b, planes.trellis, kHidden / 16, 0, run_start);
  stage_a(0);
  cp_async_commit();
  const ignis_trellis::LanePlan plan = ignis_trellis::lane_plan(K2, lane);
  float acc[4][kTilesPerWarp][2][4] = {};
  constexpr int kBlocks = kInter / 128;
  for (int kb = 0; kb < kBlocks; ++kb) {
    __syncthreads();
    if (kb + 1 < kBlocks) {
      stage_weights<K2>(t.b + ((kb + 1) & 1) * stage_words, planes.trellis, kHidden / 16, kb + 1, run_start);
      stage_a(kb + 1);
    }
    cp_async_commit();
    cp_async_wait<1>();
    __syncthreads();
    mma_block<K2>((kb & 1) ? t.a2 : t.a, (kb & 1) ? t.scale2 : t.scale, t.b + (kb & 1) * stage_words, kTilesPerWarp * warp, mblocks,
                  plan, acc);
  }
  cp_async_wait<0>();
  __syncthreads();

  store_cols(t, kTilesPerWarp * warp, mblocks, acc);
  __syncthreads();
  for (int r = warp; r < rows; r += kThreads / 32) {
    const float w = t.weight[r];
    long long *dst = p.acc + static_cast<size_t>(t.token[r]) * kHidden + 256 * cb;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      float v[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) v[q] = t.y[r][128 * half + 4 * lane + q];
      warp_hadamard128(v);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        t.y[r][128 * half + 4 * lane + q] = w * (v[q] * __half2float(svh[256 * cb + 128 * half + 4 * lane + q]));
      }
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 8; ++i) add_fixed(dst + 32 * i + lane, t.y[r][32 * i + lane]);
  }
}

__global__ void __launch_bounds__(kThreads, 1) prefill_w8a8_gate_up_kernel(Params p) {
  if (blockIdx.x >= *p.item_count) return;
  extern __shared__ __align__(16) unsigned char smem[];
  const Tile t = carve(smem);
  const int2 item = p.items[blockIdx.x];
  const ignis_moe_slot slot = load_slot(p.slots, item.x, IGNIS_MOE_PROJ_GATE_UP);
  const ignis_moe_slot down = load_slot(p.slots, item.x, IGNIS_MOE_PROJ_DOWN);
  dispatch_k2(slot.k2, [&](auto k2) { gate_up_tile<decltype(k2)::value>(t, p, item.x, item.y, blockIdx.y, slot, down); });
}

__global__ void __launch_bounds__(kThreads, 1) prefill_w8a8_down_kernel(Params p) {
  if (blockIdx.x >= *p.item_count) return;
  extern __shared__ __align__(16) unsigned char smem[];
  const Tile t = carve(smem);
  const int2 item = p.items[blockIdx.x];
  const ignis_moe_slot slot = load_slot(p.slots, item.x, IGNIS_MOE_PROJ_DOWN);
  dispatch_k2(slot.k2, [&](auto k2) { down_tile<decltype(k2)::value>(t, p, item.x, item.y, blockIdx.y, slot); });
}

}  // namespace

int32_t prepare_prefill_w8a8() {
  const cudaError_t a1 =
      cudaFuncSetAttribute(prefill_w8a8_gate_up_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmemBytes));
  const cudaError_t a2 =
      cudaFuncSetAttribute(prefill_w8a8_down_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmemBytes));
  if (a1 != cudaSuccess || a2 != cudaSuccess) {
    return fail(std::string("ignis_moe_prepare (prefill, W8A8): ") + cudaGetErrorString(a1 != cudaSuccess ? a1 : a2));
  }
  return 0;
}

int32_t prefill_w8a8(const PrefillGrouping &g, uint32_t items, cudaStream_t stream) {
  Params p;
  p.x = g.x;
  p.weights = g.weights;
  p.slots = g.slots;
  p.offset = g.offset;
  p.item_count = g.item_count;
  p.items = g.items;
  p.sorted = g.sorted;
  p.h8 = reinterpret_cast<int8_t *>(g.h);
  p.h_scale = g.scale;
  p.h_term = g.term;
  p.acc = g.acc;
  prefill_w8a8_gate_up_kernel<<<dim3(items, kGateUpBlocks), kThreads, kSmemBytes, stream>>>(p);
  if (check_launch("ignis_moe_experts_prefill (W8A8 gate/up)") != 0) return -1;
  prefill_w8a8_down_kernel<<<dim3(items, kHidden / 256), kThreads, kSmemBytes, stream>>>(p);
  return check_launch("ignis_moe_experts_prefill (W8A8 down)");
}

}  // namespace ignis_moe::IGNIS_MOE_SET
