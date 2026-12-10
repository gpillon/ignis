// ignis kernel leaf: Qwen4-35B-A3B's routed experts in NVFP4, the reference kernels -- OURS
// (kernel/include/ignis_moe.h, GitHub #847, spec #842).
//
// The arithmetic is the header's; here, how these kernels run it. Everything is on the CUDA cores
// in FP32: an E2M1 value times an E4M3 scale has at most six significant bits, so a weight's
// element times a quantized activation's (or a BF16 one) is exact, and only a row's sum rounds,
// one column after another in a fixed order.
//
//   prompt rows   grouping, three small launches: each expert's assignments counted, their first
//                 sorted rows and the 64-row work items (expert, first row) laid out, and every
//                 assignment scattered to a row of its expert (in any order: no row's result
//                 depends on its place in a tile). Then one launch per projection over the work
//                 items: a CTA takes an item's 64 rows by 64 outputs (gate/up: 64 gate columns and
//                 the same 64 up columns), each row's activation scale first (GitHub #939: the
//                 row's own from its largest |v|, four threads a row, unless the call names the
//                 layer's), then 32 inputs a stage, the rows' activations quantized
//                 and the weights decoded into shared memory, each thread 4 x 4 outputs (x 2 for
//                 gate/up). gate/up's epilogue writes h = bf16(silu(gate) x up) per sorted row;
//                 down's adds weight x output into the fixed-point accumulator.
//   decode rows   two launches over the call's assignments (token x rank): a warp per output
//                 row, each lane 64 (gate/up) or 16 (down) consecutive columns in order, then the
//                 warp's sum by a fixed butterfly. gate/up's warp takes a gate row and its up row
//                 and writes h; down's adds weight x output into the accumulator. No assignment
//                 reads another's anything, so a row's bits do not depend on its round.
//
// Compiled for the Qwen4-35B-A3B set and the sm_120a set only (kernel/CMakeLists.txt): NVFP4
// experts are that model's, on Blackwell. The workspace is the trellis routes' at that geometry,
// read in regions that carry nothing from one call to the next (moe_workspace.cuh): grouping's,
// prefill_h and decode_h.

#include "moe_workspace.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <string>

#if !defined(IGNIS_MOE_SET_QWEN4_35B_A3B)
#error "moe_nvfp4.cu is Qwen4-35B-A3B's: kernel/CMakeLists.txt compiles it in that set only"
#endif

namespace ignis_moe::IGNIS_MOE_SET {
namespace {

constexpr int kThreads = 256;

// ---- the record (flash-next-layout.md §15.1) --------------------------------------------------

constexpr uint64_t round256(uint64_t v) { return (v + 255) / 256 * 256; }

// The planes of a [kRows][kCols] record: codes row-major, then (at a multiple of 256) the swizzled
// block scales, the divisor, and the weight scale 4 bytes after it; zeros to a multiple of 256.
template <int kRows, int kCols> struct Record {
  static_assert(kRows % 128 == 0 && kCols % 64 == 0, "blockscale-k16-m128x4 tiles");
  static constexpr int kRowsOut = kRows;
  static constexpr int kColsIn = kCols;
  static constexpr uint64_t kScaleOffset = round256(static_cast<uint64_t>(kRows) * kCols / 2);
  static constexpr uint64_t kDivisorOffset = kScaleOffset + static_cast<uint64_t>(kRows) * kCols / 16;
  static constexpr uint64_t kWeightScaleOffset = kDivisorOffset + 4;
  static constexpr uint64_t kBytes = round256(kDivisorOffset + 8);
};
using GateUpRecord = Record<kGateUpOut, kHidden>;
using DownRecord = Record<kHidden, kInter>;
// flash-next-layout.md §15.1's table, at Qwen4-35B-A3B's sizes.
static_assert(GateUpRecord::kScaleOffset == 1048576 && GateUpRecord::kDivisorOffset == 1179648 &&
                  GateUpRecord::kBytes == 1179904,
              "the gate/up record of flash-next-layout.md §15.1");
static_assert(DownRecord::kScaleOffset == 524288 && DownRecord::kDivisorOffset == 589824 && DownRecord::kBytes == 590080,
              "the down record of flash-next-layout.md §15.1");

// Where the block scale of (row, 16-column group) sits in the scale plane of a matrix `cols` wide.
__device__ __forceinline__ uint32_t scale_index(int row, int group, int cols) {
  const int k_tiles = cols / 64;
  return static_cast<uint32_t>(((((row / 128) * k_tiles + group / 4) * 32 + row % 32) * 4 + (row % 128) / 32) * 4 +
                               group % 4);
}

// The record of a selected (expert, projection), trapped unless it is a resident NVFP4 record.
__device__ __forceinline__ const uint8_t *nvfp4_record(const ignis_moe_slot *slots, int expert, int projection) {
  check_expert(expert);
  const ignis_moe_slot s = slots[expert * 2 + projection];
  if (s.record == nullptr || s.k2 != IGNIS_MOE_SLOT_NVFP4) { __trap(); }
  return static_cast<const uint8_t *>(s.record);
}

template <class R> __device__ __forceinline__ float weight_scale(const uint8_t *record) {
  return *reinterpret_cast<const float *>(record + R::kWeightScaleOffset);
}

__constant__ float kE2m1[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

__device__ __forceinline__ float e4m3_value(uint8_t b) {
  const __half_raw h = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
  return __half2float(__half(h));
}

// The 16 elements of (row, group) of record plane R, each e2m1 x e4m3 (exact), without s_w.
template <class R> __device__ __forceinline__ void weight_block(const uint8_t *record, int row, int group, float (&w)[16]) {
  const uint2 packed = *reinterpret_cast<const uint2 *>(record + static_cast<uint64_t>(row) * (R::kColsIn / 2) + group * 8);
  const float b = e4m3_value(record[R::kScaleOffset + scale_index(row, group, R::kColsIn)]);
  const uint32_t words[2] = {packed.x, packed.y};
#pragma unroll
  for (int i = 0; i < 16; ++i) w[i] = kE2m1[(words[i / 8] >> (4 * (i % 8))) & 15u] * b;
}

// ---- the activation quantizer (ignis_moe.h) --------------------------------------------------

// Four bytes of E2M1 codes, rounded to nearest and saturated: byte i holds v[2i] in its low nibble.
__device__ __forceinline__ uint32_t e2m1x8(const float *v) {
  uint32_t out;
  asm("{\n"
      ".reg .b8 b0, b1, b2, b3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
      "mov.b32 %0, {b0, b1, b2, b3};\n"
      "}\n"
      : "=r"(out)
      : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
  return out;
}

struct Fp4Block {
  uint32_t lo, hi;  // the codes of elements 0..7 and 8..15
  uint8_t scale;    // E4M3
};

// One block of 16 activations by the static scale `s`: b = e4m3((max |v| / 6) / s), the codes
// e2m1(v / (b x s)); a block whose b is 0 has every code 0.
__device__ __forceinline__ Fp4Block quantize16(const float (&v)[16], float s) {
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
  Fp4Block q{0u, 0u, static_cast<uint8_t>(__nv_cvt_float_to_fp8(__fdiv_rn(__fdiv_rn(amax, 6.0f), s), __NV_SATFINITE, __NV_E4M3))};
  if (q.scale == 0) return q;
  const float d = __fmul_rn(e4m3_value(q.scale), s);
  float r[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) r[i] = __fdiv_rn(v[i], d);
  q.lo = e2m1x8(r);
  q.hi = e2m1x8(r + 8);
  return q;
}

// GitHub #939: a row's own activation scale from its largest |v|: g = amax / 2688 (E2M1's 6 x
// E4M3's 448), one division; a row whose g is not a positive finite float takes 1 (its codes 0).
__device__ __forceinline__ float row_scale(float amax) {
  const float g = __fdiv_rn(amax, 2688.0f);
  return g > 0.0f && g <= FLT_MAX ? g : 1.0f;
}

// The block's elements e2m1 x b (exact), without s.
__device__ __forceinline__ void dequantized(const Fp4Block &q, float (&out)[16]) {
  const float b = e4m3_value(q.scale);
#pragma unroll
  for (int i = 0; i < 16; ++i) out[i] = kE2m1[((i < 8 ? q.lo : q.hi) >> (4 * (i % 8))) & 15u] * b;
}

// `s` 0: each row by its own scale, which every thread of the row's blocks takes from the whole row.
__global__ void __launch_bounds__(kThreads) quantize_kernel(const __nv_bfloat16 *__restrict__ x, uint32_t blocks,
                                                            uint32_t width, float s, uint32_t *__restrict__ codes,
                                                            uint8_t *__restrict__ scales) {
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < blocks; i += gridDim.x * blockDim.x) {
    const uint32_t row = i / (width / 16), group = i % (width / 16);
    float v[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) v[k] = __bfloat162float(x[static_cast<uint64_t>(row) * width + group * 16 + k]);
    float g = s;
    if (g == 0.0f) {
      float amax = 0.0f;
      for (uint32_t k = 0; k < width; ++k) amax = fmaxf(amax, fabsf(__bfloat162float(x[static_cast<uint64_t>(row) * width + k])));
      g = row_scale(amax);
    }
    const Fp4Block q = quantize16(v, g);
    codes[2 * static_cast<uint64_t>(i)] = q.lo;
    codes[2 * static_cast<uint64_t>(i) + 1] = q.hi;
    scales[i] = q.scale;
  }
}

__device__ __forceinline__ float bf16_round(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// ---- prompt rows: grouping -------------------------------------------------------------------

__global__ void group_count_kernel(const int32_t *__restrict__ ids, uint32_t assignments, uint32_t *__restrict__ count) {
  for (uint32_t a = blockIdx.x * blockDim.x + threadIdx.x; a < assignments; a += gridDim.x * blockDim.x) {
    const int e = ids[a];
    check_expert(e);
    atomicAdd(&count[e], 1u);
  }
}

// One CTA, thread e = expert e: `offset` holds the counts on entry, each expert's first sorted
// row (then the total) on exit; `cursor` each expert's first row; the work items of 64 rows.
__global__ void group_scan_kernel(uint32_t *__restrict__ offset, uint32_t *__restrict__ cursor,
                                  uint32_t *__restrict__ item_count, int2 *__restrict__ items) {
  __shared__ uint32_t scan[kExperts];
  const int e = threadIdx.x;
  const uint32_t count = offset[e];
  auto inclusive = [&](uint32_t v) {
    __syncthreads();
    scan[e] = v;
    __syncthreads();
    for (int d = 1; d < kExperts; d <<= 1) {
      const uint32_t add = e >= d ? scan[e - d] : 0u;
      __syncthreads();
      scan[e] += add;
      __syncthreads();
    }
    return scan[e];
  };
  const uint32_t first = inclusive(count) - count;
  offset[e] = first;
  cursor[e] = first;
  if (e == kExperts - 1) offset[kExperts] = first + count;
  const uint32_t tiles = (count + kTileRows - 1) / kTileRows;
  const uint32_t tiles_end = inclusive(tiles);
  for (uint32_t r = 0; r < tiles; ++r) items[tiles_end - tiles + r] = make_int2(e, static_cast<int>(r * kTileRows));
  if (e == kExperts - 1) *item_count = tiles_end;
}

__global__ void group_scatter_kernel(const int32_t *__restrict__ ids, uint32_t assignments, uint32_t *__restrict__ cursor,
                                     int32_t *__restrict__ sorted) {
  for (uint32_t a = blockIdx.x * blockDim.x + threadIdx.x; a < assignments; a += gridDim.x * blockDim.x) {
    sorted[atomicAdd(&cursor[ids[a]], 1u)] = static_cast<int32_t>(a);
  }
}

// ---- prompt rows: the two products -----------------------------------------------------------

struct PromptParams {
  const __nv_bfloat16 *x;
  const float *weights;
  const ignis_moe_slot *slots;
  const uint32_t *offset;
  const uint32_t *item_count;
  const int2 *items;
  const int32_t *sorted;
  float *h;  // [sorted rows][kInter], each a BF16 value
  long long *acc;
  float scale;  // the layer's activation scale of the projection the launch runs; 0: each row's own
};

constexpr int kOut = 64;   // outputs of a CTA (gate/up: pairs)
constexpr int kStep = 32;  // inputs a stage: two blocks of 16
constexpr int kPad = kStep + 1;

// The activation scale of each row of the tile into s[row]: the layer's `scale`, or with 0 each
// row's own (row_scale) over its `width` inputs, four threads a row (a row's four in one warp), the
// largest |v| of each quarter, then of the four: max is exact, so the order moves no bit. Rows past
// `rows` take 1. Ends on a barrier.
template <typename In>
__device__ __forceinline__ void stage_row_scales(float *s, int rows, float scale, int width, In in) {
  const int tid = static_cast<int>(threadIdx.x);
  if (scale != 0.0f) {
    if (tid < kTileRows) s[tid] = scale;
  } else {
    const int r = tid >> 2, quarter = tid & 3;
    float amax = 0.0f;
    if (r < rows) {
      for (int k = quarter * (width / 4); k < (quarter + 1) * (width / 4); ++k) amax = fmaxf(amax, fabsf(in(r, k)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    if (quarter == 0) s[r] = r < rows ? row_scale(amax) : 1.0f;
  }
  __syncthreads();
}

// The activations of rows [0, rows) of the tile, inputs k0 .. k0 + kStep, quantized by their row's
// scale s[row] and dequantized into a[row][...] (rows past `rows` zero): one thread per (row,
// block), 128 of them.
template <typename In>
__device__ __forceinline__ void stage_activations(float (*a)[kPad], int rows, int k0, const float *s, In in) {
  const int tid = static_cast<int>(threadIdx.x);
  if (tid >= 2 * kTileRows) return;
  const int r = tid >> 1, blk = tid & 1;
  float v[16];
  if (r < rows) {
    float raw[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) raw[i] = in(r, k0 + 16 * blk + i);
    dequantized(quantize16(raw, s[r]), v);
  } else {
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = 0.0f;
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) a[r][16 * blk + i] = v[i];
}

template <class R> __device__ __forceinline__ void stage_weights(float (*w)[kPad], const uint8_t *record, int row, int wr, int blk, int k0) {
  float v[16];
  weight_block<R>(record, row, k0 / 16 + blk, v);
#pragma unroll
  for (int i = 0; i < 16; ++i) w[wr][16 * blk + i] = v[i];
}

__device__ __forceinline__ bool item_of(const PromptParams &p, int &e, int &rows, uint32_t &first) {
  if (blockIdx.y >= *p.item_count) return false;
  const int2 item = p.items[blockIdx.y];
  e = item.x;
  rows = min(kTileRows, static_cast<int>(p.offset[e + 1] - p.offset[e]) - item.y);
  first = p.offset[e] + static_cast<uint32_t>(item.y);
  return true;
}

// Grid (kInter / kOut, items): an item's 64 rows by gate columns n0.. and up columns kInter + n0...
__global__ void __launch_bounds__(kThreads) prompt_gate_up_kernel(PromptParams p) {
  int e = 0, rows = 0;
  uint32_t first = 0;
  if (!item_of(p, e, rows, first)) return;
  __shared__ float a[kTileRows][kPad], wg[kOut][kPad], wu[kOut][kPad];
  __shared__ int token[kTileRows];
  __shared__ float scale[kTileRows];
  const uint8_t *record = nvfp4_record(p.slots, e, IGNIS_MOE_PROJ_GATE_UP);
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < kTileRows) token[tid] = tid < rows ? p.sorted[first + tid] / kTopK : 0;
  __syncthreads();
  const int n0 = blockIdx.x * kOut;
  const int ty = tid / 16, tx = tid % 16;
  float g[4][4] = {}, u[4][4] = {};
  auto x_in = [&](int r, int k) { return __bfloat162float(p.x[static_cast<uint64_t>(token[r]) * kHidden + k]); };
  stage_row_scales(scale, rows, p.scale, kHidden, x_in);
  for (int k0 = 0; k0 < kHidden; k0 += kStep) {
    stage_activations(a, rows, k0, scale, x_in);
    {
      const int wr = tid >> 1, blk = tid & 1;  // 128 weight rows x 2 blocks
      if (wr < kOut) {
        stage_weights<GateUpRecord>(wg, record, n0 + wr, wr, blk, k0);
      } else {
        stage_weights<GateUpRecord>(wu, record, kInter + n0 + wr - kOut, wr - kOut, blk, k0);
      }
    }
    __syncthreads();
#pragma unroll 4
    for (int kk = 0; kk < kStep; ++kk) {
      float av[4], gv[4], uv[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) av[i] = a[ty + 16 * i][kk];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        gv[j] = wg[tx + 16 * j][kk];
        uv[j] = wu[tx + 16 * j][kk];
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          g[i][j] = fmaf(av[i], gv[j], g[i][j]);
          u[i][j] = fmaf(av[i], uv[j], u[i][j]);
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = ty + 16 * i;
    if (r >= rows) continue;
    const float alpha = __fmul_rn(weight_scale<GateUpRecord>(record), scale[r]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int pair = n0 + tx + 16 * j;
      p.h[static_cast<uint64_t>(first + r) * kInter + pair] = bf16_round(silu(g[i][j] * alpha) * (u[i][j] * alpha));
    }
  }
}

// Grid (kHidden / kOut, items): an item's 64 rows by down's outputs n0.., into the accumulator.
__global__ void __launch_bounds__(kThreads) prompt_down_kernel(PromptParams p) {
  int e = 0, rows = 0;
  uint32_t first = 0;
  if (!item_of(p, e, rows, first)) return;
  __shared__ float a[kTileRows][kPad], w[kOut][kPad];
  __shared__ int token[kTileRows];
  __shared__ float weight[kTileRows];
  __shared__ float scale[kTileRows];
  const uint8_t *record = nvfp4_record(p.slots, e, IGNIS_MOE_PROJ_DOWN);
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < kTileRows) {
    const int asg = tid < rows ? p.sorted[first + tid] : 0;
    token[tid] = asg / kTopK;
    weight[tid] = tid < rows ? p.weights[asg] : 0.0f;
  }
  __syncthreads();
  const int n0 = blockIdx.x * kOut;
  const int ty = tid / 16, tx = tid % 16;
  float y[4][4] = {};
  auto h_in = [&](int r, int k) { return p.h[static_cast<uint64_t>(first + r) * kInter + k]; };
  stage_row_scales(scale, rows, p.scale, kInter, h_in);
  for (int k0 = 0; k0 < kInter; k0 += kStep) {
    stage_activations(a, rows, k0, scale, h_in);
    if (tid < 2 * kOut) {
      const int wr = tid >> 1, blk = tid & 1;
      stage_weights<DownRecord>(w, record, n0 + wr, wr, blk, k0);
    }
    __syncthreads();
#pragma unroll 4
    for (int kk = 0; kk < kStep; ++kk) {
      float av[4], wv[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) av[i] = a[ty + 16 * i][kk];
#pragma unroll
      for (int j = 0; j < 4; ++j) wv[j] = w[tx + 16 * j][kk];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) y[i][j] = fmaf(av[i], wv[j], y[i][j]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = ty + 16 * i;
    if (r >= rows) continue;
    const float alpha = __fmul_rn(weight_scale<DownRecord>(record), scale[r]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      add_fixed(p.acc + static_cast<uint64_t>(token[r]) * kHidden + n0 + tx + 16 * j, weight[r] * (y[i][j] * alpha));
    }
  }
}

// ---- decode rows: A16 ------------------------------------------------------------------------

constexpr int kWarps = kThreads / 32;

// Lane `lane`'s columns of a row of R, [16 groups x lane, ...), against `in`, in order.
template <class R, int kGroups, typename In>
__device__ __forceinline__ float lane_dot(const uint8_t *record, int row, int lane, In in) {
  float s = 0.0f;
#pragma unroll
  for (int b = 0; b < kGroups; ++b) {
    const int group = lane * kGroups + b;
    float w[16];
    weight_block<R>(record, row, group, w);
#pragma unroll
    for (int i = 0; i < 16; ++i) s = fmaf(w[i], in(16 * group + i), s);
  }
  return warp_sum(s);
}

// Grid (kInter / kWarps, assignments): a warp per (assignment, pair): its gate row and up row.
__global__ void __launch_bounds__(kThreads) decode_gate_up_kernel(const __nv_bfloat16 *__restrict__ x,
                                                                  const int32_t *__restrict__ ids,
                                                                  const ignis_moe_slot *__restrict__ slots,
                                                                  float *__restrict__ h) {
  const int a = blockIdx.y;
  const int lane = threadIdx.x & 31;
  const int pair = blockIdx.x * kWarps + (threadIdx.x >> 5);
  const uint8_t *record = nvfp4_record(slots, ids[a], IGNIS_MOE_PROJ_GATE_UP);
  const __nv_bfloat16 *xr = x + static_cast<uint64_t>(a / kTopK) * kHidden;
  auto x_in = [&](int k) { return __bfloat162float(xr[k]); };
  constexpr int kGroups = kHidden / 16 / 32;
  const float gate = lane_dot<GateUpRecord, kGroups>(record, pair, lane, x_in);
  const float up = lane_dot<GateUpRecord, kGroups>(record, kInter + pair, lane, x_in);
  const float s_w = weight_scale<GateUpRecord>(record);
  if (lane == 0) h[static_cast<uint64_t>(a) * kInter + pair] = bf16_round(silu(gate * s_w) * (up * s_w));
}

// Grid (kHidden / kWarps, assignments): a warp per (assignment, output), into the accumulator.
__global__ void __launch_bounds__(kThreads) decode_down_kernel(const int32_t *__restrict__ ids,
                                                               const float *__restrict__ weights,
                                                               const ignis_moe_slot *__restrict__ slots,
                                                               const float *__restrict__ h, long long *__restrict__ acc) {
  const int a = blockIdx.y;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * kWarps + (threadIdx.x >> 5);
  const uint8_t *record = nvfp4_record(slots, ids[a], IGNIS_MOE_PROJ_DOWN);
  const float *hr = h + static_cast<uint64_t>(a) * kInter;
  constexpr int kGroups = kInter / 16 / 32;
  const float y = lane_dot<DownRecord, kGroups>(record, n, lane, [&](int k) { return hr[k]; });
  if (lane == 0) add_fixed(acc + static_cast<uint64_t>(a / kTopK) * kHidden + n, weights[a] * (y * weight_scale<DownRecord>(record)));
}

static_assert(kHidden % (16 * 32) == 0 && kInter % (16 * 32) == 0, "a lane's columns are whole blocks");
static_assert(kInter % kOut == 0 && kHidden % kOut == 0 && kHidden % kStep == 0 && kInter % kStep == 0,
              "whole CTAs and stages");
static_assert(kInter % kWarps == 0 && kHidden % kWarps == 0, "whole warps");
static_assert(kTileRows == 64 && kThreads == 4 * kTileRows, "a thread's 4 x 4 outputs of a 64 x 64 tile");

}  // namespace

// ---- host ------------------------------------------------------------------------------------

// The NVFP4 entries' shared refusals (moe_set.cuh), these reference kernels' and the tensor-core
// routes' (moe_nvfp4_mma.cu, moe_nvfp4_decode.cu). The workspace a call runs in, refused by name
// unless it is one the trellis routes take at this set's geometry.
int32_t check_nvfp4_workspace(const char *op, const ignis_moe_workspace *ws) {
  if (ws == nullptr || ws->base == nullptr) return fail(std::string(op) + ": workspace is NULL");
  const ignis_moe_geometry &g = ws->geometry;
  if (g.hidden != kGeometry.hidden || g.experts != kGeometry.experts || g.top_k != kGeometry.top_k ||
      g.intermediate != kGeometry.intermediate) {
    return fail(std::string(op) + ": the NVFP4 expert kernels are compiled for " IGNIS_MOE_SET_NAME " only");
  }
  if (ws->decode_tokens == 0 || ws->decode_tokens > IGNIS_MOE_DECODE_MAX_TOKENS || ws->prefill_tokens == 0) {
    return fail(std::string(op) + ": workspace decode_tokens must be 1.." + std::to_string(IGNIS_MOE_DECODE_MAX_TOKENS) +
                " and prefill_tokens at least 1");
  }
  return require_device_prepared(op);
}

int32_t check_nvfp4_args(const char *op, const void *x, const int32_t *ids, const float *weights,
                         const ignis_moe_slot *slots, const int64_t *acc, uint32_t tokens, uint32_t most,
                         const char *capacity) {
  if (x == nullptr || ids == nullptr || weights == nullptr || slots == nullptr || acc == nullptr) {
    return fail(std::string(op) + ": NULL pointer");
  }
  if (tokens == 0 || tokens > most) {
    return fail(std::string(op) + ": tokens must be 1.." + std::to_string(most) + " (the workspace's " + capacity + ")");
  }
  return 0;
}

int32_t check_nvfp4_scales(const char *op, const ignis_moe_nvfp4_scales *scales) {
  if (scales == nullptr) return fail(std::string(op) + ": scales is NULL");
  for (const float scale : {scales->gate_up, scales->down}) {
    if (!(scale > 0.0f) || !std::isfinite(scale)) {
      return fail(std::string(op) + ": the layer's activation scales must be finite and positive, got " +
                  std::to_string(scales->gate_up) + " and " + std::to_string(scales->down));
    }
  }
  return 0;
}

}  // namespace ignis_moe::IGNIS_MOE_SET

using namespace ignis_moe;
namespace nvfp4 = ignis_moe::IGNIS_MOE_SET;

extern "C" int32_t ignis_moe_nvfp4_record_bytes(const struct ignis_moe_geometry *geometry, uint32_t projection,
                                                uint64_t *bytes) {
  if (geometry == nullptr || bytes == nullptr) return fail("ignis_moe_nvfp4_record_bytes: NULL pointer");
  uint64_t rows = 0, cols = 0;
  if (projection == IGNIS_MOE_PROJ_GATE_UP) {
    rows = 2ull * geometry->intermediate;
    cols = geometry->hidden;
  } else if (projection == IGNIS_MOE_PROJ_DOWN) {
    rows = geometry->hidden;
    cols = geometry->intermediate;
  } else {
    return fail("ignis_moe_nvfp4_record_bytes: unknown projection");
  }
  if (rows == 0 || cols == 0 || rows % 128 != 0 || cols % 64 != 0) {
    return fail("ignis_moe_nvfp4_record_bytes: an NVFP4 record's rows are a multiple of 128 and its columns of 64");
  }
  *bytes = nvfp4::round256(nvfp4::round256(rows * cols / 2) + rows * cols / 16 + 8);
  return 0;
}

extern "C" int32_t ignis_moe_nvfp4_quantize(const void *x, uint32_t rows, uint32_t width, float scale, uint8_t *codes,
                                            uint8_t *block_scales, void *stream) {
  const char *op = "ignis_moe_nvfp4_quantize";
  if (x == nullptr || codes == nullptr || block_scales == nullptr) return fail(std::string(op) + ": NULL pointer");
  if (rows == 0 || width == 0 || width % 16 != 0) {
    return fail(std::string(op) + ": rows must be at least 1 and width a positive multiple of 16");
  }
  if (scale != 0.0f && (!(scale > 0.0f) || !std::isfinite(scale))) {
    return fail(std::string(op) + ": scale must be finite and positive, or 0 for each row's own");
  }
  if ((reinterpret_cast<uintptr_t>(codes) & 3) != 0) return fail(std::string(op) + ": codes must be 4-byte aligned");
  const uint64_t blocks = static_cast<uint64_t>(rows) * (width / 16);
  if (blocks > 0xFFFFFFFFull) return fail(std::string(op) + ": too many blocks");
  const uint32_t grid = static_cast<uint32_t>(std::min<uint64_t>((blocks + nvfp4::kThreads - 1) / nvfp4::kThreads, 4096));
  nvfp4::quantize_kernel<<<grid, nvfp4::kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const __nv_bfloat16 *>(x), static_cast<uint32_t>(blocks), width, scale, reinterpret_cast<uint32_t *>(codes),
      block_scales);
  return check_launch(op);
}

extern "C" int32_t ignis_moe_nvfp4_experts_decode(const void *x, uint32_t tokens, const int32_t *ids, const float *weights,
                                                  const struct ignis_moe_slot *slots,
                                                  const struct ignis_moe_workspace *workspace, int64_t *acc, void *stream) {
  const char *op = "ignis_moe_nvfp4_experts_decode";
  if (nvfp4::check_nvfp4_workspace(op, workspace) != 0) return -1;
  if (nvfp4::check_nvfp4_args(op, x, ids, weights, slots, acc, tokens, workspace->decode_tokens, "decode_tokens") != 0) {
    return -1;
  }
  const cudaStream_t s = static_cast<cudaStream_t>(stream);
  const nvfp4::WorkspaceLayout l = nvfp4::workspace_layout(workspace->decode_tokens, workspace->prefill_tokens);
  // decode_h holds kTopK x decode_tokens^2 rows of kInter: the call's tokens x kTopK at the least.
  float *h = reinterpret_cast<float *>(static_cast<char *>(workspace->base) + l.decode_h);
  const uint32_t assignments = tokens * nvfp4::kTopK;
  nvfp4::decode_gate_up_kernel<<<dim3(nvfp4::kInter / nvfp4::kWarps, assignments), nvfp4::kThreads, 0, s>>>(
      static_cast<const __nv_bfloat16 *>(x), ids, slots, h);
  if (check_launch((std::string(op) + " (gate/up)").c_str()) != 0) return -1;
  nvfp4::decode_down_kernel<<<dim3(nvfp4::kHidden / nvfp4::kWarps, assignments), nvfp4::kThreads, 0, s>>>(
      ids, weights, slots, h, reinterpret_cast<long long *>(acc));
  return check_launch((std::string(op) + " (down)").c_str());
}

extern "C" int32_t ignis_moe_nvfp4_experts_prefill(const void *x, uint32_t tokens, const int32_t *ids, const float *weights,
                                                   const struct ignis_moe_slot *slots,
                                                   const struct ignis_moe_nvfp4_scales *scales,
                                                   const struct ignis_moe_workspace *workspace, int64_t *acc, void *stream) {
  const char *op = "ignis_moe_nvfp4_experts_prefill";
  if (nvfp4::check_nvfp4_workspace(op, workspace) != 0) return -1;
  if (nvfp4::check_nvfp4_args(op, x, ids, weights, slots, acc, tokens, workspace->prefill_tokens, "prefill_tokens") != 0) {
    return -1;
  }
  // GitHub #939: NULL, each row by its own scale.
  if (scales != nullptr && nvfp4::check_nvfp4_scales(op, scales) != 0) return -1;
  const cudaStream_t s = static_cast<cudaStream_t>(stream);
  const nvfp4::WorkspaceLayout l = nvfp4::workspace_layout(workspace->decode_tokens, workspace->prefill_tokens);
  char *ws = static_cast<char *>(workspace->base);
  nvfp4::PromptParams p{};
  p.x = static_cast<const __nv_bfloat16 *>(x);
  p.weights = weights;
  p.slots = slots;
  p.offset = reinterpret_cast<const uint32_t *>(ws + l.expert_offset);
  p.item_count = reinterpret_cast<const uint32_t *>(ws + l.item_count);
  p.items = reinterpret_cast<const int2 *>(ws + l.items);
  p.sorted = reinterpret_cast<const int32_t *>(ws + l.sorted);
  p.h = reinterpret_cast<float *>(ws + l.prefill_h);
  p.acc = reinterpret_cast<long long *>(acc);
  // The grouping's counts in `offset` (zeroed here), its cursors in chunk_hist (kExperts words at
  // the least): regions the trellis route rewrites on every call too.
  uint32_t *offset = const_cast<uint32_t *>(p.offset);
  uint32_t *cursor = reinterpret_cast<uint32_t *>(ws + l.chunk_hist);
  const uint32_t assignments = tokens * nvfp4::kTopK;
  const uint32_t spread = (assignments + nvfp4::kThreads - 1) / nvfp4::kThreads;
  if (cudaMemsetAsync(offset, 0, sizeof(uint32_t) * (nvfp4::kExperts + 1), s) != cudaSuccess) {
    return fail(std::string(op) + ": " + cudaGetErrorString(cudaGetLastError()));
  }
  nvfp4::group_count_kernel<<<spread, nvfp4::kThreads, 0, s>>>(ids, assignments, offset);
  nvfp4::group_scan_kernel<<<1, nvfp4::kExperts, 0, s>>>(offset, cursor, const_cast<uint32_t *>(p.item_count),
                                                         const_cast<int2 *>(p.items));
  nvfp4::group_scatter_kernel<<<spread, nvfp4::kThreads, 0, s>>>(ids, assignments, cursor, const_cast<int32_t *>(p.sorted));
  if (check_launch((std::string(op) + " (grouping)").c_str()) != 0) return -1;
  const uint32_t items = nvfp4::max_items(tokens);
  p.scale = scales != nullptr ? scales->gate_up : 0.0f;
  nvfp4::prompt_gate_up_kernel<<<dim3(nvfp4::kInter / nvfp4::kOut, items), nvfp4::kThreads, 0, s>>>(p);
  if (check_launch((std::string(op) + " (gate/up)").c_str()) != 0) return -1;
  p.scale = scales != nullptr ? scales->down : 0.0f;
  nvfp4::prompt_down_kernel<<<dim3(nvfp4::kHidden / nvfp4::kOut, items), nvfp4::kThreads, 0, s>>>(p);
  return check_launch((std::string(op) + " (down)").c_str());
}
