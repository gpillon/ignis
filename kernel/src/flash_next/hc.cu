// ignis kernel leaf -- Flash-Next's hyper-connection mix and inject (spec
// flash-next/04, GitHub #302; OURS, ADR 0043). See hc.h for the math.
//
// A mix runs 97 times per decode round, so at decode widths it is latency, not
// bytes (~6.6 MB of weights; GitHub #306). Every route opens with the same
// norm: one CTA per (stream, row), which also takes the 4-output block-inject
// matvec as per-stream partials (no single-CTA GEMV), summed in stream order
// by whichever kernel finishes the mix -- at up to kMaxFusedRows decode rows
// the same code runs inside the down launch instead (hc_norm_down). Then:
// - the decode route (rows <= kDecodeRows, 4 streams): mix_down split by stream
//   over the card, then mix_up and the stream reduce in one kernel that
//   rebuilds the activation from the down partials in every CTA. Three
//   launches, all wide -- two at up to kMaxFusedRows rows since GitHub #306's
//   fusion study, where every down CTA runs the norm of its own stream itself
//   (hc_norm_down); at a model's geometry with FP8 projections, two at every
//   decode width on the overlap route below (GitHub #819), which issues every
//   load its launches do not produce first, the up launch a programmatic
//   dependent of the down launch up to the geometry's kDependentRows;
// - the prefill route: mix_down and mix_up through fn_linear (tensor cores),
//   the activation and the reduce on their own; since GitHub #879, from 65
//   rows (past every verify round's), at a model's geometry with FP8
//   projections on a device that holds them (hc_prefill.h), the two products
//   in launches of their own with the activation and the reduce in their
//   epilogues, the same bits, and, after a sublayer, its pending inject inside
//   each wave's norm (hc_norm_inject); since GitHub #943, on a prompt chunk's call past the decode
//   route's rows that names an 8-bit format (Batch::hc_eight_bit), every wave of the call, its last
//   one of 1..8 rows too, at Qwen4-35B-A3B's geometry takes the products on 8-bit activations
//   (hc_prompt8.h), its norm writing each stream-row's codes and scale beside its BF16 values: moves
//   bits, the same in any wave; a call of 8 rows or fewer keeps the routes above. Since GitHub #958
//   a prompt wave's norm runs on one CTA a row (hc_row_norm: y, or the combine's operands, loaded
//   once a row) and on the 8-bit route takes a pending combine inside its load; at Qwen4-35B-A3B's
//   hidden it runs in a loop over the wave's rows, a row loaded ahead (hc_row_norm_loop); the same bits.
// Both routes round to BF16 at the module's points (hc.h); they differ only in
// fp32 summation order. Partials are combined in a fixed order: no atomics,
// every replay agrees.
//
// The previous sublayer's inject (and, after the MoE, its combine) can ride the
// fused decode route too (fn_hc_mix_after, GitHub #306 step 2): every down CTA
// rebuilds its stream as the inject would have left it -- recomputing the
// combine's gate and row where there is one -- and hc_up_reduce, which runs
// after every down CTA has read the residual, stores it. That at one row; past
// it (GitHub #823) an inject with no combine rides the overlap route's down
// launch up to its geometry's kInjectFoldRows, and a combine and its inject take
// one launch of their own (hc_combine_inject) where they took two.
//
// GitHub #986: a Qwen4-35B-A3B verify call past the decode route's rows, which
// that route takes in launches of 8, runs its two products on the BF16 tensor
// cores in one launch each (hc_verify.h) where the load's dense matrices take
// theirs in one (HcWeights::verify_launch), after hc_norm: moves bits, a row's
// the same at any width of the route. GitHub #987: from the load's rows
// (Geometry::verify_launch_from), so within 8 rows where it names fewer than 9;
// a mix after a pending inject alone, of 2 to the fold's rows (4), keeps the
// overlap route that folds it (folds_inject_in_overlap, GitHub #823).

#include "hc.h"

#include "fusion.h"
#include "hc_prefill.h"
#include "hc_prompt8.h"
#include "hc_prompt8_quant.cuh"
#include "hc_verify.h"

#include "../launch_plan.h"
#include "../moe_combine.cuh"
#include "../pdl_launch.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <string>
#include <type_traits>

namespace ignis::flash_next {

namespace {

// Rows a mix processes at once: its scratch is a few of these rows' streams,
// so a prefill chunk of any width needs at most this many rows of it. GitHub #958, round 3: a prompt
// call's waves are prompt_wave's, at most this many.
constexpr int32_t kWaveRows = launch_plan::kHcMixWaveRows;
constexpr int32_t kThreads = 256;
constexpr int32_t kWarps = kThreads / 32;
// The norm's per-stream inject partials hold one accumulator per stream, and
// a norm thread holds up to kNormSpan elements of its stream (registers, and
// the row in shared memory): streams of up to kNormSpan * kThreads.
constexpr int32_t kMaxStreams = 8;
constexpr int32_t kNormSpan = 16;
// The decode route: its row ceiling, the stream count its lane map is built
// for, and the rank its activation (fp32, every row) fits in shared memory.
constexpr int32_t kDecodeRows = 8;
constexpr int32_t kDecodeStreams = 4;
constexpr int32_t kMaxDecodeRank = 512;

__device__ __forceinline__ float bf(float v) {
  return __bfloat162float(__float2bfloat16(v));
}

__device__ float block_sum(float v, float *shared) {
  for (int32_t offset = 16; offset > 0; offset /= 2) {
    v += __shfl_xor_sync(0xffffffffU, v, offset);
  }
  const int32_t warp = static_cast<int32_t>(threadIdx.x) / 32;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) % 32;
  if (lane == 0) {
    shared[warp] = v;
  }
  __syncthreads();
  float total = 0.0F;
  for (int32_t w = 0; w < kWarps; ++w) {
    total += shared[w];
  }
  __syncthreads();
  return total;
}

__device__ __forceinline__ float warp_sum(float v) {
  for (int32_t offset = 16; offset > 0; offset /= 2) {
    v += __shfl_xor_sync(0xffffffffU, v, offset);
  }
  return v;
}

__device__ __forceinline__ float sigmoid(float v) {
  return 1.0F / (1.0F + __expf(-v));
}

// Two E4M3FN codes, exactly, as fp32.
__device__ __forceinline__ float2 e4m3x2(uint16_t v) {
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v), __NV_E4M3);
  return __half22float2(*reinterpret_cast<const __half2 *>(&h));
}

// acc += the dot of 8 BF16 weights with 8 BF16 inputs (one 16-byte vector each).
__device__ __forceinline__ float dot8(const uint4 &wv, const uint4 &xv, float acc) {
  const auto *wh = reinterpret_cast<const __nv_bfloat162 *>(&wv);
  const auto *xh = reinterpret_cast<const __nv_bfloat162 *>(&xv);
  for (int32_t k = 0; k < 4; ++k) {
    const float2 a = __bfloat1622float2(wh[k]);
    const float2 b = __bfloat1622float2(xh[k]);
    acc = fmaf(a.x, b.x, acc);
    acc = fmaf(a.y, b.y, acc);
  }
  return acc;
}

// The FP8 row-scale payload's scales (flash-next-layout.md 6.1): BF16 [rows] at the next
// multiple of 256 bytes after the codes.
const __nv_bfloat16 *fp8_scales(const Linear &w) {
  const std::size_t codes = static_cast<std::size_t>(w.rows) * w.cols;
  return reinterpret_cast<const __nv_bfloat16 *>(static_cast<const uint8_t *>(w.data) + (codes + 255) / 256 * 256);
}

// One (row, stream) of the grouped RMSNorm, (1 + w), by the whole CTA: the
// stream's `width` elements are load(i) (its BF16 values, as fp32) and `w`'s,
// the normed row to `out` (shared memory) and, unless null, to `global`.
// Thread t holds elements t, t + kThreads, ... and sums their squares in that
// order (the strided loop's order). Its loads are all issued before the
// reduce: one memory round trip.
template <class Load>
__device__ __forceinline__ void norm_stream_of(Load load, const __nv_bfloat16 *__restrict__ w, __nv_bfloat16 *out,
                                               __nv_bfloat16 *__restrict__ global, int32_t width, float eps,
                                               float *partial) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  float v[kNormSpan];
  float scale[kNormSpan];
#pragma unroll
  for (int32_t j = 0; j < kNormSpan; ++j) {
    const int32_t i = tid + j * kThreads;
    v[j] = i < width ? load(i) : 0.0F;
    scale[j] = i < width ? 1.0F + __bfloat162float(w[i]) : 0.0F;
  }
  float squares = 0.0F;
#pragma unroll
  for (int32_t j = 0; j < kNormSpan; ++j) {
    if (tid + j * kThreads < width) {
      squares = fmaf(v[j], v[j], squares);
    }
  }
  const float inv = rsqrtf(block_sum(squares, partial) / static_cast<float>(width) + eps);
#pragma unroll
  for (int32_t j = 0; j < kNormSpan; ++j) {
    const int32_t i = tid + j * kThreads;
    if (i < width) {
      const __nv_bfloat16 n = __float2bfloat16(v[j] * inv * scale[j]);
      if (global != nullptr) {
        global[i] = n;
      }
      out[i] = n;
    }
  }
}

// norm_stream_of the stream `in` itself.
__device__ __forceinline__ void norm_stream(const __nv_bfloat16 *__restrict__ in, const __nv_bfloat16 *__restrict__ w,
                                            __nv_bfloat16 *out, __nv_bfloat16 *__restrict__ global, int32_t width,
                                            float eps, float *partial) {
  norm_stream_of([&](int32_t i) { return __bfloat162float(in[i]); }, w, out, global, width, eps, partial);
}

// The block-inject matvec over one normed (row, stream) `row_normed` (shared
// memory, read back in 16-byte vectors): part[j] = output j over stream s's
// columns only (inject_weight sums the streams).
__device__ __forceinline__ void inject_partials(const __nv_bfloat16 *row_normed, const __nv_bfloat16 *__restrict__ inject,
                                                int32_t s, int32_t streams, int32_t width, float *__restrict__ part,
                                                float (*partials)[kWarps]) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  __syncthreads();
  float dots[kMaxStreams] = {};
  const std::int64_t inject_stride = static_cast<std::int64_t>(streams) * width;
#pragma unroll 2
  for (int32_t c = tid; c < width / 8; c += kThreads) {
    const uint4 nv = reinterpret_cast<const uint4 *>(row_normed)[c];
#pragma unroll
    for (int32_t j = 0; j < kMaxStreams; ++j) {
      if (j < streams) {
        const auto *wr = reinterpret_cast<const uint4 *>(inject + j * inject_stride + s * width);
        dots[j] = dot8(__ldg(wr + c), nv, dots[j]);
      }
    }
  }
  const int32_t warp = tid / 32;
  const int32_t lane = tid % 32;
#pragma unroll
  for (int32_t j = 0; j < kMaxStreams; ++j) {
    if (j < streams) {
      const float v = warp_sum(dots[j]);
      if (lane == 0) {
        partials[j][warp] = v;
      }
    }
  }
  __syncthreads();
  if (tid < streams) {
    float total = 0.0F;
    for (int32_t k = 0; k < kWarps; ++k) {
      total += partials[tid][k];
    }
    part[tid] = total;
  }
}

// GitHub #943: the 8-bit codes of the normed (row, stream) the CTA holds in `row_normed` (each
// thread its own elements, as norm_stream_of wrote them) and its scale, by hc_prompt8_quant.cuh's
// rule for the format (kCodes: 1 FP8, 2 INT8): mix_down's activations on the 8-bit prompt route, a
// scale per token and stream. `partial` is the norm's reduce scratch, free again here.
template <int32_t kCodes>
__device__ __forceinline__ void quantize_stream(const __nv_bfloat16 *row_normed, int32_t width,
                                                uint8_t *__restrict__ codes, float *__restrict__ scale, float *partial) {
  constexpr bool kInt8 = kCodes == 2;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  float amax = 0.0F;
  bool finite = true;
  for (int32_t i = tid; i < width; i += kThreads) {
    const float v = __bfloat162float(row_normed[i]);
    amax = fmaxf(amax, fabsf(v));
    finite = finite && hc_prompt8::finite_value(v);
  }
  for (int32_t offset = 16; offset > 0; offset /= 2) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, offset));
  }
  if (tid % 32 == 0) {
    partial[tid / 32] = amax;
  }
  finite = __syncthreads_or(finite ? 0 : 1) == 0;
  float row_max = 0.0F;
  for (int32_t w = 0; w < kWarps; ++w) {
    row_max = fmaxf(row_max, partial[w]);
  }
  const hc_prompt8::RowScale rs = hc_prompt8::row_scale<kInt8>(row_max, finite);
  for (int32_t i = tid; i < width; i += kThreads) {
    codes[i] = hc_prompt8::code_of<kInt8>(__bfloat162float(row_normed[i]), rs.inverse);
  }
  if (tid == 0) {
    *scale = rs.scale;
  }
  __syncthreads();
}

// normed[r] = grouped RMSNorm of hidden[r], (1 + w), one CTA per (stream,
// row); with block-inject weights, part[r][s][j] = the inject matvec's output
// j over stream s's columns only (inject_weight sums the streams). Two memory
// round trips per CTA, not one per element. GitHub #943: kCodes (1 FP8, 2 INT8)
// also writes each (row, stream)'s 8-bit codes [r][s][hidden] and its scale
// [r][s] (quantize_stream); 0, the route before it, writes neither.
template <int32_t kCodes>
__global__ void hc_norm(const __nv_bfloat16 *__restrict__ hidden, const __nv_bfloat16 *__restrict__ w,
                        const __nv_bfloat16 *__restrict__ inject, __nv_bfloat16 *__restrict__ normed,
                        float *__restrict__ part, int32_t streams, int32_t width, float eps,
                        uint8_t *__restrict__ codes, float *__restrict__ code_scales) {
  __shared__ float partial[kWarps];
  __shared__ float partials[kMaxStreams][kWarps];
  __shared__ __align__(16) __nv_bfloat16 row_normed[kNormSpan * kThreads];
  const int32_t s = static_cast<int32_t>(blockIdx.x);
  const std::int64_t row = blockIdx.y;
  const std::int64_t base = (row * streams + s) * width;
  norm_stream(hidden + base, w + s * width, row_normed, normed + base, width, eps, partial);
  if constexpr (kCodes != 0) {
    quantize_stream<kCodes>(row_normed, width, codes + base, code_scales + row * streams + s, partial);
  }
  if (inject != nullptr) {
    inject_partials(row_normed, inject, s, streams, width, part + (row * streams + s) * streams, partials);
  }
}

// hc_norm of the residual as the previous sublayer's inject leaves it (GitHub #879, a prefill wave):
// each element hc_inject_kernel's bf16(hidden + bf16(y[r][h] * inj[r][s])), stored back in place, then
// normalized and its inject partials taken as hc_norm does. The inject and the norm one after the
// other, in one pass over the residual where they took two. kCodes: hc_norm's (GitHub #943).
template <int32_t kCodes>
__global__ void hc_norm_inject(__nv_bfloat16 *__restrict__ hidden, const __nv_bfloat16 *__restrict__ w,
                               const __nv_bfloat16 *__restrict__ inject, __nv_bfloat16 *__restrict__ normed,
                               float *__restrict__ part, const __nv_bfloat16 *__restrict__ y,
                               const float *__restrict__ inj, int32_t streams, int32_t width, float eps,
                               uint8_t *__restrict__ codes, float *__restrict__ code_scales) {
  __shared__ float partial[kWarps];
  __shared__ float partials[kMaxStreams][kWarps];
  __shared__ __align__(16) __nv_bfloat16 row_normed[kNormSpan * kThreads];
  const int32_t s = static_cast<int32_t>(blockIdx.x);
  const std::int64_t row = blockIdx.y;
  const std::int64_t base = (row * streams + s) * width;
  __nv_bfloat16 *residual = hidden + base;
  const __nv_bfloat16 *y_row = y + row * width;
  const float weight = inj[row * streams + s];
  norm_stream_of(
      [&](int32_t i) {
        const float injection = bf(__bfloat162float(y_row[i]) * weight);
        const __nv_bfloat16 r = __float2bfloat16(__bfloat162float(residual[i]) + injection);
        residual[i] = r;
        return __bfloat162float(r);
      },
      w + s * width, row_normed, normed + base, width, eps, partial);
  if constexpr (kCodes != 0) {
    quantize_stream<kCodes>(row_normed, width, codes + base, code_scales + row * streams + s, partial);
  }
  if (inject != nullptr) {
    inject_partials(row_normed, inject, s, streams, width, part + (row * streams + s) * streams, partials);
  }
}

// inj[s] = bf16(2 * bf16(sigmoid(bf16(raw / streams)))), raw = the inject
// matvec's output s rounded to BF16 as a linear's output is: its per-stream
// partials (`part`, one row's [streams][streams]) summed in stream order.
// kCoherent: the partials by coherent loads (__ldcg), for a programmatic
// dependent that reads them below its wait (hc_overlap_up); the same values.
template <bool kCoherent = false>
__device__ __forceinline__ float inject_weight(const float *part, int32_t s, int32_t streams) {
  float raw = 0.0F;
  for (int32_t q = 0; q < streams; ++q) {
    raw += kCoherent ? __ldcg(part + q * streams + s) : part[q * streams + s];
  }
  const float scaled = bf(bf(raw) / static_cast<float>(streams));
  return bf(2.0F * bf(sigmoid(scaled)));
}

// act = silu(bf16(down / streams)), each step rounded as the BF16 module does.
__global__ void hc_down_activation(const __nv_bfloat16 *__restrict__ down,
                                   __nv_bfloat16 *__restrict__ act, std::int64_t count,
                                   float streams) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    const float d = bf(__bfloat162float(down[i]) / streams);
    act[i] = __float2bfloat16(d / (1.0F + __expf(-d)));
  }
}

// x[r][h] = mean_s(bf16(sigmoid(up) * normed)), and, with the inject partials,
// inj[r][s] (inject_weight).
__global__ void hc_reduce(const __nv_bfloat16 *__restrict__ up, const __nv_bfloat16 *__restrict__ normed,
                          const float *__restrict__ inject_part, __nv_bfloat16 *__restrict__ x,
                          float *__restrict__ inj, int32_t streams, int32_t width) {
  const std::int64_t row = blockIdx.x;
  for (int32_t h = static_cast<int32_t>(threadIdx.x); h < width; h += kThreads) {
    float sum = 0.0F;
    for (int32_t s = 0; s < streams; ++s) {
      const std::int64_t i = (row * streams + s) * width + h;
      const float m = bf(sigmoid(__bfloat162float(up[i])));
      sum += bf(m * __bfloat162float(normed[i]));
    }
    x[row * width + h] = __float2bfloat16(sum / static_cast<float>(streams));
  }
  if (inject_part != nullptr && static_cast<int32_t>(threadIdx.x) < streams) {
    const int32_t s = static_cast<int32_t>(threadIdx.x);
    inj[row * streams + s] = inject_weight(inject_part + row * streams * streams, s, streams);
  }
}

// A 16-byte load of the normed rows: from global memory through the read-only
// path, or from shared memory.
template <bool kShared>
__device__ __forceinline__ uint4 load16(const uint4 *p) {
  if constexpr (kShared) {
    return *p;
  } else {
    return __ldg(p);
  }
}

// The decode route's mix_down, split by stream: part[s][t][k] = the sum over
// stream s's columns c of W[k][c] * normed[t][c], in fp32 (an FP8 row scale is
// applied once the streams are summed). One warp per (output k, stream s);
// `normed` is stream s of row 0, its rows `row_stride` apart.
template <bool kFp8, bool kShared>
__device__ __forceinline__ void down_split(const void *__restrict__ w, const __nv_bfloat16 *normed,
                                           std::int64_t row_stride, float *__restrict__ part, int32_t rank,
                                           int32_t streams, int32_t width, int32_t tokens, int32_t s) {
  const int32_t warp = static_cast<int32_t>(threadIdx.x) / 32;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) % 32;
  const int32_t k = static_cast<int32_t>(blockIdx.x) * kWarps + warp;
  if (k >= rank) {
    return;
  }
  const std::int64_t cols = static_cast<std::int64_t>(streams) * width;
  const std::int64_t first = k * cols + static_cast<std::int64_t>(s) * width;
  float acc[kDecodeRows] = {};
  if (kFp8) {
    const auto *codes = reinterpret_cast<const uint4 *>(static_cast<const uint8_t *>(w) + first);
#pragma unroll 4
    for (int32_t v = lane; v < width / 16; v += 32) {
      const uint4 c = __ldcs(codes + v);
      const auto *cp = reinterpret_cast<const uint16_t *>(&c);
      float2 wf[8];
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        wf[i] = e4m3x2(cp[i]);
      }
#pragma unroll
      for (int32_t t = 0; t < kDecodeRows; ++t) {
        if (t < tokens) {
          const auto *xr = reinterpret_cast<const uint4 *>(normed + t * row_stride) + 2 * v;
          const uint4 x0 = load16<kShared>(xr);
          const uint4 x1 = load16<kShared>(xr + 1);
          const auto *xb0 = reinterpret_cast<const __nv_bfloat162 *>(&x0);
          const auto *xb1 = reinterpret_cast<const __nv_bfloat162 *>(&x1);
#pragma unroll
          for (int32_t i = 0; i < 4; ++i) {
            const float2 a = __bfloat1622float2(xb0[i]);
            acc[t] = fmaf(wf[i].x, a.x, acc[t]);
            acc[t] = fmaf(wf[i].y, a.y, acc[t]);
          }
#pragma unroll
          for (int32_t i = 0; i < 4; ++i) {
            const float2 a = __bfloat1622float2(xb1[i]);
            acc[t] = fmaf(wf[4 + i].x, a.x, acc[t]);
            acc[t] = fmaf(wf[4 + i].y, a.y, acc[t]);
          }
        }
      }
    }
  } else {
    const auto *row = reinterpret_cast<const uint4 *>(static_cast<const __nv_bfloat16 *>(w) + first);
#pragma unroll 4
    for (int32_t v = lane; v < width / 8; v += 32) {
      const uint4 wv = __ldcs(row + v);
#pragma unroll
      for (int32_t t = 0; t < kDecodeRows; ++t) {
        if (t < tokens) {
          acc[t] = dot8(wv, load16<kShared>(reinterpret_cast<const uint4 *>(normed + t * row_stride) + v), acc[t]);
        }
      }
    }
  }
#pragma unroll
  for (int32_t t = 0; t < kDecodeRows; ++t) {
    if (t < tokens) {
      const float v = warp_sum(acc[t]);
      if (lane == 0) {
        part[(static_cast<std::int64_t>(s) * tokens + t) * rank + k] = v;
      }
    }
  }
}

template <bool kFp8>
__global__ void hc_down_split(const void *__restrict__ w, const __nv_bfloat16 *__restrict__ normed,
                              float *__restrict__ part, int32_t rank, int32_t streams, int32_t width,
                              int32_t tokens) {
  const int32_t s = static_cast<int32_t>(blockIdx.y);
  down_split<kFp8, false>(w, normed + static_cast<std::int64_t>(s) * width, static_cast<std::int64_t>(streams) * width,
                          part, rank, streams, width, tokens, s);
}

// What the fused down launch adds to the residual as it reads it (GitHub #306,
// step 2): the previous sublayer's inject, hidden_s + bf16(y * inj_s), y the
// sublayer's BF16 output -- or, with `acc`, the MoE combine of acc, shared, x
// and w_gate (ignis_moe_combine's operands, its code), which stream 0's writer
// CTA also stores to `y` for hc_up_reduce. Null `inj`: nothing pending.
struct PendingArgs {
  __nv_bfloat16 *y = nullptr;
  const float *inj = nullptr;
  const long long *acc = nullptr;
  const float *shared = nullptr;
  const __nv_bfloat16 *x = nullptr;
  const __nv_bfloat16 *w_gate = nullptr;
};
static_assert(std::has_unique_object_representations_v<PendingArgs>,
              "no padding in a launch argument: every byte of a captured node is the call's");

// The folded combine runs ignis_moe_combine's own gate and value (moe_combine.cuh), whose
// reduction order is written for the CTA this kernel launches.
static_assert(kThreads == ignis_moe::kCombineThreads, "the folded combine's gate needs the combine's CTA");

// The decode route's norm and mix_down in one launch (GitHub #306, the fusion
// study). CTA (b, s) of the down split first normalizes stream s of every row
// into shared memory with hc_norm's own code, then takes hc_down_split's
// outputs from there: its partials are hc_down_split's, bit for bit. The last
// CTA of each stream (b == gridDim.x - 1, past the down split's blocks) writes
// the normed rows hc_up_reduce reads and the inject partials, as hc_norm does.
// With a pending inject every CTA rebuilds its stream as hc_inject_kernel (and
// combine_kernel) would have left it, value for value; hc_up_reduce stores it.
// The pending kind is a template parameter so the rebuild's loads stay free of
// stores and branches: the norm issues them all before its reduce, one memory
// round trip (a runtime branch with the combined y's store inside serialized
// them: the folded mix ran 3.8 us slower than the inject and the mix apart).
// Dynamic shared memory: the rows' normed stream, tokens * width BF16.
enum PendingKind : int { kNothing = 0, kInject = 1, kCombine = 2 };

// The hidden widths a combine folds at: the MoE geometries' (ignis_moe.h).
constexpr int32_t kFlashNextHidden = ignis_moe::kFlashNext.hidden;
constexpr int32_t kQwen4Hidden = ignis_moe::kQwen4.hidden;

// kCombineHidden: the width of a folded combine's gate (the model's hidden width), 0 without one.
template <bool kFp8, PendingKind kPending, int kCombineHidden>
__global__ void hc_norm_down(const __nv_bfloat16 *__restrict__ hidden, const __nv_bfloat16 *__restrict__ w_norm,
                             const __nv_bfloat16 *__restrict__ inject, const void *__restrict__ w_down,
                             __nv_bfloat16 *__restrict__ normed, float *__restrict__ inject_part,
                             float *__restrict__ down_part, int32_t rank, int32_t streams, int32_t width,
                             int32_t tokens, float eps, PendingArgs p) {
  extern __shared__ __align__(16) unsigned char fused_smem[];
  __shared__ float partial[kWarps];
  __shared__ float partials[kMaxStreams][kWarps];
  __shared__ float gate_slot;
  auto *rows_normed = reinterpret_cast<__nv_bfloat16 *>(fused_smem);
  const int32_t s = static_cast<int32_t>(blockIdx.y);
  const bool writer = blockIdx.x == gridDim.x - 1;
  for (int32_t t = 0; t < tokens; ++t) {
    const std::int64_t base = (static_cast<std::int64_t>(t) * streams + s) * width;
    if constexpr (kPending == kNothing) {
      norm_stream(hidden + base, w_norm + s * width, rows_normed + t * width, writer ? normed + base : nullptr, width,
                  eps, partial);
    } else {
      const std::int64_t row = static_cast<std::int64_t>(t) * width;
      float gate = 0.0F;
      if constexpr (kPending == kCombine) {
        gate = ignis_moe::combine_gate<kCombineHidden>(p.x + row, p.w_gate, partial, &gate_slot);
      }
      const float injection = __ldg(p.inj + t * streams + s);
      // The combine's BF16 row, as combine_kernel stores it.
      const auto combined = [&](int32_t i) {
        return ignis_moe::combine_value(gate, __ldg(p.shared + row + i), __ldg(p.acc + row + i));
      };
      const auto load = [&](int32_t i) {
        float y;
        if constexpr (kPending == kCombine) {
          y = __bfloat162float(combined(i));
        } else {
          y = __bfloat162float(__ldg(p.y + row + i));
        }
        return bf(__bfloat162float(hidden[base + i]) + bf(y * injection));
      };
      norm_stream_of(load, w_norm + s * width, rows_normed + t * width, writer ? normed + base : nullptr, width, eps,
                     partial);
      if constexpr (kPending == kCombine) {
        // Stream 0's writer stores the combined row for hc_up_reduce, after the batch of loads.
        if (writer && s == 0) {
          for (int32_t i = static_cast<int32_t>(threadIdx.x); i < width; i += kThreads) {
            p.y[row + i] = combined(i);
          }
        }
      }
    }
    if (writer && inject != nullptr) {
      inject_partials(rows_normed + t * width, inject, s, streams, width,
                      inject_part + (static_cast<std::int64_t>(t) * streams + s) * streams, partials);
    }
  }
  if (writer) {
    return;
  }
  __syncthreads();
  down_split<kFp8, true>(w_down, rows_normed, width, down_part, rank, streams, width, tokens, s);
}

// The fused down kernel of a weight format for a pending kind.
template <bool kFp8>
decltype(&hc_norm_down<kFp8, kNothing, 0>) norm_down_kernel(PendingKind kind, int32_t hidden) {
  if (kind == kNothing) return hc_norm_down<kFp8, kNothing, 0>;
  if (kind == kInject) return hc_norm_down<kFp8, kInject, 0>;
  // fn_hc_mix_after refuses a combine at any other width.
  if (hidden == kFlashNextHidden) return hc_norm_down<kFp8, kCombine, kFlashNextHidden>;
  if (hidden == kQwen4Hidden) return hc_norm_down<kFp8, kCombine, kQwen4Hidden>;
  return nullptr;
}

// The decode route folds the norm into its down launch unless switched off (fusion.h,
// IGNIS_FN_HC_FUSED).
bool decode_fused() { return fused(Fusion::HcNorm); }

// The rows the fused launch takes: every down CTA normalizes each row in turn,
// so past three rows the serial norms cost what the saved launch did
// (bench_flash_next_hc, 2026-10-08: 1 row 14.2 -> 10.6 us, 3 rows 18.1 ->
// 16.5, 4 rows 19.9 -> 20.1, 8 rows 27.7 -> 35.3); past it the norm keeps its
// own launch.
constexpr int32_t kMaxFusedRows = 3;
// Its dynamic shared memory, the rows' normed stream, inside the default 48 KiB
// with the kernel's static arrays.
static_assert(kMaxFusedRows * kNormSpan * kThreads * sizeof(__nv_bfloat16) +
                      (kWarps + kMaxStreams * kWarps + 1) * sizeof(float) <=
                  48 * 1024,
              "the fused norm's rows outgrow the default dynamic shared memory");

// The decode route's mix_up and reduce in one pass, 16 h per CTA, two per
// warp. Every CTA first rebuilds the activation from the down partials
// (act = silu(bf16(bf16(down) / streams)), down = the streams' partials summed
// in order, FP8-scaled, rounded as a linear's output), then four lanes share
// each (stream, h) row of mix_up: lane = 16 * (h of the pair) + 4 * stream +
// quarter. x[t][h] = bf16(sum over streams in order of bf16(bf16(sigmoid(up))
// * normed) / streams), and block 0 writes inj from the inject partials.
template <bool kFp8>
__global__ void hc_up_reduce(const void *__restrict__ w, const __nv_bfloat16 *__restrict__ up_scales,
                             const float *__restrict__ down_part, const __nv_bfloat16 *__restrict__ down_scales,
                             const __nv_bfloat16 *__restrict__ normed, const float *__restrict__ inject_part,
                             __nv_bfloat16 *__restrict__ x, float *__restrict__ inj, int32_t rank, int32_t width,
                             int32_t tokens, PendingArgs pending, __nv_bfloat16 *__restrict__ residual,
                             long long *__restrict__ acc_zero) {
  constexpr int32_t streams = kDecodeStreams;
  __shared__ __align__(16) float act[kDecodeRows * kMaxDecodeRank];
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < tokens * rank; i += kThreads) {
    const int32_t t = i / rank;
    const int32_t k = i % rank;
    float sum = 0.0F;
    for (int32_t s = 0; s < streams; ++s) {
      sum += down_part[(static_cast<std::int64_t>(s) * tokens + t) * rank + k];
    }
    const float down = bf(down_scales != nullptr ? sum * __bfloat162float(down_scales[k]) : sum);
    const float d = bf(down / static_cast<float>(streams));
    act[i] = bf(d / (1.0F + __expf(-d)));
  }
  if (inject_part != nullptr && blockIdx.x == 0 && static_cast<int32_t>(threadIdx.x) < tokens * streams) {
    const int32_t t = static_cast<int32_t>(threadIdx.x) / streams;
    const int32_t s = static_cast<int32_t>(threadIdx.x) % streams;
    inj[t * streams + s] = inject_weight(inject_part + t * streams * streams, s, streams);
  }
  __syncthreads();

  const int32_t warp = static_cast<int32_t>(threadIdx.x) / 32;
  const int32_t lane = static_cast<int32_t>(threadIdx.x) % 32;
  const int32_t pair = lane / 16;
  const int32_t s = (lane / 4) % 4;
  const int32_t quarter = lane % 4;
  const int32_t h = (static_cast<int32_t>(blockIdx.x) * kWarps + warp) * 2 + pair;
  const std::int64_t o = static_cast<std::int64_t>(s) * width + h;  // the mix_up row
  float acc[kDecodeRows] = {};
  if (kFp8) {
    const auto *codes = reinterpret_cast<const uint4 *>(static_cast<const uint8_t *>(w) + o * rank);
#pragma unroll 2
    for (int32_t v = quarter; v < rank / 16; v += 4) {
      const uint4 c = __ldcs(codes + v);
      const auto *cp = reinterpret_cast<const uint16_t *>(&c);
      float2 wf[8];
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        wf[i] = e4m3x2(cp[i]);
      }
#pragma unroll
      for (int32_t t = 0; t < kDecodeRows; ++t) {
        if (t < tokens) {
          const float4 *a = reinterpret_cast<const float4 *>(&act[t * rank + v * 16]);
#pragma unroll
          for (int32_t i = 0; i < 4; ++i) {
            const float4 av = a[i];
            acc[t] = fmaf(wf[2 * i].x, av.x, acc[t]);
            acc[t] = fmaf(wf[2 * i].y, av.y, acc[t]);
            acc[t] = fmaf(wf[2 * i + 1].x, av.z, acc[t]);
            acc[t] = fmaf(wf[2 * i + 1].y, av.w, acc[t]);
          }
        }
      }
    }
  } else {
    const auto *row = reinterpret_cast<const uint4 *>(static_cast<const __nv_bfloat16 *>(w) + o * rank);
#pragma unroll 2
    for (int32_t v = quarter; v < rank / 8; v += 4) {
      const uint4 wv = __ldcs(row + v);
      const auto *wh = reinterpret_cast<const __nv_bfloat162 *>(&wv);
#pragma unroll
      for (int32_t t = 0; t < kDecodeRows; ++t) {
        if (t < tokens) {
          const float4 *a = reinterpret_cast<const float4 *>(&act[t * rank + v * 8]);
#pragma unroll
          for (int32_t i = 0; i < 2; ++i) {
            const float4 av = a[i];
            const float2 w0 = __bfloat1622float2(wh[2 * i]);
            const float2 w1 = __bfloat1622float2(wh[2 * i + 1]);
            acc[t] = fmaf(w0.x, av.x, acc[t]);
            acc[t] = fmaf(w0.y, av.y, acc[t]);
            acc[t] = fmaf(w1.x, av.z, acc[t]);
            acc[t] = fmaf(w1.y, av.w, acc[t]);
          }
        }
      }
    }
  }
  const float scale = kFp8 ? __bfloat162float(up_scales[o]) : 1.0F;
  const int32_t leader = lane & ~15;  // stream 0, quarter 0 of this lane's h
#pragma unroll
  for (int32_t t = 0; t < kDecodeRows; ++t) {
    if (t < tokens) {
      float dot = acc[t];
      dot += __shfl_xor_sync(0xffffffffU, dot, 1);
      dot += __shfl_xor_sync(0xffffffffU, dot, 2);
      const float up = bf(kFp8 ? dot * scale : dot);
      const float m = bf(sigmoid(up));
      const float term = bf(m * __bfloat162float(normed[t * streams * static_cast<std::int64_t>(width) + o]));
      float sum = 0.0F;
#pragma unroll
      for (int32_t q = 0; q < streams; ++q) {
        sum += __shfl_sync(0xffffffffU, term, leader + 4 * q);
      }
      if (lane == leader) {
        x[static_cast<std::int64_t>(t) * width + h] = __float2bfloat16(sum / static_cast<float>(streams));
      }
    }
  }
  // A pending inject (GitHub #306, step 2): the residual the down launch rebuilt, stored, each
  // (stream, h) by its quarter-0 lane as hc_inject_kernel would store it; with a combine, the
  // accumulator it read zeroed for the next MoE op (ignis_moe_combine's contract), by stream 0's.
  if (pending.inj != nullptr && quarter == 0) {
    for (int32_t t = 0; t < tokens; ++t) {
      const std::int64_t i = t * streams * static_cast<std::int64_t>(width) + o;
      const float injection =
          bf(__bfloat162float(pending.y[static_cast<std::int64_t>(t) * width + h]) * pending.inj[t * streams + s]);
      residual[i] = __float2bfloat16(__bfloat162float(residual[i]) + injection);
      if (acc_zero != nullptr && s == 0) {
        acc_zero[static_cast<std::int64_t>(t) * width + h] = 0;
      }
    }
  }
}

// ---- the overlap route (GitHub #580, #819) ----------------------------------------------------
//
// The decode route's two launches at a model's geometry with FP8 projections, rewritten so no
// load waits behind one it does not depend on (#580's round-kernel bench on Flash-Next, 2026-11-11,
// a tool of the research branch this tree does not carry). In
// their SASS, hc_norm_down issues its weight loads only after the norm (a memory round trip and
// three barriers) and then in four dependent waves, its writer CTA loads the block-inject weights
// one vector at a time, and hc_up_reduce loads its weights one vector at a time after rebuilding
// the activation from the partials. Here each launch issues first every load that does not depend
// on its own results: the down CTAs' weights (a lane's 16-byte vectors of a row), the writer's
// block-inject weights, every row's norm inputs (with a pending combine, its gate's operands too);
// the rows' reductions then share one barrier pair, and the norm rides the down launch at every
// decode width. Up to the geometry's kDependentRows (one row before GitHub #823) the up launch is a
// programmatic dependent of the down launch (pdl_launch.cuh): it is resident while the down launch
// runs, fetches its weights then, and waits for the down launch's results only when it reads them.
// Every value is computed by the
// expressions of the kernels above in the same order: the same bits (test_flash_next_hc.cu holds
// it at 1..8 rows, at both models' geometries). That bench, Flash-Next, a layer's two mixes from
// DRAM: 1 row 26.3 -> 16.1 us, 2 rows 31.0 -> 22.6, 3 rows 38.2 -> 25.3, 4 rows 45.3 -> 27.7, 8 rows
// 61.4 -> 40.2; Qwen4-35B-A3B is measured served (#819).

// The geometries the route is written for (flash_next_internal.h's contract: 4 streams; Flash-Next's
// 2560 wide at rank 320, Qwen4-35B-A3B's 2048 at rank 256, GitHub #819): a thread's elements of a
// stream, a lane's FP8 vectors of a mix_down row and of a mix_up row, a thread's block-inject
// vectors, and the rows up to which the up launch is the down launch's dependent (overlap_launch).
// The route's kernels take one as their template argument.
template <int32_t kHiddenOf, int32_t kRankOf, int32_t kDependentRowsOf, int32_t kInjectFoldRowsOf>
struct OverlapDims {
  static constexpr int32_t kHidden = kHiddenOf;
  static constexpr int32_t kRank = kRankOf;
  // The rows up to which the up launch is a programmatic dependent of the down launch (overlap_launch).
  static constexpr int32_t kDependentRows = kDependentRowsOf;
  // The rows up to which a pending inject with no combine rides the down launch (folds_inject_in_overlap).
  static constexpr int32_t kInjectFoldRows = kInjectFoldRowsOf;
  static constexpr int32_t kWidth = kDecodeStreams * kHidden;
  static constexpr int32_t kSpan = kHidden / kThreads;
  static constexpr int32_t kDownVectors = kHidden / 16 / 32;
  static constexpr int32_t kUpVectors = kRank / 16 / 4;
  static constexpr int32_t kInjectVectors = (kHidden / 8 + kThreads - 1) / kThreads;
  static_assert(kSpan * kThreads == kHidden && kDownVectors * 32 * 16 == kHidden && kUpVectors * 64 == kRank &&
                    kRank % kWarps == 0,
                "the overlap route's loads cover its geometry exactly");
};
// kDependentRows: the up launch as a programmatic dependent pays at one row and loses at three and
// eight on Flash-Next (#580's round-kernel bench, 2026-11-11, a run of its own and not the one the
// route's figures above come from, so its plain figures at 3 and 8 rows differ from those by up to
// 0.6 us: us a layer's two mixes with the dependency against without it, 1 row 15.98 against 17.79,
// 3 rows 26.68 against 24.93, 8 rows 45.00 against 39.66). GitHub #823 (bench_flash_next_hc, 24
// weight sets, two passes, us a mix, the dependency at every width against without it): Flash-Next
// pays at two rows too (8.05 against 8.98) and loses at three (11.06 against 10.10); Qwen4-35B-A3B
// pays at two and three (6.11 against 7.02, 7.40 against 8.04) and loses at four (9.42 against
// 9.12) and at six to eight (14.83 against 12.95 at eight). kInjectFoldRows: folds_inject_in_overlap.
using FlashNextOverlap = OverlapDims<2560, 320, 2, 2>;
using Qwen4Overlap = OverlapDims<2048, 256, 3, 4>;

// hc_norm_down of `kRows` rows: its grid (rank / 8 down CTAs and a writer per stream), its values.
// Dynamic shared memory: the rows' normed stream, kRows * hidden BF16.
template <class D, int32_t kRows, PendingKind kPending>
__global__ void __launch_bounds__(kThreads, kRows <= 3 ? 2 : 1)
    hc_overlap_down(const __nv_bfloat16 *__restrict__ hidden, const __nv_bfloat16 *__restrict__ w_norm,
                    const __nv_bfloat16 *__restrict__ inject, const uint8_t *__restrict__ w_down,
                    __nv_bfloat16 *__restrict__ normed, float *__restrict__ inject_part,
                    float *__restrict__ down_part, float eps, PendingArgs p) {
  extern __shared__ __align__(16) unsigned char overlap_smem[];
  __shared__ float partial[kRows][kWarps];
  __shared__ float gate_partial[kPending == kCombine ? kRows : 1][kWarps];
  __shared__ float gates[kRows];
  __shared__ float inject_partial[kRows][kDecodeStreams][kWarps];
  auto *rows_normed = reinterpret_cast<__nv_bfloat16 *>(overlap_smem);
  // The up launch may be scheduled now: it waits for this grid before reading what it writes.
  ignis::pdl::launch_dependents();
  constexpr int32_t streams = kDecodeStreams;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid / 32;
  const int32_t lane = tid % 32;
  const int32_t s = static_cast<int32_t>(blockIdx.y);
  const bool writer = blockIdx.x == gridDim.x - 1;
  const int32_t k = static_cast<int32_t>(blockIdx.x) * kWarps + warp;

  // 1. The weights: a down CTA's mix_down rows, the writer's block-inject columns.
  uint4 wv[D::kDownVectors];
  uint4 iw[D::kInjectVectors][kDecodeStreams];
  if (!writer) {
    const auto *codes =
        reinterpret_cast<const uint4 *>(w_down + static_cast<std::int64_t>(k) * D::kWidth + s * D::kHidden);
#pragma unroll
    for (int32_t i = 0; i < D::kDownVectors; ++i) {
      wv[i] = __ldcs(codes + lane + 32 * i);
    }
  } else if (inject != nullptr) {
#pragma unroll
    for (int32_t cc = 0; cc < D::kInjectVectors; ++cc) {
      const int32_t c = tid + kThreads * cc;
      if (c < D::kHidden / 8) {
#pragma unroll
        for (int32_t j = 0; j < streams; ++j) {
          const auto *wr =
              reinterpret_cast<const uint4 *>(inject + static_cast<std::int64_t>(j) * D::kWidth + s * D::kHidden);
          iw[cc][j] = __ldg(wr + c);
        }
      }
    }
  }

  // 2. Every row's norm inputs: norm_stream_of's values (and with a pending inject or combine,
  //    hc_norm_down's rebuild of them), thread t holding elements t, t + kThreads, ...
  float scale[D::kSpan];
#pragma unroll
  for (int32_t j = 0; j < D::kSpan; ++j) {
    scale[j] = 1.0F + __bfloat162float(w_norm[s * D::kHidden + tid + j * kThreads]);
  }
  float v[kRows][D::kSpan];
  __nv_bfloat16 combined[kPending == kCombine ? kRows : 1][D::kSpan];
  if constexpr (kPending == kNothing) {
#pragma unroll
    for (int32_t t = 0; t < kRows; ++t) {
#pragma unroll
      for (int32_t j = 0; j < D::kSpan; ++j) {
        v[t][j] = __bfloat162float(hidden[(t * streams + s) * D::kHidden + tid + j * kThreads]);
      }
    }
  } else if constexpr (kPending == kInject) {
#pragma unroll
    for (int32_t t = 0; t < kRows; ++t) {
      const float injection = __ldg(p.inj + t * streams + s);
#pragma unroll
      for (int32_t j = 0; j < D::kSpan; ++j) {
        const int32_t i = tid + j * kThreads;
        const float y = __bfloat162float(__ldg(p.y + t * D::kHidden + i));
        v[t][j] = bf(__bfloat162float(hidden[(t * streams + s) * D::kHidden + i]) + bf(y * injection));
      }
    }
  } else {
    // The combine's gate in ignis_moe::combine_gate's order (each thread's strided chain, the warp
    // butterfly, the warps' partials summed in order), every row's at once.
    float shared_v[kRows][D::kSpan];
    long long acc_v[kRows][D::kSpan];
    float hid[kRows][D::kSpan];
    float dot[kRows];
    float injection[kRows];
#pragma unroll
    for (int32_t t = 0; t < kRows; ++t) {
      injection[t] = __ldg(p.inj + t * streams + s);
      dot[t] = 0.0F;
#pragma unroll
      for (int32_t j = 0; j < D::kSpan; ++j) {
        const int32_t i = tid + j * kThreads;
        dot[t] = fmaf(__bfloat162float(p.x[t * D::kHidden + i]), __bfloat162float(p.w_gate[i]), dot[t]);
        shared_v[t][j] = __ldg(p.shared + t * D::kHidden + i);
        acc_v[t][j] = __ldg(p.acc + t * D::kHidden + i);
        hid[t][j] = __bfloat162float(hidden[(t * streams + s) * D::kHidden + i]);
      }
    }
#pragma unroll
    for (int32_t t = 0; t < kRows; ++t) {
      const float d = ignis_moe::warp_sum(dot[t]);
      if (lane == 0) {
        gate_partial[t][warp] = d;
      }
    }
    __syncthreads();
    if (tid < kRows) {
      float sum = 0.0f;
#pragma unroll
      for (int32_t w = 0; w < kWarps; ++w) {
        sum += gate_partial[tid][w];
      }
      gates[tid] = 1.0f / (1.0f + expf(-sum));
    }
    __syncthreads();
#pragma unroll
    for (int32_t t = 0; t < kRows; ++t) {
      const float gate = gates[t];
#pragma unroll
      for (int32_t j = 0; j < D::kSpan; ++j) {
        combined[t][j] = ignis_moe::combine_value(gate, shared_v[t][j], acc_v[t][j]);
        v[t][j] = bf(hid[t][j] + bf(__bfloat162float(combined[t][j]) * injection[t]));
      }
    }
  }

  // 3. The rows' squares, block_sum's order, one barrier for all rows; the normed rows to shared
  //    memory and, from the writer, to `normed` (and stream 0's writer stores the combined y).
  float inv[kRows];
#pragma unroll
  for (int32_t t = 0; t < kRows; ++t) {
    float squares = 0.0F;
#pragma unroll
    for (int32_t j = 0; j < D::kSpan; ++j) {
      squares = fmaf(v[t][j], v[t][j], squares);
    }
    squares = warp_sum(squares);
    if (lane == 0) {
      partial[t][warp] = squares;
    }
  }
  __syncthreads();
#pragma unroll
  for (int32_t t = 0; t < kRows; ++t) {
    float total = 0.0F;
#pragma unroll
    for (int32_t w = 0; w < kWarps; ++w) {
      total += partial[t][w];
    }
    inv[t] = rsqrtf(total / static_cast<float>(D::kHidden) + eps);
  }
#pragma unroll
  for (int32_t t = 0; t < kRows; ++t) {
#pragma unroll
    for (int32_t j = 0; j < D::kSpan; ++j) {
      const int32_t i = tid + j * kThreads;
      const __nv_bfloat16 n = __float2bfloat16(v[t][j] * inv[t] * scale[j]);
      rows_normed[t * D::kHidden + i] = n;
      if (writer) {
        normed[(t * streams + s) * D::kHidden + i] = n;
      }
    }
  }
  if constexpr (kPending == kCombine) {
    if (writer && s == 0) {
#pragma unroll
      for (int32_t t = 0; t < kRows; ++t) {
#pragma unroll
        for (int32_t j = 0; j < D::kSpan; ++j) {
          p.y[t * D::kHidden + tid + j * kThreads] = combined[t][j];
        }
      }
    }
  }
  __syncthreads();

  // 4. The writer: inject_partials' values for every row. The down CTAs: down_split's.
  if (writer) {
    if (inject == nullptr) {
      return;
    }
    float dots[kRows][kDecodeStreams];
#pragma unroll
    for (int32_t t = 0; t < kRows; ++t) {
#pragma unroll
      for (int32_t j = 0; j < streams; ++j) {
        dots[t][j] = 0.0F;
      }
    }
#pragma unroll
    for (int32_t cc = 0; cc < D::kInjectVectors; ++cc) {
      const int32_t c = tid + kThreads * cc;
      if (c < D::kHidden / 8) {
#pragma unroll
        for (int32_t t = 0; t < kRows; ++t) {
          const uint4 nv = reinterpret_cast<const uint4 *>(rows_normed + t * D::kHidden)[c];
#pragma unroll
          for (int32_t j = 0; j < streams; ++j) {
            dots[t][j] = dot8(iw[cc][j], nv, dots[t][j]);
          }
        }
      }
    }
#pragma unroll
    for (int32_t t = 0; t < kRows; ++t) {
#pragma unroll
      for (int32_t j = 0; j < streams; ++j) {
        const float d = warp_sum(dots[t][j]);
        if (lane == 0) {
          inject_partial[t][j][warp] = d;
        }
      }
    }
    __syncthreads();
    if (tid < kRows * streams) {
      const int32_t t = tid / streams;
      const int32_t j = tid % streams;
      float total = 0.0F;
      for (int32_t w = 0; w < kWarps; ++w) {
        total += inject_partial[t][j][w];
      }
      inject_part[(t * streams + s) * streams + j] = total;
    }
    return;
  }
  float acc[kRows];
#pragma unroll
  for (int32_t t = 0; t < kRows; ++t) {
    acc[t] = 0.0F;
  }
#pragma unroll
  for (int32_t n = 0; n < D::kDownVectors; ++n) {
    const int32_t vv = lane + 32 * n;
    const auto *cp = reinterpret_cast<const uint16_t *>(&wv[n]);
    float2 wf[8];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      wf[i] = e4m3x2(cp[i]);
    }
#pragma unroll
    for (int32_t t = 0; t < kRows; ++t) {
      const auto *xr = reinterpret_cast<const uint4 *>(rows_normed + t * D::kHidden) + 2 * vv;
      const uint4 x0 = xr[0];
      const uint4 x1 = xr[1];
      const auto *xb0 = reinterpret_cast<const __nv_bfloat162 *>(&x0);
      const auto *xb1 = reinterpret_cast<const __nv_bfloat162 *>(&x1);
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        const float2 a = __bfloat1622float2(xb0[i]);
        acc[t] = fmaf(wf[i].x, a.x, acc[t]);
        acc[t] = fmaf(wf[i].y, a.y, acc[t]);
      }
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        const float2 a = __bfloat1622float2(xb1[i]);
        acc[t] = fmaf(wf[4 + i].x, a.x, acc[t]);
        acc[t] = fmaf(wf[4 + i].y, a.y, acc[t]);
      }
    }
  }
#pragma unroll
  for (int32_t t = 0; t < kRows; ++t) {
    const float d = warp_sum(acc[t]);
    if (lane == 0) {
      down_part[(s * kRows + t) * D::kRank + k] = d;
    }
  }
}

// hc_up_reduce of `kRows` rows: its grid, lane map and values. Its weights, the scales and what the
// down launch does not write (the pending injection weights, the residual it reads) are loaded
// before griddepcontrol.wait; what the down launch writes (the partials, the normed rows, the
// inject partials, a combine's y) after it, with coherent loads through pointers that are not
// __restrict__ (ptxas scheduled a non-coherent load of the partials above the wait). The partials
// of every row are loaded before any is summed. kDependent: launched as the down launch's
// programmatic dependent (the wait compiled in only then).
template <class D, int32_t kRows, bool kPending, bool kDependent>
__global__ void __launch_bounds__(kThreads)
    hc_overlap_up(const uint8_t *__restrict__ w, const __nv_bfloat16 *__restrict__ up_scales,
                  const float *down_part, const __nv_bfloat16 *__restrict__ down_scales,
                  const __nv_bfloat16 *normed, const float *inject_part, __nv_bfloat16 *__restrict__ x,
                  float *__restrict__ inj, PendingArgs pending, __nv_bfloat16 *residual,
                  long long *__restrict__ acc_zero) {
  constexpr int32_t streams = kDecodeStreams;
  constexpr int32_t kIters = (kRows * D::kRank + kThreads - 1) / kThreads;
  __shared__ __align__(16) float act[kRows * D::kRank];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid / 32;
  const int32_t lane = tid % 32;
  const int32_t pair = lane / 16;
  const int32_t s = (lane / 4) % 4;
  const int32_t quarter = lane % 4;
  const int32_t h = (static_cast<int32_t>(blockIdx.x) * kWarps + warp) * 2 + pair;
  const std::int64_t o = static_cast<std::int64_t>(s) * D::kHidden + h;  // the mix_up row

  uint4 wv[D::kUpVectors];
  {
    const auto *codes = reinterpret_cast<const uint4 *>(w + o * D::kRank);
#pragma unroll
    for (int32_t i = 0; i < D::kUpVectors; ++i) {
      wv[i] = __ldcs(codes + quarter + 4 * i);
    }
  }
  // The scales by coherent loads too: ptxas keeps them above griddepcontrol.wait (it moved
  // non-coherent ones below it, a memory round trip after the wait).
  const float scale = __bfloat162float(__ldcs(up_scales + o));
  float dscale[kIters];
#pragma unroll
  for (int32_t it = 0; it < kIters; ++it) {
    const int32_t i = tid + it * kThreads;
    dscale[it] = i < kRows * D::kRank ? __bfloat162float(__ldcs(down_scales + i % D::kRank)) : 0.0F;
  }
  float pending_inj[kRows];
  float res[kRows];
  if constexpr (kPending) {
    if (quarter == 0) {
#pragma unroll
      for (int32_t t = 0; t < kRows; ++t) {
        pending_inj[t] = pending.inj[t * streams + s];
        res[t] = __bfloat162float(residual[t * D::kWidth + o]);
      }
    }
  }
  if constexpr (kDependent) {
    ignis::pdl::wait();
  }
  // GitHub #981: what reads x next (the GDN's or the attention's first GEMV, the shared expert's, the
  // router's logits) may start now and load its weights; it reads x after its own wait. After this
  // launch's wait, so that nothing the down launch writes is read early either. Not at Flash-Next's
  // geometry, whose mix and product behind it took 1 to 2% longer with it at three to eight rows.
  if constexpr (D::kHidden == kQwen4Hidden) {
    ignis::pdl::launch_dependents();
  }

  float dp[kIters][kDecodeStreams];
#pragma unroll
  for (int32_t it = 0; it < kIters; ++it) {
    const int32_t i = tid + it * kThreads;
    if (i < kRows * D::kRank) {
      const int32_t t = i / D::kRank;
      const int32_t kk = i % D::kRank;
#pragma unroll
      for (int32_t q = 0; q < streams; ++q) {
        dp[it][q] = __ldcg(down_part + (q * kRows + t) * D::kRank + kk);
      }
    }
  }
  float nrm[kRows];
#pragma unroll
  for (int32_t t = 0; t < kRows; ++t) {
    nrm[t] = __bfloat162float(__ldcg(normed + t * D::kWidth + o));
  }
  float py[kRows];
  if constexpr (kPending) {
    if (quarter == 0) {
#pragma unroll
      for (int32_t t = 0; t < kRows; ++t) {
        py[t] = __bfloat162float(__ldcg(pending.y + t * D::kHidden + h));
      }
    }
  }
#pragma unroll
  for (int32_t it = 0; it < kIters; ++it) {
    const int32_t i = tid + it * kThreads;
    if (i < kRows * D::kRank) {
      float sum = 0.0F;
#pragma unroll
      for (int32_t q = 0; q < streams; ++q) {
        sum += dp[it][q];
      }
      const float down = bf(sum * dscale[it]);
      const float d = bf(down / static_cast<float>(streams));
      act[i] = bf(d / (1.0F + __expf(-d)));
    }
  }
  if (inject_part != nullptr && blockIdx.x == 0 && tid < kRows * streams) {
    const int32_t t = tid / streams;
    const int32_t q = tid % streams;
    inj[t * streams + q] = inject_weight<true>(inject_part + t * streams * streams, q, streams);
  }
  __syncthreads();

  float acc[kRows];
#pragma unroll
  for (int32_t t = 0; t < kRows; ++t) {
    acc[t] = 0.0F;
  }
#pragma unroll
  for (int32_t n = 0; n < D::kUpVectors; ++n) {
    const int32_t vv = quarter + 4 * n;
    const auto *cp = reinterpret_cast<const uint16_t *>(&wv[n]);
    float2 wf[8];
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      wf[i] = e4m3x2(cp[i]);
    }
#pragma unroll
    for (int32_t t = 0; t < kRows; ++t) {
      const float4 *a = reinterpret_cast<const float4 *>(&act[t * D::kRank + vv * 16]);
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        const float4 av = a[i];
        acc[t] = fmaf(wf[2 * i].x, av.x, acc[t]);
        acc[t] = fmaf(wf[2 * i].y, av.y, acc[t]);
        acc[t] = fmaf(wf[2 * i + 1].x, av.z, acc[t]);
        acc[t] = fmaf(wf[2 * i + 1].y, av.w, acc[t]);
      }
    }
  }
  const int32_t leader = lane & ~15;  // stream 0, quarter 0 of this lane's h
#pragma unroll
  for (int32_t t = 0; t < kRows; ++t) {
    float dot = acc[t];
    dot += __shfl_xor_sync(0xffffffffU, dot, 1);
    dot += __shfl_xor_sync(0xffffffffU, dot, 2);
    const float up = bf(dot * scale);
    const float m = bf(sigmoid(up));
    const float term = bf(m * nrm[t]);
    float sum = 0.0F;
#pragma unroll
    for (int32_t q = 0; q < streams; ++q) {
      sum += __shfl_sync(0xffffffffU, term, leader + 4 * q);
    }
    if (lane == leader) {
      x[t * D::kHidden + h] = __float2bfloat16(sum / static_cast<float>(streams));
    }
  }
  if constexpr (kPending) {
    if (quarter == 0) {
#pragma unroll
      for (int32_t t = 0; t < kRows; ++t) {
        const float injection = bf(py[t] * pending_inj[t]);
        residual[t * D::kWidth + o] = __float2bfloat16(res[t] + injection);
        if (acc_zero != nullptr && s == 0) {
          acc_zero[t * D::kHidden + h] = 0;
        }
      }
    }
  }
}


// hidden[r][s][h] = bf16(hidden + bf16(y[r][h] * inj[r][s])).
__global__ void hc_inject_kernel(const __nv_bfloat16 *__restrict__ y, const float *__restrict__ inj,
                                 __nv_bfloat16 *__restrict__ hidden, int32_t streams, int32_t width,
                                 std::int64_t count) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) {
    return;
  }
  const std::int64_t per_row = static_cast<std::int64_t>(streams) * width;
  const std::int64_t row = i / per_row;
  const int32_t s = static_cast<int32_t>((i % per_row) / width);
  const int32_t h = static_cast<int32_t>(i % width);
  const float injection = bf(__bfloat162float(y[row * width + h]) * inj[row * streams + s]);
  hidden[i] = __float2bfloat16(__bfloat162float(hidden[i]) + injection);
}

// The MoE combine and the inject after it in one launch (GitHub #823), where past one row they took
// two (ignis_moe_combine, then hc_inject_kernel): ignis_moe_combine's grid, one CTA a (row, 256
// columns), each its row's gate by combine_gate (combine_kernel's code, so its order) and its columns'
// y by combine_value, y stored and the accumulator zeroed as combine_kernel does, then every stream's
// residual + bf16(y * inj_s) as hc_inject_kernel computes it from the stored y. Every load the gate
// does not decide (the shared expert's value, the accumulator, the four streams, the injection
// weights) is issued before the gate's reduction: one memory round trip, not three launches' worth.
template <int kHidden>
__global__ void __launch_bounds__(kThreads)
    hc_combine_inject(long long *__restrict__ acc, const float *__restrict__ shared, const __nv_bfloat16 *__restrict__ x,
                      const __nv_bfloat16 *__restrict__ w_gate, __nv_bfloat16 *__restrict__ y,
                      const float *__restrict__ inj, __nv_bfloat16 *__restrict__ hidden) {
  __shared__ float partial[kThreads / 32];
  __shared__ float gate_slot;
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  const int32_t h = static_cast<int32_t>(blockIdx.y) * kThreads + static_cast<int32_t>(threadIdx.x);
  const std::int64_t row = static_cast<std::int64_t>(t) * kHidden;
  const float shared_v = __ldg(shared + row + h);
  const long long routed = acc[row + h];
  float residual[kDecodeStreams];
  float injection[kDecodeStreams];
#pragma unroll
  for (int32_t s = 0; s < kDecodeStreams; ++s) {
    residual[s] = __bfloat162float(hidden[(static_cast<std::int64_t>(t) * kDecodeStreams + s) * kHidden + h]);
    injection[s] = __ldg(inj + t * kDecodeStreams + s);
  }
  const float gate = ignis_moe::combine_gate<kHidden>(x + row, w_gate, partial, &gate_slot);
  const __nv_bfloat16 combined = ignis_moe::combine_value(gate, shared_v, routed);
  y[row + h] = combined;
  acc[row + h] = 0;
  const float yv = __bfloat162float(combined);
#pragma unroll
  for (int32_t s = 0; s < kDecodeStreams; ++s) {
    hidden[(static_cast<std::int64_t>(t) * kDecodeStreams + s) * kHidden + h] =
        __float2bfloat16(residual[s] + bf(yv * injection[s]));
  }
}

static_assert(kFlashNextHidden % kThreads == 0 && kQwen4Hidden % kThreads == 0,
              "hc_combine_inject's CTA takes 256 columns of a row");

// ---- a prompt wave's norm on one CTA a row (GitHub #958) ------------------------------------------
//
// hc_norm and hc_norm_inject run one CTA a (row, stream): each of a row's four CTAs loads the whole
// sublayer output y of the row, and the 8-bit route's norm writes each stream-row's normed values
// (16 KiB a token), which only its up product reads back. hc_row_norm runs one CTA a row and all its
// streams: y (or, after a MoE block, the combine's operands, which it combines itself as
// ignis_moe_combine would, zeroing the accumulator once read: the combined y is not written) is loaded
// once a row; on the 8-bit route (kCodes) it can also leave out the normed values and write each (row,
// stream)'s inverse RMS instead, from which the up product rebuilds them (hc_prompt8.h's Up::residual;
// fn_hc_set_row_norm_rebuild, off by default: #958's timed session found the rebuild cost the up
// product's epilogue more than the norm's stores it saved). Thread t holds
// elements t, t + 256, ... of every stream, so each stream's squares, amax, codes and inject partials are
// hc_norm's chains in hc_norm's order (norm_stream_of, quantize_stream, inject_partials): the same bits.
// Its shared memory is one stream's normed values, so the L1 keeps the weights every row reads (the
// norm's and block_inject's, 80 KiB at Qwen4-35B-A3B's hidden; Nsight Compute, #958: with the whole
// row's 16 KiB of normed values in shared memory the carveout took 100 KB of the SM's 128, the L1 hit
// 6-9% and the weights were two thirds of the kernel's L2 traffic).

struct RowNormArgs {
  __nv_bfloat16 *hidden = nullptr;        // [rows][4][hidden]: the residual, rewritten in place with a pending inject
  const __nv_bfloat16 *w = nullptr;       // [4][hidden]: the norm's weights
  const __nv_bfloat16 *inject = nullptr;  // block_inject [4][4 * hidden], or null (the final mixer)
  float *part = nullptr;                  // [rows][4][4]: the inject partials
  __nv_bfloat16 *normed = nullptr;        // kNormed: [rows][4][hidden]
  uint8_t *codes = nullptr;               // kCodes: [rows][4][hidden]
  float *code_scales = nullptr;           // kCodes: [rows][4]
  float *inv_rms = nullptr;               // kCodes: [rows][4]
  const __nv_bfloat16 *y = nullptr;       // kInject: [rows][hidden]
  const float *inj = nullptr;             // kInject, kCombine: [rows][4]
  long long *acc = nullptr;               // kCombine: [rows][hidden], zeroed once read
  const float *shared = nullptr;          // kCombine: [rows][hidden]
  const __nv_bfloat16 *x = nullptr;       // kCombine: [rows][hidden]: the MoE block's input
  const __nv_bfloat16 *w_gate = nullptr;  // kCombine: [hidden]
  float eps = 0.0F;
  int32_t rows = 0;                       // the wave's rows (hc_row_norm_loop; hc_row_norm takes a CTA a row)
};
static_assert(sizeof(RowNormArgs) == 14 * sizeof(void *) + sizeof(float) + sizeof(int32_t),
              "no padding in a launch argument (its floats rule out the unique-representation check): every byte of a captured node is the call's");

// Its 64-80 registers a thread hold three or four CTAs an SM; held to four (64), the 8-bit forms spilled
// (16-80 bytes a thread on sm_120a, #958's ptxas reports), so the compiler's count stands.
template <int32_t kHidden, int32_t kCodes, PendingKind kPending, bool kNormed>
__global__ void __launch_bounds__(kThreads) hc_row_norm(const RowNormArgs a) {
  constexpr int32_t kStreams = kDecodeStreams;
  constexpr int32_t kSpan = kHidden / kThreads;
  constexpr int32_t kVectors = kHidden / 8;  // a stream's 16-byte vectors
  constexpr bool kInt8 = kCodes == 2;
  static_assert(kSpan * kThreads == kHidden && kSpan <= kNormSpan, "a thread's elements of a stream are whole");
  static_assert(kThreads == ignis_moe::kCombineThreads, "the combine's gate is written for this CTA");
  // One stream's normed values at a time (4 KiB at Qwen4-35B-A3B's hidden): a CTA's shared memory stays
  // small enough for the SM's L1 to hold the weights every row reads (fn_hc_prepare's carveout).
  __shared__ __align__(16) __nv_bfloat16 row_normed[kHidden];
  __shared__ float partial[kStreams][kWarps];
  __shared__ float maxima[kStreams][kWarps];
  __shared__ int finite_warps[kStreams][kWarps];
  __shared__ float inject_partial[kStreams][kStreams][kWarps];
  __shared__ float gate_partial[kWarps];
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid / 32;
  const int32_t lane = tid % 32;
  const std::int64_t row = blockIdx.x;
  __nv_bfloat16 *residual = a.hidden + row * kStreams * kHidden;

  // 1. The row's loads, all issued before any reduction: its streams (through the L2 only: the up
  //    product reads them again), the pending operands, and with a combine its gate's dot product
  //    (combine_gate's chain, the warp butterfly, the warps in order).
  float v[kStreams][kSpan];
#pragma unroll
  for (int32_t s = 0; s < kStreams; ++s) {
#pragma unroll
    for (int32_t j = 0; j < kSpan; ++j) {
      v[s][j] = __bfloat162float(__ldcg(residual + s * kHidden + tid + j * kThreads));
    }
  }
  if constexpr (kPending != kNothing) {
    float injection[kStreams];
#pragma unroll
    for (int32_t s = 0; s < kStreams; ++s) {
      injection[s] = __ldg(a.inj + row * kStreams + s);
    }
    float y[kSpan];
    if constexpr (kPending == kInject) {
#pragma unroll
      for (int32_t j = 0; j < kSpan; ++j) {
        y[j] = __bfloat162float(__ldcg(a.y + row * kHidden + tid + j * kThreads));
      }
    } else {
      float shared_v[kSpan];
      long long routed[kSpan];
      float dot = 0.0F;
#pragma unroll
      for (int32_t j = 0; j < kSpan; ++j) {
        const std::int64_t i = row * kHidden + tid + j * kThreads;
        shared_v[j] = __ldcg(a.shared + i);
        routed[j] = __ldcg(a.acc + i);
        dot = fmaf(__bfloat162float(__ldcg(a.x + i)), __bfloat162float(__ldg(a.w_gate + tid + j * kThreads)), dot);
      }
      dot = ignis_moe::warp_sum(dot);
      if (lane == 0) {
        gate_partial[warp] = dot;
      }
      __syncthreads();
      float sum = 0.0f;
#pragma unroll
      for (int32_t w = 0; w < kWarps; ++w) {
        sum += gate_partial[w];
      }
      const float gate = 1.0f / (1.0f + expf(-sum));
#pragma unroll
      for (int32_t j = 0; j < kSpan; ++j) {
        // ignis_moe_combine's BF16 row; its accumulator zeroed for the next MoE op, as it does.
        y[j] = __bfloat162float(ignis_moe::combine_value(gate, shared_v[j], routed[j]));
        a.acc[row * kHidden + tid + j * kThreads] = 0;
      }
    }
    // hc_inject_kernel's bf16(hidden + bf16(y * inj_s)), stored back in place.
#pragma unroll
    for (int32_t s = 0; s < kStreams; ++s) {
#pragma unroll
      for (int32_t j = 0; j < kSpan; ++j) {
        v[s][j] = bf(v[s][j] + bf(y[j] * injection[s]));
        residual[s * kHidden + tid + j * kThreads] = __float2bfloat16(v[s][j]);
      }
    }
  }

  // 2. Each stream's squares in block_sum's order, one barrier for the four; its inverse RMS.
#pragma unroll
  for (int32_t s = 0; s < kStreams; ++s) {
    float squares = 0.0F;
#pragma unroll
    for (int32_t j = 0; j < kSpan; ++j) {
      squares = fmaf(v[s][j], v[s][j], squares);
    }
    squares = warp_sum(squares);
    if (lane == 0) {
      partial[s][warp] = squares;
    }
  }
  __syncthreads();
  float inv[kStreams];
#pragma unroll
  for (int32_t s = 0; s < kStreams; ++s) {
    float total = 0.0F;
#pragma unroll
    for (int32_t w = 0; w < kWarps; ++w) {
      total += partial[s][w];
    }
    inv[s] = rsqrtf(total / static_cast<float>(kHidden) + a.eps);
  }

  // 3. The normed values, norm_stream_of's bf16(v * inv * (1 + w)), kept in v (as fp32) and, on the
  //    16-bit route, written to `normed`.
#pragma unroll
  for (int32_t s = 0; s < kStreams; ++s) {
#pragma unroll
    for (int32_t j = 0; j < kSpan; ++j) {
      const int32_t i = s * kHidden + tid + j * kThreads;
      const __nv_bfloat16 n = __float2bfloat16(v[s][j] * inv[s] * (1.0F + __bfloat162float(__ldg(a.w + i))));
      if constexpr (kNormed) {
        a.normed[row * kStreams * kHidden + i] = n;
      }
      v[s][j] = __bfloat162float(n);
    }
  }

  // 4. The 8-bit route: each stream-row's codes and scale (quantize_stream's rule: the amax and the
  //    finiteness over the stream, its scale, each value's code), and its inverse RMS for the up product.
  if constexpr (kCodes != 0) {
#pragma unroll
    for (int32_t s = 0; s < kStreams; ++s) {
      float amax = 0.0F;
      bool finite = true;
#pragma unroll
      for (int32_t j = 0; j < kSpan; ++j) {
        amax = fmaxf(amax, fabsf(v[s][j]));
        finite = finite && hc_prompt8::finite_value(v[s][j]);
      }
      for (int32_t offset = 16; offset > 0; offset /= 2) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, offset));
      }
      finite = __all_sync(0xffffffffU, finite);
      if (lane == 0) {
        maxima[s][warp] = amax;
        finite_warps[s][warp] = finite ? 1 : 0;
      }
    }
    __syncthreads();
#pragma unroll
    for (int32_t s = 0; s < kStreams; ++s) {
      float row_max = 0.0F;
      bool finite = true;
#pragma unroll
      for (int32_t w = 0; w < kWarps; ++w) {
        row_max = fmaxf(row_max, maxima[s][w]);
        finite = finite && finite_warps[s][w] != 0;
      }
      const hc_prompt8::RowScale rs = hc_prompt8::row_scale<kInt8>(row_max, finite);
      uint8_t *codes = a.codes + row * kStreams * kHidden + s * kHidden;
#pragma unroll
      for (int32_t j = 0; j < kSpan; ++j) {
        codes[tid + j * kThreads] = hc_prompt8::code_of<kInt8>(v[s][j], rs.inverse);
      }
      if (tid == 0) {
        a.code_scales[row * kStreams + s] = rs.scale;
        a.inv_rms[row * kStreams + s] = inv[s];
      }
    }
  }

  // 5. The inject partials of every stream, inject_partials' chains and order, each stream's normed
  //    values through shared memory in turn (the chains read them as 16-byte vectors).
  if (a.inject != nullptr) {
    float dots[kStreams][kStreams] = {};
#pragma unroll
    for (int32_t s = 0; s < kStreams; ++s) {
      if (s > 0) {
        __syncthreads();  // every warp has read the stream before
      }
#pragma unroll
      for (int32_t j = 0; j < kSpan; ++j) {
        row_normed[tid + j * kThreads] = __float2bfloat16(v[s][j]);
      }
      __syncthreads();
#pragma unroll 2
      for (int32_t c = tid; c < kVectors; c += kThreads) {
        const uint4 nv = reinterpret_cast<const uint4 *>(row_normed)[c];
#pragma unroll
        for (int32_t j = 0; j < kStreams; ++j) {
          const auto *wr = reinterpret_cast<const uint4 *>(a.inject + static_cast<std::int64_t>(j) * kStreams * kHidden +
                                                           s * kHidden);
          dots[s][j] = dot8(__ldg(wr + c), nv, dots[s][j]);
        }
      }
    }
#pragma unroll
    for (int32_t s = 0; s < kStreams; ++s) {
#pragma unroll
      for (int32_t j = 0; j < kStreams; ++j) {
        const float d = warp_sum(dots[s][j]);
        if (lane == 0) {
          inject_partial[s][j][warp] = d;
        }
      }
    }
    __syncthreads();
    if (tid < kStreams * kStreams) {
      const int32_t s = tid / kStreams;
      const int32_t j = tid % kStreams;
      float total = 0.0F;
      for (int32_t k = 0; k < kWarps; ++k) {
        total += inject_partial[s][j][k];
      }
      a.part[(row * kStreams + s) * kStreams + j] = total;
    }
  }
}

using RowNormKernel = void (*)(RowNormArgs);

// The hc_row_norm form of a wave: the 8-bit route's (kCodes 1 FP8, 2 INT8) at Qwen4-35B-A3B's hidden,
// any pending kind, with or without the normed rows (`normed`: fn_hc_set_row_norm_rebuild off); the 16-bit
// route's (the normed rows written) at either model's hidden, nothing or an inject pending. Null where
// none is compiled.
template <int32_t kHidden, int32_t kCodes, bool kNormed> RowNormKernel row_norm_kernel_of(PendingKind kind) {
  return kind == kNothing ? hc_row_norm<kHidden, kCodes, kNothing, kNormed>
         : kind == kInject ? hc_row_norm<kHidden, kCodes, kInject, kNormed>
                           : hc_row_norm<kHidden, kCodes, kCombine, kNormed>;
}

template <int32_t kHidden> RowNormKernel row_norm_kernel_at(int32_t codes, PendingKind kind, bool normed) {
  if (codes == 0) {
    if (kind == kNothing) return hc_row_norm<kHidden, 0, kNothing, true>;
    if (kind == kInject) return hc_row_norm<kHidden, 0, kInject, true>;
    return nullptr;
  }
  if constexpr (kHidden == kQwen4Hidden) {
    if (codes == 1) return normed ? row_norm_kernel_of<kHidden, 1, true>(kind) : row_norm_kernel_of<kHidden, 1, false>(kind);
    return normed ? row_norm_kernel_of<kHidden, 2, true>(kind) : row_norm_kernel_of<kHidden, 2, false>(kind);
  }
  return nullptr;
}

RowNormKernel row_norm_kernel(int32_t hidden, int32_t codes, PendingKind kind, bool normed) {
  if (hidden == kQwen4Hidden) return row_norm_kernel_at<kQwen4Hidden>(codes, kind, normed);
  if (hidden == kFlashNextHidden) return row_norm_kernel_at<kFlashNextHidden>(codes, kind, normed);
  return nullptr;
}

// ---- a prompt wave's norm in a loop over rows (GitHub #958, round 2) ------------------------------
//
// hc_row_norm's CTA loads its row, then reduces it: while it reduces, its SM has no load of it in flight,
// and a wave's CTAs start together (#958's capture C: long scoreboard 5.3-6.3 a issue, DRAM 28-42% active
// at three or four CTAs an SM); and its elements t, t + 256, ... make every global access 1 or 2 bytes a
// thread. hc_row_norm_loop keeps its arithmetic, chain for chain, and moves the bytes otherwise:
// - a CTA of kLoopGroups groups of kThreads threads, as many CTAs as the SMs hold at once (launch_plan.h's
//   hc_row_loop_plan), each group walking the wave's rows gridDim.x * kLoopGroups apart, a row's loads at
//   its top, or with nothing pending its residual copied by cp.async into the group's row copy while it
//   finishes the row before (kAhead, LoopAhead below: the plan's choice, by #958's timed session);
// - thread t of a group holds the 16-byte vector t of each stream (elements 8t .. 8t + 7), loaded and
//   stored 16 bytes at a time (its codes 8), with block_inject in shared memory for every row the CTA
//   reduces;
// - the reductions are hc_row_norm's: the inject partials over thread t's vector t, as there; the squares
//   and the combine's gate over thread t's elements t, t + 256, ..., read back from a copy of the row in
//   shared memory; the amax and the finiteness, which no order changes, over a thread's own; the warp
//   butterflies of a stream's four values at once (butterfly4: warp_sum's pairs, fewer shuffles).
// At Qwen4-35B-A3B's hidden, where a stream's vectors are a group's threads, with the normed rows written
// (the rebuild, fn_hc_set_row_norm_rebuild, keeps hc_row_norm); Flash-Next keeps hc_row_norm.

constexpr int32_t kLoopGroups = launch_plan::kHcRowLoopGroups;
constexpr int32_t kLoopThreads = kLoopGroups * kThreads;
constexpr int32_t kLoopHidden = kQwen4Hidden;
constexpr int32_t kLoopSpan = kLoopHidden / kThreads;  // a chain's elements
constexpr int32_t kLoopVectors = kLoopHidden / 8;      // a stream's 16-byte vectors
constexpr int32_t kLoopWeightVectors = kDecodeStreams * kDecodeStreams * kLoopVectors;  // block_inject, 64 KiB
constexpr int32_t kLoopRowVectors = kDecodeStreams * kLoopVectors;                       // a row's copy, 16 KiB
constexpr std::size_t kLoopSmemBytes =
    static_cast<std::size_t>(kLoopWeightVectors + kLoopGroups * kLoopRowVectors) * sizeof(uint4);
static_assert(kLoopVectors == kThreads && kLoopSpan * kThreads == kLoopHidden, "thread t holds vector t of a stream");
static_assert(kThreads == ignis_moe::kCombineThreads, "the combine's gate is written for a group");

// A group's reductions' partials (hc_row_norm's shared arrays).
struct LoopReduce {
  float partial[kDecodeStreams][kWarps];
  float maxima[kDecodeStreams][kWarps];
  int finite_warps[kDecodeStreams][kWarps];
  float inject_partial[kDecodeStreams][kDecodeStreams][kWarps];
  float gate_partial[kWarps];
};

// What thread t loads of a row: the residual's vector t of each stream, the pending inject's weights, y's
// and x's vector t, and the combine's accumulator and shared expert at elements 512k + 2t and 512k + 2t + 1
// (k = 0..3: each load a warp's 32 adjacent 16- or 8-byte pieces; #958's capture R2: with a thread's own 8
// elements, 64 and 32 bytes apart from lane to lane, the combine form stalled on lg throttle 7 an issue).
// A kind's own fields; the others are never loaded.
struct LoopRow {
  uint4 r[kDecodeStreams];
  float4 inj;
  uint4 y;
  longlong2 acc[4];
  float2 shared[4];
  uint4 x;
};

template <PendingKind kPending, bool kResidual = true>
__device__ __forceinline__ void loop_load(LoopRow &l, const RowNormArgs &a, std::int64_t row, int32_t t) {
  if constexpr (kResidual) {
    const auto *residual = reinterpret_cast<const uint4 *>(a.hidden + row * kDecodeStreams * kLoopHidden);
#pragma unroll
    for (int32_t s = 0; s < kDecodeStreams; ++s) {
      l.r[s] = __ldcg(residual + s * kLoopVectors + t);
    }
  }
  if constexpr (kPending != kNothing) {
    l.inj = __ldcg(reinterpret_cast<const float4 *>(a.inj) + row);
  }
  if constexpr (kPending == kInject) {
    l.y = __ldcg(reinterpret_cast<const uint4 *>(a.y + row * kLoopHidden) + t);
  }
  if constexpr (kPending == kCombine) {
    const std::int64_t at = row * kLoopHidden;
#pragma unroll
    for (int32_t k = 0; k < 4; ++k) {
      l.acc[k] = __ldcg(reinterpret_cast<const longlong2 *>(a.acc + at) + k * kThreads + t);
      l.shared[k] = __ldcg(reinterpret_cast<const float2 *>(a.shared + at) + k * kThreads + t);
    }
    l.x = __ldcg(reinterpret_cast<const uint4 *>(a.x + row * kLoopHidden) + t);
  }
}

// The warp butterfly of four values at once, scattered: warp_sum's pairing (xor 16, 8, 4, 2, 1), each step
// `op(own, partner)`, a lane keeping half its values at the first step and one of two at the second, so lane
// L ends with value 2 (L >> 4 & 1) + (L >> 3 & 1)'s total, the bits warp_sum gives every lane for it (a sum's
// operands meet in the same pairs; only their sides swap, and a sum does not see sides). Six shuffles where
// four warp_sums take twenty.
struct Plus {
  __device__ float operator()(float x, float y) const { return x + y; }
};
struct Max {
  __device__ float operator()(float x, float y) const { return fmaxf(x, y); }
};

template <class Op>
__device__ __forceinline__ float butterfly4(float a0, float a1, float a2, float a3, int32_t lane, Op op) {
  const bool high = (lane & 16) != 0;
  const float k0 = op(high ? a2 : a0, __shfl_xor_sync(0xffffffffU, high ? a0 : a2, 16));
  const float k1 = op(high ? a3 : a1, __shfl_xor_sync(0xffffffffU, high ? a1 : a3, 16));
  const bool odd = (lane & 8) != 0;
  float m = op(odd ? k1 : k0, __shfl_xor_sync(0xffffffffU, odd ? k0 : k1, 8));
#pragma unroll
  for (int32_t offset = 4; offset > 0; offset /= 2) {
    m = op(m, __shfl_xor_sync(0xffffffffU, m, offset));
  }
  return m;
}

// The value butterfly4 leaves lane `lane` with.
__device__ __forceinline__ int32_t butterfly4_value(int32_t lane) { return 2 * (lane >> 4 & 1) + (lane >> 3 & 1); }

// A 16-byte vector's 8 BF16 values as fp32, and 8 fp32 values rounded to BF16 (as __float2bfloat16 does).
__device__ __forceinline__ void unpack8(const uint4 &v, float (&out)[8]) {
  const auto *h = reinterpret_cast<const __nv_bfloat162 *>(&v);
#pragma unroll
  for (int32_t k = 0; k < 4; ++k) {
    const float2 f = __bfloat1622float2(h[k]);
    out[2 * k] = f.x;
    out[2 * k + 1] = f.y;
  }
}

__device__ __forceinline__ uint4 pack8(const float (&in)[8]) {
  uint4 v;
  auto *h = reinterpret_cast<__nv_bfloat162 *>(&v);
#pragma unroll
  for (int32_t k = 0; k < 4; ++k) {
    h[k] = __floats2bfloat162_rn(in[2 * k], in[2 * k + 1]);
  }
  return v;
}

// A group's barrier (named barrier 1 + group, its kThreads threads); barrier 0 is __syncthreads.
__device__ __forceinline__ void group_sync(int32_t group) {
  asm volatile("bar.sync %0, %1;" ::"r"(group + 1), "n"(kThreads) : "memory");
}

// 16 bytes from global memory into shared memory by cp.async (through the L2 only), its group committed, and
// the wait for every group the thread committed: what it copied is then its to read.
__device__ __forceinline__ void copy_async16(void *shared, const void *global) {
  const auto address = static_cast<uint32_t>(__cvta_generic_to_shared(shared));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(address), "l"(global) : "memory");
}
__device__ __forceinline__ void copy_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void copy_async_wait() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

// Thread t's slots of a row's residual (its vector t of each stream) into its slots of the row copy.
__device__ __forceinline__ void loop_copy_residual(uint4 *copy_v, const RowNormArgs &a, std::int64_t row, int32_t t) {
  const auto *residual = reinterpret_cast<const uint4 *>(a.hidden + row * kDecodeStreams * kLoopHidden);
#pragma unroll
  for (int32_t s = 0; s < kDecodeStreams; ++s) {
    copy_async16(copy_v + s * kLoopVectors + t, residual + s * kLoopVectors + t);
  }
  copy_async_commit();
}

// How a group's next row comes in (hc_row_norm_loop's kAhead): kLoadAtRow, its loads at the row's top;
// kAheadRegisters, into registers before this row's reductions;
// kAheadCopy, its residual into the row copy by cp.async once this row's squares have read the copy, its
// other operands into registers then.
enum LoopAhead : int32_t { kLoadAtRow = 0, kAheadRegisters = 1, kAheadCopy = 2 };

template <int32_t kCodes, PendingKind kPending, int32_t kAhead>
__global__ void __launch_bounds__(kLoopThreads, 1) hc_row_norm_loop(const RowNormArgs a) {
  // GitHub #958, round 3: the 8-bit down launch after it may start (its programmatic dependent): it waits
  // for this launch before reading anything it writes, and takes an SM only as this launch's CTAs leave.
  ignis::pdl::launch_dependents();
  constexpr int32_t kStreams = kDecodeStreams;
  constexpr bool kInt8 = kCodes == 2;
  extern __shared__ uint4 loop_smem[];
  __shared__ LoopReduce reduce[kLoopGroups];
  const int32_t group = static_cast<int32_t>(threadIdx.x) / kThreads;
  const int32_t t = static_cast<int32_t>(threadIdx.x) % kThreads;
  const int32_t warp = t / 32;
  const int32_t lane = t % 32;
  LoopReduce &red = reduce[group];
  const uint4 *weights = loop_smem;
  uint4 *copy_v = loop_smem + kLoopWeightVectors + group * kLoopRowVectors;
  const auto *copy = reinterpret_cast<const __nv_bfloat16 *>(copy_v);
  const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * kLoopGroups;
  std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * kLoopGroups + group;

  // With a row ahead, the first row's loads before the CTA's weights (at the loop's top, the combine form
  // spilled 42-58 bytes a thread with them here: #958's ptxas reports).
  LoopRow cur;
  if (row < a.rows) {
    if constexpr (kAhead == kAheadCopy) {
      loop_copy_residual(copy_v, a, row, t);
      loop_load<kPending, false>(cur, a, row, t);
    } else if constexpr (kAhead == kAheadRegisters) {
      loop_load<kPending>(cur, a, row, t);
    }
  }
  // The CTA's weights for every row it reduces: block_inject into shared memory by cp.async, every thread's
  // vectors in flight at once (#958's capture R3: loaded and stored one at a time, 18-24% of the stall
  // samples waited on them); the norm's (each thread its vector t of each stream) and the gate's (its elements
  // t, t + 256, ..., BF16 pairs) in registers. With kAheadRegisters the norm's come from the L1 at each row
  // instead: in registers they spilled those forms (#958's ptxas reports).
  if (a.inject != nullptr) {
    const auto *inject = reinterpret_cast<const uint4 *>(a.inject);
#pragma unroll
    for (int32_t i = 0; i < kLoopWeightVectors / kLoopThreads; ++i) {
      const int32_t at = i * kLoopThreads + static_cast<int32_t>(threadIdx.x);
      copy_async16(loop_smem + at, inject + at);
    }
    copy_async_commit();
  }
  const auto *norm_v = reinterpret_cast<const uint4 *>(a.w);
  uint4 norm_w[kStreams];
  if constexpr (kAhead != kAheadRegisters) {
#pragma unroll
    for (int32_t s = 0; s < kStreams; ++s) {
      norm_w[s] = __ldg(norm_v + s * kLoopVectors + t);
    }
  }
  __nv_bfloat162 gate_w[kLoopSpan / 2];
  if constexpr (kPending == kCombine) {
#pragma unroll
    for (int32_t j = 0; j < kLoopSpan; j += 2) {
      gate_w[j / 2] = __halves2bfloat162(__ldg(a.w_gate + t + j * kThreads), __ldg(a.w_gate + t + (j + 1) * kThreads));
    }
  }
  copy_async_wait();
  __syncthreads();

  for (; row < a.rows; row += stride) {
    const std::int64_t next = row + stride;
    LoopRow ahead;
    if constexpr (kAhead == kLoadAtRow) {
      loop_load<kPending>(cur, a, row, t);
    } else if constexpr (kAhead == kAheadRegisters && kPending != kCombine) {
      if (next < a.rows) {
        loop_load<kPending>(ahead, a, next, t);
      }
    } else if constexpr (kAhead == kAheadCopy) {
      // The row's residual, which this thread copied into its own slots: no barrier.
      copy_async_wait();
#pragma unroll
      for (int32_t s = 0; s < kStreams; ++s) {
        cur.r[s] = copy_v[s * kLoopVectors + t];
      }
    }
    __nv_bfloat16 *residual = a.hidden + row * kStreams * kLoopHidden;

    // 1. The pending inject, after a MoE block its combine first: hc_row_norm's values, element for
    //    element; the residual stored back in place.
    if constexpr (kPending != kNothing) {
      float y[8];
      if constexpr (kPending == kInject) {
        unpack8(cur.y, y);
      } else {
        // combine_gate's chains over x's elements t, t + 256, ..., read back from the copy.
        copy_v[t] = cur.x;
        group_sync(group);
        float dot = 0.0F;
#pragma unroll
        for (int32_t j = 0; j < kLoopSpan; j += 2) {
          const float2 wg = __bfloat1622float2(gate_w[j / 2]);
          dot = fmaf(__bfloat162float(copy[t + j * kThreads]), wg.x, dot);
          dot = fmaf(__bfloat162float(copy[t + (j + 1) * kThreads]), wg.y, dot);
        }
        dot = ignis_moe::warp_sum(dot);
        if (lane == 0) {
          red.gate_partial[warp] = dot;
        }
        group_sync(group);
        float sum = 0.0f;
#pragma unroll
        for (int32_t w = 0; w < kWarps; ++w) {
          sum += red.gate_partial[w];
        }
        const float gate = 1.0f / (1.0f + expf(-sum));
        // ignis_moe_combine's BF16 values of elements 512k + 2t and + 1, back into the copy (x's reads are behind
        // the barrier above), so thread t takes y's vector t from it; the accumulator zeroed for the next MoE
        // op, as it does.
        auto *copy_pairs = reinterpret_cast<__nv_bfloat162 *>(copy_v);
        auto *acc = reinterpret_cast<longlong2 *>(a.acc + row * kLoopHidden);
#pragma unroll
        for (int32_t k = 0; k < 4; ++k) {
          copy_pairs[k * kThreads + t] = __halves2bfloat162(ignis_moe::combine_value(gate, cur.shared[k].x, cur.acc[k].x),
                                                            ignis_moe::combine_value(gate, cur.shared[k].y, cur.acc[k].y));
          acc[k * kThreads + t] = make_longlong2(0, 0);
        }
        group_sync(group);
        unpack8(copy_v[t], y);
        if constexpr (kAhead == kAheadRegisters) {
          if (next < a.rows) {
            loop_load<kPending>(ahead, a, next, t);
          }
        }
      }
      const float injection[kStreams] = {cur.inj.x, cur.inj.y, cur.inj.z, cur.inj.w};
#pragma unroll
      for (int32_t s = 0; s < kStreams; ++s) {
        float v[8];
        unpack8(cur.r[s], v);
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
          v[k] += bf(y[k] * injection[s]);  // hc_inject_kernel's bf16(hidden + bf16(y * inj_s))
        }
        cur.r[s] = pack8(v);
        reinterpret_cast<uint4 *>(residual)[s * kLoopVectors + t] = cur.r[s];
      }
    }

    // 2. Each stream's squares in hc_row_norm's chains (thread t's elements t, t + 256, ... from the copy:
    //    16-byte stores, 2-byte loads with no bank conflict), one barrier for the four; its inverse RMS.
    //    The combine's gate read the copy before its second barrier; with kAheadCopy and nothing pending the
    //    copy holds the row already.
    if constexpr (kAhead != kAheadCopy || kPending != kNothing) {
#pragma unroll
      for (int32_t s = 0; s < kStreams; ++s) {
        copy_v[s * kLoopVectors + t] = cur.r[s];
      }
    }
    group_sync(group);
    float squares[kStreams];
#pragma unroll
    for (int32_t s = 0; s < kStreams; ++s) {
      squares[s] = 0.0F;
#pragma unroll
      for (int32_t j = 0; j < kLoopSpan; ++j) {
        const float e = __bfloat162float(copy[s * kLoopHidden + t + j * kThreads]);
        squares[s] = fmaf(e, e, squares[s]);
      }
    }
    const float stream_squares = butterfly4(squares[0], squares[1], squares[2], squares[3], lane, Plus{});
    if ((lane & 7) == 0) {
      red.partial[butterfly4_value(lane)][warp] = stream_squares;
    }
    group_sync(group);
    // Every thread has read the copy: the next row's residual comes into it while this one finishes.
    if constexpr (kAhead == kAheadCopy) {
      if (next < a.rows) {
        loop_copy_residual(copy_v, a, next, t);
        loop_load<kPending, false>(ahead, a, next, t);
      }
    }
    float inv[kStreams];
#pragma unroll
    for (int32_t s = 0; s < kStreams; ++s) {
      float total = 0.0F;
#pragma unroll
      for (int32_t w = 0; w < kWarps; ++w) {
        total += red.partial[s][w];
      }
      inv[s] = rsqrtf(total / static_cast<float>(kLoopHidden) + a.eps);
    }

    // 3. The normed values, hc_row_norm's bf16(v * inv * (1 + w)), written for the product that reads them.
    uint4 normed[kStreams];
#pragma unroll
    for (int32_t s = 0; s < kStreams; ++s) {
      float v[8], w[8];
      unpack8(cur.r[s], v);
      if constexpr (kAhead == kAheadRegisters) {
        unpack8(__ldg(norm_v + s * kLoopVectors + t), w);
      } else {
        unpack8(norm_w[s], w);
      }
#pragma unroll
      for (int32_t k = 0; k < 8; ++k) {
        v[k] = v[k] * inv[s] * (1.0F + w[k]);
      }
      normed[s] = pack8(v);
      reinterpret_cast<uint4 *>(a.normed + (row * kStreams + s) * kLoopHidden)[t] = normed[s];
    }

    // 4. The 8-bit route: each stream-row's codes and scale (quantize_stream's rule), and its inverse RMS.
    if constexpr (kCodes != 0) {
      float amax[kStreams];
#pragma unroll
      for (int32_t s = 0; s < kStreams; ++s) {
        float n[8];
        unpack8(normed[s], n);
        amax[s] = 0.0F;
        bool finite = true;
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
          amax[s] = fmaxf(amax[s], fabsf(n[k]));
          finite = finite && hc_prompt8::finite_value(n[k]);
        }
        finite = __all_sync(0xffffffffU, finite);
        if (lane == 0) {
          red.finite_warps[s][warp] = finite ? 1 : 0;
        }
      }
      const float stream_max = butterfly4(amax[0], amax[1], amax[2], amax[3], lane, Max{});
      if ((lane & 7) == 0) {
        red.maxima[butterfly4_value(lane)][warp] = stream_max;
      }
      group_sync(group);
#pragma unroll
      for (int32_t s = 0; s < kStreams; ++s) {
        float row_max = 0.0F;
        bool finite = true;
#pragma unroll
        for (int32_t w = 0; w < kWarps; ++w) {
          row_max = fmaxf(row_max, red.maxima[s][w]);
          finite = finite && red.finite_warps[s][w] != 0;
        }
        const hc_prompt8::RowScale rs = hc_prompt8::row_scale<kInt8>(row_max, finite);
        float n[8];
        unpack8(normed[s], n);
        uint32_t word[2] = {0U, 0U};
#pragma unroll
        for (int32_t k = 0; k < 8; ++k) {
          word[k / 4] |= static_cast<uint32_t>(hc_prompt8::code_of<kInt8>(n[k], rs.inverse)) << (8 * (k % 4));
        }
        reinterpret_cast<uint2 *>(a.codes + (row * kStreams + s) * kLoopHidden)[t] = make_uint2(word[0], word[1]);
        if (t == 0) {
          a.code_scales[row * kStreams + s] = rs.scale;
          a.inv_rms[row * kStreams + s] = inv[s];
        }
      }
    }

    // 5. The inject partials of every stream: inject_partials' chains (thread t's vector t) and order, the
    //    weights from shared memory.
    if (a.inject != nullptr) {
      // A stream at a time: its four outputs' chains, then their butterflies, scattered (fewer values live
      // beside a row loaded ahead).
#pragma unroll
      for (int32_t s = 0; s < kStreams; ++s) {
        float dots[kStreams];
#pragma unroll
        for (int32_t j = 0; j < kStreams; ++j) {
          const uint4 wv = weights[(j * kStreams + s) * kLoopVectors + t];
          dots[j] = dot8(wv, normed[s], 0.0F);
        }
        const float d = butterfly4(dots[0], dots[1], dots[2], dots[3], lane, Plus{});
        if ((lane & 7) == 0) {
          red.inject_partial[s][butterfly4_value(lane)][warp] = d;
        }
      }
      group_sync(group);
      if (t < kStreams * kStreams) {
        const int32_t s = t / kStreams;
        const int32_t j = t % kStreams;
        float total = 0.0F;
        for (int32_t k = 0; k < kWarps; ++k) {
          total += red.inject_partial[s][j][k];
        }
        a.part[(row * kStreams + s) * kStreams + j] = total;
      }
    }
    if constexpr (kAhead != kLoadAtRow) {
      cur = ahead;
    }
  }
}

using RowLoopKernel = void (*)(RowNormArgs);

template <int32_t kCodes, PendingKind kPending> RowLoopKernel row_loop_of(int32_t ahead) {
  return ahead == kAheadCopy        ? hc_row_norm_loop<kCodes, kPending, kAheadCopy>
         : ahead == kAheadRegisters ? hc_row_norm_loop<kCodes, kPending, kAheadRegisters>
                                    : hc_row_norm_loop<kCodes, kPending, kLoadAtRow>;
}

// The loop's form of a wave: the 8-bit route's (kCodes 1 FP8, 2 INT8), any pending kind; the 16-bit
// route's, nothing or an inject pending; `ahead` a LoopAhead. Null where none is compiled.
RowLoopKernel row_loop_kernel(int32_t codes, PendingKind kind, int32_t ahead) {
  if (codes == 0) {
    return kind == kNothing  ? row_loop_of<0, kNothing>(ahead)
           : kind == kInject ? row_loop_of<0, kInject>(ahead)
                             : nullptr;
  }
  if (codes == 1) {
    return kind == kNothing ? row_loop_of<1, kNothing>(ahead)
           : kind == kInject ? row_loop_of<1, kInject>(ahead)
                             : row_loop_of<1, kCombine>(ahead);
  }
  if (codes == 2) {
    return kind == kNothing ? row_loop_of<2, kNothing>(ahead)
           : kind == kInject ? row_loop_of<2, kInject>(ahead)
                             : row_loop_of<2, kCombine>(ahead);
  }
  return nullptr;
}

std::size_t aligned(std::size_t bytes) {
  return (bytes + 255) / 256 * 256;
}

bool aligned16(const void *p) {
  return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0;
}

bool launched(const char *what) {
  if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
    fn_set_error(std::string(what) + ": launch failed: " + cudaGetErrorString(err));
    return false;
  }
  return true;
}

// The decode route takes `rows` rows of this geometry and these weights.
bool decode_route(const Geometry &g, const HcWeights &w, int32_t rows) {
  const auto vectors = [](const Linear &l) {
    return l.format == WeightFormat::Fp8RowScale ? 16 : 8;  // elements per 16-byte load
  };
  return rows <= kDecodeRows && g.streams == kDecodeStreams && g.hidden % 16 == 0 &&
         g.hc_rank <= kMaxDecodeRank && g.hidden % vectors(w.mix_down) == 0 &&
         g.hc_rank % vectors(w.mix_up) == 0 && g.hc_rank % 4 == 0 && aligned16(w.mix_down.data) &&
         aligned16(w.mix_up.data);
}

// The overlap route takes the decode route's `rows` rows at a geometry it is written for (Flash-Next's
// or Qwen4-35B-A3B's hidden and rank) with FP8 projections, the norm folded into the down launch
// (fusion.h's HcNorm). Any other mix keeps the decode or the prefill route.
bool overlap_route(const Geometry &g, const HcWeights &w, int32_t rows) {
  const bool geometry = (g.hidden == FlashNextOverlap::kHidden && g.hc_rank == FlashNextOverlap::kRank) ||
                        (g.hidden == Qwen4Overlap::kHidden && g.hc_rank == Qwen4Overlap::kRank);
  return decode_route(g, w, rows) && geometry && w.mix_down.format == WeightFormat::Fp8RowScale &&
         w.mix_up.format == WeightFormat::Fp8RowScale && decode_fused();
}

static_assert(kDecodeRows * FlashNextOverlap::kHidden * sizeof(__nv_bfloat16) +
                      (kDecodeRows * kWarps * (2 + kDecodeStreams) + kDecodeRows) * sizeof(float) <=
                  48 * 1024,
              "the overlap route's rows outgrow the default dynamic shared memory");

// GitHub #986: a verify call (launch_rows) of up to 64 rows, from the load's (GitHub #987,
// Geometry::verify_launch_from: 9 unless it names fewer), takes the verify route (hc_verify.h) where the load's
// dense matrices take theirs in one launch (HcWeights::verify_launch; a six-bit load's run in launches, so its
// mixes keep the decode route's and every row its one-row bits), at the route's geometry with FP8 projections,
// on a card that runs it.
bool verify_route(const Geometry &g, const HcWeights &w, int32_t rows, int32_t launch_rows) {
  return w.verify_launch && launch_rows > 0 && rows >= g.verify_launch_from && rows <= hc_verify::kMaxRows &&
         g.streams == hc_verify::kStreams && g.hidden == hc_verify::kHidden && g.hc_rank == hc_verify::kRank &&
         w.mix_down.format == WeightFormat::Fp8RowScale && w.mix_up.format == WeightFormat::Fp8RowScale &&
         aligned16(w.mix_down.data) && aligned16(w.mix_up.data) && hc_verify::here();
}

// Whether the overlap route's up launch is a programmatic dependent where the device has them, up to
// the geometry's kDependentRows; off, a plain launch at every width, as on a card below compute
// capability 9.0 (fn_hc_set_overlap_dependent).
std::atomic<bool> g_overlap_dependent{true};

// GitHub #879: whether a mix of kPrefillFusedRows rows or more folds a pending inject into its waves' norms
// and runs its products on hc_prefill.h's kernels where it may (fn_hc_set_prefill_fused).
std::atomic<bool> g_prefill_fused{true};

// The rows from which a call takes the prefill route's fusions (folds_inject_in_prefill) and a wave
// its products on hc_prefill.h's kernels (prefill_products): past every verify round's (8 lanes of 8
// rows, 4 of 16), whose graphs keep the route of before, launch for launch.
constexpr int32_t kPrefillFusedRows = 65;

// GitHub #958: whether a prompt wave's norm runs on one CTA a row (hc_row_norm, fn_hc_set_row_norm), and
// whether on the 8-bit route it leaves the normed rows to the up product to rebuild
// (fn_hc_set_row_norm_rebuild, off: see fn_hc_set_row_norm_rebuild in hc.h).
std::atomic<bool> g_row_norm{true};
std::atomic<bool> g_row_norm_rebuild{false};

// GitHub #958, round 2: whether such a wave's norm runs in a loop over rows (hc_row_norm_loop,
// fn_hc_set_row_norm_loop), and the tests' overrides of its plan (0 CTAs, -1 rows ahead: the plan's).
std::atomic<bool> g_row_loop{true};
std::atomic<int32_t> g_row_loop_ctas{0};
std::atomic<int32_t> g_row_loop_ahead{-1};

// GitHub #958, round 3: fn_hc_set_wave_plan's overrides: a prompt call's wave rows (0: the plan's), and
// whether an 8-bit wave's down launch is the norm launch's programmatic dependent.
std::atomic<int32_t> g_wave_rows{0};
std::atomic<bool> g_down_dependent{true};

// Per device and loop form (loop_form): its CTAs an SM as the runtime reported them at fn_hc_prepare;
// 0 before it, or where the form's shared memory does not fit the card.
constexpr int kLoopDevices = 64;
constexpr int kLoopForms = 3 * 3 * 3;
std::atomic<int32_t> g_loop_ctas_per_sm[kLoopDevices][kLoopForms];

int loop_form(int32_t codes, PendingKind kind, int32_t ahead) {
  return (codes * 3 + static_cast<int>(kind)) * 3 + ahead;
}

struct RowLoopLaunch {
  RowLoopKernel kernel = nullptr;
  uint32_t ctas = 0;
};

// The loop's launch of a wave whose norm runs on one CTA a row, `a` its arguments: at Qwen4-35B-A3B's
// hidden with the normed rows written, every operand 16-byte aligned (the codes 8), on a device
// fn_hc_prepare made ready, by launch_plan.h's plan for the card and the form's occupancy (or the tests'
// overrides). No kernel: hc_row_norm runs it, the same bits.
RowLoopLaunch row_loop_launch(const Geometry &g, int32_t codes, PendingKind kind, bool rebuild, const RowNormArgs &a) {
  RowLoopLaunch l;
  if (!g_row_loop.load(std::memory_order_relaxed) || g.hidden != kLoopHidden || g.streams != kDecodeStreams ||
      rebuild || a.normed == nullptr) {
    return l;
  }
  const bool operands = aligned16(a.hidden) && aligned16(a.w) && aligned16(a.normed) &&
                        (a.inject == nullptr || aligned16(a.inject)) &&
                        (codes == 0 || (reinterpret_cast<std::uintptr_t>(a.codes) & 7U) == 0) &&
                        (kind == kNothing || aligned16(a.inj)) && (kind != kInject || aligned16(a.y)) &&
                        (kind != kCombine || (aligned16(a.acc) && aligned16(a.shared) && aligned16(a.x)));
  int device = 0;
  if (!operands || cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kLoopDevices) {
    (void)cudaGetLastError();
    return l;
  }
  launch_plan::DeviceRecord card;
  if (launch_plan::device_record(device, &card) != nullptr) {
    return l;
  }
  int32_t per_sm = g_loop_ctas_per_sm[device][loop_form(codes, kind, kLoadAtRow)].load();
  for (const int32_t ahead : {kAheadRegisters, kAheadCopy}) {
    per_sm = std::min(per_sm, g_loop_ctas_per_sm[device][loop_form(codes, kind, ahead)].load());
  }
  launch_plan::HcRowLoopPlan plan = launch_plan::hc_row_loop_plan(card, per_sm, a.rows, kind != kNothing, hc_prompt8::beside_copies());
  if (plan.ctas == 0) {
    return l;
  }
  if (const int32_t ctas = g_row_loop_ctas.load(std::memory_order_relaxed); ctas > 0) {
    plan.ctas = static_cast<uint32_t>(ctas);
  }
  if (const int32_t ahead = g_row_loop_ahead.load(std::memory_order_relaxed); ahead >= 0) {
    plan.ahead = std::min(ahead, static_cast<int32_t>(kAheadCopy));
  }
  l.kernel = row_loop_kernel(codes, kind, plan.ahead);
  l.ctas = plan.ctas;
  return l;
}

// GitHub #958: a wave whose norm runs on hc_row_norm, at four streams of a hidden it is compiled for,
// while fn_hc_set_row_norm is on: every wave of an 8-bit call (`eight`) at Qwen4-35B-A3B's hidden
// (unless the frozen 8-bit kernels run, whose up product reads the normed rows of #943's norm:
// hc_prompt8::reference_on(), the norm then as #943 ran it); a 16-bit wave of kPrefillFusedRows rows or
// more while the prefill route's fusions are on (the route of before keeps hc_norm). Narrower 16-bit
// waves, verify rounds' among them, keep hc_norm launch for launch.
bool row_norm_wave(const Geometry &g, bool eight, int32_t rows) {
  if (!g_row_norm.load(std::memory_order_relaxed) || g.streams != kDecodeStreams) {
    return false;
  }
  if (eight) {
    return g.hidden == kQwen4Hidden && !hc_prompt8::reference_on();
  }
  return (g.hidden == kQwen4Hidden || g.hidden == kFlashNextHidden) && rows >= kPrefillFusedRows &&
         g_prefill_fused.load(std::memory_order_relaxed);
}

// A wave of `rows` rows (kPrefillFusedRows or more) runs its products on hc_prefill.h's kernels: at a
// geometry they are written for (four streams; Flash-Next's or Qwen4-35B-A3B's hidden and rank: their
// tiles divide both), FP8 row-scale projections, on a device whose image fn_hc_prepare found. Any other
// wave keeps fn_linear's products, the activation and the reduce.
bool prefill_products(const Geometry &g, const HcWeights &w, int32_t rows) {
  const bool geometry = (g.hidden == FlashNextOverlap::kHidden && g.hc_rank == FlashNextOverlap::kRank) ||
                        (g.hidden == Qwen4Overlap::kHidden && g.hc_rank == Qwen4Overlap::kRank);
  return rows >= kPrefillFusedRows && g.streams == kDecodeStreams && geometry &&
         w.mix_down.format == WeightFormat::Fp8RowScale && w.mix_up.format == WeightFormat::Fp8RowScale &&
         aligned16(w.mix_down.data) && aligned16(w.mix_up.data) && g_prefill_fused.load(std::memory_order_relaxed) &&
         hc_prefill::here();
}

// GitHub #943: a wave of `rows` rows of a call that takes the 8-bit products (eight_bit_call) runs them
// on 8-bit activations in `format` (hc_prompt8.h): at a geometry the kernels take (four streams, rank
// 256: Qwen4-35B-A3B's), the codes and the down product's partials fitting where the BF16 route's
// `up` rows sit, FP8 row-scale projections (and for INT8 their INT8 copies), on a device whose image
// of the format fn_hc_prepare_eight_bit found. Every wave of the call, whatever its rows, its last
// one of 1..8 rows among them: a row's bytes are its own in any wave.
bool prompt8_products(const Geometry &g, const HcWeights &w, int32_t rows, PromptEightBit format) {
  const auto width = static_cast<std::size_t>(g.residual_width());
  const auto wave = static_cast<std::size_t>(std::max(rows, 1));
  return format != PromptEightBit::Off && hc_prompt8::takes(g.streams, g.hidden, g.hc_rank, rows) &&
         wave * width + hc_prompt8::partial_bytes(rows, g.hc_rank) <= wave * width * 2 &&
         w.mix_down.format == WeightFormat::Fp8RowScale && w.mix_up.format == WeightFormat::Fp8RowScale &&
         aligned16(w.mix_down.data) && aligned16(w.mix_up.data) &&
         (format != PromptEightBit::Int8 || (aligned16(w.mix_down_int8) && aligned16(w.mix_up_int8) &&
                                              w.mix_down_int8 != nullptr && w.mix_up_int8 != nullptr)) &&
         hc_prompt8::here(format);
}

// The rows of a prompt call's waves: launch_plan.h's hc_mix_wave_rows for the current device and the kernels
// the call's whole waves run their products on (`eight_bit` the call's, as mix() takes it), or
// fn_hc_set_wave_plan's. mix() and the folds that decide by its waves ask it alike.
int32_t prompt_wave(const Geometry &g, const HcWeights &w, PromptEightBit eight_bit) {
  if (const int32_t rows = g_wave_rows.load(std::memory_order_relaxed); rows > 0) return std::min(rows, kWaveRows);
  launch_plan::DeviceRecord card;
  if (launch_plan::current_device_record(&card) != nullptr) return kWaveRows;
  const auto products = prompt8_products(g, w, kWaveRows, eight_bit) ? launch_plan::HcProducts::EightBit
                        : prefill_products(g, w, kWaveRows)          ? launch_plan::HcProducts::Prefill
                                                                     : launch_plan::HcProducts::Portable;
  return launch_plan::hc_mix_wave_rows(card, products, g.hc_rank);
}

// A pending inject with no combine (the combine, if any, already run) folded into the norm of each wave
// past the decode route's rows (hc_norm_inject, GitHub #879); a narrower wave's rows take it on their
// own first (fn_hc_inject), as fn_hc_flush would have. `residual` is the mix's own input.
struct WaveInject {
  const __nv_bfloat16 *y = nullptr;
  const float *inj = nullptr;
  __nv_bfloat16 *residual = nullptr;
  // GitHub #958: a pending combine taken inside the waves' norms (hc_row_norm), y then not written.
  long long *acc = nullptr;
  const float *shared = nullptr;
  const __nv_bfloat16 *x = nullptr;
  const __nv_bfloat16 *w_gate = nullptr;
};

// The overlap route's two launches for `kRows` rows at the geometry D; `kind` kInject at any of its
// widths (folds_inject_in_overlap(), GitHub #823), kCombine only at one row (folds()).
template <class D, int32_t kRows>
bool overlap_launch(const HcWeights &w, const __nv_bfloat16 *in, const __nv_bfloat16 *block_inject,
                    __nv_bfloat16 *normed, float *inject_part, float *down_part, __nv_bfloat16 *out,
                    float *out_inj, float eps, PendingKind kind, const PendingArgs &pending,
                    __nv_bfloat16 *residual, long long *acc_zero, cudaStream_t stream) {
  const dim3 down_grid(D::kRank / kWarps + 1, kDecodeStreams);
  const std::size_t bytes = static_cast<std::size_t>(kRows) * D::kHidden * sizeof(__nv_bfloat16);
  const auto *norm_w = static_cast<const __nv_bfloat16 *>(w.hc_norm);
  const auto *down_w = static_cast<const uint8_t *>(w.mix_down.data);
  if (kind == kNothing) {
    hc_overlap_down<D, kRows, kNothing><<<down_grid, kThreads, bytes, stream>>>(in, norm_w, block_inject, down_w,
                                                                                normed, inject_part, down_part, eps,
                                                                                pending);
  } else if (kind == kInject) {
    hc_overlap_down<D, kRows, kInject><<<down_grid, kThreads, bytes, stream>>>(in, norm_w, block_inject, down_w, normed,
                                                                               inject_part, down_part, eps, pending);
  } else if constexpr (kRows == 1) {
    hc_overlap_down<D, 1, kCombine><<<down_grid, kThreads, bytes, stream>>>(in, norm_w, block_inject, down_w, normed,
                                                                            inject_part, down_part, eps, pending);
  } else {
    fn_set_error("fn_hc_mix: a folded combine past one row");
    return false;
  }
  if (!launched("fn_hc_mix: norm and down (overlap)")) {
    return false;
  }
  // Up to D::kDependentRows a programmatic dependent of the down launch where the device has them
  // (pdl_launch.cuh); past it a plain launch, with no wait compiled in (kDependent). The
  // dependency's own figures are at the geometries' OverlapDims.
  constexpr bool kDependent = kRows <= D::kDependentRows;
  const bool dependent = kDependent && g_overlap_dependent.load(std::memory_order_relaxed);
  const auto *up_w = static_cast<const uint8_t *>(w.mix_up.data);
  const float *parts = block_inject != nullptr ? inject_part : nullptr;
  const dim3 up_grid(D::kHidden / (2 * kWarps));
  const cudaError_t err =
      pending.inj != nullptr
          ? ignis::pdl::launch(hc_overlap_up<D, kRows, true, kDependent>, up_grid, dim3(kThreads), 0, stream, dependent,
                               up_w, fp8_scales(w.mix_up), static_cast<const float *>(down_part),
                               fp8_scales(w.mix_down), static_cast<const __nv_bfloat16 *>(normed), parts, out, out_inj,
                               pending, residual, acc_zero)
          : ignis::pdl::launch(hc_overlap_up<D, kRows, false, kDependent>, up_grid, dim3(kThreads), 0, stream,
                               dependent, up_w, fp8_scales(w.mix_up), static_cast<const float *>(down_part),
                               fp8_scales(w.mix_down), static_cast<const __nv_bfloat16 *>(normed), parts, out, out_inj,
                               pending, residual, acc_zero);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    fn_set_error(std::string("fn_hc_mix: up and reduce (overlap): launch failed: ") + cudaGetErrorString(err));
    return false;
  }
  return launched("fn_hc_mix: up and reduce (overlap)");
}

template <class D>
bool overlap_mix(int32_t rows, const HcWeights &w, const __nv_bfloat16 *in, const __nv_bfloat16 *block_inject,
                 __nv_bfloat16 *normed, float *inject_part, float *down_part, __nv_bfloat16 *out, float *out_inj,
                 float eps, PendingKind kind, const PendingArgs &pending, __nv_bfloat16 *residual,
                 long long *acc_zero, cudaStream_t stream) {
  switch (rows) {
    case 1: return overlap_launch<D, 1>(w, in, block_inject, normed, inject_part, down_part, out, out_inj, eps, kind,
                                        pending, residual, acc_zero, stream);
    case 2: return overlap_launch<D, 2>(w, in, block_inject, normed, inject_part, down_part, out, out_inj, eps, kind,
                                        pending, residual, acc_zero, stream);
    case 3: return overlap_launch<D, 3>(w, in, block_inject, normed, inject_part, down_part, out, out_inj, eps, kind,
                                        pending, residual, acc_zero, stream);
    case 4: return overlap_launch<D, 4>(w, in, block_inject, normed, inject_part, down_part, out, out_inj, eps, kind,
                                        pending, residual, acc_zero, stream);
    case 5: return overlap_launch<D, 5>(w, in, block_inject, normed, inject_part, down_part, out, out_inj, eps, kind,
                                        pending, residual, acc_zero, stream);
    case 6: return overlap_launch<D, 6>(w, in, block_inject, normed, inject_part, down_part, out, out_inj, eps, kind,
                                        pending, residual, acc_zero, stream);
    case 7: return overlap_launch<D, 7>(w, in, block_inject, normed, inject_part, down_part, out, out_inj, eps, kind,
                                        pending, residual, acc_zero, stream);
    case 8: return overlap_launch<D, 8>(w, in, block_inject, normed, inject_part, down_part, out, out_inj, eps, kind,
                                        pending, residual, acc_zero, stream);
    default: fn_set_error("fn_hc_mix: the overlap route takes 1.." + std::to_string(kDecodeRows) + " rows"); return false;
  }
}

}  // namespace

void fn_hc_set_decode_fused(bool on) { set_fused(Fusion::HcNorm, on); }

void fn_hc_set_overlap_dependent(bool on) { g_overlap_dependent.store(on, std::memory_order_relaxed); }

namespace {

// GitHub #958: hc_row_norm's carveout: the least shared memory its CTAs take (a quarter of the most), so
// the rest of the SM's L1 holds the weights every row reads. Every compiled form, on the current device.
void prepare_row_norm() {
  for (const int32_t hidden : {kQwen4Hidden, kFlashNextHidden}) {
    for (int32_t codes = 0; codes <= 2; ++codes) {
      for (const PendingKind kind : {kNothing, kInject, kCombine}) {
        for (const bool normed : {false, true}) {
          if (const RowNormKernel kernel = row_norm_kernel(hidden, codes, kind, normed); kernel != nullptr) {
            (void)cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 25);
          }
        }
      }
    }
  }
  (void)cudaGetLastError();
}

// GitHub #958, round 2: hc_row_norm_loop's shared memory (past the 48 KB a launch takes unasked) and each
// form's CTAs an SM at it, which its plan reads; the card's record read here, outside any capture.
void prepare_row_loop() {
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kLoopDevices) {
    (void)cudaGetLastError();
    return;
  }
  launch_plan::DeviceRecord card;
  (void)launch_plan::device_record(device, &card);
  for (int32_t codes = 0; codes <= 2; ++codes) {
    for (const PendingKind kind : {kNothing, kInject, kCombine}) {
      for (const int32_t ahead : {kLoadAtRow, kAheadRegisters, kAheadCopy}) {
        const RowLoopKernel kernel = row_loop_kernel(codes, kind, ahead);
        if (kernel == nullptr) {
          continue;
        }
        int per_sm = 0;
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(kLoopSmemBytes)) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kLoopThreads, kLoopSmemBytes) !=
                cudaSuccess) {
          (void)cudaGetLastError();
          per_sm = 0;
        }
        g_loop_ctas_per_sm[device][loop_form(codes, kind, ahead)].store(per_sm);
      }
    }
  }
}

}  // namespace

void fn_hc_prepare(bool beside_copies) {
  (void)hc_prefill::prepare();
  prepare_row_norm();
  prepare_row_loop();
  hc_prompt8::set_beside_copies(beside_copies);
}

bool fn_hc_prepare_eight_bit(PromptEightBit format) { return hc_prompt8::prepare(format); }

void fn_hc_set_prefill_fused(bool on) { g_prefill_fused.store(on, std::memory_order_relaxed); }

void fn_hc_set_row_norm(bool on) { g_row_norm.store(on, std::memory_order_relaxed); }

void fn_hc_set_row_norm_rebuild(bool on) { g_row_norm_rebuild.store(on, std::memory_order_relaxed); }

void fn_hc_set_row_norm_loop(bool on, int32_t ctas, int32_t ahead) {
  g_row_loop.store(on, std::memory_order_relaxed);
  g_row_loop_ctas.store(ctas, std::memory_order_relaxed);
  g_row_loop_ahead.store(ahead, std::memory_order_relaxed);
}

void fn_hc_set_wave_plan(int32_t rows, bool dependent_down) {
  g_wave_rows.store(rows, std::memory_order_relaxed);
  g_down_dependent.store(dependent_down, std::memory_order_relaxed);
}

std::size_t fn_hc_mix_scratch_bytes(const Geometry &g, int32_t rows) {
  const auto wave = static_cast<std::size_t>(std::min(rows, kWaveRows));
  const auto width = static_cast<std::size_t>(g.residual_width());
  const auto rank = static_cast<std::size_t>(g.hc_rank);
  const auto streams = static_cast<std::size_t>(g.streams);
  const auto decode = static_cast<std::size_t>(std::min(rows, kDecodeRows));
  // normed, up: BF16 [wave][streams * hidden]; down, act: BF16 [wave][rank];
  // the inject partials: fp32 [wave][streams][streams]; the decode route's
  // down partials: fp32 [streams][rows][rank].
  return 2 * aligned(wave * width * 2) + 2 * aligned(wave * rank * 2) + aligned(wave * streams * streams * 4) +
         aligned(streams * decode * rank * 4);
}

namespace {

// The rows the folded inject (GitHub #306, step 2) takes: one. Every down CTA rebuilds each row
// in turn (and recomputes each row's combine gate), so the fold wins at one row and loses from
// two (bench_flash_next_hc --fold 1|0, 2026-10-08, us a mix, inject / inject and combine: 1 row
// 11.48 / 13.19 folded against 11.81 / 14.56 apart; 2 rows 14.33 / 19.36 against 13.71 / 16.51;
// 3 rows 18.66 / 25.74 against 17.81 / 20.59); past it the inject runs on its own, but on the overlap
// route, whose down launch takes it up to its geometry's kInjectFoldRows, and a combine runs in one
// launch with its inject (GitHub #823: combines_in_one, folds_inject_in_overlap).
constexpr int32_t kMaxFoldRows = 1;

bool folds(const Geometry &g, const HcWeights &w, int32_t rows) {
  return decode_route(g, w, rows) && rows <= kMaxFoldRows && rows <= kMaxFusedRows && decode_fused() &&
         fused(Fusion::Inject);
}

// fn_hc_mix, and, with `pending` (only where folds() holds), the inject folded in: the fused down
// launch rebuilds the residual, hc_up_reduce stores it to `residual` (the mix's own input) and
// zeroes `acc_zero`. `overlap` false: the decode route where the overlap route would run (the
// tests' reference, fn_hc_mix_without_overlap). With `wave_inject` (GitHub #879, only from
// kPrefillFusedRows rows, `pending` then empty), its inject applied to each wave's rows first.
int32_t mix(const Geometry &g, const HcWeights &w, const void *hidden, int32_t rows, void *x, float *inj,
            ninfer::DeviceArena &scratch, cudaStream_t stream, const PendingArgs &pending,
            __nv_bfloat16 *residual, long long *acc_zero, bool overlap, int32_t launch_rows = 0,
            const WaveInject *wave_inject = nullptr, PromptEightBit eight_bit = PromptEightBit::Off,
            MixCodes *mix_codes = nullptr);

}  // namespace

int32_t fn_hc_mix(const Geometry &g, const HcWeights &w, const void *hidden, int32_t rows, void *x,
                  float *inj, ninfer::DeviceArena &scratch, cudaStream_t stream, int32_t launch_rows,
                  PromptEightBit eight_bit) {
  return mix(g, w, hidden, rows, x, inj, scratch, stream, PendingArgs{}, nullptr, nullptr, true, launch_rows, nullptr,
             eight_bit);
}

int32_t fn_hc_mix_without_overlap(const Geometry &g, const HcWeights &w, const void *hidden, int32_t rows, void *x,
                                  float *inj, ninfer::DeviceArena &scratch, cudaStream_t stream) {
  return mix(g, w, hidden, rows, x, inj, scratch, stream, PendingArgs{}, nullptr, nullptr, false);
}

namespace {

// A pending combine on its own, writing y (none pending: nothing launched).
int32_t combine(const Geometry &g, const PendingInject &pending, int32_t rows, cudaStream_t stream) {
  if (pending.acc != nullptr &&
      ignis_moe_combine(static_cast<uint32_t>(g.hidden), pending.acc, pending.shared, pending.x, pending.w_gate,
                        static_cast<uint32_t>(rows), pending.y, stream) != 0) {
    fn_set_error(std::string("the MoE combine: ") + ignis_moe_last_error());
    return -1;
  }
  return 0;
}

}  // namespace

int32_t fn_hc_flush(const Geometry &g, const PendingInject &pending, void *hidden, int32_t rows,
                    cudaStream_t stream) {
  if (!pending.pending()) {
    return 0;
  }
  if (combine(g, pending, rows, stream) != 0) {
    return -1;
  }
  return fn_hc_inject(g, pending.y, pending.inj, rows, hidden, stream);
}

namespace {

// Past the fold's row (kMaxFoldRows) and up to the decode route's rows, or on a verify call past them
// (`launch_rows`, GitHub #986), a pending combine and its inject in one launch (hc_combine_inject,
// GitHub #823) where fn_hc_flush takes two: at the MoE's hidden widths, while fusion.h's Inject is on.
// Not by the tests' reference (`overlap` false).
bool combines_in_one(const Geometry &g, const PendingInject &pending, int32_t rows, bool overlap, int32_t launch_rows) {
  return overlap && pending.pending() && pending.acc != nullptr && rows > kMaxFoldRows &&
         (rows <= kDecodeRows || launch_rows > 0) &&
         g.streams == kDecodeStreams && (g.hidden == kFlashNextHidden || g.hidden == kQwen4Hidden) &&
         fused(Fusion::Inject);
}

int32_t combine_inject(const Geometry &g, const PendingInject &pending, void *hidden, int32_t rows,
                       cudaStream_t stream) {
  if (pending.y == nullptr || pending.shared == nullptr || pending.x == nullptr || pending.w_gate == nullptr ||
      pending.y == hidden) {
    fn_set_error("fn_hc_mix_after: a pending combine needs y, the shared expert's output, x and the gate weight, "
                 "y apart from the residual");
    return -1;
  }
  const dim3 grid(static_cast<uint32_t>(rows), static_cast<uint32_t>(g.hidden / kThreads));
  auto *acc = reinterpret_cast<long long *>(pending.acc);
  const auto *cx = static_cast<const __nv_bfloat16 *>(pending.x);
  const auto *w_gate = static_cast<const __nv_bfloat16 *>(pending.w_gate);
  auto *y = static_cast<__nv_bfloat16 *>(pending.y);
  auto *residual = static_cast<__nv_bfloat16 *>(hidden);
  if (g.hidden == kQwen4Hidden) {
    hc_combine_inject<kQwen4Hidden><<<grid, kThreads, 0, stream>>>(acc, pending.shared, cx, w_gate, y, pending.inj,
                                                                   residual);
  } else {
    hc_combine_inject<kFlashNextHidden><<<grid, kThreads, 0, stream>>>(acc, pending.shared, cx, w_gate, y,
                                                                       pending.inj, residual);
  }
  return launched("fn_hc_mix_after: the combine and the inject") ? 0 : -1;
}

// Past the fold's row and up to the geometry's kInjectFoldRows, a pending inject with no combine rides
// the overlap route's down launch (GitHub #823): its rows' loads issued with the rest at the launch's
// entry, every value hc_inject_kernel's. Past those rows it loses to the launch it saves
// (bench_flash_next_hc, 24 weight sets, three passes, us a mix after an inject, folded against
// today's: Qwen4-35B-A3B 2 rows 7.32 against 8.09, 3 rows 8.43 against 9.12, 4 rows 9.69 against
// 10.22, 5 rows 11.34 against 11.15, 8 rows 15.00 against 14.03; Flash-Next 2 rows 9.54 against
// 10.08, 3 rows 11.12 against 11.24 but 11.30 against 11.21 in two passes more, 4 rows 12.71
// against 12.54, 8 rows 20.59 against 18.47). Not by the tests' reference (`overlap` false).
bool folds_inject_in_overlap(const Geometry &g, const HcWeights &w, const PendingInject &pending, int32_t rows,
                             bool overlap) {
  const int32_t fold_rows =
      g.hidden == FlashNextOverlap::kHidden ? FlashNextOverlap::kInjectFoldRows : Qwen4Overlap::kInjectFoldRows;
  return overlap && pending.pending() && pending.acc == nullptr && rows > kMaxFoldRows && rows <= fold_rows &&
         overlap_route(g, w, rows) && fused(Fusion::Inject);
}

// GitHub #879: a call whose first wave holds kPrefillFusedRows rows or more (a prompt chunk's) takes
// its pending inject inside each wave's norm past the decode route's rows (WaveInject), after the
// combine on its own where there is one, while fn_hc_set_prefill_fused is on: the inject's own pass
// over the residual (77 us at Qwen4-35B-A3B's 2,048 rows, the norm's two waves 49 us) gone, the norm
// with it 68 us (#879's microbenchmark, the residual past the L2 as the sublayer leaves it).
bool folds_inject_in_prefill(const Geometry &g, const HcWeights &w, const PendingInject &pending, int32_t rows,
                             int32_t launch_rows, PromptEightBit eight_bit) {
  const int32_t wave =
      std::min(rows, launch_rows > 0 ? std::min(launch_rows, kWaveRows) : prompt_wave(g, w, eight_bit));
  return pending.pending() && wave >= kPrefillFusedRows && g_prefill_fused.load(std::memory_order_relaxed);
}

// GitHub #958: a call (that folds its inject into its waves' norms) whose every wave takes the 8-bit
// products with their norm on hc_row_norm (mix()'s eight_bit_call, prompt8_products, row_norm_wave)
// takes a pending combine inside those norms too, where it ran on its own and wrote y for them: the
// norm combines each row from the combine's operands once, as ignis_moe_combine does, and zeroes the
// accumulator; y is not written.
bool folds_combine_in_prefill(const Geometry &g, const HcWeights &w, const PendingInject &pending, int32_t rows,
                              int32_t launch_rows, PromptEightBit eight_bit) {
  if (pending.acc == nullptr || eight_bit == PromptEightBit::Off || rows <= kDecodeRows || launch_rows != 0) {
    return false;
  }
  const int32_t wave = std::min(rows, prompt_wave(g, w, eight_bit));
  const int32_t last = rows - (rows - 1) / wave * wave;
  return prompt8_products(g, w, wave, eight_bit) && prompt8_products(g, w, last, eight_bit) &&
         row_norm_wave(g, true, wave);
}

// fn_hc_mix_after; `overlap` and `launch_rows` as mix() takes them.
int32_t mix_after(const Geometry &g, const HcWeights &w, const PendingInject &pending, void *hidden, int32_t rows,
                  void *x, float *inj, ninfer::DeviceArena &scratch, cudaStream_t stream, bool overlap,
                  int32_t launch_rows = 0, PromptEightBit eight_bit = PromptEightBit::Off, MixCodes *codes = nullptr) {
  if (codes != nullptr) codes->written = false;
  if (folds_inject_in_prefill(g, w, pending, rows, launch_rows, eight_bit)) {
    if (pending.y == nullptr || pending.inj == inj || pending.y == x || pending.y == hidden ||
        (pending.acc != nullptr && (pending.shared == nullptr || pending.x == nullptr || pending.w_gate == nullptr))) {
      fn_set_error("fn_hc_mix_after: a pending inject needs y and the combine's operands, and its injection weights "
                   "and y apart from the mix's outputs");
      return -1;
    }
    WaveInject wave_inject;
    if (folds_combine_in_prefill(g, w, pending, rows, launch_rows, eight_bit)) {
      wave_inject.acc = reinterpret_cast<long long *>(pending.acc);
      wave_inject.shared = pending.shared;
      wave_inject.x = static_cast<const __nv_bfloat16 *>(pending.x);
      wave_inject.w_gate = static_cast<const __nv_bfloat16 *>(pending.w_gate);
    } else if (combine(g, pending, rows, stream) != 0) {
      return -1;
    }
    wave_inject.y = static_cast<const __nv_bfloat16 *>(pending.y);
    wave_inject.inj = pending.inj;
    wave_inject.residual = static_cast<__nv_bfloat16 *>(hidden);
    return mix(g, w, hidden, rows, x, inj, scratch, stream, PendingArgs{}, nullptr, nullptr, overlap, launch_rows,
               &wave_inject, eight_bit, codes);
  }
  if (combines_in_one(g, pending, rows, overlap, launch_rows)) {
    if (combine_inject(g, pending, hidden, rows, stream) != 0) {
      return -1;
    }
    return mix(g, w, hidden, rows, x, inj, scratch, stream, PendingArgs{}, nullptr, nullptr, overlap, launch_rows);
  }
  if (!pending.pending() || !(folds(g, w, rows) || folds_inject_in_overlap(g, w, pending, rows, overlap))) {
    if (fn_hc_flush(g, pending, hidden, rows, stream) != 0) {
      return -1;
    }
    return mix(g, w, hidden, rows, x, inj, scratch, stream, PendingArgs{}, nullptr, nullptr, overlap, launch_rows,
               nullptr, eight_bit, codes);
  }
  if (pending.y == nullptr || pending.inj == inj || pending.y == x || pending.y == hidden ||
      (pending.acc != nullptr && (pending.shared == nullptr || pending.x == nullptr || pending.w_gate == nullptr ||
                                  (g.hidden != kFlashNextHidden && g.hidden != kQwen4Hidden)))) {
    fn_set_error("fn_hc_mix_after: a pending inject needs y and the combine's operands (at the MoE's hidden width), "
                 "and its injection weights and y apart from the mix's outputs");
    return -1;
  }
  PendingArgs p;
  p.y = static_cast<__nv_bfloat16 *>(pending.y);
  p.inj = pending.inj;
  p.acc = reinterpret_cast<const long long *>(pending.acc);
  p.shared = pending.shared;
  p.x = static_cast<const __nv_bfloat16 *>(pending.x);
  p.w_gate = static_cast<const __nv_bfloat16 *>(pending.w_gate);
  return mix(g, w, hidden, rows, x, inj, scratch, stream, p, static_cast<__nv_bfloat16 *>(hidden),
             reinterpret_cast<long long *>(pending.acc), overlap);
}

}  // namespace

int32_t fn_hc_mix_after(const Geometry &g, const HcWeights &w, const PendingInject &pending, void *hidden,
                        int32_t rows, void *x, float *inj, ninfer::DeviceArena &scratch, cudaStream_t stream,
                        int32_t launch_rows, PromptEightBit eight_bit, MixCodes *codes) {
  return mix_after(g, w, pending, hidden, rows, x, inj, scratch, stream, true, launch_rows, eight_bit, codes);
}

int32_t fn_hc_mix_after_without_overlap(const Geometry &g, const HcWeights &w, const PendingInject &pending,
                                        void *hidden, int32_t rows, void *x, float *inj, ninfer::DeviceArena &scratch,
                                        cudaStream_t stream) {
  return mix_after(g, w, pending, hidden, rows, x, inj, scratch, stream, false);
}

namespace {

int32_t mix(const Geometry &g, const HcWeights &w, const void *hidden, int32_t rows, void *x, float *inj,
            ninfer::DeviceArena &scratch, cudaStream_t stream, const PendingArgs &pending,
            __nv_bfloat16 *residual, long long *acc_zero, bool overlap, int32_t launch_rows,
            const WaveInject *wave_inject, PromptEightBit eight_bit, MixCodes *mix_codes) {
  if (hidden == nullptr || x == nullptr || w.hc_norm == nullptr || rows <= 0) {
    fn_set_error("fn_hc_mix: null operand or no rows");
    return -1;
  }
  if (g.streams <= 0 || g.streams > kMaxStreams || g.hidden <= 0 || g.hidden % 8 != 0 ||
      g.hidden > kNormSpan * kThreads) {
    fn_set_error("fn_hc_mix: " + std::to_string(g.streams) + " streams of " + std::to_string(g.hidden) +
                 " (supported: 1.." + std::to_string(kMaxStreams) + " streams, a multiple of 8 up to " +
                 std::to_string(kNormSpan * kThreads) + " wide)");
    return -1;
  }
  // The decode route indexes both projections by the geometry, the prefill
  // route by the Linear's own shape: they must be one shape.
  if (w.mix_down.rows != g.hc_rank || w.mix_down.cols != g.residual_width() || w.mix_up.rows != g.residual_width() ||
      w.mix_up.cols != g.hc_rank) {
    fn_set_error("fn_hc_mix: mix_down [" + std::to_string(w.mix_down.rows) + "," + std::to_string(w.mix_down.cols) +
                 "] / mix_up [" + std::to_string(w.mix_up.rows) + "," + std::to_string(w.mix_up.cols) +
                 "] are not [rank, streams * hidden] / [streams * hidden, rank]");
    return -1;
  }
  const bool with_inject = w.block_inject != nullptr && inj != nullptr;
  if (with_inject && !aligned16(w.block_inject)) {
    fn_set_error("fn_hc_mix: the block-inject weight must be 16-byte aligned");
    return -1;
  }
  const int32_t width = g.residual_width();
  auto scope = scratch.scope();
  // GitHub #986: a verify call on the verify route: hc_norm, then hc_verify's two launches, all its rows at once.
  if (overlap && pending.inj == nullptr && wave_inject == nullptr && verify_route(g, w, rows, launch_rows)) {
    const auto r = static_cast<std::size_t>(rows);
    hc_verify::Mix m{};
    auto *normed = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(r * width * 2).data);
    auto *inject_part = static_cast<float *>(scratch.alloc_bytes(r * g.streams * g.streams * 4).data);
    m.act = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(r * g.hc_rank * 2).data);
    hc_norm<0><<<dim3(static_cast<uint32_t>(g.streams), static_cast<uint32_t>(rows)), kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16 *>(hidden), static_cast<const __nv_bfloat16 *>(w.hc_norm),
        with_inject ? static_cast<const __nv_bfloat16 *>(w.block_inject) : nullptr, normed, inject_part, g.streams,
        g.hidden, g.rms_norm_eps, nullptr, nullptr);
    if (!launched("fn_hc_mix: norm (verify route)")) {
      return -1;
    }
    m.normed = normed;
    m.inject_part = inject_part;
    m.down = static_cast<const uint8_t *>(w.mix_down.data);
    m.down_scales = fp8_scales(w.mix_down);
    m.up = static_cast<const uint8_t *>(w.mix_up.data);
    m.up_scales = fp8_scales(w.mix_up);
    m.x = static_cast<__nv_bfloat16 *>(x);
    m.inj = with_inject ? inj : nullptr;
    m.rows = rows;
    if (const char *why = hc_verify::launch(m, stream)) {
      fn_set_error(std::string("fn_hc_mix: ") + why);
      return -1;
    }
    return 0;
  }
  // GitHub #838: a verify call's waves of launch_rows rows take the decode route, as its one-row
  // calls do. GitHub #958, round 3: a prompt call's, prompt_wave's.
  const int32_t wave =
      std::min(rows, launch_rows > 0 ? std::min(launch_rows, kWaveRows) : prompt_wave(g, w, eight_bit));
  auto *normed = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(static_cast<std::size_t>(wave) * width * 2).data);
  auto *up = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(static_cast<std::size_t>(wave) * width * 2).data);
  auto *down = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(static_cast<std::size_t>(wave) * g.hc_rank * 2).data);
  auto *act = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(static_cast<std::size_t>(wave) * g.hc_rank * 2).data);
  auto *inject_part = static_cast<float *>(
      scratch.alloc_bytes(static_cast<std::size_t>(wave) * g.streams * g.streams * 4).data);
  auto *down_part = static_cast<float *>(
      scratch.alloc_bytes(static_cast<std::size_t>(g.streams) * std::min(rows, kDecodeRows) * g.hc_rank * 4).data);
  const auto *block_inject = with_inject ? static_cast<const __nv_bfloat16 *>(w.block_inject) : nullptr;
  // GitHub #943, the review of #937: the 8-bit products are the call's, as the dense products' FP8
  // activations are (takes_fp8_activations): a call past the decode route's rows that names a format
  // takes them on every wave, its last one of 1..8 rows too, so a row's bits do not depend on where
  // its prompt was cut; a call of 8 rows or fewer, and a verify call's waves of launch_rows, keep the
  // routes before them.
  const bool eight_bit_call = eight_bit != PromptEightBit::Off && rows > kDecodeRows && launch_rows == 0;
  // GitHub #960: x's FP8 activations by the up product, on a call whose every wave takes the 8-bit
  // products in FP8 with them (the full waves' and the last one's rows), the up CTAs' row amax in `down`'s
  // rows past the code scales and the inverse RMS (the 8-bit route reads `down` for nothing else): 480
  // bytes a row at Qwen4-35B-A3B's rank, against 256 bytes a CTA, so a call whose wave holds too few
  // (on the RTX 5090: 9 to 34 rows, and 65 to 68) writes none and its products quantize x.
  const int32_t last_wave = rows - (rows - 1) / wave * wave;
  const std::size_t down_bytes = static_cast<std::size_t>(wave) * g.hc_rank * 2;
  const std::size_t kept_bytes = 2 * static_cast<std::size_t>(wave) * g.streams * sizeof(float);
  const std::size_t partial_room = down_bytes > kept_bytes ? down_bytes - kept_bytes : 0;
  const bool x_codes = mix_codes != nullptr && mix_codes->x.codes != nullptr && mix_codes->x.scales != nullptr &&
                       mix_codes->x.cols == g.hidden && eight_bit_call && eight_bit == PromptEightBit::Fp8 &&
                       prompt8_products(g, w, wave, eight_bit) && prompt8_products(g, w, last_wave, eight_bit) &&
                       hc_prompt8::codes_fit(wave, g.hidden) && hc_prompt8::codes_fit(last_wave, g.hidden) &&
                       hc_prompt8::codes_partial_bytes(wave, g.hidden) <= partial_room &&
                       hc_prompt8::codes_partial_bytes(last_wave, g.hidden) <= partial_room;

  for (int32_t first = 0; first < rows; first += wave) {
    const int32_t n = std::min(wave, rows - first);
    const auto *in = static_cast<const __nv_bfloat16 *>(hidden) + static_cast<std::int64_t>(first) * width;
    auto *out = static_cast<__nv_bfloat16 *>(x) + static_cast<std::int64_t>(first) * g.hidden;
    float *out_inj = with_inject ? inj + static_cast<std::int64_t>(first) * g.streams : nullptr;
    const bool eight = eight_bit_call && prompt8_products(g, w, n, eight_bit);
    const bool decode = !eight && decode_route(g, w, n);
    const bool fused = decode && n <= kMaxFusedRows && decode_fused();
    const bool overlapped = !eight && overlap && overlap_route(g, w, n);
    if (pending.inj != nullptr && (!(fused || overlapped) || n != rows)) {
      fn_set_error("fn_hc_mix: a folded inject outside the fused decode route");
      return -1;
    }
    // GitHub #879: a wave the decode route takes (a call's last rows) takes the pending inject on
    // its own first; any other wave's norm applies it (hc_norm_inject).
    if (wave_inject != nullptr && decode &&
        fn_hc_inject(g, wave_inject->y + static_cast<std::int64_t>(first) * g.hidden,
                     wave_inject->inj + static_cast<std::int64_t>(first) * g.streams, n,
                     wave_inject->residual + static_cast<std::int64_t>(first) * width, stream) != 0) {
      return -1;
    }
    if (overlapped) {
      const PendingKind kind = pending.inj == nullptr ? kNothing : pending.acc == nullptr ? kInject : kCombine;
      const auto run = g.hidden == FlashNextOverlap::kHidden ? overlap_mix<FlashNextOverlap> : overlap_mix<Qwen4Overlap>;
      if (!run(n, w, in, block_inject, normed, inject_part, down_part, out, out_inj, g.rms_norm_eps, kind, pending,
               residual, acc_zero, stream)) {
        return -1;
      }
      continue;
    }
    // GitHub #943: an 8-bit wave's norm writes the down product's codes too, into `up`'s rows (the
    // BF16 route's, which this route does not use), their scales into `down`'s, the partials after the
    // codes.
    const int32_t codes_kind = !eight ? 0 : eight_bit == PromptEightBit::Int8 ? 2 : 1;
    auto *codes = reinterpret_cast<uint8_t *>(up);
    auto *code_scales = reinterpret_cast<float *>(down);
    auto *partials = reinterpret_cast<float *>(codes + static_cast<std::size_t>(n) * width);
    // GitHub #958: the rows' inverse RMS after their code scales, in `down`'s rows too.
    float *inv_rms = code_scales + static_cast<std::size_t>(wave) * g.streams;
    const dim3 norm_grid(static_cast<uint32_t>(g.streams), static_cast<uint32_t>(n));
    const bool by_row = !fused && !decode && row_norm_wave(g, eight, n);
    // GitHub #958: with fn_hc_set_row_norm_rebuild on, the 8-bit route's up product rebuilds the normed
    // rows the norm does not write.
    const bool rebuild = by_row && eight && g_row_norm_rebuild.load(std::memory_order_relaxed);
    if (wave_inject != nullptr && wave_inject->acc != nullptr && !by_row) {
      fn_set_error("fn_hc_mix: a folded combine outside the waves' norms on one CTA a row");
      return -1;
    }
    if (by_row) {
      // GitHub #958: one CTA a row; on the 8-bit route with the rebuild on, no normed rows but their
      // inverse RMS.
      const PendingKind kind = wave_inject == nullptr ? kNothing : wave_inject->acc == nullptr ? kInject : kCombine;
      const RowNormKernel kernel = row_norm_kernel(g.hidden, codes_kind, kind, !rebuild);
      if (kernel == nullptr) {
        fn_set_error("fn_hc_mix: no norm on one CTA a row for this wave");
        return -1;
      }
      RowNormArgs a;
      a.hidden = wave_inject != nullptr ? wave_inject->residual + static_cast<std::int64_t>(first) * width
                                        : const_cast<__nv_bfloat16 *>(in);
      a.w = static_cast<const __nv_bfloat16 *>(w.hc_norm);
      a.inject = block_inject;
      a.part = inject_part;
      a.normed = normed;
      a.codes = codes;
      a.code_scales = code_scales;
      a.inv_rms = inv_rms;
      a.eps = g.rms_norm_eps;
      if (wave_inject != nullptr) {
        const std::int64_t at = static_cast<std::int64_t>(first) * g.hidden;
        a.y = wave_inject->y + at;
        a.inj = wave_inject->inj + static_cast<std::int64_t>(first) * g.streams;
        if (wave_inject->acc != nullptr) {
          a.acc = wave_inject->acc + at;
          a.shared = wave_inject->shared + at;
          a.x = wave_inject->x + at;
          a.w_gate = wave_inject->w_gate;
        }
      }
      a.rows = n;
      // GitHub #958, round 2: in a loop over the wave's rows where the card holds it.
      if (const RowLoopLaunch loop = row_loop_launch(g, codes_kind, kind, rebuild, a); loop.kernel != nullptr) {
        loop.kernel<<<loop.ctas, kLoopThreads, kLoopSmemBytes, stream>>>(a);
      } else {
        kernel<<<static_cast<uint32_t>(n), kThreads, 0, stream>>>(a);
      }
      if (!launched("fn_hc_mix: norm on one CTA a row")) {
        return -1;
      }
    } else if (!fused && wave_inject != nullptr && !decode) {
      const auto kernel = codes_kind == 2 ? hc_norm_inject<2> : codes_kind == 1 ? hc_norm_inject<1> : hc_norm_inject<0>;
      kernel<<<norm_grid, kThreads, 0, stream>>>(
          wave_inject->residual + static_cast<std::int64_t>(first) * width, static_cast<const __nv_bfloat16 *>(w.hc_norm),
          block_inject, normed, inject_part, wave_inject->y + static_cast<std::int64_t>(first) * g.hidden,
          wave_inject->inj + static_cast<std::int64_t>(first) * g.streams, g.streams, g.hidden, g.rms_norm_eps, codes,
          code_scales);
      if (!launched("fn_hc_mix: norm and the pending inject")) {
        return -1;
      }
    } else if (!fused) {
      const auto kernel = codes_kind == 2 ? hc_norm<2> : codes_kind == 1 ? hc_norm<1> : hc_norm<0>;
      kernel<<<norm_grid, kThreads, 0, stream>>>(in, static_cast<const __nv_bfloat16 *>(w.hc_norm), block_inject,
                                                 normed, inject_part, g.streams, g.hidden, g.rms_norm_eps, codes,
                                                 code_scales);
      if (!launched("fn_hc_mix: norm")) {
        return -1;
      }
    }
    if (decode) {
      const bool down_fp8 = w.mix_down.format == WeightFormat::Fp8RowScale;
      const bool up_fp8 = w.mix_up.format == WeightFormat::Fp8RowScale;
      const auto down_blocks = static_cast<uint32_t>((g.hc_rank + kWarps - 1) / kWarps);
      const dim3 down_grid(down_blocks, static_cast<uint32_t>(g.streams));
      if (fused) {
        // One more CTA per stream: the normed rows' and the inject partials' writer.
        const dim3 fused_grid(down_blocks + 1, static_cast<uint32_t>(g.streams));
        const std::size_t fused_bytes = static_cast<std::size_t>(n) * g.hidden * sizeof(__nv_bfloat16);
        const auto *norm_w = static_cast<const __nv_bfloat16 *>(w.hc_norm);
        const PendingKind kind = pending.inj == nullptr ? kNothing : pending.acc == nullptr ? kInject : kCombine;
        const auto kernel = down_fp8 ? norm_down_kernel<true>(kind, g.hidden) : norm_down_kernel<false>(kind, g.hidden);
        kernel<<<fused_grid, kThreads, fused_bytes, stream>>>(in, norm_w, block_inject, w.mix_down.data, normed,
                                                              inject_part, down_part, g.hc_rank, g.streams, g.hidden, n,
                                                              g.rms_norm_eps, pending);
      } else if (down_fp8) {
        hc_down_split<true><<<down_grid, kThreads, 0, stream>>>(w.mix_down.data, normed, down_part, g.hc_rank,
                                                                 g.streams, g.hidden, n);
      } else {
        hc_down_split<false><<<down_grid, kThreads, 0, stream>>>(w.mix_down.data, normed, down_part, g.hc_rank,
                                                                  g.streams, g.hidden, n);
      }
      if (!launched(fused ? "fn_hc_mix: norm and down" : "fn_hc_mix: down")) {
        return -1;
      }
      const auto grid = static_cast<uint32_t>(g.hidden / (2 * kWarps));
      const __nv_bfloat16 *down_scales = down_fp8 ? fp8_scales(w.mix_down) : nullptr;
      const float *parts = with_inject ? inject_part : nullptr;
      if (up_fp8) {
        hc_up_reduce<true><<<grid, kThreads, 0, stream>>>(w.mix_up.data, fp8_scales(w.mix_up), down_part, down_scales,
                                                           normed, parts, out, out_inj, g.hc_rank, g.hidden, n,
                                                           pending, residual, acc_zero);
      } else {
        hc_up_reduce<false><<<grid, kThreads, 0, stream>>>(w.mix_up.data, nullptr, down_part, down_scales, normed,
                                                            parts, out, out_inj, g.hc_rank, g.hidden, n, pending,
                                                            residual, acc_zero);
      }
      if (!launched("fn_hc_mix: up and reduce")) {
        return -1;
      }
      continue;
    }
    if (eight) {
      // GitHub #943: the two products on 8-bit activations, the activation and the reduce in their
      // epilogues as #879's.
      const bool int8 = eight_bit == PromptEightBit::Int8;
      hc_prompt8::Down d;
      d.codes = codes;
      d.scales = code_scales;
      d.rows = n;
      d.rank = g.hc_rank;
      d.width = width;
      d.streams = g.streams;
      d.w_codes = static_cast<const uint8_t *>(int8 ? w.mix_down_int8 : w.mix_down.data);
      d.w_scales = int8 ? static_cast<const void *>(static_cast<const uint8_t *>(w.mix_down_int8) +
                                                    hc_prompt8::int8_scales_offset(g.hc_rank, width))
                        : static_cast<const void *>(fp8_scales(w.mix_down));
      d.partials = partials;
      d.act = act;
      // GitHub #958, round 4: on hc_prompt8.h's Codes routes (not the default: measured slower) the down writes
      // the up's activation codes over `act`, once, where every up CTA quantizes its rows: the same bytes.
      const bool act_codes = hc_prompt8::up_codes();
      d.act_codes = act_codes;
      // GitHub #958, round 3: the norm launch just before it on `stream` lets it start early (the wide form
      // loads its first weight stages during the norm's last CTAs); it waits for that launch before
      // reading the codes.
      d.dependent = g_down_dependent.load(std::memory_order_relaxed);
      if (!hc_prompt8::launch_down(eight_bit, d, stream)) {
        fn_set_error("fn_hc_mix: the 8-bit down product refused its call");
        return -1;
      }
      if (!launched("fn_hc_mix: down and activation (8-bit)")) {
        return -1;
      }
      hc_prompt8::Up u;
      u.act = act;
      u.rows = n;
      u.hidden = g.hidden;
      u.rank = g.hc_rank;
      u.w_codes = static_cast<const uint8_t *>(int8 ? w.mix_up_int8 : w.mix_up.data);
      u.w_scales = int8 ? static_cast<const void *>(static_cast<const uint8_t *>(w.mix_up_int8) +
                                                    hc_prompt8::int8_scales_offset(width, g.hc_rank))
                        : static_cast<const void *>(fp8_scales(w.mix_up));
      if (rebuild) {
        // GitHub #958: the normed rows rebuilt from the residual as the norm left it.
        u.residual = wave_inject != nullptr ? wave_inject->residual + static_cast<std::int64_t>(first) * width : in;
        u.inv_rms = inv_rms;
        u.norm_w = static_cast<const __nv_bfloat16 *>(w.hc_norm);
      } else {
        u.normed = normed;
        // The route before GitHub #958 (fn_hc_set_row_norm off): its runs of whole tiles too.
        u.whole_runs = !g_row_norm.load(std::memory_order_relaxed);
      }
      u.inject_part = with_inject ? inject_part : nullptr;
      u.x = out;
      u.inj = out_inj;
      if (x_codes) {
        u.x_codes = mix_codes->x.codes + static_cast<std::int64_t>(first) * g.hidden;
        u.x_scales = mix_codes->x.scales + first;
        u.x_partials = inv_rms + static_cast<std::size_t>(wave) * g.streams;
        u.x_partial_bytes = partial_room;
      }
      // GitHub #958, round 4: the down's codes, on the route's tile (the device's where it names none; a call
      // that writes x's codes, or runs whole runs, on 64 rows).
      u.act_codes = act_codes;
      const hc_prompt8::UpForm up_form = hc_prompt8::up_form();
      u.tile_rows = !act_codes || x_codes || u.whole_runs ? 0
                    : up_form == hc_prompt8::UpForm::Codes64 ? 64
                    : up_form == hc_prompt8::UpForm::Codes128 ? 128
                                                              : 0;
      u.inject_tail = up_form == hc_prompt8::UpForm::Auto;
      // The down launch just before it on `stream` lets it start early (its first weights load
      // during the down launch's last CTAs); it waits for that launch before reading act.
      u.dependent = true;
      if (!hc_prompt8::launch_up(eight_bit, u, stream)) {
        fn_set_error("fn_hc_mix: the 8-bit up product refused its call");
        return -1;
      }
      if (!launched("fn_hc_mix: up and reduce (8-bit)")) {
        return -1;
      }
      continue;
    }
    if (x_codes) {
      fn_set_error("fn_hc_mix: x's FP8 activations on a wave off the 8-bit products");
      return -1;
    }
    if (prefill_products(g, w, n)) {
      // GitHub #879: the two products with the activation and the reduce in their epilogues.
      hc_prefill::launch_down(normed, n, g.hc_rank, width, static_cast<const uint8_t *>(w.mix_down.data),
                              fp8_scales(w.mix_down), g.streams, act, stream);
      if (!launched("fn_hc_mix: down and activation (prefill)")) {
        return -1;
      }
      hc_prefill::launch_up(act, n, g.hidden, g.hc_rank, static_cast<const uint8_t *>(w.mix_up.data),
                            fp8_scales(w.mix_up), normed, with_inject ? inject_part : nullptr, out, out_inj, stream);
      if (!launched("fn_hc_mix: up and reduce (prefill)")) {
        return -1;
      }
      continue;
    }
    if (fn_linear(w.mix_down, normed, n, down, false, scratch, stream) != 0) {
      return -1;
    }
    const std::int64_t down_count = static_cast<std::int64_t>(n) * g.hc_rank;
    hc_down_activation<<<static_cast<uint32_t>((down_count + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
        down, act, down_count, static_cast<float>(g.streams));
    if (!launched("fn_hc_mix: activation")) {
      return -1;
    }
    if (fn_linear(w.mix_up, act, n, up, false, scratch, stream) != 0) {
      return -1;
    }
    hc_reduce<<<n, kThreads, 0, stream>>>(up, normed, with_inject ? inject_part : nullptr, out, out_inj, g.streams,
                                           g.hidden);
    if (!launched("fn_hc_mix: reduce")) {
      return -1;
    }
  }
  if (mix_codes != nullptr) mix_codes->written = x_codes;
  return 0;
}

}  // namespace

int32_t fn_hc_inject(const Geometry &g, const void *y, const float *inj, int32_t rows, void *hidden,
                     cudaStream_t stream) {
  if (y == nullptr || inj == nullptr || hidden == nullptr || rows <= 0) {
    fn_set_error("fn_hc_inject: null operand or no rows");
    return -1;
  }
  const std::int64_t count = static_cast<std::int64_t>(rows) * g.residual_width();
  hc_inject_kernel<<<static_cast<uint32_t>((count + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
      static_cast<const __nv_bfloat16 *>(y), inj, static_cast<__nv_bfloat16 *>(hidden), g.streams,
      g.hidden, count);
  return launched("fn_hc_inject") ? 0 : -1;
}

}  // namespace ignis::flash_next
