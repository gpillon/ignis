// The decode-time GEMV of Flash-Next's GDN layer: today's kernels against candidate kernels --
// OURS, and NOT a CTest test (a timing is a finding, not a pass/fail; docs/agents/testing.md).
// Phase 1 of the decode GEMV experiment: the product path is untouched, every candidate lives here.
//
// The layer's two projections at decode widths (1, 3 and 8 rows) over FP8 row-scale weights
// (flash-next-layout.md 6.1) of the real shapes: the grouped qkv | z | a | b GEMV (10240 + 6144 +
// 48 + 48 outputs over 2560 inputs, ignis_fp8_linear_grouped) and the out projection (2560 outputs
// over 6144 inputs, ignis_fp8_linear). Synthetic weights in the real format (Gaussian codes, BF16
// row scales), 36 layers of DISTINCT weights (~2.09 GB, over 20x the L2) so every call streams
// its weights from DRAM, and a warm mode that repeats layer 0's weights to show the L2-resident
// bound. One CUDA graph of 36 calls per (candidate, projection, rows, mode); the replays of all
// graphs are interleaved and each median is divided by 36. A candidate that needs its activations
// in another format runs its pre-pass inside the same graph, before each call (its own time is
// printed apart: in the round it would fold into the kernel that writes the activations).
//
// Candidates (the numerics' `same` column says which are bit-identical to today):
//   today        the product's kernels through their public entry points, the GEMV route's paired
//                form off (ignis_fp8_linear_set_paired(0)): the one-row kernels
//   paired       the same entry points with the paired form on, the product's default: cc-r2
//                integrated (fp8_gemv_rows.cuh), the loads held up front a batch at a time by
//                __syncwarp
//   cc-unroll    CUDA cores, today's lane mapping and math: a warp per output, the row's loads all
//                issued before the first FMA, tokens fixed at compile time, the segment table read
//                from the grid constants (today's is copied to local memory by every thread)
//   cc-r2        two outputs per warp sharing each activation load, today's math and order
//   cc-r2-fh     two outputs per warp, the products as FHFMA.BF16 (fp32 accumulator, BF16 operands,
//                one rounding: the same bits as today's FFMA) on the activations as stored
//   cc-r4-fh     four outputs per warp, FHFMA.BF16
//   cc-*-p       the same kernels on a persistent grid (resident CTAs only, a warp loops)
//   cc-chain     cc-r2-fh with a different fixed order: 4 / 2 / 2 partial sums per lane at 1 / 3 / 8
//                rows, added pairwise before today's butterfly (not bit-identical, same precision)
//   tc-bf16-*    BF16 tensor cores (m16n8k16, fp32 accumulate): the codes widened to BF16 exactly
//                in registers, the BF16 activations as stored, the rows padded to 16
//   tc-f16-*     FP16 tensor cores: codes widened to FP16 exactly; activations to FP16 under a
//                per-row power-of-two scale by a pre-pass (exact unless |x| < 2^-28 of the row max)
//   tc-fp8-*     E4M3 tensor cores (m16n8k32 kind::f8f6f4, fp32 accumulate) on the codes as
//                stored; activations quantized to E4M3 per row (scale amax / 448) by a pre-pass
//   tc-fp8x2-*   the same with each activation split in two E4M3 terms, x / s = hi + lo / 16: two
//                MMAs per tile, close to BF16's precision
//   -a / -b      two tilings: (a) a warp per 8 outputs over all inputs (grouped), the inputs split
//                over 4 warps (out); (b) the inputs split over 4 (grouped) and 8 (out) warps
//
// Numerics (on 4 layers, fresh activations of realistic scale: N(0, 1), every 97th channel x12):
// against today's output, bit-identical yes/no (the BF16 outputs, and the fp32 outputs of the
// y_f32 flag bit for bit, which BF16 rounding cannot hide), the share of outputs that differ, the
// largest BF16 distance in ulps, max and mean |difference|, and the largest relative difference over outputs at
// least 1/64 of the reference's RMS; against an fp64 evaluation of the same products, the error of
// the fp32 result in units of 2^-24 of the sum of |products| (the accumulation's own error, today's
// included). Downstream: the layer's gated norm on the candidate's z (and a fixed recurrence
// output), then the candidate's out projection on that: the distance after the norm and at the
// layer's output.
//
//   ignis_kernel_flash_next_gemv_bench [--replays 25] [--rows 1|3|8] [--only name,name] [--layers 36]
//
// VRAM ~2.2 GB (the 36 layers' weights). Timing wants the card to itself.

#include "image/image_mma.cuh"

#include "ignis_fp8_linear.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <type_traits>
#include <vector>

namespace {

#define CUDA_OK(expr)                                                                            \
  do {                                                                                           \
    const cudaError_t status_ = (expr);                                                          \
    if (status_ != cudaSuccess) {                                                                \
      std::fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(status_));                     \
      std::exit(1);                                                                              \
    }                                                                                            \
  } while (0)

constexpr int kHidden = 2560;      // the grouped projection's inputs, the out projection's outputs
constexpr int kValueWidth = 6144;  // z's outputs, the out projection's inputs
constexpr int kHeadDim = 128;
constexpr int kMaxTok = 8;
constexpr int kSegCount = 4;
constexpr int kSegRows[kSegCount] = {10240, 6144, 48, 48};
constexpr int kGroupedRows = 10240 + 6144 + 48 + 48;
constexpr int kNumLayers = 4;  // layers the numerics walk

int g_sms = 0;

// ---- the weights ----------------------------------------------------------------------------

std::size_t scale_offset(std::size_t rows, std::size_t cols) { return (rows * cols + 255) / 256 * 256; }
std::size_t payload_bytes(std::size_t rows, std::size_t cols) { return scale_offset(rows, cols) + rows * 2; }

struct Payload {
  uint8_t *codes = nullptr;  // the payload's start: codes, padding, BF16 scales
  const __nv_bfloat16 *scales = nullptr;
  int rows = 0;
  int cols = 0;
};

struct Layer {
  Payload seg[kSegCount];
  Payload out;
};

// A launch's weights as the bench's kernels read them: up to four row-scale linears of one input,
// their outputs one after another (one segment for the out projection).
struct Segs {
  const uint8_t *codes[kSegCount];
  const __nv_bfloat16 *scales[kSegCount];
  void *y[kSegCount];
  int first[kSegCount + 1];
  int rows[kSegCount];
  int count;
};

Segs grouped_segs(const Layer &l, void *const (&y)[kSegCount]) {
  Segs s{};
  s.count = kSegCount;
  int at = 0;
  for (int i = 0; i < kSegCount; ++i) {
    s.codes[i] = l.seg[i].codes;
    s.scales[i] = l.seg[i].scales;
    s.y[i] = y[i];
    s.rows[i] = l.seg[i].rows;
    s.first[i] = at;
    at += l.seg[i].rows;
  }
  s.first[kSegCount] = at;
  return s;
}

Segs out_segs(const Layer &l, void *y) {
  Segs s{};
  s.count = 1;
  s.codes[0] = l.out.codes;
  s.scales[0] = l.out.scales;
  s.y[0] = y;
  s.rows[0] = l.out.rows;
  s.first[0] = 0;
  s.first[1] = l.out.rows;
  return s;
}

__device__ __forceinline__ uint32_t hash32(uint32_t a, uint32_t b) {
  uint32_t x = a * 0x9E3779B9u ^ (b + 0x7F4A7C15u);
  x ^= x >> 16;
  x *= 0x7FEB352Du;
  x ^= x >> 15;
  x *= 0x846CA68Bu;
  x ^= x >> 16;
  return x;
}

__device__ __forceinline__ float gauss(uint32_t seed, uint64_t i) {
  const uint32_t lo = static_cast<uint32_t>(i), hi = static_cast<uint32_t>(i >> 32);
  const uint32_t h1 = hash32(seed ^ (hi * 0x85EBCA6Bu), 2 * lo), h2 = hash32(seed ^ (hi * 0x85EBCA6Bu), 2 * lo + 1);
  const float u1 = (static_cast<float>(h1 >> 8) + 1.0f) * (1.0f / 16777217.0f);
  const float u2 = static_cast<float>(h2 >> 8) * (1.0f / 16777216.0f);
  return sqrtf(-2.0f * logf(u1)) * cospif(2.0f * u2);
}

// E4M3 codes of N(0, 112^2), saturated to +-448: a row's largest |code| lands near 400-448, as a
// row-scale quantizer's would. n16: groups of 16 codes.
__global__ void fill_codes_kernel(uint8_t *codes, std::size_t n16, uint32_t seed) {
  for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n16;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    uint32_t q[4];
    for (int j = 0; j < 4; ++j) {
      float f[4];
      for (int k = 0; k < 4; ++k) f[k] = 112.0f * gauss(seed, i * 16 + 4 * j + k);
      const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(f[0], f[1]), __NV_SATFINITE, __NV_E4M3);
      const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(f[2], f[3]), __NV_SATFINITE, __NV_E4M3);
      q[j] = lo | (hi << 16);
    }
    reinterpret_cast<uint4 *>(codes)[i] = make_uint4(q[0], q[1], q[2], q[3]);
  }
}

// BF16 row scales of 1.2e-4 .. 1.8e-4: outputs of order one for activations of order one.
__global__ void fill_scales_kernel(__nv_bfloat16 *scales, int rows, uint32_t seed) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r < rows) scales[r] = __float2bfloat16_rn(1.2e-4f + static_cast<float>(hash32(seed, r) % 61u) * 1e-6f);
}

// BF16 values of N(0, sigma^2) with every 97th channel of a row 12x larger (outlier channels);
// `bias` is added before the rounding (the norm weight's 1 + N(0, 0.1^2)).
__global__ void fill_bf16_kernel(__nv_bfloat16 *x, int n, int cols, uint32_t seed, float sigma, float bias, int outliers) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float gain = outliers && (i % cols) % 97 == 0 ? 12.0f : 1.0f;
  x[i] = __float2bfloat16_rn(bias + sigma * gain * gauss(seed, static_cast<uint64_t>(i)));
}

void fill_payload(Payload &p, uint32_t seed) {
  const std::size_t n16 = static_cast<std::size_t>(p.rows) * p.cols / 16;
  fill_codes_kernel<<<1024, 256>>>(p.codes, n16, seed);
  CUDA_OK(cudaGetLastError());
  fill_scales_kernel<<<(p.rows + 255) / 256, 256>>>(const_cast<__nv_bfloat16 *>(p.scales), p.rows, seed + 7);
  CUDA_OK(cudaGetLastError());
}

void fill_bf16(void *x, int n, int cols, uint32_t seed, float sigma, float bias = 0.0f, bool outliers = true) {
  fill_bf16_kernel<<<(n + 255) / 256, 256>>>(static_cast<__nv_bfloat16 *>(x), n, cols, seed, sigma, bias, outliers ? 1 : 0);
  CUDA_OK(cudaGetLastError());
}

// ---- device helpers -------------------------------------------------------------------------

struct SegView {
  const uint8_t *codes;
  const __nv_bfloat16 *scales;
  void *y;
  int rows;
  int r;  // the output's row within its segment
};

// The segment of launch row `row`, by constant indices only (no copy of the table to local memory).
__device__ __forceinline__ SegView seg_of(const Segs &s, int row) {
  SegView v{s.codes[0], s.scales[0], s.y[0], s.rows[0], row};
#pragma unroll
  for (int j = 1; j < kSegCount; ++j) {
    if (j < s.count && row >= s.first[j]) v = SegView{s.codes[j], s.scales[j], s.y[j], s.rows[j], row - s.first[j]};
  }
  return v;
}

__device__ __forceinline__ uint32_t word(const uint4 &v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

__device__ __forceinline__ uint32_t xor4(const uint4 &v) { return v.x ^ v.y ^ v.z ^ v.w; }

// Zero, never written: opaque to NVVM and ptxas. ptxas sinks each load to its first use, leaving one
// or two 16-byte loads per lane in flight (today's GEMV compiles that way too: one per loop trip).
// A batch's first operands are xored with (xor of every word the batch loaded) & c_zero, so its first
// FMA or MMA needs every load of the batch and they all issue first. The values are unchanged.
__constant__ uint32_t c_zero;

// Two E4M3 codes (the low 16 bits) to fp32, as today's GEMV converts them (exact).
__device__ __forceinline__ float2 e4m3x2_to_float2(uint32_t v) {
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v & 0xFFFFu), __NV_E4M3);
  return __half22float2(*reinterpret_cast<const __half2 *>(&h));
}

__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2(uint32_t v) {
  const float2 f = e4m3x2_to_float2(v);
  const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);  // exact: E4M3 fits BF16
  return *reinterpret_cast<const uint32_t *>(&b);
}

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t v) {
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v & 0xFFFFu), __NV_E4M3);
  return static_cast<uint32_t>(h.x) | (static_cast<uint32_t>(h.y) << 16);
}

__device__ __forceinline__ float2 bf16x2_to_float2(uint32_t v) {
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&v));
}

// c + a.lo * b.lo (or .hi) of two BF16 pairs with one fp32 rounding (FHFMA.BF16, sm_100+): the
// product of two BF16 values is exact in fp32, so this is fmaf(float(a), float(b), c) to the bit.
__device__ __forceinline__ float fma_bf16_lo(uint32_t a, uint32_t b, float c) {
  float d;
  asm("{.reg .b16 al, ah, bl, bh;\n mov.b32 {al, ah}, %1;\n mov.b32 {bl, bh}, %2;\n fma.rn.f32.bf16 %0, al, bl, %3;}\n"
      : "=f"(d)
      : "r"(a), "r"(b), "f"(c));
  return d;
}

__device__ __forceinline__ float fma_bf16_hi(uint32_t a, uint32_t b, float c) {
  float d;
  asm("{.reg .b16 al, ah, bl, bh;\n mov.b32 {al, ah}, %1;\n mov.b32 {bl, bh}, %2;\n fma.rn.f32.bf16 %0, ah, bh, %3;}\n"
      : "=f"(d)
      : "r"(a), "r"(b), "f"(c));
  return d;
}

// Today's butterfly (moe_common.cuh warp_sum), the same xor order.
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
  return v;
}

__device__ __forceinline__ void mma_f16_f32(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// ---- the CUDA-core candidates ---------------------------------------------------------------
//
// Lane l of the warp holding an output sums its chunks of 16 codes c = l, l + 32, ... in that
// order, the 16 products of a chunk in order, then today's butterfly; the output is
// scale * sum, rounded once. That is today's order for every output (fp8_linear.cu gemv_row), so
// with CHAINS == 1 the result is today's to the bit whatever R, U, MATH and the grid. R outputs
// per warp share each activation load; U chunks of every row are loaded before their first FMA.
// MATH 0: today's conversion (codes to fp32) and FFMA; MATH 1: codes to BF16 pairs and FHFMA.BF16
// on the activations' BF16 pairs as stored. CHAINS > 1 (cc-chain): element e of a chunk goes to
// partial sum e % CHAINS, the partials added pairwise before the butterfly: another fixed order.
constexpr int kCcThreads = 64;  // two warps a CTA: the out projection's 640..2560 warps spread over every SM

template <int TOK, int R, int CHUNKS, int U, int MATH, int CHAINS>
__global__ void __launch_bounds__(kCcThreads) cc_kernel(const __nv_bfloat16 *__restrict__ x, const __grid_constant__ Segs s,
                                                 int y_f32) {
  static_assert(CHAINS == 1 || CHAINS == 2 || CHAINS == 4, "1, 2 or 4 partial sums");
  static_assert(R * TOK <= 32, "a lane per output and token");
  constexpr int kCols = CHUNKS * 512;
  const int lane = threadIdx.x & 31;
  const int per_block = blockDim.x >> 5;
  const int units = s.first[s.count] / R;
  const uint32_t zero = c_zero;
  for (int unit = blockIdx.x * per_block + (threadIdx.x >> 5); unit < units; unit += gridDim.x * per_block) {
    const SegView v = seg_of(s, unit * R);  // R divides every segment's rows
    const uint4 *wp = reinterpret_cast<const uint4 *>(v.codes + static_cast<std::size_t>(v.r) * kCols) + lane;
    float acc[R][TOK][CHAINS];
#pragma unroll
    for (int rr = 0; rr < R; ++rr)
#pragma unroll
      for (int t = 0; t < TOK; ++t)
#pragma unroll
        for (int q = 0; q < CHAINS; ++q) acc[rr][t][q] = 0.0f;
#pragma unroll
    for (int j0 = 0; j0 < CHUNKS; j0 += U) {
      uint4 raw[U][R];
#pragma unroll
      for (int jj = 0; jj < U; ++jj)
#pragma unroll
        for (int rr = 0; rr < R; ++rr)
          if (j0 + jj < CHUNKS) raw[jj][rr] = __ldcs(wp + rr * (kCols / 16) + 32 * (j0 + jj));
      uint32_t f = 0;
#pragma unroll
      for (int jj = 0; jj < U; ++jj)
#pragma unroll
        for (int rr = 0; rr < R; ++rr)
          if (j0 + jj < CHUNKS) f ^= xor4(raw[jj][rr]);
      const uint32_t z = f & zero;
#pragma unroll
      for (int rr = 0; rr < R; ++rr) raw[0][rr].x ^= z;
#pragma unroll
      for (int jj = 0; jj < U; ++jj) {
        if (j0 + jj < CHUNKS) {
          const int c = lane + 32 * (j0 + jj);
          if constexpr (MATH == 0) {
            float2 w[R][8];
#pragma unroll
            for (int rr = 0; rr < R; ++rr)
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                const uint32_t cw = word(raw[jj][rr], i);
                w[rr][2 * i] = e4m3x2_to_float2(cw);
                w[rr][2 * i + 1] = e4m3x2_to_float2(cw >> 16);
              }
#pragma unroll
            for (int t = 0; t < TOK; ++t) {
              const uint4 *xr = reinterpret_cast<const uint4 *>(x + static_cast<std::size_t>(t) * kCols) + 2 * c;
              const uint4 x0 = __ldg(xr), x1 = __ldg(xr + 1);
#pragma unroll
              for (int p = 0; p < 8; ++p) {
                const float2 a = bf16x2_to_float2(word(p < 4 ? x0 : x1, p & 3));
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                  float &e0 = acc[rr][t][(2 * p) % CHAINS];
                  e0 = fmaf(w[rr][p].x, a.x, e0);
                  float &e1 = acc[rr][t][(2 * p + 1) % CHAINS];
                  e1 = fmaf(w[rr][p].y, a.y, e1);
                }
              }
            }
          } else {
            uint32_t w[R][8];
#pragma unroll
            for (int rr = 0; rr < R; ++rr)
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                const uint32_t cw = word(raw[jj][rr], i);
                w[rr][2 * i] = e4m3x2_to_bf16x2(cw);
                w[rr][2 * i + 1] = e4m3x2_to_bf16x2(cw >> 16);
              }
#pragma unroll
            for (int t = 0; t < TOK; ++t) {
              const uint4 *xr = reinterpret_cast<const uint4 *>(x + static_cast<std::size_t>(t) * kCols) + 2 * c;
              const uint4 x0 = __ldg(xr), x1 = __ldg(xr + 1);
#pragma unroll
              for (int p = 0; p < 8; ++p) {
                const uint32_t xw = word(p < 4 ? x0 : x1, p & 3);
#pragma unroll
                for (int rr = 0; rr < R; ++rr) {
                  float &e0 = acc[rr][t][(2 * p) % CHAINS];
                  e0 = fma_bf16_lo(w[rr][p], xw, e0);
                  float &e1 = acc[rr][t][(2 * p + 1) % CHAINS];
                  e1 = fma_bf16_hi(w[rr][p], xw, e1);
                }
              }
            }
          }
        }
      }
    }
    float out = 0.0f;
#pragma unroll
    for (int rr = 0; rr < R; ++rr)
#pragma unroll
      for (int t = 0; t < TOK; ++t) {
        float sum = acc[rr][t][0];
        if constexpr (CHAINS == 2) sum = acc[rr][t][0] + acc[rr][t][1];
        if constexpr (CHAINS == 4) sum = (acc[rr][t][0] + acc[rr][t][1]) + (acc[rr][t][2] + acc[rr][t][3]);
        sum = warp_sum(sum);
        out = lane == rr * TOK + t ? sum : out;
      }
    if (lane < R * TOK) {
      const int rr = lane / TOK;
      const int t = lane - rr * TOK;
      const int row = v.r + rr;
      const float val = out * __bfloat162float(v.scales[row]);
      const std::size_t at = static_cast<std::size_t>(t) * v.rows + row;
      if (y_f32) {
        static_cast<float *>(v.y)[at] = val;
      } else {
        static_cast<__nv_bfloat16 *>(v.y)[at] = __float2bfloat16_rn(val);
      }
    }
  }
}

constexpr int cc_batch(int r, int chunks) { return r == 1 ? chunks : r == 2 ? (chunks <= 6 ? chunks : 6) : (chunks <= 6 ? chunks : 4); }

template <int TOK, int R, int CHUNKS, int MATH, int CHAINS, bool PERSIST>
void cc_launch(const Segs &s, const void *x, int y_f32, cudaStream_t st) {
  constexpr int U = cc_batch(R, CHUNKS);
  auto *kernel = cc_kernel<TOK, R, CHUNKS, U, MATH, CHAINS>;
  const int units = s.first[s.count] / R;
  constexpr int kWarps = kCcThreads / 32;
  int blocks = (units + kWarps - 1) / kWarps;
  if (PERSIST) {
    static int resident = 0;  // per instantiation, set on the first (uncaptured) call
    if (resident == 0) {
      int per_sm = 0;
      CUDA_OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kCcThreads, 0));
      resident = std::max(1, per_sm) * g_sms;
    }
    blocks = std::min(blocks, resident);
  }
  kernel<<<blocks, kCcThreads, 0, st>>>(static_cast<const __nv_bfloat16 *>(x), s, y_f32);
}

// ---- the tensor-core candidates -------------------------------------------------------------
//
// The rows (tokens) are the MMA's M, padded to 16; eight weight outputs are its N; a thread
// (g = lane / 4, t4 = lane % 4) holds 16 consecutive inputs [k0 + 16 t4, +16) of weight row g and of
// token g, and both operands map the instruction's k slots onto those 16 inputs the same way, so
// each MMA sums whole products of matching inputs (any bijection of k is the same dot product).
// BF16 / F16 (m16n8k16): step s4 takes inputs 4 s4 + {0, 1} as k 2 t4 + {0, 1} and 4 s4 + {2, 3}
// as k 2 t4 + 8 + {0, 1}. E4M3 (m16n8k32): step s2 takes 8 s2 + {0..3} and 8 s2 + {4..7}. A CTA is
// WG groups of KSPLIT warps; a group owns TILES x 8 outputs and its warps split the inputs, their
// partial sums added in warp order through shared memory. U blocks of 64 inputs are loaded before
// their first MMA. Every order is fixed: deterministic, not today's bits.
enum TcMode { kTcBf16 = 0, kTcF16 = 1, kTcFp8 = 2, kTcFp8x2 = 3 };

template <int MODE, int TOK, int COLS, int TILES, int KSPLIT, int WG, int U>
__global__ void __launch_bounds__(WG * KSPLIT * 32) tc_kernel(const uint8_t *__restrict__ xa, const float *__restrict__ xs,
                                                              const __grid_constant__ Segs s, int y_f32) {
  constexpr int kBlocks = COLS / 64 / KSPLIT;
  static_assert(COLS % (64 * KSPLIT) == 0 && kBlocks % U == 0, "whole batches of 64 inputs per warp");
  constexpr bool kWide = MODE == kTcBf16 || MODE == kTcF16;  // 16-bit activations
  constexpr int kXBytes = kWide ? 2 : 1;
  constexpr int kXVec = kWide ? 2 : 1;  // 16-byte loads of one plane's activations per block
  constexpr int kPlanes = MODE == kTcFp8x2 ? 2 : 1;
  constexpr int kRed = KSPLIT > 1 ? WG * KSPLIT * kPlanes * TILES * 64 : 1;
  __shared__ float red[kRed];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int grp = warp / KSPLIT;
  const int ks = warp - grp * KSPLIT;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int groups = s.first[s.count] / (8 * TILES);
  const int rg = blockIdx.x * WG + grp;
  const bool active = rg < groups;
  const bool live = g < TOK;
  const int k0 = ks * kBlocks * 64 + 16 * t4;
  SegView v[TILES];
  const uint8_t *wrow[TILES];
#pragma unroll
  for (int i = 0; i < TILES; ++i) {
    v[i] = seg_of(s, active ? (rg * TILES + i) * 8 : 0);  // 8 divides every segment's rows
    wrow[i] = v[i].codes + static_cast<std::size_t>(v[i].r + g) * COLS + k0;
  }
  const uint8_t *xrow = xa + (static_cast<std::size_t>(live ? g : 0) * COLS + k0) * kXBytes;
  const uint32_t zero = c_zero;
  float d[kPlanes][TILES][4];
#pragma unroll
  for (int p = 0; p < kPlanes; ++p)
#pragma unroll
    for (int i = 0; i < TILES; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) d[p][i][j] = 0.0f;
  if (active) {
#pragma unroll 1
    for (int b0 = 0; b0 < kBlocks; b0 += U) {
      uint4 wv[U][TILES];
      uint4 xv[U][kPlanes][kXVec];
#pragma unroll
      for (int u = 0; u < U; ++u) {
#pragma unroll
        for (int i = 0; i < TILES; ++i) wv[u][i] = __ldcs(reinterpret_cast<const uint4 *>(wrow[i] + 64 * (b0 + u)));
#pragma unroll
        for (int p = 0; p < kPlanes; ++p)
#pragma unroll
          for (int q = 0; q < kXVec; ++q) {
            const uint4 *xp = reinterpret_cast<const uint4 *>(xrow + static_cast<std::size_t>(p) * kMaxTok * COLS +
                                                              64 * (b0 + u) * kXBytes) + q;
            xv[u][p][q] = live ? __ldg(xp) : make_uint4(0u, 0u, 0u, 0u);
          }
      }
      uint32_t f = 0;
#pragma unroll
      for (int u = 0; u < U; ++u) {
#pragma unroll
        for (int i = 0; i < TILES; ++i) f ^= xor4(wv[u][i]);
#pragma unroll
        for (int p = 0; p < kPlanes; ++p)
#pragma unroll
          for (int q = 0; q < kXVec; ++q) f ^= xor4(xv[u][p][q]);
      }
      const uint32_t z = f & zero;
#pragma unroll
      for (int i = 0; i < TILES; ++i) wv[0][i].x ^= z;
#pragma unroll
      for (int p = 0; p < kPlanes; ++p) xv[0][p][0].x ^= z;
#pragma unroll
      for (int u = 0; u < U; ++u) {
        if constexpr (kWide) {
#pragma unroll
          for (int s4 = 0; s4 < 4; ++s4) {
            const uint32_t a[4] = {word(xv[u][0][s4 >> 1], (2 * s4) & 3), 0u, word(xv[u][0][s4 >> 1], (2 * s4 + 1) & 3), 0u};
#pragma unroll
            for (int i = 0; i < TILES; ++i) {
              const uint32_t cw = word(wv[u][i], s4);
              if constexpr (MODE == kTcBf16) {
                const uint32_t b[2] = {e4m3x2_to_bf16x2(cw), e4m3x2_to_bf16x2(cw >> 16)};
                ignis_image::mma_bf16_f32(d[0][i], a, b);
              } else {
                const uint32_t b[2] = {e4m3x2_to_f16x2(cw), e4m3x2_to_f16x2(cw >> 16)};
                mma_f16_f32(d[0][i], a, b);
              }
            }
          }
        } else {
#pragma unroll
          for (int s2 = 0; s2 < 2; ++s2) {
#pragma unroll
            for (int p = 0; p < kPlanes; ++p) {
              const uint32_t a[4] = {word(xv[u][p][0], 2 * s2), 0u, word(xv[u][p][0], 2 * s2 + 1), 0u};
#pragma unroll
              for (int i = 0; i < TILES; ++i) {
                const uint32_t b[2] = {word(wv[u][i], 2 * s2), word(wv[u][i], 2 * s2 + 1)};
                ignis_image::mma_e4m3_f32(d[p][i], a, b);
              }
            }
          }
        }
      }
    }
  }
  // d[.][i][0..1]: token g, outputs 2 t4 and 2 t4 + 1 of tile i (d[2..3] are the padded tokens).
  float r0[kPlanes][TILES], r1[kPlanes][TILES];
#pragma unroll
  for (int p = 0; p < kPlanes; ++p)
#pragma unroll
    for (int i = 0; i < TILES; ++i) {
      r0[p][i] = d[p][i][0];
      r1[p][i] = d[p][i][1];
    }
  if constexpr (KSPLIT > 1) {
    const auto at = [&](int k, int p, int i) { return (((grp * KSPLIT + k) * kPlanes + p) * TILES + i) * 64 + 2 * lane; };
#pragma unroll
    for (int p = 0; p < kPlanes; ++p)
#pragma unroll
      for (int i = 0; i < TILES; ++i) {
        red[at(ks, p, i)] = r0[p][i];
        red[at(ks, p, i) + 1] = r1[p][i];
      }
    __syncthreads();
    if (ks != 0) return;
#pragma unroll
    for (int p = 0; p < kPlanes; ++p)
#pragma unroll
      for (int i = 0; i < TILES; ++i) {
        float a0 = red[at(0, p, i)], a1 = red[at(0, p, i) + 1];
#pragma unroll
        for (int k = 1; k < KSPLIT; ++k) {
          a0 += red[at(k, p, i)];
          a1 += red[at(k, p, i) + 1];
        }
        r0[p][i] = a0;
        r1[p][i] = a1;
      }
  }
  if (!active || !live) return;
  const float xsc = MODE == kTcBf16 ? 1.0f : xs[g];
#pragma unroll
  for (int i = 0; i < TILES; ++i) {
    const int row = v[i].r + 2 * t4;
    float a0 = r0[0][i], a1 = r1[0][i];
    if constexpr (kPlanes == 2) {
      a0 = fmaf(r0[1][i], 0.0625f, a0);
      a1 = fmaf(r1[1][i], 0.0625f, a1);
    }
    if constexpr (MODE != kTcBf16) {
      a0 *= xsc;
      a1 *= xsc;
    }
    const float y0 = a0 * __bfloat162float(v[i].scales[row]);
    const float y1 = a1 * __bfloat162float(v[i].scales[row + 1]);
    const std::size_t at = static_cast<std::size_t>(g) * v[i].rows + row;
    if (y_f32) {
      *reinterpret_cast<float2 *>(static_cast<float *>(v[i].y) + at) = make_float2(y0, y1);
    } else {
      *reinterpret_cast<__nv_bfloat162 *>(static_cast<__nv_bfloat16 *>(v[i].y) + at) = __floats2bfloat162_rn(y0, y1);
    }
  }
}

template <int MODE, int TOK, int COLS, int TILES, int KSPLIT, int WG, int U>
void tc_launch(const Segs &s, const void *xa, const float *xs, int y_f32, cudaStream_t st) {
  const int groups = s.first[s.count] / (8 * TILES);
  const int ctas = (groups + WG - 1) / WG;
  tc_kernel<MODE, TOK, COLS, TILES, KSPLIT, WG, U><<<ctas, WG * KSPLIT * 32, 0, st>>>(static_cast<const uint8_t *>(xa), xs, s,
                                                                                     y_f32);
}

// The activations of a tc-f16 / tc-fp8 / tc-fp8x2 candidate, one CTA per token: the row's amax,
// then FP16 under the power of two that brings amax into [2^13, 2^14) (xs = its inverse), or E4M3
// under s = amax / 448 (xs = s), or two E4M3 planes: hi = e4m3(x / s), lo = e4m3(16 (x / s - hi)),
// the second at kMaxTok * cols bytes.
template <int MODE>
__global__ void __launch_bounds__(256) prep_kernel(const __nv_bfloat16 *__restrict__ x, int cols, uint8_t *__restrict__ xa,
                                                   float *__restrict__ xs) {
  __shared__ float part[8];
  __shared__ float scale_sh;
  const int t = blockIdx.x;
  const uint4 *row = reinterpret_cast<const uint4 *>(x + static_cast<std::size_t>(t) * cols);
  const int chunks = cols / 8;
  float m = 0.0f;
  for (int c = threadIdx.x; c < chunks; c += blockDim.x) {
    const uint4 v = __ldg(row + c);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = bf16x2_to_float2(word(v, i));
      m = fmaxf(m, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
  if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = m;
  __syncthreads();
  if (threadIdx.x == 0) {
    float amax = 0.0f;
    for (int i = 0; i < static_cast<int>(blockDim.x >> 5); ++i) amax = fmaxf(amax, part[i]);
    float sc;
    if (MODE == kTcF16) {
      sc = 1.0f;
      if (amax > 0.0f) {
        int e;
        frexpf(amax, &e);  // amax in [2^(e-1), 2^e)
        sc = ldexpf(1.0f, 14 - e);
      }
      xs[t] = 1.0f / sc;
    } else {
      sc = amax > 0.0f ? amax / 448.0f : 1.0f;
      xs[t] = sc;
    }
    scale_sh = sc;
  }
  __syncthreads();
  const float sc = scale_sh;
  for (int c = threadIdx.x; c < chunks; c += blockDim.x) {
    const uint4 v = __ldg(row + c);
    const std::size_t at = static_cast<std::size_t>(t) * cols + 8 * c;
    if (MODE == kTcF16) {
      uint32_t h[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = bf16x2_to_float2(word(v, i));
        const __half2 hv = __floats2half2_rn(f.x * sc, f.y * sc);
        h[i] = *reinterpret_cast<const uint32_t *>(&hv);
      }
      *reinterpret_cast<uint4 *>(xa + 2 * at) = make_uint4(h[0], h[1], h[2], h[3]);
    } else {
      uint32_t hi[2], lo[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const float2 f0 = bf16x2_to_float2(word(v, 2 * i)), f1 = bf16x2_to_float2(word(v, 2 * i + 1));
        const float q[4] = {__fdiv_rn(f0.x, sc), __fdiv_rn(f0.y, sc), __fdiv_rn(f1.x, sc), __fdiv_rn(f1.y, sc)};
        const uint32_t h0 = __nv_cvt_float2_to_fp8x2(make_float2(q[0], q[1]), __NV_SATFINITE, __NV_E4M3);
        const uint32_t h1 = __nv_cvt_float2_to_fp8x2(make_float2(q[2], q[3]), __NV_SATFINITE, __NV_E4M3);
        hi[i] = h0 | (h1 << 16);
        if (MODE == kTcFp8x2) {
          const float2 b0 = e4m3x2_to_float2(h0), b1 = e4m3x2_to_float2(h1);
          const uint32_t l0 = __nv_cvt_float2_to_fp8x2(make_float2(16.0f * (q[0] - b0.x), 16.0f * (q[1] - b0.y)),
                                                       __NV_SATFINITE, __NV_E4M3);
          const uint32_t l1 = __nv_cvt_float2_to_fp8x2(make_float2(16.0f * (q[2] - b1.x), 16.0f * (q[3] - b1.y)),
                                                       __NV_SATFINITE, __NV_E4M3);
          lo[i] = l0 | (l1 << 16);
        }
      }
      *reinterpret_cast<uint2 *>(xa + at) = make_uint2(hi[0], hi[1]);
      if (MODE == kTcFp8x2) {
        *reinterpret_cast<uint2 *>(xa + static_cast<std::size_t>(kMaxTok) * cols + at) = make_uint2(lo[0], lo[1]);
      }
    }
  }
}

// ---- references -----------------------------------------------------------------------------

// fp64 over the same products: exact[t][row] = scale * sum_k code * x, cond = scale * sum |...|,
// rows in launch order. A warp per output.
__global__ void exact_kernel(const __nv_bfloat16 *__restrict__ x, int tokens, int cols, const __grid_constant__ Segs s,
                             double *exact, double *cond) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int total = s.first[s.count];
  if (row >= total) return;
  const int lane = threadIdx.x & 31;
  const SegView v = seg_of(s, row);
  const uint8_t *w = v.codes + static_cast<std::size_t>(v.r) * cols;
  const double sc = __bfloat162float(v.scales[v.r]);
  for (int t = 0; t < tokens; ++t) {
    double sum = 0.0, mag = 0.0;
    for (int k = lane; k < cols; k += 32) {
      const __half_raw h = __nv_cvt_fp8_to_halfraw(w[k], __NV_E4M3);
      const double p = static_cast<double>(__half2float(*reinterpret_cast<const __half *>(&h))) *
                       static_cast<double>(__bfloat162float(x[static_cast<std::size_t>(t) * cols + k]));
      sum += p;
      mag += fabs(p);
    }
    for (int m = 16; m > 0; m >>= 1) {
      sum += __shfl_xor_sync(0xFFFFFFFFu, sum, m);
      mag += __shfl_xor_sync(0xFFFFFFFFu, mag, m);
    }
    if (lane == 0) {
      exact[static_cast<std::size_t>(t) * total + row] = sc * sum;
      cond[static_cast<std::size_t>(t) * total + row] = sc * mag;
    }
  }
}

// The GDN layer's gated norm as gdn.cu writes it (gated_norm_kernel): one warp per (token, value
// head), n = bf16(o / sqrt(mean(o^2) + eps)), m = bf16(weight * n), out = bf16(m * sigmoid(z)).
__device__ __forceinline__ float round_bf16(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

__global__ void gated_norm_kernel(const __nv_bfloat16 *__restrict__ o, const __nv_bfloat16 *__restrict__ z,
                                  const __nv_bfloat16 *__restrict__ weight, float eps, __nv_bfloat16 *__restrict__ out,
                                  int32_t units) {
  const int32_t unit = static_cast<int32_t>((blockIdx.x * blockDim.x + threadIdx.x) / 32);
  const int32_t lane = static_cast<int32_t>(threadIdx.x % 32);
  if (unit >= units) return;
  const int64_t at = static_cast<int64_t>(unit) * kHeadDim + lane * 4;
  const uint2 ov = *reinterpret_cast<const uint2 *>(o + at);
  const uint2 zv = *reinterpret_cast<const uint2 *>(z + at);
  const uint2 wv = *reinterpret_cast<const uint2 *>(weight + lane * 4);
  const auto *oh = reinterpret_cast<const __nv_bfloat16 *>(&ov);
  const auto *zh = reinterpret_cast<const __nv_bfloat16 *>(&zv);
  const auto *wh = reinterpret_cast<const __nv_bfloat16 *>(&wv);
  float xv[4];
  float sum = 0.0F;
  for (int32_t i = 0; i < 4; ++i) {
    xv[i] = __bfloat162float(oh[i]);
    sum = fmaf(xv[i], xv[i], sum);
  }
  for (int32_t offset = 16; offset > 0; offset /= 2) sum += __shfl_xor_sync(0xffffffffU, sum, offset);
  const float r = 1.0F / sqrtf(sum / static_cast<float>(kHeadDim) + eps);
  uint2 result;
  auto *rh = reinterpret_cast<__nv_bfloat16 *>(&result);
  for (int32_t i = 0; i < 4; ++i) {
    const float n = round_bf16(xv[i] * r);
    const float m = round_bf16(__bfloat162float(wh[i]) * n);
    const float gate = 1.0F / (1.0F + expf(-__bfloat162float(zh[i])));
    rh[i] = __float2bfloat16_rn(m * gate);
  }
  *reinterpret_cast<uint2 *>(out + at) = result;
}

// ---- the candidates' table ------------------------------------------------------------------

enum class Prep { None, F16, Fp8, Fp8x2 };

using Run = void (*)(const Segs &, const void *xa, const float *xs, int tokens, int y_f32, cudaStream_t, bool out);

template <typename F>
void with_tokens(int tokens, F &&f) {
  switch (tokens) {
  case 1:
    f(std::integral_constant<int, 1>{});
    break;
  case 3:
    f(std::integral_constant<int, 3>{});
    break;
  case 8:
    f(std::integral_constant<int, 8>{});
    break;
  default:
    std::fprintf(stderr, "rows %d: only 1, 3 and 8 are instantiated\n", tokens);
    std::exit(1);
  }
}

// The product's entry points: `today` with the GEMV route's paired form off (the one-row kernels),
// `paired` with it on (the product's default since the decode GEMV's integration).
template <bool PAIRED>
void product_run(const Segs &s, const void *x, const float *, int tokens, int y_f32, cudaStream_t st, bool out) {
  ignis_fp8_linear_set_paired(PAIRED ? 1u : 0u);
  int32_t rc;
  if (out) {
    rc = ignis_fp8_linear(s.codes[0], static_cast<uint32_t>(s.rows[0]), kValueWidth, x, static_cast<uint32_t>(tokens), s.y[0],
                          static_cast<uint32_t>(y_f32), st);
  } else {
    ignis_fp8_segment seg[kSegCount];
    for (int i = 0; i < kSegCount; ++i) seg[i] = {s.codes[i], static_cast<uint32_t>(s.rows[i]), s.y[i]};
    rc = ignis_fp8_linear_grouped(seg, kSegCount, kHidden, x, static_cast<uint32_t>(tokens), static_cast<uint32_t>(y_f32), st);
  }
  if (rc != 0) {
    std::fprintf(stderr, "the product's GEMV: %s\n", ignis_fp8_linear_last_error());
    std::exit(1);
  }
}

template <int R, int MATH, int C1, int C3, int C8, bool PERSIST>
void cc_run(const Segs &s, const void *xa, const float *, int tokens, int y_f32, cudaStream_t st, bool out) {
  with_tokens(tokens, [&](auto tk) {
    constexpr int TOK = decltype(tk)::value;
    constexpr int CH = TOK == 1 ? C1 : (TOK == 3 ? C3 : C8);
    if (out) {
      cc_launch<TOK, R, kValueWidth / 512, MATH, CH, PERSIST>(s, xa, y_f32, st);
    } else {
      cc_launch<TOK, R, kHidden / 512, MATH, CH, PERSIST>(s, xa, y_f32, st);
    }
  });
}

// G*: the grouped projection's tiling, O*: the out projection's (TILES, KSPLIT, WG, U).
template <int MODE, int GT, int GK, int GW, int GU, int OT, int OK, int OW, int OU>
void tc_run(const Segs &s, const void *xa, const float *xs, int tokens, int y_f32, cudaStream_t st, bool out) {
  with_tokens(tokens, [&](auto tk) {
    constexpr int TOK = decltype(tk)::value;
    if (out) {
      tc_launch<MODE, TOK, kValueWidth, OT, OK, OW, OU>(s, xa, xs, y_f32, st);
    } else {
      tc_launch<MODE, TOK, kHidden, GT, GK, GW, GU>(s, xa, xs, y_f32, st);
    }
  });
}

struct Variant {
  const char *name;
  Prep prep;
  Run run;
};

#define TC_A(mode) &tc_run<mode, 1, 1, 4, 8, 1, 4, 1, 6>
#define TC_B(mode) &tc_run<mode, 1, 4, 1, 5, 1, 8, 1, 6>

const Variant kVariants[] = {
    {"today", Prep::None, &product_run<false>},
    {"paired", Prep::None, &product_run<true>},
    {"cc-unroll", Prep::None, &cc_run<1, 0, 1, 1, 1, false>},
    {"cc-r2", Prep::None, &cc_run<2, 0, 1, 1, 1, false>},
    {"cc-r2-fh", Prep::None, &cc_run<2, 1, 1, 1, 1, false>},
    {"cc-r4-fh", Prep::None, &cc_run<4, 1, 1, 1, 1, false>},
    {"cc-r2-fh-p", Prep::None, &cc_run<2, 1, 1, 1, 1, true>},
    {"cc-r4-fh-p", Prep::None, &cc_run<4, 1, 1, 1, 1, true>},
    {"cc-chain", Prep::None, &cc_run<2, 1, 4, 2, 2, false>},
    {"tc-bf16-a", Prep::None, TC_A(kTcBf16)},
    {"tc-bf16-b", Prep::None, TC_B(kTcBf16)},
    {"tc-f16-a", Prep::F16, TC_A(kTcF16)},
    {"tc-f16-b", Prep::F16, TC_B(kTcF16)},
    {"tc-fp8-a", Prep::Fp8, TC_A(kTcFp8)},
    {"tc-fp8-b", Prep::Fp8, TC_B(kTcFp8)},
    {"tc-fp8x2-a", Prep::Fp8x2, TC_A(kTcFp8x2)},
    {"tc-fp8x2-b", Prep::Fp8x2, TC_B(kTcFp8x2)},
};
constexpr int kVariantCount = static_cast<int>(sizeof(kVariants) / sizeof(kVariants[0]));

#undef TC_A
#undef TC_B

// A candidate's activations in its own format, for one projection.
struct Staging {
  uint8_t *xa = nullptr;  // two planes of kMaxTok rows of up to 2 bytes per input
  float *xs = nullptr;
};

void prep_run(Prep p, const void *x, int tokens, int cols, const Staging &st, cudaStream_t stream) {
  const auto *xb = static_cast<const __nv_bfloat16 *>(x);
  switch (p) {
  case Prep::None:
    return;
  case Prep::F16:
    prep_kernel<kTcF16><<<tokens, 256, 0, stream>>>(xb, cols, st.xa, st.xs);
    break;
  case Prep::Fp8:
    prep_kernel<kTcFp8><<<tokens, 256, 0, stream>>>(xb, cols, st.xa, st.xs);
    break;
  case Prep::Fp8x2:
    prep_kernel<kTcFp8x2><<<tokens, 256, 0, stream>>>(xb, cols, st.xa, st.xs);
    break;
  }
}

// One call of a candidate: its pre-pass, then its kernel.
void call(const Variant &v, const Segs &s, const void *x, int tokens, int cols, const Staging &stg, int y_f32,
          cudaStream_t stream, bool out) {
  const void *xa = x;
  const float *xs = nullptr;
  if (v.prep != Prep::None) {
    prep_run(v.prep, x, tokens, cols, stg, stream);
    xa = stg.xa;
    xs = stg.xs;
  }
  v.run(s, xa, xs, tokens, y_f32, stream, out);
}

// ---- host-side comparisons ------------------------------------------------------------------

float bf16_to_float(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

long bf16_order(uint16_t b) { return (b & 0x8000u) ? -static_cast<long>(b & 0x7FFFu) : static_cast<long>(b); }

struct Cmp {
  std::size_t n = 0, same = 0;
  double max_abs = 0.0, sum_abs = 0.0, max_rel = 0.0;
  long max_ulp = 0;
  void add(const std::vector<uint16_t> &ref, const std::vector<uint16_t> &got) {
    double ss = 0.0;
    for (uint16_t r : ref) ss += static_cast<double>(bf16_to_float(r)) * bf16_to_float(r);
    const double tau = std::sqrt(ss / std::max<std::size_t>(1, ref.size())) / 64.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
      ++n;
      if (ref[i] == got[i]) {
        ++same;
        continue;
      }
      const double a = bf16_to_float(ref[i]), b = bf16_to_float(got[i]);
      const double d = std::fabs(a - b);
      max_abs = std::max(max_abs, d);
      sum_abs += d;
      if (std::fabs(a) >= tau) max_rel = std::max(max_rel, d / std::fabs(a));
      max_ulp = std::max(max_ulp, std::labs(bf16_order(ref[i]) - bf16_order(got[i])));
    }
  }
  bool identical() const { return n > 0 && same == n; }
};

struct Err {
  std::size_t n = 0;
  double max = 0.0, sum = 0.0;
  void add(const std::vector<float> &got, const std::vector<double> &exact, const std::vector<double> &cond) {
    for (std::size_t i = 0; i < got.size(); ++i) {
      if (!(cond[i] > 0.0)) continue;
      const double e = std::fabs(static_cast<double>(got[i]) - exact[i]) / cond[i] * 16777216.0;  // units of 2^-24
      ++n;
      max = std::max(max, e);
      sum += e;
    }
  }
};

struct Numerics {
  Cmp g, o, norm, layer;
  Err eg, eo;
  std::size_t n32 = 0, same32 = 0;  // fp32 outputs (both projections) equal to today's, bit for bit
  void add32(const std::vector<float> &ref, const std::vector<float> &got) {
    for (std::size_t i = 0; i < ref.size(); ++i) {
      ++n32;
      same32 += std::memcmp(&ref[i], &got[i], 4) == 0 ? 1 : 0;
    }
  }
  bool identical() const { return g.identical() && o.identical() && layer.identical() && n32 > 0 && same32 == n32; }
  double diff32() const { return n32 ? 100.0 * static_cast<double>(n32 - same32) / static_cast<double>(n32) : 0.0; }
};

std::vector<uint16_t> fetch_bf16(const void *dev, std::size_t n) {
  std::vector<uint16_t> v(n);
  CUDA_OK(cudaMemcpy(v.data(), dev, n * 2, cudaMemcpyDeviceToHost));
  return v;
}

std::vector<float> fetch_f32(const void *dev, std::size_t n) {
  std::vector<float> v(n);
  CUDA_OK(cudaMemcpy(v.data(), dev, n * 4, cudaMemcpyDeviceToHost));
  return v;
}

std::vector<double> fetch_f64(const void *dev, std::size_t n) {
  std::vector<double> v(n);
  CUDA_OK(cudaMemcpy(v.data(), dev, n * 8, cudaMemcpyDeviceToHost));
  return v;
}

// The grouped outputs in launch order, [token][16480].
template <typename T>
std::vector<T> gather(void *const (&y)[kSegCount], int tokens) {
  std::vector<T> all(static_cast<std::size_t>(tokens) * kGroupedRows);
  int first = 0;
  for (int i = 0; i < kSegCount; ++i) {
    std::vector<T> part(static_cast<std::size_t>(tokens) * kSegRows[i]);
    CUDA_OK(cudaMemcpy(part.data(), y[i], part.size() * sizeof(T), cudaMemcpyDeviceToHost));
    for (int t = 0; t < tokens; ++t) {
      std::copy_n(part.begin() + static_cast<std::ptrdiff_t>(t) * kSegRows[i], kSegRows[i],
                  all.begin() + static_cast<std::ptrdiff_t>(t) * kGroupedRows + first);
    }
    first += kSegRows[i];
  }
  return all;
}

// ---- timing ---------------------------------------------------------------------------------

cudaGraphExec_t capture(cudaStream_t stream, const std::function<void()> &body) {
  cudaGraph_t graph = nullptr;
  CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  body();
  CUDA_OK(cudaStreamEndCapture(stream, &graph));
  cudaGraphExec_t exec = nullptr;
  CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
  CUDA_OK(cudaGraphDestroy(graph));
  return exec;
}

struct Timed {
  int variant, rows_index, slot;  // slot: 0 grouped cold, 1 grouped warm, 2 out cold, 3 out warm, 4 prep grouped, 5 prep out
  cudaGraphExec_t exec = nullptr;
  cudaEvent_t start = nullptr, stop = nullptr;
  std::vector<float> ms;
};

double median(std::vector<float> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0.0 : static_cast<double>(v[v.size() / 2]);
}

}  // namespace

int main(int argc, char **argv) {
  int replays = 25;
  int only_rows = 0;
  int layers = 36;
  std::string only;
  for (int i = 1; i + 1 < argc; i += 2) {
    if (std::strcmp(argv[i], "--replays") == 0) {
      replays = std::max(3, std::atoi(argv[i + 1]));
    } else if (std::strcmp(argv[i], "--rows") == 0) {
      only_rows = std::atoi(argv[i + 1]);
    } else if (std::strcmp(argv[i], "--only") == 0) {
      only = std::string(",") + argv[i + 1] + ",";
    } else if (std::strcmp(argv[i], "--layers") == 0) {
      layers = std::max(kNumLayers, std::atoi(argv[i + 1]));
    }
  }
  cudaDeviceProp prop{};
  CUDA_OK(cudaGetDeviceProperties(&prop, 0));
  g_sms = prop.multiProcessorCount;
  if (ignis_fp8_linear_prepare() != 0) {
    std::fprintf(stderr, "ignis_fp8_linear_prepare: %s\n", ignis_fp8_linear_last_error());
    return 1;
  }
  std::vector<int> picked;
  for (int v = 0; v < kVariantCount; ++v) {
    if (v == 0 || only.empty() || only.find(std::string(",") + kVariants[v].name + ",") != std::string::npos) picked.push_back(v);
  }
  std::vector<int> rows_list;
  for (int r : {1, 3, 8}) {
    if (only_rows == 0 || r == only_rows) rows_list.push_back(r);
  }

  // The weights: every layer's five payloads in one allocation, each at a 256-byte boundary.
  std::size_t layer_bytes = 0;
  for (int i = 0; i < kSegCount; ++i) layer_bytes += (payload_bytes(kSegRows[i], kHidden) + 255) / 256 * 256;
  layer_bytes += (payload_bytes(kHidden, kValueWidth) + 255) / 256 * 256;
  uint8_t *arena = nullptr;
  CUDA_OK(cudaMalloc(&arena, layer_bytes * layers));
  std::vector<Layer> w(static_cast<std::size_t>(layers));
  for (int l = 0; l < layers; ++l) {
    uint8_t *at = arena + layer_bytes * l;
    auto place = [&](Payload &p, int rows, int cols, uint32_t seed) {
      p.codes = at;
      p.scales = reinterpret_cast<const __nv_bfloat16 *>(at + scale_offset(rows, cols));
      p.rows = rows;
      p.cols = cols;
      at += (payload_bytes(rows, cols) + 255) / 256 * 256;
      fill_payload(p, seed);
    };
    for (int i = 0; i < kSegCount; ++i) place(w[l].seg[i], kSegRows[i], kHidden, 1000u * l + 10u * i + 1u);
    place(w[l].out, kHidden, kValueWidth, 1000u * l + 77u);
  }
  CUDA_OK(cudaDeviceSynchronize());
  double grouped_bytes = 0.0;
  for (int i = 0; i < kSegCount; ++i) grouped_bytes += static_cast<double>(kSegRows[i]) * kHidden + 2.0 * kSegRows[i];
  const double out_bytes = static_cast<double>(kHidden) * kValueWidth + 2.0 * kHidden;

  // Activations, outputs, staging.
  void *xg = nullptr, *xo = nullptr, *o_rec = nullptr, *norm_w = nullptr, *n_ref = nullptr, *n_var = nullptr;
  CUDA_OK(cudaMalloc(&xg, static_cast<std::size_t>(kMaxTok) * kHidden * 2));
  CUDA_OK(cudaMalloc(&xo, static_cast<std::size_t>(kMaxTok) * kValueWidth * 2));
  CUDA_OK(cudaMalloc(&o_rec, static_cast<std::size_t>(kMaxTok) * kValueWidth * 2));
  CUDA_OK(cudaMalloc(&norm_w, kHeadDim * 2));
  CUDA_OK(cudaMalloc(&n_ref, static_cast<std::size_t>(kMaxTok) * kValueWidth * 2));
  CUDA_OK(cudaMalloc(&n_var, static_cast<std::size_t>(kMaxTok) * kValueWidth * 2));
  void *yg[kSegCount];
  for (int i = 0; i < kSegCount; ++i) CUDA_OK(cudaMalloc(&yg[i], static_cast<std::size_t>(kMaxTok) * kSegRows[i] * 4));
  void *yo = nullptr;
  CUDA_OK(cudaMalloc(&yo, static_cast<std::size_t>(kMaxTok) * kHidden * 4));
  Staging sg, so;
  CUDA_OK(cudaMalloc(&sg.xa, static_cast<std::size_t>(2) * kMaxTok * kHidden * 2));
  CUDA_OK(cudaMalloc(&so.xa, static_cast<std::size_t>(2) * kMaxTok * kValueWidth * 2));
  CUDA_OK(cudaMalloc(&sg.xs, kMaxTok * 4));
  CUDA_OK(cudaMalloc(&so.xs, kMaxTok * 4));
  double *exact = nullptr, *cond = nullptr;
  CUDA_OK(cudaMalloc(&exact, static_cast<std::size_t>(kMaxTok) * kGroupedRows * 8));
  CUDA_OK(cudaMalloc(&cond, static_cast<std::size_t>(kMaxTok) * kGroupedRows * 8));
  fill_bf16(norm_w, kHeadDim, kHeadDim, 0xA11u, 0.1f, 1.0f, false);

  cudaStream_t stream = nullptr;
  CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  std::printf("flash-next GDN decode GEMV: grouped qkv|z|a|b %d x %d (%.2f MB), out %d x %d (%.2f MB), FP8 row-scale\n",
              kGroupedRows, kHidden, grouped_bytes / 1e6, kHidden, kValueWidth, out_bytes / 1e6);
  std::printf("device %s, %d SMs, L2 %d MB; %d layers of distinct weights (%.2f GB)\n", prop.name, g_sms,
              prop.l2CacheSize >> 20, layers, static_cast<double>(layer_bytes) * layers / 1e9);

  // ---- numerics ----
  std::vector<std::vector<Numerics>> num(static_cast<std::size_t>(kVariantCount), std::vector<Numerics>(rows_list.size()));
  for (std::size_t ri = 0; ri < rows_list.size(); ++ri) {
    const int tokens = rows_list[ri];
    for (int l = 0; l < kNumLayers; ++l) {
      fill_bf16(xg, tokens * kHidden, kHidden, 0x5000u + 31u * l + tokens, 1.0f);
      fill_bf16(o_rec, tokens * kValueWidth, kValueWidth, 0x6000u + 31u * l + tokens, 1.0f, 0.0f, false);
      const Segs gs = grouped_segs(w[l], yg);
      const Segs os = out_segs(w[l], yo);
      // fp64 references: the grouped projection on x, the out projection on the reference norm.
      exact_kernel<<<(kGroupedRows + 7) / 8, 256, 0, stream>>>(static_cast<const __nv_bfloat16 *>(xg), tokens, kHidden, gs,
                                                               exact, cond);
      CUDA_OK(cudaGetLastError());
      CUDA_OK(cudaStreamSynchronize(stream));
      const std::size_t ng = static_cast<std::size_t>(tokens) * kGroupedRows;
      const std::vector<double> ex_g = fetch_f64(exact, ng), co_g = fetch_f64(cond, ng);
      // Today's grouped output, the reference norm and today's out projection on it.
      product_run<false>(gs, xg, nullptr, tokens, 1, stream, false);
      CUDA_OK(cudaStreamSynchronize(stream));
      const std::vector<float> ref32_g = gather<float>(yg, tokens);
      product_run<false>(gs, xg, nullptr, tokens, 0, stream, false);
      CUDA_OK(cudaStreamSynchronize(stream));
      const std::vector<uint16_t> ref_g = gather<uint16_t>(yg, tokens);
      const int units = tokens * (kValueWidth / kHeadDim);
      gated_norm_kernel<<<(units * 32 + 255) / 256, 256, 0, stream>>>(
          static_cast<const __nv_bfloat16 *>(o_rec), static_cast<const __nv_bfloat16 *>(yg[1]),
          static_cast<const __nv_bfloat16 *>(norm_w), 1e-6F, static_cast<__nv_bfloat16 *>(n_ref), units);
      CUDA_OK(cudaGetLastError());
      const std::vector<uint16_t> ref_n = fetch_bf16(n_ref, static_cast<std::size_t>(tokens) * kValueWidth);
      exact_kernel<<<(kHidden + 7) / 8, 256, 0, stream>>>(static_cast<const __nv_bfloat16 *>(n_ref), tokens, kValueWidth, os,
                                                          exact, cond);
      CUDA_OK(cudaGetLastError());
      CUDA_OK(cudaStreamSynchronize(stream));
      const std::size_t no = static_cast<std::size_t>(tokens) * kHidden;
      const std::vector<double> ex_o = fetch_f64(exact, no), co_o = fetch_f64(cond, no);
      product_run<false>(os, n_ref, nullptr, tokens, 1, stream, true);
      CUDA_OK(cudaStreamSynchronize(stream));
      const std::vector<float> ref32_o = fetch_f32(yo, no);
      product_run<false>(os, n_ref, nullptr, tokens, 0, stream, true);
      CUDA_OK(cudaStreamSynchronize(stream));
      const std::vector<uint16_t> ref_o = fetch_bf16(yo, no);
      for (int vi : picked) {
        const Variant &v = kVariants[vi];
        Numerics &nm = num[static_cast<std::size_t>(vi)][ri];
        // The grouped projection alone: BF16 against today's, fp32 against fp64.
        call(v, gs, xg, tokens, kHidden, sg, 1, stream, false);
        CUDA_OK(cudaStreamSynchronize(stream));
        const std::vector<float> got32_g = gather<float>(yg, tokens);
        nm.eg.add(got32_g, ex_g, co_g);
        nm.add32(ref32_g, got32_g);
        call(v, gs, xg, tokens, kHidden, sg, 0, stream, false);
        CUDA_OK(cudaStreamSynchronize(stream));
        nm.g.add(ref_g, gather<uint16_t>(yg, tokens));
        // Downstream: the norm on this candidate's z (yg[1] holds its BF16 output), then its out
        // projection on that norm: the layer's output.
        gated_norm_kernel<<<(units * 32 + 255) / 256, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16 *>(o_rec), static_cast<const __nv_bfloat16 *>(yg[1]),
            static_cast<const __nv_bfloat16 *>(norm_w), 1e-6F, static_cast<__nv_bfloat16 *>(n_var), units);
        CUDA_OK(cudaGetLastError());
        nm.norm.add(ref_n, fetch_bf16(n_var, static_cast<std::size_t>(tokens) * kValueWidth));
        call(v, os, n_var, tokens, kValueWidth, so, 0, stream, true);
        CUDA_OK(cudaStreamSynchronize(stream));
        nm.layer.add(ref_o, fetch_bf16(yo, no));
        // The out projection alone, on the reference norm.
        call(v, os, n_ref, tokens, kValueWidth, so, 1, stream, true);
        CUDA_OK(cudaStreamSynchronize(stream));
        const std::vector<float> got32_o = fetch_f32(yo, no);
        nm.eo.add(got32_o, ex_o, co_o);
        nm.add32(ref32_o, got32_o);
        call(v, os, n_ref, tokens, kValueWidth, so, 0, stream, true);
        CUDA_OK(cudaStreamSynchronize(stream));
        nm.o.add(ref_o, fetch_bf16(yo, no));
      }
    }
  }
  CUDA_OK(cudaGetLastError());

  std::printf("\nnumerics over %d layers: BF16 outputs against today's (diff%% = share that differ, ulp = largest BF16 distance,\n"
              "mean|d| over the outputs that differ, maxrel over outputs >= RMS/64); err = |fp32 result - fp64| in 2^-24 of\n"
              "sum|products|; f32 = share of fp32 outputs (both projections) not bit-equal to today's\n",
              kNumLayers);
  std::printf("%4s %-11s %5s %6s | %-55s | %-55s | %-17s | %s\n", "rows", "candidate", "same", "f32", "grouped: diff%  ulp  max|d|  mean|d|  maxrel  err max/mean",
              "out: diff%  ulp  max|d|  mean|d|  maxrel  err max/mean", "norm: diff% max|d|", "layer: diff% ulp max|d| mean|d|");
  for (std::size_t ri = 0; ri < rows_list.size(); ++ri) {
    for (int vi : picked) {
      const Numerics &nm = num[static_cast<std::size_t>(vi)][ri];
      const auto pct = [](const Cmp &c) { return c.n ? 100.0 * static_cast<double>(c.n - c.same) / static_cast<double>(c.n) : 0.0; };
      const auto mean = [](const Cmp &c) { return c.n > c.same ? c.sum_abs / static_cast<double>(c.n - c.same) : 0.0; };
      std::printf("%4d %-11s %5s %6.2f | %6.2f %4ld %8.2e %8.2e %7.1e %8.1f %6.2f | %6.2f %4ld %8.2e %8.2e %7.1e %8.1f %6.2f | %6.2f %8.2e | %6.2f %4ld %8.2e %8.2e\n",
                  rows_list[ri], kVariants[vi].name, nm.identical() ? "yes" : "no", nm.diff32(),
                  pct(nm.g), nm.g.max_ulp, nm.g.max_abs, mean(nm.g), nm.g.max_rel, nm.eg.max, nm.eg.n ? nm.eg.sum / nm.eg.n : 0.0,
                  pct(nm.o), nm.o.max_ulp, nm.o.max_abs, mean(nm.o), nm.o.max_rel, nm.eo.max, nm.eo.n ? nm.eo.sum / nm.eo.n : 0.0,
                  pct(nm.norm), nm.norm.max_abs, pct(nm.layer), nm.layer.max_ulp, nm.layer.max_abs, mean(nm.layer));
    }
  }
  std::fflush(stdout);

  // ---- timing ----
  fill_bf16(xg, kMaxTok * kHidden, kHidden, 0x7001u, 1.0f);
  fill_bf16(xo, kMaxTok * kValueWidth, kValueWidth, 0x7002u, 0.5f);
  CUDA_OK(cudaDeviceSynchronize());
  std::vector<Timed> timed;
  for (std::size_t ri = 0; ri < rows_list.size(); ++ri) {
    const int tokens = rows_list[ri];
    for (int vi : picked) {
      const Variant &v = kVariants[vi];
      for (int slot = 0; slot < 6; ++slot) {
        const bool out = slot == 2 || slot == 3 || slot == 5;
        const bool warm = slot == 1 || slot == 3;
        if (slot >= 4 && v.prep == Prep::None) continue;
        Timed t;
        t.variant = vi;
        t.rows_index = static_cast<int>(ri);
        t.slot = slot;
        t.exec = capture(stream, [&] {
          for (int l = 0; l < layers; ++l) {
            const Layer &lw = w[static_cast<std::size_t>(warm ? 0 : l)];
            if (slot >= 4) {
              prep_run(v.prep, out ? xo : xg, tokens, out ? kValueWidth : kHidden, out ? so : sg, stream);
            } else if (out) {
              call(v, out_segs(lw, yo), xo, tokens, kValueWidth, so, 0, stream, true);
            } else {
              call(v, grouped_segs(lw, yg), xg, tokens, kHidden, sg, 0, stream, false);
            }
          }
        });
        CUDA_OK(cudaEventCreate(&t.start));
        CUDA_OK(cudaEventCreate(&t.stop));
        timed.push_back(t);
      }
    }
  }
  CUDA_OK(cudaGetLastError());
  // Warm-up: every graph twice, then ~0.5 s of replays so the clocks settle.
  for (int k = 0; k < 2; ++k) {
    for (auto &t : timed) CUDA_OK(cudaGraphLaunch(t.exec, stream));
  }
  CUDA_OK(cudaStreamSynchronize(stream));
  {
    cudaEvent_t a, b;
    CUDA_OK(cudaEventCreate(&a));
    CUDA_OK(cudaEventCreate(&b));
    float spent = 0.0f;
    while (spent < 500.0f) {
      CUDA_OK(cudaEventRecord(a, stream));
      for (int k = 0; k < 4; ++k) CUDA_OK(cudaGraphLaunch(timed[0].exec, stream));
      CUDA_OK(cudaEventRecord(b, stream));
      CUDA_OK(cudaEventSynchronize(b));
      float ms = 0.0f;
      CUDA_OK(cudaEventElapsedTime(&ms, a, b));
      spent += ms;
    }
    CUDA_OK(cudaEventDestroy(a));
    CUDA_OK(cudaEventDestroy(b));
  }
  // Interleaved replays: every graph once per pass, the pass's starting graph rotating.
  const std::size_t count = timed.size();
  for (int rep = 0; rep < replays; ++rep) {
    for (std::size_t k = 0; k < count; ++k) {
      Timed &t = timed[(k + static_cast<std::size_t>(rep) * 7) % count];
      CUDA_OK(cudaEventRecord(t.start, stream));
      CUDA_OK(cudaGraphLaunch(t.exec, stream));
      CUDA_OK(cudaEventRecord(t.stop, stream));
    }
    CUDA_OK(cudaStreamSynchronize(stream));
    for (auto &t : timed) {
      float ms = 0.0f;
      CUDA_OK(cudaEventElapsedTime(&ms, t.start, t.stop));
      t.ms.push_back(ms);
    }
  }
  // us per layer: [variant][rows][slot]
  std::vector<std::vector<std::vector<double>>> us(static_cast<std::size_t>(kVariantCount),
                                                   std::vector<std::vector<double>>(rows_list.size(), std::vector<double>(6, 0.0)));
  for (auto &t : timed) {
    us[static_cast<std::size_t>(t.variant)][static_cast<std::size_t>(t.rows_index)][static_cast<std::size_t>(t.slot)] =
        1e3 * median(t.ms) / layers;
  }

  std::printf("\ntiming: us per layer = median of %d interleaved replays of a %d-call graph / %d; GB/s = weight bytes / time\n",
              replays, layers, layers);
  std::printf("cold: %d layers of distinct weights; warm: layer 0's weights %d times (L2-resident); prep: the pre-pass alone, "
              "included in the candidate's times\n",
              layers, layers);
  std::printf("%4s %-11s %5s | %-35s | %-35s | %-16s | %s\n", "rows", "candidate", "same", "grouped: cold  GB/s   warm  GB/s",
              "out: cold  GB/s   warm  GB/s", "both: cold saved", "prep grouped/out");
  for (std::size_t ri = 0; ri < rows_list.size(); ++ri) {
    const std::vector<double> &base = us[0][ri];
    for (int vi : picked) {
      const std::vector<double> &u = us[static_cast<std::size_t>(vi)][ri];
      const Numerics &nm = num[static_cast<std::size_t>(vi)][ri];
      const auto gbs = [](double bytes, double t) { return t > 0.0 ? bytes / (t * 1e3) : 0.0; };
      std::printf("%4d %-11s %5s | %7.2f %6.0f %7.2f %6.0f | %7.2f %6.0f %7.2f %6.0f | %7.2f %7.2f | %6.2f %6.2f\n", rows_list[ri],
                  kVariants[vi].name, nm.identical() ? "yes" : "no", u[0],
                  gbs(grouped_bytes, u[0]), u[1], gbs(grouped_bytes, u[1]), u[2], gbs(out_bytes, u[2]), u[3],
                  gbs(out_bytes, u[3]), u[0] + u[2], (base[0] + base[2]) - (u[0] + u[2]), u[4], u[5]);
    }
  }
  std::printf("\nfloor at 1.79 TB/s: grouped %.2f us, out %.2f us, both %.2f us per layer\n", grouped_bytes / 1.79e6,
              out_bytes / 1.79e6, (grouped_bytes + out_bytes) / 1.79e6);

  for (auto &t : timed) {
    CUDA_OK(cudaGraphExecDestroy(t.exec));
    CUDA_OK(cudaEventDestroy(t.start));
    CUDA_OK(cudaEventDestroy(t.stop));
  }
  CUDA_OK(cudaStreamDestroy(stream));
  CUDA_OK(cudaFree(arena));
  return 0;
}
