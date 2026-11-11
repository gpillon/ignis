// The decode round's own kernels at Flash-Next's geometry -- the hyper-connection mix, and the
// MoE half up to the experts (the router's logits with residency's routed step) -- today's
// against candidate kernels: OURS, and NOT a CTest test (a timing is a finding, not a pass/fail;
// docs/agents/testing.md). The product path is what `today` runs, through its public entry
// points; every candidate lives here until it is taken into the product. (The routed experts are
// timed by ignis_kernel_moe_bench.)
//
// hc: the 96 mixes of a round (48 layers: the attention mix carrying the previous MoE's combine
//     and inject, the MoE mix carrying the attention's inject; the first layer's attention mix
//     with nothing pending), FP8 row-scale mix_down / mix_up, BF16 hc_norm, block_inject and
//     w_gate, DISTINCT weights for every mix (~0.63 GB, over six times the L2), one CUDA graph of
//     the 96 mixes per variant, as the round captures them (fn_hc_mix_after: the fold at one row,
//     the flush and the mix past it). Every output of every mix -- x, the injection weights, the
//     combined y, the residual, the zeroed accumulators -- is compared with today's bit for bit,
//     and a run on a residual one BF16 ulp away shows the comparison has power. Variants:
//       today     the product (fn_hc_mix_after, fn_hc_flush)
//       copy      today's kernels copied verbatim: the control (same bits, same time)
//       hoist     every load that does not depend on the launch's own results issued at the
//                 kernel's entry (the weights, the norm's inputs of every row, the block-inject
//                 weights), the rows' reductions batched (one barrier pair for all rows instead of
//                 one per row), the norm fused into the down launch at every decode width
//       pdl       hoist, with the up launch a programmatic dependent of the down launch: its
//                 weights are fetched while the down launch runs, its first read of the down
//                 launch's results waits for it (griddepcontrol.wait)
//       product   the product with fusion.h's HcOverlap on: hoist, pdl at one row (hc.cu's overlap
//                 route); at 2 and 4 rows only today and product run
// route: see the namespace below (the MoE mix, the router's logits, residency's routed demand step).
//
//   ignis_kernel_flash_next_round_kernels_bench [--only hc,route] [--rows N] [--replays 25] [--split 1]
//
// --split 1 also times the down and the up launches of `copy` and the candidates apart (a graph of
// 96 of each, after a full run left valid inputs). VRAM ~0.9 GB, ~1 GB of page-locked host memory
// (route). Timing wants the card to itself.

#include "flash_next/fusion.h"
#include "flash_next/hc.h"
#include "moe_combine.cuh"
#include "pdl_launch.cuh"

#include "ignis_fp8_linear.h"
#include "ignis_moe.h"
#include "ignis_residency.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace {

#define CUDA_OK(expr)                                                                            \
  do {                                                                                           \
    const cudaError_t status_ = (expr);                                                          \
    if (status_ != cudaSuccess) {                                                                \
      std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #expr, cudaGetErrorString(status_)); \
      std::exit(1);                                                                              \
    }                                                                                            \
  } while (0)

// ---- host helpers ----------------------------------------------------------------------------

uint32_t lcg(uint32_t &state) {
  state = state * 1664525U + 1013904223U;
  return state;
}

uint16_t bf16_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return static_cast<uint16_t>((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16);
}

void *upload_bytes(const void *host, std::size_t bytes) {
  void *dev = nullptr;
  CUDA_OK(cudaMalloc(&dev, bytes));
  CUDA_OK(cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice));
  return dev;
}

std::vector<uint16_t> host_bf16(std::size_t n, float scale, uint32_t seed) {
  std::vector<uint16_t> v(n);
  for (auto &x : v) x = bf16_bits((static_cast<float>(lcg(seed) >> 8) / 16777216.0F * 2.0F - 1.0F) * scale);
  return v;
}

void *random_bf16(std::size_t n, float scale, uint32_t seed) {
  const auto v = host_bf16(n, scale, seed);
  return upload_bytes(v.data(), n * 2);
}

// FP8 row-scale (flash-next-layout.md 6.1): finite codes, BF16 scales at the next multiple of 256 bytes.
void *random_fp8(int32_t rows, int32_t cols, float scale_base, uint32_t seed) {
  const std::size_t codes = static_cast<std::size_t>(rows) * cols;
  const std::size_t scales_at = (codes + 255) / 256 * 256;
  std::vector<uint8_t> payload(scales_at + static_cast<std::size_t>(rows) * 2, 0);
  for (std::size_t i = 0; i < codes; ++i) {
    const uint8_t code = static_cast<uint8_t>(lcg(seed) >> 24);
    payload[i] = (code & 0x7F) == 0x7F ? static_cast<uint8_t>(code - 1) : code;
  }
  for (int32_t r = 0; r < rows; ++r) {
    const uint16_t bits = bf16_bits(scale_base * (1.0F + static_cast<float>(lcg(seed) % 100) * 1e-2F));
    std::memcpy(&payload[scales_at + static_cast<std::size_t>(r) * 2], &bits, 2);
  }
  return upload_bytes(payload.data(), payload.size());
}

// One CUDA graph of a variant's calls, replayed.
struct Graph {
  cudaGraphExec_t exec = nullptr;
  std::vector<float> ms;
};

Graph capture(cudaStream_t stream, const std::function<bool(cudaStream_t)> &calls) {
  cudaGraph_t graph = nullptr;
  CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  if (!calls(stream)) {
    std::fprintf(stderr, "a call failed while capturing: %s / %s\n", ignis::flash_next::fn_last_error(),
                 ignis_moe_last_error());
    std::exit(1);
  }
  CUDA_OK(cudaStreamEndCapture(stream, &graph));
  Graph g;
  CUDA_OK(cudaGraphInstantiate(&g.exec, graph, 0));
  CUDA_OK(cudaGraphDestroy(graph));
  return g;
}

// Replays every graph `replays` times, interleaved (a, b, c, a, b, c, ...) so drift spreads
// over all of them; each graph's median replay in us.
std::vector<double> time_graphs(std::vector<Graph> &graphs, int replays, cudaStream_t stream) {
  cudaEvent_t start, stop;
  CUDA_OK(cudaEventCreate(&start));
  CUDA_OK(cudaEventCreate(&stop));
  for (auto &g : graphs) {
    for (int i = 0; i < 3; ++i) CUDA_OK(cudaGraphLaunch(g.exec, stream));
  }
  CUDA_OK(cudaStreamSynchronize(stream));
  for (int r = 0; r < replays; ++r) {
    for (auto &g : graphs) {
      float m = 0.0F;
      CUDA_OK(cudaEventRecord(start, stream));
      CUDA_OK(cudaGraphLaunch(g.exec, stream));
      CUDA_OK(cudaEventRecord(stop, stream));
      CUDA_OK(cudaEventSynchronize(stop));
      CUDA_OK(cudaEventElapsedTime(&m, start, stop));
      g.ms.push_back(m);
    }
  }
  std::vector<double> us;
  for (auto &g : graphs) {
    std::sort(g.ms.begin(), g.ms.end());
    us.push_back(1e3 * g.ms[g.ms.size() / 2]);
    g.ms.clear();
  }
  CUDA_OK(cudaEventDestroy(start));
  CUDA_OK(cudaEventDestroy(stop));
  return us;
}

void destroy(std::vector<Graph> &graphs) {
  for (auto &g : graphs) CUDA_OK(cudaGraphExecDestroy(g.exec));
  graphs.clear();
}

// A device buffer's bytes on the host.
std::vector<uint8_t> download(const void *dev, std::size_t bytes) {
  std::vector<uint8_t> v(bytes);
  CUDA_OK(cudaMemcpy(v.data(), dev, bytes, cudaMemcpyDeviceToHost));
  return v;
}

// ==== hc: the hyper-connection mix ===========================================================

namespace hc {

namespace fn = ignis::flash_next;

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxStreams = 8;
constexpr int kNormSpan = 16;
constexpr int kDecodeRows = 8;
constexpr int kStreams = 4;
constexpr int kHidden = 2560;
constexpr int kWidth = kStreams * kHidden;
constexpr int kRank = 320;
constexpr int kMaxDecodeRank = 512;
constexpr int kLayers = 48;
constexpr int kMixes = 2 * kLayers;
constexpr float kEps = 1e-6F;

// ---- today's device code, copied verbatim from kernel/src/flash_next/hc.cu ------------------

__device__ __forceinline__ float bf(float v) { return __bfloat162float(__float2bfloat16(v)); }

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

__device__ __forceinline__ float sigmoid(float v) { return 1.0F / (1.0F + __expf(-v)); }

__device__ __forceinline__ float2 e4m3x2(uint16_t v) {
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v), __NV_E4M3);
  return __half22float2(*reinterpret_cast<const __half2 *>(&h));
}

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

__device__ __forceinline__ void norm_stream(const __nv_bfloat16 *__restrict__ in, const __nv_bfloat16 *__restrict__ w,
                                            __nv_bfloat16 *out, __nv_bfloat16 *__restrict__ global, int32_t width,
                                            float eps, float *partial) {
  norm_stream_of([&](int32_t i) { return __bfloat162float(in[i]); }, w, out, global, width, eps, partial);
}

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

__global__ void hc_norm(const __nv_bfloat16 *__restrict__ hidden, const __nv_bfloat16 *__restrict__ w,
                        const __nv_bfloat16 *__restrict__ inject, __nv_bfloat16 *__restrict__ normed,
                        float *__restrict__ part, int32_t streams, int32_t width, float eps) {
  __shared__ float partial[kWarps];
  __shared__ float partials[kMaxStreams][kWarps];
  __shared__ __align__(16) __nv_bfloat16 row_normed[kNormSpan * kThreads];
  const int32_t s = static_cast<int32_t>(blockIdx.x);
  const std::int64_t row = blockIdx.y;
  const std::int64_t base = (row * streams + s) * width;
  norm_stream(hidden + base, w + s * width, row_normed, normed + base, width, eps, partial);
  if (inject != nullptr) {
    inject_partials(row_normed, inject, s, streams, width, part + (row * streams + s) * streams, partials);
  }
}

__device__ __forceinline__ float inject_weight(const float *part, int32_t s, int32_t streams) {
  float raw = 0.0F;
  for (int32_t q = 0; q < streams; ++q) {
    raw += part[q * streams + s];
  }
  const float scaled = bf(bf(raw) / static_cast<float>(streams));
  return bf(2.0F * bf(sigmoid(scaled)));
}

template <bool kShared>
__device__ __forceinline__ uint4 load16(const uint4 *p) {
  if constexpr (kShared) {
    return *p;
  } else {
    return __ldg(p);
  }
}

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

struct PendingArgs {
  __nv_bfloat16 *y = nullptr;
  const float *inj = nullptr;
  const long long *acc = nullptr;
  const float *shared = nullptr;
  const __nv_bfloat16 *x = nullptr;
  const __nv_bfloat16 *w_gate = nullptr;
};

enum PendingKind : int { kNothing = 0, kInject = 1, kCombine = 2 };

template <bool kFp8, PendingKind kPending>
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
        gate = ignis_moe::combine_gate(p.x + row, p.w_gate, partial, &gate_slot);
      }
      const float injection = __ldg(p.inj + t * streams + s);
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

template <bool kFp8>
__global__ void hc_up_reduce(const void *__restrict__ w, const __nv_bfloat16 *__restrict__ up_scales,
                             const float *__restrict__ down_part, const __nv_bfloat16 *__restrict__ down_scales,
                             const __nv_bfloat16 *__restrict__ normed, const float *__restrict__ inject_part,
                             __nv_bfloat16 *__restrict__ x, float *__restrict__ inj, int32_t rank, int32_t width,
                             int32_t tokens, PendingArgs pending, __nv_bfloat16 *__restrict__ residual,
                             long long *__restrict__ acc_zero) {
  constexpr int32_t streams = kStreams;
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
  const std::int64_t o = static_cast<std::int64_t>(s) * width + h;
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
  const int32_t leader = lane & ~15;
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

// ---- the candidates ---------------------------------------------------------------------------
//
// Every value is computed by the expressions of today's code above, in the same order; what moves
// is when each load is issued and how many barriers the rows share.

constexpr int kSpan = kHidden / kThreads;            // 10 elements of a stream per thread
constexpr int kDownVec = kHidden / 16 / 32;          // 5 FP8 vectors of a down row per lane
constexpr int kInjectVec = (kHidden / 8 + kThreads - 1) / kThreads;  // 2 block-inject vectors per thread
constexpr int kUpVec = kRank / 16 / 4;               // 5 FP8 vectors of an up row per lane
static_assert(kSpan * kThreads == kHidden && kDownVec * 32 * 16 == kHidden && kUpVec * 64 == kRank,
              "the candidates are written for the model's geometry");

// The fused norm and mix_down of `kRows` rows, FP8 mix_down, at 4 streams of 2560 and rank 320:
// hc_norm_down's grid (40 down CTAs and a writer per stream) and its values. Every global load
// that does not depend on this launch is issued first: the down CTAs' weights (a lane's five
// 16-byte vectors), the writer's block-inject weights, every row's norm inputs (and with a pending
// combine its gate's operands); then the gate's and the norm's reductions of all rows share one
// barrier pair each.
template <int kRows, PendingKind kPending, bool kPdl, int kMinBlocks>
__global__ void __launch_bounds__(kThreads, kMinBlocks)
    c_norm_down(const __nv_bfloat16 *__restrict__ hidden, const __nv_bfloat16 *__restrict__ w_norm,
                const __nv_bfloat16 *__restrict__ inject, const uint8_t *__restrict__ w_down,
                __nv_bfloat16 *__restrict__ normed, float *__restrict__ inject_part,
                float *__restrict__ down_part, float eps, PendingArgs p) {
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ float partial[kRows][kWarps];
  __shared__ float gate_partial[kPending == kCombine ? kRows : 1][kWarps];
  __shared__ float gates[kRows];
  __shared__ float ipartials[kRows][kStreams][kWarps];
  auto *rows_normed = reinterpret_cast<__nv_bfloat16 *>(smem);
  if constexpr (kPdl) ignis::pdl::launch_dependents();
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int s = static_cast<int>(blockIdx.y);
  const bool writer = blockIdx.x == gridDim.x - 1;
  const int k = static_cast<int>(blockIdx.x) * kWarps + warp;

  // 1. Weights.
  uint4 wv[kDownVec];
  uint4 iw[kInjectVec][kStreams];
  if (!writer) {
    const auto *codes = reinterpret_cast<const uint4 *>(w_down + static_cast<std::int64_t>(k) * kWidth + s * kHidden);
#pragma unroll
    for (int i = 0; i < kDownVec; ++i) wv[i] = __ldcs(codes + lane + 32 * i);
  } else if (inject != nullptr) {
#pragma unroll
    for (int cc = 0; cc < kInjectVec; ++cc) {
      const int c = tid + kThreads * cc;
      if (c < kHidden / 8) {
#pragma unroll
        for (int j = 0; j < kStreams; ++j) {
          iw[cc][j] = __ldg(reinterpret_cast<const uint4 *>(inject + static_cast<std::int64_t>(j) * kWidth + s * kHidden) + c);
        }
      }
    }
  }

  // 2. Every row's norm inputs.
  float scale[kSpan];
#pragma unroll
  for (int j = 0; j < kSpan; ++j) scale[j] = 1.0F + __bfloat162float(w_norm[s * kHidden + tid + j * kThreads]);
  float v[kRows][kSpan];
  __nv_bfloat16 ybf[kPending == kCombine ? kRows : 1][kSpan];
  if constexpr (kPending == kNothing) {
#pragma unroll
    for (int t = 0; t < kRows; ++t) {
#pragma unroll
      for (int j = 0; j < kSpan; ++j) {
        v[t][j] = __bfloat162float(hidden[(t * kStreams + s) * kHidden + tid + j * kThreads]);
      }
    }
  } else if constexpr (kPending == kInject) {
#pragma unroll
    for (int t = 0; t < kRows; ++t) {
      const float injection = __ldg(p.inj + t * kStreams + s);
#pragma unroll
      for (int j = 0; j < kSpan; ++j) {
        const int i = tid + j * kThreads;
        const float y = __bfloat162float(__ldg(p.y + t * kHidden + i));
        v[t][j] = bf(__bfloat162float(hidden[(t * kStreams + s) * kHidden + i]) + bf(y * injection));
      }
    }
  } else {
    // The combine's gate (ignis_moe::combine_gate's order: each thread's strided chain, the warp
    // butterfly, the warps' partials summed in order), all rows at once.
    float shared_v[kRows][kSpan];
    long long acc_v[kRows][kSpan];
    float hid[kRows][kSpan];
    float dot[kRows];
    float injection[kRows];
#pragma unroll
    for (int t = 0; t < kRows; ++t) {
      injection[t] = __ldg(p.inj + t * kStreams + s);
      dot[t] = 0.0F;
#pragma unroll
      for (int j = 0; j < kSpan; ++j) {
        const int i = tid + j * kThreads;
        dot[t] = fmaf(__bfloat162float(p.x[t * kHidden + i]), __bfloat162float(p.w_gate[i]), dot[t]);
        shared_v[t][j] = __ldg(p.shared + t * kHidden + i);
        acc_v[t][j] = __ldg(p.acc + t * kHidden + i);
        hid[t][j] = __bfloat162float(hidden[(t * kStreams + s) * kHidden + i]);
      }
    }
#pragma unroll
    for (int t = 0; t < kRows; ++t) {
      const float d = ignis_moe::warp_sum(dot[t]);
      if (lane == 0) gate_partial[t][warp] = d;
    }
    __syncthreads();
    if (tid < kRows) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) sum += gate_partial[tid][w];
      gates[tid] = 1.0f / (1.0f + expf(-sum));
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < kRows; ++t) {
      const float gate = gates[t];
#pragma unroll
      for (int j = 0; j < kSpan; ++j) {
        ybf[t][j] = ignis_moe::combine_value(gate, shared_v[t][j], acc_v[t][j]);
        const float y = __bfloat162float(ybf[t][j]);
        v[t][j] = bf(hid[t][j] + bf(y * injection[t]));
      }
    }
  }

  // 3. The rows' squares, reduced together.
  float inv[kRows];
  {
#pragma unroll
    for (int t = 0; t < kRows; ++t) {
      float squares = 0.0F;
#pragma unroll
      for (int j = 0; j < kSpan; ++j) squares = fmaf(v[t][j], v[t][j], squares);
      squares = warp_sum(squares);
      if (lane == 0) partial[t][warp] = squares;
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < kRows; ++t) {
      float total = 0.0F;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) total += partial[t][w];
      inv[t] = rsqrtf(total / static_cast<float>(kHidden) + eps);
    }
  }
#pragma unroll
  for (int t = 0; t < kRows; ++t) {
#pragma unroll
    for (int j = 0; j < kSpan; ++j) {
      const int i = tid + j * kThreads;
      const __nv_bfloat16 n = __float2bfloat16(v[t][j] * inv[t] * scale[j]);
      rows_normed[t * kHidden + i] = n;
      if (writer) normed[(t * kStreams + s) * kHidden + i] = n;
    }
  }
  if constexpr (kPending == kCombine) {
    if (writer && s == 0) {
#pragma unroll
      for (int t = 0; t < kRows; ++t) {
#pragma unroll
        for (int j = 0; j < kSpan; ++j) p.y[t * kHidden + tid + j * kThreads] = ybf[t][j];
      }
    }
  }
  __syncthreads();

  if (writer) {
    if (inject == nullptr) return;
    float dots[kRows][kStreams];
#pragma unroll
    for (int t = 0; t < kRows; ++t) {
#pragma unroll
      for (int j = 0; j < kStreams; ++j) dots[t][j] = 0.0F;
    }
#pragma unroll
    for (int cc = 0; cc < kInjectVec; ++cc) {
      const int c = tid + kThreads * cc;
      if (c < kHidden / 8) {
#pragma unroll
        for (int t = 0; t < kRows; ++t) {
          const uint4 nv = reinterpret_cast<const uint4 *>(rows_normed + t * kHidden)[c];
#pragma unroll
          for (int j = 0; j < kStreams; ++j) dots[t][j] = dot8(iw[cc][j], nv, dots[t][j]);
        }
      }
    }
#pragma unroll
    for (int t = 0; t < kRows; ++t) {
#pragma unroll
      for (int j = 0; j < kStreams; ++j) {
        const float d = warp_sum(dots[t][j]);
        if (lane == 0) ipartials[t][j][warp] = d;
      }
    }
    __syncthreads();
    if (tid < kRows * kStreams) {
      const int t = tid / kStreams;
      const int j = tid % kStreams;
      float total = 0.0F;
      for (int w = 0; w < kWarps; ++w) total += ipartials[t][j][w];
      inject_part[(t * kStreams + s) * kStreams + j] = total;
    }
    return;
  }

  // 4. mix_down from the shared rows, down_split's order.
  float acc[kRows];
#pragma unroll
  for (int t = 0; t < kRows; ++t) acc[t] = 0.0F;
#pragma unroll
  for (int i8 = 0; i8 < kDownVec; ++i8) {
    const int vv = lane + 32 * i8;
    const auto *cp = reinterpret_cast<const uint16_t *>(&wv[i8]);
    float2 wf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) wf[i] = e4m3x2(cp[i]);
#pragma unroll
    for (int t = 0; t < kRows; ++t) {
      const auto *xr = reinterpret_cast<const uint4 *>(rows_normed + t * kHidden) + 2 * vv;
      const uint4 x0 = xr[0];
      const uint4 x1 = xr[1];
      const auto *xb0 = reinterpret_cast<const __nv_bfloat162 *>(&x0);
      const auto *xb1 = reinterpret_cast<const __nv_bfloat162 *>(&x1);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 a = __bfloat1622float2(xb0[i]);
        acc[t] = fmaf(wf[i].x, a.x, acc[t]);
        acc[t] = fmaf(wf[i].y, a.y, acc[t]);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 a = __bfloat1622float2(xb1[i]);
        acc[t] = fmaf(wf[4 + i].x, a.x, acc[t]);
        acc[t] = fmaf(wf[4 + i].y, a.y, acc[t]);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < kRows; ++t) {
    const float d = warp_sum(acc[t]);
    if (lane == 0) down_part[(s * kRows + t) * kRank + k] = d;
  }
}

// hc_up_reduce for `kRows` rows, FP8 mix_up: its grid, lane map and values. Its weights, the scales
// and what the down launch does not write (the pending injection weights, the residual it reads)
// are loaded first; with kPdl it is a programmatic dependent of the down launch and waits for it
// only then. The partials of every row are loaded before any is summed.
// What the down launch writes (down_part, normed, inject_part, a combine's y) is read with
// coherent loads through pointers that are not __restrict__: a non-coherent (.nc) load of it may
// be scheduled above griddepcontrol.wait (ptxas did so with __restrict__), a race under kPdl.
template <int kRows, bool kPending, bool kPdl>
__global__ void __launch_bounds__(kThreads)
    c_up_reduce(const uint8_t *__restrict__ w, const __nv_bfloat16 *__restrict__ up_scales,
                const float *down_part, const __nv_bfloat16 *__restrict__ down_scales,
                const __nv_bfloat16 *normed, const float *inject_part,
                __nv_bfloat16 *__restrict__ x, float *__restrict__ inj, PendingArgs pending,
                __nv_bfloat16 *residual, long long *__restrict__ acc_zero) {
  constexpr int kIters = (kRows * kRank + kThreads - 1) / kThreads;
  __shared__ __align__(16) float act[kRows * kRank];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int pair = lane / 16;
  const int s = (lane / 4) % 4;
  const int quarter = lane % 4;
  const int h = (static_cast<int>(blockIdx.x) * kWarps + warp) * 2 + pair;
  const std::int64_t o = static_cast<std::int64_t>(s) * kHidden + h;

  uint4 wv[kUpVec];
  {
    const auto *codes = reinterpret_cast<const uint4 *>(w + o * kRank);
#pragma unroll
    for (int i = 0; i < kUpVec; ++i) wv[i] = __ldcs(codes + quarter + 4 * i);
  }
  const float scale = __bfloat162float(__ldcs(up_scales + o));
  float dscale[kIters];
#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    const int i = tid + it * kThreads;
    dscale[it] = i < kRows * kRank ? __bfloat162float(__ldcs(down_scales + i % kRank)) : 0.0F;
  }
  float pinj[kRows];
  float res[kRows];
  if constexpr (kPending) {
    if (quarter == 0) {
#pragma unroll
      for (int t = 0; t < kRows; ++t) {
        pinj[t] = pending.inj[t * kStreams + s];
        res[t] = __bfloat162float(residual[t * kWidth + o]);
      }
    }
  }
  if constexpr (kPdl) ignis::pdl::wait();

  float dp[kIters][kStreams];
#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    const int i = tid + it * kThreads;
    if (i < kRows * kRank) {
      const int t = i / kRank;
      const int k = i % kRank;
#pragma unroll
      for (int q = 0; q < kStreams; ++q) dp[it][q] = __ldcg(down_part + (q * kRows + t) * kRank + k);
    }
  }
  float nrm[kRows];
#pragma unroll
  for (int t = 0; t < kRows; ++t) nrm[t] = __bfloat162float(__ldcg(normed + t * kWidth + o));
  float py[kRows];
  if constexpr (kPending) {
    if (quarter == 0) {
#pragma unroll
      for (int t = 0; t < kRows; ++t) py[t] = __bfloat162float(__ldcg(pending.y + t * kHidden + h));
    }
  }
#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    const int i = tid + it * kThreads;
    if (i < kRows * kRank) {
      float sum = 0.0F;
#pragma unroll
      for (int q = 0; q < kStreams; ++q) sum += dp[it][q];
      const float down = bf(sum * dscale[it]);
      const float d = bf(down / static_cast<float>(kStreams));
      act[i] = bf(d / (1.0F + __expf(-d)));
    }
  }
  if (inject_part != nullptr && blockIdx.x == 0 && tid < kRows * kStreams) {
    const int t = tid / kStreams;
    const int q = tid % kStreams;
    inj[t * kStreams + q] = inject_weight(inject_part + t * kStreams * kStreams, q, kStreams);
  }
  __syncthreads();

  float acc[kRows];
#pragma unroll
  for (int t = 0; t < kRows; ++t) acc[t] = 0.0F;
#pragma unroll
  for (int i8 = 0; i8 < kUpVec; ++i8) {
    const int vv = quarter + 4 * i8;
    const auto *cp = reinterpret_cast<const uint16_t *>(&wv[i8]);
    float2 wf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) wf[i] = e4m3x2(cp[i]);
#pragma unroll
    for (int t = 0; t < kRows; ++t) {
      const float4 *a = reinterpret_cast<const float4 *>(&act[t * kRank + vv * 16]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 av = a[i];
        acc[t] = fmaf(wf[2 * i].x, av.x, acc[t]);
        acc[t] = fmaf(wf[2 * i].y, av.y, acc[t]);
        acc[t] = fmaf(wf[2 * i + 1].x, av.z, acc[t]);
        acc[t] = fmaf(wf[2 * i + 1].y, av.w, acc[t]);
      }
    }
  }
  const int leader = lane & ~15;
#pragma unroll
  for (int t = 0; t < kRows; ++t) {
    float dot = acc[t];
    dot += __shfl_xor_sync(0xffffffffU, dot, 1);
    dot += __shfl_xor_sync(0xffffffffU, dot, 2);
    const float up = bf(dot * scale);
    const float m = bf(sigmoid(up));
    const float term = bf(m * nrm[t]);
    float sum = 0.0F;
#pragma unroll
    for (int q = 0; q < kStreams; ++q) sum += __shfl_sync(0xffffffffU, term, leader + 4 * q);
    if (lane == leader) x[t * kHidden + h] = __float2bfloat16(sum / static_cast<float>(kStreams));
  }
  if constexpr (kPending) {
    if (quarter == 0) {
#pragma unroll
      for (int t = 0; t < kRows; ++t) {
        const float injection = bf(py[t] * pinj[t]);
        residual[t * kWidth + o] = __float2bfloat16(res[t] + injection);
        if (acc_zero != nullptr && s == 0) acc_zero[t * kHidden + h] = 0;
      }
    }
  }
}

// ---- host side --------------------------------------------------------------------------------

const __nv_bfloat16 *fp8_scales(const fn::Linear &w) {
  const std::size_t codes = static_cast<std::size_t>(w.rows) * w.cols;
  return reinterpret_cast<const __nv_bfloat16 *>(static_cast<const uint8_t *>(w.data) + (codes + 255) / 256 * 256);
}

// The scratch a bench mix writes between its launches.
struct Scratch {
  __nv_bfloat16 *normed = nullptr;  // [rows][streams * hidden]
  float *inject_part = nullptr;     // [rows][streams][streams]
  float *down_part = nullptr;       // [streams][rows][rank]
};

enum Variant : int { kToday = 0, kCopy, kHoist, kPdlVariant, kProduct, kVariants };
const char *const kVariantName[kVariants] = {"today", "copy", "hoist", "pdl", "product"};

bool ok(const char *what) {
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(err));
    return false;
  }
  return true;
}

// The launch of a candidate down kernel, by row count and pending kind.
template <int kRows, PendingKind kPending, bool kPdl>
void launch_c_down(const fn::HcWeights &w, const void *hidden, const Scratch &sc, const PendingArgs &p, bool with_inject,
                   cudaStream_t st) {
  constexpr int kMin = kRows <= 3 ? 2 : 1;
  const std::size_t smem = static_cast<std::size_t>(kRows) * kHidden * 2;
  c_norm_down<kRows, kPending, kPdl, kMin><<<dim3(kRank / kWarps + 1, kStreams), kThreads, smem, st>>>(
      static_cast<const __nv_bfloat16 *>(hidden), static_cast<const __nv_bfloat16 *>(w.hc_norm),
      with_inject ? static_cast<const __nv_bfloat16 *>(w.block_inject) : nullptr,
      static_cast<const uint8_t *>(w.mix_down.data), sc.normed, sc.inject_part, sc.down_part, kEps, p);
}

template <int kRows, bool kPending, bool kPdl>
void launch_c_up(const fn::HcWeights &w, const Scratch &sc, bool with_inject, void *x, float *inj, const PendingArgs &p,
                 __nv_bfloat16 *residual, long long *acc_zero, cudaStream_t st) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(kHidden / (2 * kWarps));
  cfg.blockDim = dim3(kThreads);
  cfg.stream = st;
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = kPdl ? 1 : 0;
  CUDA_OK(cudaLaunchKernelEx(&cfg, c_up_reduce<kRows, kPending, kPdl>, static_cast<const uint8_t *>(w.mix_up.data),
                             fp8_scales(w.mix_up), static_cast<const float *>(sc.down_part), fp8_scales(w.mix_down),
                             static_cast<const __nv_bfloat16 *>(sc.normed),
                             with_inject ? static_cast<const float *>(sc.inject_part) : nullptr,
                             static_cast<__nv_bfloat16 *>(x), inj, p, residual, acc_zero));
}

template <int kRows, bool kPdl>
bool c_mix_rows(const fn::HcWeights &w, const void *hidden, void *x, float *inj, const Scratch &sc, const PendingArgs &p,
                PendingKind kind, cudaStream_t st, int part) {
  const bool with_inject = w.block_inject != nullptr && inj != nullptr;
  auto *residual = static_cast<__nv_bfloat16 *>(const_cast<void *>(hidden));
  long long *acc_zero = kind == kCombine ? const_cast<long long *>(p.acc) : nullptr;
  if (part != 2) {
    if (kind == kNothing) {
      launch_c_down<kRows, kNothing, kPdl>(w, hidden, sc, p, with_inject, st);
    } else if constexpr (kRows == 1) {
      if (kind == kInject) {
        launch_c_down<kRows, kInject, kPdl>(w, hidden, sc, p, with_inject, st);
      } else {
        launch_c_down<kRows, kCombine, kPdl>(w, hidden, sc, p, with_inject, st);
      }
    }
    if (!ok("candidate down")) return false;
  }
  if (part != 1) {
    if (kind == kNothing) {
      launch_c_up<kRows, false, kPdl && true>(w, sc, with_inject, x, inj, p, residual, acc_zero, st);
    } else {
      launch_c_up<kRows, true, kPdl && true>(w, sc, with_inject, x, inj, p, residual, acc_zero, st);
    }
    if (!ok("candidate up")) return false;
  }
  return true;
}

// today's kernels copied: mix() of hc.cu on the decode route, FP8 projections.
bool copy_mix(const fn::HcWeights &w, const void *hidden, int rows, void *x, float *inj, const Scratch &sc,
              const PendingArgs &pending, PendingKind kind, cudaStream_t st, int part) {
  const bool with_inject = w.block_inject != nullptr && inj != nullptr;
  const auto *in = static_cast<const __nv_bfloat16 *>(hidden);
  const auto *block_inject = with_inject ? static_cast<const __nv_bfloat16 *>(w.block_inject) : nullptr;
  const bool fused = rows <= 3;
  auto *residual = static_cast<__nv_bfloat16 *>(const_cast<void *>(hidden));
  long long *acc_zero = kind == kCombine ? const_cast<long long *>(pending.acc) : nullptr;
  if (part != 2) {
    if (!fused) {
      hc_norm<<<dim3(kStreams, rows), kThreads, 0, st>>>(in, static_cast<const __nv_bfloat16 *>(w.hc_norm), block_inject,
                                                       sc.normed, sc.inject_part, kStreams, kHidden, kEps);
      hc_down_split<true><<<dim3(kRank / kWarps, kStreams), kThreads, 0, st>>>(w.mix_down.data, sc.normed, sc.down_part,
                                                                             kRank, kStreams, kHidden, rows);
    } else {
      const dim3 grid(kRank / kWarps + 1, kStreams);
      const std::size_t bytes = static_cast<std::size_t>(rows) * kHidden * 2;
      const auto *norm_w = static_cast<const __nv_bfloat16 *>(w.hc_norm);
      if (kind == kNothing) {
        hc_norm_down<true, kNothing><<<grid, kThreads, bytes, st>>>(in, norm_w, block_inject, w.mix_down.data, sc.normed,
                                                                    sc.inject_part, sc.down_part, kRank, kStreams,
                                                                    kHidden, rows, kEps, pending);
      } else if (kind == kInject) {
        hc_norm_down<true, kInject><<<grid, kThreads, bytes, st>>>(in, norm_w, block_inject, w.mix_down.data, sc.normed,
                                                                   sc.inject_part, sc.down_part, kRank, kStreams,
                                                                   kHidden, rows, kEps, pending);
      } else {
        hc_norm_down<true, kCombine><<<grid, kThreads, bytes, st>>>(in, norm_w, block_inject, w.mix_down.data, sc.normed,
                                                                    sc.inject_part, sc.down_part, kRank, kStreams,
                                                                    kHidden, rows, kEps, pending);
      }
    }
    if (!ok("copy down")) return false;
  }
  if (part != 1) {
    hc_up_reduce<true><<<kHidden / (2 * kWarps), kThreads, 0, st>>>(
        w.mix_up.data, fp8_scales(w.mix_up), sc.down_part, fp8_scales(w.mix_down), sc.normed,
        with_inject ? sc.inject_part : nullptr, static_cast<__nv_bfloat16 *>(x), with_inject ? inj : nullptr, kRank,
        kHidden, rows, pending, residual, acc_zero);
    if (!ok("copy up")) return false;
  }
  return true;
}

// One layer's operands at `rows` rows.
struct Round {
  int rows = 0;
  std::vector<fn::HcWeights> w;             // [kMixes]: attention mix 2l, MoE mix 2l + 1
  std::vector<void *> w_gate;               // [kLayers]
  void *residual = nullptr;                 // BF16 [rows][streams * hidden]
  std::vector<void *> x;                    // [kMixes] BF16 [rows][hidden]
  std::vector<float *> inj;                 // [kMixes] fp32 [rows][streams]
  std::vector<void *> y_attn;               // [kLayers] BF16 [rows][hidden], the attention's output
  std::vector<void *> y_moe;                // [kLayers] BF16 [rows][hidden], the combine's output
  std::vector<long long *> acc;             // [kLayers] int64 [rows][hidden]
  std::vector<float *> shared;              // [kLayers] fp32 [rows][hidden]
  std::vector<uint16_t> residual_init;
  std::vector<std::vector<long long>> acc_init;
  Scratch sc;
  ninfer::DeviceArena *arena = nullptr;
};

// The pending inject (and combine) mix m carries, product form and kernel form.
fn::PendingInject pending_of(const Round &r, int m) {
  fn::PendingInject p;
  const int l = m / 2;
  if (m % 2 == 1) {  // the MoE mix: the attention's inject
    p.y = r.y_attn[l];
    p.inj = r.inj[m - 1];
  } else if (l > 0) {  // the attention mix: the previous layer's MoE combine and inject
    p.y = r.y_moe[l - 1];
    p.inj = r.inj[m - 1];
    p.acc = reinterpret_cast<int64_t *>(r.acc[l - 1]);
    p.shared = r.shared[l - 1];
    p.x = r.x[m - 1];
    p.w_gate = r.w_gate[l - 1];
  }
  return p;
}

PendingArgs args_of(const fn::PendingInject &p) {
  PendingArgs a;
  a.y = static_cast<__nv_bfloat16 *>(p.y);
  a.inj = p.inj;
  a.acc = reinterpret_cast<const long long *>(p.acc);
  a.shared = p.shared;
  a.x = static_cast<const __nv_bfloat16 *>(p.x);
  a.w_gate = static_cast<const __nv_bfloat16 *>(p.w_gate);
  return a;
}

fn::Geometry geometry() {
  fn::Geometry g;
  g.streams = kStreams;
  g.hidden = kHidden;
  g.hc_rank = kRank;
  g.rms_norm_eps = kEps;
  return g;
}

// The round's 96 mixes (and the last layer's flush) by `variant`. `part`: 0 every launch, 1 the
// down launches only, 2 the up launches only (the split timing; the bench's own variants).
bool run_round(Round &r, int variant, cudaStream_t st, int part = 0) {
  const fn::Geometry g = geometry();
  for (int m = 0; m < kMixes; ++m) {
    const fn::PendingInject pending = pending_of(r, m);
    if (variant == kToday || variant == kProduct) {
      // today: the product with the overlap route off; product: with it on (fusion.h's HcOverlap).
      fn::set_fused(fn::Fusion::HcOverlap, variant == kProduct);
      if (fn::fn_hc_mix_after(g, r.w[m], pending, r.residual, r.rows, r.x[m], r.inj[m], *r.arena, st) != 0) return false;
      continue;
    }
    // Every bench variant folds at one row and flushes past it, as fn_hc_mix_after does.
    PendingArgs p;
    PendingKind kind = kNothing;
    if (pending.pending()) {
      if (r.rows == 1) {
        p = args_of(pending);
        kind = pending.acc != nullptr ? kCombine : kInject;
      } else if (part != 2 && fn::fn_hc_flush(g, pending, r.residual, r.rows, st) != 0) {
        return false;
      }
    }
    bool good = false;
    if (variant == kCopy) {
      good = copy_mix(r.w[m], r.residual, r.rows, r.x[m], r.inj[m], r.sc, p, kind, st, part);
    } else {
      const bool pdl = variant == kPdlVariant;
      switch (r.rows) {
        case 1: good = pdl ? c_mix_rows<1, true>(r.w[m], r.residual, r.x[m], r.inj[m], r.sc, p, kind, st, part)
                           : c_mix_rows<1, false>(r.w[m], r.residual, r.x[m], r.inj[m], r.sc, p, kind, st, part); break;
        case 3: good = pdl ? c_mix_rows<3, true>(r.w[m], r.residual, r.x[m], r.inj[m], r.sc, p, kind, st, part)
                           : c_mix_rows<3, false>(r.w[m], r.residual, r.x[m], r.inj[m], r.sc, p, kind, st, part); break;
        case 8: good = pdl ? c_mix_rows<8, true>(r.w[m], r.residual, r.x[m], r.inj[m], r.sc, p, kind, st, part)
                           : c_mix_rows<8, false>(r.w[m], r.residual, r.x[m], r.inj[m], r.sc, p, kind, st, part); break;
        default: std::fprintf(stderr, "the candidates take 1, 3 or 8 rows\n"); return false;
      }
    }
    if (!good) return false;
  }
  if (part == 0) {
    fn::PendingInject last = pending_of(r, kMixes);  // the last layer's MoE combine and inject
    // pending_of(kMixes) names layer kLayers' attention mix; its operands are layer 47's.
    if (fn::fn_hc_flush(g, last, r.residual, r.rows, st) != 0) return false;
  }
  return true;
}

// Every output of a round, on the host.
struct Outputs {
  std::vector<std::vector<uint8_t>> parts;
};

void reset(Round &r, bool perturb = false) {
  std::vector<uint16_t> res = r.residual_init;
  // A change the first flush's BF16 rounding cannot absorb (a one-ulp one can vanish there):
  // mantissa bit 6 of one element of every row.
  if (perturb) {
    for (int t = 0; t < r.rows; ++t) res[static_cast<std::size_t>(t) * kWidth + 1234] ^= 0x0040;
  }
  CUDA_OK(cudaMemcpy(r.residual, res.data(), res.size() * 2, cudaMemcpyHostToDevice));
  for (int l = 0; l < kLayers; ++l) {
    CUDA_OK(cudaMemcpy(r.acc[l], r.acc_init[l].data(), r.acc_init[l].size() * 8, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemset(r.y_moe[l], 0xFF, static_cast<std::size_t>(r.rows) * kHidden * 2));
  }
  for (int m = 0; m < kMixes; ++m) {
    CUDA_OK(cudaMemset(r.x[m], 0xFF, static_cast<std::size_t>(r.rows) * kHidden * 2));
    CUDA_OK(cudaMemset(r.inj[m], 0xFF, static_cast<std::size_t>(r.rows) * kStreams * 4));
  }
  CUDA_OK(cudaMemset(r.sc.normed, 0xFF, static_cast<std::size_t>(r.rows) * kWidth * 2));
  CUDA_OK(cudaMemset(r.sc.down_part, 0xFF, static_cast<std::size_t>(kStreams) * r.rows * kRank * 4));
  CUDA_OK(cudaMemset(r.sc.inject_part, 0xFF, static_cast<std::size_t>(r.rows) * kStreams * kStreams * 4));
  CUDA_OK(cudaDeviceSynchronize());
}

Outputs collect(const Round &r) {
  Outputs o;
  const std::size_t row = static_cast<std::size_t>(r.rows) * kHidden;
  for (int m = 0; m < kMixes; ++m) {
    o.parts.push_back(download(r.x[m], row * 2));
    o.parts.push_back(download(r.inj[m], static_cast<std::size_t>(r.rows) * kStreams * 4));
  }
  for (int l = 0; l < kLayers; ++l) {
    o.parts.push_back(download(r.y_moe[l], row * 2));
    o.parts.push_back(download(r.acc[l], row * 8));
  }
  o.parts.push_back(download(r.residual, row * kStreams * 2));
  return o;
}

// Differing bytes' share (in elements of 2 bytes) between two runs' outputs.
std::size_t differing(const Outputs &a, const Outputs &b, std::size_t *total) {
  std::size_t diff = 0;
  *total = 0;
  for (std::size_t i = 0; i < a.parts.size(); ++i) {
    for (std::size_t j = 0; j + 1 < a.parts[i].size(); j += 2) {
      diff += (a.parts[i][j] != b.parts[i][j] || a.parts[i][j + 1] != b.parts[i][j + 1]) ? 1 : 0;
      ++*total;
    }
  }
  return diff;
}

void bench(int rows, int replays, bool split) {
  Round r;
  r.rows = rows;
  ninfer::DeviceArena arena(fn::fn_hc_mix_scratch_bytes(geometry(), rows) + (1u << 20));
  r.arena = &arena;
  for (int m = 0; m < kMixes; ++m) {
    const auto seed = static_cast<uint32_t>(97 * m + 11);
    fn::HcWeights w;
    w.hc_norm = random_bf16(kWidth, 0.2F, seed + 1);
    w.mix_down = {random_fp8(kRank, kWidth, 1.5e-3F, seed + 2), kRank, kWidth, fn::WeightFormat::Fp8RowScale};
    w.mix_up = {random_fp8(kWidth, kRank, 4e-3F, seed + 3), kWidth, kRank, fn::WeightFormat::Fp8RowScale};
    w.block_inject = random_bf16(static_cast<std::size_t>(kStreams) * kWidth, 0.02F, seed + 4);
    r.w.push_back(w);
  }
  const std::size_t row = static_cast<std::size_t>(rows) * kHidden;
  for (int l = 0; l < kLayers; ++l) {
    r.w_gate.push_back(random_bf16(kHidden, 0.05F, 0x3E7U + l));
    r.y_attn.push_back(random_bf16(row, 1.0F, 0x1E7U + 13 * l + rows));
    void *ym = nullptr;
    CUDA_OK(cudaMalloc(&ym, row * 2));
    r.y_moe.push_back(ym);
    std::vector<long long> acc(row);
    std::vector<float> shared(row);
    uint32_t seed = 0xACC0U + 31 * l + rows;
    for (std::size_t i = 0; i < row; ++i) {
      const double routed = static_cast<double>(lcg(seed) >> 8) / 16777216.0 * 4.0 - 2.0;
      acc[i] = static_cast<long long>(std::llround(routed * 4294967296.0));
      shared[i] = static_cast<float>(static_cast<double>(lcg(seed) >> 8) / 16777216.0 * 2.0 - 1.0);
    }
    r.acc.push_back(static_cast<long long *>(upload_bytes(acc.data(), row * 8)));
    r.acc_init.push_back(acc);
    r.shared.push_back(static_cast<float *>(upload_bytes(shared.data(), row * 4)));
  }
  for (int m = 0; m < kMixes; ++m) {
    void *x = nullptr;
    float *inj = nullptr;
    CUDA_OK(cudaMalloc(&x, row * 2));
    CUDA_OK(cudaMalloc(&inj, static_cast<std::size_t>(rows) * kStreams * 4));
    r.x.push_back(x);
    r.inj.push_back(inj);
  }
  r.residual_init = host_bf16(row * kStreams, 2.0F, 0x4C0U + rows);
  CUDA_OK(cudaMalloc(&r.residual, row * kStreams * 2));
  CUDA_OK(cudaMalloc(&r.sc.normed, row * kStreams * 2));
  CUDA_OK(cudaMalloc(&r.sc.down_part, static_cast<std::size_t>(kStreams) * rows * kRank * 4));
  CUDA_OK(cudaMalloc(&r.sc.inject_part, static_cast<std::size_t>(rows) * kStreams * kStreams * 4));

  cudaStream_t st = nullptr;
  CUDA_OK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

  // Numerics: every variant's outputs against today's, eager, and once more from its graph.
  Outputs ref;
  reset(r);
  if (!run_round(r, kToday, st)) std::exit(1);
  CUDA_OK(cudaStreamSynchronize(st));
  ref = collect(r);
  std::size_t total = 0;
  {
    reset(r, true);
    if (!run_round(r, kToday, st)) std::exit(1);
    CUDA_OK(cudaStreamSynchronize(st));
    const std::size_t d = differing(ref, collect(r), &total);
    std::printf("hc rows %d: power: one residual element per row moved (mantissa bit 6) moves %zu of %zu outputs "
                "(%.2f%%)\n",
                rows, d, total, 100.0 * static_cast<double>(d) / static_cast<double>(total));
  }
  // The candidates are instantiated at 1, 3 and 8 rows; at the others only the product's two routes run.
  const bool candidates = rows == 1 || rows == 3 || rows == 8;
  const std::vector<int> active = candidates ? std::vector<int>{kToday, kCopy, kHoist, kPdlVariant, kProduct}
                                             : std::vector<int>{kToday, kProduct};
  std::vector<Graph> graphs;
  for (int v : active) {
    reset(r);
    if (!run_round(r, v, st)) std::exit(1);
    CUDA_OK(cudaStreamSynchronize(st));
    const std::size_t eager = differing(ref, collect(r), &total);
    graphs.push_back(capture(st, [&](cudaStream_t s) { return run_round(r, v, s); }));
    reset(r);
    CUDA_OK(cudaGraphLaunch(graphs.back().exec, st));
    CUDA_OK(cudaStreamSynchronize(st));
    const std::size_t graph = differing(ref, collect(r), &total);
    std::printf("hc rows %d: %-6s against today: %zu of %zu outputs differ eager, %zu from its graph -> %s\n", rows,
                kVariantName[v], eager, total, graph, eager == 0 && graph == 0 ? "bit-identical" : "DIFFERENT");
  }
  const std::vector<double> us = time_graphs(graphs, replays, st);
  std::printf("hc rows %d: us per layer (two mixes) / per mix:", rows);
  for (std::size_t i = 0; i < active.size(); ++i) {
    std::printf("  %s %.2f / %.2f", kVariantName[active[i]], us[i] / kLayers, us[i] / kMixes);
  }
  std::printf("\nhc rows %d: saved per layer against today:", rows);
  for (std::size_t i = 1; i < active.size(); ++i) {
    std::printf("  %s %.2f", kVariantName[active[i]], (us[0] - us[i]) / kLayers);
  }
  std::printf("\n");
  destroy(graphs);

  if (split && candidates) {
    // The down launches alone, then the up launches alone (inputs left by a full run).
    for (int part = 1; part <= 2; ++part) {
      std::vector<Graph> pg;
      for (int v = kCopy; v <= kPdlVariant; ++v) {
        pg.push_back(capture(st, [&](cudaStream_t s) { return run_round(r, v, s, part); }));
      }
      const std::vector<double> pu = time_graphs(pg, replays, st);
      std::printf("hc rows %d: %s launches alone, us per mix:", rows, part == 1 ? "down (+ flush)" : "up");
      for (int v = kCopy; v <= kPdlVariant; ++v) std::printf("  %s %.2f", kVariantName[v], pu[v - kCopy] / kMixes);
      std::printf("\n");
      destroy(pg);
    }
  }
  std::fflush(stdout);
  CUDA_OK(cudaStreamDestroy(st));
  for (auto &w : r.w) {
    CUDA_OK(cudaFree(const_cast<void *>(w.hc_norm)));
    CUDA_OK(cudaFree(const_cast<void *>(w.mix_down.data)));
    CUDA_OK(cudaFree(const_cast<void *>(w.mix_up.data)));
    CUDA_OK(cudaFree(const_cast<void *>(w.block_inject)));
  }
  for (void *p : r.w_gate) CUDA_OK(cudaFree(p));
  for (void *p : r.y_attn) CUDA_OK(cudaFree(p));
  for (void *p : r.y_moe) CUDA_OK(cudaFree(p));
  for (auto *p : r.acc) CUDA_OK(cudaFree(p));
  for (auto *p : r.shared) CUDA_OK(cudaFree(p));
  for (void *p : r.x) CUDA_OK(cudaFree(p));
  for (auto *p : r.inj) CUDA_OK(cudaFree(p));
  CUDA_OK(cudaFree(r.residual));
  CUDA_OK(cudaFree(r.sc.normed));
  CUDA_OK(cudaFree(r.sc.down_part));
  CUDA_OK(cudaFree(r.sc.inject_part));
}

}  // namespace hc

// ==== route: the MoE mix, the router's logits and residency's routed demand step ==============
//
// Per layer, as program.cu's MoE sublayer runs it up to the experts: the MoE mix (the attention's
// inject pending), the router's logits (main stream), the routed demand step (the selection and
// the resolve, a programmatic dependent of the logits) and its demand copy, and with --branch 1
// the lookahead router and the prefetch half on the branch residency forks. 48 layers of distinct
// weights; a residency at Flash-Next's catalog shape (48 x 512 experts, 8 classes of 2,600 slots,
// the bench_residency geometry) with 4 KiB records, so a miss costs its decision and a token copy,
// not PCIe. The router's weights favour 48 hot experts per layer (rows three times the norm), so
// after a warm-up most selections hit; the residual moves every replay (the pending inject), so
// every replay selects anew. Variants (fusion.h): today (HcOverlap off), hc (on). Numerics: three
// rounds from a fresh residency per variant, then every layer's logits, ids, weights and lookahead
// logits, every layer's residency report (status, its six lists of keys), the counters and the
// residual against today's, bit for bit.
namespace route {

namespace fn = ignis::flash_next;
using hc::differing;
using hc::Outputs;

constexpr int kLayers = 48;
constexpr uint32_t kExperts = IGNIS_MOE_EXPERTS;
constexpr uint32_t kTopK = IGNIS_MOE_TOP_K;
constexpr uint32_t kWidth = 16;
constexpr uint64_t kRecord = 4096;
constexpr int kHot = 48;

#define RES_OK(expr)                                                                             \
  do {                                                                                           \
    if ((expr) != 0) {                                                                           \
      std::fprintf(stderr, "%s:%d %s: %s / %s\n", __FILE__, __LINE__, #expr, ignis_residency_last_error(), \
                   ignis_moe_last_error());                                                      \
      std::exit(1);                                                                              \
    }                                                                                            \
  } while (0)

// Two router and resolve candidates were measured here too (2026-11-11, bit-identical, the
// product's diff kept in fn-kern's .scratch/fn-kern/router-resolve-candidates.patch): the logits
// as a programmatic dependent of the mix's up launch, fetching their weights during it (0.76 /
// 0.17 / 0.38 us a layer at 1 / 3 / 8 rows, without the branch; with it 0.15 / 0.13 slower and
// 6.1 slower at 8 rows), and the resolve's state loaded before its wait for the logits with
// find_slot's loads batched (-0.06 / -0.06 / 0.00). Neither reached the round's rule; the
// variants left are today's and the mix's overlap route.
enum Variant : int { kToday = 0, kHc, kVariants };
const char *const kName[kVariants] = {"today", "hc"};

void set_variant(int v) { fn::set_fused(fn::Fusion::HcOverlap, v != kToday); }

struct Shared {
  int rows = 0;
  std::vector<fn::HcWeights> mix;      // [kLayers] the MoE mixes
  std::vector<void *> router;          // [kLayers] BF16 [512][2560]
  std::vector<void *> y_attn;          // [kLayers] BF16 [rows][2560]
  std::vector<uint8_t> k2;
  std::vector<uint64_t> offsets;
  std::vector<uint16_t> residual_init;
};

// One variant's buffers and residency.
struct Lane {
  ignis_residency *res = nullptr;
  void *residual = nullptr;
  std::vector<void *> x;               // [kLayers]
  std::vector<float *> inj;            // [kLayers + 1]: inj[0] the pending inject's weights
  std::vector<float *> logits;         // [kLayers]
  std::vector<float *> look;           // [kLayers]
  std::vector<int32_t *> ids;          // [kLayers]
  std::vector<float *> weights;        // [kLayers]
  cudaEvent_t lookahead_read = nullptr;
  ninfer::DeviceArena *arena = nullptr;
};

ignis_residency *make_residency(const Shared &s) {
  ignis_residency_desc desc{};
  desc.layers = kLayers;
  desc.experts = kExperts;
  for (int c = 0; c < IGNIS_RESIDENCY_CLASSES; ++c) {
    desc.capacity[c] = 2600;
    desc.record_bytes[c] = kRecord;
  }
  desc.max_tokens = 8;
  desc.lookahead_width = kWidth;
  desc.prefill_lookahead_width = kTopK;
  desc.prefetch_budget_one_row_bytes = 8 * kRecord;
  desc.prefetch_budget_per_row_bytes = 4 * kRecord;
  desc.staging_half_bytes = kExperts * 2 * kRecord;
  desc.host_pool_bytes = s.offsets.size() * kRecord;
  desc.copy_blocks = 16;
  desc.report = 1;
  ignis_residency *r = nullptr;
  RES_OK(ignis_residency_create(&desc, s.k2.data(), s.offsets.data(), &r));
  return r;
}

void make_lane(const Shared &s, Lane &l) {
  const std::size_t row = static_cast<std::size_t>(s.rows) * hc::kHidden;
  l.res = make_residency(s);
  CUDA_OK(cudaMalloc(&l.residual, row * hc::kStreams * 2));
  for (int i = 0; i <= kLayers; ++i) {
    float *inj = nullptr;
    CUDA_OK(cudaMalloc(&inj, static_cast<std::size_t>(s.rows) * hc::kStreams * 4));
    l.inj.push_back(inj);
  }
  for (int i = 0; i < kLayers; ++i) {
    void *x = nullptr;
    float *lg = nullptr, *lk = nullptr, *w = nullptr;
    int32_t *ids = nullptr;
    CUDA_OK(cudaMalloc(&x, row * 2));
    CUDA_OK(cudaMalloc(&lg, static_cast<std::size_t>(s.rows) * kExperts * 4));
    CUDA_OK(cudaMalloc(&lk, static_cast<std::size_t>(s.rows) * kExperts * 4));
    CUDA_OK(cudaMalloc(&ids, static_cast<std::size_t>(s.rows) * kTopK * 4));
    CUDA_OK(cudaMalloc(&w, static_cast<std::size_t>(s.rows) * kTopK * 4));
    l.x.push_back(x);
    l.logits.push_back(lg);
    l.look.push_back(lk);
    l.ids.push_back(ids);
    l.weights.push_back(w);
  }
  CUDA_OK(cudaEventCreateWithFlags(&l.lookahead_read, cudaEventDisableTiming));
  l.arena = new ninfer::DeviceArena(fn::fn_hc_mix_scratch_bytes(hc::geometry(), s.rows) + (1u << 20));
}

void free_lane(Lane &l) {
  ignis_residency_free(l.res);
  CUDA_OK(cudaFree(l.residual));
  for (auto *p : l.inj) CUDA_OK(cudaFree(p));
  for (auto *p : l.x) CUDA_OK(cudaFree(p));
  for (auto *p : l.logits) CUDA_OK(cudaFree(p));
  for (auto *p : l.look) CUDA_OK(cudaFree(p));
  for (auto *p : l.ids) CUDA_OK(cudaFree(p));
  for (auto *p : l.weights) CUDA_OK(cudaFree(p));
  CUDA_OK(cudaEventDestroy(l.lookahead_read));
  delete l.arena;
  l = Lane{};
}

void reset_lane(const Shared &s, Lane &l) {
  CUDA_OK(cudaMemcpy(l.residual, s.residual_init.data(), s.residual_init.size() * 2, cudaMemcpyHostToDevice));
  std::vector<float> ones(static_cast<std::size_t>(s.rows) * hc::kStreams, 1.0F);
  CUDA_OK(cudaMemcpy(l.inj[0], ones.data(), ones.size() * 4, cudaMemcpyHostToDevice));
  CUDA_OK(cudaDeviceSynchronize());
}

// With the lookahead branch (--branch 1) or without it (the default: the bench has no experts
// kernel to hide the branch behind, so with it the branch, not the main stream, sets the time).
bool g_branch = false;

// One round: the 48 layers' MoE mixes, routers and demand steps. The pending inject of layer l's
// mix is the attention's y with the previous mix's weights (layer 0: inj[0], all ones).
bool moe_round(const Shared &s, Lane &l, cudaStream_t st) {
  const fn::Geometry g = hc::geometry();
  for (int layer = 0; layer < kLayers; ++layer) {
    fn::PendingInject p;
    p.y = s.y_attn[layer];
    p.inj = l.inj[layer];
    if (fn::fn_hc_mix_after(g, s.mix[layer], p, l.residual, s.rows, l.x[layer], l.inj[layer + 1], *l.arena, st) != 0) {
      return false;
    }
    if (ignis_moe_router_logits(l.x[layer], s.rows, s.router[layer], l.logits[layer], st) != 0) return false;
    void *branch = nullptr;
    void **lookahead = g_branch && layer + 1 < kLayers ? &branch : nullptr;
    if (ignis_residency_step_demand_routed(l.res, layer, IGNIS_RESIDENCY_DECODE, l.logits[layer], l.ids[layer],
                                           l.weights[layer], s.rows, st, lookahead) != 0) {
      return false;
    }
    if (branch != nullptr) {
      const auto b = static_cast<cudaStream_t>(branch);
      if (ignis_moe_router_logits(l.x[layer], s.rows, s.router[layer + 1], l.look[layer], b) != 0) return false;
      if (cudaEventRecord(l.lookahead_read, b) != cudaSuccess) return false;
      if (ignis_residency_step_prefetch(l.res, l.look[layer], s.rows) != 0) return false;
    }
    // The next mix rewrites the residual and x: the lookahead router must have read x.
    if (branch != nullptr && cudaStreamWaitEvent(st, l.lookahead_read, 0) != cudaSuccess) return false;
  }
  return ignis_residency_join(l.res, st) == 0;
}

// Everything a round leaves that the variants must agree on.
Outputs collect(const Shared &s, Lane &l) {
  Outputs o;
  for (int layer = 0; layer < kLayers; ++layer) {
    o.parts.push_back(download(l.logits[layer], static_cast<std::size_t>(s.rows) * kExperts * 4));
    o.parts.push_back(download(l.look[layer], static_cast<std::size_t>(s.rows) * kExperts * 4));
    o.parts.push_back(download(l.ids[layer], static_cast<std::size_t>(s.rows) * kTopK * 4));
    o.parts.push_back(download(l.weights[layer], static_cast<std::size_t>(s.rows) * kTopK * 4));
    o.parts.push_back(download(l.x[layer], static_cast<std::size_t>(s.rows) * hc::kHidden * 2));
    ignis_residency_report head{};
    std::vector<uint32_t> entries(static_cast<std::size_t>(IGNIS_RESIDENCY_LISTS) * 4 * kExperts, 0);
    RES_OK(ignis_residency_last_report(l.res, layer, &head, entries.data(), 4 * kExperts));
    std::vector<uint8_t> bytes(sizeof(head) + entries.size() * 4);
    std::memcpy(bytes.data(), &head, sizeof(head));
    std::memcpy(bytes.data() + sizeof(head), entries.data(), entries.size() * 4);
    o.parts.push_back(bytes);
  }
  ignis_residency_counters c{};
  RES_OK(ignis_residency_read_counters(l.res, &c));
  std::vector<uint8_t> cb(sizeof(c));
  std::memcpy(cb.data(), &c, sizeof(c));
  // The stall timer is a time, not a decision.
  std::memset(cb.data() + offsetof(ignis_residency_counters, stall_nanos), 0, sizeof(c.stall_nanos));
  o.parts.push_back(cb);
  o.parts.push_back(download(l.residual, s.residual_init.size() * 2));
  return o;
}

double hit_rate(Lane &l) {
  ignis_residency_counters c{};
  RES_OK(ignis_residency_read_counters(l.res, &c));
  double hits = 0, misses = 0;
  for (int k = 0; k < IGNIS_RESIDENCY_CLASSES; ++k) {
    hits += static_cast<double>(c.hits[k][IGNIS_RESIDENCY_DECODE]);
    misses += static_cast<double>(c.misses[k][IGNIS_RESIDENCY_DECODE]);
  }
  return hits / std::max(1.0, hits + misses);
}

double misses_of(Lane &l) {
  ignis_residency_counters c{};
  RES_OK(ignis_residency_read_counters(l.res, &c));
  double misses = 0;
  for (int k = 0; k < IGNIS_RESIDENCY_CLASSES; ++k) misses += static_cast<double>(c.misses[k][IGNIS_RESIDENCY_DECODE]);
  return misses;
}

void bench(int rows, int replays) {
  Shared s;
  s.rows = rows;
  const std::size_t row = static_cast<std::size_t>(rows) * hc::kHidden;
  for (int layer = 0; layer < kLayers; ++layer) {
    const auto seed = static_cast<uint32_t>(131 * layer + 7);
    fn::HcWeights w;
    w.hc_norm = random_bf16(hc::kWidth, 0.2F, seed + 1);
    w.mix_down = {random_fp8(hc::kRank, hc::kWidth, 1.5e-3F, seed + 2), hc::kRank, hc::kWidth,
                  fn::WeightFormat::Fp8RowScale};
    w.mix_up = {random_fp8(hc::kWidth, hc::kRank, 4e-3F, seed + 3), hc::kWidth, hc::kRank,
                fn::WeightFormat::Fp8RowScale};
    w.block_inject = random_bf16(static_cast<std::size_t>(hc::kStreams) * hc::kWidth, 0.02F, seed + 4);
    s.mix.push_back(w);
    // The router: hot experts' rows at three times the others' scale.
    std::vector<uint16_t> rw(static_cast<std::size_t>(kExperts) * hc::kHidden);
    uint32_t rs = seed + 5;
    for (uint32_t e = 0; e < kExperts; ++e) {
      const bool hot = (e * 7 + static_cast<uint32_t>(layer)) % (kExperts / kHot) == 0;
      const float scale = hot ? 0.06F : 0.02F;
      for (int k = 0; k < hc::kHidden; ++k) {
        rw[static_cast<std::size_t>(e) * hc::kHidden + k] =
            bf16_bits((static_cast<float>(lcg(rs) >> 8) / 16777216.0F * 2.0F - 1.0F) * scale);
      }
    }
    s.router.push_back(upload_bytes(rw.data(), rw.size() * 2));
    s.y_attn.push_back(random_bf16(row, 1.0F, 0x5E7U + 13 * layer + rows));
  }
  const uint64_t keys = static_cast<uint64_t>(kLayers) * kExperts * 2;
  std::vector<uint8_t> k2(keys);
  std::vector<uint64_t> offsets(keys);
  uint32_t ks = 301;
  const uint8_t classes[4] = {4, 5, 6, 8};
  for (uint64_t i = 0; i < keys; ++i) {
    k2[i] = classes[lcg(ks) >> 30];
    offsets[i] = i * kRecord;
  }
  s.k2 = k2;
  s.offsets = offsets;
  s.residual_init = host_bf16(row * hc::kStreams, 2.0F, 0x7A0U + rows);

  cudaStream_t st = nullptr;
  CUDA_OK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

  // Numerics: each variant from a fresh residency, three rounds eager.
  Outputs ref;
  for (int v = 0; v < kVariants; ++v) {
    set_variant(v);
    Lane l;
    make_lane(s, l);
    reset_lane(s, l);
    for (int i = 0; i < 3; ++i) {
      if (!moe_round(s, l, st)) {
        std::fprintf(stderr, "route: a round failed: %s / %s / %s\n", fn::fn_last_error(), ignis_moe_last_error(),
                     ignis_residency_last_error());
        std::exit(1);
      }
    }
    CUDA_OK(cudaStreamSynchronize(st));
    Outputs o = collect(s, l);
    if (v == kToday) {
      ref = o;
      std::printf("route rows %d: three rounds from empty: hit rate %.2f%%, %.0f misses\n", rows, 100.0 * hit_rate(l),
                  misses_of(l));
    } else {
      std::size_t total = 0;
      const std::size_t d = differing(ref, o, &total);
      std::printf("route rows %d: %-10s against today: %zu of %zu outputs differ -> %s\n", rows, kName[v], d, total,
                  d == 0 ? "bit-identical" : "DIFFERENT");
    }
    free_lane(l);
  }

  // Timing: a lane per variant, warmed by 8 eager rounds, one graph of a round each, replays
  // interleaved; misses per replayed round from the counters.
  std::vector<Lane> lanes(kVariants);
  std::vector<Graph> graphs;
  std::vector<double> misses_before(kVariants);
  for (int v = 0; v < kVariants; ++v) {
    set_variant(v);
    make_lane(s, lanes[v]);
    reset_lane(s, lanes[v]);
    for (int i = 0; i < 8; ++i) {
      if (!moe_round(s, lanes[v], st)) std::exit(1);
    }
    CUDA_OK(cudaStreamSynchronize(st));
    graphs.push_back(capture(st, [&](cudaStream_t c) { return moe_round(s, lanes[v], c); }));
    misses_before[v] = misses_of(lanes[v]);
  }
  set_variant(kHc);
  const std::vector<double> us = time_graphs(graphs, replays, st);
  std::printf("route rows %d: us per layer (MoE mix + router + routed demand step%s):", rows,
              g_branch ? " + branch" : "");
  for (int v = 0; v < kVariants; ++v) std::printf("  %s %.2f", kName[v], us[v] / kLayers);
  std::printf("\nroute rows %d: misses per layer while timed:", rows);
  const int rounds_timed = replays + 3;
  for (int v = 0; v < kVariants; ++v) {
    std::printf("  %s %.2f", kName[v], (misses_of(lanes[v]) - misses_before[v]) / (rounds_timed * kLayers));
  }
  std::printf("\nroute rows %d: saved per layer by the mix's overlap route: %.2f\n", rows,
              (us[kToday] - us[kHc]) / kLayers);
  std::fflush(stdout);
  destroy(graphs);
  for (auto &l : lanes) free_lane(l);
  CUDA_OK(cudaStreamDestroy(st));
  for (auto &w : s.mix) {
    CUDA_OK(cudaFree(const_cast<void *>(w.hc_norm)));
    CUDA_OK(cudaFree(const_cast<void *>(w.mix_down.data)));
    CUDA_OK(cudaFree(const_cast<void *>(w.mix_up.data)));
    CUDA_OK(cudaFree(const_cast<void *>(w.block_inject)));
  }
  for (void *p : s.router) CUDA_OK(cudaFree(p));
  for (void *p : s.y_attn) CUDA_OK(cudaFree(p));
}

}  // namespace route

}  // namespace

int main(int argc, char **argv) {
  std::string only = "hc";
  int rows_only = 0;
  int replays = 25;
  bool split = false;
  for (int i = 1; i + 1 < argc; i += 2) {
    if (std::strcmp(argv[i], "--only") == 0) {
      only = argv[i + 1];
    } else if (std::strcmp(argv[i], "--rows") == 0) {
      rows_only = std::atoi(argv[i + 1]);
    } else if (std::strcmp(argv[i], "--replays") == 0) {
      replays = std::max(3, std::atoi(argv[i + 1]));
    } else if (std::strcmp(argv[i], "--split") == 0) {
      split = std::atoi(argv[i + 1]) != 0;
    } else if (std::strcmp(argv[i], "--branch") == 0) {
      route::g_branch = std::atoi(argv[i + 1]) != 0;
    }
  }
  if (ignis_moe_prepare() != 0) {
    std::fprintf(stderr, "ignis_moe_prepare: %s\n", ignis_moe_last_error());
    return 1;
  }
  cudaDeviceProp prop{};
  CUDA_OK(cudaGetDeviceProperties(&prop, 0));
  std::printf("%s, %d SMs, L2 %d MB\n", prop.name, prop.multiProcessorCount, prop.l2CacheSize >> 20);
  if (only.find("hc") != std::string::npos) {
    for (int rows : {1, 2, 3, 4, 8}) {
      if (rows_only != 0 && rows != rows_only) continue;
      hc::bench(rows, replays, split);
    }
  }
  if (only.find("route") != std::string::npos) {
    for (int rows : {1, 3, 8}) {
      if (rows_only != 0 && rows != rows_only) continue;
      route::bench(rows, replays);
    }
  }
  return 0;
}
