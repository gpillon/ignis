// ignis kernel leaf: the MoE router -- OURS (kernel/include/ignis_moe.h). The numbers below are
// Flash-Next's; the sizes are the compiled set's (moe_set.cuh).
//
// Two launches, both graph-capturable and allocation-free (ignis_moe_router_logits is the first
// alone; residency's routed demand step runs the second's per-token selection itself):
//
//   logits   grid (token tiles of 16, expert groups). A CTA stages its tokens' BF16 rows in
//            shared memory; each warp takes whole experts, each lane a fixed set of 80 of the
//            2560 inputs (ten 16-byte chunks), accumulating BF16 x BF16 products (exact in
//            fp32) in a fixed order, then a fixed butterfly over the lanes. A logit's value
//            therefore depends only on its token and expert, never on T or the grid: the
//            decode and prefill shapes produce the same bits for the same token.
//   select   one warp per token: the 512 logits rounded to BF16 (the transformers module's
//            F.linear output dtype, measured by kernel/tests/fixtures/flash_next/record.py),
//            each packed with its expert into one 32-bit key ordered by (value descending,
//            expert ascending), ten rounds of a one-instruction warp max over the keys, and a
//            softmax over the ten in fp32 rounded to BF16 as the module returns it. A NaN logit
//            ranks as -inf, so a token whose input is not finite still gets ten distinct ids in
//            range (0..9 when every logit is NaN) and NaN weights, on which the expert ops trap;
//            nothing downstream indexes with a garbage id. It is a programmatic dependent launch:
//            its CTAs are scheduled while the logits run and wait for them on the device.
//
// GitHub #981: a decode call's logits are a programmatic dependent too, of the launch that writes x: the
// weights are in flight while that one drains, and the selection may be scheduled only once the logits'
// wait is over, so a launch behind the selection may read x before its own wait (the NVFP4 experts').
//
// At decode the weight (2.6 MB) is the whole cost; groups of 4 experts give 128 CTAs so the read
// spreads over the card, and each warp's weight loads are issued before the tokens are staged.
// GitHub #837: a wide call (more tokens than a tile, a prompt chunk) is FMA-bound instead. Its
// kernel stages a token tile for groups of 32 experts, and each warp runs its four experts' chains
// for all sixteen tokens at once: 64 independent chains a lane, each weight chunk converted once for
// sixteen tokens and the next chunk's loads in flight. Every chain is the narrow kernel's (the
// accumulator from 0, the lane's chunks in order, each chunk's products in order, the same
// butterfly), so a logit has the same bits on either kernel.
//
// GitHub #930: a prompt chunk's call (ignis_moe_router_prefill, ignis_moe_router_logits_prefill) runs
// its logits on the tensor cores instead (moe_router_mma.cu) and the same selection; these FP32
// kernels stay the decode and verify rounds' route, that route's oracle, and its route under
// IGNIS_ROUTER_MMA=0.

#include "moe_router_select.cuh"
#include "moe_set.cuh"
#include "pdl_launch.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace ignis_moe::IGNIS_MOE_SET {
namespace {

constexpr int kTokenTile = 16;
constexpr int kChunks = kHidden / 8 / 32;  // 16-byte chunks per lane: 10

__device__ __forceinline__ void fma_chunk(float &acc, const uint4 &x, const uint4 &w) {
  const __nv_bfloat162 *xp = reinterpret_cast<const __nv_bfloat162 *>(&x);
  const __nv_bfloat162 *wp = reinterpret_cast<const __nv_bfloat162 *>(&w);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 xf = __bfloat1622float2(xp[i]);
    const float2 wf = __bfloat1622float2(wp[i]);
    acc = fmaf(xf.x, wf.x, acc);
    acc = fmaf(xf.y, wf.y, acc);
  }
}

__global__ void router_logits_kernel(const __nv_bfloat16 *x, int tokens,
                                     const __nv_bfloat16 *__restrict__ w, int experts_per_cta,
                                     float *__restrict__ logits) {
  extern __shared__ uint4 xs[];  // [rows][kHidden / 8]
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  const int e_first = blockIdx.y * experts_per_cta + warp;
  const int e_end = (blockIdx.y + 1) * experts_per_cta;
  // The warp's first expert row is in flight while the tokens are staged.
  uint4 wr[kChunks];
  auto load_row = [&](int expert) {
    const uint4 *wg = reinterpret_cast<const uint4 *>(w + static_cast<size_t>(expert) * kHidden);
#pragma unroll
    for (int i = 0; i < kChunks; ++i) wr[i] = __ldg(wg + i * 32 + lane);
  };
  if (e_first < e_end) load_row(e_first);

  // A programmatic dependent of the launch before it, which may write x: x is read after the wait, with
  // coherent loads. The select launch may be scheduled only past it: the launch after the select reads
  // x before its own wait (moe_nvfp4_decode.cu).
  ignis::pdl::wait();
  ignis::pdl::launch_dependents();

  const int t0 = blockIdx.x * kTokenTile;
  const int rows = min(kTokenTile, tokens - t0);
  const uint4 *xg = reinterpret_cast<const uint4 *>(x + static_cast<size_t>(t0) * kHidden);
#pragma unroll 4
  for (int i = threadIdx.x; i < rows * (kHidden / 8); i += blockDim.x) xs[i] = __ldcg(xg + i);
  __syncthreads();

  for (int e = e_first; e < e_end; e += warps) {
    if (e != e_first) load_row(e);
    for (int t = 0; t < rows; ++t) {
      float acc = 0.0f;
#pragma unroll
      for (int i = 0; i < kChunks; ++i) fma_chunk(acc, xs[t * (kHidden / 8) + i * 32 + lane], wr[i]);
      acc = warp_sum(acc);
      if (lane == 0) logits[static_cast<size_t>(t0 + t) * kExperts + e] = acc;
    }
  }
}

// GitHub #837: a wide call's logits. A CTA's 8 warps take 32 experts of its token tile, 4 each; a
// lane holds the 16 x 4 accumulators of its fixed inputs (router_logits_kernel's), and for each of its
// chunks in order adds every product of that chunk to each accumulator in fma_chunk's order.
constexpr int kWideWarps = 8;
constexpr int kWideExperts = 4;  // per warp

__global__ void __launch_bounds__(kWideWarps * 32) router_logits_wide_kernel(const __nv_bfloat16 *__restrict__ x,
                                                                             int tokens,
                                                                             const __nv_bfloat16 *__restrict__ w,
                                                                             float *__restrict__ logits) {
  extern __shared__ uint4 xs[];  // [kTokenTile][kHidden / 8], rows past the call's zero
  // The select launch may be scheduled now; it waits for this grid on the device.
  ignis::pdl::launch_dependents();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int e0 = (blockIdx.y * kWideWarps + warp) * kWideExperts;
  const uint4 *wg = reinterpret_cast<const uint4 *>(w + static_cast<size_t>(e0) * kHidden);
  uint4 wr[kWideExperts];
#pragma unroll
  for (int e = 0; e < kWideExperts; ++e) wr[e] = __ldg(wg + e * (kHidden / 8) + lane);

  const int t0 = blockIdx.x * kTokenTile;
  const int rows = min(kTokenTile, tokens - t0);
  const uint4 *xg = reinterpret_cast<const uint4 *>(x + static_cast<size_t>(t0) * kHidden);
#pragma unroll 4
  for (int i = threadIdx.x; i < kTokenTile * (kHidden / 8); i += blockDim.x) {
    xs[i] = i < rows * (kHidden / 8) ? __ldg(xg + i) : make_uint4(0, 0, 0, 0);
  }
  __syncthreads();

  float acc[kTokenTile][kWideExperts];
#pragma unroll
  for (int t = 0; t < kTokenTile; ++t) {
#pragma unroll
    for (int e = 0; e < kWideExperts; ++e) acc[t][e] = 0.0f;
  }
  for (int i = 0; i < kChunks; ++i) {
    uint4 next[kWideExperts];
    if (i + 1 < kChunks) {
#pragma unroll
      for (int e = 0; e < kWideExperts; ++e) next[e] = __ldg(wg + e * (kHidden / 8) + (i + 1) * 32 + lane);
    }
    float2 wf[kWideExperts][4];
#pragma unroll
    for (int e = 0; e < kWideExperts; ++e) {
      const __nv_bfloat162 *wp = reinterpret_cast<const __nv_bfloat162 *>(&wr[e]);
#pragma unroll
      for (int p = 0; p < 4; ++p) wf[e][p] = __bfloat1622float2(wp[p]);
    }
#pragma unroll
    for (int t = 0; t < kTokenTile; ++t) {
      const uint4 xv = xs[t * (kHidden / 8) + i * 32 + lane];
      const __nv_bfloat162 *xp = reinterpret_cast<const __nv_bfloat162 *>(&xv);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 xf = __bfloat1622float2(xp[p]);
#pragma unroll
        for (int e = 0; e < kWideExperts; ++e) {
          acc[t][e] = fmaf(xf.x, wf[e][p].x, acc[t][e]);
          acc[t][e] = fmaf(xf.y, wf[e][p].y, acc[t][e]);
        }
      }
    }
    if (i + 1 < kChunks) {
#pragma unroll
      for (int e = 0; e < kWideExperts; ++e) wr[e] = next[e];
    }
  }
#pragma unroll
  for (int t = 0; t < kTokenTile; ++t) {
#pragma unroll
    for (int e = 0; e < kWideExperts; ++e) {
      const float v = warp_sum(acc[t][e]);
      if (lane == 0 && t < rows) logits[static_cast<size_t>(t0 + t) * kExperts + e0 + e] = v;
    }
  }
}

// One warp per token: moe_router_select.cuh's select_token, which residency's routed demand step
// (GitHub #306) runs too. `logits` is the logits kernel's output, read after the wait: not
// __restrict__, for select_token's coherent loads.
__global__ void router_select_kernel(const float *logits, int tokens, int32_t *__restrict__ ids,
                                     float *__restrict__ weights) {
  // The experts' launch may be scheduled now (moe_nvfp4_decode.cu); it waits for this grid on the device.
  ignis::pdl::launch_dependents();
  // Launched as a programmatic dependent of the logits kernel: wait for its results here.
  ignis::pdl::wait();
  const int lane = threadIdx.x & 31;
  const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (t >= tokens) return;
  ignis_moe_select::select_token<kExperts, kTopK>(logits, t, lane, ids, weights);
}

}  // namespace

int32_t prepare_router() {
  cudaError_t err = cudaFuncSetAttribute(router_logits_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         kTokenTile * kHidden * 2);
  if (err == cudaSuccess) {
    err = cudaFuncSetAttribute(router_logits_wide_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               kTokenTile * kHidden * 2);
  }
  if (err != cudaSuccess) return fail(std::string("ignis_moe_prepare (router): ") + cudaGetErrorString(err));
  return 0;
}

// The logits launch, after the checks every entry point makes: a prompt chunk's (`prompt`) on the
// tensor cores where the device runs them (moe_router_mma.cu, GitHub #930), else the FP32 kernels.
int32_t router_logits(const char *op, const void *x, uint32_t tokens, const void *w_router, float *logits, bool prompt,
                      void *stream) {
  if (x == nullptr || w_router == nullptr) return fail(std::string(op) + ": NULL pointer");
  if (logits == nullptr) return fail(std::string(op) + ": the fp32 logits buffer [tokens][experts] is required");
  if (tokens == 0) return fail(std::string(op) + ": tokens must be at least 1");
  if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w_router)) & 15) {
    return fail(std::string(op) + ": x and w_router must be 16-byte aligned");
  }
  const cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (require_prepared(op, nullptr) != 0) return -1;
  int device = 0;
  if (prompt && cudaGetDevice(&device) == cudaSuccess && router_mma_runs(device)) {
    return router_logits_mma(device, op, static_cast<const __nv_bfloat16 *>(x), static_cast<int>(tokens),
                             static_cast<const __nv_bfloat16 *>(w_router), logits, s);
  }
  if (tokens > static_cast<uint32_t>(kTokenTile)) {
    static_assert(kExperts % (kWideWarps * kWideExperts) == 0, "the wide kernel's expert groups tile the experts");
    const dim3 grid((tokens + kTokenTile - 1) / kTokenTile, kExperts / (kWideWarps * kWideExperts));
    router_logits_wide_kernel<<<grid, kWideWarps * 32, static_cast<size_t>(kTokenTile) * kHidden * 2, s>>>(
        static_cast<const __nv_bfloat16 *>(x), static_cast<int>(tokens), static_cast<const __nv_bfloat16 *>(w_router),
        logits);
    return check_launch((std::string(op) + " (logits)").c_str());
  }
  const int experts_per_cta = 4;
  const dim3 grid(1, kExperts / experts_per_cta);
  const size_t smem = static_cast<size_t>(tokens) * kHidden * 2;
  const cudaError_t err = ignis::pdl::launch(router_logits_kernel, grid, dim3(128), smem, s, true,
                                             static_cast<const __nv_bfloat16 *>(x), static_cast<int>(tokens),
                                             static_cast<const __nv_bfloat16 *>(w_router), experts_per_cta, logits);
  if (err != cudaSuccess) return fail(std::string(op) + " (logits): " + cudaGetErrorString(err));
  return check_launch((std::string(op) + " (logits)").c_str());
}

int32_t router(const char *op, const void *x, uint32_t tokens, const void *w_router, int32_t *ids, float *weights,
               float *logits, bool prompt, void *stream) {
  if (ids == nullptr || weights == nullptr) return fail(std::string(op) + ": NULL pointer");
  const cudaStream_t s = static_cast<cudaStream_t>(stream);
  if (router_logits(op, x, tokens, w_router, logits, prompt, stream) != 0) return -1;
  const int warps = 8;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((tokens + warps - 1) / warps);
  cfg.blockDim = dim3(warps * 32);
  cfg.stream = s;
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = ignis::pdl::available() ? 1 : 0;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, router_select_kernel, static_cast<const float *>(logits),
                                             static_cast<int>(tokens), ids, weights);
  if (err != cudaSuccess) return fail(std::string(op) + " (select): " + cudaGetErrorString(err));
  return check_launch((std::string(op) + " (select)").c_str());
}

}  // namespace ignis_moe::IGNIS_MOE_SET
