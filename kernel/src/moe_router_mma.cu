// ignis kernel leaf: the MoE router's logits of a prompt chunk on the tensor cores -- OURS
// (kernel/include/ignis_moe.h: ignis_moe_router_prefill, GitHub #930). Compiled once per set
// (moe_set.cuh), in a translation unit of its own so the router's FP32 kernels (moe_router.cu), the
// decode rounds' and this route's oracle, keep their code as it was.
//
// logits[T][E] = x[T][H] . W[E][H]^T: mma.m16n8k16 on BF16 operands with fp32 accumulation, the form
// every card from sm_80 has. A CTA of four warps (2 x 2) takes a BM x BN tile of the logits; the k
// loop stages 64 columns of its x rows and W rows a step (cp.async, three stages, each 16-byte unit
// XOR-swizzled by row % 8 so ldmatrix reads it without bank conflicts), and each warp runs its
// (BM / 2) x (BN / 2) block of m16n8 accumulators over the step's four k16 slices. A logit is one
// accumulator from 0, its k16 slices in ascending order, whatever the tile, the CTA, the row it
// takes in the tile or the call's width: its bits depend on its token and expert alone. Rows past
// the call's last token read that token and are not stored.
//
// The tile is the device's: the largest of 64 x 128, 64 x 64, 32 x 64 and 32 x 32 whose grid fills
// every SM at the call's width, else the smallest (a short call: the most CTAs). Recorded at
// prepare from the device's SM count, with the switch IGNIS_ROUTER_MMA that keeps the FP32 route.

#include "moe_set.cuh"
#include "pdl_launch.cuh"
#include "process_environment.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <stdexcept>
#include <string>

namespace ignis_moe::IGNIS_MOE_SET {
namespace {

constexpr int kThreads = 128;  // 2 x 2 warps
constexpr int kBk = 64;        // k columns a stage: 128-byte rows of 8 units
constexpr int kStages = 3;
constexpr int kUnits = kBk / 8;
constexpr int kSteps = kHidden / kBk;
static_assert(kHidden % kBk == 0 && kSteps >= kStages - 1, "the k loop's stages tile the hidden size");
static_assert(kExperts % 128 == 0, "every tile's experts are whole");

// 0: the device runs the FP32 route for a prompt chunk too (IGNIS_ROUTER_MMA=0, or not prepared);
// else its SM count, which picks the tile.
std::atomic<int> g_sms[kMoeMaxDevices];

template <int BM, int BN> constexpr std::size_t smem_bytes() {
  return static_cast<std::size_t>(kStages) * (BM + BN) * kBk * 2;
}

template <int BM, int BN>
__global__ void __launch_bounds__(kThreads) router_logits_mma_kernel(const __nv_bfloat16 *__restrict__ x, int tokens,
                                                                     const __nv_bfloat16 *__restrict__ w,
                                                                     float *__restrict__ logits) {
  constexpr int kMi = BM / 2 / 16;  // m16 slices a warp
  constexpr int kNi = BN / 2 / 8;   // n8 slices a warp
  constexpr int kRows = BM + BN;    // a stage's rows: x then W
  static_assert(kMi >= 1 && kNi % 2 == 0, "a warp's block is whole m16 and pairs of n8 slices");
  static_assert(kRows * kUnits % kThreads == 0, "a stage's units split evenly over the threads");
  extern __shared__ uint4 stages[];  // [kStages][kRows][kUnits], swizzled
  // The select launch may be scheduled now; it waits for this grid on the device.
  ignis::pdl::launch_dependents();
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warp_m = warp >> 1, warp_n = warp & 1;
  const int t0 = blockIdx.x * BM;
  const int e0 = blockIdx.y * BN;

  const auto load = [&](int stage, int step) {
    uint4 *s = stages + static_cast<std::size_t>(stage) * kRows * kUnits;
#pragma unroll
    for (int j = 0; j < kRows * kUnits / kThreads; ++j) {
      const int i = static_cast<int>(threadIdx.x) + j * kThreads;
      const int row = i / kUnits, unit = i % kUnits;
      const __nv_bfloat16 *src = row < BM ? x + static_cast<std::size_t>(min(t0 + row, tokens - 1)) * kHidden
                                          : w + static_cast<std::size_t>(e0 + row - BM) * kHidden;
      cp_async16(s + row * kUnits + (unit ^ (row & 7)), src + step * kBk + unit * 8);
    }
  };

  float acc[kMi][kNi][4];
#pragma unroll
  for (int mi = 0; mi < kMi; ++mi) {
#pragma unroll
    for (int ni = 0; ni < kNi; ++ni) {
#pragma unroll
      for (int r = 0; r < 4; ++r) acc[mi][ni][r] = 0.0f;
    }
  }
#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    load(s, s);
    cp_async_commit();
  }
  for (int step = 0; step < kSteps; ++step) {
    cp_async_wait<kStages - 2>();
    __syncthreads();  // the step's stage is in; every warp is past the stage the load below refills
    if (step + kStages - 1 < kSteps) load((step + kStages - 1) % kStages, step + kStages - 1);
    cp_async_commit();
    const uint4 *s = stages + static_cast<std::size_t>(step % kStages) * kRows * kUnits;
#pragma unroll
    for (int kk = 0; kk < kBk / 16; ++kk) {
      uint32_t a[kMi][4];
#pragma unroll
      for (int mi = 0; mi < kMi; ++mi) {
        // ldmatrix x4: lanes 0-15 the slice's rows at k 0-7, lanes 16-31 the same rows at k 8-15.
        const int row = warp_m * (BM / 2) + mi * 16 + (lane & 15);
        ldmatrix_x4(a[mi], s + row * kUnits + ((2 * kk + (lane >> 4)) ^ (row & 7)));
      }
#pragma unroll
      for (int nj = 0; nj < kNi / 2; ++nj) {
        // Two n8 slices: lanes 0-7 and 8-15 the first's experts at k 0-7 and 8-15, lanes 16-31 the second's.
        const int row = BM + warp_n * (BN / 2) + nj * 16 + (lane & 7) + ((lane >> 4) << 3);
        uint32_t b[4];
        ldmatrix_x4(b, s + row * kUnits + ((2 * kk + ((lane >> 3) & 1)) ^ (row & 7)));
#pragma unroll
        for (int mi = 0; mi < kMi; ++mi) {
          mma_bf16(acc[mi][2 * nj], a[mi], b[0], b[1]);
          mma_bf16(acc[mi][2 * nj + 1], a[mi], b[2], b[3]);
        }
      }
    }
  }
  cp_async_wait<0>();

#pragma unroll
  for (int mi = 0; mi < kMi; ++mi) {
    const int t = t0 + warp_m * (BM / 2) + mi * 16 + (lane >> 2);
#pragma unroll
    for (int ni = 0; ni < kNi; ++ni) {
      const int e = e0 + warp_n * (BN / 2) + ni * 8 + (lane & 3) * 2;
      if (t < tokens) {
        *reinterpret_cast<float2 *>(logits + static_cast<std::size_t>(t) * kExperts + e) =
            make_float2(acc[mi][ni][0], acc[mi][ni][1]);
      }
      if (t + 8 < tokens) {
        *reinterpret_cast<float2 *>(logits + static_cast<std::size_t>(t + 8) * kExperts + e) =
            make_float2(acc[mi][ni][2], acc[mi][ni][3]);
      }
    }
  }
}

struct Tile {
  int bm, bn;
};
// Largest first: the first whose grid fills the device's SMs is taken.
constexpr Tile kTiles[] = {{64, 128}, {64, 64}, {32, 64}, {32, 32}};

template <int BM, int BN> void launch(const __nv_bfloat16 *x, int tokens, const __nv_bfloat16 *w, float *logits,
                                      cudaStream_t stream) {
  const dim3 grid((tokens + BM - 1) / BM, kExperts / BN);
  router_logits_mma_kernel<BM, BN><<<grid, kThreads, smem_bytes<BM, BN>(), stream>>>(x, tokens, w, logits);
}

template <int BM, int BN> cudaError_t allow_smem() {
  return cudaFuncSetAttribute(router_logits_mma_kernel<BM, BN>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              static_cast<int>(smem_bytes<BM, BN>()));
}

}  // namespace

int32_t prepare_router_mma(int device) {
  bool on = true;
  try {
    on = ignis::named_switch("IGNIS_ROUTER_MMA", true, {{"1", true}, {"0", false}});
  } catch (const std::invalid_argument &e) {
    return fail(std::string("ignis_moe_prepare (router): ") + e.what());
  }
  int sms = 0, major = 0, optin = 0;
  cudaError_t err = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  if (err == cudaSuccess) err = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
  if (err == cudaSuccess) err = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
  // The BF16 MMA needs sm_80, and the widest tile's stages its shared memory; a device without either
  // keeps the FP32 route.
  if (err == cudaSuccess && on && (major < 8 || optin < static_cast<int>(smem_bytes<64, 128>()))) on = false;
  if (err == cudaSuccess && on) err = allow_smem<64, 128>();
  if (err == cudaSuccess && on) err = allow_smem<64, 64>();
  if (err == cudaSuccess && on) err = allow_smem<32, 64>();
  if (err == cudaSuccess && on) err = allow_smem<32, 32>();
  if (err != cudaSuccess) return fail(std::string("ignis_moe_prepare (router, tensor cores): ") + cudaGetErrorString(err));
  g_sms[device].store(on ? sms : 0);
  return 0;
}

bool router_mma_runs(int device) { return device >= 0 && device < kMoeMaxDevices && g_sms[device].load() > 0; }

int32_t router_logits_mma(int device, const char *op, const __nv_bfloat16 *x, int tokens, const __nv_bfloat16 *w,
                          float *logits, cudaStream_t stream) {
  const int sms = g_sms[device].load();
  int pick = static_cast<int>(sizeof(kTiles) / sizeof(kTiles[0])) - 1;
  for (int i = 0; i < pick; ++i) {
    if (static_cast<long long>((tokens + kTiles[i].bm - 1) / kTiles[i].bm) * (kExperts / kTiles[i].bn) >= sms) {
      pick = i;
      break;
    }
  }
  switch (pick) {
  case 0: launch<64, 128>(x, tokens, w, logits, stream); break;
  case 1: launch<64, 64>(x, tokens, w, logits, stream); break;
  case 2: launch<32, 64>(x, tokens, w, logits, stream); break;
  default: launch<32, 32>(x, tokens, w, logits, stream); break;
  }
  return check_launch((std::string(op) + " (logits, tensor cores)").c_str());
}

}  // namespace ignis_moe::IGNIS_MOE_SET
