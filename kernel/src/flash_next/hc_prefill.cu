// ignis kernel leaf -- the hyper-connection mix's two products on its prefill route, with the
// activation and the stream reduce in their epilogues (OURS, ADR 0043; GitHub #879). See
// hc_prefill.h for the contract and the bits.
//
// A wave of 1,024 rows on the route of before (#867's 65,536-token prompt, 2026-12-07): mix_down
// [rank][4 x hidden] on the FP8 linear's 32 x 64 tile, 128 CTAs of 4 warps whose 32-wide K stages
// keep few bytes in flight (57 us at Qwen4-35B-A3B's 256 x 8192, 36% of the BF16 rate; 95 us at
// Flash-Next's 320 x 10240), then the activation, mix_up on the 128 x 128 tile (32 us) and the reduce
// (19 us), which reads back the 16 MB the product stored. Here (#879's sweep over tilings of the same
// chains, a microbenchmark over 16 weight sets, us a wave, the activation included where it is folded):
// - mix_down on 32 x 64 tiles of 8 warps (2 x 4, 16 x 16 each) and four 128-wide K stages: 43.9 us
//   against 58.5 (the product and the activation) at Qwen4-35B-A3B, 62.5 against 96.9 at Flash-Next.
//   64-row tiles, 32-wide ones, 16-row ones, 4 warps or 3 stages were as fast or slower at one or the
//   other geometry; a 2,048-row wave was 5-12% faster on this product and slower on mix_up's.
// - mix_up on the 128 x 128 tile, each CTA's 128 weight rows the four streams of 32 hidden columns,
//   so that a thread's four n8 fragments are the four streams of its two columns and the reduce
//   runs in its registers: 40.8 us against 56.3 (the product and the reduce) at Qwen4-35B-A3B, 63.8
//   against 84.6 at Flash-Next.
// A mix of 2,048 rows (bench_flash_next_hc --prefill 1|0, 24 weight sets, three passes, us a mix, the
// route against the one before): 208 against 266 at Qwen4-35B-A3B, 278 against 400 at Flash-Next;
// after an inject, which hc.cu now folds into the norm, 218 against 314 and 296 against 488.
// Each output's chain is the tiled route's (fp8_linear_tiled.cu): the A fragment by ldmatrix from
// the same shared layout, the B pair widened from the codes by e4m3x2_to_bf16x2, k in the same order,
// the same epilogue product and rounding; a permutation of the weight rows over the tile, or a
// deeper K stage, changes which CTA and which instruction slot computes an output, not its chain.
// Deterministic: no atomics, a fixed order per output.

#include "hc_prefill.h"

#include "../fp8_linear_internal.cuh"
#include "../launch_plan.h"
#include "../moe_common.cuh"
#include "../process_environment.h"

#include <atomic>

namespace ignis::flash_next::hc_prefill {

namespace {

using ignis_moe::cp_async_commit;
using ignis_moe::cp_async_wait;
using ignis_moe::e4m3x2_to_bf16x2;
using ignis_moe::ldmatrix_x4;
using ignis_moe::mma_bf16;

template <int BM_, int BN_, int WM_, int WN_, int STAGES_, int MIN_CTAS_, int BK_> struct Tile {
  static constexpr int BM = BM_, BN = BN_, WM = WM_, WN = WN_, STAGES = STAGES_, MIN_CTAS = MIN_CTAS_;
  static constexpr int BK = BK_;                       // K a stage
  static constexpr int THREADS = WM * WN * 32;
  static constexpr int WARP_M = BM / WM, WARP_N = BN / WN;
  static constexpr int MI = WARP_M / 16, NI = WARP_N / 8;
  // A shared A row is BK BF16 and 16 bytes (ldmatrix's eight rows on eight bank groups); a B row BK
  // codes and 16 bytes (a quad's 16-bit fragment loads on distinct banks): fp8_linear_tiled.cu's.
  static constexpr int A_ROW = BK + 8, B_ROW = BK + 16;
  static constexpr int A_STAGE = BM * A_ROW * 2, B_STAGE = BN * B_ROW;
  static constexpr int SMEM = STAGES * (A_STAGE + B_STAGE);
  static_assert(WARP_M % 16 == 0 && WARP_N % 8 == 0 && MI >= 1 && NI >= 1, "a warp tile is m16 x n8 tiles");
  static_assert(BK % 16 == 0, "a stage is whole k16 steps");
};

// mix_down's tile and mix_up's (the sweep above).
using DownTile = Tile<32, 64, 2, 4, 4, 2, 128>;
static_assert(DownTile::BM == launch_plan::kHcPrefillDownRows && DownTile::BN == launch_plan::kHcPrefillDownOutputs,
              "launch_plan.h's hc_down_ctas counts this tile's CTAs");
using UpTile = Tile<128, 128, 2, 4, 3, 2, 32>;
// mix_up's tile: a warp's 32 columns are 8 hidden columns of each of the four streams.
static_assert(UpTile::WARP_N == 32 && UpTile::NI == 4, "a thread's four n8 fragments are the four streams");

__device__ __forceinline__ void cp_async16_zfill(void *smem, const void *gmem, bool valid) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const int bytes = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(bytes));
}

__device__ __forceinline__ float bf(float v) {
  return __bfloat162float(__float2bfloat16(v));
}

__device__ __forceinline__ float sigmoid(float v) {
  return 1.0F / (1.0F + __expf(-v));
}

// acc[mi][ni] += the tile's products over every k: rows m0.. of x (`tokens` of them, the rest zero)
// against the weight rows weight_row(0 .. T::BN - 1), the tiled route's pipeline and chain.
template <class T, class Rows>
__device__ __forceinline__ void products(const __nv_bfloat16 *__restrict__ x, int tokens, int cols,
                                         const uint8_t *__restrict__ codes, int m0, Rows weight_row,
                                         float (&acc)[T::MI][T::NI][4], unsigned char *smem) {
  auto a_at = [&](int stage, int row, int col) {
    return reinterpret_cast<__nv_bfloat16 *>(smem + stage * (T::A_STAGE + T::B_STAGE)) + row * T::A_ROW + col;
  };
  auto b_at = [&](int stage, int row, int col) {
    return smem + stage * (T::A_STAGE + T::B_STAGE) + T::A_STAGE + row * T::B_ROW + col;
  };
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warp_m = warp / T::WN;
  const int warp_n = warp % T::WN;
  constexpr int kAChunks = T::BK / 8, kBChunks = T::BK / 16;
  auto load_stage = [&](int stage, int k0) {
    // A: BM rows of BK BF16, 16-byte chunks.
    for (int chunk = tid; chunk < T::BM * kAChunks; chunk += T::THREADS) {
      const int row = chunk / kAChunks;
      const int part = chunk % kAChunks;
      const bool valid = m0 + row < tokens;
      const __nv_bfloat16 *src = x + static_cast<size_t>(valid ? m0 + row : 0) * cols + k0 + part * 8;
      cp_async16_zfill(a_at(stage, row, part * 8), src, valid);
    }
    // B: BN weight rows of BK codes.
    for (int chunk = tid; chunk < T::BN * kBChunks; chunk += T::THREADS) {
      const int row = chunk / kBChunks;
      const int part = chunk % kBChunks;
      const uint8_t *src = codes + static_cast<size_t>(weight_row(row)) * cols + k0 + part * 16;
      cp_async16_zfill(b_at(stage, row, part * 16), src, true);
    }
  };
  const int k_steps = cols / T::BK;
#pragma unroll
  for (int s = 0; s < T::STAGES - 1; ++s) {
    if (s < k_steps) load_stage(s, s * T::BK);
    cp_async_commit();
  }
  for (int ks = 0; ks < k_steps; ++ks) {
    cp_async_wait<T::STAGES - 2>();
    __syncthreads();
    const int next = ks + T::STAGES - 1;
    if (next < k_steps) load_stage(next % T::STAGES, next * T::BK);
    cp_async_commit();
    const int st = ks % T::STAGES;
#pragma unroll
    for (int kk = 0; kk < T::BK; kk += 16) {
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
}

// act = hc_down_activation of mix_down's BF16 output: grid (rank / BN, row tiles).
template <class T>
__global__ void __launch_bounds__(T::THREADS, T::MIN_CTAS)
    down_kernel(const __nv_bfloat16 *__restrict__ normed, int tokens, int rank, int width,
                const uint8_t *__restrict__ codes, const __nv_bfloat16 *__restrict__ scales, float streams,
                __nv_bfloat16 *__restrict__ act) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  const int m0 = blockIdx.y * T::BM;
  const int n0 = blockIdx.x * T::BN;
  float acc[T::MI][T::NI][4] = {};
  products<T>(normed, tokens, width, codes, m0, [&](int l) { return n0 + l; }, acc, smem_raw);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warp_m = warp / T::WN;
  const int warp_n = warp % T::WN;
  const int g = lane >> 2;
  const int c = lane & 3;
#pragma unroll
  for (int ni = 0; ni < T::NI; ++ni) {
    const int col = n0 + warp_n * T::WARP_N + ni * 8 + 2 * c;
    const float s0 = __bfloat162float(scales[col]);
    const float s1 = __bfloat162float(scales[col + 1]);
#pragma unroll
    for (int mi = 0; mi < T::MI; ++mi) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int t = m0 + warp_m * T::WARP_M + mi * 16 + g + hh * 8;
        if (t >= tokens) continue;
        // The tiled route's output, then hc_down_activation's expressions on it.
        const __nv_bfloat162 down = __floats2bfloat162_rn(acc[mi][ni][2 * hh] * s0, acc[mi][ni][2 * hh + 1] * s1);
        const float d0 = bf(__bfloat162float(down.x) / streams);
        const float d1 = bf(__bfloat162float(down.y) / streams);
        *reinterpret_cast<__nv_bfloat162 *>(act + static_cast<size_t>(t) * rank + col) =
            __halves2bfloat162(__float2bfloat16(d0 / (1.0F + __expf(-d0))), __float2bfloat16(d1 / (1.0F + __expf(-d1))));
      }
    }
  }
}

// x and inj = hc_reduce of mix_up's BF16 output: grid (hidden / (BN / 4), row tiles). The tile's local
// weight row l is the stream (l % 32) / 8's row of hidden column h0 + (l / 32) * 8 + l % 8, so warp_n's
// fragment ni holds stream ni of the columns h0 + warp_n * 8 + 2c, + 1.
template <class T>
__global__ void __launch_bounds__(T::THREADS, T::MIN_CTAS)
    up_kernel(const __nv_bfloat16 *__restrict__ act, int tokens, int hidden, int rank,
              const uint8_t *__restrict__ codes, const __nv_bfloat16 *__restrict__ scales,
              const __nv_bfloat16 *__restrict__ normed, const float *__restrict__ inject_part,
              __nv_bfloat16 *__restrict__ x, float *__restrict__ inj) {
  constexpr int kStreams = 4;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  const int m0 = blockIdx.y * T::BM;
  const int h0 = blockIdx.x * (T::BN / kStreams);
  float acc[T::MI][T::NI][4] = {};
  products<T>(act, tokens, rank, codes, m0,
              [&](int l) { return ((l & 31) >> 3) * hidden + h0 + (l >> 5) * 8 + (l & 7); }, acc, smem_raw);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warp_m = warp / T::WN;
  const int warp_n = warp % T::WN;
  const int g = lane >> 2;
  const int c = lane & 3;
  const int h = h0 + warp_n * 8 + 2 * c;
  float s0[kStreams], s1[kStreams];
#pragma unroll
  for (int s = 0; s < kStreams; ++s) {
    s0[s] = __bfloat162float(scales[s * hidden + h]);
    s1[s] = __bfloat162float(scales[s * hidden + h + 1]);
  }
#pragma unroll
  for (int mi = 0; mi < T::MI; ++mi) {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int t = m0 + warp_m * T::WARP_M + mi * 16 + g + hh * 8;
      if (t >= tokens) continue;
      // hc_reduce's terms, the streams in order, from the tiled route's BF16 outputs.
      float sum0 = 0.0F, sum1 = 0.0F;
#pragma unroll
      for (int s = 0; s < kStreams; ++s) {
        const __nv_bfloat162 up = __floats2bfloat162_rn(acc[mi][s][2 * hh] * s0[s], acc[mi][s][2 * hh + 1] * s1[s]);
        const __nv_bfloat162 n =
            *reinterpret_cast<const __nv_bfloat162 *>(normed + (static_cast<size_t>(t) * kStreams + s) * hidden + h);
        sum0 += bf(bf(sigmoid(__bfloat162float(up.x))) * __bfloat162float(n.x));
        sum1 += bf(bf(sigmoid(__bfloat162float(up.y))) * __bfloat162float(n.y));
      }
      *reinterpret_cast<__nv_bfloat162 *>(x + static_cast<size_t>(t) * hidden + h) =
          __halves2bfloat162(__float2bfloat16(sum0 / static_cast<float>(kStreams)),
                             __float2bfloat16(sum1 / static_cast<float>(kStreams)));
    }
  }
  // hc.cu's inject_weight for the tile's rows, by the CTAs of the first columns.
  if (blockIdx.x == 0 && inject_part != nullptr) {
    for (int i = static_cast<int>(threadIdx.x); i < T::BM * kStreams; i += T::THREADS) {
      const int t = m0 + i / kStreams;
      const int s = i % kStreams;
      if (t >= tokens) continue;
      const float *part = inject_part + static_cast<size_t>(t) * kStreams * kStreams;
      float raw = 0.0F;
      for (int q = 0; q < kStreams; ++q) {
        raw += part[q * kStreams + s];
      }
      const float scaled = bf(bf(raw) / static_cast<float>(kStreams));
      inj[static_cast<size_t>(t) * kStreams + s] = bf(2.0F * bf(sigmoid(scaled)));
    }
  }
}

constexpr int kMaxDevices = 64;
// Per device: 0 not prepared, 1 the image is here, 2 it is not.
std::atomic<int> g_state[kMaxDevices];
// GitHub #862: whether the last load took the sm_120a set's routes (IGNIS_SM120A_ROUTES).
std::atomic<bool> g_routes{true};

template <class K> cudaError_t set_attributes(K kernel, int smem) {
  cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (err == cudaSuccess) {
    err = cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
  }
  return err;
}

}  // namespace

bool prepare() {
  // GitHub #862: read at each load, where ignis_moe_prepare refused any value but `0` or `1` first.
  bool routes = true;
  try {
    routes = ignis::sm120a_routes();
  } catch (const std::invalid_argument &) {
    routes = false;
  }
  g_routes.store(routes);
  if (!routes) return false;
  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= kMaxDevices) {
    (void)cudaGetLastError();
    return false;
  }
  if (const int state = g_state[device].load(); state != 0) return state == 1;
  cudaFuncAttributes attributes{};
  bool here = cudaFuncGetAttributes(&attributes, down_kernel<DownTile>) == cudaSuccess &&
              cudaFuncGetAttributes(&attributes, up_kernel<UpTile>) == cudaSuccess;
  here = here && set_attributes(down_kernel<DownTile>, DownTile::SMEM) == cudaSuccess &&
         set_attributes(up_kernel<UpTile>, UpTile::SMEM) == cudaSuccess;
  // No image for this device (cudaErrorNoKernelImageForDevice, cudaErrorInvalidDeviceFunction), or no
  // attribute: consumed here, so no later launch check reads it as its own.
  if (!here) (void)cudaGetLastError();
  g_state[device].store(here ? 1 : 2);
  return here;
}

bool here() {
  int device = 0;
  return g_routes.load() && cudaGetDevice(&device) == cudaSuccess && device >= 0 && device < kMaxDevices &&
         g_state[device].load() == 1;
}

void launch_down(const __nv_bfloat16 *normed, int32_t rows, int32_t rank, int32_t width, const uint8_t *codes,
                 const __nv_bfloat16 *scales, int32_t streams, __nv_bfloat16 *act, cudaStream_t stream) {
  const dim3 grid(static_cast<uint32_t>(rank / DownTile::BN),
                  static_cast<uint32_t>((rows + DownTile::BM - 1) / DownTile::BM));
  down_kernel<DownTile><<<grid, DownTile::THREADS, DownTile::SMEM, stream>>>(normed, rows, rank, width, codes, scales,
                                                                          static_cast<float>(streams), act);
}

void launch_up(const __nv_bfloat16 *act, int32_t rows, int32_t hidden, int32_t rank, const uint8_t *codes,
               const __nv_bfloat16 *scales, const __nv_bfloat16 *normed, const float *inject_part,
               __nv_bfloat16 *x, float *inj, cudaStream_t stream) {
  const dim3 grid(static_cast<uint32_t>(hidden / (UpTile::BN / 4)),
                  static_cast<uint32_t>((rows + UpTile::BM - 1) / UpTile::BM));
  up_kernel<UpTile><<<grid, UpTile::THREADS, UpTile::SMEM, stream>>>(act, rows, hidden, rank, codes, scales, normed,
                                                                    inject_part, x, inj);
}

}  // namespace ignis::flash_next::hc_prefill
