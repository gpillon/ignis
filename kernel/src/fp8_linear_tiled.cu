// ignis kernel leaf: the FP8 row-scale linear's tiled tensor-core route (GitHub #822) -- OURS
// (kernel/include/ignis_fp8_linear.h). Compiled for the sm_120a set alone (kernel/CMakeLists.txt):
// it is new BF16 tensor-core code, which the full-rate rule keeps off sm_8x, where the portable route
// (fp8_linear.cu's fp8_mma_kernel) runs every call as before.
//
// The portable route computes each output of a call past 8 tokens as one thread's chain: acc = 0;
// for k = 0, 16, ..: acc = mma.m16n8k16 BF16 (x[t][k..k+15], BF16(E4M3(W[n][k..k+15])), acc), fp32
// accumulation, then y = acc * scale[n] and the output's rounding. It runs that chain on 128 tokens x
// 128 outputs a CTA and one CTA an SM (its SwiGLU form's 66 KB epilogue tile sizes the plain form's
// shared memory too), so a call with few output rows or few tokens fills a few SMs: the
// hyper-connection mix's down product [rank][4 x hidden] over a wave of 1,024 rows launched 16 CTAs
// on the RTX 5090's 170 SMs, 42% of the dense FP8 time of a Qwen4-35B-A3B prefill.
//
// This route runs the same chain for every output -- the same operands in the same instruction slots
// (the A fragment from ldmatrix, the B pair widened from the codes exactly as the portable route
// widens them), k in the same order, the same epilogue expressions -- so its bits are the portable
// route's at every width, tile position and chunk boundary; only the tiling differs:
//   128 x 128   2 x 4 warps of 64 x 32, three 32-wide K stages, 48 KB: two CTAs an SM;
//   64 x 64     2 x 2 warps of 32 x 32, four stages, 32 KB;
//   32 x 64     2 x 2 warps of 16 x 32, four stages, 22.5 KB.
// A call takes the largest tile no taller than twice its tokens whose grid gives the SMs at least 0.6
// CTA each, else the smallest (fp8_tiled_pick): the rule that picked the fastest tile of each, within
// noise, among the dense FP8 calls of a Qwen4-35B-A3B chunk of 16, 48, 512, 2,048 and 8,192 tokens and
// a Flash-Next chunk of 2,048 (GitHub #822's sweep). The 128 x 128 tile does the most work an SM
// issue: below 0.6 CTA an SM its idle SMs cost more than a smaller tile's slower inner loop, and a
// tile much taller than the call multiplies padding. The K loop stays rolled: one instantiation a tile
// and output form.
// Deterministic: no atomics, a fixed order per output.

#include "fp8_linear_internal.cuh"
#include "launch_plan.h"
#include "moe_common.cuh"
#include "process_environment.h"

#include <atomic>
#include <stdexcept>
#include <string>

namespace ignis_moe {
namespace {

template <int BM_, int BN_, int WM_, int WN_, int STAGES_, int MIN_CTAS_> struct Tile {
  static constexpr int BM = BM_, BN = BN_, WM = WM_, WN = WN_, STAGES = STAGES_, MIN_CTAS = MIN_CTAS_;
  static constexpr int BK = 32;                       // K a stage
  static constexpr int THREADS = WM * WN * 32;
  static constexpr int WARP_M = BM / WM, WARP_N = BN / WN;
  static constexpr int MI = WARP_M / 16, NI = WARP_N / 8;
  // A shared A row is BK BF16 and 16 bytes (80 bytes: ldmatrix's eight rows on eight bank groups); a
  // B row BK codes and 16 bytes (48: a quad's 16-bit fragment loads on distinct banks).
  static constexpr int A_ROW = BK + 8, B_ROW = BK + 16;
  static constexpr int A_STAGE = BM * A_ROW * 2, B_STAGE = BN * B_ROW;
  static constexpr int SMEM = STAGES * (A_STAGE + B_STAGE);
  static_assert(WARP_M % 16 == 0 && WARP_N % 8 == 0 && MI >= 1 && NI >= 1, "a warp tile is m16 x n8 tiles");
};

using Tile128 = Tile<128, 128, 2, 4, 3, 2>;
using Tile64 = Tile<64, 64, 2, 2, 4, 3>;
using Tile32 = Tile<32, 64, 2, 2, 4, 4>;

__device__ __forceinline__ void cp_async16_zfill(void *smem, const void *gmem, bool valid) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const int bytes = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(bytes));
}

template <class T, int MODE>
__global__ void __launch_bounds__(T::THREADS, T::MIN_CTAS)
    fp8_mma_tiled_kernel(const __nv_bfloat16 *__restrict__ x, int tokens, int rows, int cols, const uint8_t *codes,
                         const __nv_bfloat16 *scales, void *y) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto a_at = [&](int stage, int row, int col) {
    return reinterpret_cast<__nv_bfloat16 *>(smem_raw + stage * (T::A_STAGE + T::B_STAGE)) + row * T::A_ROW + col;
  };
  auto b_at = [&](int stage, int row, int col) {
    return smem_raw + stage * (T::A_STAGE + T::B_STAGE) + T::A_STAGE + row * T::B_ROW + col;
  };
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int warp_m = warp / T::WN;
  const int warp_n = warp % T::WN;
  const int m0 = blockIdx.y * T::BM;
  const int n0 = blockIdx.x * T::BN;

  auto load_stage = [&](int stage, int k0) {
    // A: BM rows x 64 bytes, 16-byte chunks.
    for (int chunk = tid; chunk < T::BM * 4; chunk += T::THREADS) {
      const int row = chunk >> 2;
      const int part = chunk & 3;
      const bool valid = m0 + row < tokens;
      const __nv_bfloat16 *src = x + static_cast<size_t>(valid ? m0 + row : 0) * cols + k0 + part * 8;
      cp_async16_zfill(a_at(stage, row, part * 8), src, valid);
    }
    // B: BN rows x 32 code bytes.
    for (int chunk = tid; chunk < T::BN * 2; chunk += T::THREADS) {
      const int row = chunk >> 1;
      const int part = chunk & 1;
      const bool valid = n0 + row < rows;
      const uint8_t *src = valid ? codes + static_cast<size_t>(n0 + row) * cols + k0 + part * 16 : codes;
      cp_async16_zfill(b_at(stage, row, part * 16), src, valid);
    }
  };

  float acc[T::MI][T::NI][4] = {};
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

  // The portable route's epilogue, output for output.
  const int g = lane >> 2;
  const int c = lane & 3;
#pragma unroll
  for (int ni = 0; ni < T::NI; ++ni) {
    const int col = n0 + warp_n * T::WARP_N + ni * 8 + 2 * c;
    if (col >= rows) continue;
    const float s0 = __bfloat162float(scales[col]);
    const float s1 = __bfloat162float(scales[col + 1]);
#pragma unroll
    for (int mi = 0; mi < T::MI; ++mi) {
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const int t = m0 + warp_m * T::WARP_M + mi * 16 + g + hh * 8;
        if (t >= tokens) continue;
        const float v0 = acc[mi][ni][2 * hh] * s0;
        const float v1 = acc[mi][ni][2 * hh + 1] * s1;
        const size_t at = static_cast<size_t>(t) * rows + col;
        if constexpr (MODE == kYAdd) {
          __nv_bfloat162 *yp = reinterpret_cast<__nv_bfloat162 *>(static_cast<__nv_bfloat16 *>(y) + at);
          const float2 r = __bfloat1622float2(*yp);
          *yp = __floats2bfloat162_rn(__fadd_rn(r.x, v0), __fadd_rn(r.y, v1));
        } else if constexpr (MODE == kYF32) {
          *reinterpret_cast<float2 *>(static_cast<float *>(y) + at) = make_float2(v0, v1);
        } else {
          *reinterpret_cast<__nv_bfloat162 *>(static_cast<__nv_bfloat16 *>(y) + at) = __floats2bfloat162_rn(v0, v1);
        }
      }
    }
  }
}

// Per device: 0 not prepared, 1 the image is here, 2 it is not, or the last prepare ran under
// IGNIS_SM120A_ROUTES=0, which keeps the portable route.
std::atomic<int> g_state[kMaxDevices];
std::atomic<uint64_t> g_launches{0};

// The tiles as fp8_tiled_pick's rule reads them (launch_plan.h's fp8_linear_tile, GitHub #955).
namespace plan = ignis::launch_plan;
static_assert(kTileCount == plan::kFp8LinearTiles && kTile128x128 == plan::kFp8LinearTile128x128 &&
                  kTile64x64 == plan::kFp8LinearTile64x64 && kTile32x64 == plan::kFp8LinearTile32x64,
              "the tiles' order");
static_assert(Tile128::BM == plan::kFp8LinearTileTokens[kTile128x128] &&
                  Tile128::BN == plan::kFp8LinearTileOutputs[kTile128x128] &&
                  Tile64::BM == plan::kFp8LinearTileTokens[kTile64x64] &&
                  Tile64::BN == plan::kFp8LinearTileOutputs[kTile64x64] &&
                  Tile32::BM == plan::kFp8LinearTileTokens[kTile32x64] &&
                  Tile32::BN == plan::kFp8LinearTileOutputs[kTile32x64],
              "the tiles' tokens and outputs");

template <class T> cudaError_t set_attributes() {
  cudaError_t err = cudaSuccess;
  for (const void *kernel : {reinterpret_cast<const void *>(fp8_mma_tiled_kernel<T, kYBf16>),
                             reinterpret_cast<const void *>(fp8_mma_tiled_kernel<T, kYF32>),
                             reinterpret_cast<const void *>(fp8_mma_tiled_kernel<T, kYAdd>)}) {
    if (err == cudaSuccess) err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, T::SMEM);
    // The largest carveout, so that the resident CTAs the tile is built for fit beside each other.
    if (err == cudaSuccess) {
      err = cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    }
  }
  return err;
}

template <class T, int MODE>
void launch_mode(const __nv_bfloat16 *x, int tokens, int rows, int cols, const uint8_t *codes,
                 const __nv_bfloat16 *scales, void *y, cudaStream_t stream) {
  const dim3 grid((rows + T::BN - 1) / T::BN, (tokens + T::BM - 1) / T::BM);
  fp8_mma_tiled_kernel<T, MODE><<<grid, T::THREADS, T::SMEM, stream>>>(x, tokens, rows, cols, codes, scales, y);
}

template <class T>
void launch_tile(Fp8YMode mode, const __nv_bfloat16 *x, int tokens, int rows, int cols, const uint8_t *codes,
                 const __nv_bfloat16 *scales, void *y, cudaStream_t stream) {
  if (mode == kYAdd) {
    launch_mode<T, kYAdd>(x, tokens, rows, cols, codes, scales, y, stream);
  } else if (mode == kYF32) {
    launch_mode<T, kYF32>(x, tokens, rows, cols, codes, scales, y, stream);
  } else {
    launch_mode<T, kYBf16>(x, tokens, rows, cols, codes, scales, y, stream);
  }
}

}  // namespace

int32_t fp8_tiled_prepare(int device, bool &here) {
  here = false;
  if (device < 0 || device >= kMaxDevices) return fail("fp8_tiled_prepare: device id out of range");
  // GitHub #862: IGNIS_SM120A_ROUTES=0 runs the portable route, as a card without this image does.
  bool routes = true;
  try {
    routes = ignis::sm120a_routes();
  } catch (const std::invalid_argument &e) {
    return fail(std::string("fp8_tiled_prepare: ") + e.what());
  }
  if (!routes) {
    g_state[device].store(2);
    return 0;
  }
  cudaFuncAttributes attributes{};
  if (cudaFuncGetAttributes(&attributes, fp8_mma_tiled_kernel<Tile128, kYBf16>) != cudaSuccess) {
    // No image of the route for this device (cudaErrorNoKernelImageForDevice,
    // cudaErrorInvalidDeviceFunction): consumed here, so no later launch check reads it as its own.
    (void)cudaGetLastError();
    g_state[device].store(2);
    return 0;
  }
  cudaError_t err = set_attributes<Tile128>();
  if (err == cudaSuccess) err = set_attributes<Tile64>();
  if (err == cudaSuccess) err = set_attributes<Tile32>();
  if (err != cudaSuccess) return fail(std::string("fp8_tiled_prepare: ") + cudaGetErrorString(err));
  g_state[device].store(1);
  here = true;
  return 0;
}

bool fp8_tiled_here(int device) { return device >= 0 && device < kMaxDevices && g_state[device].load() == 1; }

Fp8Tile fp8_tiled_pick(int device, uint32_t rows, uint32_t tokens) {
  plan::DeviceRecord card;
  (void)plan::device_record(device, &card);  // read by ignis_fp8_linear_prepare, before any launch
  return static_cast<Fp8Tile>(plan::fp8_linear_tile(card, rows, tokens));
}

void fp8_tiled_launch(Fp8Tile tile, Fp8YMode mode, const __nv_bfloat16 *x, int tokens, int rows, int cols,
                      const uint8_t *codes, const __nv_bfloat16 *scales, void *y, cudaStream_t stream) {
  if (tile == kTile128x128) {
    launch_tile<Tile128>(mode, x, tokens, rows, cols, codes, scales, y, stream);
  } else if (tile == kTile64x64) {
    launch_tile<Tile64>(mode, x, tokens, rows, cols, codes, scales, y, stream);
  } else {
    launch_tile<Tile32>(mode, x, tokens, rows, cols, codes, scales, y, stream);
  }
  g_launches.fetch_add(1, std::memory_order_relaxed);
}

uint64_t fp8_tiled_launches() { return g_launches.load(std::memory_order_relaxed); }

}  // namespace ignis_moe
