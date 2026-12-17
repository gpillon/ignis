// PROTOTYPE, throwaway: the dense FP8 row-scale products of 16, 32 or 64 verify rows on the BF16 tensor
// cores, 16-bit activations as given. A warp is sixteen output rows (a SwiGLU's eight gate and eight up
// rows) by kTok tokens over every column: the codes are asked for a batch of 512 columns at once and
// widened in its registers once for all of its tokens; x is read straight from the L1, in the column order
// in which a lane's share of 64 columns is 16 contiguous codes. A small matrix takes one warp a CTA, so its
// warps span the card's SMs.
#include "fp8_linear_internal.cuh"
#include "ignis_fp8_linear.h"
#include "pdl_launch.cuh"

namespace ignis_moe {
namespace {

struct VerifySegments {
  Fp8Weight w[IGNIS_FP8_MAX_SEGMENTS];
  void *y[IGNIS_FP8_MAX_SEGMENTS];
  int first[IGNIS_FP8_MAX_SEGMENTS + 1];
  int count;
};

__device__ __forceinline__ uint32_t widen(uint32_t p) {
  // Two E4M3 codes in the low bytes of the halves as BF16: the magnitude's bits are a BF16 2^120 too small,
  // subnormal codes included.
  const uint32_t small = (p & 0x007F007Fu) << 4 | (p & 0x00800080u) << 8;
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(small), "r"(0x7B807B80u));
  return d;
}

__device__ __forceinline__ uint32_t spread(uint32_t w, bool high) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(w), "r"(0u), "r"(high ? 0x4342u : 0x4140u));
  return d;
}

__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t word(const uint4 &v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

constexpr int kBatch = 8;  // chunks of 64 columns whose codes are asked for together

template <int kTiles>
__device__ __forceinline__ void load_x(const __nv_bfloat16 *x, int cols, int tokens, int t0, int chunk, int lane, uint4 (&v)[kTiles][2]) {
#pragma unroll
  for (int j = 0; j < kTiles; ++j) {
    const int t = t0 + 8 * j + (lane >> 2);
    const auto *at = reinterpret_cast<const uint4 *>(x + static_cast<size_t>(t < tokens ? t : tokens - 1) * cols + 64 * chunk + 16 * (lane & 3));
    v[j][0] = at[0];
    v[j][1] = at[1];
  }
}

template <int kTok, bool kSwiglu>
__global__ void __launch_bounds__(128) fp8_verify_kernel(const __nv_bfloat16 *__restrict__ x, int cols, int tokens, int groups,
                                                         const __grid_constant__ VerifySegments s, Fp8Weight up, int y_f32) {
  constexpr int kTiles = kTok / 8;
  constexpr int kRows = kSwiglu ? 8 : 16;
  ignis::pdl::launch_dependents();
  const int lane = threadIdx.x & 31;
  const int unit = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int row = unit / groups * kRows;
  const int t0 = unit % groups * kTok;
  if (row >= s.first[s.count]) return;
  Fp8Weight w = s.w[0];
  void *y = s.y[0];
  int first = 0, rows = s.first[1];
#pragma unroll
  for (int j = 1; j < IGNIS_FP8_MAX_SEGMENTS; ++j) {
    if (j < s.count && row >= s.first[j]) {
      w = s.w[j];
      y = s.y[j];
      first = s.first[j];
      rows = s.first[j + 1] - s.first[j];
    }
  }
  const int g = lane >> 2, c = lane & 3;
  const int r0 = row - first + g, r1 = kSwiglu ? r0 : r0 + 8;
  const uint8_t *at0 = w.codes + static_cast<size_t>(r0) * cols + 16 * c;
  const uint8_t *at1 = (kSwiglu ? up.codes : w.codes) + static_cast<size_t>(r1) * cols + 16 * c;
  const float s0 = __bfloat162float(w.scales[r0]), s1 = __bfloat162float((kSwiglu ? up.scales : w.scales)[r1]);
  const int chunks = cols / 64;
  uint4 codes[kBatch][2];
#pragma unroll
  for (int j = 0; j < kBatch; ++j) {
    codes[j][0] = __ldg(reinterpret_cast<const uint4 *>(at0 + 64 * j));
    codes[j][1] = __ldg(reinterpret_cast<const uint4 *>(at1 + 64 * j));
  }
  ignis::pdl::wait();
  float acc[kTiles][4];
#pragma unroll
  for (int j = 0; j < kTiles; ++j)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[j][i] = 0.0f;
  uint4 next[kTiles][2];
  load_x(x, cols, tokens, t0, 0, lane, next);
  for (int b = 0; b < chunks; b += kBatch) {
    if (b != 0) {
#pragma unroll
      for (int j = 0; j < kBatch; ++j) {
        codes[j][0] = __ldg(reinterpret_cast<const uint4 *>(at0 + 64 * (b + j)));
        codes[j][1] = __ldg(reinterpret_cast<const uint4 *>(at1 + 64 * (b + j)));
      }
    }
#pragma unroll
    for (int j = 0; j < kBatch; ++j) {
      uint4 now[kTiles][2];
#pragma unroll
      for (int i = 0; i < kTiles; ++i) {
        now[i][0] = next[i][0];
        now[i][1] = next[i][1];
      }
      if (b + j + 1 < chunks) load_x(x, cols, tokens, t0, b + j + 1, lane, next);
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const uint32_t c0 = word(codes[j][0], st), c1 = word(codes[j][1], st);
        const uint32_t a[4] = {widen(spread(c0, false)), widen(spread(c1, false)), widen(spread(c0, true)), widen(spread(c1, true))};
#pragma unroll
        for (int i = 0; i < kTiles; ++i) {
          const uint4 &v = now[i][st / 2];
          mma(acc[i], a, st % 2 ? v.z : v.x, st % 2 ? v.w : v.y);
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < kTiles; ++i) {
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const size_t t = t0 + 8 * i + 2 * c + q;
      if (t >= static_cast<size_t>(tokens)) continue;
      const float v0 = acc[i][q] * s0, v1 = acc[i][2 + q] * s1;
      if constexpr (kSwiglu) {
        static_cast<__nv_bfloat16 *>(y)[t * rows + r0] = __float2bfloat16_rn(v0 / (1.0f + expf(-v0)) * v1);
      } else if (y_f32) {
        static_cast<float *>(y)[t * rows + r0] = v0;
        static_cast<float *>(y)[t * rows + r1] = v1;
      } else {
        static_cast<__nv_bfloat16 *>(y)[t * rows + r0] = __float2bfloat16_rn(v0);
        static_cast<__nv_bfloat16 *>(y)[t * rows + r1] = __float2bfloat16_rn(v1);
      }
    }
  }
}

}  // namespace
}  // namespace ignis_moe

// Any `tokens`; `tok` a warp's tokens, 16 or 32; `up` a SwiGLU's up weight, else NULL.
extern "C" int32_t ignis_fp8_proto_verify(const ignis_fp8_segment *segments, uint32_t count, const void *up, uint32_t cols,
                                          const void *x, uint32_t tokens, uint32_t tok, uint32_t y_f32, void *stream) {
  using namespace ignis_moe;
  if (tokens == 0 || cols % 512 != 0) return -1;
  for (uint32_t i = 0; i < count; ++i) {
    if (segments[i].rows % (up != nullptr ? 8 : 16) != 0) return -1;
  }
  VerifySegments s{};
  for (uint32_t i = 0; i < count; ++i) {
    s.w[i] = fp8_weight(segments[i].weight, segments[i].rows, cols);
    s.y[i] = segments[i].y;
    s.first[i + 1] = s.first[i] + static_cast<int>(segments[i].rows);
  }
  s.count = static_cast<int>(count);
  const Fp8Weight u = up != nullptr ? fp8_weight(up, segments[0].rows, cols) : s.w[0];
  const int groups = static_cast<int>((tokens + tok - 1) / tok);
  const int units = s.first[count] / (up != nullptr ? 8 : 16) * groups;
  ignis::launch_plan::DeviceRecord card;
  if (ignis::launch_plan::current_device_record(&card) != nullptr) return -1;
  const int warps = units >= 4 * card.sms ? 4 : units >= 2 * card.sms ? 2 : 1;
  const dim3 grid(static_cast<unsigned>((units + warps - 1) / warps)), block(static_cast<unsigned>(32 * warps));
  const auto kernel = up != nullptr ? (tok == 16 ? fp8_verify_kernel<16, true> : fp8_verify_kernel<32, true>)
                                    : (tok == 16 ? fp8_verify_kernel<16, false> : fp8_verify_kernel<32, false>);
  const cudaError_t err = ignis::pdl::launch(kernel, grid, block, 0, static_cast<cudaStream_t>(stream), true,
                                             static_cast<const __nv_bfloat16 *>(x), static_cast<int>(cols), static_cast<int>(tokens), groups, s, u, static_cast<int>(y_f32));
  return err == cudaSuccess ? 0 : -1;
}
