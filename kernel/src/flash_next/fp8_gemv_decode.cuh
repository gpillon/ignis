// ignis kernel leaf -- the FP8 GEMV route's row sum at a decode call's shapes (OURS, ADR 0043),
// for the decode chains that launch their GEMVs as programmatic dependents (gdn_decode.cu).
//
// fp8_linear.cu's GEMV route (gemv_row, store_scaled) restated with a row's codes loaded at once,
// so a kernel can issue them before its producer wait: one warp per output row, lane l summing its
// 16-code chunks l, l + 32, ... in that order, every token's FMAs chunk by chunk in the route's
// order, then the same butterfly, and the row scale applied once to the sum. The bits are the
// route's. A producer's activations are read with plain loads, never through the read-only cache.
#pragma once

#include "flash_next_internal.h"

#include "ignis_fp8_linear.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstddef>
#include <cstdint>

namespace ignis::flash_next::fp8_gemv {

inline constexpr int32_t kMaxTokens = IGNIS_FP8_GEMV_MAX_TOKENS;

struct Fp8Rows {
  const uint8_t *codes = nullptr;
  const __nv_bfloat16 *scales = nullptr;
};

// A row-scale payload's codes [rows][cols] and its BF16 scales at the next multiple of 256 bytes.
inline Fp8Rows fp8_rows(const Linear &l) {
  const auto *p = static_cast<const uint8_t *>(l.data);
  const std::size_t scales_at = (static_cast<std::size_t>(l.rows) * l.cols + 255) / 256 * 256;
  return Fp8Rows{p, reinterpret_cast<const __nv_bfloat16 *>(p + scales_at)};
}

__device__ __forceinline__ float2 e4m3x2_to_float2(uint16_t v) {
  const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v), __NV_E4M3);
  return __half22float2(*reinterpret_cast<const __half2 *>(&h));
}

__device__ __forceinline__ float row_warp_sum(float v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
  return v;
}

// A warp's row of codes, lane l holding chunks l, l + 32, ...: every load in flight at once.
template <int kChunks>
__device__ __forceinline__ void load_codes(const uint8_t *row, int lane, uint4 (&codes)[kChunks]) {
#pragma unroll
  for (int i = 0; i < kChunks; ++i) codes[i] = __ldcs(reinterpret_cast<const uint4 *>(row) + lane + 32 * i);
}

// acc[t] = the row's sum against token t of x [tokens][kChunks * 512], on every lane: gemv_row's
// FMAs chunk by chunk in its order, then its butterfly.
template <int kChunks>
__device__ __forceinline__ void row_sums(const uint4 (&codes)[kChunks], const __nv_bfloat16 *x, int tokens, int lane,
                                         float (&acc)[kMaxTokens]) {
  constexpr int kCols = kChunks * 512;
#pragma unroll
  for (int t = 0; t < kMaxTokens; ++t) acc[t] = 0.0f;
#pragma unroll
  for (int i = 0; i < kChunks; ++i) {
    const int c = lane + 32 * i;
    const uint16_t *cp = reinterpret_cast<const uint16_t *>(&codes[i]);
    float2 w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) w[j] = e4m3x2_to_float2(cp[j]);
#pragma unroll
    for (int t = 0; t < kMaxTokens; ++t) {
      if (t < tokens) {
        const uint4 *xr = reinterpret_cast<const uint4 *>(x + static_cast<size_t>(t) * kCols) + 2 * c;
        const uint4 x0 = xr[0], x1 = xr[1];
        const __nv_bfloat162 *xb0 = reinterpret_cast<const __nv_bfloat162 *>(&x0);
        const __nv_bfloat162 *xb1 = reinterpret_cast<const __nv_bfloat162 *>(&x1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 a = __bfloat1622float2(xb0[j]);
          acc[t] = fmaf(w[j].x, a.x, acc[t]);
          acc[t] = fmaf(w[j].y, a.y, acc[t]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 a = __bfloat1622float2(xb1[j]);
          acc[t] = fmaf(w[4 + j].x, a.x, acc[t]);
          acc[t] = fmaf(w[4 + j].y, a.y, acc[t]);
        }
      }
    }
  }
#pragma unroll
  for (int t = 0; t < kMaxTokens; ++t) acc[t] = row_warp_sum(acc[t]);
}

// store_scaled's value of lane `lane`'s token: scale * acc[lane].
__device__ __forceinline__ float scaled(const float (&acc)[kMaxTokens], float scale, int lane) {
  float v = 0.0f;
#pragma unroll
  for (int t = 0; t < kMaxTokens; ++t) v = t == lane ? acc[t] * scale : v;
  return v;
}

}  // namespace ignis::flash_next::fp8_gemv
