// ignis kernel leaf -- the 8-bit activations of the hyper-connection mix's prompt products (OURS;
// GitHub #943, hc_prompt8.h): a row's codes and scale from its amax, by format. hc.cu's norm runs
// them on each stream-row of mix_down's input, hc_prompt8_kernel.cuh's up kernel on each row of
// mix_up's; the tests restate them on the host.
//   FP8    ignis_image_quantize_tokens' rule (image/fp8_quant.cuh): scale amax / 448, codes
//          E4M3(x * (448 / amax)) rounded to nearest even and saturated; a row below kE4m3MinAmax
//          (an all-zero row among them) codes 0 and scale 1.
//   INT8   #942's A8 rule (int8_quant.cuh): scale amax / 127, codes clamp(rn(x * (127 / amax)),
//          -127, 127); a row of zeros codes 0 and scale 0, a row holding an Inf or a NaN codes 0 and
//          scale NaN.
#pragma once

#include "../image/fp8_quant.cuh"
#include "../int8_quant.cuh"

#include <cuda_fp8.h>

#include <cstdint>

namespace ignis::flash_next::hc_prompt8 {

// What a row's codes are taken with: `inverse` multiplies each value, `scale` is stored.
struct RowScale {
  float scale;
  float inverse;
};

// The row's scale from its amax (fmaxf of |x|) and whether every value was finite.
template <bool kInt8> __device__ __forceinline__ RowScale row_scale(float amax, bool finite) {
  if constexpr (kInt8) {
    const ignis_int8::Scale s = ignis_int8::row_scale(amax, finite);
    return {s.scale, s.inverse};
  } else {
    (void)finite;
    return {ignis_image::e4m3_token_scale(amax), ignis_image::e4m3_token_inverse(amax)};
  }
}

// One value's code (a byte of E4M3 or int8).
template <bool kInt8> __device__ __forceinline__ uint8_t code_of(float x, float inverse) {
  if constexpr (kInt8) {
    return static_cast<uint8_t>(static_cast<int8_t>(ignis_int8::code(x, inverse)));
  } else {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(__fmul_rn(x, inverse), __NV_SATFINITE, __NV_E4M3));
  }
}

// Whether |x| is finite (INT8's rule watches it).
__device__ __forceinline__ bool finite_value(float x) { return ignis_int8::finite(x); }

// GitHub #971: the up product's INT8 activations are coded rotated. A row's `rank` values (the down
// product's SiLU) in halves of 128, each half h' = H h, H the 128-wide Hadamard matrix of +1 and -1 (the
// in-place transform: for len = 1, 2, 4, .. 64, every pair (j, j + len) of a block of 2 len becomes (a + b,
// a - b), each one fp32 operation), then INT8's rule on the row's 256 rotated values; mix_up's INT8 copy is
// taken from its rows rotated the same way (hc_prompt8.h's int8_weights), its scale over 128, so the
// product is the same sum. Linear codes of the values themselves erred alike on the same inputs of every
// token (the many near zero), and the mixes' prompt KLD went from 1.007x of the original's to 1.068x on that
// product's activations alone; rotated, each code's error spreads over a half's 128 inputs (1.002x,
// measured by emulation on the RTX 5090: the finding of 2026-12-15).
// Called by every lane of a warp that holds a row, lane l its values 8 l .. 8 l + 7: the stages of len 1,
// 2 and 4 are inside a lane, those of 8, 16, 32 and 64 between lanes 1, 2, 4 and 8 apart (a warp's lanes
// 0..15 are one half, 16..31 the other).
__device__ __forceinline__ void hadamard128_warp(float (&v)[8]) {
#pragma unroll
  for (int len = 1; len < 8; len <<= 1) {
#pragma unroll
    for (int i = 0; i < 8; i += 2 * len) {
#pragma unroll
      for (int j = i; j < i + len; ++j) {
        const float a = v[j], b = v[j + len];
        v[j] = a + b;
        v[j + len] = a - b;
      }
    }
  }
  const int lane = static_cast<int>(threadIdx.x) & 31;
#pragma unroll
  for (int d = 1; d < 16; d <<= 1) {
    const bool upper = (lane & d) != 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float other = __shfl_xor_sync(0xFFFFFFFFU, v[i], d);
      v[i] = upper ? other - v[i] : v[i] + other;
    }
  }
}

}  // namespace ignis::flash_next::hc_prompt8
