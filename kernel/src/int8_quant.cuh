// ignis kernel leaf -- the INT8 rule of the 8-bit prompt products, one place for every kernel that
// quantizes by it (OURS; GitHub #942, spec #937):
//   A8   a row of activations (a token's, or a group of its inputs): scale amax / 127, codes
//        clamp(rn(x * (127 / amax)), -127, 127), each one fp32 operation; a row of zeros codes 0 and
//        scale 0, a row holding an Inf or a NaN codes 0 and scale NaN.
//   W8   an output row of an FP8 row-scale matrix, from its E4M3 values: A8's codes, its scale times
//        the row's BF16 scale; a row of zeros codes 0 and scale 0, a row holding a NaN code codes 0
//        and scale NaN.
// The dense prefill's row-scale matrices (dense_prefill.cu; from GitHub #971 every row of activations
// and of weights is rotated first, a 128-wide Hadamard of each 128 inputs), the hyper-connection mixes'
// INT8 products (flash_next/hc_prompt8_quant.cuh, flash_next/hc_prompt8_int8.cu; from GitHub #971 the up
// product's rows of activations and of weights are rotated first too) and the routed
// experts' W8A8 prefill (moe_prefill_w8a8.cu: a row's 128-input groups, rotated too, every input finite)
// take it; the tests restate it on the host.
#pragma once

namespace ignis_int8 {

// What a row's codes are taken with: `inverse` multiplies each value, `scale` is stored.
struct Scale {
  float scale;
  float inverse;
};

// Whether |x| is finite (A8's rule watches it).
__device__ __forceinline__ bool finite(float x) { return fabsf(x) <= 3.402823466e38F; }

// A8: the row's scale from its amax (fmaxf of |x|) and whether every value was finite.
__device__ __forceinline__ Scale row_scale(float amax, bool all_finite) {
  const bool live = all_finite && amax > 0.0F;
  return {live ? __fdiv_rn(amax, 127.0F) : all_finite ? 0.0F : __int_as_float(0x7FC00000),
          live ? __fdiv_rn(127.0F, amax) : 0.0F};
}

// One value's code, taken with its row's `inverse`.
__device__ __forceinline__ int code(float x, float inverse) { return max(-127, min(127, __float2int_rn(x * inverse))); }

// W8: an output row's codes are taken with `inverse` (code()) and `w_scale` stored, from its E4M3
// values' amax, whether one of them was a NaN, and the row's BF16 scale as fp32.
struct WeightRow {
  float inverse;
  float w_scale;
};
__device__ __forceinline__ WeightRow weight_row(float amax, bool nan, float bf16_scale) {
  const Scale s = row_scale(amax, !nan);
  return {s.inverse, !nan && amax > 0.0F ? __fmul_rn(s.scale, bf16_scale) : s.scale};
}

}  // namespace ignis_int8
