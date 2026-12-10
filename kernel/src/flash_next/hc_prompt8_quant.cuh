// ignis kernel leaf -- the 8-bit activations of the hyper-connection mix's prompt products (OURS;
// GitHub #943, hc_prompt8.h): a row's codes and scale from its amax, by format. hc.cu's norm runs
// them on each stream-row of mix_down's input, hc_prompt8_kernel.cuh's up kernel on each row of
// mix_up's; the tests restate them on the host.
//   FP8    ignis_image_quantize_tokens' rule (image/fp8_quant.cuh): scale amax / 448, codes
//          E4M3(x * (448 / amax)) rounded to nearest even and saturated; a row below kE4m3MinAmax
//          (an all-zero row among them) codes 0 and scale 1.
//   INT8   #942's A8 rule: scale amax / 127, codes clamp(rn(x * (127 / amax)), -127, 127); a row of
//          zeros codes 0 and scale 0, a row holding an Inf or a NaN codes 0 and scale NaN.
#pragma once

#include "../image/fp8_quant.cuh"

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
    const bool live = finite && amax > 0.0F;
    return {live ? __fdiv_rn(amax, 127.0F) : finite ? 0.0F : __int_as_float(0x7FC00000),
            live ? __fdiv_rn(127.0F, amax) : 0.0F};
  } else {
    (void)finite;
    return {ignis_image::e4m3_token_scale(amax), ignis_image::e4m3_token_inverse(amax)};
  }
}

// One value's code (a byte of E4M3 or int8).
template <bool kInt8> __device__ __forceinline__ uint8_t code_of(float x, float inverse) {
  if constexpr (kInt8) {
    return static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(x * inverse)))));
  } else {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(__fmul_rn(x, inverse), __NV_SATFINITE, __NV_E4M3));
  }
}

// Whether |x| is finite (INT8's rule watches it).
__device__ __forceinline__ bool finite_value(float x) { return fabsf(x) <= 3.402823466e38F; }

}  // namespace ignis::flash_next::hc_prompt8
