// ignis kernel leaf: Qwen4-35B-A3B's routed experts in NVFP4, the record and the arithmetic as
// device functions -- OURS (kernel/include/ignis_moe.h, spec #842).
//
// The record (flash-next-layout.md §15.1) and the arithmetic ignis_moe.h defines for NVFP4
// experts: where a record's planes are, its weight scale, the activation quantizer by a layer's
// static scale, and the BF16 rounding of h, for the tensor-core route (moe_nvfp4_mma.cu, GitHub
// #848). The reference kernels (moe_nvfp4.cu, GitHub #847) hold the same functions in their own
// file, operation for operation; test_moe_nvfp4_mma holds the two routes' results to each other.
#ifndef IGNIS_MOE_NVFP4_CUH
#define IGNIS_MOE_NVFP4_CUH

#include "moe_set.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace ignis_moe::IGNIS_MOE_SET::nvfp4 {

constexpr uint64_t round256(uint64_t v) { return (v + 255) / 256 * 256; }

// The planes of a [kRows][kCols] record: codes row-major (two a byte, the even column in the low
// nibble), then at a multiple of 256 the E4M3 block scales swizzled in 512-byte tiles of 128 rows
// by 4 groups of 16 columns, the FP32 divisor, and the FP32 weight scale 4 bytes after it; zeros to
// a multiple of 256.
template <int kRows, int kCols> struct Record {
  static_assert(kRows % 128 == 0 && kCols % 64 == 0, "blockscale-k16-m128x4 tiles");
  static constexpr int kRowsOut = kRows;
  static constexpr int kColsIn = kCols;
  static constexpr uint64_t kScaleOffset = round256(static_cast<uint64_t>(kRows) * kCols / 2);
  static constexpr uint64_t kDivisorOffset = kScaleOffset + static_cast<uint64_t>(kRows) * kCols / 16;
  static constexpr uint64_t kWeightScaleOffset = kDivisorOffset + 4;
  static constexpr uint64_t kBytes = round256(kDivisorOffset + 8);
};
using GateUpRecord = Record<kGateUpOut, kHidden>;
using DownRecord = Record<kHidden, kInter>;

// The byte of the scale plane that holds the block scale of (row, 16-column group), in a matrix
// `cols` wide: the 512-byte tile of (row / 128, group / 4), then row % 32, (row % 128) / 32 and
// group % 4. A 128-row tile's four groups of one row are one 32-bit word.
__host__ __device__ __forceinline__ uint64_t scale_byte(int row, int group, int cols) {
  return ((((static_cast<uint64_t>(row) / 128) * (cols / 64) + group / 4) * 32 + row % 32) * 4 + (row % 128) / 32) * 4 +
         group % 4;
}

// The record of a selected (expert, projection), trapped unless it is a resident NVFP4 record.
__device__ __forceinline__ const uint8_t *record_of(const ignis_moe_slot *slots, int expert, int projection) {
  check_expert(expert);
  const ignis_moe_slot s = slots[expert * 2 + projection];
  if (s.record == nullptr || s.k2 != IGNIS_MOE_SLOT_NVFP4) { __trap(); }
  return static_cast<const uint8_t *>(s.record);
}

// The record's weight scale s_w (the checkpoint's; the divisor beside it is never read).
template <class R> __device__ __forceinline__ float weight_scale(const uint8_t *record) {
  return *reinterpret_cast<const float *>(record + R::kWeightScaleOffset);
}

__device__ __forceinline__ float e4m3_value(uint8_t b) {
  const __half_raw h = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3);
  return __half2float(__half(h));
}

// Four bytes of E2M1 codes, rounded to nearest and saturated: byte i holds v[2i] in its low nibble.
__device__ __forceinline__ uint32_t e2m1x8(const float *v) {
  uint32_t out;
  asm("{\n"
      ".reg .b8 b0, b1, b2, b3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
      "mov.b32 %0, {b0, b1, b2, b3};\n"
      "}\n"
      : "=r"(out)
      : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
  return out;
}

struct Fp4Block {
  uint32_t lo, hi;  // the codes of elements 0..7 and 8..15
  uint8_t scale;    // E4M3
};

// One block of 16 activations by the layer's static scale `s` (ignis_moe.h): b = e4m3((max |v| / 6)
// / s), saturated; the codes e2m1(v / (b x s)), saturated; a block whose b is 0 has every code 0.
__device__ __forceinline__ Fp4Block quantize16(const float (&v)[16], float s) {
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
  Fp4Block q{0u, 0u,
             static_cast<uint8_t>(__nv_cvt_float_to_fp8(__fdiv_rn(__fdiv_rn(amax, 6.0f), s), __NV_SATFINITE, __NV_E4M3))};
  if (q.scale == 0) return q;
  const float d = __fmul_rn(e4m3_value(q.scale), s);
  float r[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) r[i] = __fdiv_rn(v[i], d);
  q.lo = e2m1x8(r);
  q.hi = e2m1x8(r + 8);
  return q;
}

__device__ __forceinline__ float bf16_round(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

}  // namespace ignis_moe::IGNIS_MOE_SET::nvfp4

#endif  // IGNIS_MOE_NVFP4_CUH
