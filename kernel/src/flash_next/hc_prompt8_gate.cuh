// ignis kernel leaf -- the stream reduce's gate on the hyper-connection mix's 8-bit prompt route (OURS;
// GitHub #943): bf16(sigmoid(u)) of the up product's BF16 outputs, bit for bit hc.cu's
// bf16(1 / (1 + __expf(-u))) at every BF16 u, without the IEEE division's branch to its slow path, so
// a warp's gates interleave (Nsight Compute, #943: the up kernel's epilogue waited on one division's
// dependent chain at a time, each fenced by its branch).
//   fast    e = ex2.approx.ftz(u * -log2(e)): __expf's MUFU.EX2 without its scaling of results under
//           2^-126, which 1 + e rounds away; x = 1 + e; r = rcp.approx(x) and one Newton step: the
//           IEEE division's own fast path, which it takes for x in [1, 2^126).
//   exact   a warp any of whose x is past that (u <= -87.5, or NaN) takes the reference's division
//           for its pairs: a uniform branch, almost never taken.
// kernel/tests/test_flash_next_hc_prompt8.cu holds both to hc.cu's expression at all 65,536 BF16 values.
#pragma once

#include <cuda_bf16.h>

namespace ignis::flash_next::hc_prompt8 {

// hc.cu's sigmoid, the frozen kernels' (hc_prompt8_reference.cuh).
__device__ __forceinline__ float sigmoid_exact(float v) { return 1.0F / (1.0F + __expf(-v)); }

// sigmoid(v) where 1 + exp(-v) is below 2^126, as sigmoid_exact; `past` is set where it is not (or NaN).
__device__ __forceinline__ float sigmoid_fast(float v, bool &past) {
  float e;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(v * -1.4426950408889634F));
  const float x = 1.0F + e;
  past = past || !(x < 0x1p126F);
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return __fmaf_rn(r, -__fmaf_rn(x, r, -1.0F), r);
}

// The gates of N pairs of BF16 up values, each pair rounded in one paired conversion. The whole warp
// calls it together (a vote picks the exact form for every lane when any lane holds a value past the
// fast one).
template <int N>
__device__ __forceinline__ void gate_pairs(const __nv_bfloat162 (&up)[N], __nv_bfloat162 (&gate)[N]) {
  bool past = false;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const float2 u = __bfloat1622float2(up[i]);
    gate[i] = __floats2bfloat162_rn(sigmoid_fast(u.x, past), sigmoid_fast(u.y, past));
  }
  if (__any_sync(0xFFFFFFFFU, past)) {
#pragma unroll
    for (int i = 0; i < N; ++i) {
      const float2 u = __bfloat1622float2(up[i]);
      gate[i] = __floats2bfloat162_rn(sigmoid_exact(u.x), sigmoid_exact(u.y));
    }
  }
}

}  // namespace ignis::flash_next::hc_prompt8
