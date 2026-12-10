// ignis kernel leaf: device and host helpers shared by the MoE ops and by other leaf kernels that
// borrow them -- OURS (see kernel/include/ignis_moe.h). Leaf-internal, and free of any model's
// sizes: those are moe_set.cuh's, for the sources compiled once per geometry. Here: the error
// channel, the fixed-point accumulator, the tensor-core MMA and the 128-wide Hadamard on a warp.
#ifndef IGNIS_MOE_COMMON_CUH
#define IGNIS_MOE_COMMON_CUH

#include "ignis_moe.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <type_traits>

namespace ignis_moe {

// ---- error channel (host) --------------------------------------------------------------------

void set_error(const std::string &message);
const char *last_error_cstr();
int32_t fail(const std::string &message);
// 0, or -1 with the launch error recorded, for the kernel(s) just enqueued.
int32_t check_launch(const char *op);

// The geometries of ignis_moe.h as constants, for a source that instantiates a template per model.
constexpr ignis_moe_geometry kFlashNext = IGNIS_MOE_FLASH_NEXT;
constexpr ignis_moe_geometry kQwen4 = IGNIS_MOE_QWEN4_35B_A3B;

// ---- the compiled sets (host) ----------------------------------------------------------------

// The ops compiled for one geometry (the sources moe_set.cuh names, built once per geometry).
// moe_common.cu's entry points find the caller's geometry among the sets and run this one's, so a
// model never meets kernels of another's sizes.
struct MoeSet {
  ignis_moe_geometry geometry;
  const char *name;
  int32_t (*prepare)(int device);       // configures the current device's kernels of this set
  int32_t (*cluster_size)(int device);  // 0: not prepared, or no cluster runs
  int32_t (*staged_grid)(int device);   // 0: not prepared, or the staged kernel does not run
  uint64_t (*workspace_bytes)(uint32_t decode_tokens, uint32_t prefill_tokens);
  // `prompt`: a prompt chunk's call (ignis_moe_router_prefill), on the tensor cores where the device runs them.
  int32_t (*router_logits)(const char *op, const void *x, uint32_t tokens, const void *w_router, float *logits,
                           bool prompt, void *stream);
  int32_t (*router)(const char *op, const void *x, uint32_t tokens, const void *w_router, int32_t *ids, float *weights,
                    float *logits, bool prompt, void *stream);
  int32_t (*experts_decode)(const char *op, const void *x, uint32_t tokens, const int32_t *ids, const float *weights,
                            const ignis_moe_slot *slots, const ignis_moe_workspace *workspace, int64_t *acc,
                            unsigned long long *trace, void *stream);
  int32_t (*experts_prefill)(const char *op, const void *x, uint32_t tokens, const int32_t *ids, const float *weights,
                             const ignis_moe_slot *slots, const ignis_moe_workspace *workspace, int64_t *acc,
                             bool columns, void *stream);
};

// The set compiled for `geometry`; null, with the reason recorded for `op`, when there is none.
const MoeSet *moe_set(const char *op, const ignis_moe_geometry *geometry);

constexpr int kMoeMaxDevices = 64;

// 0 on a device ignis_moe_prepare has prepared, else -1 with the reason recorded for `op`.
int32_t require_device_prepared(const char *op);

// ---- slots -----------------------------------------------------------------------------------

__host__ __device__ __forceinline__ bool valid_k2(uint32_t k2) {
  return k2 == 4u || k2 == 5u || k2 == 6u || k2 == 8u;
}

// Runs f(std::integral_constant<int, K2>{}) for the slot's K class: the one place the four K
// instantiations are chosen.
template <typename F> __device__ __forceinline__ void dispatch_k2(uint32_t k2, F &&f) {
  switch (k2) {
  case 4: f(std::integral_constant<int, 4>{}); break;
  case 5: f(std::integral_constant<int, 5>{}); break;
  case 6: f(std::integral_constant<int, 6>{}); break;
  default: f(std::integral_constant<int, 8>{}); break;
  }
}

// A record's planes (flash-next-layout.md §3): the trellis at offset 0, then suh [in] and svh [out] fp16.
struct RecordPlanes {
  const uint32_t *trellis;
  const __half *suh;
  const __half *svh;
};

__device__ __forceinline__ RecordPlanes record_planes(const ignis_moe_slot &slot, uint32_t in,
                                                      uint32_t out, uint32_t k2) {
  const char *base = static_cast<const char *>(slot.record);
  const __half *suh = reinterpret_cast<const __half *>(base + in * out / 16u * k2);
  return RecordPlanes{reinterpret_cast<const uint32_t *>(base), suh, suh + in};
}

// Bytes of a record's trellis tensor: in * out * K / 8.
__host__ __device__ __forceinline__ uint32_t trellis_bytes(uint32_t in, uint32_t out, uint32_t k2) {
  return in * out / 16u * k2;
}

// ---- the routed accumulator: int64 with 32 fractional bits -----------------------------------

// v * 2^32 as an integer. The float product is exact (power of two); the conversion rounds only
// the bits below 2^-32, so integer sums of these are exact and order-independent. A value the
// format cannot hold -- not finite, or |v| >= 2^31 -- traps: saturating or zeroing it would turn
// a broken activation into a finite wrong answer.
__device__ __forceinline__ long long to_fixed(float v) {
  if (!(fabsf(v) < 2147483648.0f)) { __trap(); }
  return __float2ll_rn(v * 4294967296.0f);
}

__device__ __forceinline__ float from_fixed(long long v) {
  return static_cast<float>(v) * 2.3283064365386963e-10f;  // 2^-32, one rounding to fp32
}

__device__ __forceinline__ void add_fixed(long long *acc, float v) {
  atomicAdd(reinterpret_cast<unsigned long long *>(acc), static_cast<unsigned long long>(to_fixed(v)));
}

// ---- tensor cores: mma.m16n8k16, fp16 inputs, fp32 accumulate --------------------------------

__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0,
                                        uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void *smem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(s));
}

__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t *>(&h);
}

// ---- cp.async -------------------------------------------------------------------------------

__device__ __forceinline__ void cp_async16(void *smem, const void *gmem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// ---- the 128-wide Sylvester Hadamard on one warp ---------------------------------------------

// v holds elements 4 * lane .. 4 * lane + 3 of a 128-vector; on return, the vector times
// H128 / sqrt(128) (natural order: entry (i, j) = (-1)^popcount(i & j)).
__device__ __forceinline__ void warp_hadamard128(float (&v)[4]) {
  float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
  v[0] = a + c;
  v[1] = b + d;
  v[2] = a - c;
  v[3] = b - d;
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) {
    const bool upper = (lane & m) != 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float o = __shfl_xor_sync(0xFFFFFFFFu, v[i], m);
      v[i] = upper ? o - v[i] : v[i] + o;
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] *= 0.08838834764831845f;  // 1 / sqrt(128)
}

// The power of two that brings a value bounded by `bound` into [2^13, 2^14): the fp16 operand
// scale. Exact to apply and to undo; 1 for a zero bound.
__device__ __forceinline__ float fp16_operand_scale(float bound) {
  if (!(bound > 0.0f)) return 1.0f;
  int e;
  frexpf(bound, &e);  // bound in [2^(e-1), 2^e)
  return ldexpf(1.0f, 14 - e);
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
  return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
  return v;
}

__device__ __forceinline__ float silu(float v) { return v / (1.0f + expf(-v)); }

}  // namespace ignis_moe

#endif  // IGNIS_MOE_COMMON_CUH
