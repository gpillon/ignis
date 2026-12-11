// ignis kernel leaf -- the Flash-Next GDN layer core (spec flash-next/04, GitHub #302, slice S2):
// OURS (ADR 0043), no port claim. fn_gdn_layer (flash_next_internal.h) is the program's entry
// point; this header names the stage under it so the kernel-leaf tests drive it on their own state
// buffers, without a seq pool.
//
// The oracle is transformers' Qwen4ExpTextGatedDeltaNet (models/qwen4_exp/modeling_qwen4_exp.py):
//
//   qkv = in_proj_qkv(x), z = in_proj_z(x), a = in_proj_a(x), b = in_proj_b(x)   BF16 each
//   qkv = silu(causal_conv1d(qkv))            depthwise, kernel 4, over the 10240 channels, the
//                                             weight [channels][4] as conv1d.weight stores it
//   q, k, v = split(qkv, [2048, 2048, 6144])  16 / 16 / 48 heads of 128 (Qwen4-35B-A3B: 32 value
//                                             heads, 4096 wide)
//   beta = bf16(sigmoid(b));  g = -exp(A_log) * softplus(a + dt_bias)          fp32
//   o = gated_delta_rule(l2norm(q), l2norm(k), v, g, beta) / sqrt(128)        value head h reads
//                                                                             q/k head h / 3 (/ 2)
//   o = rmsnorm_gated(o, z): bf16(bf16(weight * bf16(o * rsqrt(mean(o^2) + eps))) * sigmoid(z))
//   y = out_proj(o)
//
// The projections are fn_linear; the recurrence is the vendored ninfer op, which takes both models'
// head counts, or on a prompt chunk of 64 tokens or more under the load's route (Batch::
// gdn_prefill_ours, GitHub #933) ignis's own GDN prefill, the 27B's (kernel/src/gdn_prefill.h),
// which takes them too; the convolution, the gating and the sigmoid-gated norm are ours
// (the vendored convolution reads its weight tap-major, the 27B's gating takes FP32 A_log /
// dt_bias, its norm gates with SiLU).
//
// A call is either one token per lane (decode, and a one-token prefill chunk), whose recurrence
// runs on the vendored snapshot form, reading and writing each lane's state at its slot from
// device memory (graph-safe); or one lane of several tokens (prefill, eager), whose recurrent
// state is gathered from its slot into scratch, advanced by the plain form and scattered back (on
// ignis's own GDN prefill with the lane's slot named, Batch::prompt_slot, advanced in place). The
// convolution reads and writes the lane's taps at its slot in both.

#pragma once

#include "flash_next_internal.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ignis::flash_next::gdn {

// The geometry this stage is written for; anything else is refused by name. The value heads are a
// model's of heads.h, and the kernels' template argument.
inline constexpr int32_t kQkHeads = 16;
inline constexpr int32_t kHeadDim = 128;
inline constexpr int32_t kConvKernel = 4;
inline constexpr int32_t kKeyWidth = kQkHeads * kHeadDim;        // 2048
// Flash-Next's and Qwen4-35B-A3B's: 6144 and 4096, 10240 and 8192.
__host__ __device__ constexpr int32_t value_width(int32_t value_heads) { return value_heads * kHeadDim; }
__host__ __device__ constexpr int32_t conv_channels(int32_t value_heads) {
  return 2 * kKeyWidth + value_width(value_heads);
}
inline constexpr int32_t kConvStateTaps = kConvKernel - 1;       // 3
// The vendored snapshot forms take at most this many lanes at one token each.
inline constexpr int32_t kMaxLanes = 8;
// A verify call's columns per lane: the vendored replay record's domain.
inline constexpr int32_t kMinRecordColumns = 2;
inline constexpr int32_t kMaxRecordColumns = 16;

// One GDN layer's lane states, every slot (the seq pool's gdn_pool layer, or a test's buffers).
struct State {
  void *conv = nullptr;       // BF16 [slots][kConvStateTaps][conv channels], oldest tap first
  float *recurrent = nullptr; // FP32 [slots][value heads][kHeadDim][kHeadDim]
  int32_t slots = 0;
};

// The geometry check fn_gdn_layer makes; null, or what it refuses.
const char *check_geometry(const Geometry &g);

// y = the layer core of x for the batch, advancing the lanes' states at batch.slots. x, y: BF16
// [rows][hidden]. 0, or -1 with fn_set_error.
// `ordinal` is the layer's GDN ordinal: where a verify call's records go (Batch::verify).
// GitHub #960: `x_codes`, x's FP8 activations as its producer wrote them (Fp8Activations), or null:
// the qkv and z projections read them where they take FP8 activations (fn_linear's `codes`); and on
// such a call (Batch::fp8_activations) whose out projection takes FP8 activations, the gated norm
// writes their codes (gated_norm below) in place of its BF16 rows (Batch::producer_codes).
int32_t run(const Geometry &g, const State &state, const GdnWeights &w, const Batch &batch,
            const void *x, void *y, ninfer::DeviceArena &scratch, cudaStream_t stream, int32_t ordinal = 0,
            const Fp8Activations *x_codes = nullptr);

// GitHub #819: run's own launches for every call it takes, never the decode chain or its verify form
// (gdn_decode.h), which run takes wherever their shapes admit the call: the route those shapes
// replaced, and the reference test_flash_next_gdn and test_flash_next_verify hold the chain to, bit
// for bit. Nothing in the program calls it.
int32_t run_route(const Geometry &g, const State &state, const GdnWeights &w, const Batch &batch, const void *x, void *y,
                  ninfer::DeviceArena &scratch, cudaStream_t stream, int32_t ordinal = 0);

// GitHub #960 (spec #954): the layer's sigmoid-gated norm of `rows` rows for a model of `value_heads`
// heads (o, z: BF16 [rows][value width]; weight BF16 [128]): without `codes`, its BF16 values into
// `out` (one warp a head, the route before #960); with them, a row a CTA, the out projection's FP8
// activations of those values (ignis_image_quantize_tokens' bytes of them), and the values into `out`
// too where it is not null. 0, or -1 with fn_set_error.
int32_t gated_norm(int32_t value_heads, const void *o, const void *z, const void *weight, float eps, int32_t rows,
                   void *out, const Fp8Activations *codes, cudaStream_t stream);

}  // namespace ignis::flash_next::gdn
