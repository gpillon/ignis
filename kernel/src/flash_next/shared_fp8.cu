// ignis kernel leaf -- Qwen4-35B-A3B's shared expert on FP8 activations (GitHub #941, spec #937;
// OURS, ADR 0065's route).
//
// ignis_moe_shared_expert reads BF16 activations on the FP8 row-scale linear. A prompt chunk of a
// load that runs FP8 activations (ignis_model.h's prefill_dense_activations) runs the three
// products of the expert the way fn_linear runs a taking matrix (linear.cu): x quantized per token
// to E4M3 (ignis_image_quantize_tokens), gate and up in one grouped W8A8 launch into fp32, the
// SwiGLU h = BF16(silu(gate) * up) as the BF16 route rounds it, h quantized per token in its turn,
// and the down product, fp32, into the combine's input. Every step takes one token's row alone
// (the GEMM splits no sum along the inputs), so a row's bytes are the same in any call past the
// GEMV's rows (flash_next_internal.h's takes_fp8_activations).

#include "flash_next_internal.h"

#include "ignis_image_gemm.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <string>

namespace ignis::flash_next {

namespace {

std::size_t up256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

// The workspace's regions, in order.
struct Regions {
  std::size_t x_codes, x_scales, gate, up, h_codes, h_scales, total;
};

Regions regions(int32_t rows, int32_t hidden, int32_t intermediate) {
  const auto r = static_cast<std::size_t>(rows);
  Regions out{};
  out.x_codes = 0;
  out.x_scales = out.x_codes + up256(r * static_cast<std::size_t>(hidden));
  out.gate = out.x_scales + up256(r * sizeof(float));
  out.up = out.gate + up256(r * static_cast<std::size_t>(intermediate) * sizeof(float));
  out.h_codes = out.up + up256(r * static_cast<std::size_t>(intermediate) * sizeof(float));
  out.h_scales = out.h_codes + up256(r * static_cast<std::size_t>(intermediate));
  out.total = out.h_scales + up256(r * sizeof(float));
  return out;
}

// h[i] = BF16(silu(gate[i]) * up[i]), silu(v) = v / (1 + e^-v): the SwiGLU epilogue of
// ignis_fp8_linear_swiglu's, on the fp32 products.
__global__ void swiglu_bf16(const float *__restrict__ gate, const float *__restrict__ up,
                            __nv_bfloat16 *__restrict__ h, std::size_t count) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float g = gate[i];
  h[i] = __float2bfloat16_rn(g / (1.0f + expf(-g)) * up[i]);
}

}  // namespace

std::size_t shared_fp8_bytes(int32_t rows, int32_t hidden, int32_t intermediate) {
  return regions(rows, hidden, intermediate).total;
}

int32_t fn_shared_expert_fp8(const void *gate, const void *up, const void *down, int32_t hidden, int32_t intermediate,
                             const void *x, int32_t tokens, void *workspace, void *h, float *shared,
                             cudaStream_t stream) {
  const auto fail = [](const std::string &what) {
    fn_set_error("fn_shared_expert_fp8: " + what);
    return -1;
  };
  if (gate == nullptr || up == nullptr || down == nullptr || x == nullptr || workspace == nullptr || h == nullptr ||
      shared == nullptr || hidden <= 0 || intermediate <= 0) {
    return fail("null operand or empty shape");
  }
  if (tokens <= IGNIS_FP8_GEMV_MAX_TOKENS) {
    return fail(std::to_string(tokens) + " rows: the GEMV's calls run the BF16 route");
  }
  const Regions r = regions(tokens, hidden, intermediate);
  auto *base = static_cast<char *>(workspace);
  void *x_codes = base + r.x_codes;
  auto *x_scales = reinterpret_cast<float *>(base + r.x_scales);
  auto *gate_out = reinterpret_cast<float *>(base + r.gate);
  auto *up_out = reinterpret_cast<float *>(base + r.up);
  void *h_codes = base + r.h_codes;
  auto *h_scales = reinterpret_cast<float *>(base + r.h_scales);
  const auto t = static_cast<uint32_t>(tokens), hid = static_cast<uint32_t>(hidden),
             inter = static_cast<uint32_t>(intermediate);

  const ignis_fp8_segment segments[2] = {{gate, inter, gate_out}, {up, inter, up_out}};
  if (ignis_image_quantize_tokens(x, t, hid, x_codes, x_scales, stream) != 0 ||
      ignis_image_gemm_w8a8_grouped(segments, 2, hid, x_codes, x_scales, t, 1, stream) != 0) {
    return fail(std::string("gate and up: ") + ignis_image_gemm_last_error());
  }
  const std::size_t count = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(intermediate);
  constexpr int kThreads = 256;
  swiglu_bf16<<<static_cast<unsigned>((count + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
      gate_out, up_out, static_cast<__nv_bfloat16 *>(h), count);
  if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
    return fail(std::string("the SwiGLU launch failed: ") + cudaGetErrorString(err));
  }
  if (ignis_image_quantize_tokens(h, t, inter, h_codes, h_scales, stream) != 0 ||
      ignis_image_gemm_w8a8(down, hid, inter, h_codes, h_scales, t, shared, 1, stream) != 0) {
    return fail(std::string("down: ") + ignis_image_gemm_last_error());
  }
  return 0;
}

}  // namespace ignis::flash_next
