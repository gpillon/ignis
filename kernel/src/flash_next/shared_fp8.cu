// ignis kernel leaf -- Qwen4-35B-A3B's shared expert on FP8 activations (GitHub #941, spec #937;
// OURS, ADR 0065's route).
//
// ignis_moe_shared_expert reads BF16 activations on the FP8 row-scale linear. A prompt chunk of a
// load that runs FP8 activations (ignis_model.h's prefill_dense_activations) runs the three
// products of the expert the way fn_linear runs a taking matrix (linear.cu): x quantized per token
// to E4M3 (ignis_image_quantize_tokens' rule), gate and up in one W8A8 launch with the SwiGLU
// h = BF16(silu(gate) * up) in its epilogue, as the BF16 route rounds it (ignis_image_gemm_w8a8_swiglu),
// h quantized per token in its turn, and the down product, fp32, into the combine's input. Every
// step takes one token's row alone (the GEMM splits no sum along the inputs), so a row's bytes are
// the same in any call past the GEMV's rows (flash_next_internal.h's takes_fp8_activations).
//
// GitHub #941's levers (spec #937): both products run on a tile the device's SM count sizes to the
// call (ignis_image_gemm_pick_tile), the SwiGLU in the gate and up product's epilogue writes no
// fp32 product, and h is quantized four rows a CTA (quantize_rows): the bits of
// the route as first built (five launches, the default tile, gate and up in fp32 then a SwiGLU
// kernel), the prompt FP8 test's oracle. Round 2 (the same bits): the launches after x's
// quantization are programmatic dependents of the one before (pdl_launch.cuh), each product loading
// its weight's first stages before it waits, and the products' epilogues load their scales before
// their first store. GitHub #960 (spec #954): on a prompt chunk whose mix wrote x's codes into the
// workspace (shared_fp8_x), x is not quantized here: four launches, the same bytes.

#include "flash_next_internal.h"

#include "ignis_image_gemm.h"

#include "../image/fp8_quant.cuh"
#include "../pdl_launch.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <string>

namespace ignis::flash_next {

namespace {

std::size_t up256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

// The workspace's regions, in order.
struct Regions {
  std::size_t x_codes, x_scales, h_codes, h_scales, total;
};

constexpr int kQuantThreads = 256;

// The rows quantize_rows takes: each of its threads holds 8 of a row's values (16 bytes, aligned), a
// row whole warps.
bool rows_fit(const void *x, int32_t cols) {
  return cols % 256 == 0 && cols / 8 <= kQuantThreads && reinterpret_cast<std::uintptr_t>(x) % 16 == 0;
}

// ignis_image_quantize_tokens' per-token E4M3 quantization (ignis_image_gemm.h's rule, fp8_quant.cuh's
// steps) with each thread holding 8 of a row's values, read once, and kQuantThreads / (cols / 8) rows a
// CTA: at the shared intermediate's 512 columns ignis_image_quantize_tokens' one 256-thread CTA a row
// kept 64 of its threads busy. The amax is a max, which any order gives, and each code the same
// instruction on the same value: the same bytes. Launched as a programmatic dependent, it reads x
// only after the producer's wait (an ordinary launch's returns at once), with coherent loads through
// a pointer that is not __restrict__ (GitHub #985: ptxas may move a non-coherent one above the wait).
__global__ void __launch_bounds__(kQuantThreads) quantize_rows(const __nv_bfloat16 *x, int tokens,
                                                               int cols, uint8_t *__restrict__ codes,
                                                               float *__restrict__ scales) {
  __shared__ float partial[kQuantThreads / 32];
  ignis::pdl::launch_dependents();
  ignis::pdl::wait();
  const int per = cols / 8;
  const int local = threadIdx.x / per;
  const int i = threadIdx.x % per;
  const int row = blockIdx.x * (kQuantThreads / per) + local;
  const bool live = row < tokens;
  uint4 v = make_uint4(0, 0, 0, 0);
  if (live) v = __ldcg(reinterpret_cast<const uint4 *>(x + static_cast<std::size_t>(row) * cols) + i);
  const __nv_bfloat162 *pairs = reinterpret_cast<const __nv_bfloat162 *>(&v);
  float2 f[4];
  float amax = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    f[j] = __bfloat1622float2(pairs[j]);
    amax = fmaxf(amax, fmaxf(fabsf(f[j].x), fabsf(f[j].y)));
  }
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, m));
  if ((threadIdx.x & 31) == 0) partial[threadIdx.x >> 5] = amax;
  __syncthreads();
  if (!live) return;
  amax = 0.0f;
  for (int w = local * per / 32; w < (local + 1) * per / 32; ++w) amax = fmaxf(amax, partial[w]);
  const float inverse = ignis_image::e4m3_token_inverse(amax);
  if (i == 0) scales[row] = ignis_image::e4m3_token_scale(amax);
  uint32_t packed[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    packed[j] = static_cast<uint32_t>(ignis_image::e4m3x2_quantize(f[2 * j].x, f[2 * j].y, inverse)) |
                (static_cast<uint32_t>(ignis_image::e4m3x2_quantize(f[2 * j + 1].x, f[2 * j + 1].y, inverse)) << 16);
  }
  reinterpret_cast<uint2 *>(codes + static_cast<std::size_t>(row) * cols)[i] = make_uint2(packed[0], packed[1]);
}

// x [tokens][cols] BF16 quantized per token: quantize_rows where `rows` asks for it and its rows fit,
// else ignis_image_quantize_tokens. 0, or -1 with the reason in `error`.
// With `dependent`, quantize_rows' launch is a programmatic dependent of the kernel before it.
int32_t quantize(const void *x, uint32_t tokens, uint32_t cols, void *codes, float *scales, bool rows,
                 cudaStream_t stream, std::string &error, bool dependent = false) {
  if (!rows || !rows_fit(x, static_cast<int32_t>(cols))) {
    if (ignis_image_quantize_tokens(x, tokens, cols, codes, scales, stream) == 0) return 0;
    error = ignis_image_gemm_last_error();
    return -1;
  }
  const uint32_t rows_a_cta = kQuantThreads / (cols / 8);
  const dim3 grid((tokens + rows_a_cta - 1) / rows_a_cta);
  cudaError_t err =
      ignis::pdl::launch(quantize_rows, grid, dim3(kQuantThreads), 0, stream, dependent,
                         static_cast<const __nv_bfloat16 *>(x), static_cast<int>(tokens), static_cast<int>(cols),
                         static_cast<uint8_t *>(codes), scales);
  if (err == cudaSuccess) err = cudaGetLastError();
  if (err != cudaSuccess) {
    error = std::string("the quantization's launch failed: ") + cudaGetErrorString(err);
    return -1;
  }
  return 0;
}

// The route's quantizer of x and of h: quantize_rows (true) or ignis_image_quantize_tokens. The timing
// of 2026-12-10 (16 to 8,192 rows, the RTX 5090): on h's 512 columns quantize_rows took 2.8 us at
// 2,048 rows against 6.2 (4.3 against 6.4 at 8,192), within 0.5 us of it below 2,048; on x's 2,048,
// where ignis_image_quantize_tokens' CTA is a row whole, within 0.6 us either way, so x keeps it.
constexpr bool kRowsX = false, kRowsH = true;
// The route's launches after x's quantization are programmatic dependents, each kernel letting the
// next start at its own start. The timing of 2026-12-10 (five interleaved repeats, medians): 15.1 us
// against 17.2 as ordinary launches at 512 rows, the same at 2,048 and 8,192 (35.3 / 35.4, 165.2 /
// 165.4), and letting the next start only after the K loop (or as a CTA ends) no different.
constexpr bool kDependent = true;

Regions regions(int32_t rows, int32_t hidden, int32_t intermediate) {
  const auto r = static_cast<std::size_t>(rows);
  Regions out{};
  out.x_codes = 0;
  out.x_scales = out.x_codes + up256(r * static_cast<std::size_t>(hidden));
  out.h_codes = out.x_scales + up256(r * sizeof(float));
  out.h_scales = out.h_codes + up256(r * static_cast<std::size_t>(intermediate));
  out.total = out.h_scales + up256(r * sizeof(float));
  return out;
}

}  // namespace

std::size_t shared_fp8_bytes(int32_t rows, int32_t hidden, int32_t intermediate) {
  return regions(rows, hidden, intermediate).total;
}

Fp8Activations shared_fp8_x(void *workspace, int32_t tokens, int32_t hidden) {
  // The regions of x come first and do not depend on the intermediate width.
  const Regions r = regions(tokens, hidden, 0);
  Fp8Activations x;
  x.codes = static_cast<uint8_t *>(workspace) + r.x_codes;
  x.scales = reinterpret_cast<float *>(static_cast<char *>(workspace) + r.x_scales);
  x.cols = hidden;
  return x;
}

int32_t fn_quantize_rows(const void *x, uint32_t tokens, uint32_t cols, void *codes, float *scales,
                         cudaStream_t stream, bool dependent) {
  if (!rows_fit(x, static_cast<int32_t>(cols))) {
    fn_set_error("fn_quantize_rows: " + std::to_string(cols) + " columns at that address do not fit its rows");
    return -1;
  }
  std::string error;
  if (quantize(x, tokens, cols, codes, scales, true, stream, error, dependent) != 0) {
    fn_set_error("fn_quantize_rows: " + error);
    return -1;
  }
  return 0;
}

int32_t fn_shared_expert_fp8(const void *gate, const void *up, const void *down, int32_t hidden, int32_t intermediate,
                             const void *x, int32_t tokens, void *workspace, void *h, float *shared,
                             cudaStream_t stream, bool x_quantized) {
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
  void *h_codes = base + r.h_codes;
  auto *h_scales = reinterpret_cast<float *>(base + r.h_scales);
  const auto t = static_cast<uint32_t>(tokens), hid = static_cast<uint32_t>(hidden),
             inter = static_cast<uint32_t>(intermediate);

  std::string error;
  // x's quantization follows whatever the stream ordered before the call (the fork of the side
  // branch): an ordinary launch. Each launch after it depends on the one before alone. GitHub #960:
  // with x's codes written by its producer, the gate and up launch follows that fork instead.
  if (!x_quantized && quantize(x, t, hid, x_codes, x_scales, kRowsX, stream, error) != 0) return fail("x: " + error);
  if (ignis_image_gemm_w8a8_swiglu(gate, up, inter, hid, x_codes, x_scales, t, h, IGNIS_IMAGE_TILE_PICK,
                                   kDependent && !x_quantized, stream) != 0) {
    return fail(std::string("gate and up: ") + ignis_image_gemm_last_error());
  }
  if (quantize(h, t, inter, h_codes, h_scales, kRowsH, stream, error, kDependent) != 0) return fail("h: " + error);
  if (ignis_image_gemm_w8a8_tiled(down, hid, inter, h_codes, h_scales, t, shared, IGNIS_IMAGE_TILE_PICK, kDependent,
                                  stream) != 0) {
    return fail(std::string("down: ") + ignis_image_gemm_last_error());
  }
  return 0;
}

}  // namespace ignis::flash_next
