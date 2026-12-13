// ignis kernel test: the fixtures and helpers the prompt FP8 test (test_flash_next_prompt_fp8.cu)
// and its timing tool (bench_flash_next_prompt_fp8.cu) share -- OURS (moved out of the test by the review
// of spec #954, the code as it was). Each includes it once, in its own unit.
#pragma once

#include "flash_next/flash_next_internal.h"
#include "flash_next/gdn.h"
#include "flash_next/hc.h"
#include "flash_next/hc_prompt8.h"
#include "flash_next/heads.h"
#include "flash_next/qsa.h"
#include "fp8_gemm_persistent_probe.cuh"

#include "ignis_f6_linear.h"
#include "ignis_fp8_linear.h"
#include "ignis_image_gemm.h"
#include "ignis_moe.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <ctime>
#include <functional>
#include <memory>
#include <thread>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif


namespace {


namespace fn = ignis::flash_next;

int g_failed = 0;

void check(bool ok, const std::string &label) {
  if (!ok) {
    std::fprintf(stderr, "  FAIL: %s\n", label.c_str());
    ++g_failed;
  }
}

void cuda_ok(cudaError_t err, const char *what) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "FATAL: %s: %s\n", what, cudaGetErrorString(err));
    std::exit(EXIT_FAILURE);
  }
}

// The process environment the leaf's switches read (process_environment.h); nullptr unsets it.
void set_environment(const char *name, const char *value) {
#ifdef _WIN32
  SetEnvironmentVariableA(name, value);
#else
  if (value != nullptr) {
    setenv(name, value, 1);
  } else {
    unsetenv(name);
  }
#endif
}

uint32_t lcg(uint32_t &state) {
  state = state * 1664525U + 1013904223U;
  return state;
}

uint16_t bf16_bits(float v) {
  uint32_t u;
  std::memcpy(&u, &v, 4);
  const uint32_t rounding = 0x7FFFU + ((u >> 16) & 1U);
  return static_cast<uint16_t>((u + rounding) >> 16);
}

float bf16_value(uint16_t bits) {
  const uint32_t u = static_cast<uint32_t>(bits) << 16;
  float v;
  std::memcpy(&v, &u, 4);
  return v;
}

// Activations with a spread of magnitudes per row and an outlier column, as a trunk's normed
// hidden state has.
std::vector<uint16_t> activations(int32_t tokens, int32_t cols, uint32_t seed) {
  std::vector<uint16_t> x(static_cast<std::size_t>(tokens) * cols);
  for (int32_t t = 0; t < tokens; ++t) {
    const float row_scale = 0.25F + static_cast<float>(lcg(seed) % 1000) * 4e-3F;
    for (int32_t c = 0; c < cols; ++c) {
      float u = static_cast<float>(lcg(seed) >> 8) / 16777216.0F * 2.0F - 1.0F;
      if (c % 97 == 13) u *= 12.0F;
      x[static_cast<std::size_t>(t) * cols + c] = bf16_bits(u * row_scale);
    }
  }
  return x;
}

// An FP8 row-scale payload of `rows` x `cols` (flash-next-layout.md 6.1): random finite codes,
// then the BF16 scales at the next multiple of 256 bytes.
std::vector<uint8_t> fp8_payload(int32_t rows, int32_t cols, uint32_t seed, std::vector<uint8_t> &codes,
                                 std::vector<double> &scales) {
  const std::size_t count = static_cast<std::size_t>(rows) * cols;
  const std::size_t scales_at = (count + 255) / 256 * 256;
  std::vector<uint8_t> payload(scales_at + static_cast<std::size_t>(rows) * 2, 0);
  scales.resize(rows);
  for (int32_t r = 0; r < rows; ++r) {
    const uint16_t bits = bf16_bits(0.0005F + static_cast<float>(lcg(seed) % 100) * 1e-5F);
    std::memcpy(&payload[scales_at + static_cast<std::size_t>(r) * 2], &bits, 2);
    scales[r] = bf16_value(bits);
  }
  for (std::size_t i = 0; i < count; ++i) {
    uint8_t code = static_cast<uint8_t>(lcg(seed) >> 24);
    if ((code & 0x7F) == 0x7F) code = static_cast<uint8_t>(code - 1);  // never NaN
    payload[i] = code;
  }
  codes.assign(payload.begin(), payload.begin() + static_cast<std::ptrdiff_t>(count));
  return payload;
}

struct Device {
  void *p = nullptr;
  explicit Device(std::size_t bytes) { cuda_ok(cudaMalloc(&p, bytes), "cudaMalloc"); }
  ~Device() { cudaFree(p); }
  Device(const Device &) = delete;
  Device &operator=(const Device &) = delete;
};

template <typename T>
void upload(Device &d, const std::vector<T> &host) {
  cuda_ok(cudaMemcpy(d.p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
}

constexpr int32_t kSharedHidden = 2048, kSharedInter = 512;

struct SharedFixture {
  std::vector<uint8_t> gate_codes, up_codes, down_codes;
  std::vector<double> gate_scale, up_scale, down_scale;
  Device gate, up, down;
  explicit SharedFixture(const std::vector<uint8_t> &g, const std::vector<uint8_t> &u, const std::vector<uint8_t> &d)
      : gate(g.size()), up(u.size()), down(d.size()) {
    upload(gate, g);
    upload(up, u);
    upload(down, d);
  }
};

std::unique_ptr<SharedFixture> make_shared_fixture() {
  std::vector<uint8_t> gc, uc, dc;
  std::vector<double> gs, us, ds;
  const auto g = fp8_payload(kSharedInter, kSharedHidden, 0x941A, gc, gs);
  const auto u = fp8_payload(kSharedInter, kSharedHidden, 0x941B, uc, us);
  const auto d = fp8_payload(kSharedHidden, kSharedInter, 0x941C, dc, ds);
  auto f = std::make_unique<SharedFixture>(g, u, d);
  f->gate_codes = gc, f->up_codes = uc, f->down_codes = dc;
  f->gate_scale = gs, f->up_scale = us, f->down_scale = ds;
  return f;
}

// GitHub #941's oracle: the shared expert's FP8 route as first built (shared_fp8.cu before its
// levers), five launches on the default tile: x quantized, gate and up into fp32 in one grouped
// launch, this SwiGLU kernel, h quantized, down into fp32.
__global__ void oracle_swiglu(const float *__restrict__ gate, const float *__restrict__ up,
                              __nv_bfloat16 *__restrict__ h, std::size_t count) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float g = gate[i];
  h[i] = __float2bfloat16_rn(g / (1.0f + expf(-g)) * up[i]);
}

struct OracleWorkspace {
  Device x_codes, x_scales, gate, up, h_codes, h_scales;
  explicit OracleWorkspace(int32_t tokens)
      : x_codes(static_cast<std::size_t>(tokens) * kSharedHidden), x_scales(static_cast<std::size_t>(tokens) * 4),
        gate(static_cast<std::size_t>(tokens) * kSharedInter * 4), up(static_cast<std::size_t>(tokens) * kSharedInter * 4),
        h_codes(static_cast<std::size_t>(tokens) * kSharedInter), h_scales(static_cast<std::size_t>(tokens) * 4) {}
};

void oracle_gate_up(const SharedFixture &f, int32_t tokens, OracleWorkspace &w, cudaStream_t stream, int32_t &rc) {
  const ignis_fp8_segment segments[2] = {{f.gate.p, kSharedInter, w.gate.p}, {f.up.p, kSharedInter, w.up.p}};
  rc |= ignis_image_gemm_w8a8_grouped(segments, 2, kSharedHidden, w.x_codes.p, static_cast<const float *>(w.x_scales.p),
                                      static_cast<uint32_t>(tokens), 1, stream);
}

void oracle_swiglu_launch(int32_t tokens, OracleWorkspace &w, void *h, cudaStream_t stream, int32_t &rc) {
  const std::size_t count = static_cast<std::size_t>(tokens) * kSharedInter;
  oracle_swiglu<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
      static_cast<const float *>(w.gate.p), static_cast<const float *>(w.up.p), static_cast<__nv_bfloat16 *>(h), count);
  if (cudaGetLastError() != cudaSuccess) rc |= -1;
}

int32_t oracle_shared(const SharedFixture &f, const void *x, int32_t tokens, OracleWorkspace &w, void *h, float *shared,
                      cudaStream_t stream) {
  const auto t = static_cast<uint32_t>(tokens);
  int32_t rc = ignis_image_quantize_tokens(x, t, kSharedHidden, w.x_codes.p, static_cast<float *>(w.x_scales.p), stream);
  oracle_gate_up(f, tokens, w, stream, rc);
  oracle_swiglu_launch(tokens, w, h, stream, rc);
  rc |= ignis_image_quantize_tokens(h, t, kSharedInter, w.h_codes.p, static_cast<float *>(w.h_scales.p), stream);
  rc |= ignis_image_gemm_w8a8(f.down.p, kSharedHidden, kSharedInter, w.h_codes.p, static_cast<const float *>(w.h_scales.p),
                              t, shared, 1, stream);
  return rc;
}

const char *tile_name(uint32_t tile) {
  static const char *const names[IGNIS_IMAGE_TILE_COUNT] = {"128x128", "64x64",       "32x64",      "128x256",
                                                             "128x128k128", "128x112k128", "persistent", "balanced"};
  return tile < IGNIS_IMAGE_TILE_COUNT ? names[tile] : "?";
}

// GitHub #957, round 2: the persistent tiles take a plain product alone, not the SwiGLU.
bool persistent_tile(uint32_t tile) {
  return tile == IGNIS_IMAGE_TILE_PERSISTENT || tile == IGNIS_IMAGE_TILE_PERSISTENT_BALANCED;
}

uint32_t device_sms() {
  int device = 0, sms = 0;
  cuda_ok(cudaGetDevice(&device), "cudaGetDevice");
  cuda_ok(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device), "SM count");
  return static_cast<uint32_t>(sms);
}

int32_t route_steps(const SharedFixture &f, const void *x, int32_t tokens, OracleWorkspace &w, void *h, float *shared,
                    bool rows_x, bool rows_h, uint32_t tile_gu, uint32_t tile_down, uint32_t dependent,
                    cudaStream_t stream);

// One composition of the route's four steps from the public calls: x quantized by fn_quantize_rows
// (`rows_x`) or ignis_image_quantize_tokens, gate and up with the SwiGLU on `tile_gu`, h quantized as
// `rows_h` says, down on `tile_down`, the launches after x's programmatic dependents of the one before
// where `dependent` says; the oracle's workspace holds the codes.
int32_t route_steps(const SharedFixture &f, const void *x, int32_t tokens, OracleWorkspace &w, void *h, float *shared,
                    bool rows_x, bool rows_h, uint32_t tile_gu, uint32_t tile_down, uint32_t dependent,
                    cudaStream_t stream) {
  const auto t = static_cast<uint32_t>(tokens);
  auto *xs = static_cast<float *>(w.x_scales.p);
  auto *hs = static_cast<float *>(w.h_scales.p);
  const uint32_t dep = dependent;
  int32_t rc = rows_x ? fn::fn_quantize_rows(x, t, kSharedHidden, w.x_codes.p, xs, stream)
                      : ignis_image_quantize_tokens(x, t, kSharedHidden, w.x_codes.p, xs, stream);
  rc |= ignis_image_gemm_w8a8_swiglu(f.gate.p, f.up.p, kSharedInter, kSharedHidden, w.x_codes.p, xs, t, h, tile_gu,
                                     dep, stream);
  rc |= rows_h ? fn::fn_quantize_rows(h, t, kSharedInter, w.h_codes.p, hs, stream, dependent != 0)
               : ignis_image_quantize_tokens(h, t, kSharedInter, w.h_codes.p, hs, stream);
  rc |= ignis_image_gemm_w8a8_tiled(f.down.p, kSharedHidden, kSharedInter, w.h_codes.p, hs, t, shared, tile_down, dep,
                                    stream);
  return rc;
}

// GitHub #957 (spec #954): the five dense products' shapes, each with the calls that run it in a
// chunk: the GDN's qkv (and the attention's q), z, and out (and the attention's o).
struct DenseShape {
  const char *name;
  int32_t rows, cols;
};
constexpr DenseShape kDenseShapes[] = {{"GDN qkv / QSA q", 8192, 2048}, {"GDN z", 4096, 2048}, {"GDN out / QSA o", 2048, 4096}};

// GitHub #957: the route as it ran before (x quantized by ignis_image_quantize_tokens, then
// ignis_image_gemm_w8a8 on the default tile), the bits the five products keep.
int32_t dense_oracle(const void *weight, int32_t rows, int32_t cols, const void *x, int32_t tokens, void *codes,
                     float *scales, void *y, bool y_f32, cudaStream_t stream) {
  const auto t = static_cast<uint32_t>(tokens);
  int32_t rc = ignis_image_quantize_tokens(x, t, static_cast<uint32_t>(cols), codes, scales, stream);
  rc |= ignis_image_gemm_w8a8(weight, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), codes, scales, t, y,
                              y_f32 ? 1U : 0U, stream);
  return rc;
}

// GitHub #957, round 3: the persistent tile the device picks for a call (IGNIS_IMAGE_TILE_PERSISTENT or
// _BALANCED), or IGNIS_IMAGE_TILE_COUNT where it picks another; and the fewest CTAs that walk a stride
// call's tiles in the plan's round count (0 for a balanced call or another tile).
uint32_t persistent_pick(uint32_t tokens, uint32_t rows, uint32_t cols, int32_t ctas_per_sm) {
  namespace plan = ignis::launch_plan;
  plan::DeviceRecord card;
  check(plan::current_device_record(&card) == nullptr, "the device record");
  const uint32_t tile = plan::fp8_gemm_tile(card, tokens, rows, cols, true, ctas_per_sm);
  return tile == IGNIS_IMAGE_TILE_PERSISTENT || tile == IGNIS_IMAGE_TILE_PERSISTENT_BALANCED ? tile : IGNIS_IMAGE_TILE_COUNT;
}

// GitHub #957, round 2: the persistent form as this unit builds it (its own instantiations, beside the
// leaf's) for the measurements the leaf has no call for: its ceilings (PROBE 1 loads nothing, 2 loads and
// stores nothing; round 3: each after filling the ring once with the call's codes; 3 the product with
// ~60 more loader instructions a stage), its grid held to a 36-SM card's CTAs (or to the fewest CTAs a
// round count needs), and (round 3) the six-bit form's decode in FP16 (F6 2). Their shared memory set as the leaf's prepare sets its own; the CTAs an SM the runtime
// gives them.
int32_t persistent_measured_prepare() {
  namespace plan = ignis::launch_plan;
  plan::DeviceRecord card;
  check(plan::current_device_record(&card) == nullptr, "the device record");
  const int smem = plan::fp8_persistent_smem(plan::fp8_persistent_stages(card));
  for (const void *kernel : {reinterpret_cast<const void *>(ignis_image::gemm_w8a8_kernel_persistent<ignis_image::kYBf16, 0>),
                             reinterpret_cast<const void *>(ignis_image::gemm_w8a8_kernel_persistent<ignis_image::kYBf16, 1>),
                             reinterpret_cast<const void *>(ignis_image::gemm_w8a8_kernel_persistent<ignis_image::kYBf16, 2>),
                             reinterpret_cast<const void *>(ignis_image::gemm_w8a8_kernel_persistent<ignis_image::kYBf16, 3>),
                             reinterpret_cast<const void *>(ignis_image::gemm_w8a8_kernel_persistent<ignis_image::kYBf16, 0, 0, true>),
                             reinterpret_cast<const void *>(ignis_image::gemm_w8a8_kernel_persistent<ignis_image::kYBf16, 0, 1>),
                             reinterpret_cast<const void *>(ignis_image::gemm_w8a8_kernel_persistent<ignis_image::kYBf16, 0, 2>)}) {
    cuda_ok(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem), "persistent attribute");
  }
  int ctas = 0;
  cuda_ok(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, ignis_image::gemm_w8a8_kernel_persistent<ignis_image::kYBf16, 0>,
                                                        ignis_image::kPersistentThreads, static_cast<std::size_t>(smem)),
          "persistent occupancy");
  return ctas;
}

// The measured arms of the persistent form, BF16 out, `balanced` or in stride: PROBE 0 with `cta_cap` CTAs at
// most (and `dependent`, a programmatic dependent launch), 1, 2, 3; F6 1 or 2 a weight in the six-bit form.
template <int PROBE, int F6 = 0>
int32_t persistent_measured(const void *weight, uint32_t rows, uint32_t cols, const void *codes, const float *scales,
                            uint32_t tokens, void *y, int32_t ctas_per_sm, bool balanced, uint32_t cta_cap,
                            cudaStream_t stream, bool dependent = false) {
  return ignis_image::gemm_w8a8_persistent_launch<ignis_image::kYBf16, PROBE, F6>(
      "persistent (measured)", weight, rows, cols, codes, scales, tokens, y, ctas_per_sm, balanced, dependent, cta_cap,
      stream);
}

constexpr float kEps = 1e-6F;

}  // namespace
