// GitHub #880 (spec #866): a Qwen4-35B-A3B prompt chunk's dense FP8 row-scale matrices on FP8
// activations -- fn_linear's `fp8_activations` (kernel/src/flash_next/linear.cu). OURS.
//
//   selection   takes_fp8_activations at the chunk's matrices: the GDN's qkv, z and out
//               projections and the attention's q and o take FP8 activations on every call past
//               the GEMV's 8 rows, whatever its rows (the review of #866: a prompt's bits do not
//               depend on where its chunks are cut); the GDN's a and b, the attention's k and v,
//               the indexer's qk and the hyper-connection mix's down product keep BF16 (#880's
//               bench: the W8A8 GEMM runs them slower, or even), as does a call of 8 rows or fewer.
//   cuts        a row's product is the same bytes in every call that holds it: each taking shape's
//               2,048 rows cut into calls of 9, 127, 129, 511 and 1,272 rows write the 2,048-row
//               call's bytes, BF16 and fp32 out.
//   product     each taking shape at 9, 128, 512, 700 and 2,048 rows (a chunk) against an fp64 product of
//               the FP8 activations restated on the host (per row: scale amax / 448, codes
//               E4M3(x * (448 / amax)) rounded to nearest even, each step one fp32 operation;
//               ignis_image_gemm.h) and the payload's codes and BF16 row scales, within the W8A8
//               GEMM's mechanics bound (kernel/tests/test_image_gemm.cu); the outputs poisoned
//               first. Beside it, reported only: the error against the BF16 activations' product
//               (the W8A16 route's reference), the activations' price.
//   unchanged   without the flag, and with it on a call of 8 rows or fewer or on a matrix it does
//               not take, the output is ignis_fp8_linear's (the route before #880) bit for bit.
//   capture     a flagged call captured into a graph and replayed writes its eager bytes: the
//               route syncs and allocates nothing inside a chunk (#878 captures one). Its stream is
//               a non-blocking one, so every copy and poison is ordered on it or synchronized. GitHub
//               #957, round 3: also two calls the device gives the persistent form, on its TMA boxes.
//   six-bit     GitHub #881: a matrix in the six-bit form (ignis_f6_linear.h) with a stage takes
//               FP8 activations as the FP8 matrix of its rounded codes does, bit for bit, its codes
//               staged first; flagged or not, its call is that matrix's; one with no stage (the
//               head's) does not take them. GitHub #957: one whose codes the load staged once
//               (Linear::staged) writes the bytes of the same matrix staged per call, flagged or not,
//               and writes nothing to a per-call stage. GitHub #957, round 3: one staged per call whose
//               call the device gives the persistent form has, under IGNIS_FP8_W8A8_F6_LOADER=1, its codes
//               decoded by that GEMM's loaders (ignis_image_gemm_w8a8_f6), the staged route's bytes with
//               its stage unwritten, at the five shapes, 1,000 to 4,096 rows and 2,064 outputs, both
//               walks, 36 CTAs, BF16 and fp32; unset or `0` staged; another tile's call stages; the
//               loaders' FP16 decode writes the staging's codes for every code at every place and shift.
//   tiles       GitHub #957 (spec #954): the five dense products (GDN qkv and attention q, GDN z, GDN
//               out and attention o) at 9 to 8,192 rows: the route (on the tile the device picks) and
//               the product on every tile named (ignis_image_gemm_w8a8_sized) write the bytes of the
//               route before (ignis_image_quantize_tokens, then ignis_image_gemm_w8a8 on the default
//               tile), BF16 and fp32 out, an all-zero row and one below the smallest amax among them.
//               (The long product's tile rule is held on a 36-SM card and the RTX 5090 by
//               test_launch_plan.cpp.) GitHub #957, round 2: the persistent form among the tiles named,
//               in stride and balanced, and the route under the measurement switch
//               IGNIS_FP8_W8A8_PERSISTENT=0 (the grid's tiles) too; another value fails the call, naming it.
//               Round 3: the persistent tiles on TMA boxes (the default) and under IGNIS_FP8_W8A8_TMA=0 on
//               the loader warpgroup's copies; another value fails the call, naming it.
//               IGNIS_DENSE_FP8_TIMING=1, alone: the timed session (dense_timing; `chunk`, its CHUNK rows
//               alone; `power`, long arms for the clock and power each runs at, dense_power; round 3: the
//               ceilings on the ring filled once and the pick's walk, the loaders' extra instructions);
//               IGNIS_DENSE_FP8_PROFILE=1, alone: each of their kernels once at 2,048 and 4,096
//               rows, for a profiler (round 2: the persistent form's ceilings among them). With IGNIS_SHARED_FP8_TIMING or _PROFILE beside it, the shared
//               expert's runs after it in the same invocation.
//
//   shared      GitHub #941 (spec #937): the shared expert's prompt products on FP8 activations
//               (fn_shared_expert_fp8) at its real shapes (gate and up [512][2048], down [2048][512]) at
//               9, 128, 700 and 2,048 rows: h (BF16) against the fp64 SwiGLU of the FP8 activations'
//               products within the GEMM's bound and BF16's rounding, and the fp32 output against the
//               fp64 down product of that same h, itself quantized per token, within the GEMM's bound;
//               outputs poisoned first; a row's bytes the same in calls of 9 to 1,272 rows; the route's
//               selection (the load option's codes by compute capability; the shared expert past the
//               GEMV's rows only, off under its switch).
//   bits        GitHub #941's levers: the route (the SwiGLU in the gate and up product's epilogue, both
//               products on the tile the device's SM count picks), each product on every tile, and the
//               row quantizer (fn_quantize_rows) on x and on h, write the bytes of the route as first
//               built (oracle_shared: five launches on the default tile)
//               at 9 to 8,192 rows (the chunks of 2,048 and 4,096, the solo 8,192, and cuts between),
//               an all-zero row and one below the quantization's smallest amax among them; the route on
//               a stream of its own (its programmatic dependent launches), its workspace poisoned
//               first; the tile rule (ignis_image_gemm_pick_tile) on 170 and 36 SMs.
//   timing      IGNIS_SHARED_FP8_TIMING=1, alone: the BF16 shared expert, the oracle and the route, each
//               quantizer and each product on every tile, and the four steps composed on the picked or
//               round 1's tiles, as programmatic dependent launches or not, at 16 to 8,192 rows (CUDA
//               graphs).
//               IGNIS_SHARED_FP8_PROFILE=1, alone: each of those kernels once at 2,048 and 8,192 rows,
//               for a profiler.
//
//   producers   GitHub #960 (spec #954): the products on the codes their activations' producer wrote
//               (Fp8Activations). fn_linear on the five dense shapes, FP8 and six-bit (staged per call
//               and once), at 9, 700 and 2,048 rows, given ignis_image_quantize_tokens' codes of x, x
//               itself poisoned: the bytes of the call that quantizes x, BF16 and fp32 out; codes of
//               another width are not read. The GDN's gated norm on one CTA a row (gdn::gated_norm with
//               codes), Qwen4-35B-A3B's 32 value heads and Flash-Next's 48, and the attention's gate on
//               one CTA a row (qsa::gate with codes), 16 query heads and 24, at 1 to 2,048 rows, a zero
//               row, rows below the smallest amax, a NaN and an Inf among them: the BF16 values the
//               kernels of before write, and the pass's codes and scales of those values, byte for
//               byte; without `keep`, the gate leaves `out` as it was. The shared expert with x's codes
//               already in its workspace (x_quantized, x poisoned): the oracle's bytes (in "bits").
//               IGNIS_PRODUCER_CODES_TIMING=1, alone: the timed session (producer_timing);
//               IGNIS_PRODUCER_CODES_PROFILE=1, alone: each producer and its pass once, for a profiler.
//
// sm_120a only (the W8A8 GEMM's image). GPU test (ADR 0006): no SKIP_RETURN_CODE, a missing
// device fails.

#include "flash_next/flash_next_internal.h"
#include "flash_next/gdn.h"
#include "flash_next/hc.h"
#include "flash_next/hc_prompt8.h"
#include "flash_next/heads.h"
#include "flash_next/qsa.h"
#include "image/fp8_gemm_persistent.cuh"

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

// E4M3FN (bias 7, no infinities, 0x7F/0xFF are NaN).
double e4m3_value(uint8_t code) {
  const int sign = (code & 0x80) ? -1 : 1;
  const int exponent = (code >> 3) & 0xF;
  const int mantissa = code & 0x7;
  if (exponent == 0) return sign * std::ldexp(mantissa / 8.0, -6);
  return sign * std::ldexp(1.0 + mantissa / 8.0, exponent - 7);
}

// E4M3FN of a finite fp32 v: the nearest finite code, a tie to the even one, saturated to +-448.
uint8_t e4m3_code(float v) {
  const double a = std::fabs(static_cast<double>(v));
  uint8_t best = 0;
  double best_error = a;
  for (uint8_t code = 1; code < 0x7F; ++code) {
    const double error = std::fabs(e4m3_value(code) - a);
    if (error < best_error || (error == best_error && (code & 1) == 0)) {
      best = code;
      best_error = error;
    }
  }
  return static_cast<uint8_t>(best | (v < 0.0F && best != 0 ? 0x80 : 0));
}

// A row of BF16 activations on the host as ignis_image_quantize_tokens defines it.
void quantize_row(const uint16_t *x, int32_t cols, std::vector<double> &dequantized) {
  float amax = 0.0F;
  for (int32_t c = 0; c < cols; ++c) amax = std::max(amax, std::fabs(bf16_value(x[c])));
  const float min_amax = std::ldexp(7.0F, -120);
  const float scale = amax >= min_amax ? amax / 448.0F : 1.0F;
  const float inverse = amax >= min_amax ? 448.0F / amax : 0.0F;
  dequantized.resize(cols);
  for (int32_t c = 0; c < cols; ++c) {
    const float product = bf16_value(x[c]) * inverse;
    dequantized[c] = e4m3_value(e4m3_code(product)) * static_cast<double>(scale);
  }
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

std::vector<uint8_t> bytes_of(const Device &d, std::size_t bytes) {
  std::vector<uint8_t> out(bytes);
  cuda_ok(cudaMemcpy(out.data(), d.p, bytes, cudaMemcpyDeviceToHost), "download");
  return out;
}

// Tokens sampled from a call of `tokens`: its first and last, and an odd stride between.
std::vector<int32_t> sample_tokens(int32_t tokens) {
  std::vector<int32_t> out;
  const int32_t step = std::max(1, tokens / 11) | 1;
  for (int32_t t = 0; t < tokens; t += step) out.push_back(t);
  if (out.back() != tokens - 1) out.push_back(tokens - 1);
  return out;
}

// One taking shape at one row count: the flagged call against the FP8 x FP8 product.
void product_case(const char *name, int32_t rows, int32_t cols, int32_t tokens, bool y_f32,
                  ninfer::DeviceArena &scratch) {
  const std::string label = std::string(name) + " [" + std::to_string(rows) + "," + std::to_string(cols) + "] x " +
                            std::to_string(tokens) + " rows, " + (y_f32 ? "fp32" : "BF16") + " out";
  std::vector<uint8_t> codes;
  std::vector<double> wscale;
  const auto payload = fp8_payload(rows, cols, 0x880U + static_cast<uint32_t>(rows + cols), codes, wscale);
  const auto x = activations(tokens, cols, 0x11U + static_cast<uint32_t>(tokens));
  const std::size_t width = y_f32 ? 4 : 2;
  Device dw(payload.size()), dx(x.size() * 2), dy(static_cast<std::size_t>(tokens) * rows * width);
  upload(dw, payload);
  upload(dx, x);
  cuda_ok(cudaMemset(dy.p, 0xFF, static_cast<std::size_t>(tokens) * rows * width), "poison");  // unwritten = NaN
  const fn::Linear linear{dw.p, rows, cols, fn::WeightFormat::Fp8RowScale};
  check(fn::takes_fp8_activations(linear, tokens), label + ": the matrix takes FP8 activations");
  check(fn::fn_linear(linear, dx.p, tokens, dy.p, y_f32, scratch, nullptr, 0, true) == 0,
        label + ": runs: " + fn::fn_last_error());
  cuda_ok(cudaDeviceSynchronize(), "sync");
  const auto y_bytes = bytes_of(dy, static_cast<std::size_t>(tokens) * rows * width);
  check(scratch.used() == 0, label + ": the call's scratch is its own scope's");

  // The W8A8 GEMM's mechanics bound (test_image_gemm.cu): per k32 step, 35 * 2^-25 of the prefix
  // sum, the bound so far and the step's magnitudes; one fp32 rounding, and BF16's for a BF16 out.
  const double per_step = 0x1p-25 * 35.0;
  const double out_rel = 0x1p-23 + (y_f32 ? 0.0 : 0x1p-8);
  int bad = 0;
  double worst = 0.0, err2 = 0.0, ref2 = 0.0;
  std::vector<double> a;
  for (int32_t t : sample_tokens(tokens)) {
    const uint16_t *xr = &x[static_cast<std::size_t>(t) * cols];
    quantize_row(xr, cols, a);
    for (int32_t r = 0; r < rows; ++r) {
      const uint8_t *wr = &codes[static_cast<std::size_t>(r) * cols];
      double s = 0.0, e = 0.0, w16 = 0.0;
      for (int32_t k0 = 0; k0 < cols; k0 += 32) {
        double step = 0.0, mag = 0.0;
        for (int32_t c = k0; c < k0 + 32; ++c) {
          const double w = e4m3_value(wr[c]);
          step += a[c] * w;
          mag += std::fabs(a[c] * w);
          w16 += static_cast<double>(bf16_value(xr[c])) * w;
        }
        e += per_step * (std::fabs(s) + e + mag);
        s += step;
      }
      const double ref = s * wscale[r];
      const double tol = e * wscale[r] + std::fabs(ref) * out_rel + 1e-30;
      const std::size_t i = static_cast<std::size_t>(t) * rows + r;
      double y;
      if (y_f32) {
        float v;
        std::memcpy(&v, &y_bytes[i * 4], 4);
        y = v;
      } else {
        uint16_t v;
        std::memcpy(&v, &y_bytes[i * 2], 2);
        y = bf16_value(v);
      }
      const double err = std::fabs(y - ref);
      if (!(err <= tol)) ++bad;
      worst = std::isnan(err) ? 1e300 : std::max(worst, err / tol);
      const double bf16_ref = w16 * wscale[r];
      err2 += (y - bf16_ref) * (y - bf16_ref);
      ref2 += bf16_ref * bf16_ref;
    }
  }
  std::printf("  %s: worst error %.3f of the bound; against BF16 activations relative RMS %.2e\n", label.c_str(),
              worst, std::sqrt(err2 / std::max(ref2, 1e-300)));
  check(bad == 0, label + ": " + std::to_string(bad) + " outputs outside the bound of the FP8 x FP8 fp64 product");
}

// Without the flag, or with it where the route does not run, the output is ignis_fp8_linear's.
void unchanged_case(const char *name, int32_t rows, int32_t cols, int32_t tokens, bool flag,
                    ninfer::DeviceArena &scratch) {
  const std::string label = std::string(name) + " [" + std::to_string(rows) + "," + std::to_string(cols) + "] x " +
                            std::to_string(tokens) + " rows, flag " + (flag ? "on" : "off");
  std::vector<uint8_t> codes;
  std::vector<double> wscale;
  const auto payload = fp8_payload(rows, cols, 0x5EU + static_cast<uint32_t>(rows), codes, wscale);
  const auto x = activations(tokens, cols, 0x23U + static_cast<uint32_t>(tokens));
  const std::size_t bytes = static_cast<std::size_t>(tokens) * rows * 2;
  Device dw(payload.size()), dx(x.size() * 2), dy(bytes), dref(bytes);
  upload(dw, payload);
  upload(dx, x);
  cuda_ok(cudaMemset(dy.p, 0xFF, bytes), "poison");
  cuda_ok(cudaMemset(dref.p, 0xEE, bytes), "poison");
  const fn::Linear linear{dw.p, rows, cols, fn::WeightFormat::Fp8RowScale};
  check(!flag || !fn::takes_fp8_activations(linear, tokens), label + ": the matrix does not take FP8 activations");
  check(fn::fn_linear(linear, dx.p, tokens, dy.p, false, scratch, nullptr, 0, flag) == 0,
        label + ": runs: " + fn::fn_last_error());
  check(ignis_fp8_linear(dw.p, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), dx.p,
                         static_cast<uint32_t>(tokens), dref.p, 0, nullptr) == 0,
        label + ": ignis_fp8_linear runs");
  cuda_ok(cudaDeviceSynchronize(), "sync");
  check(bytes_of(dy, bytes) == bytes_of(dref, bytes), label + ": ignis_fp8_linear's bytes");
}

// The review of #866: a taking shape's `tokens` rows in one flagged call, then cut into calls of
// `cuts` rows (in order, summing to `tokens`): each call writes the one call's bytes for its rows.
void cut_case(const char *name, int32_t rows, int32_t cols, int32_t tokens, const std::vector<int32_t> &cuts,
              bool y_f32, ninfer::DeviceArena &scratch) {
  const std::string label = std::string(name) + " [" + std::to_string(rows) + "," + std::to_string(cols) + "], " +
                            std::to_string(tokens) + " rows cut " + std::to_string(cuts.size()) + " ways, " +
                            (y_f32 ? "fp32" : "BF16") + " out";
  std::vector<uint8_t> codes;
  std::vector<double> wscale;
  const auto payload = fp8_payload(rows, cols, 0xC07U + static_cast<uint32_t>(rows), codes, wscale);
  const auto x = activations(tokens, cols, 0x99U + static_cast<uint32_t>(cols));
  const std::size_t width = y_f32 ? 4 : 2;
  const std::size_t bytes = static_cast<std::size_t>(tokens) * rows * width;
  Device dw(payload.size()), dx(x.size() * 2), dy(bytes), dcut(bytes);
  upload(dw, payload);
  upload(dx, x);
  cuda_ok(cudaMemset(dy.p, 0xFF, bytes), "poison");
  cuda_ok(cudaMemset(dcut.p, 0xEE, bytes), "poison");
  const fn::Linear linear{dw.p, rows, cols, fn::WeightFormat::Fp8RowScale};
  check(fn::fn_linear(linear, dx.p, tokens, dy.p, y_f32, scratch, nullptr, 0, true) == 0,
        label + ": the one call runs: " + fn::fn_last_error());
  int32_t first = 0;
  for (int32_t n : cuts) {
    check(fn::takes_fp8_activations(linear, n), label + ": a call of " + std::to_string(n) + " rows takes FP8 activations");
    const auto *xs = static_cast<const char *>(dx.p) + static_cast<std::size_t>(first) * cols * 2;
    auto *ys = static_cast<char *>(dcut.p) + static_cast<std::size_t>(first) * rows * width;
    check(fn::fn_linear(linear, xs, n, ys, y_f32, scratch, nullptr, 0, true) == 0,
          label + ": the call of " + std::to_string(n) + " rows runs: " + fn::fn_last_error());
    first += n;
  }
  check(first == tokens, label + ": the cuts cover the rows");
  cuda_ok(cudaDeviceSynchronize(), "sync");
  const auto one = bytes_of(dy, bytes), cut = bytes_of(dcut, bytes);
  int32_t differing = 0;
  for (int32_t t = 0; t < tokens; ++t) {
    const std::size_t at = static_cast<std::size_t>(t) * rows * width;
    if (std::memcmp(&one[at], &cut[at], static_cast<std::size_t>(rows) * width) != 0) ++differing;
  }
  check(differing == 0, label + ": " + std::to_string(differing) + " rows differ from the one call's bytes");
}

// A flagged call captured on a stream, replayed, against its eager bytes.
void capture_case(ninfer::DeviceArena &scratch, int32_t rows = 2048, int32_t cols = 4096, int32_t tokens = 700) {
  std::vector<uint8_t> codes;
  std::vector<double> wscale;
  const auto payload = fp8_payload(rows, cols, 0xCA9U, codes, wscale);
  const auto x = activations(tokens, cols, 0x77U);
  const std::size_t bytes = static_cast<std::size_t>(tokens) * rows * 2;
  Device dw(payload.size()), dx(x.size() * 2), dy(bytes);
  upload(dw, payload);
  upload(dx, x);
  // A cudaMemcpy from pageable memory may return before its copy lands, and the calls below run
  // on a non-blocking stream, which does not wait for the legacy one: the operands land first.
  cuda_ok(cudaDeviceSynchronize(), "sync");
  const fn::Linear linear{dw.p, rows, cols, fn::WeightFormat::Fp8RowScale};
  cudaStream_t stream = nullptr;
  cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
  check(fn::fn_linear(linear, dx.p, tokens, dy.p, false, scratch, stream, 0, true) == 0,
        std::string("capture: the eager call runs: ") + fn::fn_last_error());
  cuda_ok(cudaStreamSynchronize(stream), "sync");
  const auto eager = bytes_of(dy, bytes);
  // The poison on the call's stream, before the replay: a cudaMemset runs on the legacy stream, which
  // a non-blocking stream does not wait for, so it could land after the replay's writes (the review
  // of #866: 1 run in 3 failed here).
  cuda_ok(cudaMemsetAsync(dy.p, 0xFF, bytes, stream), "poison");
  cuda_ok(cudaStreamSynchronize(stream), "sync");
  cudaGraph_t graph = nullptr;
  cuda_ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
  const int32_t rc = fn::fn_linear(linear, dx.p, tokens, dy.p, false, scratch, stream, 0, true);
  const cudaError_t end = cudaStreamEndCapture(stream, &graph);
  check(rc == 0 && end == cudaSuccess, std::string("capture: the flagged call captures: ") + fn::fn_last_error() +
                                           " / " + cudaGetErrorString(end));
  if (rc == 0 && end == cudaSuccess) {
    cudaGraphExec_t exec = nullptr;
    cuda_ok(cudaGraphInstantiate(&exec, graph, 0), "cudaGraphInstantiate");
    cuda_ok(cudaGraphLaunch(exec, stream), "cudaGraphLaunch");
    cuda_ok(cudaStreamSynchronize(stream), "sync");
    const auto replayed = bytes_of(dy, bytes);
    std::size_t differing = 0, poison = 0;
    for (std::size_t i = 0; i < bytes; ++i) {
      if (replayed[i] != eager[i]) {
        ++differing;
        if (replayed[i] == 0xFF) ++poison;
      }
    }
    check(differing == 0, "capture: the replayed graph writes the eager call's bytes: " + std::to_string(differing) +
                              " differ, " + std::to_string(poison) + " of them the poison");
    cudaGraphExecDestroy(exec);
  }
  if (graph != nullptr) cudaGraphDestroy(graph);
  cudaStreamDestroy(stream);
}

// GitHub #881: a six-bit matrix with a stage against the FP8 matrix of its rounded codes, flagged
// (FP8 activations) and not, at a chunk's 700 rows; the head's form, with no stage, takes none.
void six_bit_case(ninfer::DeviceArena &scratch) {
  const int32_t rows = 2048, cols = 4096, tokens = 700;
  std::vector<uint8_t> codes;
  std::vector<double> wscale;
  const auto payload = fp8_payload(rows, cols, 0xF6U, codes, wscale);
  const auto x = activations(tokens, cols, 0x881U);
  const std::size_t bytes = static_cast<std::size_t>(tokens) * rows * 2;
  Device form(payload.size()), rounded(payload.size()), stage(payload.size()), dx(x.size() * 2), dy(bytes), dref(bytes);
  upload(form, payload);
  upload(dx, x);
  uint64_t unheld = 0;
  check(ignis_f6_rewrite(form.p, rows, cols, &unheld) == 0 && unheld == 0,
        std::string("six-bit: the matrix takes the form: ") + ignis_f6_linear_last_error());
  check(ignis_f6_to_fp8(form.p, rows, cols, rounded.p, nullptr) == 0,
        std::string("six-bit: the form's codes: ") + ignis_f6_linear_last_error());
  cuda_ok(cudaDeviceSynchronize(), "sync");
  check(bytes_of(rounded, payload.size()) != payload, "six-bit: the rounding moved some code (the comparison has power)");
  fn::Linear six{form.p, rows, cols, fn::WeightFormat::F6RowScale};
  check(!fn::takes_fp8_activations(six, tokens), "six-bit: a matrix with no stage (the head's) keeps BF16 activations");
  six.stage = stage.p;
  check(fn::takes_fp8_activations(six, tokens), "six-bit: a matrix with a stage takes FP8 activations");
  const fn::Linear fp8{rounded.p, rows, cols, fn::WeightFormat::Fp8RowScale};
  for (const bool flag : {true, false}) {
    const std::string label = std::string("six-bit [2048,4096] x 700 rows, flag ") + (flag ? "on" : "off");
    cuda_ok(cudaMemset(dy.p, 0xFF, bytes), "poison");
    cuda_ok(cudaMemset(dref.p, 0xEE, bytes), "poison");
    check(fn::fn_linear(six, dx.p, tokens, dy.p, false, scratch, nullptr, 0, flag) == 0,
          label + ": runs: " + fn::fn_last_error());
    check(fn::fn_linear(fp8, dx.p, tokens, dref.p, false, scratch, nullptr, 0, flag) == 0,
          label + ": the rounded FP8 matrix runs: " + fn::fn_last_error());
    cuda_ok(cudaDeviceSynchronize(), "sync");
    check(bytes_of(dy, bytes) == bytes_of(dref, bytes), label + ": the rounded FP8 matrix's bytes");
  }
}

// The bounded fp64 dot product of one weight row against dequantized activations `a`, k32 step by
// step as the GEMM's mechanics bound has it (product_case): the sum and its error bound.
void bounded_dot(const uint8_t *wr, const std::vector<double> &a, int32_t cols, double &sum, double &bound) {
  const double per_step = 0x1p-25 * 35.0;
  sum = 0.0;
  bound = 0.0;
  for (int32_t k0 = 0; k0 < cols; k0 += 32) {
    double step = 0.0, mag = 0.0;
    for (int32_t c = k0; c < k0 + 32; ++c) {
      const double w = e4m3_value(wr[c]);
      step += a[c] * w;
      mag += std::fabs(a[c] * w);
    }
    bound += per_step * (std::fabs(sum) + bound + mag);
    sum += step;
  }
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

double silu64(double v) { return v / (1.0 + std::exp(-v)); }

// The shared expert's FP8 route at `tokens` rows against fp64.
void shared_case(const SharedFixture &f, int32_t tokens) {
  const std::string label = "shared expert x " + std::to_string(tokens) + " rows";
  const auto x = activations(tokens, kSharedHidden, 0x9410U + static_cast<uint32_t>(tokens));
  Device dx(x.size() * 2), dh(static_cast<std::size_t>(tokens) * kSharedInter * 2),
      ds(static_cast<std::size_t>(tokens) * kSharedHidden * 4),
      ws(fn::shared_fp8_bytes(tokens, kSharedHidden, kSharedInter));
  upload(dx, x);
  cuda_ok(cudaMemset(dh.p, 0xFF, static_cast<std::size_t>(tokens) * kSharedInter * 2), "poison");
  cuda_ok(cudaMemset(ds.p, 0xFF, static_cast<std::size_t>(tokens) * kSharedHidden * 4), "poison");
  check(fn::fn_shared_expert_fp8(f.gate.p, f.up.p, f.down.p, kSharedHidden, kSharedInter, dx.p, tokens, ws.p, dh.p,
                                 static_cast<float *>(ds.p), nullptr) == 0,
        label + ": runs: " + fn::fn_last_error());
  cuda_ok(cudaDeviceSynchronize(), "sync");
  const auto h_bytes = bytes_of(dh, static_cast<std::size_t>(tokens) * kSharedInter * 2);
  const auto s_bytes = bytes_of(ds, static_cast<std::size_t>(tokens) * kSharedHidden * 4);
  int h_bad = 0, s_bad = 0;
  double h_worst = 0.0, s_worst = 0.0;
  std::vector<double> a, a_h;
  for (int32_t t : sample_tokens(tokens)) {
    quantize_row(&x[static_cast<std::size_t>(t) * kSharedHidden], kSharedHidden, a);
    std::vector<uint16_t> h_row(kSharedInter);
    std::memcpy(h_row.data(), &h_bytes[static_cast<std::size_t>(t) * kSharedInter * 2], kSharedInter * 2);
    for (int32_t r = 0; r < kSharedInter; ++r) {
      double gs, ge, us, ue;
      bounded_dot(&f.gate_codes[static_cast<std::size_t>(r) * kSharedHidden], a, kSharedHidden, gs, ge);
      bounded_dot(&f.up_codes[static_cast<std::size_t>(r) * kSharedHidden], a, kSharedHidden, us, ue);
      const double g = gs * f.gate_scale[r], u = us * f.up_scale[r];
      const double g_tol = ge * f.gate_scale[r] + std::fabs(g) * 0x1p-23, u_tol = ue * f.up_scale[r] + std::fabs(u) * 0x1p-23;
      const double h64 = silu64(g) * u;
      const double tol = std::fabs(h64) * 0x1p-8 + 1.1 * g_tol * std::fabs(u) + std::fabs(silu64(g)) * u_tol + 1e-30;
      const double h = bf16_value(h_row[r]);
      const double err = std::fabs(h - h64);
      if (!(err <= tol)) ++h_bad;
      h_worst = std::isnan(err) ? 1e300 : std::max(h_worst, err / tol);
    }
    // The down product of the h the device wrote, quantized as the route quantizes it.
    quantize_row(h_row.data(), kSharedInter, a_h);
    for (int32_t o = 0; o < kSharedHidden; ++o) {
      double sum, bound;
      bounded_dot(&f.down_codes[static_cast<std::size_t>(o) * kSharedInter], a_h, kSharedInter, sum, bound);
      const double ref = sum * f.down_scale[o];
      const double tol = bound * f.down_scale[o] + std::fabs(ref) * 0x1p-23 + 1e-30;
      float v;
      std::memcpy(&v, &s_bytes[(static_cast<std::size_t>(t) * kSharedHidden + o) * 4], 4);
      const double err = std::fabs(static_cast<double>(v) - ref);
      if (!(err <= tol)) ++s_bad;
      s_worst = std::isnan(err) ? 1e300 : std::max(s_worst, err / tol);
    }
  }
  std::printf("  %s: h worst %.3f of its bound, down worst %.3f of its bound\n", label.c_str(), h_worst, s_worst);
  check(h_bad == 0, label + ": " + std::to_string(h_bad) + " h values outside the fp64 SwiGLU's bound");
  check(s_bad == 0, label + ": " + std::to_string(s_bad) + " outputs outside the fp64 down product's bound");
}

// A row's bytes (h and the output) are the same in a call of any rows past the GEMV's.
void shared_cut_case(const SharedFixture &f, int32_t tokens, const std::vector<int32_t> &cuts) {
  const std::string label = "shared expert, " + std::to_string(tokens) + " rows cut " + std::to_string(cuts.size()) + " ways";
  const auto x = activations(tokens, kSharedHidden, 0x9411U);
  const std::size_t h_bytes = static_cast<std::size_t>(tokens) * kSharedInter * 2,
                    s_bytes = static_cast<std::size_t>(tokens) * kSharedHidden * 4;
  Device dx(x.size() * 2), dh(h_bytes), ds(s_bytes), dh_cut(h_bytes), ds_cut(s_bytes),
      ws(fn::shared_fp8_bytes(tokens, kSharedHidden, kSharedInter));
  upload(dx, x);
  cuda_ok(cudaMemset(dh.p, 0xFF, h_bytes), "poison");
  cuda_ok(cudaMemset(ds.p, 0xFF, s_bytes), "poison");
  cuda_ok(cudaMemset(dh_cut.p, 0xEE, h_bytes), "poison");
  cuda_ok(cudaMemset(ds_cut.p, 0xEE, s_bytes), "poison");
  check(fn::fn_shared_expert_fp8(f.gate.p, f.up.p, f.down.p, kSharedHidden, kSharedInter, dx.p, tokens, ws.p, dh.p,
                                 static_cast<float *>(ds.p), nullptr) == 0,
        label + ": the one call runs: " + fn::fn_last_error());
  int32_t first = 0;
  for (int32_t n : cuts) {
    const auto at = static_cast<std::size_t>(first);
    check(fn::fn_shared_expert_fp8(f.gate.p, f.up.p, f.down.p, kSharedHidden, kSharedInter,
                                   static_cast<const char *>(dx.p) + at * kSharedHidden * 2, n, ws.p,
                                   static_cast<char *>(dh_cut.p) + at * kSharedInter * 2,
                                   reinterpret_cast<float *>(static_cast<char *>(ds_cut.p) + at * kSharedHidden * 4),
                                   nullptr) == 0,
          label + ": the call of " + std::to_string(n) + " rows runs: " + fn::fn_last_error());
    first += n;
  }
  check(first == tokens, label + ": the cuts cover the rows");
  cuda_ok(cudaDeviceSynchronize(), "sync");
  check(bytes_of(dh, h_bytes) == bytes_of(dh_cut, h_bytes), label + ": h's bytes are the one call's");
  check(bytes_of(ds, s_bytes) == bytes_of(ds_cut, s_bytes), label + ": the output's bytes are the one call's");
}

// GitHub #941, the six-bit option: a chunk's shared expert stages the three matrices back to E4M3 codes
// in one region (program.cu's shared_expert_f6: each payload at a multiple of 256 bytes) and runs the
// FP8 route on them; against the FP8 route on the three matrices' rounded codes staged one by one,
// the same bytes.
void shared_six_bit_case() {
  const int32_t tokens = 700;
  std::vector<uint8_t> gc, uc, dc;
  std::vector<double> gs, us, ds;
  const auto g = fp8_payload(kSharedInter, kSharedHidden, 0x9461U, gc, gs);
  const auto u = fp8_payload(kSharedInter, kSharedHidden, 0x9462U, uc, us);
  const auto d = fp8_payload(kSharedHidden, kSharedInter, 0x9463U, dc, ds);
  Device fg(g.size()), fu(u.size()), fd(d.size());
  upload(fg, g);
  upload(fu, u);
  upload(fd, d);
  uint64_t unheld = 0;
  check(ignis_f6_rewrite(fg.p, kSharedInter, kSharedHidden, &unheld) == 0 && unheld == 0 &&
            ignis_f6_rewrite(fu.p, kSharedInter, kSharedHidden, &unheld) == 0 && unheld == 0 &&
            ignis_f6_rewrite(fd.p, kSharedHidden, kSharedInter, &unheld) == 0 && unheld == 0,
        std::string("six-bit shared expert: the matrices take the form: ") + ignis_f6_linear_last_error());
  const std::size_t gate_bytes = (ignis_fp8_payload_bytes(kSharedInter, kSharedHidden) + 255) / 256 * 256;
  const std::size_t down_bytes = (ignis_fp8_payload_bytes(kSharedHidden, kSharedInter) + 255) / 256 * 256;
  Device stage(2 * gate_bytes + down_bytes), rg(gate_bytes), ru(gate_bytes), rd(down_bytes);
  auto *base = static_cast<uint8_t *>(stage.p);
  check(ignis_f6_to_fp8(fg.p, kSharedInter, kSharedHidden, base, nullptr) == 0 &&
            ignis_f6_to_fp8(fu.p, kSharedInter, kSharedHidden, base + gate_bytes, nullptr) == 0 &&
            ignis_f6_to_fp8(fd.p, kSharedHidden, kSharedInter, base + 2 * gate_bytes, nullptr) == 0 &&
            ignis_f6_to_fp8(fg.p, kSharedInter, kSharedHidden, rg.p, nullptr) == 0 &&
            ignis_f6_to_fp8(fu.p, kSharedInter, kSharedHidden, ru.p, nullptr) == 0 &&
            ignis_f6_to_fp8(fd.p, kSharedHidden, kSharedInter, rd.p, nullptr) == 0,
        std::string("six-bit shared expert: the staging: ") + ignis_f6_linear_last_error());
  const auto x = activations(tokens, kSharedHidden, 0x9464U);
  const std::size_t s_bytes = static_cast<std::size_t>(tokens) * kSharedHidden * 4,
                    h_bytes = static_cast<std::size_t>(tokens) * kSharedInter * 2;
  Device dx(x.size() * 2), dh(h_bytes), ds_staged(s_bytes), dh2(h_bytes), ds_rounded(s_bytes),
      ws(fn::shared_fp8_bytes(tokens, kSharedHidden, kSharedInter));
  upload(dx, x);
  check(fn::fn_shared_expert_fp8(base, base + gate_bytes, base + 2 * gate_bytes, kSharedHidden, kSharedInter, dx.p, tokens,
                                 ws.p, dh.p, static_cast<float *>(ds_staged.p), nullptr) == 0,
        std::string("six-bit shared expert: the staged codes run: ") + fn::fn_last_error());
  check(fn::fn_shared_expert_fp8(rg.p, ru.p, rd.p, kSharedHidden, kSharedInter, dx.p, tokens, ws.p, dh2.p,
                                 static_cast<float *>(ds_rounded.p), nullptr) == 0,
        std::string("six-bit shared expert: the rounded codes run: ") + fn::fn_last_error());
  cuda_ok(cudaDeviceSynchronize(), "sync");
  check(bytes_of(dh, h_bytes) == bytes_of(dh2, h_bytes) && bytes_of(ds_staged, s_bytes) == bytes_of(ds_rounded, s_bytes),
        "six-bit shared expert: the staged region's bytes are the rounded matrices'");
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

// x for the bit comparisons: activations with an all-zero row (1) and a row below the quantization's
// smallest amax (2), both of which quantize to zero codes at scale 1 (ignis_image_gemm.h).
std::vector<uint16_t> shared_bits_x(int32_t tokens, uint32_t seed) {
  auto x = activations(tokens, kSharedHidden, seed);
  const uint16_t tiny = bf16_bits(std::ldexp(1.0F, -125));
  for (int32_t c = 0; c < kSharedHidden; ++c) {
    if (tokens > 1) x[static_cast<std::size_t>(kSharedHidden) + c] = 0;
    if (tokens > 2) x[2 * static_cast<std::size_t>(kSharedHidden) + c] = static_cast<uint16_t>(tiny | ((c & 1) << 15));
  }
  return x;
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

// GitHub #941: the route at `tokens` rows (on the tiles the device picks), and each of its products
// on every tile, write the oracle's bytes: h and the output, every output poisoned first.
void shared_bits_case(const SharedFixture &f, int32_t tokens) {
  const std::string label = "shared expert bits x " + std::to_string(tokens) + " rows";
  const auto t = static_cast<uint32_t>(tokens);
  const auto x = shared_bits_x(tokens, 0x9415U + static_cast<uint32_t>(tokens));
  const std::size_t h_bytes = static_cast<std::size_t>(tokens) * kSharedInter * 2,
                    s_bytes = static_cast<std::size_t>(tokens) * kSharedHidden * 4;
  Device dx(x.size() * 2), oh(h_bytes), os(s_bytes), dh(h_bytes), ds(s_bytes),
      ws(fn::shared_fp8_bytes(tokens, kSharedHidden, kSharedInter));
  OracleWorkspace ow(tokens);
  upload(dx, x);
  cuda_ok(cudaMemset(oh.p, 0xEE, h_bytes), "poison");
  cuda_ok(cudaMemset(os.p, 0xEE, s_bytes), "poison");
  check(oracle_shared(f, dx.p, tokens, ow, oh.p, static_cast<float *>(os.p), nullptr) == 0,
        label + ": the oracle runs: " + ignis_image_gemm_last_error());
  cuda_ok(cudaDeviceSynchronize(), "sync");
  const auto want_h = bytes_of(oh, h_bytes), want_s = bytes_of(os, s_bytes);
  // The row quantizer against the oracle's codes and scales of x and of h.
  const std::size_t x_codes = static_cast<std::size_t>(tokens) * kSharedHidden,
                    h_codes = static_cast<std::size_t>(tokens) * kSharedInter, scale_bytes = static_cast<std::size_t>(tokens) * 4;
  Device qc(x_codes), qs(scale_bytes);
  cuda_ok(cudaMemset(qc.p, 0xFF, x_codes), "poison");
  cuda_ok(cudaMemset(qs.p, 0xFF, scale_bytes), "poison");
  check(fn::fn_quantize_rows(dx.p, t, kSharedHidden, qc.p, static_cast<float *>(qs.p), nullptr) == 0,
        label + ": the row quantizer runs on x: " + fn::fn_last_error());
  cuda_ok(cudaDeviceSynchronize(), "sync");
  const bool same_xq = bytes_of(qc, x_codes) == bytes_of(ow.x_codes, x_codes) && bytes_of(qs, scale_bytes) == bytes_of(ow.x_scales, scale_bytes);
  check(same_xq, label + ": the row quantizer's x codes and scales are the oracle's bytes");
  cuda_ok(cudaMemset(qc.p, 0xFF, h_codes), "poison");
  cuda_ok(cudaMemset(qs.p, 0xFF, scale_bytes), "poison");
  check(fn::fn_quantize_rows(oh.p, t, kSharedInter, qc.p, static_cast<float *>(qs.p), nullptr) == 0,
        label + ": the row quantizer runs on h: " + fn::fn_last_error());
  cuda_ok(cudaDeviceSynchronize(), "sync");
  const bool same_hq = bytes_of(qc, h_codes) == bytes_of(ow.h_codes, h_codes) && bytes_of(qs, scale_bytes) == bytes_of(ow.h_scales, scale_bytes);
  check(same_hq, label + ": the row quantizer's h codes and scales are the oracle's bytes");
  const auto poison = [&] {
    cuda_ok(cudaMemset(dh.p, 0xFF, h_bytes), "poison");
    cuda_ok(cudaMemset(ds.p, 0xFF, s_bytes), "poison");
  };
  poison();
  // The route on a stream of its own, its launches after the first programmatic dependents of the
  // one before, its workspace (x's and h's codes and scales) poisoned: a product that read its
  // input before its producer's writes would read the poison.
  cuda_ok(cudaMemset(ws.p, 0xFF, fn::shared_fp8_bytes(tokens, kSharedHidden, kSharedInter)), "poison");
  cuda_ok(cudaDeviceSynchronize(), "sync");
  cudaStream_t stream = nullptr;
  cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
  check(fn::fn_shared_expert_fp8(f.gate.p, f.up.p, f.down.p, kSharedHidden, kSharedInter, dx.p, tokens, ws.p, dh.p,
                                 static_cast<float *>(ds.p), stream) == 0,
        label + ": the route runs: " + fn::fn_last_error());
  cuda_ok(cudaStreamSynchronize(stream), "sync");
  check(bytes_of(dh, h_bytes) == want_h, label + ": the route's h is the oracle's bytes");
  check(bytes_of(ds, s_bytes) == want_s, label + ": the route's output is the oracle's bytes");
  int differing = (same_xq ? 0 : 1) + (same_hq ? 0 : 1);
  {
    // GitHub #960: x's codes and scales already in the workspace (written by x's producer: here the
    // oracle's, copied to shared_fp8_x's place), x poisoned: the route reads them and not x.
    poison();
    cuda_ok(cudaMemset(ws.p, 0xFF, fn::shared_fp8_bytes(tokens, kSharedHidden, kSharedInter)), "poison");
    const fn::Fp8Activations xa = fn::shared_fp8_x(ws.p, tokens, kSharedHidden);
    cuda_ok(cudaMemcpy(xa.codes, ow.x_codes.p, x_codes, cudaMemcpyDeviceToDevice), "x codes");
    cuda_ok(cudaMemcpy(xa.scales, ow.x_scales.p, scale_bytes, cudaMemcpyDeviceToDevice), "x scales");
    Device poisoned(x.size() * 2);
    cuda_ok(cudaMemset(poisoned.p, 0xFF, x.size() * 2), "poison");
    cuda_ok(cudaDeviceSynchronize(), "sync");
    check(xa.cols == kSharedHidden, label + ": shared_fp8_x names hidden columns");
    check(fn::fn_shared_expert_fp8(f.gate.p, f.up.p, f.down.p, kSharedHidden, kSharedInter, poisoned.p, tokens, ws.p, dh.p,
                                   static_cast<float *>(ds.p), stream, true) == 0,
          label + ": the route on x's codes runs: " + fn::fn_last_error());
    cuda_ok(cudaStreamSynchronize(stream), "sync");
    const bool same = bytes_of(dh, h_bytes) == want_h && bytes_of(ds, s_bytes) == want_s;
    check(same, label + ": the route on x's codes in its workspace (x_quantized) writes the oracle's bytes");
    differing += same ? 0 : 1;
  }
  // Its steps from the public calls as dependent launches, a workspace of their own poisoned first.
  for (uint32_t dependent : {1u}) {
    poison();
    OracleWorkspace steps(tokens);
    cuda_ok(cudaMemset(steps.x_codes.p, 0xFF, x_codes), "poison");
    cuda_ok(cudaMemset(steps.x_scales.p, 0xFF, scale_bytes), "poison");
    cuda_ok(cudaMemset(steps.h_codes.p, 0xFF, h_codes), "poison");
    cuda_ok(cudaMemset(steps.h_scales.p, 0xFF, scale_bytes), "poison");
    cuda_ok(cudaDeviceSynchronize(), "sync");
    check(route_steps(f, dx.p, tokens, steps, dh.p, static_cast<float *>(ds.p), false, true, IGNIS_IMAGE_TILE_PICK,
                      IGNIS_IMAGE_TILE_PICK, dependent, stream) == 0,
          label + ": the steps run as dependents (" + std::to_string(dependent) + "): " + ignis_image_gemm_last_error());
    cuda_ok(cudaStreamSynchronize(stream), "sync");
    const bool same = bytes_of(dh, h_bytes) == want_h && bytes_of(ds, s_bytes) == want_s;
    check(same, label + ": the steps as dependents (" + std::to_string(dependent) + ") write the oracle's bytes");
    differing += same ? 0 : 1;
  }
  cudaStreamDestroy(stream);
  for (uint32_t tile = 0; tile < IGNIS_IMAGE_TILE_COUNT; ++tile) {
    poison();
    if (persistent_tile(tile)) {
      // GitHub #957, round 2: refused, naming the SwiGLU; h is the oracle's from the tile before.
      const int32_t rc = ignis_image_gemm_w8a8_swiglu(f.gate.p, f.up.p, kSharedInter, kSharedHidden, ow.x_codes.p,
                                                      static_cast<const float *>(ow.x_scales.p), t, dh.p, tile, 0, nullptr);
      const std::string error = ignis_image_gemm_last_error();
      check(rc != 0 && error.find("SwiGLU") != std::string::npos,
            label + ": gate and up on tile " + tile_name(tile) + " are refused, naming the SwiGLU: " + error);
    } else {
    check(ignis_image_gemm_w8a8_swiglu(f.gate.p, f.up.p, kSharedInter, kSharedHidden, ow.x_codes.p,
                                       static_cast<const float *>(ow.x_scales.p), t, dh.p, tile, 0, nullptr) == 0,
          label + ": gate and up on tile " + tile_name(tile) + " runs: " + ignis_image_gemm_last_error());
    }
    check(ignis_image_gemm_w8a8_tiled(f.down.p, kSharedHidden, kSharedInter, ow.h_codes.p,
                                      static_cast<const float *>(ow.h_scales.p), t, static_cast<float *>(ds.p), tile,
                                      0, nullptr) == 0,
          label + ": down on tile " + tile_name(tile) + " runs: " + ignis_image_gemm_last_error());
    cuda_ok(cudaDeviceSynchronize(), "sync");
    const bool same_h = persistent_tile(tile) || bytes_of(dh, h_bytes) == want_h,
               same_s = bytes_of(ds, s_bytes) == want_s;
    check(same_h, label + ": gate and up on tile " + tile_name(tile) + ": h is the oracle's bytes");
    check(same_s, label + ": down on tile " + tile_name(tile) + ": the output is the oracle's bytes");
    differing += (same_h ? 0 : 1) + (same_s ? 0 : 1);
  }
  const uint32_t sms = device_sms();
  std::printf("  %s: the route (tiles %s, %s on %u SMs), both quantizers and every tile's products the oracle's bytes: %s\n",
              label.c_str(), tile_name(ignis_image_gemm_pick_tile(sms, t, 2 * kSharedInter)),
              tile_name(ignis_image_gemm_pick_tile(sms, t, kSharedHidden)), sms, differing == 0 ? "yes" : "NO");
}

// GitHub #941: the tile rule, worked by hand from its words (the largest tile no taller than twice
// the tokens whose grid gives at least 0.6 CTA an SM, else the smallest: 128 x 128, 64 x 64, 32 x 64;
// where 128 x 128's grid is no more CTAs than SMs, 128-byte stages, on 128 x 112 where its grid is no
// more CTAs than SMs either) at the shared expert's products: gate and up 2 x 512 output rows, down
// 2,048.
void shared_pick_case() {
  const struct {
    uint32_t sms, tokens, rows, tile;
  } cases[] = {
      {170, 2048, 1024, IGNIS_IMAGE_TILE_128X112_K128},  // 16 x 8 = 128 tiles >= 102, <= 170; 16 x 10 = 160
      {170, 4096, 1024, IGNIS_IMAGE_TILE_128X128},       // 256 > 170
      {170, 8192, 1024, IGNIS_IMAGE_TILE_128X128},       // 512
      {170, 1024, 1024, IGNIS_IMAGE_TILE_64X64},         // 64, then 256
      {170, 512, 1024, IGNIS_IMAGE_TILE_64X64},          // 32, then 128
      {170, 128, 1024, IGNIS_IMAGE_TILE_32X64},          // 8, 32: none fills, the smallest
      {170, 9, 1024, IGNIS_IMAGE_TILE_32X64},            // both others taller than 18 tokens
      {170, 2048, 2048, IGNIS_IMAGE_TILE_128X128},       // 256 > 170
      {170, 1272, 2048, IGNIS_IMAGE_TILE_128X128_K128},  // 10 x 16 = 160; 10 x 19 = 190 > 170
      {170, 1024, 2048, IGNIS_IMAGE_TILE_128X112_K128},  // 8 x 16 = 128; 8 x 19 = 152
      {170, 512, 2048, IGNIS_IMAGE_TILE_64X64},          // 64, then 256
      {170, 128, 2048, IGNIS_IMAGE_TILE_32X64},          // 16, 64
      {36, 2048, 1024, IGNIS_IMAGE_TILE_128X128},        // 128 >= 21.6, > 36
      {36, 512, 1024, IGNIS_IMAGE_TILE_128X128_K128},    // 32 <= 36; 4 x 10 = 40 > 36
      {36, 256, 1024, IGNIS_IMAGE_TILE_64X64},           // 16, then 64
      {36, 128, 1024, IGNIS_IMAGE_TILE_64X64},           // 8, then 32
      {36, 128, 2048, IGNIS_IMAGE_TILE_64X64},           // 16, then 64
      {36, 2048, 2048, IGNIS_IMAGE_TILE_128X128},        // 256
  };
  for (const auto &c : cases) {
    const uint32_t got = ignis_image_gemm_pick_tile(c.sms, c.tokens, c.rows);
    check(got == c.tile, "the tile rule on " + std::to_string(c.sms) + " SMs at " + std::to_string(c.tokens) + " x " +
                             std::to_string(c.rows) + ": " + tile_name(c.tile) + ", got " + tile_name(got));
  }
}

// The route's selection: the load option's codes by compute capability, and the shared expert's calls.
void shared_selection_case() {
  using E = int;
  const struct {
    uint32_t code;
    E major;
    bool fp8;
  } routes[] = {{IGNIS_PREFILL_DENSE_ACTIVATIONS_BF16, 12, false}, {IGNIS_PREFILL_DENSE_ACTIVATIONS_FP8, 12, true},
                {IGNIS_PREFILL_DENSE_ACTIVATIONS_FP8, 8, true},    {IGNIS_PREFILL_DENSE_ACTIVATIONS_AUTO, 12, true},
                {IGNIS_PREFILL_DENSE_ACTIVATIONS_AUTO, 9, false},  {IGNIS_PREFILL_DENSE_ACTIVATIONS_AUTO, 8, false},
                {IGNIS_PREFILL_DENSE_ACTIVATIONS_INT8, 12, false}, {IGNIS_PREFILL_DENSE_ACTIVATIONS_INT8, 8, false}};
  for (const auto &r : routes) {
    check(fn::prompt_route_is_fp8(r.code, r.major) == r.fp8,
          "route code " + std::to_string(r.code) + " on compute capability " + std::to_string(r.major) + (r.fp8 ? " runs FP8" : " keeps BF16"));
  }
  check(fn::shared_expert_takes_fp8(true, true, 2048) && fn::shared_expert_takes_fp8(true, true, 9),
        "the shared expert takes FP8 activations past the GEMV's rows");
  check(!fn::shared_expert_takes_fp8(true, true, IGNIS_FP8_GEMV_MAX_TOKENS) && !fn::shared_expert_takes_fp8(true, true, 1),
        "the shared expert keeps BF16 activations on the GEMV's 8 rows or fewer");
  check(!fn::shared_expert_takes_fp8(false, true, 2048), "a call that is not a prompt chunk's keeps BF16");
  check(!fn::shared_expert_takes_fp8(true, false, 2048), "the measurement switch holds the shared expert at BF16");
}

// The time of one call of `run` (one layer's), 20 calls captured into one graph so that the host's
// launch cost (which a chunk's call hides behind the GPU's work) is not what is timed.
template <class F> double graph_ms(cudaStream_t stream, cudaEvent_t t0, cudaEvent_t t1, F run) {
  constexpr int kCalls = 20, kLaunches = 10;
  cudaGraph_t graph = nullptr;
  cuda_ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
  int32_t rc = 0;
  for (int i = 0; i < kCalls; ++i) rc |= run();
  cuda_ok(cudaStreamEndCapture(stream, &graph), "end capture");
  check(rc == 0, "timing: the arm captures");
  cudaGraphExec_t exec = nullptr;
  cuda_ok(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
  for (int i = 0; i < 3; ++i) cuda_ok(cudaGraphLaunch(exec, stream), "warm-up");
  cuda_ok(cudaStreamSynchronize(stream), "sync");
  cuda_ok(cudaEventRecord(t0, stream), "event");
  for (int i = 0; i < kLaunches; ++i) cuda_ok(cudaGraphLaunch(exec, stream), "launch");
  cuda_ok(cudaEventRecord(t1, stream), "event");
  cuda_ok(cudaEventSynchronize(t1), "sync");
  float elapsed = 0;
  cuda_ok(cudaEventElapsedTime(&elapsed, t0, t1), "elapsed");
  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
  return elapsed / (kCalls * kLaunches);
}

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

// Round 1's tile: the rule's pick with round 2's 128-byte stages folded back to 128 x 128.
uint32_t round1_tile(uint32_t picked) {
  return picked == IGNIS_IMAGE_TILE_128X128_K128 || picked == IGNIS_IMAGE_TILE_128X112_K128 ? IGNIS_IMAGE_TILE_128X128
                                                                                               : picked;
}

// IGNIS_SHARED_FP8_TIMING=1: per call (one layer's), in ms: the BF16 shared expert, the oracle and
// the route; each quantizer and each product on every tile alone (an ordinary launch); and the four
// steps composed on the picked or round 1's tiles, as dependent launches or not.
void shared_timing(const SharedFixture &f) {
  const ignis_moe_geometry moe = IGNIS_MOE_QWEN4_35B_A3B;
  cudaEvent_t t0, t1;
  cuda_ok(cudaEventCreate(&t0), "event");
  cuda_ok(cudaEventCreate(&t1), "event");
  const uint32_t sms = device_sms();
  std::printf("shared expert, one layer's call (ms) on %u SMs\n", sms);
  for (int32_t tokens : {16, 128, 512, 1024, 2048, 4096, 8192}) {
    const auto t = static_cast<uint32_t>(tokens);
    const auto x = activations(tokens, kSharedHidden, 0x9412U);
    Device dx(x.size() * 2), dh(static_cast<std::size_t>(tokens) * kSharedInter * 2),
        ds(static_cast<std::size_t>(tokens) * kSharedHidden * 4), ws(fn::shared_fp8_bytes(tokens, kSharedHidden, kSharedInter));
    OracleWorkspace ow(tokens);
    upload(dx, x);
    cudaStream_t stream = nullptr;
    cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
    auto *shared = static_cast<float *>(ds.p);
    auto *xs = static_cast<float *>(ow.x_scales.p);
    auto *hs = static_cast<float *>(ow.h_scales.p);
    check(oracle_shared(f, dx.p, tokens, ow, dh.p, shared, stream) == 0, "timing: the oracle runs");
    cuda_ok(cudaStreamSynchronize(stream), "sync");
    const double bf16 = graph_ms(stream, t0, t1, [&] {
      return ignis_moe_shared_expert(&moe, f.gate.p, f.up.p, f.down.p, dx.p, t, dh.p, shared, stream);
    });
    const double oracle = graph_ms(stream, t0, t1, [&] { return oracle_shared(f, dx.p, tokens, ow, dh.p, shared, stream); });
    const double route = graph_ms(stream, t0, t1, [&] {
      return fn::fn_shared_expert_fp8(f.gate.p, f.up.p, f.down.p, kSharedHidden, kSharedInter, dx.p, tokens, ws.p, dh.p,
                                      shared, stream);
    });
    const uint32_t pick_gu = ignis_image_gemm_pick_tile(sms, t, 2 * kSharedInter);
    const uint32_t pick_down = ignis_image_gemm_pick_tile(sms, t, kSharedHidden);
    std::printf("  TIMING %5d  bf16 %.4f  oracle %.4f  route %.4f  (x40 layers: %.3f %.3f %.3f)  tiles %s %s\n", tokens,
                bf16, oracle, route, bf16 * 40, oracle * 40, route * 40, tile_name(pick_gu), tile_name(pick_down));
    const double xq = graph_ms(stream, t0, t1, [&] {
      return ignis_image_quantize_tokens(dx.p, t, kSharedHidden, ow.x_codes.p, xs, stream);
    });
    const double xr = graph_ms(stream, t0, t1, [&] { return fn::fn_quantize_rows(dx.p, t, kSharedHidden, ow.x_codes.p, xs, stream); });
    const double hq = graph_ms(stream, t0, t1, [&] {
      return ignis_image_quantize_tokens(dh.p, t, kSharedInter, ow.h_codes.p, hs, stream);
    });
    const double hr = graph_ms(stream, t0, t1, [&] { return fn::fn_quantize_rows(dh.p, t, kSharedInter, ow.h_codes.p, hs, stream); });
    std::printf("  QUANT %5d  x: tokens %.4f rows %.4f  h: tokens %.4f rows %.4f\n", tokens, xq, xr, hq, hr);
    std::printf("  TILES %5d  gate+up swiglu / down:", tokens);
    for (uint32_t tile = 0; tile < IGNIS_IMAGE_TILE_COUNT; ++tile) {
      const double gu = persistent_tile(tile) ? 0.0 : graph_ms(stream, t0, t1, [&] {
        return ignis_image_gemm_w8a8_swiglu(f.gate.p, f.up.p, kSharedInter, kSharedHidden, ow.x_codes.p, xs, t, dh.p,
                                            tile, 0, stream);
      });
      const double down = graph_ms(stream, t0, t1, [&] {
        return ignis_image_gemm_w8a8_tiled(f.down.p, kSharedHidden, kSharedInter, ow.h_codes.p, hs, t, shared, tile, 0,
                                           stream);
      });
      std::printf("  %s %.4f / %.4f", tile_name(tile), gu, down);
    }
    std::printf("\n");
    const uint32_t r1_gu = round1_tile(pick_gu), r1_down = round1_tile(pick_down);
    const struct {
      const char *name;
      bool rows_x;
      uint32_t gu, down;
      uint32_t dependent;
    } arms[] = {{"picked dep", false, IGNIS_IMAGE_TILE_PICK, IGNIS_IMAGE_TILE_PICK, 1},
                {"picked plain", false, IGNIS_IMAGE_TILE_PICK, IGNIS_IMAGE_TILE_PICK, 0},
                {"round1 dep", false, r1_gu, r1_down, 1},
                {"round1 plain", false, r1_gu, r1_down, 0},
                {"picked dep x-rows", true, IGNIS_IMAGE_TILE_PICK, IGNIS_IMAGE_TILE_PICK, 1}};
    std::printf("  STEPS %5d", tokens);
    for (const auto &a : arms) {
      const double ms = graph_ms(stream, t0, t1, [&] {
        return route_steps(f, dx.p, tokens, ow, dh.p, shared, a.rows_x, true, a.gu, a.down, a.dependent, stream);
      });
      std::printf("  [%s] %.4f", a.name, ms);
    }
    std::printf("\n");
    cudaStreamDestroy(stream);
  }
  cudaEventDestroy(t0);
  cudaEventDestroy(t1);
}

// IGNIS_SHARED_FP8_TIMING=pdl: the route and its steps on the picked tiles as ordinary launches (0)
// or as dependents (1), interleaved, five times at 512, 2,048 and 8,192 rows: every repeat, then the
// median of each.
void shared_pdl_timing(const SharedFixture &f) {
  cudaEvent_t t0, t1;
  cuda_ok(cudaEventCreate(&t0), "event");
  cuda_ok(cudaEventCreate(&t1), "event");
  std::printf("shared expert, one layer's call (ms), dependent launches, %u SMs\n", device_sms());
  for (int32_t tokens : {512, 2048, 8192}) {
    const auto x = activations(tokens, kSharedHidden, 0x9412U);
    Device dx(x.size() * 2), dh(static_cast<std::size_t>(tokens) * kSharedInter * 2),
        ds(static_cast<std::size_t>(tokens) * kSharedHidden * 4), ws(fn::shared_fp8_bytes(tokens, kSharedHidden, kSharedInter));
    OracleWorkspace ow(tokens);
    upload(dx, x);
    cudaStream_t stream = nullptr;
    cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
    auto *shared = static_cast<float *>(ds.p);
    constexpr int kArms = 3, kReps = 5;
    const char *names[kArms] = {"route", "plain", "dep"};
    double ms[kArms][kReps];
    for (int r = 0; r < kReps; ++r) {
      ms[0][r] = graph_ms(stream, t0, t1, [&] {
        return fn::fn_shared_expert_fp8(f.gate.p, f.up.p, f.down.p, kSharedHidden, kSharedInter, dx.p, tokens, ws.p,
                                        dh.p, shared, stream);
      });
      for (uint32_t d = 0; d < 2; ++d) {
        ms[1 + d][r] = graph_ms(stream, t0, t1, [&] {
          return route_steps(f, dx.p, tokens, ow, dh.p, shared, false, true, IGNIS_IMAGE_TILE_PICK, IGNIS_IMAGE_TILE_PICK,
                             d, stream);
        });
      }
    }
    for (int a = 0; a < kArms; ++a) {
      std::vector<double> v(ms[a], ms[a] + kReps);
      std::sort(v.begin(), v.end());
      std::printf("  PDL %5d %-9s median %.4f  reps", tokens, names[a], v[kReps / 2]);
      for (int r = 0; r < kReps; ++r) std::printf(" %.4f", ms[a][r]);
      std::printf("\n");
    }
    cudaStreamDestroy(stream);
  }
  cudaEventDestroy(t0);
  cudaEventDestroy(t1);
}

// GitHub #941: IGNIS_IMAGE_TILE_PICK where the device's rule gives a 128-byte-stage tile (a 2,048-token
// call of 1,024 output rows on 170 SMs) and `cols` is not a multiple of 128 (192): 128 x 128's bytes;
// the 128-byte-stage tiles named refuse it.
void shared_cols_case() {
  constexpr int32_t kRows = 1024, kCols = 192, kTokens = 2048;
  std::vector<uint8_t> wc;
  std::vector<double> wsc;
  const auto payload = fp8_payload(kRows, kCols, 0x941CU, wc, wsc);
  std::vector<uint8_t> codes(static_cast<std::size_t>(kTokens) * kCols);
  uint32_t seed = 0x9419U;
  for (auto &c : codes) {
    c = static_cast<uint8_t>(lcg(seed) >> 24);
    if ((c & 0x7F) == 0x7F) c = static_cast<uint8_t>(c - 1);
  }
  const std::vector<float> scales(kTokens, 0.01F);
  const std::size_t y_bytes = static_cast<std::size_t>(kTokens) * kRows * 4;
  Device dw(payload.size()), dc(codes.size()), dsc(scales.size() * 4), y_pick(y_bytes), y_named(y_bytes);
  upload(dw, payload);
  upload(dc, codes);
  upload(dsc, scales);
  cuda_ok(cudaMemset(y_pick.p, 0xFF, y_bytes), "poison");
  cuda_ok(cudaMemset(y_named.p, 0xEE, y_bytes), "poison");
  const auto t = static_cast<uint32_t>(kTokens);
  check(ignis_image_gemm_w8a8_tiled(dw.p, kRows, kCols, dc.p, static_cast<const float *>(dsc.p), t,
                                    static_cast<float *>(y_pick.p), IGNIS_IMAGE_TILE_PICK, 0, nullptr) == 0,
        std::string("192 columns: the picked tile runs: ") + ignis_image_gemm_last_error());
  check(ignis_image_gemm_w8a8_tiled(dw.p, kRows, kCols, dc.p, static_cast<const float *>(dsc.p), t,
                                    static_cast<float *>(y_named.p), IGNIS_IMAGE_TILE_128X128, 0, nullptr) == 0,
        std::string("192 columns: 128 x 128 runs: ") + ignis_image_gemm_last_error());
  cuda_ok(cudaDeviceSynchronize(), "sync");
  check(bytes_of(y_pick, y_bytes) == bytes_of(y_named, y_bytes), "192 columns: the picked tile writes 128 x 128's bytes");
  for (uint32_t tile : {IGNIS_IMAGE_TILE_128X128_K128, IGNIS_IMAGE_TILE_128X112_K128}) {
    const int32_t rc = ignis_image_gemm_w8a8_tiled(dw.p, kRows, kCols, dc.p, static_cast<const float *>(dsc.p), t,
                                                   static_cast<float *>(y_named.p), tile, 0, nullptr);
    const std::string error = ignis_image_gemm_last_error();
    check(rc != 0 && error.find("multiple of the configuration's 128") != std::string::npos,
          std::string("192 columns: tile ") + tile_name(tile) + " named is refused, naming 128: " + error);
  }
}

// IGNIS_SHARED_FP8_PROFILE=1: at 2,048 and 8,192 rows, each candidate kernel once, ordinary launches:
// x and h by either quantizer, then each product on every tile but the two smallest.
void shared_profile(const SharedFixture &f) {
  for (int32_t tokens : {2048, 8192}) {
    const auto t = static_cast<uint32_t>(tokens);
    const auto x = activations(tokens, kSharedHidden, 0x9412U);
    Device dx(x.size() * 2), dh(static_cast<std::size_t>(tokens) * kSharedInter * 2),
        ds(static_cast<std::size_t>(tokens) * kSharedHidden * 4);
    OracleWorkspace ow(tokens);
    upload(dx, x);
    auto *xs = static_cast<float *>(ow.x_scales.p);
    auto *hs = static_cast<float *>(ow.h_scales.p);
    auto *shared = static_cast<float *>(ds.p);
    int32_t rc = ignis_image_quantize_tokens(dx.p, t, kSharedHidden, ow.x_codes.p, xs, nullptr);
    rc |= fn::fn_quantize_rows(dx.p, t, kSharedHidden, ow.x_codes.p, xs, nullptr);
    for (uint32_t tile = 0; tile < IGNIS_IMAGE_TILE_COUNT; ++tile) {
      if (tile == IGNIS_IMAGE_TILE_64X64 || tile == IGNIS_IMAGE_TILE_32X64 || persistent_tile(tile)) continue;
      rc |= ignis_image_gemm_w8a8_swiglu(f.gate.p, f.up.p, kSharedInter, kSharedHidden, ow.x_codes.p, xs, t, dh.p, tile,
                                         0, nullptr);
    }
    rc |= ignis_image_quantize_tokens(dh.p, t, kSharedInter, ow.h_codes.p, hs, nullptr);
    rc |= fn::fn_quantize_rows(dh.p, t, kSharedInter, ow.h_codes.p, hs, nullptr);
    for (uint32_t tile = 0; tile < IGNIS_IMAGE_TILE_COUNT; ++tile) {
      if (tile == IGNIS_IMAGE_TILE_64X64 || tile == IGNIS_IMAGE_TILE_32X64) continue;
      rc |= ignis_image_gemm_w8a8_tiled(f.down.p, kSharedHidden, kSharedInter, ow.h_codes.p, hs, t, shared, tile, 0,
                                        nullptr);
    }
    check(rc == 0, "profile: every kernel runs");
    cuda_ok(cudaDeviceSynchronize(), "sync");
  }
}

// GitHub #957 (spec #954): the five dense products' shapes, each with the calls that run it in a
// chunk: the GDN's qkv (and the attention's q), z, and out (and the attention's o).
struct DenseShape {
  const char *name;
  int32_t rows, cols;
};
constexpr DenseShape kDenseShapes[] = {{"GDN qkv / QSA q", 8192, 2048}, {"GDN z", 4096, 2048}, {"GDN out / QSA o", 2048, 4096}};

// x for the bit comparisons at `cols`: activations with an all-zero row (1) and a row below the
// quantization's smallest amax (2), both of which quantize to zero codes at scale 1.
std::vector<uint16_t> dense_bits_x(int32_t tokens, int32_t cols, uint32_t seed) {
  auto x = activations(tokens, cols, seed);
  const uint16_t tiny = bf16_bits(std::ldexp(1.0F, -125));
  for (int32_t c = 0; c < cols; ++c) {
    if (tokens > 1) x[static_cast<std::size_t>(cols) + c] = 0;
    if (tokens > 2) x[2 * static_cast<std::size_t>(cols) + c] = static_cast<uint16_t>(tiny | ((c & 1) << 15));
  }
  return x;
}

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

// GitHub #957: a dense product at `tokens` rows: the route (fn_linear's FP8 activations, on the tile
// the device picks) and the product on every tile named (ignis_image_gemm_w8a8_sized, on the oracle's
// codes) write the oracle's bytes, BF16 and fp32 out, every output poisoned first.
void dense_bits_case(const DenseShape &shape, int32_t tokens, ninfer::DeviceArena &scratch) {
  const int32_t rows = shape.rows, cols = shape.cols;
  const std::string label = std::string(shape.name) + " bits x " + std::to_string(tokens) + " rows";
  const auto t = static_cast<uint32_t>(tokens);
  std::vector<uint8_t> codes;
  std::vector<double> wscale;
  const auto payload = fp8_payload(rows, cols, 0x957U + static_cast<uint32_t>(rows + cols), codes, wscale);
  const auto x = dense_bits_x(tokens, cols, 0x9570U + static_cast<uint32_t>(tokens));
  const std::size_t outs = static_cast<std::size_t>(tokens) * rows;
  Device dw(payload.size()), dx(x.size() * 2), xc(static_cast<std::size_t>(tokens) * cols), xs(static_cast<std::size_t>(tokens) * 4),
      want(outs * 4), got(outs * 4);
  upload(dw, payload);
  upload(dx, x);
  const fn::Linear linear{dw.p, rows, cols, fn::WeightFormat::Fp8RowScale};
  int differing = 0;
  for (const bool y_f32 : {false, true}) {
    const std::size_t bytes = outs * (y_f32 ? 4 : 2);
    const char *out = y_f32 ? ", fp32 out" : ", BF16 out";
    cuda_ok(cudaMemset(want.p, 0xEE, bytes), "poison");
    check(dense_oracle(dw.p, rows, cols, dx.p, tokens, xc.p, static_cast<float *>(xs.p), want.p, y_f32, nullptr) == 0,
          label + out + ": the oracle runs: " + ignis_image_gemm_last_error());
    cuda_ok(cudaDeviceSynchronize(), "sync");
    const auto oracle = bytes_of(want, bytes);
    cuda_ok(cudaMemset(got.p, 0xFF, bytes), "poison");
    check(fn::fn_linear(linear, dx.p, tokens, got.p, y_f32, scratch, nullptr, 0, true) == 0,
          label + out + ": the route runs: " + fn::fn_last_error());
    cuda_ok(cudaDeviceSynchronize(), "sync");
    const bool same_route = bytes_of(got, bytes) == oracle;
    check(same_route, label + out + ": the route writes the oracle's bytes");
    differing += same_route ? 0 : 1;
    // GitHub #957, round 2: the route under IGNIS_FP8_W8A8_PERSISTENT=0 (the grid's tiles) writes them
    // too; another value fails the call, naming the variable.
    set_environment("IGNIS_FP8_W8A8_PERSISTENT", "0");
    cuda_ok(cudaMemset(got.p, 0xFF, bytes), "poison");
    check(fn::fn_linear(linear, dx.p, tokens, got.p, y_f32, scratch, nullptr, 0, true) == 0,
          label + out + ": the route under the switch's 0 runs: " + fn::fn_last_error());
    cuda_ok(cudaDeviceSynchronize(), "sync");
    const bool same_grid = bytes_of(got, bytes) == oracle;
    check(same_grid, label + out + ": the route under the switch's 0 writes the oracle's bytes");
    differing += same_grid ? 0 : 1;
    set_environment("IGNIS_FP8_W8A8_PERSISTENT", "2");
    const int32_t refused = fn::fn_linear(linear, dx.p, tokens, got.p, y_f32, scratch, nullptr, 0, true);
    check(refused != 0 && std::string(fn::fn_last_error()).find("IGNIS_FP8_W8A8_PERSISTENT") != std::string::npos,
          label + out + ": the switch's 2 fails the call, naming it: " + fn::fn_last_error());
    set_environment("IGNIS_FP8_W8A8_PERSISTENT", nullptr);
    for (uint32_t tile = 0; tile < IGNIS_IMAGE_TILE_COUNT; ++tile) {
      cuda_ok(cudaMemset(got.p, 0xFF, bytes), "poison");
      check(ignis_image_gemm_w8a8_sized(dw.p, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), xc.p,
                                        static_cast<const float *>(xs.p), t, got.p, y_f32 ? 1U : 0U, tile, 0, nullptr) == 0,
            label + out + ": tile " + tile_name(tile) + " runs: " + ignis_image_gemm_last_error());
      cuda_ok(cudaDeviceSynchronize(), "sync");
      const bool same = bytes_of(got, bytes) == oracle;
      check(same, label + out + ": tile " + tile_name(tile) + " writes the oracle's bytes");
      differing += same ? 0 : 1;
    }
    // GitHub #957, round 3: the persistent tiles' loader warpgroup's copies (IGNIS_FP8_W8A8_TMA=0) write them
    // too, as their TMA boxes (the default) did above; another value fails the call, naming the variable.
    set_environment("IGNIS_FP8_W8A8_TMA", "0");
    for (const uint32_t tile : {IGNIS_IMAGE_TILE_PERSISTENT, IGNIS_IMAGE_TILE_PERSISTENT_BALANCED}) {
      cuda_ok(cudaMemset(got.p, 0xFF, bytes), "poison");
      check(ignis_image_gemm_w8a8_sized(dw.p, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), xc.p,
                                        static_cast<const float *>(xs.p), t, got.p, y_f32 ? 1U : 0U, tile, 0, nullptr) == 0,
            label + out + ": tile " + tile_name(tile) + " under the TMA switch's 0 runs: " + ignis_image_gemm_last_error());
      cuda_ok(cudaDeviceSynchronize(), "sync");
      const bool same = bytes_of(got, bytes) == oracle;
      check(same, label + out + ": tile " + tile_name(tile) + " under the TMA switch's 0 writes the oracle's bytes");
      differing += same ? 0 : 1;
    }
    set_environment("IGNIS_FP8_W8A8_TMA", "2");
    const int32_t refused_tma = ignis_image_gemm_w8a8_sized(dw.p, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                                                            xc.p, static_cast<const float *>(xs.p), t, got.p,
                                                            y_f32 ? 1U : 0U, IGNIS_IMAGE_TILE_PERSISTENT, 0, nullptr);
    check(refused_tma != 0 && std::string(ignis_image_gemm_last_error()).find("IGNIS_FP8_W8A8_TMA") != std::string::npos,
          label + out + ": the TMA switch's 2 fails the call, naming it: " + ignis_image_gemm_last_error());
    set_environment("IGNIS_FP8_W8A8_TMA", nullptr);
  }
  const uint32_t sms = device_sms();
  std::printf("  %s: the route (the persistent form where picked, else the grid's tile), under the switch's 0 (the "
              "grid's tile %s on %u SMs), and every tile the oracle's bytes, BF16 and fp32: %s\n", label.c_str(),
              tile_name(ignis_image_gemm_pick_tile_long(sms, t, static_cast<uint32_t>(rows))), sms, differing == 0 ? "yes" : "NO");
}

// GitHub #957: a six-bit matrix whose codes the load staged once (Linear::staged) writes the bytes of
// the same matrix staged per call, flagged (FP8 activations) and not, at a chunk's 700 rows; its
// per-call stage is not written (it keeps its poison).
void six_bit_once_case(ninfer::DeviceArena &scratch) {
  const int32_t rows = 2048, cols = 4096, tokens = 700;
  std::vector<uint8_t> codes;
  std::vector<double> wscale;
  const auto payload = fp8_payload(rows, cols, 0x957F6U, codes, wscale);
  const auto x = activations(tokens, cols, 0x9576U);
  const std::size_t bytes = static_cast<std::size_t>(tokens) * rows * 2;
  Device form(payload.size()), staged(payload.size()), stage(payload.size()), dx(x.size() * 2), dy(bytes), dref(bytes);
  upload(form, payload);
  upload(dx, x);
  uint64_t unheld = 0;
  check(ignis_f6_rewrite(form.p, rows, cols, &unheld) == 0 && unheld == 0,
        std::string("six-bit once: the matrix takes the form: ") + ignis_f6_linear_last_error());
  check(ignis_f6_to_fp8(form.p, rows, cols, staged.p, nullptr) == 0,
        std::string("six-bit once: its codes staged: ") + ignis_f6_linear_last_error());
  fn::Linear per_call{form.p, rows, cols, fn::WeightFormat::F6RowScale};
  per_call.stage = stage.p;
  fn::Linear once{form.p, rows, cols, fn::WeightFormat::F6RowScale};
  once.staged = staged.p;
  check(fn::takes_fp8_activations(once, tokens), "six-bit once: a matrix staged once takes FP8 activations");
  for (const bool flag : {true, false}) {
    const std::string label = std::string("six-bit once [2048,4096] x 700 rows, flag ") + (flag ? "on" : "off");
    cuda_ok(cudaMemset(dref.p, 0xEE, bytes), "poison");
    check(fn::fn_linear(per_call, dx.p, tokens, dref.p, false, scratch, nullptr, 0, flag) == 0,
          label + ": staged per call runs: " + fn::fn_last_error());
    cuda_ok(cudaDeviceSynchronize(), "sync");
    cuda_ok(cudaMemset(stage.p, 0xA5, payload.size()), "poison");
    once.stage = stage.p;  // there, but a matrix staged once never writes it
    cuda_ok(cudaMemset(dy.p, 0xFF, bytes), "poison");
    check(fn::fn_linear(once, dx.p, tokens, dy.p, false, scratch, nullptr, 0, flag) == 0,
          label + ": staged once runs: " + fn::fn_last_error());
    cuda_ok(cudaDeviceSynchronize(), "sync");
    check(bytes_of(dy, bytes) == bytes_of(dref, bytes), label + ": staged once writes the per-call bytes");
    const auto left = bytes_of(stage, payload.size());
    check(std::all_of(left.begin(), left.end(), [](uint8_t b) { return b == 0xA5; }),
          label + ": the per-call stage is not written");
    once.stage = nullptr;
  }
}

// L2-sized rings for the timing: `count` copies of a weight payload, so a run of calls reads its
// weights from DRAM as a chunk's layers do, not from a cache the previous call warmed.
struct WeightRing {
  std::vector<std::unique_ptr<Device>> copies;
  WeightRing(const std::vector<uint8_t> &payload, int count) {
    for (int i = 0; i < count; ++i) {
      copies.push_back(std::make_unique<Device>(payload.size()));
      upload(*copies.back(), payload);
    }
  }
  const void *at(int i) const { return copies[static_cast<std::size_t>(i) % copies.size()]->p; }
};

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
uint32_t trimmed_ctas(uint32_t tokens, uint32_t rows, uint32_t cols, int32_t ctas_per_sm) {
  namespace plan = ignis::launch_plan;
  if (persistent_pick(tokens, rows, cols, ctas_per_sm) != IGNIS_IMAGE_TILE_PERSISTENT) return 0;
  plan::DeviceRecord card;
  check(plan::current_device_record(&card) == nullptr, "the device record");
  const plan::Fp8PersistentPlan p = plan::fp8_persistent_plan(card, ctas_per_sm, tokens, rows, false);
  const uint32_t rounds = (p.work + p.ctas - 1) / p.ctas;
  return (p.work + rounds - 1) / rounds;
}

int device_l2_bytes() {
  int device = 0, l2 = 0;
  cuda_ok(cudaGetDevice(&device), "cudaGetDevice");
  cuda_ok(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device), "L2 size");
  return l2;
}

// Median, minimum and maximum of `v`.
struct Spread {
  double median, low, high;
};
Spread spread_of(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return {v[v.size() / 2], v.front(), v.back()};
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

// GitHub #957, round 2: the persistent form where the tiles named do not reach. A weight of 2,064 outputs
// (its last 32-output slab half full, its last default-tile column one slab: an odd group count) at 700 and
// 2,048 rows: the route, both walks named, both on 36 CTAs and as programmatic dependents of the quantize on
// a stream of their own write the oracle's bytes; the five products' shapes at 2,048 rows on 36 CTAs, both
// walks, too; and the measurement's ceilings (loading nothing; loading and storing nothing) run.
void persistent_case(ninfer::DeviceArena &scratch) {
  const int32_t ctas_per_sm = persistent_measured_prepare();
  cudaStream_t stream = nullptr;
  cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
  const auto run = [&](const DenseShape &shape, int32_t tokens, bool all_arms) {
    const int32_t rows = shape.rows, cols = shape.cols;
    const auto t = static_cast<uint32_t>(tokens), r = static_cast<uint32_t>(rows), c = static_cast<uint32_t>(cols);
    const std::string label = std::string(shape.name) + " persistent x " + std::to_string(tokens) + " rows";
    std::vector<uint8_t> codes;
    std::vector<double> wscale;
    const auto payload = fp8_payload(rows, cols, 0x957FU + static_cast<uint32_t>(rows + cols), codes, wscale);
    const auto x = dense_bits_x(tokens, cols, 0x957EU + static_cast<uint32_t>(tokens));
    const std::size_t bytes = static_cast<std::size_t>(tokens) * rows * 2;
    Device dw(payload.size()), dx(x.size() * 2), xc(static_cast<std::size_t>(tokens) * cols),
        xs(static_cast<std::size_t>(tokens) * 4), want(bytes), got(bytes), qc(static_cast<std::size_t>(tokens) * cols),
        qs(static_cast<std::size_t>(tokens) * 4);
    upload(dw, payload);
    upload(dx, x);
    cuda_ok(cudaMemset(want.p, 0xEE, bytes), "poison");
    check(dense_oracle(dw.p, rows, cols, dx.p, tokens, xc.p, static_cast<float *>(xs.p), want.p, false, nullptr) == 0,
          label + ": the oracle runs: " + ignis_image_gemm_last_error());
    cuda_ok(cudaDeviceSynchronize(), "sync");
    const auto oracle = bytes_of(want, bytes);
    const auto scales = static_cast<const float *>(xs.p);
    const auto same = [&](const std::string &arm, const std::function<int32_t()> &launch) {
      cuda_ok(cudaMemset(got.p, 0xFF, bytes), "poison");
      cuda_ok(cudaDeviceSynchronize(), "sync");
      const int32_t rc = launch();
      check(rc == 0, label + ": " + arm + " runs: " + ignis_image_gemm_last_error() + " / " + fn::fn_last_error());
      cuda_ok(cudaDeviceSynchronize(), "sync");
      check(bytes_of(got, bytes) == oracle, label + ": " + arm + " writes the oracle's bytes");
    };
    for (const char *loads : {"1", "0"}) {
    for (const bool balanced : {true, false}) {
      // GitHub #957, round 3: the TMA boxes (IGNIS_FP8_W8A8_TMA unset or `1`) and the loader warpgroup's copies (`0`).
      set_environment("IGNIS_FP8_W8A8_TMA", loads);
      const std::string walk = std::string(balanced ? "balanced" : "in stride") + (loads[0] == '1' ? ", TMA" : ", copies");
      same(walk + " on 36 CTAs", [&] {
        return persistent_measured<0>(dw.p, r, c, xc.p, scales, t, got.p, ctas_per_sm, balanced, 36, nullptr);
      });
      if (!all_arms) continue;
      same(walk + " named", [&] {
        return ignis_image_gemm_w8a8_sized(dw.p, r, c, xc.p, scales, t, got.p, 0,
                                           balanced ? IGNIS_IMAGE_TILE_PERSISTENT_BALANCED : IGNIS_IMAGE_TILE_PERSISTENT,
                                           0, nullptr);
      });
      // A programmatic dependent of the quantize, on a stream of its own, its codes and scales poisoned first.
      same(walk + " as a dependent of the quantize", [&] {
        cuda_ok(cudaMemset(qc.p, 0xFF, static_cast<std::size_t>(tokens) * cols), "poison");
        cuda_ok(cudaMemset(qs.p, 0xFF, static_cast<std::size_t>(tokens) * 4), "poison");
        cuda_ok(cudaDeviceSynchronize(), "sync");
        int32_t rc = ignis_image_quantize_tokens(dx.p, t, c, qc.p, static_cast<float *>(qs.p), stream);
        rc |= ignis_image_gemm_w8a8_sized(dw.p, r, c, qc.p, static_cast<const float *>(qs.p), t, got.p, 0,
                                          balanced ? IGNIS_IMAGE_TILE_PERSISTENT_BALANCED : IGNIS_IMAGE_TILE_PERSISTENT,
                                          1, stream);
        cuda_ok(cudaStreamSynchronize(stream), "sync");
        return rc;
      });
    }
    }
    set_environment("IGNIS_FP8_W8A8_TMA", nullptr);
    if (all_arms) {
      // Scales only 4-byte aligned (a TMA box's global address must be 16-byte aligned): the copies run, the
      // same bytes.
      Device shifted((static_cast<std::size_t>(tokens) + 4) * 4);
      cuda_ok(cudaMemcpy(static_cast<float *>(shifted.p) + 1, xs.p, static_cast<std::size_t>(tokens) * 4,
                         cudaMemcpyDeviceToDevice),
              "the scales shifted");
      for (const bool balanced : {true, false}) {
        same(std::string(balanced ? "balanced" : "in stride") + " on scales 4-byte aligned", [&] {
          return ignis_image_gemm_w8a8_sized(dw.p, r, c, xc.p, static_cast<const float *>(shifted.p) + 1, t, got.p, 0,
                                             balanced ? IGNIS_IMAGE_TILE_PERSISTENT_BALANCED : IGNIS_IMAGE_TILE_PERSISTENT,
                                             0, nullptr);
        });
      }
    }
    if (all_arms) {
      const fn::Linear linear{dw.p, rows, cols, fn::WeightFormat::Fp8RowScale};
      same("the route", [&] { return fn::fn_linear(linear, dx.p, tokens, got.p, false, scratch, nullptr, 0, true); });
    }
  };
  const DenseShape odd{"[2064,2048]", 2064, 2048};
  for (int32_t tokens : {700, 2048}) run(odd, tokens, true);
  for (const DenseShape &shape : kDenseShapes) run(shape, 2048, false);
  // The ceilings: they run and end (their outputs are no product).
  {
    const DenseShape &shape = kDenseShapes[0];
    std::vector<uint8_t> codes;
    std::vector<double> wscale;
    const auto payload = fp8_payload(shape.rows, shape.cols, 0x957AU, codes, wscale);
    Device dw(payload.size()), xc(static_cast<std::size_t>(2048) * shape.cols), xs(2048 * 4),
        dy(static_cast<std::size_t>(2048) * shape.rows * 2);
    upload(dw, payload);
    cuda_ok(cudaMemset(xc.p, 0, static_cast<std::size_t>(2048) * shape.cols), "codes");
    cuda_ok(cudaMemset(xs.p, 0, 2048 * 4), "scales");
    const auto r = static_cast<uint32_t>(shape.rows), c = static_cast<uint32_t>(shape.cols);
    int32_t rc = persistent_measured<1>(dw.p, r, c, xc.p, static_cast<const float *>(xs.p), 2048, dy.p, ctas_per_sm,
                                        true, 0, nullptr);
    rc |= persistent_measured<2>(dw.p, r, c, xc.p, static_cast<const float *>(xs.p), 2048, dy.p, ctas_per_sm, true, 0,
                                 nullptr);
    check(rc == 0 && cudaDeviceSynchronize() == cudaSuccess,
          std::string("the persistent form's ceilings run: ") + ignis_image_gemm_last_error());
  }
  cudaStreamDestroy(stream);
  std::printf("  the persistent form at 2,064 outputs (both walks, TMA boxes and copies, 36 CTAs, dependent launches, the "
              "route) and the five shapes on 36 CTAs: %s\n", g_failed == 0 ? "the oracle's bytes" : "FAILURES above");
}

// GitHub #957, round 3: the six-bit form's two decodes to E4M3 (f6_rows.cuh's to_e4m3, the staging's, and
// to_e4m3_f16, the persistent GEMM's FP16 form) write the same codes: every six-bit code at every one of a
// chunk's 16 places under every shift, in an even and an odd chunk (each chunk's codes packed as
// ignis_f6_rewrite packs them), and a million chunks of random words.
__global__ void f6_decodes_kernel(unsigned long long *differing, uint32_t random_chunks) {
  namespace f6 = ignis::f6_rows;
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  f6::Chunk v;
  int c = 0;
  if (i < 2u * 16u * 64u) {
    // Chunk parity i & 1, shift (i >> 1) & 15, its 16 codes (code0 + 7 k) & 63 at places k.
    const uint32_t parity = i & 1u, shift = (i >> 1) & 15u, code0 = i >> 5;
    uint32_t n0 = 0, n1 = 0, cr = 0;
    for (int k = 0; k < 8; ++k) {
      const uint32_t a = (code0 + 7u * (2u * k)) & 63u, b = (code0 + 7u * (2u * k + 1u)) & 63u;
      const int q = k & 3;
      const uint32_t nibs = ((a & 15u) << (4 * q)) | ((b & 15u) << (16 + 4 * q));
      if (k < 4) {
        n0 |= nibs;
      } else {
        n1 |= nibs;
      }
      const int bb = k < 4 ? k : k + 4;
      cr |= (((a >> 4) & 1u) << bb) | (((a >> 5) & 1u) << (bb + 4)) | (((b >> 4) & 1u) << (bb + 16)) |
            (((b >> 5) & 1u) << (bb + 20));
    }
    v.nib = make_uint2(n0, n1);
    v.crumb = cr;
    // The other chunk's shift in the other half, so a decode reading the wrong half differs.
    v.shift = parity != 0 ? (shift << 4) | ((shift + 5u) & 15u) : shift | (((shift + 9u) & 15u) << 4);
    c = static_cast<int>(parity);
  } else if (i < 2u * 16u * 64u + random_chunks) {
    uint32_t state = i * 2654435761u + 12345u;
    const auto next = [&] {
      state ^= state << 13;
      state ^= state >> 17;
      state ^= state << 5;
      return state;
    };
    v.nib = make_uint2(next(), next());
    v.crumb = next();
    v.shift = next() & 255u;
    c = static_cast<int>(next() & 1u);
  } else {
    return;
  }
  const uint4 want = f6::to_e4m3(v, c), got = f6::to_e4m3_f16(v, c);
  if (want.x != got.x || want.y != got.y || want.z != got.z || want.w != got.w) atomicAdd(differing, 1ull);
}

void f6_decodes_case() {
  Device count(8);
  cuda_ok(cudaMemset(count.p, 0, 8), "zero");
  constexpr uint32_t kRandom = 1u << 20;
  f6_decodes_kernel<<<(2048 + kRandom + 255) / 256, 256>>>(static_cast<unsigned long long *>(count.p), kRandom);
  cuda_ok(cudaGetLastError(), "the decodes' launch");
  cuda_ok(cudaDeviceSynchronize(), "sync");
  unsigned long long differing = 0;
  cuda_ok(cudaMemcpy(&differing, count.p, 8, cudaMemcpyDeviceToHost), "download");
  check(differing == 0, "six-bit decodes: to_e4m3_f16 writes to_e4m3's codes (" + std::to_string(differing) + " chunks differ)");
  std::printf("  six-bit decodes: every code at every place and shift, and %u random chunks: %s\n", kRandom,
              differing == 0 ? "the same codes" : "DIFFER");
}

// GitHub #957, round 3: a six-bit matrix staged per call (Linear::stage) whose product the device gives the
// persistent form has, under IGNIS_FP8_W8A8_F6_LOADER=1, its codes decoded by that GEMM's loaders instead
// (ignis_image_gemm_w8a8_f6): the route writes the bytes of its rounded codes staged and multiplied as the
// route before does (ignis_f6_to_fp8, then the quantize and the default tile), BF16 and fp32, and leaves its
// stage unwritten (its poison kept); unset (the default) or `0` it stages them (the stage holds the rounded
// payload), the same bytes; another value fails the call, naming it. Where the pick is another tile the
// route stages under `1` too, the same bytes, and ignis_image_gemm_w8a8_f6 on IGNIS_IMAGE_TILE_PICK returns
// IGNIS_IMAGE_GEMM_F6_NOT_TAKEN, launching nothing. `all_arms`: also each walk named, both decodes on 36
// CTAs, and the FP16 decode on the pick's walk.
void six_bit_loader_case(const DenseShape &shape, int32_t tokens, bool all_arms, int32_t ctas_per_sm,
                         ninfer::DeviceArena &scratch) {
  const int32_t rows = shape.rows, cols = shape.cols;
  const auto t = static_cast<uint32_t>(tokens), r = static_cast<uint32_t>(rows), c = static_cast<uint32_t>(cols);
  const std::string label = std::string(shape.name) + " six-bit x " + std::to_string(tokens) + " rows";
  std::vector<uint8_t> codes;
  std::vector<double> wscale;
  const auto payload = fp8_payload(rows, cols, 0x9573U + static_cast<uint32_t>(rows + cols), codes, wscale);
  const auto x = dense_bits_x(tokens, cols, 0x9574U + static_cast<uint32_t>(tokens));
  const std::size_t outs = static_cast<std::size_t>(tokens) * rows;
  Device form(payload.size()), rounded(payload.size()), stage(payload.size()), dx(x.size() * 2),
      xc(static_cast<std::size_t>(tokens) * cols), xs(static_cast<std::size_t>(tokens) * 4), want(outs * 4),
      got(outs * 4);
  upload(form, payload);
  upload(dx, x);
  uint64_t unheld = 0;
  check(ignis_f6_rewrite(form.p, r, c, &unheld) == 0 && unheld == 0,
        label + ": the matrix takes the form: " + ignis_f6_linear_last_error());
  check(ignis_f6_to_fp8(form.p, r, c, rounded.p, nullptr) == 0, label + ": its rounded codes: " + ignis_f6_linear_last_error());
  cuda_ok(cudaDeviceSynchronize(), "sync");
  const auto rounded_bytes = bytes_of(rounded, payload.size());
  const bool taken = persistent_pick(t, r, c, ctas_per_sm) != IGNIS_IMAGE_TILE_COUNT;
  const auto scales = static_cast<const float *>(xs.p);
  int differing = 0;
  for (const bool y_f32 : {false, true}) {
    if (y_f32 && !all_arms) continue;
    const std::size_t bytes = outs * (y_f32 ? 4 : 2);
    const std::string out = label + (y_f32 ? ", fp32 out" : ", BF16 out");
    cuda_ok(cudaMemset(want.p, 0xEE, bytes), "poison");
    check(dense_oracle(rounded.p, rows, cols, dx.p, tokens, xc.p, static_cast<float *>(xs.p), want.p, y_f32, nullptr) == 0,
          out + ": the oracle runs: " + ignis_image_gemm_last_error());
    cuda_ok(cudaDeviceSynchronize(), "sync");
    const auto oracle = bytes_of(want, bytes);
    const auto same = [&](const std::string &arm, const std::function<int32_t()> &launch) {
      cuda_ok(cudaMemset(got.p, 0xFF, bytes), "poison");
      cuda_ok(cudaDeviceSynchronize(), "sync");
      const int32_t rc = launch();
      check(rc == 0, out + ": " + arm + " runs: " + ignis_image_gemm_last_error() + " / " + fn::fn_last_error());
      cuda_ok(cudaDeviceSynchronize(), "sync");
      const bool ok = bytes_of(got, bytes) == oracle;
      check(ok, out + ": " + arm + " writes the oracle's bytes");
      differing += ok ? 0 : 1;
    };
    fn::Linear six{form.p, rows, cols, fn::WeightFormat::F6RowScale};
    six.stage = stage.p;
    const auto stages_the_codes = [&](const std::string &arm) {
      const auto staged = bytes_of(stage, payload.size());
      check(std::equal(staged.begin(), staged.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(rows) * cols),
                       rounded_bytes.begin()),
            out + ": " + arm + " stages the codes");
    };
    // The route as it runs by default stages the codes (the stage holds the rounded codes), and under the
    // switch's 0.
    cuda_ok(cudaMemset(stage.p, 0xA5, payload.size()), "poison");
    same("the route", [&] { return fn::fn_linear(six, dx.p, tokens, got.p, y_f32, scratch, nullptr, 0, true); });
    stages_the_codes("the route");
    set_environment("IGNIS_FP8_W8A8_F6_LOADER", "0");
    cuda_ok(cudaMemset(stage.p, 0xA5, payload.size()), "poison");
    same("the route under the switch's 0", [&] { return fn::fn_linear(six, dx.p, tokens, got.p, y_f32, scratch, nullptr, 0, true); });
    stages_the_codes("the route under the switch's 0");
    // The switch's 1: the stage keeps its poison where the loaders decode, holds the rounded codes where the
    // pick is another tile.
    set_environment("IGNIS_FP8_W8A8_F6_LOADER", "1");
    cuda_ok(cudaMemset(stage.p, 0xA5, payload.size()), "poison");
    same("the route under the switch's 1", [&] { return fn::fn_linear(six, dx.p, tokens, got.p, y_f32, scratch, nullptr, 0, true); });
    if (taken) {
      const auto left = bytes_of(stage, payload.size());
      check(std::all_of(left.begin(), left.end(), [](uint8_t b) { return b == 0xA5; }),
            out + ": under the switch's 1 the route's loaders decode the codes: its stage is not written");
    } else {
      stages_the_codes("the route under the switch's 1 where the pick is another tile");
    }
    if (all_arms && !y_f32) {
      set_environment("IGNIS_FP8_W8A8_F6_LOADER", "2");
      const int32_t refused = fn::fn_linear(six, dx.p, tokens, got.p, y_f32, scratch, nullptr, 0, true);
      check(refused != 0 && std::string(fn::fn_last_error()).find("IGNIS_FP8_W8A8_F6_LOADER") != std::string::npos,
            out + ": the switch's 2 fails the call, naming it: " + fn::fn_last_error());
    }
    set_environment("IGNIS_FP8_W8A8_F6_LOADER", nullptr);
    // The ABI on the pick: the persistent form's bytes, or nothing launched.
    if (taken) {
      same("ignis_image_gemm_w8a8_f6 on the pick", [&] {
        return ignis_image_gemm_w8a8_f6(form.p, r, c, xc.p, scales, t, got.p, y_f32 ? 1U : 0U, IGNIS_IMAGE_TILE_PICK, 0, nullptr);
      });
    } else {
      cuda_ok(cudaMemset(got.p, 0xFF, bytes), "poison");
      const int32_t rc = ignis_image_gemm_w8a8_f6(form.p, r, c, xc.p, scales, t, got.p, y_f32 ? 1U : 0U,
                                                  IGNIS_IMAGE_TILE_PICK, 0, nullptr);
      cuda_ok(cudaDeviceSynchronize(), "sync");
      const auto untouched = bytes_of(got, bytes);
      check(rc == IGNIS_IMAGE_GEMM_F6_NOT_TAKEN && std::all_of(untouched.begin(), untouched.end(), [](uint8_t b) { return b == 0xFF; }),
            out + ": ignis_image_gemm_w8a8_f6 on another tile's pick launches nothing and says so");
    }
    if (!all_arms) continue;
    for (const bool balanced : {true, false}) {
      const std::string walk = balanced ? "balanced" : "in stride";
      same(walk + " named", [&] {
        return ignis_image_gemm_w8a8_f6(form.p, r, c, xc.p, scales, t, got.p, y_f32 ? 1U : 0U,
                                        balanced ? IGNIS_IMAGE_TILE_PERSISTENT_BALANCED : IGNIS_IMAGE_TILE_PERSISTENT, 0,
                                        nullptr);
      });
      if (y_f32) continue;
      same(walk + " on 36 CTAs", [&] {
        return persistent_measured<0, 1>(form.p, r, c, xc.p, scales, t, got.p, ctas_per_sm, balanced, 36, nullptr);
      });
      same(walk + " on 36 CTAs, the FP16 decode", [&] {
        return persistent_measured<0, 2>(form.p, r, c, xc.p, scales, t, got.p, ctas_per_sm, balanced, 36, nullptr);
      });
      same(walk + ", the FP16 decode", [&] {
        return persistent_measured<0, 2>(form.p, r, c, xc.p, scales, t, got.p, ctas_per_sm, balanced, 0, nullptr);
      });
    }
  }
  std::printf("  %s (the pick %s): the route (staged), under the switch's 0 and 1 (its stage %s), and %s the staged "
              "codes' bytes: %s\n",
              label.c_str(), taken ? "the persistent form" : "another tile", taken ? "unwritten" : "written",
              all_arms ? "both walks, both decodes, 36 CTAs:" : "", differing == 0 ? "yes" : "NO");
}

// IGNIS_DENSE_FP8_TIMING=1: GitHub #957's timed session. Per call (ms), each arm a CUDA graph of 20
// calls over a ring of weights twice the L2, five interleaved repeats (median [min..max]):
//   DENSE  each shape at 512 to 16,384 rows: the route before (quantize + the default tile), the route
//          (fn_linear: quantize + the picked tile), the quantizer alone, and the GEMM on every tile alone;
//          round 2: the persistent form's balanced walk loading nothing (`noload`), loading and storing
//          nothing (`ceiling`), and on 36 CTAs (`cta36`, a 36-SM card's grid on this card's L2 and DRAM);
//   CHUNK  a chunk's five products in order (30 GDN layers' qkv, z, out and 10 attention layers' q, o,
//          each its own weights), at 2,048 and 4,096 rows, the stage's time: before, and quantize + the
//          GEMM on the grid's tile (IGNIS_IMAGE_TILE_PICK_GRID: round 1's route), on the persistent form in
//          stride and on the persistent form balanced, each tile named, and the route (fn_linear);
//   STAGE  ignis_f6_to_fp8 on each six-bit shape the prompt stages (one launch), for the six-bit
//          staging's share before and after GitHub #957's staged-once placement.
// IGNIS_DENSE_FP8_TIMING=chunk: the CHUNK rows alone (a fix's measurement again).
void dense_timing(ninfer::DeviceArena &scratch, bool chunk_only) {
  cudaEvent_t t0, t1;
  cuda_ok(cudaEventCreate(&t0), "event");
  cuda_ok(cudaEventCreate(&t1), "event");
  const uint32_t sms = device_sms();
  const int l2 = device_l2_bytes();
  const int32_t persistent_ctas = persistent_measured_prepare();
  std::printf("dense products on FP8 activations, one call (ms), %u SMs, %d-byte L2, persistent CTAs an SM %d\n", sms, l2,
              persistent_ctas);
  constexpr int kReps = 5;
  cudaStream_t stream = nullptr;
  cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
  for (const DenseShape &shape : kDenseShapes) {
    if (chunk_only) break;
    std::vector<uint8_t> codes;
    std::vector<double> wscale;
    const auto payload = fp8_payload(shape.rows, shape.cols, 0x957AU, codes, wscale);
    const int ring_count = std::max(2, static_cast<int>((2 * static_cast<std::size_t>(l2)) / payload.size()) + 1);
    const WeightRing ring(payload, ring_count);
    for (int32_t tokens : {512, 1024, 2048, 4096, 8192, 16384}) {
      const auto t = static_cast<uint32_t>(tokens);
      const auto x = activations(tokens, shape.cols, 0x957BU);
      Device dx(x.size() * 2), xc(static_cast<std::size_t>(tokens) * shape.cols), xs(static_cast<std::size_t>(tokens) * 4),
          dy(static_cast<std::size_t>(tokens) * shape.rows * 2);
      upload(dx, x);
      cuda_ok(cudaDeviceSynchronize(), "sync");
      auto *scales = static_cast<float *>(xs.p);
      int call = 0;
      const auto rows = static_cast<uint32_t>(shape.rows), cols = static_cast<uint32_t>(shape.cols);
      // Arms: 0 before, 1 route, 2 quantizer, 3.. the tiles, then noload, ceiling (round 3: on the pick's walk,
      // the ring filled once), cta36 (balanced and in stride). (Round 3's first session also ran the six-bit
      // form staged and decoded by the loaders, and the pick's stride grid trimmed: commit 3d66fb12.)
      constexpr int kTileArms = 3 + IGNIS_IMAGE_TILE_COUNT;
      constexpr int kArms = kTileArms + 4;
      const uint32_t pick = persistent_pick(t, static_cast<uint32_t>(shape.rows), static_cast<uint32_t>(shape.cols),
                                            persistent_ctas);
      const bool pick_balanced = pick == IGNIS_IMAGE_TILE_PERSISTENT_BALANCED;
      const uint32_t trim = trimmed_ctas(t, static_cast<uint32_t>(shape.rows), static_cast<uint32_t>(shape.cols),
                                         persistent_ctas);
      std::vector<double> ms[kArms];
      for (int r = 0; r < kReps; ++r) {
        ms[0].push_back(graph_ms(stream, t0, t1, [&] {
          return dense_oracle(ring.at(call++), shape.rows, shape.cols, dx.p, tokens, xc.p, scales, dy.p, false, stream);
        }));
        ms[1].push_back(graph_ms(stream, t0, t1, [&] {
          const fn::Linear w{ring.at(call++), shape.rows, shape.cols, fn::WeightFormat::Fp8RowScale};
          return fn::fn_linear(w, dx.p, tokens, dy.p, false, scratch, stream, 0, true);
        }));
        ms[2].push_back(graph_ms(stream, t0, t1, [&] { return ignis_image_quantize_tokens(dx.p, t, cols, xc.p, scales, stream); }));
        for (uint32_t tile = 0; tile < IGNIS_IMAGE_TILE_COUNT; ++tile) {
          ms[3 + tile].push_back(graph_ms(stream, t0, t1, [&] {
            return ignis_image_gemm_w8a8_sized(ring.at(call++), rows, cols, xc.p, scales, t, dy.p, 0, tile, 0, stream);
          }));
        }
        ms[kTileArms].push_back(graph_ms(stream, t0, t1, [&] {
          return persistent_measured<1>(ring.at(call++), rows, cols, xc.p, scales, t, dy.p, persistent_ctas, pick_balanced, 0,
                                        stream);
        }));
        ms[kTileArms + 1].push_back(graph_ms(stream, t0, t1, [&] {
          return persistent_measured<2>(ring.at(call++), rows, cols, xc.p, scales, t, dy.p, persistent_ctas, pick_balanced, 0,
                                        stream);
        }));
        ms[kTileArms + 2].push_back(graph_ms(stream, t0, t1, [&] {
          return persistent_measured<0>(ring.at(call++), rows, cols, xc.p, scales, t, dy.p, persistent_ctas, true, 36, stream);
        }));
        ms[kTileArms + 3].push_back(graph_ms(stream, t0, t1, [&] {
          return persistent_measured<0>(ring.at(call++), rows, cols, xc.p, scales, t, dy.p, persistent_ctas, false, 36, stream);
        }));
      }
      std::printf("  DENSE %-16s %6d  picked %-11s walk %s trim %u", shape.name, tokens,
                  tile_name(ignis_image_gemm_pick_tile_long(sms, t, rows)),
                  pick == IGNIS_IMAGE_TILE_COUNT ? "none" : pick_balanced ? "balanced" : "stride", trim);
      const char *arm_names[3] = {"before", "route", "quantize"};
      const char *probe_names[4] = {"noload", "ceiling", "cta36", "cta36s"};
      for (int a = 0; a < kArms; ++a) {
        const Spread sp = spread_of(ms[a]);
        std::printf("  [%s] %.4f [%.4f..%.4f]",
                    a < 3 ? arm_names[a] : a < kTileArms ? tile_name(static_cast<uint32_t>(a - 3)) : probe_names[a - kTileArms],
                    sp.median, sp.low, sp.high);
      }
      std::printf("\n");
    }
  }
  // CHUNK: the stage, each layer's weights its own.
  {
    std::vector<std::unique_ptr<Device>> weights;
    std::vector<std::pair<const DenseShape *, const void *>> calls;  // in a chunk's order
    std::vector<uint8_t> payloads[3];
    for (int s = 0; s < 3; ++s) {
      std::vector<uint8_t> codes;
      std::vector<double> wscale;
      payloads[s] = fp8_payload(kDenseShapes[s].rows, kDenseShapes[s].cols, 0x957CU + static_cast<uint32_t>(s), codes, wscale);
    }
    for (int layer = 0; layer < 40; ++layer) {
      const bool attention = (layer + 1) % 4 == 0;
      for (int s : attention ? std::vector<int>{0, 2} : std::vector<int>{0, 1, 2}) {
        weights.push_back(std::make_unique<Device>(payloads[s].size()));
        upload(*weights.back(), payloads[s]);
        calls.emplace_back(&kDenseShapes[s], weights.back()->p);
      }
    }
    for (int32_t tokens : {2048, 4096}) {
      Device dx(static_cast<std::size_t>(tokens) * 4096 * 2), xc(static_cast<std::size_t>(tokens) * 4096),
          xs(static_cast<std::size_t>(tokens) * 4), dy(static_cast<std::size_t>(tokens) * 8192 * 2);
      const auto x = activations(tokens, 4096, 0x957DU);
      upload(dx, x);
      cuda_ok(cudaDeviceSynchronize(), "sync");
      std::vector<double> before, grid, route, stride, now, extra, copies;
      // 0 before, 1 the grid's tiles (round 1's route), 2 the persistent form balanced, 3 in stride, 4 the route;
      // round 3: 5 the route with its loaders' ~60 extra instructions a stage (PROBE 3, on the pick's walk, the
      // copies' loader), 6 the route on the loader warpgroup's copies (IGNIS_FP8_W8A8_TMA=0). (Round 3's first
      // session also ran the trimmed stride grids and six-bit weights: commit 3d66fb12.)
      const auto chunk_ms = [&](int arm) {
        cudaGraph_t graph = nullptr;
        if (arm == 6) set_environment("IGNIS_FP8_W8A8_TMA", "0");
        cuda_ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
        int32_t rc = 0;
        for (std::size_t i = 0; i < calls.size(); ++i) {
          const auto &c = calls[i];
          const auto t = static_cast<uint32_t>(tokens), rows = static_cast<uint32_t>(c.first->rows),
                     cols = static_cast<uint32_t>(c.first->cols);
          if (arm == 5) {
            rc |= ignis_image_quantize_tokens(dx.p, t, cols, xc.p, static_cast<float *>(xs.p), stream);
            const auto scales = static_cast<const float *>(xs.p);
            const uint32_t pick = persistent_pick(t, rows, cols, persistent_ctas);
            if (pick != IGNIS_IMAGE_TILE_COUNT) {
              rc |= persistent_measured<3>(c.second, rows, cols, xc.p, scales, t, dy.p, persistent_ctas,
                                           pick == IGNIS_IMAGE_TILE_PERSISTENT_BALANCED, 0, stream);
            } else {
              rc |= ignis_image_gemm_w8a8_sized(c.second, rows, cols, xc.p, scales, t, dy.p, 0, IGNIS_IMAGE_TILE_PICK, 0, stream);
            }
          } else if (arm == 4 || arm == 6) {
            const fn::Linear w{c.second, c.first->rows, c.first->cols, fn::WeightFormat::Fp8RowScale};
            rc |= fn::fn_linear(w, dx.p, tokens, dy.p, false, scratch, stream, 0, true);
          } else if (arm != 0) {
            const auto t = static_cast<uint32_t>(tokens), cols = static_cast<uint32_t>(c.first->cols);
            const uint32_t tile = arm == 1   ? IGNIS_IMAGE_TILE_PICK_GRID
                                  : arm == 2 ? IGNIS_IMAGE_TILE_PERSISTENT_BALANCED
                                             : IGNIS_IMAGE_TILE_PERSISTENT;
            rc |= ignis_image_quantize_tokens(dx.p, t, cols, xc.p, static_cast<float *>(xs.p), stream);
            rc |= ignis_image_gemm_w8a8_sized(c.second, static_cast<uint32_t>(c.first->rows), cols, xc.p,
                                              static_cast<const float *>(xs.p), t, dy.p, 0, tile, 0, stream);
          } else {
            rc |= dense_oracle(c.second, c.first->rows, c.first->cols, dx.p, tokens, xc.p, static_cast<float *>(xs.p), dy.p,
                               false, stream);
          }
        }
        cuda_ok(cudaStreamEndCapture(stream, &graph), "end capture");
        if (arm == 6) set_environment("IGNIS_FP8_W8A8_TMA", nullptr);
        check(rc == 0, "timing: the chunk captures");
        cudaGraphExec_t exec = nullptr;
        cuda_ok(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
        cuda_ok(cudaGraphLaunch(exec, stream), "warm-up");
        cuda_ok(cudaStreamSynchronize(stream), "sync");
        constexpr int kLaunches = 5;
        cuda_ok(cudaEventRecord(t0, stream), "event");
        for (int i = 0; i < kLaunches; ++i) cuda_ok(cudaGraphLaunch(exec, stream), "launch");
        cuda_ok(cudaEventRecord(t1, stream), "event");
        cuda_ok(cudaEventSynchronize(t1), "sync");
        float elapsed = 0;
        cuda_ok(cudaEventElapsedTime(&elapsed, t0, t1), "elapsed");
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        return elapsed / kLaunches;
      };
      for (int r = 0; r < kReps; ++r) {
        before.push_back(chunk_ms(0));
        grid.push_back(chunk_ms(1));
        route.push_back(chunk_ms(2));
        stride.push_back(chunk_ms(3));
        now.push_back(chunk_ms(4));
        extra.push_back(chunk_ms(5));
        copies.push_back(chunk_ms(6));
      }
      const Spread b = spread_of(before), gr = spread_of(grid), n = spread_of(route), st = spread_of(stride),
                   rt = spread_of(now);
      std::printf("  CHUNK %5d rows, the five products of 40 layers (%zu calls): before %.3f [%.3f..%.3f]  grid %.3f "
                  "[%.3f..%.3f]  balanced %.3f [%.3f..%.3f]  stride %.3f [%.3f..%.3f]  now %.3f [%.3f..%.3f] ms\n",
                  tokens, calls.size(), b.median, b.low, b.high, gr.median, gr.low, gr.high, n.median, n.low, n.high,
                  st.median, st.low, st.high, rt.median, rt.low, rt.high);
      const Spread ex = spread_of(extra), cp = spread_of(copies);
      std::printf("  CHUNK %5d rows, round 3: the route with its loaders' extra instructions %.3f [%.3f..%.3f]  the route on "
                  "the copies %.3f [%.3f..%.3f] ms\n",
                  tokens, ex.median, ex.low, ex.high, cp.median, cp.low, cp.high);
    }
  }
  // STAGE: the six-bit staging, one launch of each shape.
  if (!chunk_only) {
    const struct {
      const char *name;
      int32_t rows, cols;
    } shapes[] = {{"qkv/q/n-gram key", 8192, 2048}, {"z", 4096, 2048},   {"out/o", 2048, 4096},
                  {"a/b", 32, 2048},                 {"k/v", 512, 2048},  {"indexer qk", 640, 2048},
                  {"shared gate/up", 512, 2048},     {"shared down", 2048, 512}, {"n-gram value", 2048, 2048}};
    for (const auto &sh : shapes) {
      std::vector<uint8_t> codes;
      std::vector<double> wscale;
      const auto payload = fp8_payload(sh.rows, sh.cols, 0x957EU, codes, wscale);
      const int ring_count = std::max(2, static_cast<int>((2 * static_cast<std::size_t>(l2)) / payload.size()) + 1);
      std::vector<std::unique_ptr<Device>> forms;
      for (int i = 0; i < std::min(ring_count, 64); ++i) {
        forms.push_back(std::make_unique<Device>(payload.size()));
        upload(*forms.back(), payload);
        uint64_t unheld = 0;
        check(ignis_f6_rewrite(forms.back()->p, sh.rows, sh.cols, &unheld) == 0, "timing: the six-bit form");
      }
      Device out(payload.size());
      int call = 0;
      std::vector<double> ms;
      for (int r = 0; r < kReps; ++r) {
        ms.push_back(graph_ms(stream, t0, t1, [&] {
          return ignis_f6_to_fp8(forms[static_cast<std::size_t>(call++) % forms.size()]->p, static_cast<uint32_t>(sh.rows),
                                 static_cast<uint32_t>(sh.cols), out.p, stream);
        }));
      }
      const Spread sp = spread_of(ms);
      std::printf("  STAGE %-18s [%d,%d] %.4f [%.4f..%.4f] ms\n", sh.name, sh.rows, sh.cols, sp.median, sp.low, sp.high);
    }
  }
  cudaStreamDestroy(stream);
  cudaEventDestroy(t0);
  cudaEventDestroy(t1);
}

// The local time, as nvidia-smi's CSV prints it (2026/12/11 07:05:36.681), to align its samples.
std::string local_time_ms() {
  const auto now = std::chrono::system_clock::now();
  const std::time_t secs = std::chrono::system_clock::to_time_t(now);
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() % 1000;
  std::tm tm{};
#ifdef _WIN32
  localtime_s(&tm, &secs);
#else
  localtime_r(&secs, &tm);
#endif
  char text[40];
  std::strftime(text, sizeof text, "%Y/%m/%d %H:%M:%S", &tm);
  char out[48];
  std::snprintf(out, sizeof out, "%s.%03d", text, static_cast<int>(ms));
  return out;
}

// IGNIS_DENSE_FP8_TIMING=power: GitHub #957's long arms, for the SM clock and the board power each runs at
// (nvidia-smi beside it, its samples aligned by the local times printed). Each arm replays its graph for at
// least 2 s after 1.5 s idle, in the order A B C ... A B C. Round 3 (round 2's grid, stride, balanced and CTA
// sweep measured, not run again): a chunk's five products (each layer's own weights, quantize + the GEMM)
// at 2,048 and 4,096 rows:
//   route     the GEMM on the device's pick (the persistent form's loads as TMA boxes, the default);
//   copies    that on the loader warpgroup's cp.async copies (IGNIS_FP8_W8A8_TMA=0);
//   extra     the copies with ~60 extra loader instructions a stage (PROBE 3, the pick's walk);
//   noload    the pick's walk filling the ring once with the call's codes and then loading nothing (PROBE 1);
//   ceiling   that, storing nothing either (PROBE 2): the multiplying warps' own rate on real operands, at
//             the clock the card holds them at, the limit's clock.
// (Round 3's first session also ran six-bit weights staged and decoded by the loaders: commit 3d66fb12.)
void dense_power(ninfer::DeviceArena &scratch) {
  (void)scratch;
  const int32_t persistent_ctas = persistent_measured_prepare();
  cudaStream_t stream = nullptr;
  cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
  cudaEvent_t t0, t1;
  cuda_ok(cudaEventCreate(&t0), "event");
  cuda_ok(cudaEventCreate(&t1), "event");
  constexpr int32_t kMaxTokens = 4096;
  Device dx(static_cast<std::size_t>(kMaxTokens) * 4096 * 2), xc(static_cast<std::size_t>(kMaxTokens) * 4096),
      xs(static_cast<std::size_t>(kMaxTokens) * 4), dy(static_cast<std::size_t>(kMaxTokens) * 8192 * 2);
  upload(dx, activations(kMaxTokens, 4096, 0x957DU));
  // A chunk's weights, each layer's its own, as dense_timing's CHUNK.
  std::vector<std::unique_ptr<Device>> weights;
  std::vector<std::pair<const DenseShape *, const void *>> calls;
  std::vector<uint8_t> payloads[3];
  for (int sh = 0; sh < 3; ++sh) {
    std::vector<uint8_t> codes;
    std::vector<double> wscale;
    payloads[sh] = fp8_payload(kDenseShapes[sh].rows, kDenseShapes[sh].cols, 0x957CU + static_cast<uint32_t>(sh), codes, wscale);
  }
  for (int layer = 0; layer < 40; ++layer) {
    const bool attention = (layer + 1) % 4 == 0;
    for (int sh : attention ? std::vector<int>{0, 2} : std::vector<int>{0, 1, 2}) {
      weights.push_back(std::make_unique<Device>(payloads[sh].size()));
      upload(*weights.back(), payloads[sh]);
      calls.emplace_back(&kDenseShapes[sh], weights.back()->p);
    }
  }
  const auto graph_of = [&](const std::function<int32_t()> &capture) {
    cudaGraph_t graph = nullptr;
    cuda_ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    const int32_t rc = capture();
    cuda_ok(cudaStreamEndCapture(stream, &graph), "end capture");
    check(rc == 0, "power: the arm captures");
    cudaGraphExec_t exec = nullptr;
    cuda_ok(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    cudaGraphDestroy(graph);
    return exec;
  };
  enum Arm { kRoute, kCopies, kExtra, kNoload, kCeiling, kArms };
  const char *names[kArms] = {"route", "copies", "extra", "noload", "ceiling"};
  const auto chunk_graph = [&](int32_t tokens, int arm) {
    // The copies' arm captured under IGNIS_FP8_W8A8_TMA=0 (read at each launch).
    struct Copies {
      bool on;
      explicit Copies(bool o) : on(o) { if (on) set_environment("IGNIS_FP8_W8A8_TMA", "0"); }
      ~Copies() { if (on) set_environment("IGNIS_FP8_W8A8_TMA", nullptr); }
    } copies(arm == kCopies);
    return graph_of([&] {
      int32_t rc = 0;
      const auto t = static_cast<uint32_t>(tokens);
      const auto scales = static_cast<const float *>(xs.p);
      for (std::size_t i = 0; i < calls.size(); ++i) {
        const auto &c = calls[i];
        const auto rows = static_cast<uint32_t>(c.first->rows), cols = static_cast<uint32_t>(c.first->cols);
        const uint32_t pick = persistent_pick(t, rows, cols, persistent_ctas);
        const bool balanced = pick == IGNIS_IMAGE_TILE_PERSISTENT_BALANCED;
        rc |= ignis_image_quantize_tokens(dx.p, t, cols, xc.p, static_cast<float *>(xs.p), stream);
        switch (arm) {
          case kRoute:
          case kCopies:
            rc |= ignis_image_gemm_w8a8_sized(c.second, rows, cols, xc.p, scales, t, dy.p, 0, IGNIS_IMAGE_TILE_PICK, 0, stream);
            break;
          case kExtra:
            rc |= persistent_measured<3>(c.second, rows, cols, xc.p, scales, t, dy.p, persistent_ctas, balanced, 0, stream);
            break;
          case kNoload:
            rc |= persistent_measured<1>(c.second, rows, cols, xc.p, scales, t, dy.p, persistent_ctas, balanced, 0, stream);
            break;
          default:
            rc |= persistent_measured<2>(c.second, rows, cols, xc.p, scales, t, dy.p, persistent_ctas, balanced, 0, stream);
            break;
        }
      }
      return rc;
    });
  };
  // One arm: 1.5 s idle, then its graph replayed for at least 2 s; the time per replay.
  const auto long_arm = [&](const char *kind, const std::string &name, cudaGraphExec_t exec, double per_replay_flop) {
    cuda_ok(cudaGraphLaunch(exec, stream), "warm-up");
    cuda_ok(cudaStreamSynchronize(stream), "sync");
    cuda_ok(cudaEventRecord(t0, stream), "event");
    cuda_ok(cudaGraphLaunch(exec, stream), "probe");
    cuda_ok(cudaEventRecord(t1, stream), "event");
    cuda_ok(cudaEventSynchronize(t1), "sync");
    float one = 0;
    cuda_ok(cudaEventElapsedTime(&one, t0, t1), "elapsed");
    const int replays = std::max(1, static_cast<int>(std::ceil(2000.0 / std::max(one, 0.001F))));
    std::this_thread::sleep_for(std::chrono::milliseconds(1500));
    const std::string start = local_time_ms();
    cuda_ok(cudaEventRecord(t0, stream), "event");
    for (int i = 0; i < replays; ++i) cuda_ok(cudaGraphLaunch(exec, stream), "launch");
    cuda_ok(cudaEventRecord(t1, stream), "event");
    cuda_ok(cudaEventSynchronize(t1), "sync");
    const std::string end = local_time_ms();
    float elapsed = 0;
    cuda_ok(cudaEventElapsedTime(&elapsed, t0, t1), "elapsed");
    const double ms = elapsed / replays;
    std::printf("  %s %-24s start %s end %s replays %d  %.4f ms a replay  %.1f TFLOPS\n", kind, name.c_str(), start.c_str(),
                end.c_str(), replays, ms, per_replay_flop / (ms * 1e-3) / 1e12);
    std::fflush(stdout);
  };
  for (int32_t tokens : {2048, 4096}) {
    double chunk_flop = 0;
    for (const auto &c : calls) chunk_flop += 2.0 * tokens * c.first->rows * c.first->cols;
    cudaGraphExec_t execs[kArms];
    for (int a = 0; a < kArms; ++a) execs[a] = chunk_graph(tokens, a);
    std::printf("dense products, long arms (power), %d rows, %.4f TFLOP a chunk\n", tokens, chunk_flop / 1e12);
    for (int round = 0; round < 2; ++round) {
      for (int a = 0; a < kArms; ++a) long_arm("POWER", std::string(names[a]) + " " + std::to_string(tokens), execs[a], chunk_flop);
    }
    for (cudaGraphExec_t exec : execs) cudaGraphExecDestroy(exec);
  }
  cudaStreamDestroy(stream);
  cudaEventDestroy(t0);
  cudaEventDestroy(t1);
}

// IGNIS_DENSE_FP8_PROFILE=1: at 2,048 and 4,096 rows, each shape's quantizer, its default-tile GEMM
// and its GEMM on every tile once, ordinary launches, for a profiler.
void dense_profile() {
  const int32_t persistent_ctas = persistent_measured_prepare();
  for (int32_t tokens : {2048, 4096}) {
    for (const DenseShape &shape : kDenseShapes) {
      const auto t = static_cast<uint32_t>(tokens);
      std::vector<uint8_t> codes;
      std::vector<double> wscale;
      const auto payload = fp8_payload(shape.rows, shape.cols, 0x957AU, codes, wscale);
      const auto x = activations(tokens, shape.cols, 0x957BU);
      Device dw(payload.size()), dx(x.size() * 2), xc(static_cast<std::size_t>(tokens) * shape.cols),
          xs(static_cast<std::size_t>(tokens) * 4), dy(static_cast<std::size_t>(tokens) * shape.rows * 2);
      upload(dw, payload);
      upload(dx, x);
      const auto rows = static_cast<uint32_t>(shape.rows), cols = static_cast<uint32_t>(shape.cols);
      auto *scales = static_cast<float *>(xs.p);
      int32_t rc = ignis_image_quantize_tokens(dx.p, t, cols, xc.p, scales, nullptr);
      rc |= ignis_image_gemm_w8a8(dw.p, rows, cols, xc.p, scales, t, dy.p, 0, nullptr);
      for (uint32_t tile = 0; tile < IGNIS_IMAGE_TILE_COUNT; ++tile) {
        rc |= ignis_image_gemm_w8a8_sized(dw.p, rows, cols, xc.p, scales, t, dy.p, 0, tile, 0, nullptr);
      }
      // GitHub #957, round 2: the persistent form's ceilings (round 3: on the pick's walk, the ring filled once;
      // its first session also captured the six-bit form's products: commit 3d66fb12).
      const uint32_t pick = persistent_pick(t, rows, cols, persistent_ctas);
      const bool balanced = pick == IGNIS_IMAGE_TILE_PERSISTENT_BALANCED;
      rc |= persistent_measured<1>(dw.p, rows, cols, xc.p, scales, t, dy.p, persistent_ctas, balanced, 0, nullptr);
      rc |= persistent_measured<2>(dw.p, rows, cols, xc.p, scales, t, dy.p, persistent_ctas, balanced, 0, nullptr);
      check(rc == 0, "profile: every kernel runs");
      cuda_ok(cudaDeviceSynchronize(), "sync");
    }
  }
}

// GitHub #960: the pass's codes and scales of BF16 rows [rows][cols] (ignis_image_quantize_tokens).
struct PassCodes {
  std::vector<uint8_t> codes, scales;  // the scales' bytes
};

PassCodes pass_codes(const void *x, int32_t rows, int32_t cols) {
  Device c(static_cast<std::size_t>(rows) * cols), sc(static_cast<std::size_t>(rows) * 4);
  check(ignis_image_quantize_tokens(x, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), c.p,
                                    static_cast<float *>(sc.p), nullptr) == 0,
        "the pass runs");
  cuda_ok(cudaDeviceSynchronize(), "sync");
  return {bytes_of(c, static_cast<std::size_t>(rows) * cols), bytes_of(sc, static_cast<std::size_t>(rows) * 4)};
}

// GitHub #960: fn_linear on the codes x's producer wrote (the pass's, here), x poisoned, against the
// call that quantizes x, BF16 and fp32 out; FP8, and six-bit staged per call and once.
void linear_codes_case(const DenseShape &shape, int32_t tokens, ninfer::DeviceArena &scratch) {
  const int32_t rows = shape.rows, cols = shape.cols;
  const std::string label = std::string(shape.name) + " on its producer's codes x " + std::to_string(tokens) + " rows";
  std::vector<uint8_t> codes;
  std::vector<double> wscale;
  const auto payload = fp8_payload(rows, cols, 0x960U + static_cast<uint32_t>(rows + cols), codes, wscale);
  const auto x = dense_bits_x(tokens, cols, 0x9600U + static_cast<uint32_t>(tokens));
  const std::size_t outs = static_cast<std::size_t>(tokens) * rows;
  Device dw(payload.size()), form(payload.size()), staged(payload.size()), stage(payload.size()), dx(x.size() * 2),
      bad_x(x.size() * 2), xc(static_cast<std::size_t>(tokens) * cols), xs(static_cast<std::size_t>(tokens) * 4),
      want(outs * 4), got(outs * 4);
  upload(dw, payload);
  upload(form, payload);
  upload(dx, x);
  cuda_ok(cudaMemset(bad_x.p, 0xFF, x.size() * 2), "poison");
  uint64_t unheld = 0;
  check(ignis_f6_rewrite(form.p, rows, cols, &unheld) == 0 && unheld == 0, label + ": the six-bit form");
  check(ignis_f6_to_fp8(form.p, rows, cols, staged.p, nullptr) == 0, label + ": the six-bit codes staged");
  check(ignis_image_quantize_tokens(dx.p, static_cast<uint32_t>(tokens), static_cast<uint32_t>(cols), xc.p,
                                    static_cast<float *>(xs.p), nullptr) == 0,
        label + ": the pass runs");
  cuda_ok(cudaDeviceSynchronize(), "sync");
  fn::Fp8Activations given;
  given.codes = static_cast<uint8_t *>(xc.p);
  given.scales = static_cast<float *>(xs.p);
  given.cols = cols;
  fn::Linear fp8{dw.p, rows, cols, fn::WeightFormat::Fp8RowScale};
  fn::Linear per_call{form.p, rows, cols, fn::WeightFormat::F6RowScale};
  per_call.stage = stage.p;
  fn::Linear once{form.p, rows, cols, fn::WeightFormat::F6RowScale};
  once.staged = staged.p;
  for (const fn::Linear *w : {&fp8, &per_call, &once}) {
    const char *form_name = w == &fp8 ? " (FP8)" : w == &per_call ? " (six-bit, staged per call)" : " (six-bit, staged once)";
    for (const bool y_f32 : {false, true}) {
      const std::size_t bytes = outs * (y_f32 ? 4 : 2);
      const std::string at = label + form_name + (y_f32 ? ", fp32 out" : ", BF16 out");
      cuda_ok(cudaMemset(want.p, 0xEE, bytes), "poison");
      check(fn::fn_linear(*w, dx.p, tokens, want.p, y_f32, scratch, nullptr, 0, true) == 0,
            at + ": the call quantizing x runs: " + fn::fn_last_error());
      cuda_ok(cudaMemset(got.p, 0xFF, bytes), "poison");
      check(fn::fn_linear(*w, bad_x.p, tokens, got.p, y_f32, scratch, nullptr, 0, true, &given) == 0,
            at + ": the call on the producer's codes runs: " + fn::fn_last_error());
      cuda_ok(cudaDeviceSynchronize(), "sync");
      check(bytes_of(got, bytes) == bytes_of(want, bytes), at + ": the bytes of the call quantizing x, x not read");
      check(scratch.used() == 0, at + ": the call's scratch is its own scope's");
    }
  }
  // Codes of another width are not this matrix's input's: it quantizes x.
  fn::Fp8Activations other = given;
  other.cols = cols + 64;
  cuda_ok(cudaMemset(got.p, 0xFF, outs * 2), "poison");
  check(fn::fn_linear(fp8, dx.p, tokens, got.p, false, scratch, nullptr, 0, true, &other) == 0,
        label + ": a call naming codes of another width runs: " + fn::fn_last_error());
  check(fn::fn_linear(fp8, dx.p, tokens, want.p, false, scratch, nullptr, 0, true) == 0, label + ": the call runs");
  cuda_ok(cudaDeviceSynchronize(), "sync");
  check(bytes_of(got, outs * 2) == bytes_of(want, outs * 2), label + ": codes of another width are not read");
}

// Edge rows of a producer's output: 0 all zero, 1 below the smallest amax, 2 a NaN, 3 an Inf (by `edge`,
// which writes row r's values).
template <class Edge> void edge_rows(std::vector<uint16_t> &v, int32_t rows, int32_t cols, Edge edge) {
  for (int32_t r = 0; r < std::min(rows, 4); ++r) edge(r, &v[static_cast<std::size_t>(r) * cols]);
}

constexpr float kEps = 1e-6F;

// GitHub #960: the GDN's gated norm writing the out projection's codes (gdn::gated_norm with codes, a
// row a CTA) against the norm before it (one warp a head) then the pass.
void gated_norm_codes_case(int32_t value_heads, int32_t rows) {
  const int32_t width = fn::gdn::value_width(value_heads);
  const std::string label = "gated norm codes, " + std::to_string(value_heads) + " value heads x " + std::to_string(rows) + " rows";
  auto o = activations(rows, width, 0x9601U + static_cast<uint32_t>(rows));
  auto z = activations(rows, width, 0x9602U + static_cast<uint32_t>(rows));
  const auto weight = activations(1, fn::gdn::kHeadDim, 0x9603U);
  // o zero (the values zero); z of -87 (the gate ~2^-126: the values below the smallest amax); a NaN in
  // o; an Inf in o (its head NaN and zeros).
  edge_rows(o, rows, width, [&](int32_t r, uint16_t *row) {
    if (r == 0) std::fill(row, row + width, 0);
    if (r == 2) row[300] = 0x7FC0;
    if (r == 3) row[129] = 0x7F80;
  });
  edge_rows(z, rows, width, [&](int32_t r, uint16_t *row) {
    if (r == 1) std::fill(row, row + width, bf16_bits(-87.0F));
  });
  const std::size_t n = static_cast<std::size_t>(rows) * width;
  Device d_o(n * 2), d_z(n * 2), d_w(weight.size() * 2), before(n * 2), now(n * 2), c(n), sc(static_cast<std::size_t>(rows) * 4),
      c2(n), sc2(static_cast<std::size_t>(rows) * 4);
  upload(d_o, o);
  upload(d_z, z);
  upload(d_w, weight);
  cuda_ok(cudaMemset(before.p, 0xEE, n * 2), "poison");
  cuda_ok(cudaMemset(now.p, 0xFF, n * 2), "poison");
  cuda_ok(cudaMemset(c.p, 0x5A, n), "poison");
  cuda_ok(cudaMemset(c2.p, 0x5A, n), "poison");
  fn::Fp8Activations codes{static_cast<uint8_t *>(c.p), static_cast<float *>(sc.p), width};
  fn::Fp8Activations codes_only{static_cast<uint8_t *>(c2.p), static_cast<float *>(sc2.p), width};
  check(fn::gdn::gated_norm(value_heads, d_o.p, d_z.p, d_w.p, kEps, rows, before.p, nullptr, nullptr) == 0 &&
            fn::gdn::gated_norm(value_heads, d_o.p, d_z.p, d_w.p, kEps, rows, now.p, &codes, nullptr) == 0 &&
            fn::gdn::gated_norm(value_heads, d_o.p, d_z.p, d_w.p, kEps, rows, nullptr, &codes_only, nullptr) == 0,
        label + ": runs: " + fn::fn_last_error());
  cuda_ok(cudaDeviceSynchronize(), "sync");
  check(bytes_of(now, n * 2) == bytes_of(before, n * 2), label + ": the values are the norm of before's, byte for byte");
  const PassCodes want = pass_codes(before.p, rows, width);
  check(bytes_of(c, n) == want.codes && bytes_of(sc, static_cast<std::size_t>(rows) * 4) == want.scales,
        label + ": the codes and scales are the pass's of those values, byte for byte");
  check(bytes_of(c2, n) == want.codes && bytes_of(sc2, static_cast<std::size_t>(rows) * 4) == want.scales,
        label + ": with no BF16 values written, the same codes and scales");
  check(fn::gdn::gated_norm(value_heads, d_o.p, d_z.p, d_w.p, kEps, rows, nullptr, nullptr, nullptr) != 0 &&
            fn::gdn::gated_norm(40, d_o.p, d_z.p, d_w.p, kEps, rows, now.p, nullptr, nullptr) != 0,
        label + ": refuses no output and another head count");
}

// GitHub #960: the attention's output gate writing the o projection's codes (qsa::gate with codes, a row
// a CTA) against the gate before it then the pass.
void gate_codes_case(int32_t q_heads, int32_t rows) {
  const int32_t width = fn::qsa::out_width(q_heads), gates = fn::qsa::q_proj_width(q_heads);
  const std::string label = "attention gate codes, " + std::to_string(q_heads) + " query heads x " + std::to_string(rows) + " rows";
  fn::Geometry g;
  g.q_heads = q_heads;
  fn::Batch batch;
  batch.lanes = 1;
  batch.tokens = rows;
  auto out = activations(rows, width, 0x9604U + static_cast<uint32_t>(rows));
  auto qg = activations(rows, gates, 0x9605U + static_cast<uint32_t>(rows));
  edge_rows(out, rows, width, [&](int32_t r, uint16_t *row) {
    if (r == 0) std::fill(row, row + width, 0);
    if (r == 2) row[777] = 0x7FC0;
    if (r == 3) row[5] = 0x7F80;
  });
  // Row 1's gates of -87: bf16(sigmoid) ~2^-126, its values below the smallest amax.
  edge_rows(qg, rows, gates, [&](int32_t r, uint16_t *row) {
    if (r == 1) std::fill(row, row + gates, bf16_bits(-87.0F));
  });
  const std::size_t n = static_cast<std::size_t>(rows) * width;
  Device d_qg(qg.size() * 2), before(n * 2), now(n * 2), kept(n * 2), c(n), sc(static_cast<std::size_t>(rows) * 4), c2(n),
      sc2(static_cast<std::size_t>(rows) * 4);
  upload(d_qg, qg);
  upload(before, out);
  upload(now, out);
  upload(kept, out);
  cuda_ok(cudaMemset(c.p, 0x5A, n), "poison");
  cuda_ok(cudaMemset(c2.p, 0x5A, n), "poison");
  fn::Fp8Activations codes{static_cast<uint8_t *>(c.p), static_cast<float *>(sc.p), width};
  fn::Fp8Activations codes_only{static_cast<uint8_t *>(c2.p), static_cast<float *>(sc2.p), width};
  const auto *qgp = static_cast<const __nv_bfloat16 *>(d_qg.p);
  check(fn::qsa::gate(g, batch, qgp, static_cast<__nv_bfloat16 *>(before.p), nullptr) == nullptr &&
            fn::qsa::gate(g, batch, qgp, static_cast<__nv_bfloat16 *>(now.p), nullptr, &codes, true) == nullptr &&
            fn::qsa::gate(g, batch, qgp, static_cast<__nv_bfloat16 *>(kept.p), nullptr, &codes_only, false) == nullptr,
        label + ": runs");
  cuda_ok(cudaDeviceSynchronize(), "sync");
  check(bytes_of(now, n * 2) == bytes_of(before, n * 2), label + ": the values are the gate of before's, byte for byte");
  const PassCodes want = pass_codes(before.p, rows, width);
  check(bytes_of(c, n) == want.codes && bytes_of(sc, static_cast<std::size_t>(rows) * 4) == want.scales,
        label + ": the codes and scales are the pass's of those values, byte for byte");
  check(bytes_of(c2, n) == want.codes && bytes_of(sc2, static_cast<std::size_t>(rows) * 4) == want.scales,
        label + ": without keep, the same codes and scales");
  std::vector<uint8_t> out_bytes(n * 2);
  std::memcpy(out_bytes.data(), out.data(), n * 2);
  check(bytes_of(kept, n * 2) == out_bytes, label + ": without keep, out is as it was");
  fn::Fp8Activations narrow = codes;
  narrow.cols = width - 64;
  check(fn::qsa::gate(g, batch, qgp, static_cast<__nv_bfloat16 *>(now.p), nullptr, &narrow, false) != nullptr,
        label + ": refuses codes of another width");
}

// GitHub #960's timed session: the producers' inputs and outputs at Qwen4-35B-A3B's shapes (hidden 2,048,
// rank 256, 32 GDN value heads, 16 query heads) for up to `rows` rows (the up product's in waves of 1,024).
constexpr int32_t kWave = 1024, kHcRank = 256, kQwen4Hidden = 2048, kValueWidth = 4096, kOutWidth = 4096;

struct HcUp {
  std::vector<uint8_t> payload;  // mix_up [4 x hidden][rank]
  const void *scales_of(const void *codes) const {
    return static_cast<const uint8_t *>(codes) + (static_cast<std::size_t>(4) * kQwen4Hidden * kHcRank + 255) / 256 * 256;
  }
};

struct ProducerBuffers {
  int32_t rows;
  Device act, normed, part, x, inj, x_codes, x_scales, o, z, split, n_codes, n_scales, qg, att, g_codes, g_scales, norm_w,
      partials;
  explicit ProducerBuffers(int32_t r)
      : rows(r), act(static_cast<std::size_t>(kWave) * kHcRank * 2), normed(static_cast<std::size_t>(kWave) * 4 * kQwen4Hidden * 2),
        part(static_cast<std::size_t>(kWave) * 16 * 4), x(static_cast<std::size_t>(r) * kQwen4Hidden * 2),
        inj(static_cast<std::size_t>(r) * 4 * 4), x_codes(static_cast<std::size_t>(r) * kQwen4Hidden),
        x_scales(static_cast<std::size_t>(r) * 4), o(static_cast<std::size_t>(r) * kValueWidth * 2),
        z(static_cast<std::size_t>(r) * kValueWidth * 2), split(static_cast<std::size_t>(r) * kValueWidth * 2),
        n_codes(static_cast<std::size_t>(r) * kValueWidth), n_scales(static_cast<std::size_t>(r) * 4),
        qg(static_cast<std::size_t>(r) * 2 * kOutWidth * 2), att(static_cast<std::size_t>(r) * kOutWidth * 2),
        g_codes(static_cast<std::size_t>(r) * kOutWidth), g_scales(static_cast<std::size_t>(r) * 4), norm_w(128 * 2),
        partials(static_cast<std::size_t>(1024) * 64 * 4) {
    upload(act, activations(kWave, kHcRank, 0x960AU));
    upload(normed, activations(kWave, 4 * kQwen4Hidden, 0x960BU));
    cuda_ok(cudaMemset(part.p, 0, static_cast<std::size_t>(kWave) * 16 * 4), "zero");
    upload(o, activations(r, kValueWidth, 0x960CU));
    upload(z, activations(r, kValueWidth, 0x960DU));
    upload(qg, activations(r, 2 * kOutWidth, 0x960EU));
    upload(att, activations(r, kOutWidth, 0x960FU));
    upload(norm_w, activations(1, 128, 0x9610U));
  }
};

// One 1,024-row wave (or the call's last rows from `first`) of the up product on `w_codes`, with x's codes
// into `codes` (null: none), over `groups` CTAs a row tile (0: the device's plan).
int32_t up_wave(ProducerBuffers &b, const void *w_codes, const HcUp &hc, int32_t first, int32_t rows,
                const fn::Fp8Activations *codes, cudaStream_t stream, int32_t groups = 0) {
  namespace h8 = fn::hc_prompt8;
  h8::Up u;
  u.act = static_cast<const __nv_bfloat16 *>(b.act.p);
  u.rows = rows;
  u.hidden = kQwen4Hidden;
  u.rank = kHcRank;
  u.w_codes = static_cast<const uint8_t *>(w_codes);
  u.w_scales = hc.scales_of(w_codes);
  u.normed = static_cast<const __nv_bfloat16 *>(b.normed.p);
  u.inject_part = static_cast<const float *>(b.part.p);
  u.x = static_cast<__nv_bfloat16 *>(b.x.p) + static_cast<std::size_t>(first) * kQwen4Hidden;
  u.inj = static_cast<float *>(b.inj.p) + static_cast<std::size_t>(first) * 4;
  u.groups = groups;
  if (codes != nullptr) {
    u.x_codes = codes->codes + static_cast<std::size_t>(first) * kQwen4Hidden;
    u.x_scales = codes->scales + first;
    u.x_partials = static_cast<float *>(b.partials.p);
    u.x_partial_bytes = static_cast<std::size_t>(1024) * 64 * 4;
  }
  return h8::launch_up(fn::PromptEightBit::Fp8, u, stream) ? 0 : -1;
}

// A mix's up product over `rows` rows in waves.
int32_t up_mix(ProducerBuffers &b, const void *w_codes, const HcUp &hc, int32_t rows, const fn::Fp8Activations *codes,
               cudaStream_t stream) {
  int32_t rc = 0;
  for (int32_t first = 0; first < rows; first += kWave) rc |= up_wave(b, w_codes, hc, first, std::min(kWave, rows - first), codes, stream);
  return rc;
}

// The kernel nodes of a graph.
int graph_kernels(cudaGraph_t graph) {
  std::size_t count = 0;
  cuda_ok(cudaGraphGetNodes(graph, nullptr, &count), "nodes");
  std::vector<cudaGraphNode_t> nodes(count);
  cuda_ok(cudaGraphGetNodes(graph, nodes.data(), &count), "nodes");
  int kernels = 0;
  for (cudaGraphNode_t node : nodes) {
    cudaGraphNodeType type;
    cuda_ok(cudaGraphNodeGetType(node, &type), "node type");
    kernels += type == cudaGraphNodeTypeKernel ? 1 : 0;
  }
  return kernels;
}

// IGNIS_PRODUCER_CODES_TIMING=1: GitHub #960's timed session (ms, median [min..max] of five interleaved
// repeats, each arm a CUDA graph):
//   UP     one 1,024-row wave of the 8-bit up product (each call's weights the next of a ring twice the
//          L2): without x's codes, with them, and the pass they replace (ignis_image_quantize_tokens of x);
//          and both on 4 CTAs a row tile, a 36-SM card's plan at that wave (each CTA's run 16 tiles);
//   NORM   the GDN's gated norm at a chunk's rows: the norm before (one warp a head, BF16 out), the codes
//          form (a row a CTA, codes out), the pass on its output;
//   GATE   the attention's output gate at a chunk's rows: the gate before (in place), the codes form,
//          the pass;
//   CHUNK  a chunk's producers and every product that reads their codes, a prompt's 40 layers in order
//          (30 GDN layers: the mix's up, qkv, z, the gated norm, out; 10 attention layers: the mix's up,
//          q, the gate, o; 40 MoE mixes' up and shared experts), each layer's weights its own: before (the
//          passes), now (the producers' codes), now with x's codes from the GDN layers' mixes alone
//          (the attention layers' query and the shared experts quantizing x themselves), and now with
//          the gated norm's and the gate's codes alone (every product of x quantizing it), each graph's
//          launches.
void producer_timing() {
  cudaEvent_t t0, t1;
  cuda_ok(cudaEventCreate(&t0), "event");
  cuda_ok(cudaEventCreate(&t1), "event");
  cudaStream_t stream = nullptr;
  cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  const int l2 = device_l2_bytes();
  std::printf("producers' codes (GitHub #960), %u SMs, %d-byte L2\n", device_sms(), l2);
  constexpr int kReps = 5;
  HcUp hc;
  std::vector<uint8_t> hc_codes;
  std::vector<double> hc_scales;
  hc.payload = fp8_payload(4 * kQwen4Hidden, kHcRank, 0x9611U, hc_codes, hc_scales);
  const int hc_ring = std::max(2, static_cast<int>(2 * static_cast<std::size_t>(l2) / hc.payload.size()) + 1);
  const WeightRing up_ring(hc.payload, hc_ring);
  const auto report = [](const char *what, int32_t rows, std::vector<double> *ms, const char *const *names, int arms) {
    std::printf("  %-5s %5d", what, rows);
    for (int a = 0; a < arms; ++a) {
      const Spread sp = spread_of(ms[a]);
      std::printf("  [%s] %.4f [%.4f..%.4f]", names[a], sp.median, sp.low, sp.high);
    }
    std::printf("\n");
  };
  {
    ProducerBuffers b(kWave);
    fn::Fp8Activations xa{static_cast<uint8_t *>(b.x_codes.p), static_cast<float *>(b.x_scales.p), kQwen4Hidden};
    // The codes kernels' CTAs an SM, as codes_fit reads them: two (a grid of 340 fits, 341 does not) or fewer.
    std::printf("  the up kernels with x's codes: a grid of 340 CTAs %s, of 341 %s (%u SMs)\n",
                fn::hc_prompt8::codes_fit(64, kQwen4Hidden, 340) ? "fits" : "does not fit",
                fn::hc_prompt8::codes_fit(64, kQwen4Hidden, 341) ? "fits" : "does not fit", device_sms());
    int call = 0;
    std::vector<double> ms[5];
    for (int r = 0; r < kReps; ++r) {
      ms[0].push_back(graph_ms(stream, t0, t1, [&] { return up_wave(b, up_ring.at(call++), hc, 0, kWave, nullptr, stream); }));
      ms[1].push_back(graph_ms(stream, t0, t1, [&] { return up_wave(b, up_ring.at(call++), hc, 0, kWave, &xa, stream); }));
      ms[2].push_back(graph_ms(stream, t0, t1, [&] {
        return ignis_image_quantize_tokens(b.x.p, kWave, kQwen4Hidden, xa.codes, xa.scales, stream);
      }));
      ms[3].push_back(graph_ms(stream, t0, t1, [&] { return up_wave(b, up_ring.at(call++), hc, 0, kWave, nullptr, stream, 4); }));
      ms[4].push_back(graph_ms(stream, t0, t1, [&] { return up_wave(b, up_ring.at(call++), hc, 0, kWave, &xa, stream, 4); }));
    }
    const char *names[5] = {"up", "up+codes", "pass x", "up 4 CTAs", "up+codes 4 CTAs"};
    report("UP", kWave, ms, names, 5);
  }
  for (int32_t rows : {2048, 4096}) {
    ProducerBuffers b(rows);
    fn::Fp8Activations nc{static_cast<uint8_t *>(b.n_codes.p), static_cast<float *>(b.n_scales.p), kValueWidth};
    fn::Fp8Activations gc{static_cast<uint8_t *>(b.g_codes.p), static_cast<float *>(b.g_scales.p), kOutWidth};
    fn::Geometry g;
    g.q_heads = fn::kQwen4Heads.q_heads;
    fn::Batch batch;
    batch.lanes = 1;
    batch.tokens = rows;
    const auto *qg = static_cast<const __nv_bfloat16 *>(b.qg.p);
    auto *att = static_cast<__nv_bfloat16 *>(b.att.p);
    std::vector<double> norm[3], gate[3];
    for (int r = 0; r < kReps; ++r) {
      norm[0].push_back(graph_ms(stream, t0, t1, [&] {
        return fn::gdn::gated_norm(32, b.o.p, b.z.p, b.norm_w.p, kEps, rows, b.split.p, nullptr, stream);
      }));
      norm[1].push_back(graph_ms(stream, t0, t1, [&] {
        return fn::gdn::gated_norm(32, b.o.p, b.z.p, b.norm_w.p, kEps, rows, nullptr, &nc, stream);
      }));
      norm[2].push_back(graph_ms(stream, t0, t1, [&] {
        return ignis_image_quantize_tokens(b.split.p, static_cast<uint32_t>(rows), kValueWidth, nc.codes, nc.scales, stream);
      }));
      gate[0].push_back(graph_ms(stream, t0, t1, [&] { return fn::qsa::gate(g, batch, qg, att, stream) == nullptr ? 0 : -1; }));
      gate[1].push_back(graph_ms(stream, t0, t1, [&] {
        return fn::qsa::gate(g, batch, qg, att, stream, &gc, false) == nullptr ? 0 : -1;
      }));
      gate[2].push_back(graph_ms(stream, t0, t1, [&] {
        return ignis_image_quantize_tokens(att, static_cast<uint32_t>(rows), kOutWidth, gc.codes, gc.scales, stream);
      }));
    }
    const char *norm_names[3] = {"norm", "norm+codes", "pass out"};
    const char *gate_names[3] = {"gate", "gate+codes", "pass o"};
    report("NORM", rows, norm, norm_names, 3);
    report("GATE", rows, gate, gate_names, 3);
  }
  // CHUNK: each layer's weights its own.
  {
    std::vector<uint8_t> codes;
    std::vector<double> scales;
    const auto qkv = fp8_payload(8192, kQwen4Hidden, 0x9612U, codes, scales);
    const auto z = fp8_payload(kValueWidth, kQwen4Hidden, 0x9613U, codes, scales);
    const auto out = fp8_payload(kQwen4Hidden, kValueWidth, 0x9614U, codes, scales);
    const auto sg = fp8_payload(kSharedInter, kSharedHidden, 0x9615U, codes, scales);
    const auto su = fp8_payload(kSharedInter, kSharedHidden, 0x9616U, codes, scales);
    const auto sd = fp8_payload(kSharedHidden, kSharedInter, 0x9617U, codes, scales);
    struct Layer {
      bool attention;
      std::unique_ptr<Device> up_attn, up_mlp, in, z, out, gate, up, down;
    };
    std::vector<Layer> layers;
    const auto copy = [](const std::vector<uint8_t> &payload) {
      auto d = std::make_unique<Device>(payload.size());
      upload(*d, payload);
      return d;
    };
    for (int l = 0; l < 40; ++l) {
      Layer layer;
      layer.attention = (l + 1) % 4 == 0;
      layer.up_attn = copy(hc.payload);
      layer.up_mlp = copy(hc.payload);
      layer.in = copy(qkv);  // the GDN's qkv, or the attention's query: [8,192][2,048] both
      if (!layer.attention) layer.z = copy(z);
      layer.out = copy(out);  // the GDN's out, or the attention's o: [2,048][4,096] both
      layer.gate = copy(sg);
      layer.up = copy(su);
      layer.down = copy(sd);
      layers.push_back(std::move(layer));
    }
    ninfer::DeviceArena arena(fn::fp8_activation_bytes(4096, 4096) + 4096);
    for (int32_t rows : {2048, 4096}) {
      ProducerBuffers b(rows);
      Device y_in(static_cast<std::size_t>(rows) * 8192 * 2), y_z(static_cast<std::size_t>(rows) * kValueWidth * 2),
          y_out(static_cast<std::size_t>(rows) * kQwen4Hidden * 2), ws(fn::shared_fp8_bytes(rows, kSharedHidden, kSharedInter)),
          h(static_cast<std::size_t>(rows) * kSharedInter * 2), shared(static_cast<std::size_t>(rows) * kSharedHidden * 4);
      const fn::Fp8Activations xa = fn::shared_fp8_x(ws.p, rows, kQwen4Hidden);
      fn::Fp8Activations nc{static_cast<uint8_t *>(b.n_codes.p), static_cast<float *>(b.n_scales.p), kValueWidth};
      fn::Fp8Activations gc{static_cast<uint8_t *>(b.g_codes.p), static_cast<float *>(b.g_scales.p), kOutWidth};
      fn::Geometry g;
      g.q_heads = fn::kQwen4Heads.q_heads;
      fn::Batch batch;
      batch.lanes = 1;
      batch.tokens = rows;
      // The chunk: before (arm 0), now (1), now with x's codes from the GDN layers' mixes alone (2), now
      // with no x codes (3).
      const auto chunk = [&](int arm) {
        int32_t rc = 0;
        const bool now = arm != 0;
        for (const Layer &layer : layers) {
          const fn::Fp8Activations *x_codes = arm == 1 || (arm == 2 && !layer.attention) ? &xa : nullptr;
          rc |= up_mix(b, layer.up_attn->p, hc, rows, x_codes, stream);
          const fn::Linear in{layer.in->p, 8192, kQwen4Hidden, fn::WeightFormat::Fp8RowScale};
          const fn::Linear out_w{layer.out->p, kQwen4Hidden, kOutWidth, fn::WeightFormat::Fp8RowScale};
          rc |= fn::fn_linear(in, b.x.p, rows, y_in.p, false, arena, stream, 0, true, x_codes);
          if (!layer.attention) {
            const fn::Linear zw{layer.z->p, kValueWidth, kQwen4Hidden, fn::WeightFormat::Fp8RowScale};
            rc |= fn::fn_linear(zw, b.x.p, rows, y_z.p, false, arena, stream, 0, true, x_codes);
            rc |= fn::gdn::gated_norm(32, b.o.p, b.z.p, b.norm_w.p, kEps, rows, now ? nullptr : b.split.p, now ? &nc : nullptr,
                                      stream);
            rc |= fn::fn_linear(out_w, b.split.p, rows, y_out.p, false, arena, stream, 0, true, now ? &nc : nullptr);
          } else {
            rc |= fn::qsa::gate(g, batch, static_cast<const __nv_bfloat16 *>(y_in.p), static_cast<__nv_bfloat16 *>(b.att.p),
                                stream, now ? &gc : nullptr, false) == nullptr
                      ? 0
                      : -1;
            rc |= fn::fn_linear(out_w, b.att.p, rows, y_out.p, false, arena, stream, 0, true, now ? &gc : nullptr);
          }
          const fn::Fp8Activations *mlp_codes = arm == 1 ? &xa : nullptr;
          rc |= up_mix(b, layer.up_mlp->p, hc, rows, mlp_codes, stream);
          rc |= fn::fn_shared_expert_fp8(layer.gate->p, layer.up->p, layer.down->p, kSharedHidden, kSharedInter, b.x.p, rows,
                                         ws.p, h.p, static_cast<float *>(shared.p), stream, mlp_codes != nullptr);
        }
        return rc;
      };
      int kernels[4] = {};
      std::vector<double> ms[4];
      for (int r = 0; r < kReps; ++r) {
        for (int now = 0; now < 4; ++now) {
          cudaGraph_t graph = nullptr;
          cuda_ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
          const int32_t rc = chunk(now);
          cuda_ok(cudaStreamEndCapture(stream, &graph), "end capture");
          check(rc == 0, std::string("timing: the chunk captures: ") + fn::fn_last_error());
          kernels[now] = graph_kernels(graph);
          cudaGraphExec_t exec = nullptr;
          cuda_ok(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
          cuda_ok(cudaGraphLaunch(exec, stream), "warm-up");
          cuda_ok(cudaStreamSynchronize(stream), "sync");
          constexpr int kLaunches = 3;
          cuda_ok(cudaEventRecord(t0, stream), "event");
          for (int i = 0; i < kLaunches; ++i) cuda_ok(cudaGraphLaunch(exec, stream), "launch");
          cuda_ok(cudaEventRecord(t1, stream), "event");
          cuda_ok(cudaEventSynchronize(t1), "sync");
          float elapsed = 0;
          cuda_ok(cudaEventElapsedTime(&elapsed, t0, t1), "elapsed");
          cudaGraphExecDestroy(exec);
          cudaGraphDestroy(graph);
          ms[now].push_back(elapsed / kLaunches);
        }
      }
      const Spread before = spread_of(ms[0]), now = spread_of(ms[1]), gdn = spread_of(ms[2]), none = spread_of(ms[3]);
      std::printf("  CHUNK %5d rows, 40 layers: before %.3f [%.3f..%.3f] ms, %d launches; now %.3f [%.3f..%.3f] ms, %d "
                  "launches; x codes from the GDN mixes alone %.3f [%.3f..%.3f] ms, %d launches; no x codes %.3f "
                  "[%.3f..%.3f] ms, %d launches\n",
                  rows, before.median, before.low, before.high, kernels[0], now.median, now.low, now.high, kernels[1],
                  gdn.median, gdn.low, gdn.high, kernels[2], none.median, none.low, none.high, kernels[3]);
    }
  }
  cudaStreamDestroy(stream);
  cudaEventDestroy(t0);
  cudaEventDestroy(t1);
}

// IGNIS_PRODUCER_CODES_PROFILE=1: at 2,048 rows, each producer with and without its codes and its pass
// once, ordinary launches, for a profiler.
void producer_profile() {
  constexpr int32_t rows = 2048;
  HcUp hc;
  std::vector<uint8_t> hc_codes;
  std::vector<double> hc_scales;
  hc.payload = fp8_payload(4 * kQwen4Hidden, kHcRank, 0x9611U, hc_codes, hc_scales);
  Device w(hc.payload.size());
  upload(w, hc.payload);
  ProducerBuffers b(rows);
  fn::Fp8Activations xa{static_cast<uint8_t *>(b.x_codes.p), static_cast<float *>(b.x_scales.p), kQwen4Hidden};
  fn::Fp8Activations nc{static_cast<uint8_t *>(b.n_codes.p), static_cast<float *>(b.n_scales.p), kValueWidth};
  fn::Fp8Activations gc{static_cast<uint8_t *>(b.g_codes.p), static_cast<float *>(b.g_scales.p), kOutWidth};
  fn::Geometry g;
  g.q_heads = fn::kQwen4Heads.q_heads;
  fn::Batch batch;
  batch.lanes = 1;
  batch.tokens = rows;
  int32_t rc = up_wave(b, w.p, hc, 0, kWave, nullptr, nullptr);
  rc |= up_wave(b, w.p, hc, 0, kWave, &xa, nullptr);
  rc |= ignis_image_quantize_tokens(b.x.p, kWave, kQwen4Hidden, xa.codes, xa.scales, nullptr);
  rc |= fn::gdn::gated_norm(32, b.o.p, b.z.p, b.norm_w.p, kEps, rows, b.split.p, nullptr, nullptr);
  rc |= fn::gdn::gated_norm(32, b.o.p, b.z.p, b.norm_w.p, kEps, rows, nullptr, &nc, nullptr);
  rc |= ignis_image_quantize_tokens(b.split.p, rows, kValueWidth, nc.codes, nc.scales, nullptr);
  rc |= fn::qsa::gate(g, batch, static_cast<const __nv_bfloat16 *>(b.qg.p), static_cast<__nv_bfloat16 *>(b.att.p), nullptr) ==
                nullptr
            ? 0
            : -1;
  rc |= fn::qsa::gate(g, batch, static_cast<const __nv_bfloat16 *>(b.qg.p), static_cast<__nv_bfloat16 *>(b.att.p), nullptr, &gc,
                      false) == nullptr
            ? 0
            : -1;
  rc |= ignis_image_quantize_tokens(b.att.p, rows, kOutWidth, gc.codes, gc.scales, nullptr);
  check(rc == 0, "profile: every producer runs");
  cuda_ok(cudaDeviceSynchronize(), "sync");
}

}  // namespace

int main() {
  int devices = 0;
  cuda_ok(cudaGetDeviceCount(&devices), "cudaGetDeviceCount");
  if (devices == 0) {
    std::fprintf(stderr, "FATAL: no CUDA device\n");
    return 1;
  }
  if (ignis_fp8_linear_prepare() != 0) {
    std::fprintf(stderr, "FATAL: ignis_fp8_linear_prepare: %s\n", ignis_fp8_linear_last_error());
    return 1;
  }
  if (ignis_image_gemm_prepare() != 0) {
    std::fprintf(stderr, "FATAL: ignis_image_gemm_prepare: %s\n", ignis_image_gemm_last_error());
    return 1;
  }
  // GitHub #960: the producers' codes, alone.
  const char *producer_timing_mode = std::getenv("IGNIS_PRODUCER_CODES_TIMING");
  const char *producer_profile_mode = std::getenv("IGNIS_PRODUCER_CODES_PROFILE");
  const bool producer_timed = producer_timing_mode != nullptr && producer_timing_mode[0] == '1';
  const bool producer_profiled = producer_profile_mode != nullptr && producer_profile_mode[0] == '1';
  if (producer_timed || producer_profiled) {
    if (!fn::fn_hc_prepare_eight_bit(fn::PromptEightBit::Fp8)) {
      std::fprintf(stderr, "FATAL: the 8-bit up product has no FP8 image on this device\n");
      return 1;
    }
    if (producer_profiled) producer_profile();
    if (producer_timed) producer_timing();
    std::printf("flash-next prompt FP8 test: measurement mode (%d check(s) failed)\n", g_failed);
    return g_failed == 0 ? 0 : 1;
  }
  // The measurement modes run alone: the suite is not run again beside them.
  // GitHub #957: the five dense products' (an arena for a call of 16,384 rows of 4,096 inputs).
  const char *dense_profile_mode = std::getenv("IGNIS_DENSE_FP8_PROFILE");
  const char *dense_timing_mode = std::getenv("IGNIS_DENSE_FP8_TIMING");
  const bool dense_chunk = dense_timing_mode != nullptr && std::string(dense_timing_mode) == "chunk";
  const bool dense_power_mode = dense_timing_mode != nullptr && std::string(dense_timing_mode) == "power";
  const bool dense_measured = (dense_profile_mode != nullptr && dense_profile_mode[0] == '1') ||
                              (dense_timing_mode != nullptr && dense_timing_mode[0] == '1') || dense_chunk ||
                              dense_power_mode;
  if (dense_measured) {
    ninfer::DeviceArena wide(fn::fp8_activation_bytes(16384, 4096) + 4096);
    if (dense_profile_mode != nullptr && dense_profile_mode[0] == '1') dense_profile();
    if ((dense_timing_mode != nullptr && dense_timing_mode[0] == '1') || dense_chunk) dense_timing(wide, dense_chunk);
    if (dense_power_mode) dense_power(wide);
  }
  // With a dense mode, a shared expert's runs in the same invocation (one timed session).
  const char *profile = std::getenv("IGNIS_SHARED_FP8_PROFILE");
  const char *timing = std::getenv("IGNIS_SHARED_FP8_TIMING");
  if (dense_measured && !((profile != nullptr && profile[0] == '1') || (timing != nullptr && timing[0] != '\0'))) {
    std::printf("flash-next prompt FP8 test: measurement mode (%d check(s) failed)\n", g_failed);
    return g_failed == 0 ? 0 : 1;
  }
  if ((profile != nullptr && profile[0] == '1') || (timing != nullptr && (timing[0] == '1' || std::string(timing) == "pdl"))) {
    const auto fixture = make_shared_fixture();
    if (profile != nullptr && profile[0] == '1') shared_profile(*fixture);
    if (timing != nullptr && timing[0] == '1') shared_timing(*fixture);
    if (timing != nullptr && std::string(timing) == "pdl") shared_pdl_timing(*fixture);
    std::printf("flash-next prompt FP8 test: measurement mode (%d check(s) failed)\n", g_failed);
    return g_failed == 0 ? 0 : 1;
  }

  // selection: Qwen4-35B-A3B's chunk matrices (rows = outputs, cols = inputs) at a chunk's rows.
  struct Matrix {
    const char *name;
    int32_t rows, cols;
    bool takes;
  };
  const Matrix matrices[] = {
      {"GDN qkv", 8192, 2048, true},  {"GDN z", 4096, 2048, true},       {"GDN a", 32, 2048, false},
      {"GDN b", 32, 2048, false},     {"GDN out", 2048, 4096, true},     {"QSA q", 8192, 2048, true},
      {"QSA k", 512, 2048, false},    {"QSA v", 512, 2048, false},       {"QSA o", 2048, 4096, true},
      {"indexer qk", 640, 2048, false}, {"HC mix down", 256, 8192, false}};
  for (const Matrix &m : matrices) {
    const fn::Linear w{reinterpret_cast<void *>(0x1000), m.rows, m.cols, fn::WeightFormat::Fp8RowScale};
    check(fn::takes_fp8_activations(w, 2048) == m.takes,
          std::string(m.name) + (m.takes ? " takes" : " does not take") + " FP8 activations in a chunk");
    check(fn::takes_fp8_activations(w, 128) == m.takes && fn::takes_fp8_activations(w, 9) == m.takes,
          std::string(m.name) + (m.takes ? " takes" : " does not take") + " them on 128 rows and on 9 alike");
    check(!fn::takes_fp8_activations(w, IGNIS_FP8_GEMV_MAX_TOKENS),
          std::string(m.name) + " keeps BF16 activations on the GEMV's 8 rows");
  }
  const fn::Linear bf16{reinterpret_cast<void *>(0x1000), 8192, 2048, fn::WeightFormat::Bf16};
  check(!fn::takes_fp8_activations(bf16, 2048), "a BF16 weight keeps BF16 activations");

  // The arena holds a chunk's widest call's codes and scales (program.cu's plan line).
  ninfer::DeviceArena scratch(fn::fp8_activation_bytes(2048, 4096) + 4096);

  std::printf("FP8 activations against the FP8 x FP8 fp64 product, at Qwen4-35B-A3B's matrices\n");
  for (int32_t tokens : {9, 128, 512, 700, 2048}) {
    product_case("GDN qkv / QSA q", 8192, 2048, tokens, false, scratch);
    product_case("GDN z", 4096, 2048, tokens, false, scratch);
    product_case("GDN out / QSA o", 2048, 4096, tokens, tokens == 700, scratch);
  }

  std::printf("A row's product on FP8 activations whatever call holds it\n");
  const std::vector<int32_t> cuts = {9, 127, 129, 511, 1272};
  for (const bool y_f32 : {false, true}) {
    cut_case("GDN qkv / QSA q", 8192, 2048, 2048, cuts, y_f32, scratch);
    cut_case("GDN z", 4096, 2048, 2048, cuts, y_f32, scratch);
    cut_case("GDN out / QSA o", 2048, 4096, 2048, cuts, y_f32, scratch);
  }

  unchanged_case("GDN out", 2048, 4096, 700, false, scratch);
  unchanged_case("GDN qkv", 8192, 2048, 2048, false, scratch);
  unchanged_case("GDN qkv", 8192, 2048, 9, false, scratch);
  unchanged_case("GDN qkv", 8192, 2048, IGNIS_FP8_GEMV_MAX_TOKENS, true, scratch);
  unchanged_case("GDN out", 2048, 4096, 1, true, scratch);
  unchanged_case("QSA k", 512, 2048, 2048, true, scratch);
  unchanged_case("GDN a", 32, 2048, 2048, true, scratch);
  unchanged_case("HC mix down", 256, 8192, 1024, true, scratch);

  capture_case(scratch);
  // GitHub #957, round 3: calls the device gives the persistent form, on TMA boxes (the default): balanced (GDN
  // qkv at 2,048 rows) and in stride (GDN z).
  capture_case(scratch, 8192, 2048, 2048);
  capture_case(scratch, 4096, 2048, 2048);
  six_bit_case(scratch);
  six_bit_once_case(scratch);

  // GitHub #957: the five dense products on the tile the device picks, and on every tile, at the
  // widths a prompt's calls take (the chunks of 2,048 and 4,096, the solo 8,192, and cuts between).
  std::printf("The dense products on every tile (GitHub #957)\n");
  {
    ninfer::DeviceArena wide(fn::fp8_activation_bytes(8192, 4096) + 4096);
    for (const DenseShape &shape : kDenseShapes) {
      for (int32_t tokens : {9, 15, 16, 17, 100, 127, 128, 129, 255, 512, 700, 1272, 2047, 2048, 4096, 8192}) {
        dense_bits_case(shape, tokens, wide);
      }
    }
    persistent_case(wide);
    // GitHub #957, round 3: six-bit matrices decoded by the persistent form's loaders.
    f6_decodes_case();
    const int32_t ctas_per_sm = persistent_measured_prepare();
    const DenseShape odd{"[2064,2048]", 2064, 2048};
    for (const DenseShape &shape : kDenseShapes) six_bit_loader_case(shape, 2048, true, ctas_per_sm, wide);
    for (const DenseShape &shape : kDenseShapes) six_bit_loader_case(shape, 4096, false, ctas_per_sm, wide);
    six_bit_loader_case(kDenseShapes[0], 1000, true, ctas_per_sm, wide);  // a token tile cut short
    six_bit_loader_case(odd, 2048, true, ctas_per_sm, wide);               // a slab and a group cut short
    six_bit_loader_case(kDenseShapes[2], 700, false, ctas_per_sm, wide);   // the pick another tile: staged
  }

  std::printf("The products on their producers' codes (GitHub #960)\n");
  {
    ninfer::DeviceArena wide(fn::fp8_activation_bytes(2048, 4096) + 4096);
    for (const DenseShape &shape : kDenseShapes) {
      for (int32_t tokens : {9, 700, 2048}) linear_codes_case(shape, tokens, wide);
    }
  }
  for (int32_t value_heads : {fn::kQwen4Heads.gdn_value_heads, fn::kFlashNextHeads.gdn_value_heads}) {
    for (int32_t rows : {1, 4, 9, 128, 700, 2048}) gated_norm_codes_case(value_heads, rows);
  }
  for (int32_t q_heads : {fn::kQwen4Heads.q_heads, fn::kFlashNextHeads.q_heads}) {
    for (int32_t rows : {1, 4, 9, 128, 700, 2048}) gate_codes_case(q_heads, rows);
  }

  std::printf("The shared expert on FP8 activations (GitHub #941)\n");
  shared_selection_case();
  const auto shared_fixture = make_shared_fixture();
  const SharedFixture &shared = *shared_fixture;
  for (int32_t tokens : {9, 128, 700, 2048}) shared_case(shared, tokens);
  shared_cut_case(shared, 2048, {9, 127, 129, 511, 1272});
  shared_six_bit_case();
  shared_pick_case();
  shared_cols_case();
  for (int32_t tokens : {9, 15, 16, 17, 100, 127, 128, 129, 255, 512, 700, 1272, 2047, 2048, 4096, 8192}) {
    shared_bits_case(shared, tokens);
  }

  if (g_failed != 0) {
    std::fprintf(stderr, "flash-next prompt FP8 test: %d check(s) failed\n", g_failed);
    return 1;
  }
  std::printf("flash-next prompt FP8 test: ok\n");
  return 0;
}
