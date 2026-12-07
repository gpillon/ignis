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
//               a non-blocking one, so every copy and poison is ordered on it or synchronized.
//   six-bit     GitHub #881: a matrix in the six-bit form (ignis_f6_linear.h) with a stage takes
//               FP8 activations as the FP8 matrix of its rounded codes does, bit for bit, its codes
//               staged first; flagged or not, its call is that matrix's; one with no stage (the
//               head's) does not take them.
//
// sm_120a only (the W8A8 GEMM's image). GPU test (ADR 0006): no SKIP_RETURN_CODE, a missing
// device fails.

#include "flash_next/flash_next_internal.h"

#include "ignis_f6_linear.h"
#include "ignis_fp8_linear.h"
#include "ignis_image_gemm.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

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
void capture_case(ninfer::DeviceArena &scratch) {
  const int32_t rows = 2048, cols = 4096, tokens = 700;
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
  six_bit_case(scratch);

  if (g_failed != 0) {
    std::fprintf(stderr, "flash-next prompt FP8 test: %d check(s) failed\n", g_failed);
    return 1;
  }
  std::printf("flash-next prompt FP8 test: ok\n");
  return 0;
}
