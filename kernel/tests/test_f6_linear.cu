// The six-bit form of an FP8 row-scale matrix and its decode-width linear (GitHub #881) at
// Qwen4-35B-A3B's dense shapes -- OURS.
//
//   rewrite  payloads whose chunks reach every top binade an E4M3 code has (the largest code of
//            each chunk drawn), rewritten in place: ignis_f6_to_fp8 gives back, code for code, what
//            a host oracle written apart from the kernel (#821's emulation: each 16 codes' values at
//            or above 2^(E - 2), E their top binade, kept; the rest rounded to a multiple of
//            2^(E - 5), half to even, a zero keeping its code's sign) makes of the codes, and the
//            scales and the padding as they were; every code of a chunk held (no unheld count).
//   linear   ignis_f6_linear_grouped (Qwen4-35B-A3B's GDN projections, q|k|v, o, the indexer's and
//            the PLE's projections, the shared expert's down, one row block of the head) and
//            ignis_f6_linear_swiglu (the shared expert's gate|up) at 1..8 tokens: byte for byte the
//            FP8 GEMV's (ignis_fp8_linear_grouped_paired, ignis_fp8_linear_swiglu) on the payload
//            ignis_f6_to_fp8 writes, the kernel the form's replaces; within the fp32 accumulation
//            bound of the fp64 product of the host oracle's values; and each token's output at
//            every call width that token's alone (ADR 0056: up to 8 rows a round's width moves no bit).
//   refusals columns the form does not take, an odd row count, 9 tokens.
//
// ADR 0006 / docs/agents/testing.md: no SKIP_RETURN_CODE; a missing GPU fails.

#include "fp8_test_common.h"
#include "ignis_f6_linear.h"
#include "ignis_fp8_linear.h"
#include "moe_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace moe_test;

#define F6_RC(expr)                                                                                \
  do {                                                                                             \
    const int32_t rc_ = (expr);                                                                    \
    if (rc_ != 0) {                                                                                \
      std::fprintf(stderr, "FATAL: %s returned %d: %s / %s\n", #expr, rc_, ignis_f6_linear_last_error(), \
                   ignis_fp8_linear_last_error());                                                 \
      std::exit(EXIT_FAILURE);                                                                     \
    }                                                                                              \
  } while (0)

namespace {

// ---- the host oracle --------------------------------------------------------------------------

// The E4M3 code of a value the format holds, by its fp32 bits (a table of the codes' values: no
// arithmetic shared with the kernel).
uint8_t e4m3_of(float v) {
  static const std::map<uint32_t, uint8_t> codes = [] {
    std::map<uint32_t, uint8_t> m;
    for (int c = 0; c < 256; ++c) {
      if ((c & 0x7F) == 0x7F) continue;
      const float f = e4m3_to_f32(static_cast<uint8_t>(c));
      uint32_t bits;
      std::memcpy(&bits, &f, 4);
      m.emplace(bits, static_cast<uint8_t>(c));
    }
    return m;
  }();
  uint32_t bits;
  std::memcpy(&bits, &v, 4);
  const auto it = codes.find(bits);
  if (it == codes.end()) {
    std::fprintf(stderr, "FATAL: %g is no E4M3 value\n", v);
    std::exit(EXIT_FAILURE);
  }
  return it->second;
}

// #821's emulation of one chunk of 16 codes, in place.
void oracle_chunk(uint8_t *b) {
  float top = 0.0f;
  for (int i = 0; i < 16; ++i) top = std::max(top, std::fabs(e4m3_to_f32(b[i])));
  if (top == 0.0f) return;
  int e = 0;
  std::frexp(top, &e);
  e -= 1;  // top in [2^e, 2^(e+1))
  const float step = std::ldexp(1.0f, e - 5), threshold = std::ldexp(1.0f, e - 2);
  for (int i = 0; i < 16; ++i) {
    const float v = e4m3_to_f32(b[i]);
    const float a = std::fabs(v);
    if (a >= threshold) continue;
    const float q = std::nearbyint(a / step) * step;  // the default rounding mode: half to even
    b[i] = q == 0.0f ? static_cast<uint8_t>(b[i] & 0x80u) : e4m3_of(std::signbit(v) ? -q : q);
  }
}

// A payload whose chunks' largest codes reach every magnitude: chunk k's codes drawn below a limit
// of 1..126 (0 for every 61st chunk), with either sign.
Fp8Matrix make_spread(uint32_t stream, int rows, int cols) {
  Fp8Matrix m = make_fp8(stream, rows, cols, 0.004f);
  const std::size_t codes = static_cast<std::size_t>(rows) * cols;
  for (std::size_t k = 0; k < codes / 16; ++k) {
    const uint32_t limit = k % 61 == 0 ? 0u : 1u + hash_u32(stream + 7, k) % 126u;
    for (int i = 0; i < 16; ++i) {
      const uint32_t h = hash_u32(stream + 8, k * 16 + i);
      uint8_t c = static_cast<uint8_t>((h % (limit + 1)) | ((h >> 16) & 0x80u));
      if ((c & 0x7F) == 0x7F) c ^= 1u;
      m.payload[k * 16 + i] = c;
      m.code_value[k * 16 + i] = e4m3_to_f32(c);
    }
  }
  return m;
}

// The matrix with its codes as the oracle rounds them.
Fp8Matrix rounded(const Fp8Matrix &m) {
  Fp8Matrix r = m;
  const std::size_t codes = static_cast<std::size_t>(m.rows) * m.cols;
  for (std::size_t k = 0; k < codes / 16; ++k) oracle_chunk(&r.payload[k * 16]);
  for (std::size_t i = 0; i < codes; ++i) r.code_value[i] = e4m3_to_f32(r.payload[i]);
  return r;
}

// A device payload of `m`, rewritten in place to the form.
std::unique_ptr<DeviceBytes> form_of(const Fp8Matrix &m) {
  auto d = std::make_unique<DeviceBytes>(m.payload.size());
  upload(*d, m.payload);
  uint64_t unheld = 1;
  F6_RC(ignis_f6_rewrite(d->p, m.rows, m.cols, &unheld));
  check(unheld == 0, "f6 rewrite: every code held");
  return d;
}

// ---- rewrite ----------------------------------------------------------------------------------

void rewrite_arm(int rows, int cols) {
  const Fp8Matrix m = make_spread(static_cast<uint32_t>(5000 + rows + cols), rows, cols);
  const Fp8Matrix want = rounded(m);
  auto form = form_of(m);
  DeviceBytes back(m.payload.size());
  MOE_CUDA(cudaMemset(back.p, 0xA5, back.bytes));
  F6_RC(ignis_f6_to_fp8(form->p, rows, cols, back.p, nullptr));
  MOE_CUDA(cudaDeviceSynchronize());
  const auto got = download<uint8_t>(back.p, back.bytes);
  const std::size_t codes = static_cast<std::size_t>(rows) * cols;
  std::size_t wrong = 0, changed = 0, first_wrong = codes;
  for (std::size_t i = 0; i < codes; ++i) {
    if (got[i] != want.payload[i]) {
      ++wrong;
      first_wrong = std::min(first_wrong, i);
    }
    changed += want.payload[i] != m.payload[i] ? 1 : 0;
  }
  const bool tail = std::equal(got.begin() + static_cast<std::ptrdiff_t>(codes), got.end(),
                               m.payload.begin() + static_cast<std::ptrdiff_t>(codes));
  std::printf("  rewrite [%6d][%4d]: %zu of %zu codes rounded by the oracle, %zu differ from it", rows, cols, changed,
              codes, wrong);
  if (wrong != 0) {
    std::printf(" (first at %zu: source 0x%02x, oracle 0x%02x, form 0x%02x)", first_wrong, m.payload[first_wrong],
                want.payload[first_wrong], got[first_wrong]);
  }
  std::printf("\n");
  check(wrong == 0, "f6 rewrite [" + std::to_string(rows) + "][" + std::to_string(cols) + "]: the oracle's codes");
  check(changed > 0, "f6 rewrite: the payload has codes the form rounds");
  check(tail, "f6 rewrite: the padding and the scales as they were");
  // The oracle is idempotent on its own codes, and so is the form.
  auto again = form_of(want);
  MOE_CUDA(cudaMemset(back.p, 0, back.bytes));
  F6_RC(ignis_f6_to_fp8(again->p, rows, cols, back.p, nullptr));
  MOE_CUDA(cudaDeviceSynchronize());
  check(download<uint8_t>(back.p, back.bytes) == want.payload, "f6 rewrite: the rounded codes rewrite to themselves");
}

// ---- linear -----------------------------------------------------------------------------------

std::vector<uint16_t> activations(uint32_t stream, int tokens, int cols) {
  std::vector<uint16_t> x(static_cast<std::size_t>(tokens) * cols);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = f32_to_bf16(hash_uniform(stream, i, 2.0f));
  return x;
}

// Segments of `rows` over `cols`: the form's grouped call against the FP8 paired GEMV on the rounded
// codes, byte for byte; each token's output against the token alone; the fp64 bound.
void linear_arm(const std::vector<int> &rows, int cols, bool f32_out, const std::string &what) {
  const int count = static_cast<int>(rows.size());
  std::vector<Fp8Matrix> want;
  std::vector<std::unique_ptr<DeviceBytes>> form, fp8;
  for (int i = 0; i < count; ++i) {
    const Fp8Matrix m = make_spread(static_cast<uint32_t>(6000 + 31 * i + rows[i] + cols), rows[i], cols);
    want.push_back(rounded(m));
    form.push_back(form_of(m));
    fp8.push_back(std::make_unique<DeviceBytes>(m.payload.size()));
    upload(*fp8.back(), want.back().payload);
  }
  const auto x = activations(91, IGNIS_F6_MAX_TOKENS, cols);
  DeviceBytes dx(x.size() * 2);
  upload(dx, x);
  const std::size_t out = f32_out ? 4 : 2;
  bool same = true, alone = true;
  int over = 0;
  double worst = 0.0;
  for (int tokens = 1; tokens <= IGNIS_F6_MAX_TOKENS; ++tokens) {
    std::vector<std::unique_ptr<DeviceBytes>> y6, y8;
    std::vector<ignis_fp8_segment> s6(count), s8(count);
    for (int i = 0; i < count; ++i) {
      y6.push_back(std::make_unique<DeviceBytes>(static_cast<std::size_t>(tokens) * rows[i] * out));
      y8.push_back(std::make_unique<DeviceBytes>(y6.back()->bytes));
      MOE_CUDA(cudaMemset(y6.back()->p, 0x7F, y6.back()->bytes));
      MOE_CUDA(cudaMemset(y8.back()->p, 0x7E, y8.back()->bytes));
      s6[i] = ignis_fp8_segment{form[i]->p, static_cast<uint32_t>(rows[i]), y6.back()->p};
      s8[i] = ignis_fp8_segment{fp8[i]->p, static_cast<uint32_t>(rows[i]), y8.back()->p};
    }
    F6_RC(ignis_f6_linear_grouped(s6.data(), count, cols, dx.p, tokens, f32_out ? 1 : 0, nullptr));
    F6_RC(ignis_fp8_linear_grouped_paired(s8.data(), count, cols, dx.p, tokens, f32_out ? 1 : 0, nullptr));
    MOE_CUDA(cudaDeviceSynchronize());
    for (int i = 0; i < count; ++i) {
      const auto a = download<uint8_t>(y6[i]->p, y6[i]->bytes);
      same = same && a == download<uint8_t>(y8[i]->p, y8[i]->bytes);
      // Token t alone, at its own place in x.
      DeviceBytes one(static_cast<std::size_t>(rows[i]) * out);
      for (int t = 0; t < tokens; ++t) {
        const ignis_fp8_segment s{form[i]->p, static_cast<uint32_t>(rows[i]), one.p};
        F6_RC(ignis_f6_linear_grouped(&s, 1, cols, static_cast<const uint16_t *>(dx.p) + static_cast<std::size_t>(t) * cols,
                                      1, f32_out ? 1 : 0, nullptr));
        MOE_CUDA(cudaDeviceSynchronize());
        const auto b = download<uint8_t>(one.p, one.bytes);
        alone = alone && std::equal(b.begin(), b.end(), a.begin() + static_cast<std::ptrdiff_t>(t * one.bytes));
      }
      if (tokens != IGNIS_F6_MAX_TOKENS) continue;
      // The fp64 product of the oracle's values, every output of the widest call.
      for (int t = 0; t < tokens; ++t) {
        std::vector<double> xr(cols);
        for (int c = 0; c < cols; ++c) xr[c] = bf16_to_f32(x[static_cast<std::size_t>(t) * cols + c]);
        for (int r = 0; r < rows[i]; ++r) {
          double ref = 0.0, abs_sum = 0.0;
          fp8_row_f64(want[i], r, xr.data(), &ref, &abs_sum);
          const std::size_t at = static_cast<std::size_t>(t) * rows[i] + r;
          double got = 0.0;
          if (f32_out) {
            float f;
            std::memcpy(&f, &a[at * 4], 4);
            got = f;
          } else {
            uint16_t h;
            std::memcpy(&h, &a[at * 2], 2);
            got = bf16_to_f32(h);
          }
          const double tol = fp8_sum_bound(cols, abs_sum) + std::fabs(ref) * (f32_out ? 0x1p-24 : 0x1p-8) + 1e-30;
          worst = std::max(worst, std::fabs(got - ref) / tol);
          over += std::fabs(got - ref) > tol ? 1 : 0;
        }
      }
    }
  }
  std::printf("  linear %-26s x 1..8 tokens, %s out: FP8 GEMV's bytes %s, each token's alone %s, worst %.2f of the "
              "fp64 bound\n",
              what.c_str(), f32_out ? "fp32" : "bf16", same ? "yes" : "NO", alone ? "yes" : "NO", worst);
  check(same, "f6 linear " + what + ": the FP8 paired GEMV's bytes on the rounded codes");
  check(alone, "f6 linear " + what + ": each token's output whatever the call's width");
  check(over == 0, "f6 linear " + what + ": within the fp32 accumulation bound of fp64");
}

void swiglu_arm(int rows, int cols) {
  const Fp8Matrix g = make_spread(7001, rows, cols), u = make_spread(7002, rows, cols);
  const Fp8Matrix gw = rounded(g), uw = rounded(u);
  auto g6 = form_of(g), u6 = form_of(u);
  DeviceBytes g8(gw.payload.size()), u8(uw.payload.size());
  upload(g8, gw.payload);
  upload(u8, uw.payload);
  const auto x = activations(92, IGNIS_F6_MAX_TOKENS, cols);
  DeviceBytes dx(x.size() * 2), h6(static_cast<std::size_t>(IGNIS_F6_MAX_TOKENS) * rows * 2), h8(h6.bytes);
  upload(dx, x);
  bool same = true;
  for (int tokens = 1; tokens <= IGNIS_F6_MAX_TOKENS; ++tokens) {
    F6_RC(ignis_f6_linear_swiglu(g6->p, u6->p, rows, cols, dx.p, tokens, h6.p, nullptr));
    F6_RC(ignis_fp8_linear_swiglu(g8.p, u8.p, rows, cols, dx.p, tokens, h8.p, nullptr));
    MOE_CUDA(cudaDeviceSynchronize());
    const std::size_t n = static_cast<std::size_t>(tokens) * rows * 2;
    same = same && download<uint8_t>(h6.p, n) == download<uint8_t>(h8.p, n);
  }
  std::printf("  swiglu [%d][%d] x 1..8 tokens: FP8 SwiGLU's bytes on the rounded codes %s\n", rows, cols,
              same ? "yes" : "NO");
  check(same, "f6 swiglu: the FP8 SwiGLU's bytes on the rounded codes");
}

void refusals() {
  DeviceBytes w(ignis_fp8_payload_bytes(64, 1024)), x(16 * 1024), y(64 * 16 * 4);
  uint64_t unheld = 0;
  check(ignis_f6_admits(64, 1024) == 1 && ignis_f6_admits(64, 640) == 0 && ignis_f6_admits(63, 1024) == 0 &&
            ignis_f6_admits(64, 4608) == 0,
        "f6: the form takes even rows of 512..4096 columns in steps of 512");
  check(ignis_f6_rewrite(w.p, 64, 640, &unheld) != 0, "f6 rewrite: 640 columns refused");
  check(ignis_f6_rewrite(w.p, 63, 1024, &unheld) != 0, "f6 rewrite: 63 rows refused");
  const ignis_fp8_segment s{w.p, 64, y.p};
  check(ignis_f6_linear_grouped(&s, 1, 1024, x.p, 9, 0, nullptr) != 0, "f6 linear: 9 tokens refused");
  check(ignis_f6_linear_grouped(&s, 1, 640, x.p, 1, 0, nullptr) != 0, "f6 linear: 640 columns refused");
  check(ignis_f6_linear_swiglu(w.p, w.p, 64, 1024, x.p, 9, y.p, nullptr) != 0, "f6 swiglu: 9 tokens refused");
  std::printf("  refusals: checked\n");
}

}  // namespace

int main() {
  int devices = 0;
  MOE_CUDA(cudaGetDeviceCount(&devices));
  F6_RC(ignis_fp8_linear_prepare());
  std::printf("the six-bit form of an FP8 row-scale matrix (GitHub #881) at Qwen4-35B-A3B's dense shapes\n");
  rewrite_arm(64, 512);
  rewrite_arm(2048, 2048);
  rewrite_arm(1030, 4096);
  rewrite_arm(8192, 2048);  // past one staging block of the rewrite
  // Qwen4-35B-A3B's decode GEMVs: the GDN projections, q|k|v, o, the indexer, the PLE's key and value,
  // the shared expert's down (fp32) and gate|up, a row block of the head.
  linear_arm({8192, 4096, 32, 32}, 2048, false, "GDN qkv|z|a|b [12352][2048]");
  linear_arm({2048}, 4096, false, "GDN out [2048][4096]");
  linear_arm({8192, 512, 512}, 2048, false, "QSA q|k|v [9216][2048]");
  linear_arm({2048}, 4096, false, "QSA o [2048][4096]");
  linear_arm({640}, 2048, false, "indexer qk [640][2048]");
  linear_arm({8192}, 2048, false, "PLE key [8192][2048]");
  linear_arm({2048}, 2048, false, "PLE value [2048][2048]");
  linear_arm({2048}, 512, true, "shared down [2048][512]");
  linear_arm({16384}, 2048, false, "head block [16384][2048]");
  swiglu_arm(512, 2048);
  refusals();
  if (g_failed != 0) {
    std::fprintf(stderr, "test_f6_linear: %d failure(s)\n", g_failed);
    return 1;
  }
  std::printf("test_f6_linear: OK\n");
  return 0;
}
