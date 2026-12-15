// GitHub #943 (spec #937): the hyper-connection mix's prompt products on 8-bit activations
// (kernel/src/flash_next/hc_prompt8.h) at Qwen4-35B-A3B's geometry (4 streams of 2,048, rank 256) --
// OURS.
//
//   weights     hc_prompt8::int8_weights against #942's W8 rule restated on the host (per row: amax of
//               the E4M3 values, codes clamp(rn(w * (127 / amax))), scale (amax / 127) * the BF16 row
//               scale, each one fp32 operation): codes and scales bit for bit, a zero row and a NaN row.
//   down        the down product (raw: y rounded to BF16) of host-quantized codes (each stream-row's
//               scale) against an fp64 product of the dequantized operands, within the bound of its
//               chain (hc_prompt8.h: eight sub-segments, each a k32 walk of the mechanics bound of
//               kernel/tests/test_image_gemm.cu for FP8, exact for INT8, then fp32 scaling and sums),
//               FP8 and INT8, at 1 to 8, 9, 16, 512, 700 and 1,024 rows (a call's tail wave, a 16-token
//               chunk, a 512-token one, a wave of the 2,048- and 8,192-token chunks); outputs poisoned
//               first.
//   up          the up product (raw) of BF16 act, quantized per token inside the kernel, against an fp64
//               product of the activations quantized on the host by the rule (FP8: amax / 448, E4M3 RNE
//               saturated; INT8: amax / 127, clamp(rn)), within its chain's bound, the same rows.
//   epilogues   the fused down (the activation) and up (the stream reduce and the inject weights) against
//               the raw products put through hc.cu's expressions on the device (hc_down_activation,
//               hc_reduce, inject_weight restated here), bit for bit.
//   geometry    a down call split over 1, 2, 4 and 8 CTAs a tile and an up call whose
//               row tiles are split over 1, 3, 16, 21 and 64 CTAs write the same bytes; a row's bytes
//               are the same in calls of 1 to 9, 127, 129, 511 and 1,024 rows (a prompt's cuts move no
//               bits).
//   gate        the up kernel's gate (hc_prompt8_gate.cuh: bf16(sigmoid(u)) with no branch in its fast
//               form) against hc.cu's expression at all 65,536 BF16 values, bit for bit.
//   reference   the kernels against the kernels as #943 first shipped them (hc_prompt8::set_reference,
//               the oracle of the levers that made them faster), byte for byte: both products raw and
//               fused (the activation; the reduce and the inject weights), FP8 and INT8, at every
//               width a load's waves take (1 to 9, 16, 64, 65, 127, 129, 256, 511, 512, 700, 1,000 and
//               1,024 rows), the down call with its split tiles' partials summed from global memory
//               and across a cluster (which this card must run),
//               the up call over 1 to 64 CTAs a row tile; fn_hc_mix at 16, 512, 2,048 and
//               8,192 rows and fn_hc_mix_after with a pending inject at 2,048 and 1,029 rows (the up
//               launch the down launch's programmatic dependent there).
//   mix         fn_hc_mix with each format at 16, 512, 2,048 and 8,192 rows against the BF16 module in
//               fp64 with the activations quantized by the rule, within 2^-5 of the stream terms (the
//               BF16 route's own check is 2^-6: a norm output one BF16 ulp off the fp64 one may move a
//               code); a 2,048-row call and the same rows cut into 9, 503 and 1,536 rows, or into 1,029
//               and 1,019, give the same bytes, and a call of 1,024 + 1..8 rows its first rows' bytes,
//               the tail wave's among them (the route is decided per call, as the dense products' is);
//               fn_hc_mix_after with a pending inject gives fn_hc_flush then fn_hc_mix's bytes, at 2,048
//               and 1,029 rows; a captured call replays its eager bytes; Off is the route before it, bit
//               for bit, and so is an 8-bit call of 1 to 8 rows (the decode route).
//   price       the 8-bit products' error against the BF16 activations' (reported only).
//   row norm    GitHub #958: the waves' norm on one CTA a row (a pending combine inside the norm's load),
//               with the normed rows written and read (the default) and with the up product rebuilding
//               them (fn_hc_set_row_norm_rebuild on), against the route before it (fn_hc_set_row_norm
//               off) and against fn_hc_flush then fn_hc_mix, byte for byte: x, the
//               injection weights, the residual, the accumulator, at 16, 1,029 and 2,048 rows with
//               nothing, an inject or a combine pending, on the CTAs the waves take alone and on those they
//               take beside the expert residency's copies; a folded combine leaves y unwritten.
//   tiles       GitHub #958, round 3: the down product's wide tiles (128 and 64 rows x 128 outputs, a
//               cluster a tile) and the square one by name against the frozen kernels, byte for byte, raw
//               and fused, at every width a wave takes; a prompt call in waves of 1,024, 512 and 256 rows,
//               on each tile, its down launch the norm's programmatic dependent or not, against round 2's
//               route, byte for byte, at 1,029 and 2,048 rows with nothing, an inject or a combine pending.
//   up codes    GitHub #958, round 4: the down's codes for the up (Down::act_codes) on every form and sum
//               against the format's rule on the activations the call writes without them, byte for byte,
//               at 1 to 1,024 rows; the up on them, on the 64-row and the 128-row tile at 1 to 1,024 rows
//               and 1 to the most CTAs a row tile, and inject_weight spread, against round 3's kernel: the
//               product, x and the injection weights byte for byte; the mix's waves on each up route
//               (round 3's, the default; spread; the codes on either tile, on the square and the wide down
//               tiles) against round 2's route, byte for byte (the tiles' case above); the norm's and x
//               codes' cases on the default route and on the codes.
//   x codes     GitHub #960 (spec #954): the FP8 up product with x's FP8 activations (Up::x_codes)
//               against ignis_image_quantize_tokens run on the x it writes, codes and scales byte for
//               byte, x and the inject weights as the launch without them writes them: at 1 to 1,024
//               rows, the row tiles split over 1 to 64 CTAs (every grid the card holds at once, as
//               codes_fit asks; a larger one refused) and the device's, the normed rows read and
//               rebuilt, a zero row, rows below the smallest amax, with an Inf and with a NaN; launches
//               back to back as programmatic dependents and a captured launch replayed (the state the
//               launch's CTAs share reset by each); at Flash-Next's hidden (2,560) too; INT8 and a raw
//               call refused. fn_hc_mix_after with MixCodes: every wave's codes the pass's and x
//               unchanged at 9, 16, 1,029 and 2,048 rows with an inject or a combine pending, written
//               set at 1,029 and 2,048 rows; a call of 9 or 16 rows (too few slots in the mix's scratch for
//               its up CTAs' row amax), of 8 rows, the INT8 format, Off and the frozen kernels write none; a
//               captured call replays its eager codes.
//
// sm_120a for FP8 (its image is the sm_120a set's). GPU test (ADR 0006): no SKIP_RETURN_CODE, a
// missing device fails.

#include "flash_next/hc.h"
#include "flash_next/hc_prompt8.h"
#include "flash_next/hc_prompt8_gate.cuh"

#include "ignis_fp8_linear.h"
#include "ignis_image_gemm.h"
#include "ignis_moe.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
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
namespace h8 = ignis::flash_next::hc_prompt8;
using fn::PromptEightBit;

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

constexpr int kStreams = 4;
constexpr int kHidden = 2048;
constexpr int kWidth = kStreams * kHidden;
constexpr int kRank = 256;
constexpr double kEps = 1e-6;
constexpr int kSegments = h8::kSegments;

const char *name(PromptEightBit f) {
  return f == PromptEightBit::Int8 ? "INT8" : f == PromptEightBit::Fp8 ? "FP8" : "BF16";
}

uint32_t lcg(uint32_t &state) {
  state = state * 1664525U + 1013904223U;
  return state;
}

double uniform(uint32_t &state) { return static_cast<double>(lcg(state) >> 8) / 16777216.0 * 2.0 - 1.0; }

uint16_t bf16_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7FFFFFFFU) > 0x7F800000U) return static_cast<uint16_t>((u >> 16) | 0x40);
  return static_cast<uint16_t>((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16);
}

float bf16_value(uint16_t bits) {
  const uint32_t u = static_cast<uint32_t>(bits) << 16;
  float v;
  std::memcpy(&v, &u, 4);
  return v;
}

double bf(double v) { return bf16_value(bf16_bits(static_cast<float>(v))); }

double e4m3_value(uint8_t code) {
  if ((code & 0x7F) == 0x7F) return std::nan("");
  const int sign = (code & 0x80) ? -1 : 1;
  const int exponent = (code >> 3) & 0xF;
  const int mantissa = code & 0x7;
  if (exponent == 0) return sign * std::ldexp(mantissa / 8.0, -6);
  return sign * std::ldexp(1.0 + mantissa / 8.0, exponent - 7);
}

std::size_t align256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

template <typename T> T *upload(const std::vector<T> &host) {
  T *dev = nullptr;
  cuda_ok(cudaMalloc(&dev, host.size() * sizeof(T)), "cudaMalloc");
  cuda_ok(cudaMemcpy(dev, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
  return dev;
}

template <typename T> std::vector<T> download(const void *dev, std::size_t n) {
  std::vector<T> host(n);
  cuda_ok(cudaMemcpy(host.data(), dev, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
  return host;
}

void *device_bytes(std::size_t bytes) {
  void *p = nullptr;
  cuda_ok(cudaMalloc(&p, bytes), "cudaMalloc");
  return p;
}

std::vector<uint16_t> random_bf16(std::size_t n, double scale, uint32_t seed) {
  std::vector<uint16_t> out(n);
  for (auto &v : out) v = bf16_bits(static_cast<float>(uniform(seed) * scale));
  return out;
}

// An FP8 row-scale payload (flash-next-layout.md 6.1): codes [rows][cols], BF16 scales at the next 256 bytes.
std::vector<uint8_t> fp8_payload(int rows, int cols, double scale, uint32_t seed) {
  const std::size_t codes = static_cast<std::size_t>(rows) * cols;
  const std::size_t at = align256(codes);
  std::vector<uint8_t> p(at + static_cast<std::size_t>(rows) * 2, 0);
  for (int r = 0; r < rows; ++r) {
    const uint16_t bits = bf16_bits(static_cast<float>(scale / 448.0 * (0.75 + static_cast<double>(lcg(seed) % 64) / 128.0)));
    std::memcpy(&p[at + static_cast<std::size_t>(r) * 2], &bits, 2);
    for (int c = 0; c < cols; ++c) {
      p[static_cast<std::size_t>(r) * cols + c] =
          __nv_cvt_float_to_fp8(static_cast<float>(uniform(seed) * 448.0), __NV_SATFINITE, __NV_E4M3);
    }
  }
  return p;
}

// A matrix as the products read it: codes (E4M3 or int8), each one's value, and the row scales.
struct Matrix {
  int rows = 0, cols = 0;
  std::vector<uint8_t> codes;
  std::vector<float> scale;  // the row scale as fp32 (FP8: the BF16 one)
  double value(int r, int c, PromptEightBit f) const {
    const uint8_t q = codes[static_cast<std::size_t>(r) * cols + c];
    return f == PromptEightBit::Int8 ? static_cast<double>(static_cast<int8_t>(q)) : e4m3_value(q);
  }
};

Matrix fp8_matrix(const std::vector<uint8_t> &payload, int rows, int cols) {
  Matrix m;
  m.rows = rows;
  m.cols = cols;
  m.codes.assign(payload.begin(), payload.begin() + static_cast<std::ptrdiff_t>(rows) * cols);
  m.scale.resize(rows);
  for (int r = 0; r < rows; ++r) {
    uint16_t bits;
    std::memcpy(&bits, &payload[align256(static_cast<std::size_t>(rows) * cols) + static_cast<std::size_t>(r) * 2], 2);
    m.scale[r] = bf16_value(bits);
  }
  return m;
}

// #942's W8 rule, restated.
// GitHub #971, the rotation of hc_prompt8_quant.cuh restated: `n` values in blocks of 128, each block times
// the 128-wide Hadamard matrix by the in-place transform, every sum and difference one fp32 operation.
void hadamard128(float *v, int n) {
  for (int block = 0; block + 128 <= n; block += 128) {
    float *p = v + block;
    for (int len = 1; len < 128; len <<= 1) {
      for (int i = 0; i < 128; i += 2 * len) {
        for (int j = i; j < i + len; ++j) {
          const float a = p[j], b = p[j + len];
          p[j] = a + b;
          p[j + len] = a - b;
        }
      }
    }
  }
}

// `rotated` (GitHub #971, mix_up's copy): W8's rule on each row rotated, its scale over 128; a row holding a
// NaN code is the rule's NaN row whatever its rotated values.
Matrix int8_matrix(const std::vector<uint8_t> &payload, int rows, int cols, bool rotated = false) {
  const Matrix f = fp8_matrix(payload, rows, cols);
  Matrix m;
  m.rows = rows;
  m.cols = cols;
  m.codes.resize(static_cast<std::size_t>(rows) * cols);
  m.scale.resize(rows);
  std::vector<float> row(cols);
  for (int r = 0; r < rows; ++r) {
    float amax = 0.0F;
    bool nan = false;
    for (int c = 0; c < cols; ++c) {
      row[c] = static_cast<float>(e4m3_value(f.codes[static_cast<std::size_t>(r) * cols + c]));
      nan = nan || row[c] != row[c];
    }
    if (rotated) hadamard128(row.data(), cols);
    for (int c = 0; c < cols; ++c) amax = std::max(amax, std::fabs(row[c]));
    const bool live = !nan && amax > 0.0F;
    const float to_q = live ? 127.0F / amax : 0.0F;
    m.scale[r] = live ? (amax / 127.0F) * f.scale[r] : nan ? std::nanf("") : 0.0F;
    if (rotated) m.scale[r] *= 1.0F / 128.0F;
    for (int c = 0; c < cols; ++c) {
      const float v = row[c];
      const long q = live ? std::lrint(v * to_q) : 0;
      m.codes[static_cast<std::size_t>(r) * cols + c] = static_cast<uint8_t>(static_cast<int8_t>(std::clamp(q, -127L, 127L)));
    }
  }
  return m;
}

// A row's 8-bit codes and scale by the format's rule (hc_prompt8_quant.cuh), from its BF16 values.
void quantize_row(const float *x, int n, PromptEightBit f, uint8_t *codes, float &scale) {
  float amax = 0.0F;
  bool finite = true;
  for (int i = 0; i < n; ++i) {
    amax = std::max(amax, std::fabs(x[i]));
    finite = finite && std::fabs(x[i]) <= 3.402823466e38F;
  }
  if (f == PromptEightBit::Int8) {
    const bool live = finite && amax > 0.0F;
    scale = live ? amax / 127.0F : finite ? 0.0F : std::nanf("");
    const float inverse = live ? 127.0F / amax : 0.0F;
    for (int i = 0; i < n; ++i) {
      codes[i] = static_cast<uint8_t>(static_cast<int8_t>(std::clamp(std::lrint(x[i] * inverse), -127L, 127L)));
    }
  } else {
    const float min_amax = 0x1.cp-118F;
    scale = amax >= min_amax ? amax / 448.0F : 1.0F;
    const float inverse = amax >= min_amax ? 448.0F / amax : 0.0F;
    for (int i = 0; i < n; ++i) codes[i] = __nv_cvt_float_to_fp8(x[i] * inverse, __NV_SATFINITE, __NV_E4M3);
  }
}

// The up product's activations: INT8's codes are of the row rotated (GitHub #971), FP8's of the row itself.
void quantize_act(const float *x, int n, PromptEightBit f, uint8_t *codes, float &scale) {
  if (f != PromptEightBit::Int8) return quantize_row(x, n, f, codes, scale);
  bool finite = true;
  for (int i = 0; i < n; ++i) finite = finite && std::fabs(x[i]) <= 3.402823466e38F;
  std::vector<float> rotated(x, x + n);
  hadamard128(rotated.data(), n);
  if (!finite) {
    // The rule's row of an Inf or a NaN: codes 0, scale NaN, whatever its rotated values.
    std::fill(codes, codes + n, static_cast<uint8_t>(0));
    scale = std::nanf("");
    return;
  }
  quantize_row(rotated.data(), n, f, codes, scale);
}

double code_value(uint8_t q, PromptEightBit f) {
  return f == PromptEightBit::Int8 ? static_cast<double>(static_cast<int8_t>(q)) : e4m3_value(q);
}

// One output's fp64 value and the bound of the device chain against it: K in `segments` sub-segments
// of k32 steps, a sub-segment's scale `a_scale(j)`, the weight row's `w_scale`. FP8: each k32 step a
// mechanics step (35 * 2^-25 of |S| + E + its products' magnitude); INT8: exact. Then each sub-segment's
// scaling and the running sum one rounding each, the weight scale one, BF16 half an ulp.
struct Ref {
  double value, bound;
};
template <class A, class W, class S>
Ref chain_ref(int cols, int segments, A a, W w, S a_scale, double w_scale, PromptEightBit f) {
  const int len = cols / segments;
  double total = 0.0, bound_scaled = 0.0, magnitude = 0.0;
  for (int j = 0; j < segments; ++j) {
    double s = 0.0, e = 0.0;
    for (int k0 = j * len; k0 < (j + 1) * len; k0 += 32) {
      double step = 0.0, mag = 0.0;
      for (int k = k0; k < k0 + 32; ++k) {
        const double p = a(k) * w(k);
        step += p;
        mag += std::fabs(p);
      }
      if (f == PromptEightBit::Fp8) e += 0x1p-25 * 35.0 * (std::fabs(s) + e + mag);
      s += step;
    }
    const double scale = a_scale(j);
    total += s * scale;
    bound_scaled += e * std::fabs(scale);
    magnitude += std::fabs(s * scale);
  }
  const double value = total * w_scale;
  const double bound = (bound_scaled + magnitude * (segments + 3) * 0x1p-24) * std::fabs(w_scale) +
                       std::fabs(value) * (0x1p-23 + 0x1p-8) + 1e-30;
  return {value, bound};
}

// hc.cu's epilogue expressions, restated as device code: the activation and the stream reduce with
// the inject weights, on the raw products' BF16 values.
__device__ __forceinline__ float dbf(float v) { return __bfloat162float(__float2bfloat16(v)); }
__device__ __forceinline__ float dsigmoid(float v) { return 1.0F / (1.0F + __expf(-v)); }

__global__ void activation_kernel(const __nv_bfloat16 *down, __nv_bfloat16 *act, int count, float streams) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    const float d = dbf(__bfloat162float(down[i]) / streams);
    act[i] = __float2bfloat16(d / (1.0F + __expf(-d)));
  }
}

__global__ void reduce_kernel(const __nv_bfloat16 *up, const __nv_bfloat16 *normed, const float *inject_part,
                              __nv_bfloat16 *x, float *inj, int hidden) {
  const int row = blockIdx.x;
  for (int h = threadIdx.x; h < hidden; h += blockDim.x) {
    float sum = 0.0F;
    for (int s = 0; s < kStreams; ++s) {
      const size_t i = (static_cast<size_t>(row) * kStreams + s) * hidden + h;
      sum += dbf(dbf(dsigmoid(__bfloat162float(up[i]))) * __bfloat162float(normed[i]));
    }
    x[static_cast<size_t>(row) * hidden + h] = __float2bfloat16(sum / static_cast<float>(kStreams));
  }
  if (threadIdx.x < kStreams) {
    const int s = threadIdx.x;
    const float *part = inject_part + static_cast<size_t>(row) * kStreams * kStreams;
    float raw = 0.0F;
    for (int q = 0; q < kStreams; ++q) raw += part[q * kStreams + s];
    const float scaled = dbf(dbf(raw) / static_cast<float>(kStreams));
    inj[static_cast<size_t>(row) * kStreams + s] = dbf(2.0F * dbf(dsigmoid(scaled)));
  }
}

// The up kernel's gate (hc_prompt8_gate.cuh) at every BF16 value: thread i takes the pair (i, i + 32,768),
// so the warps of the negative values past -87.3 take the exact branch and the others the fast one.
// fast: the fast form alone, past: whether it called the value past it; pair: gate_pairs (what the
// kernel runs); want: hc.cu's bf16(sigmoid(u)), the reference kernels' expression.
__global__ void gate_kernel(uint16_t *fast, uint8_t *past, uint16_t *pair, uint16_t *want) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int lo = i, hi = i + 32768;
  __nv_bfloat162 up[1];
  up[0] = __halves2bfloat162(__ushort_as_bfloat16(static_cast<unsigned short>(lo)),
                             __ushort_as_bfloat16(static_cast<unsigned short>(hi)));
  bool past_lo = false, past_hi = false;
  const float2 u = __bfloat1622float2(up[0]);
  fast[lo] = __bfloat16_as_ushort(__float2bfloat16(h8::sigmoid_fast(u.x, past_lo)));
  fast[hi] = __bfloat16_as_ushort(__float2bfloat16(h8::sigmoid_fast(u.y, past_hi)));
  past[lo] = past_lo ? 1 : 0;
  past[hi] = past_hi ? 1 : 0;
  __nv_bfloat162 gate[1];
  h8::gate_pairs(up, gate);
  pair[lo] = __bfloat16_as_ushort(gate[0].x);
  pair[hi] = __bfloat16_as_ushort(gate[0].y);
  want[lo] = __bfloat16_as_ushort(__float2bfloat16(dsigmoid(u.x)));
  want[hi] = __bfloat16_as_ushort(__float2bfloat16(dsigmoid(u.y)));
}

// The weights on the device: the FP8 payloads and their INT8 copies.
struct Weights {
  std::vector<uint8_t> down_payload, up_payload;
  Matrix down8, up8, down_i8, up_i8;
  void *d_down = nullptr, *d_up = nullptr, *d_down_i8 = nullptr, *d_up_i8 = nullptr;
  std::vector<uint16_t> norm, inject;
  void *d_norm = nullptr, *d_inject = nullptr;
  const Matrix &down(PromptEightBit f) const { return f == PromptEightBit::Int8 ? down_i8 : down8; }
  const Matrix &up(PromptEightBit f) const { return f == PromptEightBit::Int8 ? up_i8 : up8; }
  const uint8_t *down_codes(PromptEightBit f) const {
    return static_cast<const uint8_t *>(f == PromptEightBit::Int8 ? d_down_i8 : d_down);
  }
  const uint8_t *up_codes(PromptEightBit f) const {
    return static_cast<const uint8_t *>(f == PromptEightBit::Int8 ? d_up_i8 : d_up);
  }
  const void *down_scales(PromptEightBit f) const {
    return f == PromptEightBit::Int8 ? down_codes(f) + h8::int8_scales_offset(kRank, kWidth)
                                     : down_codes(f) + align256(static_cast<std::size_t>(kRank) * kWidth);
  }
  const void *up_scales(PromptEightBit f) const {
    return f == PromptEightBit::Int8 ? up_codes(f) + h8::int8_scales_offset(kWidth, kRank)
                                     : up_codes(f) + align256(static_cast<std::size_t>(kWidth) * kRank);
  }
};

// The INT8 copies against the W8 rule, bit for bit, and its edge rows.
void weights_case(const Weights &w) {
  for (int which = 0; which < 2; ++which) {
    const Matrix &want = which == 0 ? w.down_i8 : w.up_i8;
    const void *dev = which == 0 ? w.d_down_i8 : w.d_up_i8;
    const auto codes = download<uint8_t>(dev, static_cast<std::size_t>(want.rows) * want.cols);
    const auto scales = download<float>(static_cast<const uint8_t *>(dev) + h8::int8_scales_offset(want.rows, want.cols),
                                        want.rows);
    check(codes == want.codes, std::string(which == 0 ? "mix_down" : "mix_up") + "'s INT8 codes are the W8 rule's");
    check(std::memcmp(scales.data(), want.scale.data(), scales.size() * 4) == 0,
          std::string(which == 0 ? "mix_down" : "mix_up") + "'s INT8 scales are the W8 rule's");
  }
  // A zero row and a row holding a NaN code.
  constexpr int rows = 3, cols = 256;
  auto payload = fp8_payload(rows, cols, 0.1, 77);
  std::fill(payload.begin(), payload.begin() + cols, 0);
  payload[cols + 17] = 0x7F;
  auto *d_payload = upload(payload);
  void *out = device_bytes(h8::int8_bytes(rows, cols));
  check(h8::int8_weights(d_payload, rows, cols, out, nullptr), "int8_weights takes a 3 x 256 matrix");
  cuda_ok(cudaDeviceSynchronize(), "sync");
  const Matrix want = int8_matrix(payload, rows, cols);
  const auto codes = download<uint8_t>(out, static_cast<std::size_t>(rows) * cols);
  const auto scales = download<float>(static_cast<uint8_t *>(out) + h8::int8_scales_offset(rows, cols), rows);
  check(codes == want.codes, "edge rows' INT8 codes are the W8 rule's (zero codes for the zero and the NaN row)");
  check(scales[0] == 0.0F && std::isnan(scales[1]) && scales[2] == want.scale[2],
        "edge rows' INT8 scales: 0 for a zero row, NaN for a NaN row");
  // GitHub #971: the same rows rotated (mix_up's copy), and a width the rotation refuses.
  check(h8::int8_weights(d_payload, rows, cols, out, nullptr, true), "int8_weights rotates a 3 x 256 matrix");
  cuda_ok(cudaDeviceSynchronize(), "sync");
  const Matrix turned = int8_matrix(payload, rows, cols, true);
  const auto turned_codes = download<uint8_t>(out, static_cast<std::size_t>(rows) * cols);
  const auto turned_scales = download<float>(static_cast<uint8_t *>(out) + h8::int8_scales_offset(rows, cols), rows);
  check(turned_codes == turned.codes && turned.codes != want.codes,
        "edge rows' rotated INT8 codes are the rule's on the rotated rows, and not the plain copy's");
  check(turned_scales[0] == 0.0F && std::isnan(turned_scales[1]) && turned_scales[2] == turned.scale[2],
        "edge rows' rotated INT8 scales: 0 for a zero row, NaN for a NaN row, a 128th of the rotated row's");
  check(!h8::int8_weights(d_payload, rows * 2, cols / 2, out, nullptr, true), "int8_weights rotates no matrix of 128 inputs");
  cudaFree(d_payload);
  cudaFree(out);
}

std::vector<int> sample(int n, int count) {
  std::vector<int> out;
  if (n <= count) {
    for (int i = 0; i < n; ++i) out.push_back(i);
    return out;
  }
  const int stride = std::max(1, n / count) | 1;
  for (int i = 0; i < n && static_cast<int>(out.size()) < count; i += stride) out.push_back(i);
  if (out.back() != n - 1) out.push_back(n - 1);
  return out;
}

// The down product's inputs: random normed rows, quantized per (row, stream) on the host.
struct DownInput {
  std::vector<float> normed;     // the BF16 values as fp32 [rows][width]
  std::vector<uint8_t> codes;    // [rows][width]
  std::vector<float> scales;     // [rows][streams]
};

DownInput down_input(int rows, PromptEightBit f, uint32_t seed) {
  DownInput in;
  in.normed.resize(static_cast<std::size_t>(rows) * kWidth);
  in.codes.resize(in.normed.size());
  in.scales.resize(static_cast<std::size_t>(rows) * kStreams);
  for (int t = 0; t < rows; ++t) {
    for (int s = 0; s < kStreams; ++s) {
      // Each stream-row its own magnitude, an outlier now and then (as a norm's output has).
      const double mag = 0.5 + static_cast<double>(lcg(seed) % 100) / 50.0;
      float *row = &in.normed[static_cast<std::size_t>(t) * kWidth + s * kHidden];
      for (int h = 0; h < kHidden; ++h) {
        const double v = uniform(seed) * mag * ((lcg(seed) % 97) == 0 ? 6.0 : 1.0);
        row[h] = bf16_value(bf16_bits(static_cast<float>(v)));
      }
      quantize_row(row, kHidden, f, &in.codes[static_cast<std::size_t>(t) * kWidth + s * kHidden],
                   in.scales[static_cast<std::size_t>(t) * kStreams + s]);
    }
  }
  return in;
}

struct DownRun {
  std::vector<uint16_t> out;  // [rows][rank]
};

// hc_prompt8::set_reference for one scope.
struct Reference {
  explicit Reference(bool on) { h8::set_reference(on); }
  ~Reference() { h8::set_reference(false); }
  Reference(const Reference &) = delete;
  Reference &operator=(const Reference &) = delete;
};

// `sum`: where a split tile's partials meet, `form` the tile (hc_prompt8.h's Down).
DownRun run_down(const Weights &w, PromptEightBit f, const DownInput &in, int rows, bool raw, int split,
                 bool reference = false, h8::PartialSum sum = h8::PartialSum::Auto,
                 h8::DownForm form = h8::DownForm::Auto, bool act_codes = false) {
  const Reference frozen(reference);
  auto *d_codes = upload(in.codes);
  auto *d_scales = upload(in.scales);
  void *d_partials = device_bytes(h8::partial_bytes(rows, kRank));
  void *d_out = device_bytes(static_cast<std::size_t>(rows) * kRank * 2);
  cuda_ok(cudaMemset(d_out, 0xFF, static_cast<std::size_t>(rows) * kRank * 2), "poison");
  h8::Down d;
  d.codes = d_codes;
  d.scales = d_scales;
  d.rows = rows;
  d.rank = kRank;
  d.width = kWidth;
  d.streams = kStreams;
  d.w_codes = w.down_codes(f);
  d.w_scales = w.down_scales(f);
  d.partials = static_cast<float *>(d_partials);
  d.act = static_cast<__nv_bfloat16 *>(d_out);
  d.raw = raw;
  d.split = split;
  d.partial_sum = sum;
  d.form = form;
  d.act_codes = act_codes;
  check(h8::launch_down(f, d, nullptr), std::string(name(f)) + " down takes " + std::to_string(rows) + " rows");
  cuda_ok(cudaGetLastError(), "down launch");
  cuda_ok(cudaDeviceSynchronize(), "down sync");
  DownRun run;
  run.out = download<uint16_t>(d_out, static_cast<std::size_t>(rows) * kRank);
  cudaFree(d_codes);
  cudaFree(d_scales);
  cudaFree(d_partials);
  cudaFree(d_out);
  return run;
}

void down_oracle(const Weights &w, PromptEightBit f, int rows) {
  const DownInput in = down_input(rows, f, 0xD0U + rows);
  const DownRun run = run_down(w, f, in, rows, true, 0);
  const Matrix &m = w.down(f);
  int bad = 0;
  double worst = 0.0, price = 0.0, price_n = 0.0;
  for (int t : sample(rows, 48)) {
    for (int n : sample(kRank, 96)) {
      const Ref ref = chain_ref(
          kWidth, kSegments, [&](int k) { return code_value(in.codes[static_cast<std::size_t>(t) * kWidth + k], f); },
          [&](int k) { return m.value(n, k, f); },
          [&](int j) { return static_cast<double>(in.scales[static_cast<std::size_t>(t) * kStreams + j * kStreams / kSegments]); },
          m.scale[n], f);
      const double got = bf16_value(run.out[static_cast<std::size_t>(t) * kRank + n]);
      const double err = std::fabs(got - ref.value);
      bad += !(err <= ref.bound) ? 1 : 0;
      worst = std::max(worst, std::isnan(err) ? 1e300 : err / ref.bound);
      // The activations' price: against the product of the BF16 values themselves.
      double exact = 0.0;
      for (int k = 0; k < kWidth; ++k) exact += in.normed[static_cast<std::size_t>(t) * kWidth + k] * m.value(n, k, f);
      exact *= m.scale[n];
      price += (got - exact) * (got - exact);
      price_n += exact * exact;
    }
  }
  std::printf("  %s down, %4d rows: worst %.3f of the bound, %d over; against the BF16 activations %.2f%% rms\n",
              name(f), rows, worst, bad, 100.0 * std::sqrt(price / std::max(price_n, 1e-300)));
  check(bad == 0, std::string(name(f)) + " down product at " + std::to_string(rows) + " rows within its chain's bound");
}

struct UpRun {
  std::vector<uint16_t> out;  // raw [rows][4][hidden] or x [rows][hidden]
  std::vector<float> inj;
};

// GitHub #958, round 4: `coded`, the rows' codes and scales in place of `act` (hc_prompt8.h's Down::act_codes
// layout), on a tile of `tile_rows` (0: the device's); `inject_tail`, inject_weight at the first run's end.
UpRun run_up(const Weights &w, PromptEightBit f, const std::vector<uint16_t> &act, const std::vector<uint16_t> &normed,
             const std::vector<float> &inject_part, int rows, bool raw, int groups, bool reference = false,
             const std::vector<uint8_t> *coded = nullptr, int tile_rows = 0, bool inject_tail = false) {
  const Reference frozen(reference);
  void *d_act = coded != nullptr ? static_cast<void *>(upload(*coded)) : static_cast<void *>(upload(act));
  auto *d_normed = upload(normed);
  auto *d_part = upload(inject_part);
  const std::size_t out_n = static_cast<std::size_t>(rows) * (raw ? kWidth : kHidden);
  void *d_out = device_bytes(out_n * 2);
  float *d_inj = static_cast<float *>(device_bytes(static_cast<std::size_t>(rows) * kStreams * 4));
  cuda_ok(cudaMemset(d_out, 0xFF, out_n * 2), "poison");
  cuda_ok(cudaMemset(d_inj, 0xFF, static_cast<std::size_t>(rows) * kStreams * 4), "poison");
  h8::Up u;
  u.act = reinterpret_cast<const __nv_bfloat16 *>(d_act);
  u.rows = rows;
  u.hidden = kHidden;
  u.rank = kRank;
  u.w_codes = w.up_codes(f);
  u.w_scales = w.up_scales(f);
  u.normed = reinterpret_cast<const __nv_bfloat16 *>(d_normed);
  u.inject_part = d_part;
  u.x = raw ? nullptr : static_cast<__nv_bfloat16 *>(d_out);
  u.inj = d_inj;
  u.raw = raw ? static_cast<__nv_bfloat16 *>(d_out) : nullptr;
  u.groups = groups;
  u.act_codes = coded != nullptr;
  u.tile_rows = tile_rows;
  u.inject_tail = inject_tail;
  check(h8::launch_up(f, u, nullptr), std::string(name(f)) + " up takes " + std::to_string(rows) + " rows");
  cuda_ok(cudaGetLastError(), "up launch");
  cuda_ok(cudaDeviceSynchronize(), "up sync");
  UpRun run;
  run.out = download<uint16_t>(d_out, out_n);
  run.inj = download<float>(d_inj, static_cast<std::size_t>(rows) * kStreams);
  cudaFree(d_act);
  cudaFree(d_normed);
  cudaFree(d_part);
  cudaFree(d_out);
  cudaFree(d_inj);
  return run;
}

struct UpInput {
  std::vector<uint16_t> act, normed;
  std::vector<float> part;
};

UpInput up_input(int rows, uint32_t seed) {
  UpInput in;
  in.act = random_bf16(static_cast<std::size_t>(rows) * kRank, 0.6, seed);
  // An outlier now and then, as silu's output has.
  for (std::size_t i = 0; i < in.act.size(); i += 61) in.act[i] = bf16_bits(bf16_value(in.act[i]) * 5.0F);
  in.normed = random_bf16(static_cast<std::size_t>(rows) * kWidth, 2.0, seed + 1);
  in.part.resize(static_cast<std::size_t>(rows) * kStreams * kStreams);
  for (auto &v : in.part) v = static_cast<float>(uniform(seed) * 3.0);
  return in;
}

void up_oracle(const Weights &w, PromptEightBit f, int rows) {
  const UpInput in = up_input(rows, 0x0A0U + rows);
  const UpRun run = run_up(w, f, in.act, in.normed, in.part, rows, true, 0);
  const Matrix &m = w.up(f);
  int bad = 0;
  double worst = 0.0, price = 0.0, price_n = 0.0;
  for (int t : sample(rows, 48)) {
    std::vector<float> a(kRank);
    for (int k = 0; k < kRank; ++k) a[k] = bf16_value(in.act[static_cast<std::size_t>(t) * kRank + k]);
    std::vector<uint8_t> codes(kRank);
    float a_scale = 0.0F;
    quantize_act(a.data(), kRank, f, codes.data(), a_scale);
    for (int n : sample(kWidth, 256)) {
      const Ref ref = chain_ref(
          kRank, 1, [&](int k) { return code_value(codes[k], f); }, [&](int k) { return m.value(n, k, f); },
          [&](int) { return static_cast<double>(a_scale); }, m.scale[n], f);
      const double got = bf16_value(run.out[static_cast<std::size_t>(t) * kWidth + n]);
      const double err = std::fabs(got - ref.value);
      bad += !(err <= ref.bound) ? 1 : 0;
      worst = std::max(worst, std::isnan(err) ? 1e300 : err / ref.bound);
      double exact = 0.0;
      for (int k = 0; k < kRank; ++k) exact += a[k] * m.value(n, k, f);
      exact *= m.scale[n];
      price += (got - exact) * (got - exact);
      price_n += exact * exact;
    }
  }
  std::printf("  %s up,   %4d rows: worst %.3f of the bound, %d over; against the BF16 activations %.2f%% rms\n",
              name(f), rows, worst, bad, 100.0 * std::sqrt(price / std::max(price_n, 1e-300)));
  check(bad == 0, std::string(name(f)) + " up product at " + std::to_string(rows) + " rows within its chain's bound");
}

// The fused epilogues against the raw products through hc.cu's expressions, bit for bit; every split
// and tile count the same bytes; a row's bytes the same in narrower calls.
void geometry_case(const Weights &w, PromptEightBit f) {
  constexpr int rows = 1024;
  const DownInput din = down_input(rows, f, 0x6E0U);
  const UpInput uin = up_input(rows, 0x6E1U);
  const std::string label = std::string(name(f)) + " ";

  // The activation, from the raw product on the device.
  const DownRun raw = run_down(w, f, din, rows, true, 0);
  const DownRun fused = run_down(w, f, din, rows, false, 0);
  {
    auto *d_raw = upload(raw.out);
    void *d_act = device_bytes(raw.out.size() * 2);
    activation_kernel<<<static_cast<unsigned>((raw.out.size() + 255) / 256), 256>>>(
        reinterpret_cast<const __nv_bfloat16 *>(d_raw), static_cast<__nv_bfloat16 *>(d_act), static_cast<int>(raw.out.size()),
        static_cast<float>(kStreams));
    cuda_ok(cudaDeviceSynchronize(), "activation");
    check(download<uint16_t>(d_act, raw.out.size()) == fused.out,
          label + "down's fused activation is hc_down_activation of its product, bit for bit");
    cudaFree(d_raw);
    cudaFree(d_act);
  }
  for (int split : {1, 2, 4, 8}) {
    check(run_down(w, f, din, rows, false, split, false, h8::PartialSum::Global).out == fused.out,
          label + "down split over " + std::to_string(split) + " CTAs a tile writes the same bytes");
  }
  check(run_down(w, f, din, rows, false, 4).out == fused.out, label + "down split again (the tiles' counters reset)");

  // The reduce, from the raw product on the device.
  const UpRun up_raw = run_up(w, f, uin.act, uin.normed, uin.part, rows, true, 0);
  const UpRun up_fused = run_up(w, f, uin.act, uin.normed, uin.part, rows, false, 0);
  {
    auto *d_raw = upload(up_raw.out);
    auto *d_normed = upload(uin.normed);
    auto *d_part = upload(uin.part);
    void *d_x = device_bytes(static_cast<std::size_t>(rows) * kHidden * 2);
    float *d_inj = static_cast<float *>(device_bytes(static_cast<std::size_t>(rows) * kStreams * 4));
    reduce_kernel<<<rows, 256>>>(reinterpret_cast<const __nv_bfloat16 *>(d_raw),
                                 reinterpret_cast<const __nv_bfloat16 *>(d_normed), d_part,
                                 static_cast<__nv_bfloat16 *>(d_x), d_inj, kHidden);
    cuda_ok(cudaDeviceSynchronize(), "reduce");
    check(download<uint16_t>(d_x, static_cast<std::size_t>(rows) * kHidden) == up_fused.out,
          label + "up's fused reduce is hc_reduce of its product, bit for bit");
    const auto inj = download<float>(d_inj, static_cast<std::size_t>(rows) * kStreams);
    check(std::memcmp(inj.data(), up_fused.inj.data(), inj.size() * 4) == 0,
          label + "up's inject weights are inject_weight's, bit for bit");
    cudaFree(d_raw);
    cudaFree(d_normed);
    cudaFree(d_part);
    cudaFree(d_x);
    cudaFree(d_inj);
  }
  for (int groups : {1, 3, 16, 21, 64}) {
    check(run_up(w, f, uin.act, uin.normed, uin.part, rows, false, groups).out == up_fused.out,
          label + "up over " + std::to_string(groups) + " CTAs a row tile writes the same bytes");
  }

  // Cuts: the first rows of a narrower call are the wide call's, a call's tail wave of 1..8 rows among
  // them.
  for (int cut : {1, 2, 3, 4, 5, 6, 7, 8, 9, 127, 129, 511}) {
    DownInput part = din;
    part.codes.resize(static_cast<std::size_t>(cut) * kWidth);
    part.scales.resize(static_cast<std::size_t>(cut) * kStreams);
    const DownRun narrow = run_down(w, f, part, cut, false, 0);
    check(std::equal(narrow.out.begin(), narrow.out.end(), fused.out.begin()),
          label + "down: a row's bytes in a call of " + std::to_string(cut) + " rows are the 1,024-row call's");
    UpInput upart = uin;
    upart.act.resize(static_cast<std::size_t>(cut) * kRank);
    upart.normed.resize(static_cast<std::size_t>(cut) * kWidth);
    upart.part.resize(static_cast<std::size_t>(cut) * kStreams * kStreams);
    const UpRun unarrow = run_up(w, f, upart.act, upart.normed, upart.part, cut, false, 0);
    check(std::equal(unarrow.out.begin(), unarrow.out.end(), up_fused.out.begin()),
          label + "up: a row's bytes in a call of " + std::to_string(cut) + " rows are the 1,024-row call's");
  }
}

// The up kernel's gate against hc.cu's bf16(sigmoid(u)) at all 65,536 BF16 values u: the fast form
// wherever it does not call u past it, and gate_pairs (the fast form, or the exact one for a warp
// holding a value past it) everywhere.
void gate_case() {
  constexpr int kValues = 65536;
  auto *d_fast = static_cast<uint16_t *>(device_bytes(kValues * 2));
  auto *d_past = static_cast<uint8_t *>(device_bytes(kValues));
  auto *d_pair = static_cast<uint16_t *>(device_bytes(kValues * 2));
  auto *d_want = static_cast<uint16_t *>(device_bytes(kValues * 2));
  gate_kernel<<<kValues / 2 / 256, 256>>>(d_fast, d_past, d_pair, d_want);
  cuda_ok(cudaGetLastError(), "gate launch");
  cuda_ok(cudaDeviceSynchronize(), "gate sync");
  const auto fast = download<uint16_t>(d_fast, kValues);
  const auto past = download<uint8_t>(d_past, kValues);
  const auto pair = download<uint16_t>(d_pair, kValues);
  const auto want = download<uint16_t>(d_want, kValues);
  int fast_bad = 0, pair_bad = 0, past_count = 0, finite_past = 0, past_bad = 0;
  for (int u = 0; u < kValues; ++u) {
    const bool nan = (u & 0x7F80) == 0x7F80 && (u & 0x7F) != 0;
    // 1 + exp(-u) reaches 2^126 at u = -126 ln 2 = -87.34: the BF16 values from -87.5 down, and NaN.
    const bool beyond = nan || bf16_value(static_cast<uint16_t>(u)) <= -87.5F;
    if ((past[u] != 0) != beyond && past_bad++ < 4) {
      std::fprintf(stderr, "  gate fast form at 0x%04X: past %d\n", u, past[u]);
    }
    if (past[u] != 0) {
      ++past_count;
      if (!nan) ++finite_past;
    } else if (fast[u] != want[u]) {
      if (fast_bad++ < 4) std::fprintf(stderr, "  gate fast form at 0x%04X: 0x%04X, want 0x%04X\n", u, fast[u], want[u]);
    }
    if (pair[u] != want[u] && pair_bad++ < 4) {
      std::fprintf(stderr, "  gate_pairs at 0x%04X: 0x%04X, want 0x%04X\n", u, pair[u], want[u]);
    }
  }
  std::printf("  %d of 65,536 BF16 values past the fast form (%d of them not NaN)\n", past_count, finite_past);
  check(fast_bad == 0, "the gate's fast form is bf16(sigmoid(u)) at every BF16 value it takes (" +
                           std::to_string(fast_bad) + " differ)");
  check(pair_bad == 0, "gate_pairs is bf16(sigmoid(u)) at all 65,536 BF16 values (" + std::to_string(pair_bad) + " differ)");
  check(past_bad == 0, "the fast form leaves exactly NaN and u <= -87.5 to the exact one (" + std::to_string(past_bad) +
                           " differ)");
  for (void *p : {static_cast<void *>(d_fast), static_cast<void *>(d_past), static_cast<void *>(d_pair),
                  static_cast<void *>(d_want)}) {
    cudaFree(p);
  }
}

// The kernels against the frozen ones (hc_prompt8_reference.cuh), byte for byte, at every width a
// load's waves take: a wave is min(rows, 1,024) rows, its last one any of 1 to 1,024.
void reference_case(const Weights &w, PromptEightBit f) {
  const std::string label = std::string(name(f)) + " against the frozen kernels: ";
  for (int rows : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 64, 65, 127, 129, 256, 511, 512, 700, 1000, 1024}) {
    const std::string at = " at " + std::to_string(rows) + " rows";
    const DownInput din = down_input(rows, f, 0x7A0U + rows);
    for (bool raw : {true, false}) {
      const std::string what = raw ? "the down product" : "down and the activation";
      const DownRun frozen = run_down(w, f, din, rows, raw, 0, true);
      check(run_down(w, f, din, rows, raw, 0).out == frozen.out, label + what + at);
      // The split tiles' partials summed by the tile's last CTA from global memory (the device's
      // split) and across a cluster of the tile's eight CTAs (split eight), whatever the device's pick.
      check(run_down(w, f, din, rows, raw, 0, false, h8::PartialSum::Global).out == frozen.out,
            label + what + " (partials in global memory)" + at);
      check(run_down(w, f, din, rows, raw, kSegments, false, h8::PartialSum::Cluster).out == frozen.out,
            label + what + " (partials summed across a cluster)" + at);
    }
    const UpInput uin = up_input(rows, 0x7B0U + rows);
    const UpRun up_raw = run_up(w, f, uin.act, uin.normed, uin.part, rows, true, 0);
    check(up_raw.out == run_up(w, f, uin.act, uin.normed, uin.part, rows, true, 0, true).out,
          label + "the up product" + at);
    const UpRun fused = run_up(w, f, uin.act, uin.normed, uin.part, rows, false, 0);
    const UpRun frozen = run_up(w, f, uin.act, uin.normed, uin.part, rows, false, 0, true);
    check(fused.out == frozen.out && std::memcmp(fused.inj.data(), frozen.inj.data(), fused.inj.size() * 4) == 0,
          label + "up, the reduce and the inject weights" + at);
    if (rows == 1024 || rows == 700) {
      for (int groups : {1, 2, 3, 7, 16, 21, 43, 64}) {
        const UpRun o = run_up(w, f, uin.act, uin.normed, uin.part, rows, false, groups);
        check(o.out == frozen.out && std::memcmp(o.inj.data(), frozen.inj.data(), o.inj.size() * 4) == 0,
              label + "up over " + std::to_string(groups) + " CTAs a row tile" + at);
      }
    }
  }
}

// The BF16 module in fp64 with the 8-bit activations restated: the norm's BF16 rows, each stream-row
// quantized, the down product, the activation, act quantized per token, the up product, the reduce.
void reference_mix(const Weights &w, PromptEightBit f, const std::vector<uint16_t> &hidden, int row,
                   std::vector<double> &x, std::vector<double> &terms, std::vector<double> &inj) {
  std::vector<float> normed(kWidth);
  for (int s = 0; s < kStreams; ++s) {
    double squares = 0.0;
    for (int h = 0; h < kHidden; ++h) {
      const double v = bf16_value(hidden[static_cast<std::size_t>(row) * kWidth + s * kHidden + h]);
      squares += v * v;
    }
    const double inv = 1.0 / std::sqrt(squares / kHidden + kEps);
    for (int h = 0; h < kHidden; ++h) {
      const int i = s * kHidden + h;
      normed[i] = static_cast<float>(
          bf(bf16_value(hidden[static_cast<std::size_t>(row) * kWidth + i]) * inv * (1.0 + bf16_value(w.norm[i]))));
    }
  }
  std::vector<uint8_t> codes(kWidth);
  float scales[kStreams];
  for (int s = 0; s < kStreams; ++s) quantize_row(&normed[s * kHidden], kHidden, f, &codes[s * kHidden], scales[s]);
  const Matrix &down = w.down(f);
  const Matrix &up = w.up(f);
  std::vector<float> act(kRank);
  for (int k = 0; k < kRank; ++k) {
    double d = 0.0;
    for (int i = 0; i < kWidth; ++i) d += code_value(codes[i], f) * scales[i / kHidden] * down.value(k, i, f);
    d *= down.scale[k];
    const double scaled = bf(bf(d) / kStreams);
    act[k] = static_cast<float>(bf(scaled / (1.0 + std::exp(-scaled))));
  }
  std::vector<uint8_t> act_codes(kRank);
  float act_scale = 0.0F;
  quantize_act(act.data(), kRank, f, act_codes.data(), act_scale);
  x.assign(kHidden, 0.0);
  terms.assign(kHidden, 0.0);
  for (int h = 0; h < kHidden; ++h) {
    double sum = 0.0, magnitude = 0.0;
    for (int s = 0; s < kStreams; ++s) {
      const int n = s * kHidden + h;
      double u = 0.0;
      for (int k = 0; k < kRank; ++k) u += code_value(act_codes[k], f) * up.value(n, k, f);
      u *= static_cast<double>(act_scale) * up.scale[n];
      const double m = bf(1.0 / (1.0 + std::exp(-bf(u))));
      sum += bf(m * normed[n]);
      magnitude += std::fabs(bf(m * normed[n]));
    }
    x[h] = bf(sum / kStreams);
    terms[h] = magnitude / kStreams;
  }
  inj.assign(kStreams, 0.0);
  for (int s = 0; s < kStreams; ++s) {
    double raw = 0.0;
    for (int i = 0; i < kWidth; ++i) raw += bf16_value(w.inject[static_cast<std::size_t>(s) * kWidth + i]) * normed[i];
    inj[s] = bf(2.0 * bf(1.0 / (1.0 + std::exp(-bf(bf(raw) / kStreams)))));
  }
}

fn::Geometry geometry() {
  fn::Geometry g;
  g.streams = kStreams;
  g.hidden = kHidden;
  g.hc_rank = kRank;
  g.rms_norm_eps = static_cast<float>(kEps);
  return g;
}

fn::HcWeights device_weights(const Weights &w) {
  fn::HcWeights dw;
  dw.hc_norm = w.d_norm;
  dw.mix_down = {w.d_down, kRank, kWidth, fn::WeightFormat::Fp8RowScale};
  dw.mix_up = {w.d_up, kWidth, kRank, fn::WeightFormat::Fp8RowScale};
  dw.block_inject = w.d_inject;
  dw.mix_down_int8 = w.d_down_i8;
  dw.mix_up_int8 = w.d_up_i8;
  return dw;
}

struct MixOut {
  std::vector<uint16_t> x;
  std::vector<float> inj;
};

MixOut run_mix(const fn::HcWeights &dw, PromptEightBit f, const void *d_hidden, int rows, ninfer::DeviceArena &scratch,
               cudaStream_t stream = nullptr, bool reference = false) {
  const Reference frozen(reference);
  void *d_x = device_bytes(static_cast<std::size_t>(rows) * kHidden * 2);
  float *d_inj = static_cast<float *>(device_bytes(static_cast<std::size_t>(rows) * kStreams * 4));
  check(fn::fn_hc_mix(geometry(), dw, d_hidden, rows, d_x, d_inj, scratch, stream, 0, f) == 0,
        std::string("fn_hc_mix runs: ") + fn::fn_last_error());
  cuda_ok(cudaDeviceSynchronize(), "mix sync");
  MixOut out{download<uint16_t>(d_x, static_cast<std::size_t>(rows) * kHidden),
             download<float>(d_inj, static_cast<std::size_t>(rows) * kStreams)};
  cudaFree(d_x);
  cudaFree(d_inj);
  return out;
}

void mix_case(const Weights &w, PromptEightBit f, int rows, ninfer::DeviceArena &scratch) {
  const std::string label = std::string(name(f)) + " mix, " + std::to_string(rows) + " rows";
  const auto hidden = random_bf16(static_cast<std::size_t>(rows) * kWidth, 2.0, 0x4C0U + rows);
  auto *d_hidden = upload(hidden);
  const fn::HcWeights dw = device_weights(w);
  check(scratch.capacity() >= fn::fn_hc_mix_scratch_bytes(geometry(), rows), label + ": the scratch holds the mix's figure");
  const MixOut out = run_mix(dw, f, d_hidden, rows, scratch);
  const MixOut again = run_mix(dw, f, d_hidden, rows, scratch);
  check(out.x == again.x && std::memcmp(out.inj.data(), again.inj.data(), out.inj.size() * 4) == 0,
        label + ": a second run gives the same bits");
  const MixOut bf16 = run_mix(dw, PromptEightBit::Off, d_hidden, rows, scratch);
  int bad = 0, bad_inj = 0;
  double worst = 0.0, moved = 0.0;
  for (int row : sample(rows, rows > 2048 ? 12 : 24)) {
    std::vector<double> rx, rterms, rinj;
    reference_mix(w, f, hidden, row, rx, rterms, rinj);
    double rms = 0.0;
    for (double v : rx) rms += v * v;
    rms = std::sqrt(rms / kHidden);
    for (int h = 0; h < kHidden; ++h) {
      const std::size_t i = static_cast<std::size_t>(row) * kHidden + h;
      const double err = std::fabs(bf16_value(out.x[i]) - rx[h]) / (rterms[h] + 1e-3 * rms);
      worst = std::max(worst, std::isnan(err) ? 1e300 : err);
      bad += !(err <= 0x1p-5) ? 1 : 0;
      moved = std::max(moved, std::fabs(bf16_value(out.x[i]) - bf16_value(bf16.x[i])) / (rterms[h] + 1e-3 * rms));
    }
    for (int s = 0; s < kStreams; ++s) {
      bad_inj += out.inj[static_cast<std::size_t>(row) * kStreams + s] == bf16.inj[static_cast<std::size_t>(row) * kStreams + s]
                     ? 0
                     : 1;
    }
  }
  std::printf("  %s: worst %.2e of the terms against the 8-bit module (bound 2^-5); BF16 route to 8-bit moves up to %.2e\n",
              label.c_str(), worst, moved);
  check(bad == 0, label + ": " + std::to_string(bad) + " values past 2^-5 of the 8-bit module");
  check(bad_inj == 0, label + ": the inject weights (from the norm, BF16) are the BF16 route's");
  cudaFree(d_hidden);
}

// fn_hc_mix and fn_hc_mix_after on the kernels against the same calls on the frozen ones, byte for
// byte: the up launch the down launch's programmatic dependent there, a wave's act read after it.
void reference_mix_case(const Weights &w, PromptEightBit f, ninfer::DeviceArena &scratch) {
  const std::string label = std::string(name(f)) + " mix against the frozen kernels: ";
  const fn::HcWeights dw = device_weights(w);
  for (int rows : {16, 512, 2048, 8192}) {
    const auto hidden = random_bf16(static_cast<std::size_t>(rows) * kWidth, 2.0, 0x5D0U + rows);
    auto *d_hidden = upload(hidden);
    const MixOut now = run_mix(dw, f, d_hidden, rows, scratch);
    const MixOut frozen = run_mix(dw, f, d_hidden, rows, scratch, nullptr, true);
    check(now.x == frozen.x && std::memcmp(now.inj.data(), frozen.inj.data(), now.inj.size() * 4) == 0,
          label + "fn_hc_mix at " + std::to_string(rows) + " rows");
    cudaFree(d_hidden);
  }
  constexpr int rows = 2048;
  const auto hidden = random_bf16(static_cast<std::size_t>(rows) * kWidth, 2.0, 0x5E0U);
  const auto y = random_bf16(static_cast<std::size_t>(rows) * kHidden, 1.0, 0x5E1U);
  std::vector<float> pinj(static_cast<std::size_t>(rows) * kStreams);
  uint32_t seed = 0x5E2U;
  for (auto &v : pinj) v = static_cast<float>(bf(1.0 + 0.5 * uniform(seed)));
  auto *d_hidden = upload(hidden);
  auto *d_y = upload(y);
  auto *d_pinj = upload(pinj);
  void *d_h = device_bytes(hidden.size() * 2);
  void *d_x = device_bytes(static_cast<std::size_t>(rows) * kHidden * 2);
  float *d_i = static_cast<float *>(device_bytes(static_cast<std::size_t>(rows) * kStreams * 4));
  fn::PendingInject pending;
  pending.y = d_y;
  pending.inj = d_pinj;
  for (int n : {rows, 1029}) {
    std::vector<uint16_t> x[2], h[2];
    std::vector<float> inj[2];
    for (int ref = 0; ref < 2; ++ref) {
      const Reference frozen(ref == 1);
      cuda_ok(cudaMemcpy(d_h, d_hidden, hidden.size() * 2, cudaMemcpyDeviceToDevice), "copy");
      check(fn::fn_hc_mix_after(geometry(), dw, pending, d_h, n, d_x, d_i, scratch, nullptr, 0, f) == 0,
            label + "fn_hc_mix_after runs: " + fn::fn_last_error());
      cuda_ok(cudaDeviceSynchronize(), "after sync");
      x[ref] = download<uint16_t>(d_x, static_cast<std::size_t>(n) * kHidden);
      inj[ref] = download<float>(d_i, static_cast<std::size_t>(n) * kStreams);
      h[ref] = download<uint16_t>(d_h, hidden.size());
    }
    check(x[0] == x[1] && inj[0] == inj[1] && h[0] == h[1],
          label + "fn_hc_mix_after with a pending inject at " + std::to_string(n) + " rows");
  }
  for (void *p : {static_cast<void *>(d_hidden), static_cast<void *>(d_y), static_cast<void *>(d_pinj), d_h, d_x,
                  static_cast<void *>(d_i)}) {
    cudaFree(p);
  }
}

// A 2,048-row call against the same rows cut into calls of 9, 503 and 1,536 rows; the pending inject
// inside the norm against fn_hc_flush then fn_hc_mix; a captured call against its eager bytes; Off.
void mix_route_case(const Weights &w, PromptEightBit f, ninfer::DeviceArena &scratch) {
  constexpr int rows = 2048;
  const std::string label = std::string(name(f)) + " mix route: ";
  const auto hidden = random_bf16(static_cast<std::size_t>(rows) * kWidth, 2.0, 0xC07U);
  auto *d_hidden = upload(hidden);
  const fn::HcWeights dw = device_weights(w);
  const MixOut whole = run_mix(dw, f, d_hidden, rows, scratch);
  std::vector<uint16_t> cut_x;
  std::vector<float> cut_inj;
  int first = 0;
  for (int part : {9, 503, 1536}) {
    const MixOut o = run_mix(dw, f, static_cast<const uint16_t *>(d_hidden) + static_cast<std::size_t>(first) * kWidth,
                             part, scratch);
    cut_x.insert(cut_x.end(), o.x.begin(), o.x.end());
    cut_inj.insert(cut_inj.end(), o.inj.begin(), o.inj.end());
    first += part;
  }
  check(cut_x == whole.x && std::memcmp(cut_inj.data(), whole.inj.data(), cut_inj.size() * 4) == 0,
        label + "2,048 rows cut into 9, 503 and 1,536 give the uncut call's bytes");

  // The review of #937: the route is decided per call, as the dense products' is. A call of 1,024 + r
  // rows runs a full wave and a tail wave of r rows, which takes the 8-bit products too, so its rows
  // are the bytes the same rows have inside the full waves of the 2,048-row call: a prompt read after
  // a reused prefix against the cold read of it.
  for (int tail = 1; tail <= 8; ++tail) {
    const MixOut o = run_mix(dw, f, d_hidden, 1024 + tail, scratch);
    check(std::equal(o.x.begin(), o.x.end(), whole.x.begin()) &&
              std::memcmp(o.inj.data(), whole.inj.data(), o.inj.size() * 4) == 0,
          label + "a call of 1,024 + " + std::to_string(tail) +
              " rows gives the 2,048-row call's bytes, its tail wave's rows among them");
  }
  {
    const MixOut a = run_mix(dw, f, d_hidden, 1029, scratch);
    const MixOut b = run_mix(dw, f, static_cast<const uint16_t *>(d_hidden) + static_cast<std::size_t>(1029) * kWidth,
                             rows - 1029, scratch);
    std::vector<uint16_t> x = a.x;
    x.insert(x.end(), b.x.begin(), b.x.end());
    std::vector<float> inj = a.inj;
    inj.insert(inj.end(), b.inj.begin(), b.inj.end());
    check(x == whole.x && std::memcmp(inj.data(), whole.inj.data(), inj.size() * 4) == 0,
          label + "2,048 rows cut into 1,029 (1,024 + 5) and 1,019 give the uncut call's bytes");
  }

  // A pending inject: folded into each wave's norm against applied on its own first; at 1,029 rows the
  // tail wave's 5 rows take it inside their own norm too.
  const auto y = random_bf16(static_cast<std::size_t>(rows) * kHidden, 1.0, 0x1E7U);
  std::vector<float> pinj(static_cast<std::size_t>(rows) * kStreams);
  uint32_t seed = 0x99U;
  for (auto &v : pinj) v = static_cast<float>(bf(1.0 + 0.5 * uniform(seed)));
  auto *d_y = upload(y);
  auto *d_pinj = upload(pinj);
  void *d_h1 = device_bytes(hidden.size() * 2);
  void *d_h2 = device_bytes(hidden.size() * 2);
  void *d_x1 = device_bytes(static_cast<std::size_t>(rows) * kHidden * 2);
  void *d_x2 = device_bytes(static_cast<std::size_t>(rows) * kHidden * 2);
  float *d_i1 = static_cast<float *>(device_bytes(static_cast<std::size_t>(rows) * kStreams * 4));
  float *d_i2 = static_cast<float *>(device_bytes(static_cast<std::size_t>(rows) * kStreams * 4));
  fn::PendingInject pending;
  pending.y = d_y;
  pending.inj = d_pinj;
  for (int n : {rows, 1029}) {
    cuda_ok(cudaMemcpy(d_h1, d_hidden, hidden.size() * 2, cudaMemcpyDeviceToDevice), "copy");
    cuda_ok(cudaMemcpy(d_h2, d_hidden, hidden.size() * 2, cudaMemcpyDeviceToDevice), "copy");
    check(fn::fn_hc_mix_after(geometry(), dw, pending, d_h1, n, d_x1, d_i1, scratch, nullptr, 0, f) == 0,
          label + "fn_hc_mix_after runs: " + fn::fn_last_error());
    check(fn::fn_hc_flush(geometry(), pending, d_h2, n, nullptr) == 0 &&
              fn::fn_hc_mix(geometry(), dw, d_h2, n, d_x2, d_i2, scratch, nullptr, 0, f) == 0,
          label + "fn_hc_flush and fn_hc_mix run: " + fn::fn_last_error());
    cuda_ok(cudaDeviceSynchronize(), "after sync");
    check(download<uint16_t>(d_x1, static_cast<std::size_t>(n) * kHidden) ==
                  download<uint16_t>(d_x2, static_cast<std::size_t>(n) * kHidden) &&
              download<float>(d_i1, static_cast<std::size_t>(n) * kStreams) ==
                  download<float>(d_i2, static_cast<std::size_t>(n) * kStreams) &&
              download<uint16_t>(d_h1, hidden.size()) == download<uint16_t>(d_h2, hidden.size()),
          label + "a pending inject folded into the norm gives the flush-then-mix bytes at " + std::to_string(n) +
              " rows");
  }

  // Captured into a graph and replayed: its eager bytes.
  cudaStream_t stream = nullptr;
  cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  void *d_x = device_bytes(static_cast<std::size_t>(rows) * kHidden * 2);
  float *d_inj = static_cast<float *>(device_bytes(static_cast<std::size_t>(rows) * kStreams * 4));
  cuda_ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
  const int32_t rc = fn::fn_hc_mix(geometry(), dw, d_hidden, rows, d_x, d_inj, scratch, stream, 0, f);
  cuda_ok(cudaStreamEndCapture(stream, &graph), "end capture");
  check(rc == 0, label + "captures: " + fn::fn_last_error());
  cuda_ok(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
  for (int replay = 0; replay < 2; ++replay) cuda_ok(cudaGraphLaunch(exec, stream), "replay");
  cuda_ok(cudaStreamSynchronize(stream), "replay sync");
  check(download<uint16_t>(d_x, static_cast<std::size_t>(rows) * kHidden) == whole.x,
        label + "a captured call replays its eager bytes");
  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
  cudaStreamDestroy(stream);

  // Off is the route before it; an 8-bit call of 8 rows or fewer is too (the decode route): the rule
  // is the call's, whatever wave a call past 8 rows ends on.
  for (int n = 1; n <= 8; ++n) {
    const MixOut off = run_mix(dw, PromptEightBit::Off, d_hidden, n, scratch);
    const MixOut narrow = run_mix(dw, f, d_hidden, n, scratch);
    check(off.x == narrow.x && std::memcmp(off.inj.data(), narrow.inj.data(), off.inj.size() * 4) == 0,
          label + "a call of " + std::to_string(n) + " rows takes the decode route, its bytes the BF16 route's");
  }
  for (void *p : {static_cast<void *>(d_hidden), static_cast<void *>(d_y), static_cast<void *>(d_pinj), d_h1, d_h2, d_x1,
                  d_x2, static_cast<void *>(d_i1), static_cast<void *>(d_i2), d_x, static_cast<void *>(d_inj)}) {
    cudaFree(p);
  }
}

// GitHub #958: an 8-bit call's waves with their norm on one CTA a row (a pending combine inside the
// norm's load; with fn_hc_set_row_norm_rebuild on, no normed rows: the up product rebuilds them from the
// residual and the rows' inverse RMS)
// against the same call on the route before it (fn_hc_set_row_norm off: the normed rows written and
// read, the combine on its own) and, with an inject or a combine pending, against fn_hc_flush (the MoE
// combine's own kernel, the inject's) then fn_hc_mix: x, the injection weights, the residual and the
// accumulator (zeroed) byte for byte, nothing, an inject or a combine pending, at 16 rows (one narrow
// wave; its pending flushed first), 1,029 (a wave and a tail of 5) and 2,048; a folded combine leaves y
// unwritten.
// GitHub #958, round 3: the down product's wide tiles (128 and 64 rows x 128 outputs, a K sub-segment a CTA,
// the tile's CTAs one cluster) and the square one asked by name, against the frozen kernels byte for byte,
// raw and fused, at every width a load's waves take (a wave is at most 1,024 rows, its last one any of 1 to
// 1,024; a wide tile's rows past the call's among them); the 36-SM card's plan picks the wide 128 one at
// 1,024, 512 and 256 rows (launch_plan.h), which run here as they would there.
void down_form_case(const Weights &w, PromptEightBit f) {
  const std::string label = std::string(name(f)) + " down, ";
  const struct {
    h8::DownForm form;
    const char *name;
  } forms[] = {{h8::DownForm::Wide128, "the 128 x 128 tile"}, {h8::DownForm::Wide64, "the 64 x 128 tile"},
               {h8::DownForm::Square, "the 64 x 64 tile asked by name"}};
  for (int rows : {1, 2, 3, 5, 8, 9, 16, 64, 65, 127, 128, 129, 256, 384, 511, 512, 700, 1000, 1024}) {
    const std::string at = " at " + std::to_string(rows) + " rows";
    const DownInput din = down_input(rows, f, 0x958AU + rows);
    for (bool raw : {true, false}) {
      const DownRun frozen = run_down(w, f, din, rows, raw, 0, true);
      for (const auto &form : forms) {
        check(run_down(w, f, din, rows, raw, 0, false, h8::PartialSum::Auto, form.form).out == frozen.out,
              label + form.name + (raw ? ", the product," : ", and the activation,") + " is the frozen kernel's" + at);
      }
    }
  }
  // A wide tile is a split of kSegments across clusters: asked with another split or the global sum, refused.
  const DownInput din = down_input(64, f, 0x958BU);
  h8::Down d;
  d.rows = 64;
  d.rank = kRank;
  d.width = kWidth;
  d.form = h8::DownForm::Wide128;
  d.split = 4;
  auto *codes = upload(din.codes);
  auto *scales = upload(din.scales);
  d.codes = codes;
  d.scales = scales;
  d.w_codes = w.down_codes(f);
  d.w_scales = w.down_scales(f);
  d.act = static_cast<__nv_bfloat16 *>(device_bytes(64 * kRank * 2));
  d.partials = static_cast<float *>(device_bytes(h8::partial_bytes(64, kRank)));
  check(!h8::launch_down(f, d, nullptr), label + "a wide tile refuses a split of 4");
  d.split = 0;
  d.partial_sum = h8::PartialSum::Global;
  check(!h8::launch_down(f, d, nullptr), label + "a wide tile refuses the global sum");
  d.partial_sum = h8::PartialSum::Auto;
  float *partials = d.partials;
  d.partials = nullptr;
  check(!h8::launch_down(f, d, nullptr), label + "a wide tile refuses a call with no partials");
  cudaFree(codes);
  cudaFree(scales);
  cudaFree(d.act);
  cudaFree(partials);
}

// GitHub #958, round 4: rows laid out as the down writes the up's codes over `act` (Down::act_codes): each row's
// rank codes, then its fp32 scale, of the row's BF16 values by quantize_row (the format's rule restated on the
// host); the rest of the row zero.
std::vector<uint8_t> coded_rows(const std::vector<uint16_t> &act, int rows, PromptEightBit f) {
  std::vector<uint8_t> out(static_cast<std::size_t>(rows) * kRank * 2, 0);
  std::vector<float> v(kRank);
  for (int t = 0; t < rows; ++t) {
    for (int k = 0; k < kRank; ++k) v[k] = bf16_value(act[static_cast<std::size_t>(t) * kRank + k]);
    uint8_t *row = out.data() + static_cast<std::size_t>(t) * kRank * 2;
    float scale = 0.0F;
    quantize_act(v.data(), kRank, f, row, scale);
    std::memcpy(row + kRank, &scale, sizeof(scale));
  }
  return out;
}

// GitHub #958, round 4: the down product's codes for the up (Down::act_codes), on every form and sum (the
// device's, a split of 1, of kSegments across clusters and from global memory, both wide tiles), at widths
// from 1 to 1,024 rows: each row's codes and scale those of the row's activations the same call writes
// without them, byte for byte (the scale's bits too); a raw call asking for them refused.
void act_codes_case(const Weights &w, PromptEightBit f) {
  const std::string label = std::string(name(f)) + " down's codes for the up, ";
  const struct {
    h8::DownForm form;
    int split;
    h8::PartialSum sum;
    const char *name;
  } forms[] = {{h8::DownForm::Auto, 0, h8::PartialSum::Auto, "the device's form"},
               {h8::DownForm::Square, 1, h8::PartialSum::Auto, "the 64 x 64 tile unsplit"},
               {h8::DownForm::Square, kSegments, h8::PartialSum::Cluster, "the 64 x 64 tile summed across clusters"},
               {h8::DownForm::Square, kSegments, h8::PartialSum::Global, "the 64 x 64 tile summed by its last CTA"},
               {h8::DownForm::Wide128, 0, h8::PartialSum::Auto, "the 128 x 128 tile"},
               {h8::DownForm::Wide64, 0, h8::PartialSum::Auto, "the 64 x 128 tile"}};
  for (int rows : {1, 8, 9, 63, 64, 65, 127, 129, 200, 384, 511, 700, 1000, 1024}) {
    const std::string at = " at " + std::to_string(rows) + " rows";
    const DownInput din = down_input(rows, f, 0x958CU + rows);
    for (const auto &form : forms) {
      const DownRun plain = run_down(w, f, din, rows, false, form.split, false, form.sum, form.form);
      const DownRun coded = run_down(w, f, din, rows, false, form.split, false, form.sum, form.form, true);
      const std::vector<uint8_t> want = coded_rows(plain.out, rows, f);
      const auto *got = reinterpret_cast<const uint8_t *>(coded.out.data());
      int bad = 0;
      for (int t = 0; t < rows; ++t) {
        const std::size_t row = static_cast<std::size_t>(t) * kRank * 2;
        bad += std::memcmp(got + row, want.data() + row, kRank + sizeof(float)) != 0 ? 1 : 0;
      }
      check(bad == 0, label + form.name + at + ": every row's codes and scale its activations' (" + std::to_string(bad) +
                          " rows differ)");
    }
  }
  const DownInput din = down_input(64, f, 0x958DU);
  h8::Down d;
  d.rows = 64;
  d.rank = kRank;
  d.width = kWidth;
  auto *codes = upload(din.codes);
  auto *scales = upload(din.scales);
  d.codes = codes;
  d.scales = scales;
  d.w_codes = w.down_codes(f);
  d.w_scales = w.down_scales(f);
  d.act = static_cast<__nv_bfloat16 *>(device_bytes(64 * kRank * 2));
  d.partials = static_cast<float *>(device_bytes(h8::partial_bytes(64, kRank)));
  d.raw = true;
  d.act_codes = true;
  check(!h8::launch_down(f, d, nullptr), label + "a raw call refuses them");
  cudaFree(codes);
  cudaFree(scales);
  cudaFree(d.act);
  cudaFree(d.partials);
}

// GitHub #958, round 4: the up product on the down's codes (Up::act_codes), on the 64-row tile and the 128-row
// one, inject_weight spread over the row tile's CTAs, against round 3's kernel (each CTA quantizes its rows,
// inject_weight at the first run's end): the product, x and the injection weights the same bytes, at widths
// from 1 to 1,024 rows and the device's, one, seven and the most CTAs a row tile; and round 3's kernel with
// inject_weight spread so too. The 128-row tile refused without the codes.
void up_codes_case(const Weights &w, PromptEightBit f) {
  const std::string label = std::string(name(f)) + " up on the down's codes, ";
  for (int rows : {1, 5, 64, 65, 100, 128, 129, 300, 512, 700, 1024}) {
    const UpInput in = up_input(rows, 0x958EU + rows);
    const std::vector<uint8_t> coded = coded_rows(in.act, rows, f);
    for (bool raw : {true, false}) {
      const std::string at = std::string(raw ? "the product" : "x and the injection weights") + " at " +
                             std::to_string(rows) + " rows";
      const UpRun round3 = run_up(w, f, in.act, in.normed, in.part, rows, raw, 0, false, nullptr, 0, true);
      check(round3.out != std::vector<uint16_t>(round3.out.size(), 0xFFFF), label + "round 3's kernel wrote " + at);
      const auto same = [&](const UpRun &run) {
        return run.out == round3.out &&
               (raw || std::memcmp(run.inj.data(), round3.inj.data(), run.inj.size() * sizeof(float)) == 0);
      };
      check(same(run_up(w, f, in.act, in.normed, in.part, rows, raw, 0)),
            label + "round 3's kernel with inject_weight spread, " + at);
      for (int tile : {64, 128}) {
        const int most = 2 * kHidden / (tile == 64 ? 32 : 16);
        for (int groups : {0, 1, 7, most}) {
          check(same(run_up(w, f, in.act, in.normed, in.part, rows, raw, groups, false, &coded, tile)),
                label + "the " + std::to_string(tile) + "-row tile, " + (groups == 0 ? std::string("the device's") : std::to_string(groups)) +
                    " CTAs a row tile, " + at);
        }
      }
    }
  }
  {
    const UpInput in = up_input(64, 0x958FU);
    auto *d_act = upload(in.act);
    auto *d_normed = upload(in.normed);
    void *d_x = device_bytes(static_cast<std::size_t>(64) * kHidden * 2);
    h8::Up u;
    u.act = reinterpret_cast<const __nv_bfloat16 *>(d_act);
    u.rows = 64;
    u.hidden = kHidden;
    u.rank = kRank;
    u.w_codes = w.up_codes(f);
    u.w_scales = w.up_scales(f);
    u.normed = reinterpret_cast<const __nv_bfloat16 *>(d_normed);
    u.x = static_cast<__nv_bfloat16 *>(d_x);
    u.tile_rows = 128;
    check(!h8::launch_up(f, u, nullptr), label + "the 128-row tile refused without the codes");
    u.tile_rows = 96;
    u.act_codes = true;
    check(!h8::launch_up(f, u, nullptr), label + "a tile of 96 rows refused");
    cudaFree(d_act);
    cudaFree(d_normed);
    cudaFree(d_x);
  }
}

// GitHub #958, round 3: a prompt call's waves of 1,024 (the RTX 5090's plan), 512 (a 36-SM card's) and 256
// rows, each down form, and the down launch the norm launch's programmatic dependent or not: x, the injection weights, the
// residual and the accumulator the same bytes, at 1,029 and 2,048 rows, nothing, an inject or a combine
// pending.
void wave_case(const Weights &w, PromptEightBit f, ninfer::DeviceArena &scratch) {
  static const char *const kKind[] = {"nothing", "an inject", "a combine"};
  const fn::HcWeights dw = device_weights(w);
  constexpr int kMaxRows = 2048;
  const auto hidden = random_bf16(static_cast<std::size_t>(kMaxRows) * kWidth, 2.0, 0x95DU);
  const auto y_in = random_bf16(static_cast<std::size_t>(kMaxRows) * kHidden, 1.0, 0x95EU);
  std::vector<float> pinj(static_cast<std::size_t>(kMaxRows) * kStreams);
  uint32_t seed = 0x95FU;
  for (auto &v : pinj) v = static_cast<float>(bf(1.0 + 0.5 * uniform(seed)));
  std::vector<long long> acc(static_cast<std::size_t>(kMaxRows) * kHidden);
  std::vector<float> shared(acc.size());
  for (std::size_t i = 0; i < acc.size(); ++i) {
    acc[i] = static_cast<long long>(std::llround(uniform(seed) * 2.0 * 4294967296.0));
    shared[i] = static_cast<float>(uniform(seed));
  }
  const auto combine_x = random_bf16(acc.size(), 1.0, 0x960U);
  const auto w_gate = random_bf16(kHidden, 0.05, 0x961U);
  auto *d_y = upload(y_in);
  auto *d_pinj = upload(pinj);
  auto *d_shared = upload(shared);
  auto *d_cx = upload(combine_x);
  auto *d_gate = upload(w_gate);
  auto *d_acc = static_cast<long long *>(device_bytes(acc.size() * 8));
  void *d_h = device_bytes(hidden.size() * 2);
  void *d_x = device_bytes(static_cast<std::size_t>(kMaxRows) * kHidden * 2);
  float *d_i = static_cast<float *>(device_bytes(static_cast<std::size_t>(kMaxRows) * kStreams * 4));
  struct Out {
    std::vector<uint16_t> x, h;
    std::vector<float> inj;
    std::vector<long long> acc;
  };
  // 0: round 2's route (1,024-row waves, the square tile, the down launch on its own, the up quantizing its
  // rows, inject_weight at its first run's end); 1: the plan's waves and tile, the down launch dependent, the
  // down's codes on the plan's up tile (GitHub #958, round 4, as arms 2 to 4); 2: 512-row waves, the 128 x 128
  // tile; 3: 256-row waves, the 64 x 128 tile; 4: 1,024-row waves, the 128 x 128 tile, the down launch on its
  // own. GitHub #958, round 4: 5 the default (the plan's waves and tile, round 3's up); 6 the up quantizing its
  // rows, inject_weight spread; 7 the down's codes on the 64-row up tile; 8 1,024-row waves on the square
  // tile, its codes on the 128-row up tile; 9 256-row waves on the square tile, its codes on the 64-row up tile.
  constexpr int kArms = 10;
  const struct {
    int32_t wave;
    h8::DownForm form;
    bool dependent;
    h8::UpForm up;
  } arms[kArms] = {{1024, h8::DownForm::Square, false, h8::UpForm::Auto},
                   {0, h8::DownForm::Auto, true, h8::UpForm::Codes},
                   {512, h8::DownForm::Wide128, true, h8::UpForm::Codes},
                   {256, h8::DownForm::Wide64, true, h8::UpForm::Codes},
                   {1024, h8::DownForm::Wide128, false, h8::UpForm::Codes},
                   {0, h8::DownForm::Auto, true, h8::UpForm::Auto},
                   {0, h8::DownForm::Auto, true, h8::UpForm::Bf16},
                   {0, h8::DownForm::Auto, true, h8::UpForm::Codes64},
                   {1024, h8::DownForm::Square, false, h8::UpForm::Codes128},
                   {256, h8::DownForm::Square, false, h8::UpForm::Codes64}};
  for (int kind = 0; kind < 3; ++kind) {
    for (int rows : {1029, kMaxRows}) {
      const std::string label = std::string(name(f)) + " mix in waves, " + kKind[kind] + " pending, " +
                                std::to_string(rows) + " rows: ";
      fn::PendingInject pending;
      if (kind > 0) {
        pending.y = d_y;
        pending.inj = d_pinj;
      }
      if (kind == 2) {
        pending.acc = reinterpret_cast<int64_t *>(d_acc);
        pending.shared = d_shared;
        pending.x = d_cx;
        pending.w_gate = d_gate;
      }
      Out out[kArms];
      for (int arm = 0; arm < kArms; ++arm) {
        fn::fn_hc_set_wave_plan(arms[arm].wave, arms[arm].dependent);
        h8::set_down_form(arms[arm].form);
        h8::set_up_form(arms[arm].up);
        cuda_ok(cudaMemcpy(d_h, hidden.data(), hidden.size() * 2, cudaMemcpyHostToDevice), "reset hidden");
        cuda_ok(cudaMemcpy(d_acc, acc.data(), acc.size() * 8, cudaMemcpyHostToDevice), "reset acc");
        cuda_ok(cudaMemcpy(d_y, y_in.data(), y_in.size() * 2, cudaMemcpyHostToDevice), "reset y");
        cuda_ok(cudaMemset(static_cast<char *>(scratch.base()) + scratch.used(), 0xFF, scratch.capacity() - scratch.used()),
                "poison the scratch");
        cuda_ok(cudaMemset(d_x, 0xFF, static_cast<std::size_t>(kMaxRows) * kHidden * 2), "poison x");
        cuda_ok(cudaMemset(d_i, 0xFF, static_cast<std::size_t>(kMaxRows) * kStreams * 4), "poison inj");
        const int32_t rc = kind == 0 ? fn::fn_hc_mix(geometry(), dw, d_h, rows, d_x, d_i, scratch, nullptr, 0, f)
                                     : fn::fn_hc_mix_after(geometry(), dw, pending, d_h, rows, d_x, d_i, scratch, nullptr, 0, f);
        check(rc == 0, label + "arm " + std::to_string(arm) + " runs: " + fn::fn_last_error());
        cuda_ok(cudaDeviceSynchronize(), "wave sync");
        out[arm].x = download<uint16_t>(d_x, static_cast<std::size_t>(rows) * kHidden);
        out[arm].h = download<uint16_t>(d_h, static_cast<std::size_t>(rows) * kWidth);
        out[arm].inj = download<float>(d_i, static_cast<std::size_t>(rows) * kStreams);
        out[arm].acc = download<long long>(d_acc, static_cast<std::size_t>(rows) * kHidden);
      }
      fn::fn_hc_set_wave_plan();
      h8::set_down_form(h8::DownForm::Auto);
      h8::set_up_form(h8::UpForm::Auto);
      check(out[0].x != std::vector<uint16_t>(out[0].x.size(), 0xFFFF), label + "round 2's route wrote x (the comparison has power)");
      static const char *const kArm[] = {"",
                                         "the plan's down and its codes on the plan's up tile",
                                         "512-row waves' on the 128 x 128 tile",
                                         "256-row waves' on the 64 x 128 tile",
                                         "the down launch's on its own",
                                         "the default's (round 3's up)",
                                         "the up's with inject_weight spread",
                                         "the down's codes' on the 64-row up tile",
                                         "the square down tile's codes' on the 128-row up tile",
                                         "256-row waves' square tile's codes on the 64-row up tile"};
      for (int arm = 1; arm < kArms; ++arm) {
        const std::string other = std::string(kArm[arm]) + " against round 2's route";
        check(out[0].x == out[arm].x, label + "x, " + other);
        check(std::memcmp(out[0].inj.data(), out[arm].inj.data(), out[0].inj.size() * 4) == 0,
              label + "the injection weights, " + other);
        check(out[0].h == out[arm].h, label + "the residual, " + other);
        check(out[0].acc == out[arm].acc, label + "the accumulator, " + other);
      }
    }
  }
  for (void *p : {static_cast<void *>(d_y), static_cast<void *>(d_pinj), static_cast<void *>(d_shared),
                  static_cast<void *>(d_cx), static_cast<void *>(d_gate), static_cast<void *>(d_acc), d_h, d_x,
                  static_cast<void *>(d_i)}) {
    cudaFree(p);
  }
}

void row_norm_case(const Weights &w, PromptEightBit f, ninfer::DeviceArena &scratch) {
  static const char *const kKind[] = {"nothing", "an inject", "a combine"};
  const fn::HcWeights dw = device_weights(w);
  constexpr int kMaxRows = 2048;
  const auto hidden = random_bf16(static_cast<std::size_t>(kMaxRows) * kWidth, 2.0, 0x958U);
  const auto y_in = random_bf16(static_cast<std::size_t>(kMaxRows) * kHidden, 1.0, 0x959U);
  std::vector<float> pinj(static_cast<std::size_t>(kMaxRows) * kStreams);
  uint32_t seed = 0x95AU;
  for (auto &v : pinj) v = static_cast<float>(bf(1.0 + 0.5 * uniform(seed)));
  std::vector<long long> acc(static_cast<std::size_t>(kMaxRows) * kHidden);
  std::vector<float> shared(acc.size());
  for (std::size_t i = 0; i < acc.size(); ++i) {
    acc[i] = static_cast<long long>(std::llround(uniform(seed) * 2.0 * 4294967296.0));
    shared[i] = static_cast<float>(uniform(seed));
  }
  const auto combine_x = random_bf16(acc.size(), 1.0, 0x95BU);
  const auto w_gate = random_bf16(kHidden, 0.05, 0x95CU);
  auto *d_y = upload(y_in);
  auto *d_pinj = upload(pinj);
  auto *d_shared = upload(shared);
  auto *d_cx = upload(combine_x);
  auto *d_gate = upload(w_gate);
  auto *d_acc = static_cast<long long *>(device_bytes(acc.size() * 8));
  void *d_h = device_bytes(hidden.size() * 2);
  void *d_x = device_bytes(static_cast<std::size_t>(kMaxRows) * kHidden * 2);
  float *d_i = static_cast<float *>(device_bytes(static_cast<std::size_t>(kMaxRows) * kStreams * 4));
  struct Out {
    std::vector<uint16_t> x, h, y;
    std::vector<float> inj;
    std::vector<long long> acc;
  };
  for (int kind = 0; kind < 3; ++kind) {
    for (int rows : {16, 1029, kMaxRows}) {
      const std::string label = std::string(name(f)) + " mix on one CTA a row, " + kKind[kind] + " pending, " +
                                std::to_string(rows) + " rows: ";
      fn::PendingInject pending;
      if (kind > 0) {
        pending.y = d_y;
        pending.inj = d_pinj;
      }
      if (kind == 2) {
        pending.acc = reinterpret_cast<int64_t *>(d_acc);
        pending.shared = d_shared;
        pending.x = d_cx;
        pending.w_gate = d_gate;
      }
      // 0: the route of this ticket with the rebuild (fn_hc_set_row_norm_rebuild on); 1: the route before
      // it; 2: the pending applied on its own first; 3: the route of this ticket (the normed rows written
      // and read, the default: since round 2 the norm's loop over rows, its plan for this card); 4: round
      // 1's norm, a CTA a row (fn_hc_set_row_norm_loop off); 5, 6, 7: the loop on a 36-SM card's CTAs with
      // its next row loaded into registers ahead, at the row's top, and copied into the row copy ahead; 8:
      // the loop on this card's CTAs, its rows loaded at their tops; 9: the norm's loop and the up product on
      // the CTAs they take beside the expert residency's copies.
      constexpr int kArms = 10;
      Out out[kArms];
      for (int arm = 0; arm < kArms; ++arm) {
        fn::fn_hc_set_row_norm(arm != 1);
        fn::fn_hc_set_row_norm_rebuild(arm < 3);
        h8::set_beside_copies(arm == 9);
        fn::fn_hc_set_row_norm_loop(arm != 4, arm >= 5 && arm <= 7 ? 36 : 0,
                                    arm == 5 ? 1 : arm == 6 ? 0 : arm == 7 ? 2 : arm == 8 ? 0 : -1);
        cuda_ok(cudaMemcpy(d_h, hidden.data(), hidden.size() * 2, cudaMemcpyHostToDevice), "reset hidden");
        cuda_ok(cudaMemcpy(d_acc, acc.data(), acc.size() * 8, cudaMemcpyHostToDevice), "reset acc");
        cuda_ok(cudaMemcpy(d_y, y_in.data(), y_in.size() * 2, cudaMemcpyHostToDevice), "reset y");
        cuda_ok(cudaMemset(static_cast<char *>(scratch.base()) + scratch.used(), 0xFF, scratch.capacity() - scratch.used()),
                "poison the scratch");
        cuda_ok(cudaMemset(d_x, 0xFF, static_cast<std::size_t>(kMaxRows) * kHidden * 2), "poison x");
        cuda_ok(cudaMemset(d_i, 0xFF, static_cast<std::size_t>(kMaxRows) * kStreams * 4), "poison inj");
        int32_t rc = 0;
        if (kind == 0) {
          rc = fn::fn_hc_mix(geometry(), dw, d_h, rows, d_x, d_i, scratch, nullptr, 0, f);
        } else if (arm != 2) {
          rc = fn::fn_hc_mix_after(geometry(), dw, pending, d_h, rows, d_x, d_i, scratch, nullptr, 0, f);
        } else {
          rc = fn::fn_hc_flush(geometry(), pending, d_h, rows, nullptr);
          if (rc == 0) rc = fn::fn_hc_mix(geometry(), dw, d_h, rows, d_x, d_i, scratch, nullptr, 0, f);
        }
        check(rc == 0, label + "arm " + std::to_string(arm) + " runs: " + fn::fn_last_error());
        cuda_ok(cudaDeviceSynchronize(), "row norm sync");
        out[arm].x = download<uint16_t>(d_x, static_cast<std::size_t>(rows) * kHidden);
        out[arm].h = download<uint16_t>(d_h, static_cast<std::size_t>(rows) * kWidth);
        out[arm].y = download<uint16_t>(d_y, static_cast<std::size_t>(rows) * kHidden);
        out[arm].inj = download<float>(d_i, static_cast<std::size_t>(rows) * kStreams);
        out[arm].acc = download<long long>(d_acc, static_cast<std::size_t>(rows) * kHidden);
      }
      fn::fn_hc_set_row_norm(true);
      fn::fn_hc_set_row_norm_rebuild(false);
      fn::fn_hc_set_row_norm_loop(true);
      h8::set_beside_copies(false);
      const bool moved = out[1].x != std::vector<uint16_t>(out[1].x.size(), 0xFFFF);
      check(moved, label + "the route before it wrote x (the comparison has power)");
      for (int arm = 1; arm < kArms; ++arm) {
        if (kind == 0 && arm == 2) continue;
        const std::string other = arm == 1   ? "the route before it's"
                                  : arm == 2 ? "fn_hc_flush then fn_hc_mix's"
                                  : arm == 3 ? "the default's (the normed rows written and read)"
                                  : arm == 4 ? "round 1's norm's (a CTA a row)"
                                  : arm == 5 ? "the loop's on 36 CTAs, a row ahead in registers,"
                                  : arm == 6 ? "the loop's on 36 CTAs, its rows loaded at their tops,"
                                  : arm == 7 ? "the loop's on 36 CTAs, a row ahead in its copy,"
                                  : arm == 8 ? "the loop's on this card's CTAs, its rows loaded at their tops,"
                                             : "the CTAs' beside the expert residency's copies";
        check(out[0].x == out[arm].x, label + "x is " + other + ", bit for bit");
        check(std::memcmp(out[0].inj.data(), out[arm].inj.data(), out[0].inj.size() * 4) == 0,
              label + "the injection weights are " + other + ", bit for bit");
        check(out[0].h == out[arm].h, label + "the residual is " + other + ", bit for bit");
        check(out[0].acc == out[arm].acc, label + "the accumulator is " + other);
      }
      if (kind == 2) {
        check(out[0].acc == std::vector<long long>(out[0].acc.size(), 0), label + "the accumulator is zeroed");
        // A prompt call past the narrow wave's rows takes the combine inside its norms on the 8-bit route:
        // y stays as it was.
        if (rows >= 65 && f != PromptEightBit::Off) {
          check(out[0].y == std::vector<uint16_t>(y_in.begin(), y_in.begin() + out[0].y.size()),
                label + "the folded combine leaves y unwritten");
        }
      }
    }
  }
  for (void *p : {static_cast<void *>(d_y), static_cast<void *>(d_pinj), static_cast<void *>(d_shared),
                  static_cast<void *>(d_cx), static_cast<void *>(d_gate), static_cast<void *>(d_acc), d_h, d_x,
                  static_cast<void *>(d_i)}) {
    cudaFree(p);
  }
}

// GitHub #960: the pass's codes and scales of x BF16 [rows][cols] on the device (ignis_image_quantize_tokens).
struct Codes {
  std::vector<uint8_t> codes;
  std::vector<float> scales;
  bool operator==(const Codes &o) const {
    return codes == o.codes && scales.size() == o.scales.size() &&
           std::memcmp(scales.data(), o.scales.data(), scales.size() * 4) == 0;
  }
};

Codes pass_codes(const void *d_x, int rows, int cols) {
  void *d_codes = device_bytes(static_cast<std::size_t>(rows) * cols);
  float *d_scales = static_cast<float *>(device_bytes(static_cast<std::size_t>(rows) * 4));
  check(ignis_image_quantize_tokens(d_x, static_cast<uint32_t>(rows), static_cast<uint32_t>(cols), d_codes, d_scales,
                                    nullptr) == 0,
        "ignis_image_quantize_tokens runs");
  cuda_ok(cudaDeviceSynchronize(), "pass sync");
  Codes c{download<uint8_t>(d_codes, static_cast<std::size_t>(rows) * cols), download<float>(d_scales, rows)};
  cudaFree(d_codes);
  cudaFree(d_scales);
  return c;
}

// The up kernel's operands for x codes, at `hidden` (Qwen4-35B-A3B's or Flash-Next's): act, the normed
// rows (with the edge rows), and the rebuild's residual, inverse RMS and norm weights.
struct CodesInput {
  int hidden = 0, rows = 0;
  std::vector<uint16_t> act, normed, residual, norm_w;
  std::vector<float> part, inv_rms;
};

// Row 0 all zero (x zero), rows 1 and 2 below the smallest amax (448 * 2^-126: x of magnitude ~2^-128),
// row 3 an Inf among them, row 4 a NaN, as normed values and as residual ones.
CodesInput codes_input(int hidden, int rows, uint32_t seed) {
  CodesInput in;
  in.hidden = hidden;
  in.rows = rows;
  const std::size_t width = static_cast<std::size_t>(kStreams) * hidden;
  in.act = random_bf16(static_cast<std::size_t>(rows) * kRank, 0.6, seed);
  in.normed = random_bf16(static_cast<std::size_t>(rows) * width, 2.0, seed + 1);
  in.residual = random_bf16(static_cast<std::size_t>(rows) * width, 3.0, seed + 2);
  in.norm_w = random_bf16(width, 0.2, seed + 3);
  in.part.resize(static_cast<std::size_t>(rows) * kStreams * kStreams);
  for (auto &v : in.part) v = static_cast<float>(uniform(seed) * 3.0);
  in.inv_rms.resize(static_cast<std::size_t>(rows) * kStreams);
  for (auto &v : in.inv_rms) v = static_cast<float>(0.3 + 0.4 * (uniform(seed) + 1.0));
  const uint16_t inf = 0x7F80, nan = 0x7FC0;
  for (int t = 0; t < std::min(rows, 5); ++t) {
    for (std::size_t i = 0; i < width; ++i) {
      const std::size_t at = static_cast<std::size_t>(t) * width + i;
      if (t == 0) {
        in.normed[at] = 0;
        in.residual[at] = 0;
      } else if (t <= 2) {
        const uint16_t tiny = bf16_bits(std::ldexp(static_cast<float>(uniform(seed)), -128 - t));
        in.normed[at] = tiny;
        in.residual[at] = tiny;
      }
    }
    if (t == 3) {
      in.normed[static_cast<std::size_t>(t) * width + 37] = inf;
      in.residual[static_cast<std::size_t>(t) * width + 37] = inf;
    }
    if (t == 4) {
      in.normed[static_cast<std::size_t>(t) * width + hidden + 501] = nan;
      in.residual[static_cast<std::size_t>(t) * width + hidden + 501] = nan;
    }
  }
  return in;
}

struct CodesRun {
  std::vector<uint16_t> x;
  std::vector<float> inj;
  Codes codes;
  bool launched = false;
};

// One FP8 up launch of `in` (the normed rows read, or with `rebuild` rebuilt), with x's codes or not, on
// `stream`; `times` launches back to back as programmatic dependents, or one captured and replayed
// `times` times with `capture`.
CodesRun run_up_codes(const void *w_codes, const void *w_scales, const CodesInput &in, int groups, bool rebuild,
                      bool codes, int times = 1, bool capture = false, cudaStream_t stream = nullptr) {
  const std::size_t rows = static_cast<std::size_t>(in.rows), hidden = static_cast<std::size_t>(in.hidden);
  auto *d_act = upload(in.act);
  auto *d_normed = upload(in.normed);
  auto *d_residual = upload(in.residual);
  auto *d_norm_w = upload(in.norm_w);
  auto *d_part = upload(in.part);
  auto *d_inv = upload(in.inv_rms);
  void *d_x = device_bytes(rows * hidden * 2);
  float *d_inj = static_cast<float *>(device_bytes(rows * kStreams * 4));
  void *d_codes = device_bytes(rows * hidden);
  float *d_scales = static_cast<float *>(device_bytes(rows * 4));
  const std::size_t partial_bytes = h8::codes_partial_bytes(in.rows, in.hidden, groups);
  float *d_partials = static_cast<float *>(device_bytes(partial_bytes));
  cuda_ok(cudaMemset(d_partials, 0xFF, partial_bytes), "poison");
  cuda_ok(cudaMemset(d_x, 0xFF, rows * hidden * 2), "poison");
  cuda_ok(cudaMemset(d_inj, 0xFF, rows * kStreams * 4), "poison");
  cuda_ok(cudaMemset(d_codes, 0x5A, rows * hidden), "poison");
  cuda_ok(cudaMemset(d_scales, 0xFF, rows * 4), "poison");
  // The memsets run on the legacy stream, which a captured launch's non-blocking stream does not wait for.
  cuda_ok(cudaDeviceSynchronize(), "poison sync");
  h8::Up u;
  u.act = reinterpret_cast<const __nv_bfloat16 *>(d_act);
  u.rows = in.rows;
  u.hidden = in.hidden;
  u.rank = kRank;
  u.w_codes = static_cast<const uint8_t *>(w_codes);
  u.w_scales = w_scales;
  if (rebuild) {
    u.residual = reinterpret_cast<const __nv_bfloat16 *>(d_residual);
    u.inv_rms = d_inv;
    u.norm_w = reinterpret_cast<const __nv_bfloat16 *>(d_norm_w);
  } else {
    u.normed = reinterpret_cast<const __nv_bfloat16 *>(d_normed);
  }
  u.inject_part = d_part;
  u.x = static_cast<__nv_bfloat16 *>(d_x);
  u.inj = d_inj;
  u.groups = groups;
  if (codes) {
    u.x_codes = static_cast<uint8_t *>(d_codes);
    u.x_scales = d_scales;
    u.x_partials = d_partials;
    u.x_partial_bytes = partial_bytes;
  }
  CodesRun run;
  if (capture) {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cuda_ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    run.launched = h8::launch_up(PromptEightBit::Fp8, u, stream);
    cuda_ok(cudaStreamEndCapture(stream, &graph), "end capture");
    cuda_ok(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    for (int i = 0; i < times; ++i) cuda_ok(cudaGraphLaunch(exec, stream), "replay");
    cuda_ok(cudaStreamSynchronize(stream), "replay sync");
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
  } else {
    run.launched = true;
    for (int i = 0; i < times; ++i) {
      u.dependent = i > 0;
      run.launched = run.launched && h8::launch_up(PromptEightBit::Fp8, u, stream);
    }
    cuda_ok(cudaGetLastError(), "up launch");
    cuda_ok(cudaDeviceSynchronize(), "up sync");
  }
  run.x = download<uint16_t>(d_x, rows * hidden);
  run.inj = download<float>(d_inj, rows * kStreams);
  if (codes) run.codes = Codes{download<uint8_t>(d_codes, rows * hidden), download<float>(d_scales, rows)};
  for (void *p : {static_cast<void *>(d_act), static_cast<void *>(d_normed), static_cast<void *>(d_residual),
                  static_cast<void *>(d_norm_w), static_cast<void *>(d_part), static_cast<void *>(d_inv), d_x,
                  static_cast<void *>(d_inj), d_codes, static_cast<void *>(d_scales), static_cast<void *>(d_partials)}) {
    cudaFree(p);
  }
  return run;
}

// x's codes against the pass over the x the launch writes; x and the inject weights against the launch
// without codes.
void check_codes_run(const CodesRun &with, const CodesRun &without, const CodesInput &in, const std::string &label) {
  check(with.launched, label + ": the launch with x's codes is taken");
  check(with.x == without.x, label + ": x is the launch without codes' bytes");
  check(std::memcmp(with.inj.data(), without.inj.data(), with.inj.size() * 4) == 0,
        label + ": the inject weights are the launch without codes'");
  auto *d_x = upload(with.x);
  const Codes want = pass_codes(d_x, in.rows, in.hidden);
  cudaFree(d_x);
  check(with.codes == want, label + ": x's codes and scales are ignis_image_quantize_tokens' of x, byte for byte");
}

void x_codes_case(const Weights &w, ninfer::DeviceArena &scratch) {
  const PromptEightBit f = PromptEightBit::Fp8;
  std::printf("  x codes: the up product's (GitHub #960)\n");
  // The up kernel alone, Qwen4-35B-A3B's hidden.
  for (int rows : {1, 5, 8, 9, 64, 65, 127, 511, 700, 1000, 1024}) {
    const CodesInput in = codes_input(kHidden, rows, 0x960U + rows);
    for (bool rebuild : {false, true}) {
      const std::string at = "x codes, " + std::to_string(rows) + " rows" + (rebuild ? ", rebuilt rows" : "");
      const CodesRun without = run_up_codes(w.up_codes(f), w.up_scales(f), in, 0, rebuild, false);
      // Explicit splits whose whole grid fits the card at once (codes_fit), as the plan's does.
      const std::vector<int> groups = rows == 1024 ? std::vector<int>{0, 1, 3, 16, 21}
                                      : rows <= 320 ? std::vector<int>{0, 1, 7, 64}
                                                    : std::vector<int>{0, 1, 7};
      for (int gr : groups) {
        check_codes_run(run_up_codes(w.up_codes(f), w.up_scales(f), in, gr, rebuild, true), without, in,
                        at + ", " + (gr == 0 ? std::string("the device's") : std::to_string(gr)) + " CTAs a row tile");
      }
    }
  }
  {
    // Back to back as programmatic dependents, and a captured launch replayed: each reads the state the
    // one before reset.
    const CodesInput in = codes_input(kHidden, 1024, 0x961U);
    const CodesRun without = run_up_codes(w.up_codes(f), w.up_scales(f), in, 0, false, false);
    check_codes_run(run_up_codes(w.up_codes(f), w.up_scales(f), in, 0, false, true, 4), without, in,
                    "x codes, four launches back to back");
    cudaStream_t stream = nullptr;
    cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    check_codes_run(run_up_codes(w.up_codes(f), w.up_scales(f), in, 0, false, true, 3, true, stream), without, in,
                    "x codes, a captured launch replayed three times");
    cudaStreamDestroy(stream);
  }
  {
    // Refused: the INT8 format, a raw call.
    const CodesInput in = codes_input(kHidden, 64, 0x962U);
    auto *d_act = upload(in.act);
    auto *d_normed = upload(in.normed);
    void *d_x = device_bytes(static_cast<std::size_t>(64) * kHidden * 2);
    void *d_codes = device_bytes(static_cast<std::size_t>(64) * kHidden);
    float *d_scales = static_cast<float *>(device_bytes(64 * 4));
    h8::Up u;
    u.act = reinterpret_cast<const __nv_bfloat16 *>(d_act);
    u.rows = 64;
    u.hidden = kHidden;
    u.rank = kRank;
    u.w_codes = w.up_codes(PromptEightBit::Int8);
    u.w_scales = w.up_scales(PromptEightBit::Int8);
    u.normed = reinterpret_cast<const __nv_bfloat16 *>(d_normed);
    u.x = static_cast<__nv_bfloat16 *>(d_x);
    u.x_codes = static_cast<uint8_t *>(d_codes);
    u.x_scales = d_scales;
    u.x_partials = d_scales;
    u.x_partial_bytes = h8::codes_partial_bytes(64, kHidden);
    check(!h8::launch_up(PromptEightBit::Int8, u, nullptr), "x codes: the INT8 up product refuses them");
    u.w_codes = w.up_codes(f);
    u.w_scales = w.up_scales(f);
    u.raw = static_cast<__nv_bfloat16 *>(d_x);
    check(!h8::launch_up(f, u, nullptr), "x codes: a raw call refuses them");
    u.raw = nullptr;
    u.x_partial_bytes = h8::codes_partial_bytes(64, kHidden) - 4;
    check(!h8::launch_up(f, u, nullptr), "x codes: slots too small for the CTAs' row amax refuse them");
    check(h8::codes_fit(1024, kHidden) && !h8::codes_fit(1025, kHidden), "x codes: codes_fit takes a wave of 1,024 rows");
    check(!h8::codes_fit(1024, kHidden, 64), "x codes: codes_fit refuses a grid the card cannot hold at once (64 x 16)");
    for (void *p : {static_cast<void *>(d_act), static_cast<void *>(d_normed), d_x, d_codes, static_cast<void *>(d_scales)}) {
      cudaFree(p);
    }
  }
  {
    // Flash-Next's hidden, 2,560: its mix_up [4 x 2,560][256].
    constexpr int kFnHidden = 2560;
    const auto payload = fp8_payload(kStreams * kFnHidden, kRank, 0.15, 0x963U);
    auto *d_w = upload(payload);
    const void *d_ws = static_cast<const uint8_t *>(static_cast<void *>(d_w)) +
                       align256(static_cast<std::size_t>(kStreams) * kFnHidden * kRank);
    for (int rows : {9, 700, 1024}) {
      const CodesInput in = codes_input(kFnHidden, rows, 0x964U + rows);
      const CodesRun without = run_up_codes(d_w, d_ws, in, 0, false, false);
      for (int gr : {0, 5}) {
        check_codes_run(run_up_codes(d_w, d_ws, in, gr, false, true), without, in,
                        "x codes at Flash-Next's hidden, " + std::to_string(rows) + " rows, " +
                            (gr == 0 ? std::string("the device's") : std::to_string(gr)) + " CTAs a row tile");
      }
    }
    cudaFree(d_w);
  }

  // fn_hc_mix_after with MixCodes.
  const fn::HcWeights dw = device_weights(w);
  constexpr int kRows = 2048;
  const auto hidden = random_bf16(static_cast<std::size_t>(kRows) * kWidth, 2.0, 0x965U);
  const auto y = random_bf16(static_cast<std::size_t>(kRows) * kHidden, 1.0, 0x966U);
  std::vector<float> pinj(static_cast<std::size_t>(kRows) * kStreams);
  uint32_t seed = 0x967U;
  for (auto &v : pinj) v = static_cast<float>(bf(1.0 + 0.5 * uniform(seed)));
  std::vector<long long> acc(static_cast<std::size_t>(kRows) * kHidden);
  std::vector<float> shared(acc.size());
  for (std::size_t i = 0; i < acc.size(); ++i) {
    acc[i] = static_cast<long long>(std::llround(uniform(seed) * 2.0 * 4294967296.0));
    shared[i] = static_cast<float>(uniform(seed));
  }
  const auto combine_x = random_bf16(acc.size(), 1.0, 0x968U);
  const auto w_gate = random_bf16(kHidden, 0.05, 0x969U);
  auto *d_y = upload(y);
  auto *d_pinj = upload(pinj);
  auto *d_shared = upload(shared);
  auto *d_cx = upload(combine_x);
  auto *d_gate = upload(w_gate);
  auto *d_acc = static_cast<long long *>(device_bytes(acc.size() * 8));
  void *d_h = device_bytes(hidden.size() * 2);
  void *d_x = device_bytes(static_cast<std::size_t>(kRows) * kHidden * 2);
  float *d_i = static_cast<float *>(device_bytes(static_cast<std::size_t>(kRows) * kStreams * 4));
  auto *d_codes = static_cast<uint8_t *>(device_bytes(static_cast<std::size_t>(kRows) * kHidden));
  auto *d_scales = static_cast<float *>(device_bytes(static_cast<std::size_t>(kRows) * 4));
  struct Out {
    std::vector<uint16_t> x, h;
    std::vector<float> inj;
    std::vector<long long> acc;
    Codes codes;
    bool written = false;
  };
  // One call: the residual, the accumulator and y reset, the outputs poisoned; `pending` an inject (1)
  // or a combine (2); with codes or not, captured and replayed with `stream`.
  const auto mix_call = [&](PromptEightBit format, int rows, int kind, bool codes, cudaStream_t stream = nullptr) {
    fn::PendingInject pending;
    if (kind > 0) {
      pending.y = d_y;
      pending.inj = d_pinj;
    }
    if (kind == 2) {
      pending.acc = reinterpret_cast<int64_t *>(d_acc);
      pending.shared = d_shared;
      pending.x = d_cx;
      pending.w_gate = d_gate;
    }
    cuda_ok(cudaMemcpy(d_h, hidden.data(), hidden.size() * 2, cudaMemcpyHostToDevice), "reset hidden");
    cuda_ok(cudaMemcpy(d_acc, acc.data(), acc.size() * 8, cudaMemcpyHostToDevice), "reset acc");
    cuda_ok(cudaMemcpy(d_y, y.data(), y.size() * 2, cudaMemcpyHostToDevice), "reset y");
    cuda_ok(cudaMemset(d_x, 0xFF, static_cast<std::size_t>(kRows) * kHidden * 2), "poison x");
    cuda_ok(cudaMemset(d_codes, 0x5A, static_cast<std::size_t>(kRows) * kHidden), "poison codes");
    cuda_ok(cudaMemset(d_scales, 0xFF, static_cast<std::size_t>(kRows) * 4), "poison scales");
    // The memsets run on the legacy stream, which a captured call's non-blocking stream does not wait for.
    cuda_ok(cudaDeviceSynchronize(), "poison sync");
    fn::MixCodes mc;
    mc.x.codes = d_codes;
    mc.x.scales = d_scales;
    mc.x.cols = kHidden;
    int32_t rc = 0;
    if (stream != nullptr) {
      cudaGraph_t graph = nullptr;
      cudaGraphExec_t exec = nullptr;
      cuda_ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
      rc = fn::fn_hc_mix_after(geometry(), dw, pending, d_h, rows, d_x, d_i, scratch, stream, 0, format,
                               codes ? &mc : nullptr);
      cuda_ok(cudaStreamEndCapture(stream, &graph), "end capture");
      cuda_ok(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
      cuda_ok(cudaGraphLaunch(exec, stream), "replay");
      cuda_ok(cudaStreamSynchronize(stream), "replay sync");
      cudaGraphExecDestroy(exec);
      cudaGraphDestroy(graph);
    } else {
      rc = fn::fn_hc_mix_after(geometry(), dw, pending, d_h, rows, d_x, d_i, scratch, nullptr, 0, format,
                               codes ? &mc : nullptr);
    }
    check(rc == 0, std::string("x codes: fn_hc_mix_after runs: ") + fn::fn_last_error());
    cuda_ok(cudaDeviceSynchronize(), "mix sync");
    Out out;
    out.x = download<uint16_t>(d_x, static_cast<std::size_t>(rows) * kHidden);
    out.h = download<uint16_t>(d_h, static_cast<std::size_t>(rows) * kWidth);
    out.inj = download<float>(d_i, static_cast<std::size_t>(rows) * kStreams);
    out.acc = download<long long>(d_acc, static_cast<std::size_t>(rows) * kHidden);
    out.codes = Codes{download<uint8_t>(d_codes, static_cast<std::size_t>(rows) * kHidden), download<float>(d_scales, rows)};
    out.written = mc.written;
    return out;
  };
  for (int kind : {1, 2}) {
    for (int rows : {9, 16, 1029, kRows}) {
      const std::string label = std::string("x codes: fn_hc_mix_after, ") + (kind == 1 ? "an inject" : "a combine") +
                                " pending, " + std::to_string(rows) + " rows";
      const Out without = mix_call(f, rows, kind, false);
      const Out with = mix_call(f, rows, kind, true);
      // A call of 9 or 16 rows writes none: its mix's scratch (`down`'s 480 bytes a row past the code scales
      // and the inverse RMS) holds too few slots for its up CTAs' row amax (256 bytes a CTA; the RTX 5090's
      // plan gives a one-tile call 64 CTAs, so 9 to 34 rows write none there, and 65 to 68); its products
      // then quantize x, the same bytes.
      const bool expect = rows > 16;
      check(with.written == expect, label + (expect ? ": the codes are written" : ": no codes are written"));
      check(with.x == without.x && with.h == without.h && with.acc == without.acc &&
                std::memcmp(with.inj.data(), without.inj.data(), with.inj.size() * 4) == 0,
            label + ": x, the residual, the accumulator and the inject weights are the call without codes'");
      if (expect) {
        auto *d_xw = upload(with.x);
        check(with.codes == pass_codes(d_xw, rows, kHidden),
              label + ": x's codes and scales are ignis_image_quantize_tokens' of x, byte for byte");
        cudaFree(d_xw);
      }
    }
  }
  {
    cudaStream_t stream = nullptr;
    cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    const Out eager = mix_call(f, kRows, 2, true);
    const Out replayed = mix_call(f, kRows, 2, true, stream);
    check(replayed.written, "x codes: a captured fn_hc_mix_after writes the codes");
    check(replayed.x == eager.x, "x codes: a captured fn_hc_mix_after replays its eager x");
    check(replayed.codes == eager.codes, "x codes: a captured fn_hc_mix_after replays its eager codes and scales");
    {
      auto *d_xr = upload(replayed.x);
      check(replayed.codes == pass_codes(d_xr, kRows, kHidden),
            "x codes: a captured fn_hc_mix_after's codes are ignis_image_quantize_tokens' of its x");
      cudaFree(d_xr);
    }
    cudaStreamDestroy(stream);
  }
  // None written: a call of 8 rows (the decode route), the INT8 format, Off, the frozen kernels.
  check(!mix_call(f, 8, 1, true).written, "x codes: a call of 8 rows writes none");
  check(!mix_call(PromptEightBit::Int8, kRows, 1, true).written, "x codes: an INT8 call writes none");
  check(!mix_call(PromptEightBit::Off, kRows, 1, true).written, "x codes: a BF16 call writes none");
  {
    const Reference frozen(true);
    check(!mix_call(f, kRows, 1, true).written, "x codes: a call on the frozen kernels writes none");
  }
  for (void *p : {static_cast<void *>(d_y), static_cast<void *>(d_pinj), static_cast<void *>(d_shared),
                  static_cast<void *>(d_cx), static_cast<void *>(d_gate), static_cast<void *>(d_acc), d_h, d_x,
                  static_cast<void *>(d_i), static_cast<void *>(d_codes), static_cast<void *>(d_scales)}) {
    cudaFree(p);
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
  fn::fn_hc_prepare();
  for (PromptEightBit f : {PromptEightBit::Fp8, PromptEightBit::Int8}) {
    if (!fn::fn_hc_prepare_eight_bit(f)) {
      std::fprintf(stderr, "FATAL: the %s prompt products have no image on this device\n", name(f));
      return 1;
    }
  }
  check(!fn::fn_hc_prepare_eight_bit(PromptEightBit::Off), "Off prepares nothing");

  Weights w;
  w.down_payload = fp8_payload(kRank, kWidth, 0.03, 5);
  w.up_payload = fp8_payload(kWidth, kRank, 0.15, 6);
  w.down8 = fp8_matrix(w.down_payload, kRank, kWidth);
  w.up8 = fp8_matrix(w.up_payload, kWidth, kRank);
  w.down_i8 = int8_matrix(w.down_payload, kRank, kWidth);
  w.up_i8 = int8_matrix(w.up_payload, kWidth, kRank, true);
  w.d_down = upload(w.down_payload);
  w.d_up = upload(w.up_payload);
  w.d_down_i8 = device_bytes(h8::int8_bytes(kRank, kWidth));
  w.d_up_i8 = device_bytes(h8::int8_bytes(kWidth, kRank));
  check(h8::int8_weights(w.d_down, kRank, kWidth, w.d_down_i8, nullptr) &&
            h8::int8_weights(w.d_up, kWidth, kRank, w.d_up_i8, nullptr, true),
        "int8_weights takes both mixes' shapes");
  cuda_ok(cudaDeviceSynchronize(), "int8 weights");
  w.norm = random_bf16(kWidth, 0.2, 1);
  w.inject = random_bf16(static_cast<std::size_t>(kStreams) * kWidth, 0.02, 4);
  w.d_norm = upload(w.norm);
  w.d_inject = upload(w.inject);

  std::printf("INT8 weights against the W8 rule\n");
  weights_case(w);
  std::printf("the up kernel's gate at every BF16 value\n");
  gate_case();
  // Compute capability 9.0 and later run a down call's split tiles as clusters: the checks against the
  // frozen kernels below take that path on this card, so it must be there.
  for (PromptEightBit f : {PromptEightBit::Fp8, PromptEightBit::Int8}) {
    const int tiles = h8::down_cluster_tiles(f);
    std::printf("  %s down: %d clusters of %d CTAs at once\n", name(f), tiles, kSegments);
    check(tiles > 0, std::string(name(f)) + " down runs clusters here");
  }
  std::printf("the products against fp64 bounds\n");
  for (PromptEightBit f : {PromptEightBit::Fp8, PromptEightBit::Int8}) {
    for (int rows : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 512, 700, 1024}) {
      down_oracle(w, f, rows);
      up_oracle(w, f, rows);
    }
  }
  std::printf("epilogues, splits, tiles and cuts\n");
  for (PromptEightBit f : {PromptEightBit::Fp8, PromptEightBit::Int8}) geometry_case(w, f);
  std::printf("against the kernels as #943 first shipped them\n");
  for (PromptEightBit f : {PromptEightBit::Fp8, PromptEightBit::Int8}) reference_case(w, f);
  std::printf("the down product's tiles (GitHub #958, round 3)\n");
  for (PromptEightBit f : {PromptEightBit::Fp8, PromptEightBit::Int8}) down_form_case(w, f);
  std::printf("the up product's codes written once by the down, its 128-row tile (GitHub #958, round 4)\n");
  for (PromptEightBit f : {PromptEightBit::Fp8, PromptEightBit::Int8}) {
    act_codes_case(w, f);
    up_codes_case(w, f);
  }
  std::printf("the mix's 8-bit route\n");
  ninfer::DeviceArena scratch(64u << 20);
  for (PromptEightBit f : {PromptEightBit::Fp8, PromptEightBit::Int8}) {
    for (int rows : {16, 512, 2048, 8192}) mix_case(w, f, rows, scratch);
    mix_route_case(w, f, scratch);
    reference_mix_case(w, f, scratch);
  }
  // GitHub #958: the MoE combine's own kernel (a pending combine flushed, the route before it) needs
  // the MoE ops prepared.
  const ignis_moe_geometry moe = IGNIS_MOE_QWEN4_35B_A3B;
  if (ignis_moe_prepare(&moe) != 0) {
    std::fprintf(stderr, "FATAL: ignis_moe_prepare: %s\n", ignis_moe_last_error());
    return 1;
  }
  // GitHub #958, round 4: the norm's routes (the rows rebuilt among them) and x's codes on the default up route
  // and on the down's codes, the plan's up tile.
  for (h8::UpForm up : {h8::UpForm::Auto, h8::UpForm::Codes}) {
    h8::set_up_form(up);
    std::printf("the norm on one CTA a row and in a loop over rows (GitHub #958), the up %s\n",
                up == h8::UpForm::Auto ? "on round 3's route" : "on the down's codes");
    for (PromptEightBit f : {PromptEightBit::Fp8, PromptEightBit::Int8, PromptEightBit::Off}) {
      row_norm_case(w, f, scratch);
    }
  }
  h8::set_up_form(h8::UpForm::Auto);
  std::printf("a prompt call's waves and its down launch (GitHub #958, round 3)\n");
  for (PromptEightBit f : {PromptEightBit::Fp8, PromptEightBit::Int8, PromptEightBit::Off}) {
    wave_case(w, f, scratch);
  }
  for (h8::UpForm up : {h8::UpForm::Auto, h8::UpForm::Codes}) {
    h8::set_up_form(up);
    std::printf("x's FP8 activations by the up product (GitHub #960), the up %s\n",
                up == h8::UpForm::Auto ? "on round 3's route" : "on the down's codes");
    x_codes_case(w, scratch);
  }
  h8::set_up_form(h8::UpForm::Auto);
  if (g_failed != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failed);
    return 1;
  }
  std::printf("all checks passed\n");
  return 0;
}
