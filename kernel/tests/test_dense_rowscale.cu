// The dense prefill's row-scale matrices against their definition and fp64 bounds -- OURS (GitHub
// #942, spec #937; kernel/include/ignis_dense_prefill.h, "Row-scale matrices"): Qwen4-35B-A3B's
// dense prompt products INT8 by INT8, on every shape the route runs, at chunk widths 16, 512,
// 2,048 and 8,192.
//
//   W8       the conversion of an FP8 row-scale payload against a host restatement of the
//            header's arithmetic (GitHub #971: each row's 128-input groups rotated first, the
//            kernel's Hadamard restated operation for operation), every code and every scale bit
//            for bit: a payload of every E4M3 code (subnormals, 448, a zero row, a NaN row), and
//            the realistic payloads below.
//   A8       the quantize launch's codes and scales against the host restatement, rotated the same
//            way, bit for bit, at every width (a zero row and an Inf row among them).
//   int32    the GEMM's accumulators against an exact integer reference on the CUDA cores (dp4a,
//            no tensor core, on row-major copies of the host's codes, so the blocked layouts are
//            checked too), at every tile height, depth and raster, every width.
//   outputs  y at the plan the card's SM count picks, and at the plans 36 and 84 SMs pick (an
//            RTX 5060 Ti's and an RTX 5080's), against the header's definition from the exact
//            accumulators, every output bit (NaN for NaN), and against the fp64 value
//            Y = a_scale w_scale acc within |y - Y| <= (2^-8 + 2^-21) |Y| (BF16) or 2^-21 |Y|
//            (fp32); the shared expert's gate | up through the split into two fp32 buffers.
//   cuts     a call of 700 rows from row 100 writes the bytes the full call wrote for those rows.
//   split    GitHub #942's lever, ignis_dense_rowscale_linear with its last wave split: every byte
//            the whole GEMM writes (quantize, then ignis_dense_rowscale_gemm), at widths 16, 100,
//            512, 1,000, 2,048, 4,096 and 8,192 (a load's chunks and a last chunk of any size), at
//            the plans the card's, 84 and 36 SMs pick and at splits no plan picks (1, 3, 37 and the
//            card's SMs of CTAs, after no, half or all but a wave of the tiles run whole, both tile
//            heights, both rasters).
//   fn_linear  the Flash-Next program's linear (kernel/src/flash_next/linear.cu) on a weight marked
//            for INT8, whose copy the call converts into its scratch (GitHub #971): a call that
//            takes 8-bit activations (the flag, past the GEMV's 8 rows, a matrix of 1,024 outputs
//            or more) writes the bytes of the ops on a copy converted once, at 2,048 and at 9 rows, the 9
//            the 2,048-row call's first 9; one of 8 rows, one without the flag and a matrix the
//            rule does not take write ignis_fp8_linear's bytes; a flagged call captured into a
//            graph and replayed writes its eager bytes.
//   route    which loads run INT8 (prompt_route_is_int8): INT8 named on any card, auto below compute
//            capability 12, never with FP8.
//   rejects  the arguments the ops refuse.
//
// The realistic payloads come from BF16 weights through ignis_fp8_quantize_rows, as a checkpoint's
// FP8 matrix is made; the activations are per-row scaled with an outlier every 97 inputs. Beside
// the checks, per shape, the relative RMS the INT8 product adds against the fp64 product of the FP8
// weights and the BF16 activations (the BF16-activation route's), on 64 sampled rows: a figure, not
// a pass/fail.
//
// Not labelled sm120a-only: every kernel fits sm_86. No fixture: nothing to skip.

#include "dense_prefill_internal.cuh"
#include "flash_next/flash_next_internal.h"
#include "fp8_test_common.h"
#include "ignis_f6_linear.h"
#include "ignis_fp8_linear.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace moe_test;

namespace {

constexpr uint32_t kWidths[] = {16, 512, 2048, 8192};
constexpr uint32_t kSplitWidths[] = {16, 100, 512, 1000, 2048, 4096, 8192};
constexpr uint32_t kMaxTokens = 8192;

struct Shape {
  const char *name;
  uint32_t out, in;
  uint32_t y_f32;  // the route's output: BF16, or fp32 for the shared expert's
  uint32_t split;  // the shared expert's gate | up: two outputs of `split` columns
};
// Every dense prompt product the route runs: the GDN's qkv (and the attention's q), z and out (and
// the attention's o), the shared expert's gate | up and down.
constexpr Shape kShapes[] = {
    {"GDN qkv, attention q", 8192, 2048, 0, 0},
    {"GDN z", 4096, 2048, 0, 0},
    {"GDN out, attention o", 2048, 4096, 0, 0},
    {"shared gate | up", 1024, 2048, 1, 512},
    {"shared down", 2048, 512, 1, 0},
};

uint64_t align256(uint64_t v) { return (v + 255) / 256 * 256; }

void rc(int32_t code, const std::string &what) {
  if (code != 0) {
    std::fprintf(stderr, "FATAL: %s: %s\n", what.c_str(), ignis_trellis_last_error());
    std::exit(EXIT_FAILURE);
  }
}

// ---- host restatement of the header's arithmetic --------------------------------------------------

// q = clamp(rn(v * to_q), -127, 127), the products in fp32.
int8_t code_of(float v, float to_q) {
  const float p = v * to_q;
  if (!(p == p)) return 0;
  const float r = std::nearbyint(std::fmin(std::fmax(p, -127.0f), 127.0f));
  return static_cast<int8_t>(r);
}

// The kernels' 128-wide Hadamard (moe_common.cuh's warp_hadamard128), its fp32 operations in its
// order: lane l holds entries 4 l .. 4 l + 3; then each entry times 1 / sqrt(128).
void host_hadamard128(float *v) {
  float l[32][4];
  for (int lane = 0; lane < 32; ++lane) {
    const float *p = v + 4 * lane;
    const float a = p[0] + p[1], b = p[0] - p[1], c = p[2] + p[3], d = p[2] - p[3];
    l[lane][0] = a + c;
    l[lane][1] = b + d;
    l[lane][2] = a - c;
    l[lane][3] = b - d;
  }
  for (int m = 1; m < 32; m <<= 1) {
    float n[32][4];
    for (int lane = 0; lane < 32; ++lane) {
      for (int i = 0; i < 4; ++i) {
        const float o = l[lane ^ m][i];
        n[lane][i] = (lane & m) != 0 ? o - l[lane][i] : l[lane][i] + o;
      }
    }
    std::memcpy(l, n, sizeof(l));
  }
  for (int lane = 0; lane < 32; ++lane)
    for (int i = 0; i < 4; ++i) v[4 * lane + i] = l[lane][i] * 0.08838834764831845f;
}

// A row of `in` values, each 128-input group rotated (GitHub #971).
void rotate_row(std::vector<float> &row) {
  for (size_t b = 0; b + 128 <= row.size(); b += 128) host_hadamard128(row.data() + b);
}

struct W8 {
  std::vector<int8_t> q;  // [out][in], row-major
  std::vector<float> scale;
};

// The W8 of a payload [rows][in] (row-scale-v1).
W8 host_w8(const std::vector<uint8_t> &payload, uint32_t rows, uint32_t in) {
  W8 w;
  w.q.assign(static_cast<size_t>(rows) * in, 0);
  w.scale.assign(rows, 0.0f);
  const size_t scale_at = align256(static_cast<uint64_t>(rows) * in);
  std::vector<float> row(in);
  for (uint32_t n = 0; n < rows; ++n) {
    float amax = 0.0f;
    bool nan = false;
    for (uint32_t k = 0; k < in; ++k) {
      row[k] = e4m3_to_f32(payload[static_cast<size_t>(n) * in + k]);
      if (std::isnan(row[k])) nan = true;
    }
    rotate_row(row);
    for (uint32_t k = 0; k < in && !nan; ++k) amax = std::fmax(amax, std::fabs(row[k]));
    uint16_t sb;
    std::memcpy(&sb, &payload[scale_at + 2 * static_cast<size_t>(n)], 2);
    const bool live = !nan && amax > 0.0f;
    if (!live) {
      w.scale[n] = nan ? NAN : 0.0f;
      continue;
    }
    const float to_q = 127.0f / amax;
    w.scale[n] = (amax / 127.0f) * bf16_to_f32(sb);
    for (uint32_t k = 0; k < in; ++k) w.q[static_cast<size_t>(n) * in + k] = code_of(row[k], to_q);
  }
  return w;
}

struct A8 {
  std::vector<int8_t> q;  // [tokens][in], row-major
  std::vector<float> scale;
};

A8 host_a8(const std::vector<uint16_t> &x, uint32_t tokens, uint32_t in) {
  A8 a;
  a.q.assign(static_cast<size_t>(tokens) * in, 0);
  a.scale.assign(tokens, 0.0f);
  std::vector<float> row(in);
  for (uint32_t t = 0; t < tokens; ++t) {
    float amax = 0.0f;
    bool bad = false;
    for (uint32_t k = 0; k < in; ++k) {
      row[k] = bf16_to_f32(x[static_cast<size_t>(t) * in + k]);
      if (!(std::fabs(row[k]) <= 3.402823466e38f)) bad = true;
    }
    rotate_row(row);
    for (uint32_t k = 0; k < in && !bad; ++k) amax = std::fmax(amax, std::fabs(row[k]));
    if (bad || amax == 0.0f) {
      a.scale[t] = bad ? NAN : 0.0f;
      continue;
    }
    const float to_q = 127.0f / amax;
    a.scale[t] = amax / 127.0f;
    for (uint32_t k = 0; k < in; ++k) a.q[static_cast<size_t>(t) * in + k] = code_of(row[k], to_q);
  }
  return a;
}

bool same_bits(float a, float b) {
  if (std::isnan(a) && std::isnan(b)) return true;
  uint32_t x, y;
  std::memcpy(&x, &a, 4);
  std::memcpy(&y, &b, 4);
  return x == y;
}

// ---- device references ----------------------------------------------------------------------------

// acc[t][n] = sum_k a[t][k] w[n][k] on row-major codes, dp4a on the CUDA cores: 64 x 64 outputs a
// CTA, 4 x 4 a thread.
__global__ void __launch_bounds__(256) ref_int_gemm(const int8_t *a, const int8_t *w, int tokens, int in, int out,
                                                   int32_t *acc) {
  __shared__ int32_t as[64][17];
  __shared__ int32_t ws[64][17];
  const int tx = threadIdx.x & 15;
  const int ty = threadIdx.x >> 4;
  const int n0 = blockIdx.x * 64;
  const int t0 = blockIdx.y * 64;
  int32_t c[4][4] = {};
  for (int k0 = 0; k0 < in; k0 += 64) {
    for (int i = threadIdx.x; i < 64 * 16; i += 256) {
      const int r = i >> 4;
      const int wd = i & 15;
      const int t = t0 + r;
      as[r][wd] = t < tokens ? *reinterpret_cast<const int32_t *>(a + static_cast<size_t>(t) * in + k0 + 4 * wd) : 0;
      ws[r][wd] = *reinterpret_cast<const int32_t *>(w + static_cast<size_t>(n0 + r) * in + k0 + 4 * wd);
    }
    __syncthreads();
#pragma unroll
    for (int wd = 0; wd < 16; ++wd) {
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) c[i][j] = __dp4a(as[ty * 4 + i][wd], ws[tx * 4 + j][wd], c[i][j]);
    }
    __syncthreads();
  }
  for (int i = 0; i < 4; ++i) {
    const int t = t0 + ty * 4 + i;
    if (t >= tokens) continue;
    for (int j = 0; j < 4; ++j) acc[static_cast<size_t>(t) * out + n0 + tx * 4 + j] = c[i][j];
  }
}

struct Tally {
  unsigned long long mismatches;  // outputs whose bits differ from the definition's
  unsigned long long first;       // the first such output's index + 1, 0 for none
  unsigned int worst_bits;        // the worst share of the fp64 bound, fp32 bits (non-negative)
  unsigned int over;              // outputs past the fp64 bound
};

// Each output against the definition from the exact accumulators, every bit, and against the fp64
// bound. y [tokens][ldy] (column n at n, or under a split the head's half in y or y2).
__global__ void check_outputs(const int32_t *acc, const float *a_scale, const float *w_scale, int tokens, int out,
                              const void *y, const void *y2, int ldy, int split, int y_f32, Tally *tally) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<size_t>(tokens) * out) return;
  const int t = static_cast<int>(i / out);
  const int n = static_cast<int>(i % out);
  const float v = __fmul_rn(__fmul_rn(a_scale[t], __int2float_rn(acc[i])), w_scale[n]);
  const void *dst = y;
  int col = n;
  if (split != 0) {
    const int within = n % (2 * split);
    dst = within < split ? y : y2;
    col = (n / (2 * split)) * split + (within < split ? within : within - split);
  }
  const size_t at = static_cast<size_t>(t) * ldy + col;
  float got, want;
  if (y_f32 != 0) {
    got = static_cast<const float *>(dst)[at];
    want = v;
  } else {
    got = __bfloat162float(static_cast<const __nv_bfloat16 *>(dst)[at]);
    want = __bfloat162float(__float2bfloat16_rn(v));
  }
  const bool same = (got != got && want != want) || __float_as_uint(got) == __float_as_uint(want);
  if (!same) {
    if (atomicAdd(&tally->mismatches, 1ULL) == 0ULL) tally->first = i + 1;
  }
  const double Y = static_cast<double>(a_scale[t]) * static_cast<double>(w_scale[n]) * static_cast<double>(acc[i]);
  if (Y == Y && fabs(Y) < 1e300) {
    const double rel = (y_f32 != 0 ? 0.0 : 0x1p-8) + 0x1p-21;
    const double err = fabs(static_cast<double>(got) - Y);
    const double bound = rel * fabs(Y);
    if (!(err <= bound)) atomicAdd(&tally->over, 1U);
    if (bound > 0.0) atomicMax(&tally->worst_bits, __float_as_uint(static_cast<float>(err / bound)));
  }
}

// The int32 words of a and b that differ, as `diffs`.
__global__ void count_diffs(const int32_t *a, const int32_t *b, size_t n, unsigned long long *diffs) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n && a[i] != b[i]) atomicAdd(diffs, 1ULL);
}

// ---- fixtures --------------------------------------------------------------------------------------

// A realistic FP8 row-scale payload [rows][in]: BF16 weights of a per-row magnitude, roughly normal
// (the sum of four uniforms), quantized to E4M3 per row on the device as a checkpoint's are.
std::vector<uint8_t> realistic_payload(uint32_t seed, uint32_t rows, uint32_t in, DeviceBytes &device) {
  std::vector<uint16_t> w(static_cast<size_t>(rows) * in);
  for (uint32_t n = 0; n < rows; ++n) {
    const float mag = 0.02f * (0.5f + std::fabs(hash_uniform(seed + 7, n, 1.0f)));
    for (uint32_t k = 0; k < in; ++k) {
      const uint64_t i = static_cast<uint64_t>(n) * in + k;
      float s = 0.0f;
      for (uint32_t j = 0; j < 4; ++j) s += hash_uniform(seed + j, 4 * i + j, 1.0f);
      w[i] = f32_to_bf16(mag * s);
    }
  }
  DeviceBytes wd(w.size() * 2);
  upload(wd, w);
  device = DeviceBytes(ignis_fp8_payload_bytes(rows, in));
  if (ignis_fp8_quantize_rows(wd.p, rows, in, device.p, nullptr) != 0) {
    std::fprintf(stderr, "FATAL: ignis_fp8_quantize_rows: %s\n", ignis_fp8_linear_last_error());
    std::exit(EXIT_FAILURE);
  }
  MOE_CUDA(cudaDeviceSynchronize());
  return download<uint8_t>(device.p, device.bytes);
}

// BF16 activations [tokens][in]: each row its own magnitude, an outlier every 97 inputs; row 3 all
// zeros and row 5 holding an Inf (each only when the call reads it).
std::vector<uint16_t> activations(uint32_t seed, uint32_t tokens, uint32_t in) {
  std::vector<uint16_t> x(static_cast<size_t>(tokens) * in);
  for (uint32_t t = 0; t < tokens; ++t) {
    const float mag = std::ldexp(1.0f, static_cast<int>(hash_u32(seed + 1, t) % 9) - 4);
    for (uint32_t k = 0; k < in; ++k) {
      const size_t i = static_cast<size_t>(t) * in + k;
      float v = mag * hash_uniform(seed, i, 1.0f);
      if ((k + 13 * t) % 97 == 0) v *= 20.0f;
      if (t == 3) v = 0.0f;
      x[i] = f32_to_bf16(v);
    }
    if (t == 5) x[static_cast<size_t>(t) * in + in / 2] = 0x7F80;  // +Inf
  }
  return x;
}

// The codes of a blocked INT8 copy [out][in] back to row-major.
std::vector<int8_t> unblock(const std::vector<int8_t> &blocked, uint32_t out, uint32_t in) {
  std::vector<int8_t> q(static_cast<size_t>(out) * in);
  for (uint32_t n = 0; n < out; ++n)
    for (uint32_t k = 0; k < in; ++k)
      q[static_cast<size_t>(n) * in + k] = blocked[(static_cast<size_t>(n >> 7) * (in / 64) + (k >> 6)) * 8192 + (n & 127) * 64 + (k & 63)];
  return q;
}

// The codes of the activations [in / 64][tokens][64] back to row-major.
std::vector<int8_t> unslab(const std::vector<int8_t> &slabs, uint32_t tokens, uint32_t in) {
  std::vector<int8_t> q(static_cast<size_t>(tokens) * in);
  for (uint32_t t = 0; t < tokens; ++t)
    for (uint32_t k = 0; k < in; ++k)
      q[static_cast<size_t>(t) * in + k] = slabs[(static_cast<size_t>(k >> 6) * tokens + t) * 64 + (k & 63)];
  return q;
}

// ---- arms --------------------------------------------------------------------------------------------

// W8 of a payload holding every E4M3 code: rows 0..255 cycle through the codes, row 7 all zeros,
// row 9 a NaN code among them.
void w8_codes_arm() {
  std::printf("W8 of every E4M3 code\n");
  constexpr uint32_t rows = 256, in = 512;
  Fp8Matrix m = make_fp8(0x942u, rows, in, 0.01f);
  for (uint32_t n = 0; n < rows; ++n)
    for (uint32_t k = 0; k < in; ++k) m.payload[static_cast<size_t>(n) * in + k] = static_cast<uint8_t>((n + 3 * k) & 0xFF);
  for (uint32_t k = 0; k < in; ++k) m.payload[7 * in + k] = (k & 1) ? 0x80 : 0x00;  // +0 and -0
  for (uint32_t n = 0; n < rows; ++n)
    for (uint32_t k = 0; k < in; ++k)
      if (n != 9 && (m.payload[static_cast<size_t>(n) * in + k] & 0x7F) == 0x7F) m.payload[static_cast<size_t>(n) * in + k] ^= 1;
  m.payload[9 * in + 11] = 0x7F;
  DeviceBytes payload(m.payload.size());
  upload(payload, m.payload);
  DeviceBytes dense(ignis_dense_rowscale_weight_bytes(in, rows));
  rc(ignis_dense_rowscale_convert(payload.p, rows, in, dense.p, rows, 0, nullptr), "convert");
  MOE_CUDA(cudaDeviceSynchronize());
  const W8 want = host_w8(m.payload, rows, in);
  const std::vector<int8_t> got = unblock(download<int8_t>(dense.p, static_cast<size_t>(rows) * in), rows, in);
  const std::vector<float> scales = download<float>(static_cast<const char *>(dense.p) + align256(static_cast<uint64_t>(rows) * in), rows);
  size_t codes_off = 0, scales_off = 0;
  for (size_t i = 0; i < got.size(); ++i) codes_off += got[i] != want.q[i];
  for (uint32_t n = 0; n < rows; ++n) scales_off += !same_bits(scales[n], want.scale[n]);
  check(codes_off == 0 && scales_off == 0, "W8 of every code: " + std::to_string(codes_off) + " codes and " +
                                               std::to_string(scales_off) + " scales differ from the definition");
  check(scales[7] == 0.0f && std::isnan(scales[9]), "a zero row's scale is 0 and a NaN row's NaN");
  std::printf("  %zu codes and %u scales, %zu and %zu off\n", got.size(), rows, codes_off, scales_off);
}

double g_worst = 0.0;

// One shape at every width.
void shape_arm(const Shape &s, int sms) {
  std::printf("%s [%u x %u], %s out%s\n", s.name, s.out, s.in, s.y_f32 ? "fp32" : "BF16", s.split ? ", split" : "");
  const uint32_t seed = 0x9420u + s.out + 3 * s.in;
  // The INT8 copy: one payload, or under a split gate and up into one copy.
  DeviceBytes dense(ignis_dense_rowscale_weight_bytes(s.in, s.out));
  std::vector<int8_t> wq;
  std::vector<float> wscale;
  std::vector<std::vector<uint8_t>> payloads;
  std::vector<DeviceBytes> payload_dev;
  const uint32_t parts = s.split ? 2 : 1, part_rows = s.out / parts;
  for (uint32_t p = 0; p < parts; ++p) {
    payload_dev.emplace_back();
    payloads.push_back(realistic_payload(seed + 101 * p, part_rows, s.in, payload_dev.back()));
    rc(ignis_dense_rowscale_convert(payload_dev.back().p, part_rows, s.in, dense.p, s.out, p * part_rows, nullptr), "convert");
    const W8 w = host_w8(payloads.back(), part_rows, s.in);
    wq.insert(wq.end(), w.q.begin(), w.q.end());
    wscale.insert(wscale.end(), w.scale.begin(), w.scale.end());
  }
  MOE_CUDA(cudaDeviceSynchronize());
  {
    const std::vector<int8_t> got = unblock(download<int8_t>(dense.p, static_cast<size_t>(s.out) * s.in), s.out, s.in);
    const std::vector<float> scales = download<float>(static_cast<const char *>(dense.p) + align256(static_cast<uint64_t>(s.out) * s.in), s.out);
    size_t off = 0;
    for (size_t i = 0; i < got.size(); ++i) off += got[i] != wq[i];
    for (uint32_t n = 0; n < s.out; ++n) off += !same_bits(scales[n], wscale[n]);
    check(off == 0, std::string(s.name) + ": W8 differs from the definition at " + std::to_string(off) + " codes or scales");
  }
  DeviceBytes wq_dev(wq.size()), wscale_dev(wscale.size() * 4);
  upload(wq_dev, wq);
  upload(wscale_dev, wscale);

  const std::vector<uint16_t> x = activations(seed + 5, kMaxTokens, s.in);
  const A8 a = host_a8(x, kMaxTokens, s.in);
  DeviceBytes x_dev(x.size() * 2), aq_dev(a.q.size()), ascale_dev(a.scale.size() * 4);
  upload(x_dev, x);
  upload(aq_dev, a.q);
  upload(ascale_dev, a.scale);
  DeviceBytes act(ignis_dense_rowscale_activation_bytes(s.in, kMaxTokens));
  const size_t width_y = s.split ? s.split : s.out;
  // fp32 room either way: the figure below reads every shape's output in fp32.
  const size_t ybytes = static_cast<size_t>(kMaxTokens) * width_y * 4;
  DeviceBytes y(ybytes), y2(s.split ? ybytes : 0), y_cut(ybytes);
  DeviceBytes acc(static_cast<size_t>(kMaxTokens) * s.out * 4), acc_ref(static_cast<size_t>(kMaxTokens) * s.out * 4);
  DeviceBytes tally_dev(sizeof(Tally));
  DeviceBytes diffs(sizeof(unsigned long long));

  for (const uint32_t tokens : kWidths) {
    // A8 at this width: the first `tokens` rows, bit for bit.
    rc(ignis_dense_rowscale_quantize(x_dev.p, tokens, s.in, act.p, nullptr), "quantize");
    MOE_CUDA(cudaDeviceSynchronize());
    {
      const std::vector<int8_t> got = unslab(download<int8_t>(act.p, static_cast<size_t>(tokens) * s.in), tokens, s.in);
      const std::vector<float> scales = download<float>(static_cast<const char *>(act.p) + align256(static_cast<uint64_t>(tokens) * s.in), tokens);
      size_t off = 0;
      for (size_t i = 0; i < got.size(); ++i) off += got[i] != a.q[i];
      for (uint32_t t = 0; t < tokens; ++t) off += !same_bits(scales[t], a.scale[t]);
      check(off == 0, std::string(s.name) + " at " + std::to_string(tokens) + ": A8 differs from the definition at " +
                          std::to_string(off) + " codes or scales");
    }
    ref_int_gemm<<<dim3(s.out / 64, (tokens + 63) / 64), 256>>>(aq_dev.as<int8_t>(), wq_dev.as<int8_t>(), static_cast<int>(tokens),
                                                               static_cast<int>(s.in), static_cast<int>(s.out), acc_ref.as<int32_t>());
    MOE_CUDA(cudaGetLastError());
    // int32 at every tile plan.
    const size_t outputs = static_cast<size_t>(tokens) * s.out;
    int plans_off = 0;
    for (int bm : ignis_dense::kTileHeights)
      for (int stages : ignis_dense::kDepths)
        for (int raster : {ignis_dense::kTokensFastest, ignis_dense::kOutputsFastest}) {
          ignis_dense::Plan pl;
          pl.bm = bm;
          pl.stages = stages;
          pl.raster = raster;
          MOE_CUDA(cudaMemset(acc.p, 0xFF, outputs * 4));
          rc(ignis_dense::rowscale_gemm_at("test", pl, dense.p, s.in, s.out, act.p, tokens, nullptr, acc.as<int32_t>(), s.out, nullptr),
             "accumulate");
          MOE_CUDA(cudaMemset(diffs.p, 0, sizeof(unsigned long long)));
          count_diffs<<<static_cast<unsigned>((outputs + 255) / 256), 256>>>(acc.as<int32_t>(), acc_ref.as<int32_t>(), outputs,
                                                                           diffs.as<unsigned long long>());
          MOE_CUDA(cudaDeviceSynchronize());
          const unsigned long long d = download<unsigned long long>(diffs.p, 1)[0];
          if (d != 0) ++plans_off;
          check(d == 0, std::string(s.name) + " at " + std::to_string(tokens) + ", BM " + std::to_string(bm) + ", " +
                            std::to_string(stages) + " stages, raster " + std::to_string(raster) + ": " + std::to_string(d) +
                            " accumulators differ from the exact reference");
        }
    // y at the card's plan, then at a 36- and an 84-SM card's.
    ignis_dense::State st;
    rc(ignis_dense::state("test", &st), "state");
    const ignis_dense::State rs = ignis_dense::rowscale_state(st);
    std::string picks;
    for (const int at : {sms, 84, 36}) {
      ignis_dense::State capped = rs;
      capped.sms = at;
      const ignis_dense::Plan pl = ignis_dense::plan(capped, tokens, s.in, s.out);
      picks += " " + std::to_string(at) + " SMs: BM " + std::to_string(pl.bm) + "/" + std::to_string(pl.stages) + (pl.raster ? "/out" : "/tok");
      const ignis_dense_rowscale_output o{y.p, static_cast<uint32_t>(width_y), s.y_f32, s.split, 0, s.split ? y2.p : nullptr};
      MOE_CUDA(cudaMemset(y.p, 0xFF, ybytes));
      if (at == sms) {
        rc(ignis_dense_rowscale_gemm(dense.p, s.in, s.out, act.p, tokens, &o, nullptr), "gemm");
      } else {
        rc(ignis_dense::rowscale_gemm_at("test", pl, dense.p, s.in, s.out, act.p, tokens, &o, nullptr, 0, nullptr), "gemm");
      }
      MOE_CUDA(cudaMemset(tally_dev.p, 0, sizeof(Tally)));
      check_outputs<<<static_cast<unsigned>((outputs + 255) / 256), 256>>>(
          acc_ref.as<int32_t>(), ascale_dev.as<float>(), wscale_dev.as<float>(), static_cast<int>(tokens), static_cast<int>(s.out),
          y.p, y2.p, static_cast<int>(width_y), static_cast<int>(s.split), static_cast<int>(s.y_f32), tally_dev.as<Tally>());
      MOE_CUDA(cudaDeviceSynchronize());
      const Tally tl = download<Tally>(tally_dev.p, 1)[0];
      float worst;
      std::memcpy(&worst, &tl.worst_bits, 4);
      g_worst = std::max(g_worst, static_cast<double>(worst));
      check(tl.mismatches == 0 && tl.over == 0,
            std::string(s.name) + " at " + std::to_string(tokens) + " on " + std::to_string(at) + " SMs' plan: " +
                std::to_string(tl.mismatches) + " outputs differ from the definition (first at " +
                std::to_string(tl.first == 0 ? 0 : tl.first - 1) + "), " + std::to_string(tl.over) + " past the fp64 bound");
    }
    // A call of 700 rows from row 100 writes the full call's bytes for them (y holds the last
    // plan's, 36 SMs', run on all `tokens` rows: rerun the card's own).
    if (tokens == 2048) {
      const ignis_dense_rowscale_output full{y.p, static_cast<uint32_t>(width_y), s.y_f32, s.split, 0, s.split ? y2.p : nullptr};
      rc(ignis_dense_rowscale_gemm(dense.p, s.in, s.out, act.p, tokens, &full, nullptr), "gemm");
      DeviceBytes act_cut(ignis_dense_rowscale_activation_bytes(s.in, 700));
      DeviceBytes y2_cut(s.split ? ybytes : 0);
      rc(ignis_dense_rowscale_quantize(static_cast<const char *>(x_dev.p) + 100ULL * s.in * 2, 700, s.in, act_cut.p, nullptr), "quantize");
      const ignis_dense_rowscale_output cut{y_cut.p, static_cast<uint32_t>(width_y), s.y_f32, s.split, 0, s.split ? y2_cut.p : nullptr};
      rc(ignis_dense_rowscale_gemm(dense.p, s.in, s.out, act_cut.p, 700, &cut, nullptr), "gemm");
      MOE_CUDA(cudaDeviceSynchronize());
      const size_t row = width_y * (s.y_f32 ? 4 : 2);
      const std::vector<uint8_t> whole = download<uint8_t>(static_cast<const char *>(y.p) + 100 * row, 700 * row);
      const std::vector<uint8_t> part = download<uint8_t>(y_cut.p, 700 * row);
      bool same = whole == part;
      if (s.split) {
        same = same && download<uint8_t>(static_cast<const char *>(y2.p) + 100 * row, 700 * row) == download<uint8_t>(y2_cut.p, 700 * row);
      }
      check(same, std::string(s.name) + ": a 700-row call from row 100 writes other bytes than the full call for its rows");
    }
    std::printf("  %5u tokens: A8, int32 at 8 plans (%d off), outputs at%s\n", tokens, plans_off, picks.c_str());
  }

  // GitHub #942's lever: the split last wave writes the whole GEMM's bytes.
  {
    DeviceBytes split(ignis_dense_rowscale_split_bytes());
    DeviceBytes ref(ybytes), ref2(s.split ? ybytes : 0);
    ignis_dense::State st;
    rc(ignis_dense::state("test", &st), "state");
    int runs = 0, splits = 0;
    std::string picks;
    for (const uint32_t tokens : kSplitWidths) {
      const size_t words = static_cast<size_t>(tokens) * width_y * (s.y_f32 ? 4 : 2) / 4;
      MOE_CUDA(cudaMemset(ref.p, 0xEE, ybytes));
      if (s.split) MOE_CUDA(cudaMemset(ref2.p, 0xEE, ybytes));
      const ignis_dense_rowscale_output whole{ref.p, static_cast<uint32_t>(width_y), s.y_f32, s.split, 0, s.split ? ref2.p : nullptr};
      rc(ignis_dense_rowscale_quantize(x_dev.p, tokens, s.in, act.p, nullptr), "quantize");
      rc(ignis_dense_rowscale_gemm(dense.p, s.in, s.out, act.p, tokens, &whole, nullptr), "gemm");
      std::vector<ignis_dense::SplitPlan> plans;
      for (const int at : {st.sms, 84, 36}) {
        ignis_dense::State capped = st;
        capped.sms = std::min(at, st.sms);
        plans.push_back(ignis_dense::rowscale_plan(capped, tokens, s.in, s.out));
        if (at == st.sms) {
          const ignis_dense::SplitPlan &p = plans.back();
          picks += " " + std::to_string(tokens) + ": BM " + std::to_string(p.plan.bm) +
                   (p.split.ctas ? " split " + std::to_string(p.split.dp_tiles) + "+" + std::to_string(p.split.ctas) : " whole");
        }
      }
      const int iters = static_cast<int>(s.in / 64);
      for (const int bm : ignis_dense::kTileHeights) {
        const int tiles = static_cast<int>((tokens + bm - 1) / bm * (s.out / 128));
        for (const int ctas : {1, 3, 37, st.sms})
          for (const int dp : {0, tiles / 2, std::max(0, tiles - st.sms - 7)}) {
            const int sk = tiles - dp;
            if (sk <= 0 || sk > 2 * st.sms || sk * iters < ctas || ctas > st.sms) continue;
            ignis_dense::SplitPlan f;
            f.plan.bm = bm;
            f.plan.stages = bm == 128 ? 4 : 3;
            f.plan.raster = (ctas + dp) % 2 == 0 ? ignis_dense::kTokensFastest : ignis_dense::kOutputsFastest;
            f.split.dp_tiles = dp;
            f.split.ctas = ctas;
            plans.push_back(f);
          }
      }
      for (const ignis_dense::SplitPlan &pl : plans) {
        MOE_CUDA(cudaMemset(y.p, 0xFF, ybytes));
        if (s.split) MOE_CUDA(cudaMemset(y2.p, 0xFF, ybytes));
        const ignis_dense_rowscale_output o{y.p, static_cast<uint32_t>(width_y), s.y_f32, s.split, 0, s.split ? y2.p : nullptr};
        rc(ignis_dense::rowscale_linear_at("test", pl, x_dev.p, tokens, dense.p, s.in, s.out, act.p, split.p, &o, nullptr), "linear");
        MOE_CUDA(cudaMemset(diffs.p, 0, sizeof(unsigned long long)));
        count_diffs<<<static_cast<unsigned>((words + 255) / 256), 256>>>(y.as<int32_t>(), ref.as<int32_t>(), words, diffs.as<unsigned long long>());
        if (s.split) {
          count_diffs<<<static_cast<unsigned>((words + 255) / 256), 256>>>(y2.as<int32_t>(), ref2.as<int32_t>(), words,
                                                                           diffs.as<unsigned long long>());
        }
        MOE_CUDA(cudaDeviceSynchronize());
        const unsigned long long d = download<unsigned long long>(diffs.p, 1)[0];
        check(d == 0, std::string(s.name) + " at " + std::to_string(tokens) + ", BM " + std::to_string(pl.plan.bm) + "/" +
                          std::to_string(pl.plan.stages) + ", raster " + std::to_string(pl.plan.raster) + ", split " +
                          std::to_string(pl.split.dp_tiles) + " whole + " + std::to_string(pl.split.ctas) + " CTAs: " +
                          std::to_string(d) + " words differ from the whole GEMM's");
        ++runs;
        splits += pl.split.ctas != 0;
      }
    }
    std::printf("  split: %d calls (%d split), every byte the whole GEMM's; the card picks%s\n", runs, splits, picks.c_str());
  }

  // The figure: the INT8 product's relative RMS against the fp64 product of the FP8 weights and
  // the BF16 activations (the BF16-activation route's operands), 64 rows of the 2,048-row call.
  {
    constexpr uint32_t tokens = 2048;
    rc(ignis_dense_rowscale_quantize(x_dev.p, tokens, s.in, act.p, nullptr), "quantize");
    const ignis_dense_rowscale_output o{y.p, static_cast<uint32_t>(width_y), 1, s.split, 0, s.split ? y2.p : nullptr};
    rc(ignis_dense_rowscale_gemm(dense.p, s.in, s.out, act.p, tokens, &o, nullptr), "gemm");
    MOE_CUDA(cudaDeviceSynchronize());
    const std::vector<float> got = download<float>(y.p, static_cast<size_t>(tokens) * width_y);
    const std::vector<float> got2 = s.split ? download<float>(y2.p, static_cast<size_t>(tokens) * width_y) : std::vector<float>();
    float e4m3[256];
    for (int c = 0; c < 256; ++c) e4m3[c] = e4m3_to_f32(static_cast<uint8_t>(c));
    double se = 0.0, ss = 0.0;
    for (uint32_t j = 0; j < 64; ++j) {
      const uint32_t t = 7 + 31 * j;  // past rows 3 and 5
      for (uint32_t n = 0; n < s.out; ++n) {
        const uint32_t p = n / part_rows, r = n % part_rows;
        const std::vector<uint8_t> &pl = payloads[p];
        uint16_t sb;
        std::memcpy(&sb, &pl[align256(static_cast<uint64_t>(part_rows) * s.in) + 2 * static_cast<size_t>(r)], 2);
        double sum = 0.0;
        for (uint32_t k = 0; k < s.in; ++k) {
          sum += static_cast<double>(e4m3[pl[static_cast<size_t>(r) * s.in + k]]) * bf16_to_f32(x[static_cast<size_t>(t) * s.in + k]);
        }
        const double Y = sum * bf16_to_f32(sb);
        const double v = s.split ? (p == 0 ? got : got2)[static_cast<size_t>(t) * width_y + r] : got[static_cast<size_t>(t) * width_y + n];
        se += (v - Y) * (v - Y);
        ss += Y * Y;
      }
    }
    std::printf("  INT8 against the FP8 x BF16 product: %.2f%% relative RMS\n", 100.0 * std::sqrt(se / ss));
  }
}

std::vector<uint8_t> bytes_of(const void *p, size_t n) { return download<uint8_t>(p, n); }

void fn_linear_arm() {
  namespace fn = ignis::flash_next;
  std::printf("fn_linear on a weight marked for INT8\n");
  if (ignis_fp8_linear_prepare() != 0) {
    std::fprintf(stderr, "FATAL: ignis_fp8_linear_prepare: %s\n", ignis_fp8_linear_last_error());
    std::exit(EXIT_FAILURE);
  }
  // The call's scratch: its activations, the split's workspace and its INT8 copy of the matrix.
  ninfer::DeviceArena scratch(ignis_dense_rowscale_activation_bytes(2048, 2048) + ignis_dense_rowscale_split_bytes() +
                              ignis_dense_rowscale_weight_bytes(2048, 4096) + 4096);
  // The GDN's z [4096 x 2048], taken; the attention's k [512 x 2048], not taken.
  DeviceBytes payload, narrow_payload;
  realistic_payload(0xF1u, 4096, 2048, payload);
  realistic_payload(0xF2u, 512, 2048, narrow_payload);
  DeviceBytes dense(ignis_dense_rowscale_weight_bytes(2048, 4096));
  rc(ignis_dense_rowscale_convert(payload.p, 4096, 2048, dense.p, 4096, 0, nullptr), "convert");
  const std::vector<uint16_t> x = activations(0xF3u, 2048, 2048);
  DeviceBytes dx(x.size() * 2), act(ignis_dense_rowscale_activation_bytes(2048, 2048));
  upload(dx, x);
  const size_t full = 2048ULL * 4096 * 2;
  DeviceBytes dy(full), dref(full);
  fn::Linear w{payload.p, 4096, 2048, fn::WeightFormat::Fp8RowScale};
  w.int8 = true;
  fn::Linear k{narrow_payload.p, 512, 2048, fn::WeightFormat::Fp8RowScale};
  k.int8 = true;
  const auto ops = [&](int32_t tokens) {
    const ignis_dense_rowscale_output o{dref.p, 4096, 0, 0, 0, nullptr};
    rc(ignis_dense_rowscale_quantize(dx.p, tokens, 2048, act.p, nullptr), "quantize");
    rc(ignis_dense_rowscale_gemm(dense.p, 2048, 4096, act.p, tokens, &o, nullptr), "gemm");
  };
  const auto fp8 = [&](const fn::Linear &l, int32_t tokens) {
    if (ignis_fp8_linear(l.data, l.rows, l.cols, dx.p, tokens, dref.p, 0, nullptr) != 0) {
      std::fprintf(stderr, "FATAL: ignis_fp8_linear: %s\n", ignis_fp8_linear_last_error());
      std::exit(EXIT_FAILURE);
    }
  };
  const auto run = [&](const fn::Linear &l, int32_t tokens, bool flag, const std::string &label) {
    MOE_CUDA(cudaMemset(dy.p, 0xFF, full));
    MOE_CUDA(cudaMemset(dref.p, 0xEE, full));
    check(fn::fn_linear(l, dx.p, tokens, dy.p, false, scratch, nullptr, 0, flag) == 0, label + ": runs: " + fn::fn_last_error());
  };
  run(w, 2048, true, "flagged, 2,048 rows");
  ops(2048);
  MOE_CUDA(cudaDeviceSynchronize());
  const std::vector<uint8_t> chunk = bytes_of(dy.p, full);
  check(chunk == bytes_of(dref.p, full), "flagged, 2,048 rows: the ops' bytes");
  run(w, 9, true, "flagged, 9 rows");
  ops(9);
  MOE_CUDA(cudaDeviceSynchronize());
  const size_t nine = 9ULL * 4096 * 2;
  const std::vector<uint8_t> first = bytes_of(dy.p, nine);
  check(first == bytes_of(dref.p, nine) && std::equal(first.begin(), first.end(), chunk.begin()),
        "flagged, 9 rows: the ops' bytes, the 2,048-row call's first 9 rows");
  for (const auto &c : {std::make_pair(8, true), std::make_pair(2048, false)}) {
    const std::string label = std::string(c.second ? "flagged" : "unflagged") + ", " + std::to_string(c.first) + " rows";
    run(w, c.first, c.second, label);
    fp8(w, c.first);
    MOE_CUDA(cudaDeviceSynchronize());
    const size_t n = static_cast<size_t>(c.first) * 4096 * 2;
    check(bytes_of(dy.p, n) == bytes_of(dref.p, n), label + ": ignis_fp8_linear's bytes");
  }
  run(k, 2048, true, "a 512-output matrix, flagged");
  fp8(k, 2048);
  MOE_CUDA(cudaDeviceSynchronize());
  check(bytes_of(dy.p, 2048ULL * 512 * 2) == bytes_of(dref.p, 2048ULL * 512 * 2), "a 512-output matrix, flagged: ignis_fp8_linear's bytes");
  // GitHub #971: a six-bit matrix marked for INT8. The call converts its copy from the form's E4M3
  // codes: the ones it stages (Linear::stage), or the ones staged once (Linear::staged), the same
  // bytes, those of the ops on a copy converted once from them.
  {
    DeviceBytes form;
    realistic_payload(0xF4u, 4096, 2048, form);
    uint64_t unheld = 1;
    check(ignis_f6_rewrite(form.p, 4096, 2048, &unheld) == 0 && unheld == 0,
          std::string("a six-bit matrix: the form: ") + ignis_f6_linear_last_error());
    DeviceBytes stage(ignis_fp8_payload_bytes(4096, 2048)), staged(ignis_fp8_payload_bytes(4096, 2048));
    check(ignis_f6_to_fp8(form.p, 4096, 2048, staged.p, nullptr) == 0,
          std::string("a six-bit matrix: its E4M3 codes: ") + ignis_f6_linear_last_error());
    DeviceBytes dense6(ignis_dense_rowscale_weight_bytes(2048, 4096));
    rc(ignis_dense_rowscale_convert(staged.p, 4096, 2048, dense6.p, 4096, 0, nullptr), "convert");
    fn::Linear f{form.p, 4096, 2048, fn::WeightFormat::F6RowScale};
    f.int8 = true;
    f.stage = stage.p;
    run(f, 2048, true, "a six-bit matrix, staged by the call");
    const ignis_dense_rowscale_output o{dref.p, 4096, 0, 0, 0, nullptr};
    rc(ignis_dense_rowscale_quantize(dx.p, 2048, 2048, act.p, nullptr), "quantize");
    rc(ignis_dense_rowscale_gemm(dense6.p, 2048, 4096, act.p, 2048, &o, nullptr), "gemm");
    MOE_CUDA(cudaDeviceSynchronize());
    const std::vector<uint8_t> want = bytes_of(dref.p, full);
    check(bytes_of(dy.p, full) == want, "a six-bit matrix, staged by the call: the ops' bytes on its rounded codes");
    check(want != chunk, "a six-bit matrix: another matrix's bytes are not its own");
    f.stage = nullptr;
    f.staged = staged.p;
    run(f, 2048, true, "a six-bit matrix, staged once");
    MOE_CUDA(cudaDeviceSynchronize());
    check(bytes_of(dy.p, full) == want, "a six-bit matrix, staged once: the same bytes");
  }
  // Captured on a non-blocking stream and replayed, against its eager bytes.
  const int32_t tokens = 700;
  const size_t bytes = static_cast<size_t>(tokens) * 4096 * 2;
  cudaStream_t stream = nullptr;
  MOE_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  MOE_CUDA(cudaDeviceSynchronize());
  check(fn::fn_linear(w, dx.p, tokens, dy.p, false, scratch, stream, 0, true) == 0, std::string("capture: eager: ") + fn::fn_last_error());
  MOE_CUDA(cudaStreamSynchronize(stream));
  const std::vector<uint8_t> eager = bytes_of(dy.p, bytes);
  MOE_CUDA(cudaMemsetAsync(dy.p, 0xFF, bytes, stream));
  MOE_CUDA(cudaStreamSynchronize(stream));
  cudaGraph_t graph = nullptr;
  MOE_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  const int32_t captured = fn::fn_linear(w, dx.p, tokens, dy.p, false, scratch, stream, 0, true);
  const cudaError_t end = cudaStreamEndCapture(stream, &graph);
  check(captured == 0 && end == cudaSuccess, std::string("capture: the flagged call captures: ") + fn::fn_last_error());
  if (captured == 0 && end == cudaSuccess) {
    cudaGraphExec_t exec = nullptr;
    MOE_CUDA(cudaGraphInstantiate(&exec, graph, 0));
    MOE_CUDA(cudaGraphLaunch(exec, stream));
    MOE_CUDA(cudaStreamSynchronize(stream));
    check(bytes_of(dy.p, bytes) == eager, "capture: the replayed graph writes the eager call's bytes");
    cudaGraphExecDestroy(exec);
  }
  if (graph != nullptr) cudaGraphDestroy(graph);
  cudaStreamDestroy(stream);
}

// Which loads run INT8 (flash_next_internal.h's prompt_route_is_int8): INT8 named on any card, auto
// below compute capability 12, a trellis file's default (GitHub #971) on 8 to 11 alone; never a load
// that runs FP8. And ignis_model_prefill_dense_route_here says this card's route of each code.
void route_arm() {
  namespace fn = ignis::flash_next;
  std::printf("the INT8 route's selection\n");
  const struct {
    uint32_t code;
    int major;
    bool int8;
  } routes[] = {{IGNIS_PREFILL_DENSE_ACTIVATIONS_BF16, 8, false}, {IGNIS_PREFILL_DENSE_ACTIVATIONS_BF16, 12, false},
                {IGNIS_PREFILL_DENSE_ACTIVATIONS_FP8, 8, false},  {IGNIS_PREFILL_DENSE_ACTIVATIONS_FP8, 12, false},
                {IGNIS_PREFILL_DENSE_ACTIVATIONS_AUTO, 8, true},  {IGNIS_PREFILL_DENSE_ACTIVATIONS_AUTO, 9, true},
                {IGNIS_PREFILL_DENSE_ACTIVATIONS_AUTO, 12, false}, {IGNIS_PREFILL_DENSE_ACTIVATIONS_INT8, 8, true},
                {IGNIS_PREFILL_DENSE_ACTIVATIONS_INT8, 12, true},
                {IGNIS_PREFILL_DENSE_ACTIVATIONS_INT8_BELOW_12, 8, true},
                {IGNIS_PREFILL_DENSE_ACTIVATIONS_INT8_BELOW_12, 9, true},
                {IGNIS_PREFILL_DENSE_ACTIVATIONS_INT8_BELOW_12, 11, true},
                {IGNIS_PREFILL_DENSE_ACTIVATIONS_INT8_BELOW_12, 12, false},
                {IGNIS_PREFILL_DENSE_ACTIVATIONS_INT8_BELOW_12, 13, false},
                {IGNIS_PREFILL_DENSE_ACTIVATIONS_INT8_BELOW_12, 0, false}};
  for (const auto &r : routes) {
    const std::string label = "route code " + std::to_string(r.code) + " on compute capability " + std::to_string(r.major);
    check(fn::prompt_route_is_int8(r.code, r.major) == r.int8, label + (r.int8 ? " runs INT8" : " does not run INT8"));
    check(!(fn::prompt_route_is_int8(r.code, r.major) && fn::prompt_route_is_fp8(r.code, r.major)),
          label + ": INT8 and FP8 are never both on");
  }
  check(!fn::prompt_route_is_fp8(IGNIS_PREFILL_DENSE_ACTIVATIONS_INT8_BELOW_12, 12),
        "a trellis file's default runs no FP8 on compute capability 12");
  int device = 0, major = 0;
  if (cudaGetDevice(&device) == cudaSuccess) (void)cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
  for (uint32_t code = 0; code <= IGNIS_PREFILL_DENSE_ACTIVATIONS_INT8_BELOW_12 + 1; ++code) {
    const uint32_t want = fn::prompt_route_is_fp8(code, major)    ? IGNIS_PREFILL_DENSE_ACTIVATIONS_FP8
                          : fn::prompt_route_is_int8(code, major) ? IGNIS_PREFILL_DENSE_ACTIVATIONS_INT8
                                                                  : IGNIS_PREFILL_DENSE_ACTIVATIONS_BF16;
    check(ignis_model_prefill_dense_route_here(code) == want,
          "this card (compute capability " + std::to_string(major) + ") is told route " + std::to_string(want) + " for code " +
              std::to_string(code) + ": got " + std::to_string(ignis_model_prefill_dense_route_here(code)));
  }
}

void rejects_arm() {
  std::printf("rejects\n");
  DeviceBytes dense(ignis_dense_rowscale_weight_bytes(256, 256)), act(ignis_dense_rowscale_activation_bytes(256, 16));
  DeviceBytes payload(ignis_fp8_payload_bytes(256, 256)), y(16 * 256 * 4), x(16 * 256 * 2);
  const ignis_dense_rowscale_output o{y.p, 256, 0, 0, 0, nullptr};
  check(ignis_dense_rowscale_weight_bytes(200, 256) == 0 && ignis_dense_rowscale_activation_bytes(256, 0) == 0,
        "a shape off the 128 grid and no tokens size nothing");
  check(ignis_dense_rowscale_convert(payload.p, 256, 256, dense.p, 128, 0, nullptr) != 0, "convert: rows past the copy");
  check(ignis_dense_rowscale_convert(payload.p, 128, 256, dense.p, 256, 129, nullptr) != 0, "convert: rows past the copy's end");
  check(ignis_dense_rowscale_convert(payload.p, 256, 256, static_cast<char *>(dense.p) + 16, 256, 0, nullptr) != 0,
        "convert: a copy off 256 bytes");
  check(ignis_dense_rowscale_quantize(x.p, 16, 200, act.p, nullptr) != 0, "quantize: in off the 128 grid");
  check(ignis_dense_rowscale_quantize(static_cast<char *>(x.p) + 8, 16, 256, act.p, nullptr) != 0, "quantize: x off 16 bytes");
  check(ignis_dense_rowscale_gemm(dense.p, 256, 256, act.p, 0, &o, nullptr) != 0, "gemm: no tokens");
  check(ignis_dense_rowscale_gemm(dense.p, 256, 256, act.p, 16, nullptr, nullptr) != 0, "gemm: no output");
  const ignis_dense_rowscale_output f32_off{static_cast<char *>(y.p) + 8, 256, 1, 0, 0, nullptr};
  check(ignis_dense_rowscale_gemm(dense.p, 256, 256, act.p, 16, &f32_off, nullptr) != 0, "gemm: fp32 y off 16 bytes");
  const ignis_dense_rowscale_output split_odd{y.p, 128, 0, 64, 0, y.p};
  check(ignis_dense_rowscale_gemm(dense.p, 256, 256, act.p, 16, &split_odd, nullptr) != 0, "gemm: a split off the 128 grid");
  const ignis_dense_rowscale_output narrow{y.p, 128, 0, 0, 0, nullptr};
  check(ignis_dense_rowscale_gemm(dense.p, 256, 256, act.p, 16, &narrow, nullptr) != 0, "gemm: ldy narrower than out");
  // GitHub #942's lever: the split's workspace off 256 bytes, and splits the device's state does not admit.
  DeviceBytes split(ignis_dense_rowscale_split_bytes() + 256);
  check(ignis_dense_rowscale_split_bytes() > 0, "the split's workspace has a size on this device");
  check(ignis_dense_rowscale_linear(x.p, 16, dense.p, 256, 256, act.p, static_cast<char *>(split.p) + 16, &o, nullptr) != 0,
        "linear: a split workspace off 256 bytes");
  ignis_dense::State st;
  rc(ignis_dense::state("test", &st), "state");
  ignis_dense::SplitPlan many;
  many.plan.bm = 128;
  many.plan.stages = 4;
  many.split.ctas = st.sms + 1;
  check(ignis_dense::rowscale_linear_at("test", many, x.p, 16, dense.p, 256, 256, act.p, split.p, &o, nullptr) != 0,
        "linear: more CTAs than the workspace's SMs");
  ignis_dense::SplitPlan thin = many;
  thin.split.ctas = 9;  // 2 tiles of 4 stages: 8 stages for 9 CTAs
  check(ignis_dense::rowscale_linear_at("test", thin, x.p, 16, dense.p, 256, 256, act.p, split.p, &o, nullptr) != 0,
        "linear: fewer stages than CTAs");
}

}  // namespace

int main() {
  int major = 0, minor = 0, sms = 0;
  MOE_CUDA(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
  MOE_CUDA(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0));
  MOE_CUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  std::printf("dense prefill row-scale matrices vs their definition (compute capability %d.%d, %d SMs)\n", major, minor, sms);
  rc(ignis_dense_prefill_prepare(), "prepare");
  w8_codes_arm();
  for (const Shape &s : kShapes) shape_arm(s, sms);
  fn_linear_arm();
  route_arm();
  rejects_arm();
  std::printf("worst share of the fp64 bound: %.3f\n", g_worst);
  if (g_failed != 0) {
    std::fprintf(stderr, "test_dense_rowscale: %d failure(s)\n", g_failed);
    return 1;
  }
  std::printf("test_dense_rowscale: OK\n");
  return 0;
}
