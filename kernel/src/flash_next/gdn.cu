// ignis kernel leaf -- the Flash-Next GDN layer core (spec flash-next/04, GitHub #302, slice S2):
// OURS (ADR 0043), no port claim. See gdn.h for the oracle and the call shapes.
//
// Kernels here: the causal convolution (written into q | k | v directly), the gating (g, beta
// from the BF16 projections and the layer's BF16 A_log and dt_bias), the sigmoid-gated norm, and
// the copy of one slot's recurrent state between the pool and a scratch image. Everything else is
// fn_linear and the vendored recurrence. Since GitHub #306's fusion (step 4, fusion.h's Gdn) the
// convolution's launch takes the gating at every width, and a call of up to 8 rows takes its four
// FP8 input projections in one grouped GEMV launch (ignis_fp8_linear_grouped): the same code per
// output, so the same bits, in two launches instead of five at decode widths.
//
// The convolution is ours rather than the vendored causal_conv1d_silu: that op reads its weight
// tap-major ([4][channels], the 27B artifact's gdn/convolution), while Flash-Next's artifact keeps
// the checkpoint's conv1d.weight [channels][1][4] channel-major (flash-next-layout.md 6.2, the contract's
// GdnWeights::conv). Reading the taps in place costs nothing; a transposed copy would be a plan
// line of its own.
//
// Numerics: every BF16 rounding the checkpoint makes is made here at the same point (the four
// projections, the convolution's BF16 output and its SiLU's, beta = b.sigmoid() in BF16, the
// gated norm's three roundings); g and the statistics are fp32 like the checkpoint's. The
// recurrence keeps an fp32 state where the checkpoint runs its chunked rule in fp32: that op is
// the vendored one, qualified against fp64 by its own contract.

#include "gdn.h"

#include "fusion.h"
#include "gdn_decode.h"
#include "heads.h"

#include "ignis_fp8_linear.h"
#include "ignis_seq_internal.h"
#include "../gdn_prefill.h"
#include "../image/fp8_quant.cuh"

#include "ninfer/ops/gated_delta_net.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <exception>
#include <string>
#include <type_traits>

namespace ignis::flash_next {

namespace gdn {

namespace {

constexpr int32_t kThreads = 256;
constexpr int32_t kConvChunk = 64;  // tokens one convolution thread walks
// The verify calls the chain's verify form takes (gdn_decode.h) and its recurrence's warps per
// (value head, lane) CTA, measured on Flash-Next by #580's round bench (2026-11-11, quiet card, us a
// layer saved against the vendored replay record at 32 warps, the paired GEMV on both sides): 1 lane of
// 2 / 3 / 4 columns 3.85 / 1.88 / 2.13, 2 lanes 3.73 / 2.57 / 0.96, 3 lanes of 2 3.86; it loses at
// 4 lanes of 2 (-1.15) and 1 lane of 8 (-3.12), where one CTA a head and lane walks too many
// columns beside too few CTAs: those keep the replay record.
constexpr int32_t kVerifyChainColumns = 4;
constexpr int32_t kVerifyChainLanes = 3;
constexpr int32_t kVerifyRecurrenceWarps = 32;

__device__ __forceinline__ float round_bf16(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// g = -exp(A_log) * softplus(a + dt_bias) in fp32 (torch's softplus: x past 20 is x itself) and
// beta = sigmoid(b) rounded to BF16, as the checkpoint's b.sigmoid() is; element i of
// [rows][kValueHeads] each.
template <int32_t kValueHeads>
__device__ __forceinline__ void gate_one(const __nv_bfloat16 *__restrict__ a, const __nv_bfloat16 *__restrict__ b,
                                         const __nv_bfloat16 *__restrict__ a_log,
                                         const __nv_bfloat16 *__restrict__ dt_bias, float *__restrict__ g,
                                         float *__restrict__ beta, int32_t i) {
  const int32_t h = i % kValueHeads;
  const float x = __bfloat162float(a[i]) + __bfloat162float(dt_bias[h]);
  const float softplus = x > 20.0F ? x : log1pf(expf(x));
  g[i] = -expf(__bfloat162float(a_log[h])) * softplus;
  const float sig = 1.0F / (1.0F + expf(-__bfloat162float(b[i])));
  beta[i] = round_bf16(sig);
}

// The gating's operands when the convolution takes it (GitHub #306, step 4): CTA (0, y) of the
// convolution's grid gates the rows of its (lane, chunk) with gate_one. Null `a`: not taken.
struct ConvGating {
  const __nv_bfloat16 *a = nullptr;
  const __nv_bfloat16 *b = nullptr;
  const __nv_bfloat16 *a_log = nullptr;
  const __nv_bfloat16 *dt_bias = nullptr;
  float *g = nullptr;
  float *beta = nullptr;
};
static_assert(std::has_unique_object_representations_v<ConvGating>,
              "no padding in a launch argument: every byte of a captured node is the call's");

// The checkpoint's causal_conv1d_fn / causal_conv1d_update with SiLU: per channel c and token t,
// bf16(silu(bf16(sum_j w[c][j] u[t - 3 + j]))) over u = the lane's three taps then its tokens --
// F.conv1d in BF16 rounds the sum, SiLU rounds again. One thread per (lane, channel, chunk of
// kConvChunk tokens); the output goes straight to the recurrence's q [rows][2048] | k [rows][2048]
// | v [rows][value width]. The taps (the pool's [slot][3][channels], oldest first) are read and then
// rewritten by the chunk-0 thread alone: no other thread of the lane reads them, since a chunk
// past the first starts kConvChunk >= 3 tokens in. A verify call (keep_taps) reads them and
// leaves them: the commit's fold writes the taps of the columns it keeps.
template <int32_t kValueHeads>
__global__ void conv_kernel(const __nv_bfloat16 *__restrict__ qkv, const __nv_bfloat16 *__restrict__ weight,
                            __nv_bfloat16 *__restrict__ taps, const int32_t *__restrict__ slots, int32_t slot_count,
                            int32_t tokens, int32_t chunks, bool keep_taps, __nv_bfloat16 *__restrict__ q,
                            __nv_bfloat16 *__restrict__ k, __nv_bfloat16 *__restrict__ v, ConvGating gating) {
  constexpr int32_t kValueWidth = value_width(kValueHeads);
  constexpr int32_t kConvChannels = conv_channels(kValueHeads);
  const int32_t lane = static_cast<int32_t>(blockIdx.y) / chunks;
  const int32_t chunk = static_cast<int32_t>(blockIdx.y) % chunks;
  if (gating.a != nullptr && blockIdx.x == 0) {
    const int32_t first = (lane * tokens + chunk * kConvChunk) * kValueHeads;
    const int32_t end = (lane * tokens + min(tokens, (chunk + 1) * kConvChunk)) * kValueHeads;
    for (int32_t i = first + static_cast<int32_t>(threadIdx.x); i < end; i += static_cast<int32_t>(blockDim.x)) {
      gate_one<kValueHeads>(gating.a, gating.b, gating.a_log, gating.dt_bias, gating.g, gating.beta, i);
    }
  }
  const int32_t c = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (c >= kConvChannels) return;
  const int32_t slot = slots[lane];
  if (slot < 0 || slot >= slot_count) __trap();
  __nv_bfloat16 *tap = taps + static_cast<int64_t>(slot) * kConvStateTaps * kConvChannels + c;
  const int64_t row0 = static_cast<int64_t>(lane) * tokens;
  const __nv_bfloat16 *x = qkv + row0 * kConvChannels + c;
  // Where channel c lands: q, k or v (each a warp-aligned run of channels).
  __nv_bfloat16 *out;
  int32_t width;
  if (c < kKeyWidth) {
    out = q + row0 * kKeyWidth + c;
    width = kKeyWidth;
  } else if (c < 2 * kKeyWidth) {
    out = k + row0 * kKeyWidth + (c - kKeyWidth);
    width = kKeyWidth;
  } else {
    out = v + row0 * kValueWidth + (c - 2 * kKeyWidth);
    width = kValueWidth;
  }
  const uint2 wv = *reinterpret_cast<const uint2 *>(weight + static_cast<int64_t>(c) * kConvKernel);
  const auto *wh = reinterpret_cast<const __nv_bfloat16 *>(&wv);
  const float w0 = __bfloat162float(wh[0]), w1 = __bfloat162float(wh[1]), w2 = __bfloat162float(wh[2]),
              w3 = __bfloat162float(wh[3]);
  const int32_t t0 = chunk * kConvChunk;
  const int32_t t1 = min(tokens, t0 + kConvChunk);
  float old[kConvStateTaps] = {0.0F, 0.0F, 0.0F};
  if (chunk == 0) {
    for (int32_t j = 0; j < kConvStateTaps; ++j) old[j] = __bfloat162float(tap[static_cast<int64_t>(j) * kConvChannels]);
  }
  // u[i] = the input i - 3 tokens before t0: a token of the call, or one of the old taps.
  float u[kConvStateTaps];
  for (int32_t i = 0; i < kConvStateTaps; ++i) {
    const int32_t t = t0 - kConvStateTaps + i;
    u[i] = t >= 0 ? __bfloat162float(x[static_cast<int64_t>(t) * kConvChannels]) : old[kConvStateTaps + t];
  }
  for (int32_t t = t0; t < t1; ++t) {
    const float xt = __bfloat162float(x[static_cast<int64_t>(t) * kConvChannels]);
    const float s = round_bf16(fmaf(w3, xt, fmaf(w2, u[2], fmaf(w1, u[1], w0 * u[0]))));
    out[static_cast<int64_t>(t) * width] = __float2bfloat16_rn(s / (1.0F + expf(-s)));
    u[0] = u[1];
    u[1] = u[2];
    u[2] = xt;
  }
  if (chunk == 0 && !keep_taps) {
    for (int32_t j = 0; j < kConvStateTaps; ++j) {
      const int32_t t = tokens - kConvStateTaps + j;
      const float value = t >= 0 ? __bfloat162float(x[static_cast<int64_t>(t) * kConvChannels]) : old[kConvStateTaps + t];
      tap[static_cast<int64_t>(j) * kConvChannels] = __float2bfloat16_rn(value);
    }
  }
}

// The gating on its own: gate_one over [rows][kValueHeads].
template <int32_t kValueHeads>
__global__ void gating_kernel(const __nv_bfloat16 *__restrict__ a, const __nv_bfloat16 *__restrict__ b,
                              const __nv_bfloat16 *__restrict__ a_log,
                              const __nv_bfloat16 *__restrict__ dt_bias, float *__restrict__ g,
                              float *__restrict__ beta, int32_t n) {
  const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= n) return;
  gate_one<kValueHeads>(a, b, a_log, dt_bias, g, beta, i);
}

// The checkpoint's Qwen4ExpTextRMSNormGated with a sigmoid gate, for one (token, value head) `unit`
// on a whole warp, lane `lane` holding its values lane * 4 .. + 3: n = bf16(o / sqrt(mean(o^2) +
// eps)), m = bf16(weight * n), out = bf16(m * sigmoid(z)), the lane's four out values returned.
__device__ __forceinline__ uint2 gated_norm_unit(const __nv_bfloat16 *__restrict__ o, const __nv_bfloat16 *__restrict__ z,
                                                 const __nv_bfloat16 *__restrict__ weight, float eps, int64_t unit,
                                                 int32_t lane) {
  const int64_t at = unit * kHeadDim + lane * 4;
  const uint2 ov = *reinterpret_cast<const uint2 *>(o + at);
  const uint2 zv = *reinterpret_cast<const uint2 *>(z + at);
  const uint2 wv = *reinterpret_cast<const uint2 *>(weight + lane * 4);
  const auto *oh = reinterpret_cast<const __nv_bfloat16 *>(&ov);
  const auto *zh = reinterpret_cast<const __nv_bfloat16 *>(&zv);
  const auto *wh = reinterpret_cast<const __nv_bfloat16 *>(&wv);
  float x[4];
  float sum = 0.0F;
  for (int32_t i = 0; i < 4; ++i) {
    x[i] = __bfloat162float(oh[i]);
    sum = fmaf(x[i], x[i], sum);
  }
  for (int32_t offset = 16; offset > 0; offset /= 2) sum += __shfl_xor_sync(0xffffffffU, sum, offset);
  const float r = 1.0F / sqrtf(sum / static_cast<float>(kHeadDim) + eps);
  uint2 result;
  auto *rh = reinterpret_cast<__nv_bfloat16 *>(&result);
  for (int32_t i = 0; i < 4; ++i) {
    const float n = round_bf16(x[i] * r);
    const float m = round_bf16(__bfloat162float(wh[i]) * n);
    const float gate = 1.0F / (1.0F + expf(-__bfloat162float(zh[i])));
    rh[i] = __float2bfloat16_rn(m * gate);
  }
  return result;
}

// The gated norm, one warp per (token, value head).
__global__ void gated_norm_kernel(const __nv_bfloat16 *__restrict__ o, const __nv_bfloat16 *__restrict__ z,
                                  const __nv_bfloat16 *__restrict__ weight, float eps,
                                  __nv_bfloat16 *__restrict__ out, int32_t units) {
  const int32_t unit = static_cast<int32_t>((blockIdx.x * blockDim.x + threadIdx.x) / 32);
  const int32_t lane = static_cast<int32_t>(threadIdx.x % 32);
  if (unit >= units) return;
  *reinterpret_cast<uint2 *>(out + static_cast<int64_t>(unit) * kHeadDim + lane * 4) =
      gated_norm_unit(o, z, weight, eps, unit, lane);
}

// GitHub #960 (spec #954): the gated norm of a row on one CTA, each warp its heads warp, warp + 8, ...
// as gated_norm_kernel computes them, then the out projection's FP8 activations of the row's BF16
// values: their amax (fmaxf of |v| from 0 in the warps, then across them: a max, any order) and
// image/fp8_quant.cuh's steps, ignis_image_quantize_tokens' codes and scale byte for byte. The BF16
// values are written too where `out` is not null (the tests); the route does not write them, since
// the out projection reads the codes alone.
template <int32_t kValueHeads>
__global__ void __launch_bounds__(kThreads) gated_norm_codes_kernel(const __nv_bfloat16 *__restrict__ o,
                                                                    const __nv_bfloat16 *__restrict__ z,
                                                                    const __nv_bfloat16 *__restrict__ weight, float eps,
                                                                    __nv_bfloat16 *__restrict__ out,
                                                                    uint8_t *__restrict__ codes,
                                                                    float *__restrict__ scales) {
  constexpr int32_t kWarps = kThreads / 32;
  constexpr int32_t kHeads = kValueHeads / kWarps;  // a warp's heads
  static_assert(kValueHeads % kWarps == 0, "a row's heads split evenly over the CTA's warps");
  __shared__ float partial[kWarps];
  const int64_t row = blockIdx.x;
  const int32_t warp = static_cast<int32_t>(threadIdx.x / 32);
  const int32_t lane = static_cast<int32_t>(threadIdx.x % 32);
  uint2 values[kHeads];
  float amax = 0.0F;
#pragma unroll
  for (int32_t j = 0; j < kHeads; ++j) {
    const int64_t unit = row * kValueHeads + warp + j * kWarps;
    values[j] = gated_norm_unit(o, z, weight, eps, unit, lane);
    const auto *h = reinterpret_cast<const __nv_bfloat162 *>(&values[j]);
#pragma unroll
    for (int32_t i = 0; i < 2; ++i) {
      const float2 f = __bfloat1622float2(h[i]);
      amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    if (out != nullptr) *reinterpret_cast<uint2 *>(out + unit * kHeadDim + lane * 4) = values[j];
  }
  for (int32_t offset = 16; offset > 0; offset /= 2) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, offset));
  if (lane == 0) partial[warp] = amax;
  __syncthreads();
  amax = 0.0F;
#pragma unroll
  for (int32_t w = 0; w < kWarps; ++w) amax = fmaxf(amax, partial[w]);
  const float inverse = ignis_image::e4m3_token_inverse(amax);
  if (threadIdx.x == 0) scales[row] = ignis_image::e4m3_token_scale(amax);
#pragma unroll
  for (int32_t j = 0; j < kHeads; ++j) {
    const auto *h = reinterpret_cast<const __nv_bfloat162 *>(&values[j]);
    const float2 lo = __bfloat1622float2(h[0]), hi = __bfloat1622float2(h[1]);
    const uint32_t packed = static_cast<uint32_t>(ignis_image::e4m3x2_quantize(lo.x, lo.y, inverse)) |
                            (static_cast<uint32_t>(ignis_image::e4m3x2_quantize(hi.x, hi.y, inverse)) << 16);
    *reinterpret_cast<uint32_t *>(codes + (row * kValueHeads + warp + j * kWarps) * kHeadDim + lane * 4) = packed;
  }
}

// One slot's state between the pool (slots of `vectors` 16-byte vectors each) and a scratch
// image, the slot read from the device; a slot outside the pool traps rather than touch another
// lane's state.
__global__ void slot_copy_kernel(uint4 *__restrict__ pool, uint4 *__restrict__ image, int64_t vectors,
                                 const int32_t *__restrict__ slots, int32_t slot_count, bool to_image) {
  const int32_t slot = slots[0];
  if (slot < 0 || slot >= slot_count) __trap();
  uint4 *at = pool + static_cast<int64_t>(slot) * vectors;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < vectors;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    if (to_image) {
      image[i] = at[i];
    } else {
      at[i] = image[i];
    }
  }
}

constexpr std::size_t recurrent_slot_bytes(int32_t value_heads) {
  return static_cast<std::size_t>(value_heads) * kHeadDim * kHeadDim * sizeof(float);
}

cudaError_t slot_copy(void *pool, void *image, std::size_t bytes, const int32_t *slots, int32_t slot_count,
                      bool to_image, cudaStream_t stream) {
  const auto vectors = static_cast<int64_t>(bytes / sizeof(uint4));
  const auto blocks = static_cast<unsigned>(std::min<int64_t>((vectors + kThreads - 1) / kThreads, 256));
  slot_copy_kernel<<<blocks, kThreads, 0, stream>>>(static_cast<uint4 *>(pool), static_cast<uint4 *>(image),
                                                    vectors, slots, slot_count, to_image);
  return cudaGetLastError();
}

bool shaped(const Linear &l, int32_t rows, int32_t cols) {
  return l.data != nullptr && l.rows == rows && l.cols == cols;
}

// Bytes of one aligned arena allocation, as DeviceArena::alloc_bytes takes them.
std::size_t aligned(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

// The call's activation buffers, in allocation order.
std::size_t activation_bytes(int32_t value_heads, int32_t rows) {
  const auto r = static_cast<std::size_t>(rows);
  return 2 * aligned(r * conv_channels(value_heads) * sizeof(__nv_bfloat16)) +
         aligned(r * value_width(value_heads) * sizeof(__nv_bfloat16)) +
         2 * aligned(r * value_heads * sizeof(__nv_bfloat16)) + 2 * aligned(r * value_heads * sizeof(float));
}

// run() at the load's value heads; `chain` false, run_route()'s: never the decode chain.
template <int32_t kValueHeads>
int32_t run_heads(const Geometry &g, const State &state, const GdnWeights &w, const Batch &batch,
                  const void *x, void *y, ninfer::DeviceArena &scratch, cudaStream_t stream, int32_t ordinal,
                  bool chain, const Fp8Activations *x_codes) {
  constexpr int32_t kValueWidth = value_width(kValueHeads);
  constexpr int32_t kConvChannels = conv_channels(kValueHeads);
  constexpr std::size_t kRecurrentSlotBytes = recurrent_slot_bytes(kValueHeads);
  const int32_t rows = batch.rows();
  const bool per_lane = batch.tokens == 1;
  const VerifyRecords *record = batch.verify;
  if (rows <= 0 || batch.slots == nullptr) {
    fn_set_error("gdn: an empty batch, or no slots");
    return -1;
  }
  if (record != nullptr) {
    // A verify call: the vendored replay record's domain.
    if (batch.lanes > kMaxLanes || batch.tokens < kMinRecordColumns || batch.tokens > kMaxRecordColumns ||
        record->valid_columns == nullptr || record->gdn_key == nullptr || rows > record->rows) {
      fn_set_error("gdn: a verify call is 1.." + std::to_string(kMaxLanes) + " lanes of " +
                   std::to_string(kMinRecordColumns) + ".." + std::to_string(kMaxRecordColumns) +
                   " columns with its records, in their " + std::to_string(record->rows) + " rows (got " +
                   std::to_string(batch.lanes) + " x " + std::to_string(batch.tokens) + ")");
      return -1;
    }
  } else if (per_lane ? batch.lanes > kMaxLanes : batch.lanes != 1) {
    fn_set_error("gdn: a call is 1.." + std::to_string(kMaxLanes) +
                 " lanes of one token, or one lane of several (got " + std::to_string(batch.lanes) + " x " +
                 std::to_string(batch.tokens) + ")");
    return -1;
  }
  if (x == nullptr || y == nullptr || state.conv == nullptr || state.recurrent == nullptr || state.slots <= 0) {
    fn_set_error("gdn: null activations or state");
    return -1;
  }
  if (!shaped(w.in_proj_qkv, kConvChannels, g.hidden) || !shaped(w.in_proj_z, kValueWidth, g.hidden) ||
      !shaped(w.in_proj_a, kValueHeads, g.hidden) || !shaped(w.in_proj_b, kValueHeads, g.hidden) ||
      !shaped(w.out_proj, g.hidden, kValueWidth) || w.conv == nullptr || w.a_log == nullptr ||
      w.dt_bias == nullptr || w.norm == nullptr) {
    fn_set_error("gdn: a weight is missing or has the wrong shape");
    return -1;
  }
  // A decode call on the decode chain (gdn_decode.h): this route's bits in three launches, the
  // second and third each a programmatic dependent of the one before it, the recurrence at 32 warps.
  if (chain && decode_chain_admits(g, w, batch)) {
    DecodeRoute route;
    route.fused = true;
    route.pdl = true;
    route.recurrence_warps = 32;
    return run_decode(g, state, w, batch, x, y, scratch, stream, route);
  }
  // A verify call on the chain's verify form (gdn_decode.h): this route's output and records in
  // three launches, the recurrence at kVerifyRecurrenceWarps, for the shapes where it pays
  // (kVerifyChainColumns, kVerifyChainLanes).
  if (chain && record != nullptr && batch.tokens <= kVerifyChainColumns && batch.lanes <= kVerifyChainLanes &&
      verify_chain_admits(g, w, batch)) {
    DecodeRoute route;
    route.fused = true;
    route.pdl = true;
    route.recurrence_warps = kVerifyRecurrenceWarps;
    return run_verify(g, state, w, batch, x, y, scratch, stream, ordinal, route);
  }

  try {
    auto scope = scratch.scope();
    const auto r = static_cast<std::size_t>(rows);
    // qkv: the projection, then the recurrence's output; split: the convolution's q | k | v, then
    // the gated norm's output.
    auto *qkv = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(r * kConvChannels * 2).data);
    auto *split = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(r * kConvChannels * 2).data);
    auto *z = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(r * kValueWidth * 2).data);
    auto *a = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(r * kValueHeads * 2).data);
    auto *b = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(r * kValueHeads * 2).data);
    auto *gf = static_cast<float *>(scratch.alloc_bytes(r * kValueHeads * 4).data);
    auto *beta = static_cast<float *>(scratch.alloc_bytes(r * kValueHeads * 4).data);
    __nv_bfloat16 *q = split;
    __nv_bfloat16 *k = q + r * kKeyWidth;
    __nv_bfloat16 *v = k + r * kKeyWidth;

    // GitHub #306, step 4: the four projections of x in one grouped GEMV launch when all four are
    // FP8 (GitHub #881: or all four six-bit) and the call is a GEMV's width, and the gating inside
    // the convolution's launch.
    const bool fusion = fused(Fusion::Gdn);
    // GitHub #838: a Qwen4-35B-A3B verify call past 8 rows in launches of 8, or (GitHub #983; #987: from
    // the load's rows) in the one launch of takes_verify_launch.
    const int32_t launch = verify_launch_rows(g, batch);
    if (fusion && (rows <= IGNIS_FP8_GEMV_MAX_TOKENS || (launch > 0 && launch <= IGNIS_FP8_GEMV_MAX_TOKENS)) &&
        groupable({&w.in_proj_qkv, &w.in_proj_z, &w.in_proj_a, &w.in_proj_b})) {
      const ignis_fp8_segment segments[4] = {{w.in_proj_qkv.data, static_cast<uint32_t>(kConvChannels), qkv},
                                             {w.in_proj_z.data, static_cast<uint32_t>(kValueWidth), z},
                                             {w.in_proj_a.data, static_cast<uint32_t>(kValueHeads), a},
                                             {w.in_proj_b.data, static_cast<uint32_t>(kValueHeads), b}};
      if (fn_linear_grouped(segments, 4, g.hidden, x, rows, stream, launch, w.in_proj_qkv.format) != 0) {
        fn_set_error(std::string("gdn: the grouped projections: ") + fn_last_error());
        return -1;
      }
    } else if (fusion && prompt_groupable({&w.in_proj_qkv, &w.in_proj_z, &w.in_proj_a, &w.in_proj_b}, rows, launch,
                                          batch.fp8_activations)) {
      // GitHub #956: a prompt chunk's four on the 16-bit route in one tensor-core launch.
      const ignis_fp8_segment segments[4] = {{w.in_proj_qkv.data, static_cast<uint32_t>(kConvChannels), qkv},
                                             {w.in_proj_z.data, static_cast<uint32_t>(kValueWidth), z},
                                             {w.in_proj_a.data, static_cast<uint32_t>(kValueHeads), a},
                                             {w.in_proj_b.data, static_cast<uint32_t>(kValueHeads), b}};
      if (fn_linear_segments(segments, 4, g.hidden, x, rows, stream) != 0) {
        fn_set_error(std::string("gdn: the prompt's projections: ") + fn_last_error());
        return -1;
      }
    } else if (fn_linear(w.in_proj_qkv, x, rows, qkv, false, scratch, stream, launch, batch.fp8_activations,
                         x_codes) != 0 ||
               fn_linear(w.in_proj_z, x, rows, z, false, scratch, stream, launch, batch.fp8_activations, x_codes) != 0 ||
               fn_linear(w.in_proj_a, x, rows, a, false, scratch, stream, launch, batch.fp8_activations) != 0 ||
               fn_linear(w.in_proj_b, x, rows, b, false, scratch, stream, launch, batch.fp8_activations) != 0) {
      return -1;
    }
    ConvGating gating;
    if (fusion) {
      gating = ConvGating{a, b, static_cast<const __nv_bfloat16 *>(w.a_log), static_cast<const __nv_bfloat16 *>(w.dt_bias),
                          gf, beta};
    } else {
      const int32_t gates = rows * kValueHeads;
      gating_kernel<kValueHeads><<<(gates + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
          a, b, static_cast<const __nv_bfloat16 *>(w.a_log), static_cast<const __nv_bfloat16 *>(w.dt_bias), gf,
          beta, gates);
    }
    // A verify call's conv inputs, before the recurrence's output overwrites qkv: the fold's taps.
    if (record != nullptr &&
        cudaMemcpyAsync(static_cast<unsigned char *>(record->gdn_conv) + static_cast<std::size_t>(ordinal) * record->gdn_layer_bytes,
                        qkv, r * kConvChannels * 2, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
      fn_set_error(std::string("gdn: recording the conv inputs failed: ") + cudaGetErrorString(cudaGetLastError()));
      return -1;
    }
    const int32_t chunks = (batch.tokens + kConvChunk - 1) / kConvChunk;
    const dim3 conv_grid((kConvChannels + kThreads - 1) / kThreads, static_cast<unsigned>(batch.lanes * chunks));
    conv_kernel<kValueHeads><<<conv_grid, kThreads, 0, stream>>>(
        qkv, static_cast<const __nv_bfloat16 *>(w.conv), static_cast<__nv_bfloat16 *>(state.conv), batch.slots,
        state.slots, batch.tokens, chunks, record != nullptr, q, k, v, gating);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
      fn_set_error(std::string("gdn: launch failed: ") + cudaGetErrorString(err));
      return -1;
    }

    const float scale = 1.0F / std::sqrt(static_cast<float>(kHeadDim));
    if (record != nullptr) {
      // Every lane's k + 1 columns from its slot's state, which stays as it is; the transitions'
      // raw inputs go to the layer's records for the commit's fold.
      const auto layer_at = [&](void *plane) {
        return static_cast<unsigned char *>(plane) + static_cast<std::size_t>(ordinal) * record->gdn_layer_bytes;
      };
      const int32_t t = batch.tokens;
      const int32_t lanes = batch.lanes;
      ninfer::Tensor states(state.recurrent, ninfer::DType::FP32, {kHeadDim, kHeadDim, kValueHeads, state.slots});
      ninfer::Tensor key_record(layer_at(record->gdn_key), ninfer::DType::BF16, {kHeadDim, kQkHeads, t, lanes});
      ninfer::Tensor value_record(layer_at(record->gdn_value), ninfer::DType::BF16, {kHeadDim, kValueHeads, t, lanes});
      ninfer::Tensor gate_record(layer_at(record->gdn_gate), ninfer::DType::FP32, {2, kValueHeads, t, lanes});
      ninfer::Tensor out(qkv, ninfer::DType::BF16, {kHeadDim, kValueHeads, t, lanes});
      ninfer::ops::gated_delta_net_replay_record(
          ninfer::Tensor(q, ninfer::DType::BF16, {kHeadDim, kQkHeads, t, lanes}),
          ninfer::Tensor(k, ninfer::DType::BF16, {kHeadDim, kQkHeads, t, lanes}),
          ninfer::Tensor(v, ninfer::DType::BF16, {kHeadDim, kValueHeads, t, lanes}),
          ninfer::Tensor(gf, ninfer::DType::FP32, {kValueHeads, t, lanes, 1}),
          ninfer::Tensor(beta, ninfer::DType::FP32, {kValueHeads, t, lanes, 1}), scale, states,
          ninfer::Tensor(const_cast<int32_t *>(record->valid_columns), ninfer::DType::I32, {lanes, 1, 1, 1}),
          ninfer::Tensor(const_cast<int32_t *>(batch.slots), ninfer::DType::I32, {lanes, 1, 1, 1}), key_record,
          value_record, gate_record, out, stream);
    } else if (per_lane) {
      const ninfer::Tensor lane_slots(const_cast<int32_t *>(batch.slots), ninfer::DType::I32,
                                      {batch.lanes, 1, 1, 1});
      ninfer::Tensor states(state.recurrent, ninfer::DType::FP32, {kHeadDim, kHeadDim, kValueHeads, state.slots});
      ninfer::Tensor out(qkv, ninfer::DType::BF16, {kHeadDim, kValueHeads, 1, rows});
      ninfer::ops::gated_delta_net_snapshot(
          ninfer::Tensor(q, ninfer::DType::BF16, {kHeadDim, kQkHeads, 1, rows}),
          ninfer::Tensor(k, ninfer::DType::BF16, {kHeadDim, kQkHeads, 1, rows}),
          ninfer::Tensor(v, ninfer::DType::BF16, {kHeadDim, kValueHeads, 1, rows}),
          ninfer::Tensor(gf, ninfer::DType::FP32, {kValueHeads, 1, rows, 1}),
          ninfer::Tensor(beta, ninfer::DType::FP32, {kValueHeads, 1, rows, 1}), scale, /*normalize_qk=*/true,
          states, ninfer::Tensor{}, lane_slots, lane_slots, out, stream);
    } else {
      // GitHub #933: ignis's own GDN prefill, the 27B's route (kernel/src/gdn_prefill.h), where the
      // load takes it and the call is wide enough; below gdn_prefill::kMinTokens, or on the vendored
      // route, the vendored op (its chunked kernels, or its recurrent kernel alone under 64 tokens).
      // Ours reads and writes the lane's slot in place when the caller names it: no state image.
      const bool ours = batch.gdn_prefill_ours && rows >= ignis::gdn_prefill::kMinTokens;
      const bool in_place = ours && batch.prompt_slot >= 0;
      if (in_place && batch.prompt_slot >= state.slots) {
        fn_set_error("gdn: the prompt slot " + std::to_string(batch.prompt_slot) + " is outside the pool's " +
                     std::to_string(state.slots));
        return -1;
      }
      void *image = in_place ? static_cast<void *>(state.recurrent + static_cast<std::size_t>(batch.prompt_slot) *
                                                                         (kRecurrentSlotBytes / sizeof(float)))
                             : scratch.alloc_bytes(kRecurrentSlotBytes).data;
      if (!in_place) {
        err = slot_copy(state.recurrent, image, kRecurrentSlotBytes, batch.slots, state.slots, true, stream);
        if (err != cudaSuccess) {
          fn_set_error(std::string("gdn: state gather failed: ") + cudaGetErrorString(err));
          return -1;
        }
      }
      ninfer::Tensor state_image(image, ninfer::DType::FP32, {kHeadDim, kHeadDim, kValueHeads});
      ninfer::Tensor out(qkv, ninfer::DType::BF16, {kHeadDim, kValueHeads, rows, 1});
      const ninfer::Tensor q_t(q, ninfer::DType::BF16, {kHeadDim, kQkHeads, rows, 1});
      const ninfer::Tensor k_t(k, ninfer::DType::BF16, {kHeadDim, kQkHeads, rows, 1});
      const ninfer::Tensor v_t(v, ninfer::DType::BF16, {kHeadDim, kValueHeads, rows, 1});
      const ninfer::Tensor g_t(gf, ninfer::DType::FP32, {kValueHeads, rows, 1, 1});
      const ninfer::Tensor beta_t(beta, ninfer::DType::FP32, {kValueHeads, rows, 1, 1});
      if (ours) {
        const ninfer::DeviceSpan ws =
            scratch.alloc_bytes(ignis::gdn_prefill::workspace_bytes(kQkHeads, kValueHeads, rows));
        // The prepare's products on the tensor cores, this program's form, where the full-rate rule
        // leaves the card their fp32 accumulator; on an RTX 30 or RTX 40 card the CUDA cores' form, the 27B's
        // there (gdn_prefill.h Products; the full-rate rule, kernel/src/full_rate.h).
        ignis::gdn_prefill::chunked(q_t, k_t, v_t, g_t, beta_t, scale, state_image, state_image, out, ws.data,
                                    ws.bytes, stream, 0,
                                    batch.gdn_prefill_tensor_cores ? ignis::gdn_prefill::Products::TensorCores
                                                                   : ignis::gdn_prefill::Products::CudaCores);
      } else {
        ninfer::ops::gated_delta_net(q_t, k_t, v_t, g_t, beta_t, scale, /*normalize_qk=*/true, scratch, state_image,
                                     state_image, out, stream);
      }
      if (!in_place) {
        err = slot_copy(state.recurrent, image, kRecurrentSlotBytes, batch.slots, state.slots, false, stream);
        if (err != cudaSuccess) {
          fn_set_error(std::string("gdn: state scatter failed: ") + cudaGetErrorString(err));
          return -1;
        }
      }
    }

    // GitHub #960: where the out projection takes FP8 activations (an FP8 row-scale or staged six-bit
    // matrix, not one a load marked for INT8), the gated norm writes their codes and scales, in the scratch the
    // projection would have quantized them into, and not the BF16 rows nobody else reads.
    Fp8Activations codes;
    const bool norm_codes = batch.fp8_activations && batch.producer_codes && launch == 0 &&
                            !w.out_proj.int8 && takes_fp8_activations(w.out_proj, rows);
    if (norm_codes) {
      codes.codes = static_cast<uint8_t *>(scratch.alloc_bytes(r * kValueWidth).data);
      codes.scales = static_cast<float *>(scratch.alloc_bytes(r * sizeof(float)).data);
      codes.cols = kValueWidth;
    }
    if (gated_norm(kValueHeads, qkv, z, w.norm, g.rms_norm_eps, rows, norm_codes ? nullptr : split,
                   norm_codes ? &codes : nullptr, stream) != 0) {
      return -1;
    }
    return fn_linear(w.out_proj, split, rows, y, false, scratch, stream, launch, batch.fp8_activations,
                     norm_codes ? &codes : nullptr);
  } catch (const std::exception &e) {
    fn_set_error(std::string("gdn: ") + e.what());
    return -1;
  }
}

}  // namespace

int32_t gated_norm(int32_t value_heads, const void *o, const void *z, const void *weight, float eps, int32_t rows,
                   void *out, const Fp8Activations *codes, cudaStream_t stream) {
  if (o == nullptr || z == nullptr || weight == nullptr || rows <= 0 ||
      (value_heads != kFlashNextHeads.gdn_value_heads && value_heads != kQwen4Heads.gdn_value_heads) ||
      (codes == nullptr ? out == nullptr
                        : codes->codes == nullptr || codes->scales == nullptr || codes->cols != value_width(value_heads))) {
    fn_set_error("gdn: the gated norm's operands, rows or heads are refused");
    return -1;
  }
  const auto *ob = static_cast<const __nv_bfloat16 *>(o);
  const auto *zb = static_cast<const __nv_bfloat16 *>(z);
  const auto *wb = static_cast<const __nv_bfloat16 *>(weight);
  auto *outb = static_cast<__nv_bfloat16 *>(out);
  if (codes == nullptr) {
    const int32_t units = rows * value_heads;
    gated_norm_kernel<<<(units * 32 + kThreads - 1) / kThreads, kThreads, 0, stream>>>(ob, zb, wb, eps, outb, units);
  } else if (value_heads == kQwen4Heads.gdn_value_heads) {
    gated_norm_codes_kernel<kQwen4Heads.gdn_value_heads><<<static_cast<uint32_t>(rows), kThreads, 0, stream>>>(
        ob, zb, wb, eps, outb, codes->codes, codes->scales);
  } else {
    gated_norm_codes_kernel<kFlashNextHeads.gdn_value_heads><<<static_cast<uint32_t>(rows), kThreads, 0, stream>>>(
        ob, zb, wb, eps, outb, codes->codes, codes->scales);
  }
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    fn_set_error(std::string("gdn: launch failed: ") + cudaGetErrorString(err));
    return -1;
  }
  return 0;
}

const char *check_geometry(const Geometry &g) {
  const bool value_heads =
      g.gdn_value_heads == kFlashNextHeads.gdn_value_heads || g.gdn_value_heads == kQwen4Heads.gdn_value_heads;
  if (g.gdn_qk_heads != kQkHeads || !value_heads || g.gdn_head_dim != kHeadDim || g.gdn_conv_kernel != kConvKernel) {
    return "gdn: the layer is written for 16 q/k heads, 48 or 32 value heads of 128 and a conv kernel of 4";
  }
  if (g.hidden <= 0 || g.hidden % 64 != 0) return "gdn: hidden must be a positive multiple of 64";
  return nullptr;
}

namespace {

int32_t run_any(const Geometry &g, const State &state, const GdnWeights &w, const Batch &batch, const void *x, void *y,
                ninfer::DeviceArena &scratch, cudaStream_t stream, int32_t ordinal, bool chain,
                const Fp8Activations *x_codes) {
  if (const char *why = check_geometry(g)) {
    fn_set_error(why);
    return -1;
  }
  return g.gdn_value_heads == kFlashNextHeads.gdn_value_heads
             ? run_heads<kFlashNextHeads.gdn_value_heads>(g, state, w, batch, x, y, scratch, stream, ordinal, chain,
                                                          x_codes)
             : run_heads<kQwen4Heads.gdn_value_heads>(g, state, w, batch, x, y, scratch, stream, ordinal, chain,
                                                      x_codes);
}

}  // namespace

int32_t run(const Geometry &g, const State &state, const GdnWeights &w, const Batch &batch,
            const void *x, void *y, ninfer::DeviceArena &scratch, cudaStream_t stream, int32_t ordinal,
            const Fp8Activations *x_codes) {
  return run_any(g, state, w, batch, x, y, scratch, stream, ordinal, true, x_codes);
}

int32_t run_route(const Geometry &g, const State &state, const GdnWeights &w, const Batch &batch, const void *x, void *y,
                  ninfer::DeviceArena &scratch, cudaStream_t stream, int32_t ordinal) {
  return run_any(g, state, w, batch, x, y, scratch, stream, ordinal, false, nullptr);
}

}  // namespace gdn

int32_t fn_gdn_layer(const Context &ctx, int32_t gdn_ordinal, const GdnWeights &w, const Batch &batch,
                     const void *x, void *y, ninfer::DeviceArena &scratch, cudaStream_t stream,
                     const Fp8Activations *x_codes) {
  if (ctx.pool == nullptr) {
    fn_set_error("fn_gdn_layer: no seq pool");
    return -1;
  }
  // The pool's slots must be the layout the kernels address: [slot][3][10240] taps and
  // [slot][48][128][128] fp32 states on Flash-Next, [slot][3][8192] and [slot][32][128][128] on
  // Qwen4-35B-A3B.
  const ninfer::LinearAttentionStatePoolSpec &spec = ctx.pool->gdn_pool.spec;
  const int32_t value_heads = ctx.g.gdn_value_heads;
  if (spec.conv_channels != gdn::conv_channels(value_heads) || spec.conv_width != gdn::kConvStateTaps ||
      spec.value_heads != value_heads || spec.value_head_dim != gdn::kHeadDim ||
      spec.key_head_dim != gdn::kHeadDim || spec.conv_dtype != ninfer::DType::BF16) {
    fn_set_error("fn_gdn_layer: the seq pool's GDN state is not " +
                 std::to_string(gdn::conv_channels(value_heads)) + " x 3 BF16 taps and " +
                 std::to_string(value_heads) + " x 128 x 128 fp32");
    return -1;
  }
  gdn::State state;
  try {
    const auto layer = static_cast<std::uint32_t>(gdn_ordinal);
    state.conv = ctx.pool->gdn_pool.conv_slot(layer, 0).data;
    state.recurrent = static_cast<float *>(ctx.pool->gdn_pool.recurrent_slot(layer, 0).data);
    state.slots = ctx.pool->gdn_pool.slot_count();
  } catch (const std::exception &e) {
    fn_set_error(std::string("fn_gdn_layer: GDN layer ") + std::to_string(gdn_ordinal) + ": " + e.what());
    return -1;
  }
  return gdn::run(ctx.g, state, w, batch, x, y, scratch, stream, gdn_ordinal, x_codes);
}

std::size_t fn_gdn_layer_scratch_bytes(const Geometry &g, int32_t rows) {
  if (rows <= 0) return 0;
  std::size_t bytes = gdn::activation_bytes(g.gdn_value_heads, rows);
  if (rows > 1) {
    // A prefill call's recurrent state image and the chunked recurrence's workspace, the vendored
    // op's or, from gdn_prefill::kMinTokens rows (GitHub #933), ours, whichever the call takes; ours
    // is the smaller at every width it runs (test_gdn_prefill), so either route plans the same
    // bytes. A decode call of several lanes takes neither: counted anyway, the rows alone cannot
    // tell them apart.
    const std::size_t vendored =
        ninfer::ops::gated_delta_net_workspace_capacity_bytes(gdn::kQkHeads, g.gdn_value_heads, true, 1, rows);
    const std::size_t ours = rows >= ignis::gdn_prefill::kMinTokens
                                 ? ignis::gdn_prefill::workspace_bytes(gdn::kQkHeads, g.gdn_value_heads, rows)
                                 : 0;
    bytes += gdn::aligned(gdn::recurrent_slot_bytes(g.gdn_value_heads)) + std::max(vendored, ours) + 256;
  }
  return bytes;
}

}  // namespace ignis::flash_next
