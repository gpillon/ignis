// ignis kernel leaf -- the Flash-Next decode round's GDN chain (GitHub #580, #819; gdn_decode.h for
// the stages and the bits): OURS (ADR 0043), but for its two recurrence kernels, recurrence_kernel
// and record_kernel, which are ADAPTED (ADR 0051 tier 2).
//
// The ADAPTED part: the two kernels restate the vendored recurrence's per-token body around that
// header's own device functions.
//   Upstream: the reference, gpillon/ninfer, commit a00648cb828457986cf5b4b4f712b4cbcd7af0d1
//   (the commit kernel/vendor/manifest.json pins), Apache-2.0 (kernel/vendor/LICENSE):
//   src/ops/linear_attention/gated_delta_net/recurrent.cuh  recurrent_bf16_body's control flow
//       in its Snapshot form (recurrence_kernel: the state loaded, the raw key loaded and
//       normalized, then the token's gate, value, transition and readout, the state stored) and in
//       its Record form (record_kernel: the same over a lane's valid columns from its slot's
//       state, with the raw key, value and gate stores, the next key loaded after each
//       transition, and an invalid column's exact zero).
//   From the vendored reference, called and not copied: load_qk_lane, store_qk_lane,
//   load_raw_qk_lane, normalize_qk_lane, load_source_gate, load_value_lane, apply_gdn_transition
//   and readout_and_store (the same header, included below with its one non-template kernel
//   renamed), and store_vec (ops/common/memory.cuh).
//   Changed here: one CTA per (value head, lane), each warp walking groups of four of the head's
//   value rows; the state loaded before the dependency wait; the readouts meeting in shared memory
//   for the head's gated norm (gdn.cu's, ours) in the same kernel; compiled once per model of
//   heads.h.
// The rest of the file is our own.
//
// Each kernel here restates, at a decode call's shapes (one token per lane), operations gdn::run
// launches elsewhere, with the same operands, the same operations and the same order:
// - the FP8 GEMV: the paired form of fp8_linear.cu's GEMV route, the form gdn::run's own grouped
//   projections and out projection run at a decode call's width (../fp8_gemv_rows.cuh: two output
//   rows a warp, lane l summing its 16-code chunks l, l + 32, ... in that order, then the same
//   butterfly, the lanes fixed at compile time), its codes loaded before the producer wait;
// - the convolution and the gating: gdn.cu's conv_kernel at one token and its gate_one;
// - the recurrence: the vendored snapshot form's per-token step, recurrent.cuh's own device
//   functions (as verify.cu's fold runs them), one call per group of four value rows -- a value
//   row's transition and readout read only its own state, the key, its value and the head's gate;
// - the gated norm: gdn.cu's gated_norm_kernel, one warp per (lane, value head).
// A verify call's form (run_verify) restates the same at its columns: the convolution as
// conv_kernel's keep_taps call over a lane's columns, the conv inputs recorded as gdn::run copies
// them, and the recurrence as the vendored replay record's (recurrent.cuh's Record mode) with its
// records' stores; test_flash_next_verify holds it to gdn::run bit for bit.
// A producer's output is read with plain loads after the wait, never through the read-only
// cache. A kernel releases its dependent at entry only on the pdl route (`release`): the vendored
// recurrence launches as a programmatic dependent on every route, so a plain route must not
// release it early. Every kernel takes the model's dimensions (Dims) as its template argument, one
// instantiation per model of heads.h. test_flash_next_gdn.cu holds every route to gdn::run bit for
// bit at both models' dimensions.

#include "gdn_decode.h"

#include "heads.h"
#include "../f6_rows.cuh"
#include "../fp8_gemv_rows.cuh"
#include "../pdl_launch.cuh"

#include "ignis_fp8_linear.h"

#include "ninfer/ops/gated_delta_net.h"
// The header also defines one non-template kernel, which the vendored library compiles itself:
// renamed in this object so the two libraries do not both define it (as verify.cu does).
#define recurrent_fp32_kernel ignis_fn_gdn_decode_unused_recurrent_fp32_kernel
#include "ops/linear_attention/gated_delta_net/recurrent.cuh"
#undef recurrent_fp32_kernel

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>
#include <exception>
#include <string>

namespace ignis::flash_next::gdn {

namespace {

namespace gd = ninfer::ops::detail::gated_delta_net;

constexpr int32_t kMaxTokens = IGNIS_FP8_GEMV_MAX_TOKENS;
// PROTOTYPE: the verify form past a GEMV's 8 tokens, at 14 and 16 (7 and 8 lanes of 2 columns):
// 2 rows x 16 tokens are a warp's 32 lanes.
constexpr bool wide_rows(int32_t rows) { return rows == 14 || rows == 16; }
constexpr int32_t kThreads = 256;
constexpr int64_t kStateFloats = static_cast<int64_t>(kHeadDim) * kHeadDim;

static_assert(kHeadDim == gd::kStateDim && gd::kQkPerLane * 32 == kHeadDim,
              "the vendored step's lane holds four key columns of a 128-wide head");
static_assert(kMaxLanes <= kMaxTokens, "a decode call's lanes are GEMV tokens");

// A model's dimensions (heads.h): the GEMVs' columns are compile-time.
template <int32_t kHiddenOf, int32_t kValueHeadsOf>
struct Dims {
  static constexpr int32_t kHidden = kHiddenOf;
  static constexpr int32_t kValueHeads = kValueHeadsOf;
  static constexpr int32_t kValueWidth = value_width(kValueHeads);
  static constexpr int32_t kConvChannels = conv_channels(kValueHeads);
  static constexpr int32_t kInChunks = kHidden / 16 / 32;       // 16-byte code vectors per lane
  static constexpr int32_t kOutChunks = kValueWidth / 16 / 32;
  static constexpr int32_t kProjRows = kConvChannels + kValueWidth + 2 * kValueHeads;
  static constexpr int64_t kSlotFloats = kValueHeads * kStateFloats;

  static_assert(kHidden % 512 == 0 && kValueWidth % 512 == 0, "a GEMV lane holds whole 16-code chunks");
  static_assert(kConvChannels % kThreads == 0, "the unfused convolution's CTAs are whole");
  static_assert(kValueHeads % kQkHeads == 0, "a q/k head serves whole value heads");
};

using FlashNextDims = Dims<kFlashNextHeads.hidden, kFlashNextHeads.gdn_value_heads>;
using Qwen4Dims = Dims<kQwen4Heads.hidden, kQwen4Heads.gdn_value_heads>;

// ---- the FP8 GEMV's weights ------------------------------------------------------------------

struct Fp8Rows {
  const uint8_t *codes = nullptr;
  const __nv_bfloat16 *scales = nullptr;
};

// A row-scale payload's codes [rows][cols] and its BF16 scales at the next multiple of 256 bytes
// (GitHub #881: or its six-bit form's rows, the scales where they were).
Fp8Rows fp8_rows(const Linear &l) {
  const auto *p = static_cast<const uint8_t *>(l.data);
  const std::size_t scales_at = (static_cast<std::size_t>(l.rows) * l.cols + 255) / 256 * 256;
  return Fp8Rows{p, reinterpret_cast<const __nv_bfloat16 *>(p + scales_at)};
}

// GitHub #881: how the six-bit twins below (proj_paired_f6_kernel, out_paired_f6_kernel) read
// their rows -- the six-bit form (../f6_rows.cuh), whose sums are the FP8 ones' on the rounded
// codes. The FP8 kernels keep their names and code.
struct F6Reader {
  using Chunk = ignis::f6_rows::Chunk;
  __host__ __device__ static constexpr std::size_t row_bytes(int cols) { return ignis::f6_rows::row_bytes(cols); }
  template <int R, int U>
  __device__ static __forceinline__ void load(const uint8_t *const (&rows)[R], int cols, int lane, int j0,
                                              Chunk (&v)[R][U]) {
    ignis::f6_rows::load_batch(rows, cols, lane, j0, v);
  }
  template <int R, int U, int TOK>
  __device__ static __forceinline__ void accumulate(const Chunk (&v)[R][U], const __nv_bfloat16 *x, int cols, int lane,
                                                    int j0, float (&acc)[R][TOK]) {
    ignis::f6_rows::accumulate<false>(v, x, cols, lane, j0, acc);
  }
};

// ---- the convolution, the gating and the gated norm (gdn.cu's) --------------------------------

__device__ __forceinline__ float round_bf16(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// gate_one's g of an a value, and its beta of a b value.
__device__ __forceinline__ float gate_g(float a, float dt_bias, float a_log) {
  const float x = a + dt_bias;
  const float softplus = x > 20.0F ? x : log1pf(expf(x));
  return -expf(a_log) * softplus;
}

__device__ __forceinline__ float gate_beta(float b) {
  const float sig = 1.0F / (1.0F + expf(-b));
  return round_bf16(sig);
}

// conv_kernel's step of one channel at one token: u the lane's taps, oldest first, xt the token's
// BF16 projection.
__device__ __forceinline__ __nv_bfloat16 conv_token(const float (&w)[kConvKernel], const float (&u)[kConvStateTaps],
                                                    float xt) {
  const float s = round_bf16(fmaf(w[3], xt, fmaf(w[2], u[2], fmaf(w[1], u[1], w[0] * u[0]))));
  return __float2bfloat16_rn(s / (1.0F + expf(-s)));
}

// Where conv_kernel writes channel c of lane `lane`: q | k | v.
template <class M>
__device__ __forceinline__ __nv_bfloat16 *conv_out(__nv_bfloat16 *q, __nv_bfloat16 *k, __nv_bfloat16 *v, int lane,
                                                   int c) {
  if (c < kKeyWidth) return q + static_cast<int64_t>(lane) * kKeyWidth + c;
  if (c < 2 * kKeyWidth) return k + static_cast<int64_t>(lane) * kKeyWidth + (c - kKeyWidth);
  return v + static_cast<int64_t>(lane) * M::kValueWidth + (c - 2 * kKeyWidth);
}

// The taps after one token: the two newest old ones, then the token's projection.
template <class M>
__device__ __forceinline__ void shift_taps(__nv_bfloat16 *tap, const float (&old)[kConvStateTaps], __nv_bfloat16 xt) {
  tap[0] = __float2bfloat16_rn(old[1]);
  tap[M::kConvChannels] = __float2bfloat16_rn(old[2]);
  tap[2 * M::kConvChannels] = xt;
}

// gated_norm_kernel's warp over one unit of kHeadDim: o, z and out at the unit.
__device__ __forceinline__ void gated_norm_unit(const __nv_bfloat16 *o, const __nv_bfloat16 *z,
                                                const __nv_bfloat16 *weight, float eps, __nv_bfloat16 *out,
                                                int lane) {
  const int at = lane * 4;
  const uint2 ov = *reinterpret_cast<const uint2 *>(o + at);
  const uint2 zv = *reinterpret_cast<const uint2 *>(z + at);
  const uint2 wv = *reinterpret_cast<const uint2 *>(weight + at);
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
  *reinterpret_cast<uint2 *>(out + at) = result;
}

// ---- the projections --------------------------------------------------------------------------

// The four projections' rows one after another (qkv, z, a, b), as ignis_fp8_linear_grouped lays
// them out for gdn::run.
template <class M>
__device__ __forceinline__ int segment_of(int row) {
  return row < M::kConvChannels                                     ? 0
         : row < M::kConvChannels + M::kValueWidth                  ? 1
         : row < M::kConvChannels + M::kValueWidth + M::kValueHeads ? 2
                                                                    : 3;
}
template <class M>
__device__ __forceinline__ int segment_first(int seg) {
  return seg == 0 ? 0
         : seg == 1 ? M::kConvChannels
         : seg == 2 ? M::kConvChannels + M::kValueWidth
                    : M::kConvChannels + M::kValueWidth + M::kValueHeads;
}
template <class M>
__device__ __forceinline__ int segment_rows(int seg) {
  return seg == 0 ? M::kConvChannels : seg == 1 ? M::kValueWidth : M::kValueHeads;
}

struct ProjArgs {
  Fp8Rows w[4];               // qkv, z, a, b
  __nv_bfloat16 *y[4];        // unfused: where each is stored; fused: z's only
  const __nv_bfloat16 *x;     // [tokens][hidden], the producer's
  int32_t tokens;
  // The fused epilogue's.
  const __nv_bfloat16 *conv;  // [conv channels][kConvKernel]
  __nv_bfloat16 *taps;        // [slots][kConvStateTaps][conv channels]
  const int32_t *slots;
  int32_t slot_count;
  __nv_bfloat16 *q, *k, *v;
  const __nv_bfloat16 *a_log, *dt_bias;
  float *g, *beta;
  bool release;
  // A verify call's (kVerify): its columns a lane (token t is lane t / columns' column t % columns)
  // and the layer's conv-input record [tokens][conv channels].
  int32_t columns;
  __nv_bfloat16 *conv_record;
};

// A verify call's convolution input i (0..2, oldest first) at column j of a lane: the projection of
// its column j - 3 + i -- `rounded(column)`, that column's BF16 output -- or, before its first
// column, tap j + i: conv_kernel's u at one thread's chunk 0.
template <class Rounded>
__device__ __forceinline__ void verify_conv_inputs(const float (&old)[kConvStateTaps], int j, Rounded rounded,
                                                   float (&u)[kConvStateTaps]) {
#pragma unroll
  for (int i = 0; i < kConvStateTaps; ++i) {
    const int column = j - kConvStateTaps + i;
    u[i] = column >= 0 ? __bfloat162float(rounded(column)) : old[j + i];
  }
}

// The projections in the FP8 GEMV route's paired form (../fp8_gemv_rows.cuh): two output rows a
// warp, two warps a CTA, TOK the call's lanes; lane rr * TOK + t holds row rr's sum against lane t's
// token and runs the epilogue for it. kFused: a qkv row's epilogue is its channel's convolution (the
// taps rewritten in place), an a row's g, a b row's beta; z is stored either way. kVerify (fused
// only): a verify call's, the convolution over the lane's columns, the taps left and the
// projection recorded.
constexpr int32_t kPairRows = 2;
constexpr int32_t kPairWarps = 2;
constexpr int32_t kPairThreads = kPairWarps * 32;

template <class M, bool kFused, int TOK, bool kVerify = false>
__global__ void __launch_bounds__(kPairThreads) proj_paired_kernel(const __grid_constant__ ProjArgs p) {
  namespace fr = ignis::fp8_rows;
  static_assert(kFused || !kVerify, "a verify call's projections are the fused route's");
  static_assert(M::kConvChannels % kPairRows == 0 && M::kValueWidth % kPairRows == 0 && M::kValueHeads % kPairRows == 0,
                "a warp's rows are one segment's");
  static_assert(M::kProjRows % (kPairRows * kPairWarps) == 0, "the paired CTAs are whole");
  static_assert(fr::batch_chunks(kPairRows, M::kInChunks) == M::kInChunks, "a row's codes in one batch");
  if (p.release) ignis::pdl::launch_dependents();
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int row = (static_cast<int>(blockIdx.x) * kPairWarps + static_cast<int>(threadIdx.x >> 5)) * kPairRows;
  const int seg = segment_of<M>(row);
  const int first = row - segment_first<M>(seg);
  const uint8_t *rows_at[kPairRows];
#pragma unroll
  for (int i = 0; i < kPairRows; ++i) rows_at[i] = p.w[seg].codes + static_cast<size_t>(first + i) * M::kHidden;
  uint4 codes[kPairRows][M::kInChunks];
  fr::load_batch(rows_at, M::kHidden, lane, 0, codes);
  const bool holds = lane < kPairRows * TOK;
  const int rr = holds ? lane / TOK : 0;
  const int t = lane - rr * TOK;
  const int r = first + rr;
  const float scale = __bfloat162float(p.w[seg].scales[r]);
  // The epilogue's own operands, none of them the producer's.
  float cw[kConvKernel] = {};
  float old[kConvStateTaps] = {};
  __nv_bfloat16 *tap = nullptr;
  float a_log = 0.0F, dt_bias = 0.0F;
  if constexpr (kFused) {
    if (seg == 0 && holds) {
      const int32_t slot = p.slots[kVerify ? t / p.columns : t];
      if (slot < 0 || slot >= p.slot_count) __trap();
      tap = p.taps + static_cast<int64_t>(slot) * kConvStateTaps * M::kConvChannels + r;
      for (int32_t j = 0; j < kConvStateTaps; ++j) old[j] = __bfloat162float(tap[static_cast<int64_t>(j) * M::kConvChannels]);
      const uint2 wv = *reinterpret_cast<const uint2 *>(p.conv + static_cast<int64_t>(r) * kConvKernel);
      const auto *wh = reinterpret_cast<const __nv_bfloat16 *>(&wv);
      for (int32_t j = 0; j < kConvKernel; ++j) cw[j] = __bfloat162float(wh[j]);
    } else if (seg == 2) {
      a_log = __bfloat162float(p.a_log[r]);
      dt_bias = __bfloat162float(p.dt_bias[r]);
    }
  }
  fr::hold();
  ignis::pdl::wait();
  float acc[kPairRows][TOK];
  fr::start(acc);
  fr::accumulate<false>(codes, p.x, M::kHidden, lane, 0, acc);
  fr::finish(acc);
  if (!holds) return;
  const __nv_bfloat16 out = __float2bfloat16_rn(fr::pick(acc, lane) * scale);
  if (!kFused || seg == 1) {
    p.y[seg][static_cast<size_t>(t) * segment_rows<M>(seg) + r] = out;
    return;
  }
  const float xt = __bfloat162float(out);
  if (seg == 0) {
    if constexpr (kVerify) {
      // Every lane holds every (row, token) sum (finish's butterfly): row rr's earlier columns here.
      const int j = t % p.columns;
      float u[kConvStateTaps];
      verify_conv_inputs(
          old, j, [&](int column) { return __float2bfloat16_rn(fr::pick(acc, rr * TOK + t - j + column) * scale); }, u);
      *conv_out<M>(p.q, p.k, p.v, t, r) = conv_token(cw, u, xt);
      p.conv_record[static_cast<size_t>(t) * M::kConvChannels + r] = out;
      (void)tap;  // the commit's fold writes the taps
    } else {
      *conv_out<M>(p.q, p.k, p.v, t, r) = conv_token(cw, old, xt);
      shift_taps<M>(tap, old, out);
    }
  } else if (seg == 2) {
    p.g[t * M::kValueHeads + r] = gate_g(xt, dt_bias, a_log);
  } else {
    p.beta[t * M::kValueHeads + r] = gate_beta(xt);
  }
}

// GitHub #881: proj_paired_kernel's code on the six-bit form, through its Reader.
template <class Reader, class M, bool kFused, int TOK, bool kVerify>
__device__ __forceinline__ void proj_paired_body(const ProjArgs &p) {
  namespace fr = ignis::fp8_rows;
  static_assert(kFused || !kVerify, "a verify call's projections are the fused route's");
  static_assert(M::kConvChannels % kPairRows == 0 && M::kValueWidth % kPairRows == 0 && M::kValueHeads % kPairRows == 0,
                "a warp's rows are one segment's");
  static_assert(M::kProjRows % (kPairRows * kPairWarps) == 0, "the paired CTAs are whole");
  static_assert(fr::batch_chunks(kPairRows, M::kInChunks) == M::kInChunks, "a row's codes in one batch");
  if (p.release) ignis::pdl::launch_dependents();
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int row = (static_cast<int>(blockIdx.x) * kPairWarps + static_cast<int>(threadIdx.x >> 5)) * kPairRows;
  const int seg = segment_of<M>(row);
  const int first = row - segment_first<M>(seg);
  const uint8_t *rows_at[kPairRows];
#pragma unroll
  for (int i = 0; i < kPairRows; ++i) rows_at[i] = p.w[seg].codes + static_cast<size_t>(first + i) * Reader::row_bytes(M::kHidden);
  typename Reader::Chunk codes[kPairRows][M::kInChunks];
  Reader::load(rows_at, M::kHidden, lane, 0, codes);
  const bool holds = lane < kPairRows * TOK;
  const int rr = holds ? lane / TOK : 0;
  const int t = lane - rr * TOK;
  const int r = first + rr;
  const float scale = __bfloat162float(p.w[seg].scales[r]);
  // The epilogue's own operands, none of them the producer's.
  float cw[kConvKernel] = {};
  float old[kConvStateTaps] = {};
  __nv_bfloat16 *tap = nullptr;
  float a_log = 0.0F, dt_bias = 0.0F;
  if constexpr (kFused) {
    if (seg == 0 && holds) {
      const int32_t slot = p.slots[kVerify ? t / p.columns : t];
      if (slot < 0 || slot >= p.slot_count) __trap();
      tap = p.taps + static_cast<int64_t>(slot) * kConvStateTaps * M::kConvChannels + r;
      for (int32_t j = 0; j < kConvStateTaps; ++j) old[j] = __bfloat162float(tap[static_cast<int64_t>(j) * M::kConvChannels]);
      const uint2 wv = *reinterpret_cast<const uint2 *>(p.conv + static_cast<int64_t>(r) * kConvKernel);
      const auto *wh = reinterpret_cast<const __nv_bfloat16 *>(&wv);
      for (int32_t j = 0; j < kConvKernel; ++j) cw[j] = __bfloat162float(wh[j]);
    } else if (seg == 2) {
      a_log = __bfloat162float(p.a_log[r]);
      dt_bias = __bfloat162float(p.dt_bias[r]);
    }
  }
  fr::hold();
  ignis::pdl::wait();
  float acc[kPairRows][TOK];
  fr::start(acc);
  Reader::accumulate(codes, p.x, M::kHidden, lane, 0, acc);
  fr::finish(acc);
  if (!holds) return;
  const __nv_bfloat16 out = __float2bfloat16_rn(fr::pick(acc, lane) * scale);
  if (!kFused || seg == 1) {
    p.y[seg][static_cast<size_t>(t) * segment_rows<M>(seg) + r] = out;
    return;
  }
  const float xt = __bfloat162float(out);
  if (seg == 0) {
    if constexpr (kVerify) {
      // Every lane holds every (row, token) sum (finish's butterfly): row rr's earlier columns here.
      const int j = t % p.columns;
      float u[kConvStateTaps];
      verify_conv_inputs(
          old, j, [&](int column) { return __float2bfloat16_rn(fr::pick(acc, rr * TOK + t - j + column) * scale); }, u);
      *conv_out<M>(p.q, p.k, p.v, t, r) = conv_token(cw, u, xt);
      p.conv_record[static_cast<size_t>(t) * M::kConvChannels + r] = out;
      (void)tap;  // the commit's fold writes the taps
    } else {
      *conv_out<M>(p.q, p.k, p.v, t, r) = conv_token(cw, old, xt);
      shift_taps<M>(tap, old, out);
    }
  } else if (seg == 2) {
    p.g[t * M::kValueHeads + r] = gate_g(xt, dt_bias, a_log);
  } else {
    p.beta[t * M::kValueHeads + r] = gate_beta(xt);
  }
}

// GitHub #881: the projections on the six-bit form.
template <class M, bool kFused, int TOK, bool kVerify = false>
__global__ void __launch_bounds__(kPairThreads) proj_paired_f6_kernel(const __grid_constant__ ProjArgs p) {
  proj_paired_body<F6Reader, M, kFused, TOK, kVerify>(p);
}

// ---- the unfused convolution and gated norm ---------------------------------------------------

struct ConvArgs {
  const __nv_bfloat16 *qkv;  // [lanes][conv channels], the producer's
  const __nv_bfloat16 *conv;
  __nv_bfloat16 *taps;
  const int32_t *slots;
  int32_t slot_count;
  __nv_bfloat16 *q, *k, *v;
  const __nv_bfloat16 *a, *b;  // [lanes][value heads], the producer's
  const __nv_bfloat16 *a_log, *dt_bias;
  float *g, *beta;
  bool release;
};

// conv_kernel at one token per lane, grid (conv channels / kThreads, lanes): CTA (0, lane) gates
// the lane's heads.
template <class M>
__global__ void __launch_bounds__(kThreads) conv_decode_kernel(const __grid_constant__ ConvArgs p) {
  if (p.release) ignis::pdl::launch_dependents();
  const int lane = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int32_t slot = p.slots[lane];
  if (slot < 0 || slot >= p.slot_count) __trap();
  __nv_bfloat16 *tap = p.taps + static_cast<int64_t>(slot) * kConvStateTaps * M::kConvChannels + c;
  float old[kConvStateTaps];
  for (int32_t j = 0; j < kConvStateTaps; ++j) old[j] = __bfloat162float(tap[static_cast<int64_t>(j) * M::kConvChannels]);
  const uint2 wv = *reinterpret_cast<const uint2 *>(p.conv + static_cast<int64_t>(c) * kConvKernel);
  const auto *wh = reinterpret_cast<const __nv_bfloat16 *>(&wv);
  float cw[kConvKernel];
  for (int32_t j = 0; j < kConvKernel; ++j) cw[j] = __bfloat162float(wh[j]);
  ignis::pdl::wait();
  if (blockIdx.x == 0 && threadIdx.x < static_cast<unsigned>(M::kValueHeads)) {
    const int h = static_cast<int>(threadIdx.x);
    const int i = lane * M::kValueHeads + h;
    p.g[i] = gate_g(__bfloat162float(p.a[i]), __bfloat162float(p.dt_bias[h]), __bfloat162float(p.a_log[h]));
    p.beta[i] = gate_beta(__bfloat162float(p.b[i]));
  }
  const __nv_bfloat16 x = p.qkv[static_cast<int64_t>(lane) * M::kConvChannels + c];
  *conv_out<M>(p.q, p.k, p.v, lane, c) = conv_token(cw, old, __bfloat162float(x));
  shift_taps<M>(tap, old, x);
}

// gated_norm_kernel: one warp per (lane, value head) unit; o and z the producers'.
__global__ void __launch_bounds__(kThreads) gated_norm_decode_kernel(const __nv_bfloat16 *o, const __nv_bfloat16 *z,
                                                                     const __nv_bfloat16 *weight, float eps,
                                                                     __nv_bfloat16 *out, int32_t units,
                                                                     bool release) {
  if (release) ignis::pdl::launch_dependents();
  const int32_t unit = static_cast<int32_t>((blockIdx.x * blockDim.x + threadIdx.x) / 32);
  const int lane = static_cast<int>(threadIdx.x % 32);
  ignis::pdl::wait();
  if (unit >= units) return;
  const int64_t at = static_cast<int64_t>(unit) * kHeadDim;
  gated_norm_unit(o + at, z + at, weight, eps, out + at, lane);
}

// ---- the fused recurrence ---------------------------------------------------------------------

struct RecurrenceArgs {
  const __nv_bfloat16 *q, *k, *v;  // the projections' (the producer's)
  const float *g, *beta;
  float *states;                   // [slots][value heads][kHeadDim][kHeadDim]
  const int32_t *slots;
  int32_t slot_count;
  float scale;
  const __nv_bfloat16 *z;          // [lanes][value width], the producer's
  const __nv_bfloat16 *norm;
  float eps;
  __nv_bfloat16 *out;              // [lanes][value width]: the gated norm's
  bool release;
};

// CTA (value head, lane), kWarps warps: warp w's groups of four value rows are gi * kWarps + w.
// The head's state is loaded before the wait; its readout meets in shared memory for the norm.
template <class M, int kWarps>
__global__ void __launch_bounds__(kWarps * 32) recurrence_kernel(const __grid_constant__ RecurrenceArgs p) {
  constexpr int kGroups = gd::kStateDim / gd::kDvPerWarp / kWarps;
  static_assert(kGroups >= 1 && kGroups * gd::kDvPerWarp * kWarps == gd::kStateDim, "whole groups of four rows");
  if (p.release) ignis::pdl::launch_dependents();
  __shared__ __align__(16) __nv_bfloat16 o[gd::kStateDim];
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int h = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  const int qk = h / (M::kValueHeads / kQkHeads);
  const auto dqk_base = static_cast<uint32_t>(lane * gd::kQkPerLane);
  const int32_t slot = p.slots[row];
  if (slot < 0 || slot >= p.slot_count) __trap();
  float *head = p.states + static_cast<int64_t>(slot) * M::kSlotFloats + static_cast<int64_t>(h) * kStateFloats;
  const auto dv_of = [&](int gi) { return static_cast<uint32_t>((gi * kWarps + warp) * gd::kDvPerWarp); };
  __align__(16) float state[kGroups][gd::kDvPerWarp][gd::kQkPerLane];
#pragma unroll
  for (int gi = 0; gi < kGroups; ++gi) {
#pragma unroll
    for (int r = 0; r < gd::kDvPerWarp; ++r) {
      gd::load_qk_lane(state[gi][r], head + static_cast<int64_t>(dv_of(gi) + r) * gd::kStateDim, dqk_base);
    }
  }
  ignis::pdl::wait();
  gd::RawQkLane key = gd::load_raw_qk_lane(p.k + (static_cast<int64_t>(row) * kQkHeads + qk) * gd::kStateDim, dqk_base);
  gd::normalize_qk_lane<true>(key.value, lane);
  const gd::RawGatePair gate = gd::load_source_gate(p.g, p.beta, static_cast<int64_t>(row) * M::kValueHeads + h);
  const __nv_bfloat16 *values = p.v + (static_cast<int64_t>(row) * M::kValueHeads + h) * gd::kStateDim;
  const __nv_bfloat16 *query = p.q + (static_cast<int64_t>(row) * kQkHeads + qk) * gd::kStateDim;
#pragma unroll
  for (int gi = 0; gi < kGroups; ++gi) {
    const uint32_t dv = dv_of(gi);
    const gd::RawValueLane value = gd::load_value_lane(values, lane, dv);
    gd::apply_gdn_transition(state[gi], key.value, value.value, gate.g, gate.beta);
    gd::readout_and_store<true>(state[gi], query, o, dqk_base, dv, lane, p.scale);
#pragma unroll
    for (int r = 0; r < gd::kDvPerWarp; ++r) {
      gd::store_qk_lane(state[gi][r], head + static_cast<int64_t>(dv + r) * gd::kStateDim, dqk_base);
    }
  }
  __syncthreads();
  if (warp == 0) {
    const int64_t unit = (static_cast<int64_t>(row) * M::kValueHeads + h) * kHeadDim;
    gated_norm_unit(o, p.z + unit, p.norm, p.eps, p.out + unit, lane);
  }
}

// ---- the verify call's recurrence -------------------------------------------------------------

struct RecordArgs {
  RecurrenceArgs r;              // its q, k, v, g, beta, z rows [lanes * columns], the lane's (row's) slot
  int32_t columns;               // columns a lane
  const int32_t *valid;          // [lanes]: each lane's valid columns (1..columns), staged before the call
  __nv_bfloat16 *key_record;     // the layer's: [lanes * columns][kQkHeads][kHeadDim]
  __nv_bfloat16 *value_record;   // [lanes * columns][value heads][kHeadDim]
  uint2 *gate_record;            // [lanes * columns][value heads]: {g, beta} bits
};

// CTA (value head, lane), kWarps warps over the head's value rows as recurrence_kernel's: the
// vendored record mode's step (recurrent_bf16_body<Record>) over the lane's valid columns from the
// slot's state, which stays as it is -- each warp the same per-row transitions and readouts, each
// raw key stored by the head group's first head's warp 0, each value by its row's lane, each gate
// by thread 0 -- the readouts meeting in shared memory, an invalid column's exact zero; then warp c
// runs column c's gated norm.
template <class M, int kWarps>
__global__ void __launch_bounds__(kWarps * 32) record_kernel(const __grid_constant__ RecordArgs a) {
  constexpr int kGroups = gd::kStateDim / gd::kDvPerWarp / kWarps;
  static_assert(kGroups >= 1 && kGroups * gd::kDvPerWarp * kWarps == gd::kStateDim, "whole groups of four rows");
  static_assert(kWarps >= kMaxTokens, "a warp per column for the gated norms");
  const RecurrenceArgs &p = a.r;
  if (p.release) ignis::pdl::launch_dependents();
  __shared__ __align__(16) __nv_bfloat16 o[kMaxTokens][gd::kStateDim];
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int h = static_cast<int>(blockIdx.x);
  const int seq = static_cast<int>(blockIdx.y);
  const int qk = h / (M::kValueHeads / kQkHeads);
  const auto dqk_base = static_cast<uint32_t>(lane * gd::kQkPerLane);
  const int32_t slot = p.slots[seq];
  if (slot < 0 || slot >= p.slot_count) __trap();
  const float *head = p.states + static_cast<int64_t>(slot) * M::kSlotFloats + static_cast<int64_t>(h) * kStateFloats;
  const auto dv_of = [&](int gi) { return static_cast<uint32_t>((gi * kWarps + warp) * gd::kDvPerWarp); };
  __align__(16) float state[kGroups][gd::kDvPerWarp][gd::kQkPerLane];
#pragma unroll
  for (int gi = 0; gi < kGroups; ++gi) {
#pragma unroll
    for (int r = 0; r < gd::kDvPerWarp; ++r) {
      gd::load_qk_lane(state[gi][r], head + static_cast<int64_t>(dv_of(gi) + r) * gd::kStateDim, dqk_base);
    }
  }
  const int32_t valid = a.valid[seq];
  ignis::pdl::wait();
  const int64_t first = static_cast<int64_t>(seq) * a.columns;
  const bool keys = warp == 0 && h % (M::kValueHeads / kQkHeads) == 0;
  const auto key_at = [&](int64_t row) { return (row * kQkHeads + qk) * gd::kStateDim; };
  gd::RawQkLane key = gd::load_raw_qk_lane(p.k + key_at(first), dqk_base);
  if (keys) ninfer::ops::store_vec(a.key_record + key_at(first) + dqk_base, key.bits);
  gd::normalize_qk_lane<true>(key.value, lane);
  for (int32_t j = 0; j < valid; ++j) {
    const int64_t row = first + j;
    const int64_t unit = row * M::kValueHeads + h;
    const gd::RawGatePair gate = gd::load_source_gate(p.g, p.beta, unit);
    if (warp == 0 && lane == 0) a.gate_record[unit] = gate.bits;
    const __nv_bfloat16 *values = p.v + unit * gd::kStateDim;
#pragma unroll
    for (int gi = 0; gi < kGroups; ++gi) {
      const uint32_t dv = dv_of(gi);
      const gd::RawValueLane value = gd::load_value_lane(values, lane, dv);
      if (lane < gd::kDvPerWarp) a.value_record[unit * gd::kStateDim + dv + lane] = value.bits;
      gd::apply_gdn_transition(state[gi], key.value, value.value, gate.g, gate.beta);
    }
    if (j + 1 < valid) {
      key = gd::load_raw_qk_lane(p.k + key_at(row + 1), dqk_base);
      if (keys) ninfer::ops::store_vec(a.key_record + key_at(row + 1) + dqk_base, key.bits);
      gd::normalize_qk_lane<true>(key.value, lane);
    }
    const __nv_bfloat16 *query = p.q + key_at(row);
#pragma unroll
    for (int gi = 0; gi < kGroups; ++gi) {
      gd::readout_and_store<true>(state[gi], query, o[j], dqk_base, dv_of(gi), lane, p.scale);
    }
  }
  for (int32_t j = valid; j < a.columns; ++j) {
#pragma unroll
    for (int gi = 0; gi < kGroups; ++gi) {
      if (lane < gd::kDvPerWarp) o[j][dv_of(gi) + lane] = __float2bfloat16(0.0f);
    }
  }
  __syncthreads();
  if (warp < a.columns) {
    const int64_t unit = ((first + warp) * M::kValueHeads + h) * kHeadDim;
    gated_norm_unit(o[warp], p.z + unit, p.norm, p.eps, p.out + unit, lane);
  }
}

// ---- the out projection -----------------------------------------------------------------------

struct OutArgs {
  Fp8Rows w;                // [hidden][value width]
  const __nv_bfloat16 *x;   // [tokens][value width], the producer's
  int32_t tokens;
  __nv_bfloat16 *y;         // [tokens][hidden]
  bool release;
};

// The out projection in the paired form, as proj_paired_kernel runs the projections.
template <class M, int TOK>
__global__ void __launch_bounds__(kPairThreads) out_paired_kernel(const __grid_constant__ OutArgs p) {
  namespace fr = ignis::fp8_rows;
  static_assert(M::kHidden % (kPairRows * kPairWarps) == 0, "the paired CTAs are whole");
  if (p.release) ignis::pdl::launch_dependents();
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int first = (static_cast<int>(blockIdx.x) * kPairWarps + static_cast<int>(threadIdx.x >> 5)) * kPairRows;
  constexpr int kBatch = fr::batch_chunks(kPairRows, M::kOutChunks);
  const uint8_t *rows_at[kPairRows];
#pragma unroll
  for (int i = 0; i < kPairRows; ++i) rows_at[i] = p.w.codes + static_cast<size_t>(first + i) * M::kValueWidth;
  // The first batch before the producer wait, the rest after it (the codes are not the producer's).
  uint4 codes[kPairRows][kBatch];
  fr::load_batch(rows_at, M::kValueWidth, lane, 0, codes);
  const bool holds = lane < kPairRows * TOK;
  const int rr = holds ? lane / TOK : 0;
  const int t = lane - rr * TOK;
  const int r = first + rr;
  const float scale = __bfloat162float(p.w.scales[r]);
  fr::hold();
  ignis::pdl::wait();
  float acc[kPairRows][TOK];
  fr::start(acc);
  fr::accumulate<false>(codes, p.x, M::kValueWidth, lane, 0, acc);
#pragma unroll
  for (int j0 = kBatch; j0 < M::kOutChunks; j0 += kBatch) {
    fr::load_batch(rows_at, M::kValueWidth, lane, j0, codes);
    fr::hold();
    fr::accumulate<false>(codes, p.x, M::kValueWidth, lane, j0, acc);
  }
  fr::finish(acc);
  if (!holds) return;
  p.y[static_cast<size_t>(t) * M::kHidden + r] = __float2bfloat16_rn(fr::pick(acc, lane) * scale);
}

// GitHub #881: out_paired_kernel's code on the six-bit form, through its Reader.
template <class Reader, class M, int TOK>
__device__ __forceinline__ void out_paired_body(const OutArgs &p) {
  namespace fr = ignis::fp8_rows;
  static_assert(M::kHidden % (kPairRows * kPairWarps) == 0, "the paired CTAs are whole");
  if (p.release) ignis::pdl::launch_dependents();
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int first = (static_cast<int>(blockIdx.x) * kPairWarps + static_cast<int>(threadIdx.x >> 5)) * kPairRows;
  constexpr int kBatch = fr::batch_chunks(kPairRows, M::kOutChunks);
  const uint8_t *rows_at[kPairRows];
#pragma unroll
  for (int i = 0; i < kPairRows; ++i) rows_at[i] = p.w.codes + static_cast<size_t>(first + i) * Reader::row_bytes(M::kValueWidth);
  // The first batch before the producer wait, the rest after it (the codes are not the producer's).
  typename Reader::Chunk codes[kPairRows][kBatch];
  Reader::load(rows_at, M::kValueWidth, lane, 0, codes);
  const bool holds = lane < kPairRows * TOK;
  const int rr = holds ? lane / TOK : 0;
  const int t = lane - rr * TOK;
  const int r = first + rr;
  const float scale = __bfloat162float(p.w.scales[r]);
  fr::hold();
  ignis::pdl::wait();
  float acc[kPairRows][TOK];
  fr::start(acc);
  Reader::accumulate(codes, p.x, M::kValueWidth, lane, 0, acc);
#pragma unroll
  for (int j0 = kBatch; j0 < M::kOutChunks; j0 += kBatch) {
    Reader::load(rows_at, M::kValueWidth, lane, j0, codes);
    fr::hold();
    Reader::accumulate(codes, p.x, M::kValueWidth, lane, j0, acc);
  }
  fr::finish(acc);
  if (!holds) return;
  p.y[static_cast<size_t>(t) * M::kHidden + r] = __float2bfloat16_rn(fr::pick(acc, lane) * scale);
}

// GitHub #881: the out projection on the six-bit form.
template <class M, int TOK>
__global__ void __launch_bounds__(kPairThreads) out_paired_f6_kernel(const __grid_constant__ OutArgs p) {
  out_paired_body<F6Reader, M, TOK>(p);
}

// The paired kernels of a call of `rows` lanes (1..kMaxLanes).
using ProjKernel = void (*)(ProjArgs);
using OutKernel = void (*)(OutArgs);

// GitHub #881: whether the model M's projections take the six-bit form (its widths at most 4096
// columns, ignis_f6_linear.h): Qwen4-35B-A3B's; the six-bit twins exist at its dimensions only.
template <class M>
constexpr bool kSixBit = M::kHidden <= 4096 && M::kValueWidth <= 4096;

template <class M, int TOK>
ProjKernel proj_paired_of(bool fused, bool f6) {
  if constexpr (kSixBit<M>) {
    if (f6) return fused ? proj_paired_f6_kernel<M, true, TOK> : proj_paired_f6_kernel<M, false, TOK>;
  }
  return fused ? proj_paired_kernel<M, true, TOK> : proj_paired_kernel<M, false, TOK>;
}

// `f6` (GitHub #881): the six-bit form's kernels.
template <class M>
ProjKernel proj_paired(bool fused, int32_t rows, bool f6) {
  switch (rows) {
  case 1: return proj_paired_of<M, 1>(fused, f6);
  case 2: return proj_paired_of<M, 2>(fused, f6);
  case 3: return proj_paired_of<M, 3>(fused, f6);
  case 4: return proj_paired_of<M, 4>(fused, f6);
  case 5: return proj_paired_of<M, 5>(fused, f6);
  case 6: return proj_paired_of<M, 6>(fused, f6);
  case 7: return proj_paired_of<M, 7>(fused, f6);
  default: return proj_paired_of<M, 8>(fused, f6);
  }
}

// A verify call's paired projections (fused) of `rows` tokens, 2..kMaxTokens (verify_chain_admits).
template <class M>
ProjKernel proj_paired_verify(int32_t rows, bool f6) {
  if constexpr (kSixBit<M>) {
    if (rows == 14) return proj_paired_kernel<M, true, 14, true>;
    if (rows == 16) return proj_paired_kernel<M, true, 16, true>;
  }
  if constexpr (kSixBit<M>) {
    if (f6) {
    switch (rows) {
    case 2: return proj_paired_f6_kernel<M, true, 2, true>;
    case 3: return proj_paired_f6_kernel<M, true, 3, true>;
    case 4: return proj_paired_f6_kernel<M, true, 4, true>;
    case 5: return proj_paired_f6_kernel<M, true, 5, true>;
    case 6: return proj_paired_f6_kernel<M, true, 6, true>;
    case 7: return proj_paired_f6_kernel<M, true, 7, true>;
    default: return proj_paired_f6_kernel<M, true, 8, true>;
    }
    }
  }
  switch (rows) {
  case 2: return proj_paired_kernel<M, true, 2, true>;
  case 3: return proj_paired_kernel<M, true, 3, true>;
  case 4: return proj_paired_kernel<M, true, 4, true>;
  case 5: return proj_paired_kernel<M, true, 5, true>;
  case 6: return proj_paired_kernel<M, true, 6, true>;
  case 7: return proj_paired_kernel<M, true, 7, true>;
  default: return proj_paired_kernel<M, true, 8, true>;
  }
}

template <class M>
OutKernel out_paired(int32_t rows, bool f6) {
  if constexpr (kSixBit<M>) {
    if (rows == 14) return out_paired_kernel<M, 14>;
    if (rows == 16) return out_paired_kernel<M, 16>;
  }
  if constexpr (kSixBit<M>) {
    if (f6) {
    switch (rows) {
    case 1: return out_paired_f6_kernel<M, 1>;
    case 2: return out_paired_f6_kernel<M, 2>;
    case 3: return out_paired_f6_kernel<M, 3>;
    case 4: return out_paired_f6_kernel<M, 4>;
    case 5: return out_paired_f6_kernel<M, 5>;
    case 6: return out_paired_f6_kernel<M, 6>;
    case 7: return out_paired_f6_kernel<M, 7>;
    default: return out_paired_f6_kernel<M, 8>;
    }
    }
  }
  switch (rows) {
  case 1: return out_paired_kernel<M, 1>;
  case 2: return out_paired_kernel<M, 2>;
  case 3: return out_paired_kernel<M, 3>;
  case 4: return out_paired_kernel<M, 4>;
  case 5: return out_paired_kernel<M, 5>;
  case 6: return out_paired_kernel<M, 6>;
  case 7: return out_paired_kernel<M, 7>;
  default: return out_paired_kernel<M, 8>;
  }
}

bool fp8_shaped(const Linear &l, int32_t rows, int32_t cols, WeightFormat format) {
  return l.data != nullptr && l.format == format && l.rows == rows && l.cols == cols &&
         (reinterpret_cast<std::uintptr_t>(l.data) & 15U) == 0;
}

bool launched(cudaError_t err, const char *what) {
  if (err == cudaSuccess) err = cudaGetLastError();
  if (err == cudaSuccess) return true;
  fn_set_error(std::string("gdn decode chain: ") + what + ": " + cudaGetErrorString(err));
  return false;
}

// Whether `g` is the model M's and `w` its five FP8 projections (GitHub #881: or all five in the
// six-bit form).
template <class M>
bool model_shaped(const Geometry &g, const GdnWeights &w) {
  const WeightFormat f = w.in_proj_qkv.format;
  return g.hidden == M::kHidden && g.gdn_value_heads == M::kValueHeads &&
         (f == WeightFormat::Fp8RowScale || (f == WeightFormat::F6RowScale && kSixBit<M>)) &&
         fp8_shaped(w.in_proj_qkv, M::kConvChannels, M::kHidden, f) &&
         fp8_shaped(w.in_proj_z, M::kValueWidth, M::kHidden, f) && fp8_shaped(w.in_proj_a, M::kValueHeads, M::kHidden, f) &&
         fp8_shaped(w.in_proj_b, M::kValueHeads, M::kHidden, f) && fp8_shaped(w.out_proj, M::kHidden, M::kValueWidth, f);
}

// run_decode at the model M's dimensions.
template <class M>
int32_t run_decode_dims(const Geometry &g, const State &state, const GdnWeights &w, const Batch &batch, const void *x,
                        void *y, ninfer::DeviceArena &scratch, cudaStream_t stream, const DecodeRoute &route) {
  const int32_t warps = route.recurrence_warps;
  try {
    auto scope = scratch.scope();
    const int32_t rows = batch.rows();
    const auto r = static_cast<std::size_t>(rows);
    // gdn::run's buffers, in its order (fn_gdn_layer_scratch_bytes): qkv the unfused projection
    // then the recurrence's output, or the fused gated norm's; split q | k | v, then the unfused
    // gated norm's output.
    auto *qkv = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(r * M::kConvChannels * 2).data);
    auto *split = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(r * M::kConvChannels * 2).data);
    auto *z = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(r * M::kValueWidth * 2).data);
    auto *a = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(r * M::kValueHeads * 2).data);
    auto *b = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(r * M::kValueHeads * 2).data);
    auto *gf = static_cast<float *>(scratch.alloc_bytes(r * M::kValueHeads * 4).data);
    auto *beta = static_cast<float *>(scratch.alloc_bytes(r * M::kValueHeads * 4).data);
    __nv_bfloat16 *q = split;
    __nv_bfloat16 *k = q + r * kKeyWidth;
    __nv_bfloat16 *v = k + r * kKeyWidth;
    const auto *conv = static_cast<const __nv_bfloat16 *>(w.conv);
    auto *taps = static_cast<__nv_bfloat16 *>(state.conv);
    const auto *a_log = static_cast<const __nv_bfloat16 *>(w.a_log);
    const auto *dt_bias = static_cast<const __nv_bfloat16 *>(w.dt_bias);
    const auto *norm = static_cast<const __nv_bfloat16 *>(w.norm);
    const float scale = 1.0F / std::sqrt(static_cast<float>(kHeadDim));

    ProjArgs pa{};
    pa.w[0] = fp8_rows(w.in_proj_qkv);
    pa.w[1] = fp8_rows(w.in_proj_z);
    pa.w[2] = fp8_rows(w.in_proj_a);
    pa.w[3] = fp8_rows(w.in_proj_b);
    pa.y[0] = qkv;
    pa.y[1] = z;
    pa.y[2] = a;
    pa.y[3] = b;
    pa.x = static_cast<const __nv_bfloat16 *>(x);
    pa.tokens = rows;
    pa.conv = conv;
    pa.taps = taps;
    pa.slots = batch.slots;
    pa.slot_count = state.slots;
    pa.q = q;
    pa.k = k;
    pa.v = v;
    pa.a_log = a_log;
    pa.dt_bias = dt_bias;
    pa.g = gf;
    pa.beta = beta;
    pa.release = route.pdl;
    // The projections launch plainly (gdn_decode.h): they start once everything before them is done.
    const bool f6 = w.in_proj_qkv.format == WeightFormat::F6RowScale;  // GitHub #881
    const cudaError_t proj_err = ignis::pdl::launch(proj_paired<M>(route.fused, rows, f6),
                                                    dim3(M::kProjRows / (kPairRows * kPairWarps)), dim3(kPairThreads),
                                                    0, stream, false, pa);
    if (!launched(proj_err, "the projections")) return -1;
    const __nv_bfloat16 *normed = nullptr;
    if (route.fused) {
      RecurrenceArgs ra{q, k, v, gf, beta, state.recurrent, batch.slots, state.slots, scale, z, norm,
                        g.rms_norm_eps, qkv, route.pdl};
      const dim3 grid(M::kValueHeads, static_cast<unsigned>(rows));
      cudaError_t err = cudaSuccess;
      if (warps == 8) {
        err = ignis::pdl::launch(recurrence_kernel<M, 8>, grid, dim3(8 * 32), 0, stream, route.pdl, ra);
      } else if (warps == 16) {
        err = ignis::pdl::launch(recurrence_kernel<M, 16>, grid, dim3(16 * 32), 0, stream, route.pdl, ra);
      } else {
        err = ignis::pdl::launch(recurrence_kernel<M, 32>, grid, dim3(32 * 32), 0, stream, route.pdl, ra);
      }
      if (!launched(err, "the recurrence")) return -1;
      normed = qkv;
    } else {
      ConvArgs ca{qkv, conv, taps, batch.slots, state.slots, q, k, v, a, b, a_log, dt_bias, gf, beta, route.pdl};
      if (!launched(ignis::pdl::launch(conv_decode_kernel<M>, dim3(M::kConvChannels / kThreads, static_cast<unsigned>(rows)),
                                       dim3(kThreads), 0, stream, route.pdl, ca),
                    "the convolution")) {
        return -1;
      }
      // The vendored snapshot form, as gdn::run calls it (it launches as a programmatic dependent
      // of its own accord).
      const ninfer::Tensor lane_slots(const_cast<int32_t *>(batch.slots), ninfer::DType::I32, {batch.lanes, 1, 1, 1});
      ninfer::Tensor states(state.recurrent, ninfer::DType::FP32, {kHeadDim, kHeadDim, M::kValueHeads, state.slots});
      ninfer::Tensor out(qkv, ninfer::DType::BF16, {kHeadDim, M::kValueHeads, 1, rows});
      ninfer::ops::gated_delta_net_snapshot(
          ninfer::Tensor(q, ninfer::DType::BF16, {kHeadDim, kQkHeads, 1, rows}),
          ninfer::Tensor(k, ninfer::DType::BF16, {kHeadDim, kQkHeads, 1, rows}),
          ninfer::Tensor(v, ninfer::DType::BF16, {kHeadDim, M::kValueHeads, 1, rows}),
          ninfer::Tensor(gf, ninfer::DType::FP32, {M::kValueHeads, 1, rows, 1}),
          ninfer::Tensor(beta, ninfer::DType::FP32, {M::kValueHeads, 1, rows, 1}), scale, /*normalize_qk=*/true, states,
          ninfer::Tensor{}, lane_slots, lane_slots, out, stream);
      const int32_t units = rows * M::kValueHeads;
      if (!launched(ignis::pdl::launch(gated_norm_decode_kernel, dim3((units * 32 + kThreads - 1) / kThreads),
                                       dim3(kThreads), 0, stream, route.pdl, static_cast<const __nv_bfloat16 *>(qkv),
                                       static_cast<const __nv_bfloat16 *>(z), norm, g.rms_norm_eps, split, units,
                                       route.pdl),
                    "the gated norm")) {
        return -1;
      }
      normed = split;
    }
    // The out projection releases nothing (gdn_decode.h): what follows starts once it is done.
    OutArgs oa{fp8_rows(w.out_proj), normed, rows, static_cast<__nv_bfloat16 *>(y), false};
    const cudaError_t out_err = ignis::pdl::launch(out_paired<M>(rows, f6), dim3(M::kHidden / (kPairRows * kPairWarps)),
                                                   dim3(kPairThreads), 0, stream, route.pdl, oa);
    if (!launched(out_err, "the out projection")) return -1;
    return 0;
  } catch (const std::exception &e) {
    fn_set_error(std::string("gdn decode chain: ") + e.what());
    return -1;
  }
}

// run_verify at the model M's dimensions.
template <class M>
int32_t run_verify_dims(const Geometry &g, const State &state, const GdnWeights &w, const Batch &batch, const void *x,
                        void *y, ninfer::DeviceArena &scratch, cudaStream_t stream, int32_t ordinal,
                        const DecodeRoute &route) {
  const int32_t warps = route.recurrence_warps;
  try {
    auto scope = scratch.scope();
    const int32_t rows = batch.rows();
    const auto r = static_cast<std::size_t>(rows);
    // run_decode's buffers.
    auto *qkv = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(r * M::kConvChannels * 2).data);
    auto *split = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(r * M::kConvChannels * 2).data);
    auto *z = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(r * M::kValueWidth * 2).data);
    auto *a = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(r * M::kValueHeads * 2).data);
    auto *b = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(r * M::kValueHeads * 2).data);
    auto *gf = static_cast<float *>(scratch.alloc_bytes(r * M::kValueHeads * 4).data);
    auto *beta = static_cast<float *>(scratch.alloc_bytes(r * M::kValueHeads * 4).data);
    __nv_bfloat16 *q = split;
    __nv_bfloat16 *k = q + r * kKeyWidth;
    __nv_bfloat16 *v = k + r * kKeyWidth;
    const VerifyRecords &record = *batch.verify;
    const auto layer_at = [&](void *plane) {
      return static_cast<unsigned char *>(plane) + static_cast<std::size_t>(ordinal) * record.gdn_layer_bytes;
    };

    ProjArgs pa{};
    pa.w[0] = fp8_rows(w.in_proj_qkv);
    pa.w[1] = fp8_rows(w.in_proj_z);
    pa.w[2] = fp8_rows(w.in_proj_a);
    pa.w[3] = fp8_rows(w.in_proj_b);
    pa.y[0] = qkv;
    pa.y[1] = z;
    pa.y[2] = a;
    pa.y[3] = b;
    pa.x = static_cast<const __nv_bfloat16 *>(x);
    pa.tokens = rows;
    pa.conv = static_cast<const __nv_bfloat16 *>(w.conv);
    pa.taps = static_cast<__nv_bfloat16 *>(state.conv);
    pa.slots = batch.slots;
    pa.slot_count = state.slots;
    pa.q = q;
    pa.k = k;
    pa.v = v;
    pa.a_log = static_cast<const __nv_bfloat16 *>(w.a_log);
    pa.dt_bias = static_cast<const __nv_bfloat16 *>(w.dt_bias);
    pa.g = gf;
    pa.beta = beta;
    pa.release = route.pdl;
    pa.columns = batch.tokens;
    pa.conv_record = reinterpret_cast<__nv_bfloat16 *>(layer_at(record.gdn_conv));
    // Plainly, as run_decode's (gdn_decode.h).
    const bool f6 = w.in_proj_qkv.format == WeightFormat::F6RowScale;  // GitHub #881
    const cudaError_t proj_err = ignis::pdl::launch(proj_paired_verify<M>(rows, f6),
                                                    dim3(M::kProjRows / (kPairRows * kPairWarps)), dim3(kPairThreads),
                                                    0, stream, false, pa);
    if (!launched(proj_err, "the verify projections")) return -1;

    const float scale = 1.0F / std::sqrt(static_cast<float>(kHeadDim));
    RecordArgs ra{RecurrenceArgs{q, k, v, gf, beta, state.recurrent, batch.slots, state.slots, scale, z,
                                 static_cast<const __nv_bfloat16 *>(w.norm), g.rms_norm_eps, qkv, route.pdl},
                  batch.tokens,
                  record.valid_columns,
                  reinterpret_cast<__nv_bfloat16 *>(layer_at(record.gdn_key)),
                  reinterpret_cast<__nv_bfloat16 *>(layer_at(record.gdn_value)),
                  reinterpret_cast<uint2 *>(layer_at(record.gdn_gate))};
    const dim3 grid(M::kValueHeads, static_cast<unsigned>(batch.lanes));
    cudaError_t err = cudaSuccess;
    if (warps == 8) {
      err = ignis::pdl::launch(record_kernel<M, 8>, grid, dim3(8 * 32), 0, stream, route.pdl, ra);
    } else if (warps == 16) {
      err = ignis::pdl::launch(record_kernel<M, 16>, grid, dim3(16 * 32), 0, stream, route.pdl, ra);
    } else {
      err = ignis::pdl::launch(record_kernel<M, 32>, grid, dim3(32 * 32), 0, stream, route.pdl, ra);
    }
    if (!launched(err, "the verify recurrence")) return -1;

    OutArgs oa{fp8_rows(w.out_proj), qkv, rows, static_cast<__nv_bfloat16 *>(y), false};  // releases nothing
    const cudaError_t out_err = ignis::pdl::launch(out_paired<M>(rows, f6), dim3(M::kHidden / (kPairRows * kPairWarps)),
                                                   dim3(kPairThreads), 0, stream, route.pdl, oa);
    if (!launched(out_err, "the verify out projection")) return -1;
    return 0;
  } catch (const std::exception &e) {
    fn_set_error(std::string("gdn verify chain: ") + e.what());
    return -1;
  }
}

}  // namespace

bool decode_chain_admits(const Geometry &g, const GdnWeights &w, const Batch &batch) {
  return check_geometry(g) == nullptr && (model_shaped<FlashNextDims>(g, w) || model_shaped<Qwen4Dims>(g, w)) &&
         batch.verify == nullptr && batch.tokens == 1 && batch.lanes >= 1 && batch.lanes <= kMaxLanes &&
         batch.slots != nullptr && w.conv != nullptr && w.a_log != nullptr && w.dt_bias != nullptr &&
         w.norm != nullptr;
}

int32_t run_decode(const Geometry &g, const State &state, const GdnWeights &w, const Batch &batch, const void *x,
                   void *y, ninfer::DeviceArena &scratch, cudaStream_t stream, const DecodeRoute &route) {
  if (!decode_chain_admits(g, w, batch)) {
    fn_set_error("gdn decode chain: a call of 1.." + std::to_string(kMaxLanes) +
                 " lanes of one token, no verify records, " + kFlashNextHeads.model + "'s or " + kQwen4Heads.model +
                 "'s hidden and value heads and FP8 (or six-bit) projections only");
    return -1;
  }
  if (x == nullptr || y == nullptr || state.conv == nullptr || state.recurrent == nullptr || state.slots <= 0) {
    fn_set_error("gdn decode chain: null activations or state");
    return -1;
  }
  // The GEMVs read x in 16-byte vectors (gdn::run's own route refuses it in the grouped GEMV).
  if ((reinterpret_cast<std::uintptr_t>(x) & 15U) != 0) {
    fn_set_error("gdn decode chain: x must be 16-byte aligned");
    return -1;
  }
  const int32_t warps = route.recurrence_warps;
  if (route.fused && warps != 8 && warps != 16 && warps != 32) {
    fn_set_error("gdn decode chain: the recurrence takes 8, 16 or 32 warps (got " + std::to_string(warps) + ")");
    return -1;
  }
  return g.hidden == FlashNextDims::kHidden
             ? run_decode_dims<FlashNextDims>(g, state, w, batch, x, y, scratch, stream, route)
             : run_decode_dims<Qwen4Dims>(g, state, w, batch, x, y, scratch, stream, route);
}

bool verify_chain_admits(const Geometry &g, const GdnWeights &w, const Batch &batch) {
  const VerifyRecords *record = batch.verify;
  return check_geometry(g) == nullptr && (model_shaped<FlashNextDims>(g, w) || model_shaped<Qwen4Dims>(g, w)) &&
         record != nullptr && record->valid_columns != nullptr && record->gdn_key != nullptr &&
         record->gdn_value != nullptr && record->gdn_gate != nullptr && record->gdn_conv != nullptr &&
         batch.tokens >= kMinRecordColumns && batch.lanes >= 1 && batch.lanes <= kMaxLanes &&
         (batch.rows() <= kMaxTokens || (wide_rows(batch.rows()) && batch.tokens <= kMaxTokens && model_shaped<Qwen4Dims>(g, w) &&
                                         w.in_proj_qkv.format == WeightFormat::Fp8RowScale)) &&
         batch.rows() <= record->rows && batch.slots != nullptr && w.conv != nullptr &&
         w.a_log != nullptr && w.dt_bias != nullptr && w.norm != nullptr;
}

int32_t run_verify(const Geometry &g, const State &state, const GdnWeights &w, const Batch &batch, const void *x,
                   void *y, ninfer::DeviceArena &scratch, cudaStream_t stream, int32_t ordinal,
                   const DecodeRoute &route) {
  if (!verify_chain_admits(g, w, batch)) {
    fn_set_error("gdn verify chain: a verify call of 1.." + std::to_string(kMaxLanes) + " lanes of " +
                 std::to_string(kMinRecordColumns) + " or more columns in at most " + std::to_string(kMaxTokens) +
                 " rows with its records, " + kFlashNextHeads.model + "'s or " + kQwen4Heads.model +
                 "'s hidden and value heads and FP8 (or six-bit) projections only");
    return -1;
  }
  if (x == nullptr || y == nullptr || state.conv == nullptr || state.recurrent == nullptr || state.slots <= 0 ||
      ordinal < 0) {
    fn_set_error("gdn verify chain: null activations or state, or no layer");
    return -1;
  }
  // The GEMVs read x in 16-byte vectors (gdn::run's own route refuses it in the grouped GEMV).
  if ((reinterpret_cast<std::uintptr_t>(x) & 15U) != 0) {
    fn_set_error("gdn verify chain: x must be 16-byte aligned");
    return -1;
  }
  const int32_t warps = route.recurrence_warps;
  if (!route.fused || (warps != 8 && warps != 16 && warps != 32)) {
    fn_set_error("gdn verify chain: the fused route, its recurrence at 8, 16 or 32 warps (got " +
                 std::to_string(warps) + ")");
    return -1;
  }
  return g.hidden == FlashNextDims::kHidden
             ? run_verify_dims<FlashNextDims>(g, state, w, batch, x, y, scratch, stream, ordinal, route)
             : run_verify_dims<Qwen4Dims>(g, state, w, batch, x, y, scratch, stream, ordinal, route);
}

}  // namespace ignis::flash_next::gdn
