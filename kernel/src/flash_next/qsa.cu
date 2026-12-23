// ignis kernel leaf -- the Flash-Next QSA attention sublayer (spec flash-next/04, GitHub #302,
// slice S2): OURS (ADR 0043), no port claim. See qsa.h for the oracle and the call's order. This
// file: the norms + rope, the K/V append in both formats, the gate, and fn_qsa_attention; the
// dense attention kernel is qsa_dense.cu. Since GitHub #306's fusion (step 6, fusion.h's Qsa) a
// call of up to 8 rows takes q, k and v in one grouped GEMV launch and a split sparse call's
// combine takes the gate. The append stays a launch of its own: under hq-e8-2b it must follow the
// listed-row decode (it rewrites the residual-window slot of position - kGqaHqRecentKeys, which
// that decode may read: #258), and under BF16 precede the attention (which reads its page).
//
// The hq-e8-2b append encodes each row with the vendored codec device functions (hq_codec.cuh:
// the engine sign diagonal, hq_encode_row_warp with the (kv head, position, role) dither seed)
// and keeps the residual window exactly as the vendored fill does (gqa_attention_prefill_hq.cuh):
// sink keys, and the keys within kGqaHqRecentKeys of the lane's frontier after the call, stored in
// the rotated frame with their ring bits -- a chunk wider than the ring writes only its last
// kGqaHqRecentKeys keys there, so no two rows of a call race for one ring slot.

#include "qsa.h"

#include "../pdl_launch.cuh"

#include "attention_readout.h"
#include "attention_tap.h"
#include "fusion.h"
#include "heads.h"
#include "rope.cuh"

#include "ignis_fp8_linear.h"
#include "ignis_seq_internal.h"

#include "ninfer/ops/gqa_attention.h"
#include "ops/kernel/hq_codec.cuh"
#include "../image/fp8_quant.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <exception>
#include <string>
#include <type_traits>

namespace ignis::flash_next {

namespace qsa {

namespace {

__device__ __forceinline__ float round_bf16(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

__device__ __forceinline__ float warp_sum(float v) {
  for (int offset = 16; offset > 0; offset /= 2) v += __shfl_xor_sync(0xffffffffU, v, offset);
  return v;
}

__device__ __forceinline__ int32_t row_position(const int32_t *positions, int32_t tokens, int32_t row) {
  return positions[row / tokens] + row % tokens;
}

struct PrepareArgs {
  indexer::Rope rope;
  int32_t unused0 = 0;  // padding, written: every byte of a captured node is the call's (spec #954)
  const __nv_bfloat16 *q_norm;
  const __nv_bfloat16 *k_norm;
  const int32_t *positions;
  // GitHub #557: the batch's rotation source, at most one (flash_next_internal.h's Batch).
  const int32_t *rope_positions;
  const int32_t *rope_deltas;
  int32_t rows;
  int32_t tokens;
  float eps;
  int32_t unused1 = 0;  // padding, written: every byte of a captured node is the call's (spec #954)
  const __nv_bfloat16 *qg;
  __nv_bfloat16 *q;
  __nv_bfloat16 *k;
};
static_assert(sizeof(PrepareArgs) == sizeof(indexer::Rope) + 4 * sizeof(int32_t) + 8 * sizeof(void *) + sizeof(float),
              "no padding in a launch argument (its floats rule out the unique-representation check): every byte of a captured node is the call's");

// The position rope pair `pair` of row `row` rotates at: its axis's (pair % 3) under a span's three
// axes, its position plus its lane's delta, or (every text call) its position.
__device__ __forceinline__ int32_t rotation_position(const PrepareArgs &a, int32_t row, int pair) {
  if (a.rope_positions != nullptr) return a.rope_positions[static_cast<int64_t>(pair % 3) * a.rows + row];
  const int32_t position = row_position(a.positions, a.tokens, row);
  return a.rope_deltas != nullptr ? position + a.rope_deltas[row / a.tokens] : position;
}

// One warp per (row, head) of the query heads and the 2 key heads; lane l holds elements
// l + 32 s, so rope pair (i, i + 32) is lane i's x[0], x[1].
template <int32_t kQHeads>
__global__ void __launch_bounds__((kQHeads + kKvHeads) * 32) prepare_kernel(PrepareArgs a) {
  pdl::wait();
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const bool is_q = warp < kQHeads;
  const int head = is_q ? warp : warp - kQHeads;
  const __nv_bfloat16 *src = is_q ? a.qg + (static_cast<int64_t>(row) * kQHeads + head) * 2 * kHeadDim
                                  : a.k + (static_cast<int64_t>(row) * kKvHeads + head) * kHeadDim;
  const __nv_bfloat16 *w = is_q ? a.q_norm : a.k_norm;
  float x[8];
  float ss = 0.0F;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    x[s] = __bfloat162float(src[s * 32 + lane]);
    ss = fmaf(x[s], x[s], ss);
  }
  const float r = 1.0F / sqrtf(warp_sum(ss) / static_cast<float>(kHeadDim) + a.eps);
#pragma unroll
  for (int s = 0; s < 8; ++s) x[s] = round_bf16((x[s] * r) * (1.0F + __bfloat162float(w[s * 32 + lane])));
  indexer::rope_pair(x[0], x[1], a.rope, rotation_position(a, row, lane), lane);
  __nv_bfloat16 *dst = is_q ? a.q + (static_cast<int64_t>(row) * kQHeads + head) * kHeadDim
                            : a.k + (static_cast<int64_t>(row) * kKvHeads + head) * kHeadDim;
#pragma unroll
  for (int s = 0; s < 8; ++s) dst[s * 32 + lane] = __float2bfloat16_rn(x[s]);
}

struct AppendArgs {
  Kv kv;
  const int32_t *slots;
  const int32_t *positions;
  int32_t tokens;
  int32_t rows;
  const __nv_bfloat16 *k;
  const __nv_bfloat16 *v;
};
static_assert(std::has_unique_object_representations_v<AppendArgs>,
              "no padding in a launch argument: every byte of a captured node is the call's");

// The physical page of `position` in the lane's block-table row; a slot outside the table or an
// unmapped page traps rather than write another sequence's page or residual window.
__device__ __forceinline__ int32_t page_of(const Kv &kv, int32_t slot, int32_t position) {
  const int32_t logical = position >> 6;
  if (slot < 0 || slot >= kv.slots || position < 0 || logical >= kv.logical_pages) __trap();
  const int32_t page = kv.block_tables[static_cast<int64_t>(slot) * kv.logical_pages + logical];
  if (page < 0) __trap();
  return page;
}

// BF16: one thread per 16-byte chunk of every (row, role, head).
__global__ void append_bf16_kernel(AppendArgs a) {
  constexpr int kChunks = kHeadDim / 8;
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<int64_t>(a.rows) * 2 * kKvHeads * kChunks) return;
  const int chunk = static_cast<int>(i % kChunks);
  const int head = static_cast<int>((i / kChunks) % kKvHeads);
  const bool role_v = (i / (kChunks * kKvHeads)) % 2 != 0;
  const int32_t row = static_cast<int32_t>(i / (kChunks * kKvHeads * 2));
  const int32_t lane = row / a.tokens;
  const int32_t position = a.positions[lane] + row % a.tokens;
  const int32_t page = page_of(a.kv, a.slots[lane], position);
  auto *plane = static_cast<__nv_bfloat16 *>(role_v ? a.kv.v : a.kv.k);
  const int64_t dst = ((static_cast<int64_t>(page) * kKvHeads + head) * 64 + (position & 63)) * kHeadDim + chunk * 8;
  const int64_t src = (static_cast<int64_t>(row) * kKvHeads + head) * kHeadDim + chunk * 8;
  *reinterpret_cast<uint4 *>(plane + dst) = *reinterpret_cast<const uint4 *>((role_v ? a.v : a.k) + src);
}

constexpr int kHqWarps = 8;

// The vendored residual-row addressing at Flash-Next's KV head count.
struct HqGeometry {
  static constexpr int KVHeads = kKvHeads;
};

// hq-e8-2b: one warp per (row, head, role).
__global__ void __launch_bounds__(kHqWarps * 32) append_hq_kernel(AppendArgs a) {
  using namespace ninfer::ops;
  __shared__ float u_scaled[kHqWarps][kHqSmemFloatsPerRow];
  __shared__ std::uint32_t syms[kHqWarps][kHqSmemSymbolsPerRow];
  __shared__ std::int8_t signs[kHqHeadDim];
  hq_engine_signs_fill(signs);
  __syncthreads();
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int64_t unit = static_cast<int64_t>(blockIdx.x) * kHqWarps + warp;
  if (unit >= static_cast<int64_t>(a.rows) * kKvHeads * 2) return;
  const bool role_v = unit % 2 != 0;
  const int head = static_cast<int>((unit / 2) % kKvHeads);
  const int32_t row = static_cast<int32_t>(unit / (2 * kKvHeads));
  const int32_t seq = row / a.tokens;
  const int32_t slot = a.slots[seq];
  const int32_t position = a.positions[seq] + row % a.tokens;
  const int32_t frontier = a.positions[seq] + a.tokens;
  const int64_t row_at = (static_cast<int64_t>(page_of(a.kv, slot, position)) * kKvHeads + head) * 64 + (position & 63);
  const __nv_bfloat16 *src = (role_v ? a.v : a.k) + (static_cast<int64_t>(row) * kKvHeads + head) * kHeadDim;
  hq_encode_row_warp(src, signs, 0, u_scaled[warp], syms[warp],
                     static_cast<std::uint8_t *>(role_v ? a.kv.v : a.kv.k) + row_at * kHqRowBudgetBytes,
                     static_cast<std::uint8_t *>(role_v ? a.kv.v_meta : a.kv.k_meta) + row_at * kHqMetaBytes,
                     hq_dither_row_seed(head, position, role_v));
  if (a.kv.residual_k != nullptr && (position < static_cast<int32_t>(kGqaHqSinkKeys) ||
                                     position + static_cast<int32_t>(kGqaHqRecentKeys) >= frontier)) {
    hq_store_rotated_row_warp(
        src, signs, hq_residual_row<HqGeometry>(role_v ? a.kv.residual_v : a.kv.residual_k, slot, head, position));
    if (lane == 0 && !role_v && head == 0) {
      hq_ring_mark_valid(a.kv.ring + static_cast<int64_t>(slot) * (kGqaHqRecentKeys / 32), position);
    }
  }
}

// out *= bf16(sigmoid(gate)), rounded once more: torch's attn_output * torch.sigmoid(gate) in
// BF16, for the 8 elements of `out` from `element` (a multiple of 8), returned.
__device__ __forceinline__ uint4 gated_chunk(const __nv_bfloat16 *__restrict__ qg, const __nv_bfloat16 *__restrict__ out,
                                             int64_t element) {
  const int64_t row_head = element / kHeadDim;
  const int64_t d = element % kHeadDim;
  const uint4 gv = *reinterpret_cast<const uint4 *>(qg + row_head * 2 * kHeadDim + kHeadDim + d);
  uint4 ov = *reinterpret_cast<const uint4 *>(out + element);
  const auto *gh = reinterpret_cast<const __nv_bfloat16 *>(&gv);
  auto *oh = reinterpret_cast<__nv_bfloat16 *>(&ov);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float s = round_bf16(1.0F / (1.0F + expf(-__bfloat162float(gh[j]))));
    oh[j] = __float2bfloat16_rn(__bfloat162float(oh[j]) * s);
  }
  return ov;
}

// The gate, one thread per 8 elements, in place.
__global__ void gate_kernel(const __nv_bfloat16 *__restrict__ qg, __nv_bfloat16 *__restrict__ out, int64_t chunks) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= chunks) return;
  *reinterpret_cast<uint4 *>(out + i * 8) = gated_chunk(qg, out, i * 8);
}

// GitHub #960 (spec #954): the gate of a row on one CTA of kGateThreads, each thread its kChunks chunks
// of 8 (thread t chunks t, t + kGateThreads, ...) as gate_kernel computes them, then the o projection's
// FP8 activations of the row's BF16 values: their amax (fmaxf of |v| from 0, then across the warps: a
// max, any order) and image/fp8_quant.cuh's steps, ignis_image_quantize_tokens' codes and scale byte
// for byte. The values are written back to `out` only with `keep` (the tests): the o projection reads
// the codes alone.
constexpr int kGateThreads = 256;
template <int kChunks>
__global__ void __launch_bounds__(kGateThreads) gate_codes_kernel(const __nv_bfloat16 *__restrict__ qg,
                                                                  __nv_bfloat16 *__restrict__ out, bool keep,
                                                                  uint8_t *__restrict__ codes,
                                                                  float *__restrict__ scales) {
  constexpr int kWidth = kChunks * kGateThreads * 8;
  __shared__ float partial[kGateThreads / 32];
  const int64_t row = blockIdx.x;
  uint4 values[kChunks];
  float amax = 0.0F;
#pragma unroll
  for (int k = 0; k < kChunks; ++k) {
    const int64_t element = row * kWidth + (static_cast<int64_t>(k) * kGateThreads + threadIdx.x) * 8;
    values[k] = gated_chunk(qg, out, element);
    const auto *h = reinterpret_cast<const __nv_bfloat162 *>(&values[k]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(h[j]);
      amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
  for (int offset = 16; offset > 0; offset /= 2) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, offset));
  if ((threadIdx.x & 31) == 0) partial[threadIdx.x >> 5] = amax;
  __syncthreads();
  amax = 0.0F;
#pragma unroll
  for (int w = 0; w < kGateThreads / 32; ++w) amax = fmaxf(amax, partial[w]);
  const float inverse = ignis_image::e4m3_token_inverse(amax);
  if (threadIdx.x == 0) scales[row] = ignis_image::e4m3_token_scale(amax);
#pragma unroll
  for (int k = 0; k < kChunks; ++k) {
    const int64_t element = row * kWidth + (static_cast<int64_t>(k) * kGateThreads + threadIdx.x) * 8;
    const auto *h = reinterpret_cast<const __nv_bfloat162 *>(&values[k]);
    uint32_t packed[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float2 lo = __bfloat1622float2(h[2 * j]), hi = __bfloat1622float2(h[2 * j + 1]);
      packed[j] = static_cast<uint32_t>(ignis_image::e4m3x2_quantize(lo.x, lo.y, inverse)) |
                  (static_cast<uint32_t>(ignis_image::e4m3x2_quantize(hi.x, hi.y, inverse)) << 16);
    }
    *reinterpret_cast<uint2 *>(codes + element) = make_uint2(packed[0], packed[1]);
    if (keep) *reinterpret_cast<uint4 *>(out + element) = values[k];
  }
}

Status launched(const char *what) { return cudaPeekAtLastError() == cudaSuccess ? nullptr : what; }

constexpr std::size_t aligned(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

// The call's activations, in allocation order: qg, k, v, q, out.
std::size_t activation_bytes(int32_t q_heads, int32_t rows) {
  const auto r = static_cast<std::size_t>(rows) * sizeof(__nv_bfloat16);
  return aligned(r * q_proj_width(q_heads)) + 2 * aligned(r * kKvWidth) + 2 * aligned(r * out_width(q_heads));
}

bool shaped(const Linear &l, int32_t rows, int32_t cols) {
  return l.data != nullptr && l.rows == rows && l.cols == cols;
}

}  // namespace

Status check_geometry(const Geometry &g) {
  const bool q_heads = g.q_heads == kFlashNextHeads.q_heads || g.q_heads == kQwen4Heads.q_heads;
  if (!q_heads || g.kv_heads != kKvHeads || g.head_dim != kHeadDim || g.rotary_dim != kRotaryDim) {
    return "qsa: the attention is written for 24 or 16 query heads, 2 KV heads of 256, rotary 64";
  }
  if (g.hidden <= 0 || g.hidden % 64 != 0) return "qsa: hidden must be a positive multiple of 64";
  return nullptr;
}

Status prepare(const Geometry &g, const indexer::Rope &rope, const void *q_norm, const void *k_norm,
               const Batch &batch, const __nv_bfloat16 *qg, __nv_bfloat16 *q, __nv_bfloat16 *k,
               cudaStream_t stream, bool dependent) {
  if (batch.rows() <= 0 || batch.positions == nullptr) return "qsa prepare: an empty batch or no positions";
  if (batch.rope_positions != nullptr && batch.rope_deltas != nullptr) {
    return "qsa prepare: a batch rotates at a span's three axes or at a rope delta, not both";
  }
  PrepareArgs a{rope, 0, static_cast<const __nv_bfloat16 *>(q_norm), static_cast<const __nv_bfloat16 *>(k_norm),
                batch.positions, batch.rope_positions, batch.rope_deltas, batch.rows(), batch.tokens,
                g.rms_norm_eps, 0, qg, q, k};
  const int32_t threads = (g.q_heads + kKvHeads) * 32;
  cudaError_t launch = cudaSuccess;
  if (g.q_heads == kFlashNextHeads.q_heads) {
    launch = pdl::launch(prepare_kernel<kFlashNextHeads.q_heads>, dim3(batch.rows()), dim3(threads), 0, stream, dependent, a);
  } else if (g.q_heads == kQwen4Heads.q_heads) {
    launch = pdl::launch(prepare_kernel<kQwen4Heads.q_heads>, dim3(batch.rows()), dim3(threads), 0, stream, dependent, a);
  } else {
    return "qsa prepare: written for 24 or 16 query heads";
  }
  return launch == cudaSuccess ? nullptr : "qsa prepare: launch failed";
}

namespace {

// GitHub #837: prepare's key heads alone -- the same kernel instantiated with no query heads, so
// each key head's warp runs prepare's code on the same inputs.
Status prepare_keys(const indexer::Rope &rope, const void *k_norm, const Batch &batch, float eps, __nv_bfloat16 *k,
                    cudaStream_t stream) {
  if (batch.rows() <= 0 || batch.positions == nullptr) return "qsa prepare: an empty batch or no positions";
  if (batch.rope_positions != nullptr && batch.rope_deltas != nullptr) {
    return "qsa prepare: a batch rotates at a span's three axes or at a rope delta, not both";
  }
  PrepareArgs a{rope, 0, nullptr, static_cast<const __nv_bfloat16 *>(k_norm), batch.positions, batch.rope_positions,
                batch.rope_deltas, batch.rows(), batch.tokens, eps, 0, nullptr, nullptr, k};
  prepare_kernel<0><<<batch.rows(), kKvHeads * 32, 0, stream>>>(a);
  return launched("qsa prepare (keys): launch failed");
}

}  // namespace

Status append(const Geometry &g, const Kv &kv, const Batch &batch, const __nv_bfloat16 *k,
              const __nv_bfloat16 *v, cudaStream_t stream) {
  (void)g;
  if (batch.rows() <= 0 || batch.slots == nullptr || batch.positions == nullptr) {
    return "qsa append: an empty batch, or no slots or positions";
  }
  if (kv.block_tables == nullptr || kv.logical_pages <= 0 || kv.slots <= 0 || kv.k == nullptr ||
      kv.v == nullptr) {
    return "qsa append: no pages";
  }
  AppendArgs a{kv, batch.slots, batch.positions, batch.tokens, batch.rows(), k, v};
  if (kv.kv_format == IGNIS_KV_FORMAT_BF16) {
    const int64_t threads = static_cast<int64_t>(batch.rows()) * 2 * kKvHeads * (kHeadDim / 8);
    append_bf16_kernel<<<static_cast<unsigned>((threads + 255) / 256), 256, 0, stream>>>(a);
    return launched("qsa append (bf16): launch failed");
  }
  if (kv.kv_format == IGNIS_KV_FORMAT_HQ_E8_2B) {
    if (kv.k_meta == nullptr || kv.v_meta == nullptr) return "qsa append (hq-e8-2b): no metadata planes";
    if ((kv.residual_k == nullptr) != (kv.ring == nullptr) || (kv.residual_k == nullptr) != (kv.residual_v == nullptr)) {
      return "qsa append (hq-e8-2b): the residual window needs both side planes and the ring";
    }
    const int64_t units = static_cast<int64_t>(batch.rows()) * kKvHeads * 2;
    append_hq_kernel<<<static_cast<unsigned>((units + kHqWarps - 1) / kHqWarps), kHqWarps * 32, 0, stream>>>(a);
    return launched("qsa append (hq-e8-2b): launch failed");
  }
  return "qsa append: unknown KV format";
}

Status gate(const Geometry &g, const Batch &batch, const __nv_bfloat16 *qg, __nv_bfloat16 *out, cudaStream_t stream,
            const Fp8Activations *codes, bool keep) {
  const int64_t chunks = static_cast<int64_t>(batch.rows()) * out_width(g.q_heads) / 8;
  if (chunks <= 0) return "qsa gate: an empty batch";
  if (codes == nullptr) {
    gate_kernel<<<static_cast<unsigned>((chunks + 255) / 256), 256, 0, stream>>>(qg, out, chunks);
    return launched("qsa gate: launch failed");
  }
  // GitHub #960: a row a CTA, at the widths of both models' query heads.
  if (codes->codes == nullptr || codes->scales == nullptr || codes->cols != out_width(g.q_heads)) {
    return "qsa gate: the FP8 activations' codes, scales or width are refused";
  }
  const auto rows = static_cast<unsigned>(batch.rows());
  if (g.q_heads == kQwen4Heads.q_heads) {
    gate_codes_kernel<out_width(kQwen4Heads.q_heads) / (8 * kGateThreads)>
        <<<rows, kGateThreads, 0, stream>>>(qg, out, keep, codes->codes, codes->scales);
  } else if (g.q_heads == kFlashNextHeads.q_heads) {
    gate_codes_kernel<out_width(kFlashNextHeads.q_heads) / (8 * kGateThreads)>
        <<<rows, kGateThreads, 0, stream>>>(qg, out, keep, codes->codes, codes->scales);
  } else {
    return "qsa gate: FP8 activations at a query width neither model has";
  }
  return launched("qsa gate: launch failed");
}

int32_t run(const Geometry &g, const Kv &kv, const indexer::Rope &rope, const QsaWeights &w, const Batch &batch,
            const void *x, const Selection &selection, void *y, ninfer::DeviceArena &scratch, cudaStream_t stream,
            const Fp8Activations *x_codes, int32_t attn_ordinal) {
  auto fail = [](const std::string &what) {
    fn_set_error("fn_qsa_attention: " + what);
    return -1;
  };
  if (const Status st = check_geometry(g)) return fail(st);
  if (const sparse::Status st = sparse::check_geometry(g)) return fail(st);
  const int32_t q_width = q_proj_width(g.q_heads), o_width = out_width(g.q_heads);
  const int32_t rows = batch.rows();
  if (rows <= 0 || x == nullptr || y == nullptr) return fail("an empty batch or null activations");
  if (!shaped(w.q_proj, q_width, g.hidden) || !shaped(w.k_proj, kKvWidth, g.hidden) ||
      !shaped(w.v_proj, kKvWidth, g.hidden) || !shaped(w.o_proj, g.hidden, o_width) || w.q_norm == nullptr ||
      w.k_norm == nullptr) {
    return fail("a weight is missing or has the wrong shape");
  }
  if (selection.dense && (batch.lanes != 1 || batch.max_visible > g.dense_threshold())) {
    return fail("a dense call is one lane of at most dense_threshold() visible tokens");
  }
  if (batch.tokens == 1 && batch.lanes > kMaxDecodeLanes) {
    return fail("a decode call is at most " + std::to_string(kMaxDecodeLanes) + " lanes");
  }
  if (batch.verify != nullptr && rows > batch.verify->rows) {
    return fail("a verify call of " + std::to_string(rows) + " rows overruns its records' " +
                std::to_string(batch.verify->rows));
  }
  const bool hq = kv.kv_format == IGNIS_KV_FORMAT_HQ_E8_2B;
  // GitHub #838: a Qwen4-35B-A3B verify call past 8 rows runs its projections in launches of 8, or
  // (GitHub #983) in the one launch of takes_verify_launch, and splits its attention as one-row calls
  // (sparse::attend reads the same), every row its one-row call's bits on the same projections.
  const int32_t launch = verify_launch_rows(g, batch);

  try {
    auto scope = scratch.scope();
    const auto r = static_cast<std::size_t>(rows) * sizeof(__nv_bfloat16);
    auto *qg = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(r * q_width).data);
    auto *k = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(r * kKvWidth).data);
    auto *v = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(r * kKvWidth).data);
    auto *q = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(r * o_width).data);
    auto *out = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(r * o_width).data);
    // GitHub #306, step 6: the three projections of x in one grouped GEMV launch when all three are
    // FP8 (GitHub #881: or all three six-bit) and the call (or each of its launches) is a GEMV's
    // width; a split call's combine takes the output gate.
    const bool fusion = fused(Fusion::Qsa);
    if (fusion && (rows <= IGNIS_FP8_GEMV_MAX_TOKENS || (launch > 0 && launch <= IGNIS_FP8_GEMV_MAX_TOKENS)) &&
        groupable({&w.q_proj, &w.k_proj, &w.v_proj})) {
      const ignis_fp8_segment segments[3] = {{w.q_proj.data, static_cast<uint32_t>(q_width), qg},
                                             {w.k_proj.data, static_cast<uint32_t>(kKvWidth), k},
                                             {w.v_proj.data, static_cast<uint32_t>(kKvWidth), v}};
      if (fn_linear_grouped(segments, 3, g.hidden, x, rows, stream, launch, w.q_proj.format) != 0) {
        return fail(std::string("the grouped projections: ") + fn_last_error());
      }
    } else if (fusion && prompt_groupable({&w.q_proj, &w.k_proj, &w.v_proj}, rows, launch, batch.fp8_activations)) {
      // GitHub #956: a prompt chunk's three on the 16-bit route in one tensor-core launch.
      const ignis_fp8_segment segments[3] = {{w.q_proj.data, static_cast<uint32_t>(q_width), qg},
                                             {w.k_proj.data, static_cast<uint32_t>(kKvWidth), k},
                                             {w.v_proj.data, static_cast<uint32_t>(kKvWidth), v}};
      if (fn_linear_segments(segments, 3, g.hidden, x, rows, stream) != 0) {
        return fail(std::string("the prompt's projections: ") + fn_last_error());
      }
    } else if (fn_linear(w.q_proj, x, rows, qg, false, scratch, stream, launch, batch.fp8_activations, x_codes) != 0 ||
               fn_linear(w.k_proj, x, rows, k, false, scratch, stream, launch, batch.fp8_activations) != 0 ||
               fn_linear(w.v_proj, x, rows, v, false, scratch, stream, launch, batch.fp8_activations) != 0) {
      return -1;
    }
    if (const Status st = prepare(g, rope, w.q_norm, w.k_norm, batch, qg, q, k, stream)) return fail(st);

    // Where the attention reads K/V: the pages (BF16), or, under hq-e8-2b, the rows it reads
    // decoded into a plain-frame scratch BEFORE the append overwrites the ring.
    sparse::KvSource source;
    source.k = static_cast<const __nv_bfloat16 *>(kv.k);
    source.v = static_cast<const __nv_bfloat16 *>(kv.v);
    source.block_tables = kv.block_tables;
    source.logical_pages = kv.logical_pages;
    source.kv_heads = kKvHeads;
    source.mode = sparse::KvSource::Mode::Paged;
    // GitHub #891: a Qwen4-35B-A3B prompt call's rows read each key as the decode row at their
    // position does, so its bits do not depend on where its chunks are cut.
    const bool as_decode = hq && sparse::prompt_reads_as_decode(g, kv.residual_k != nullptr, batch);
    sparse::HqSource src;
    sparse::PromptRows prompt_rows;
    if (hq) {
      src.k_codes = static_cast<const uint8_t *>(kv.k);
      src.k_meta = static_cast<const uint8_t *>(kv.k_meta);
      src.v_codes = static_cast<const uint8_t *>(kv.v);
      src.v_meta = static_cast<const uint8_t *>(kv.v_meta);
      src.block_tables = kv.block_tables;
      src.logical_pages = kv.logical_pages;
      src.kv_heads = kKvHeads;
      src.fresh_k = k;
      src.fresh_v = v;
      src.residual_k = kv.residual_k;
      src.residual_v = kv.residual_v;
      src.ring_valid = kv.ring;
      sparse::Status st = nullptr;
      // A decode or verify call decodes its rows' listed tokens; a prefill chunk its lane's visible
      // rows, once for all its rows (a Qwen4-35B-A3B one its window rows, its far rows after the
      // append).
      if (as_decode) {
        const std::size_t bytes = sparse::prompt_hq_bytes(g, rows, batch.max_visible);
        auto *kd = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(bytes).data);
        auto *vd = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(bytes).data);
        st = sparse::decode_prompt_window_hq(g, src, batch, kd, vd, &prompt_rows, stream);
      } else if (!selection.dense && (batch.tokens == 1 || batch.verify != nullptr)) {
        const std::size_t bytes = sparse::listed_hq_bytes(g, rows);
        auto *kd = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(bytes).data);
        auto *vd = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(bytes).data);
        // GitHub #986: a lane's later columns read the rows its first column decodes.
        auto *index = sparse::shares_listed_rows(g, batch)
                          ? static_cast<int32_t *>(scratch.alloc_bytes(sparse::listed_index_bytes(g, rows)).data)
                          : nullptr;
        st = sparse::decode_listed_hq(g, src, batch, selection, kd, vd, &source, stream, index);
      } else {
        const std::size_t bytes = sparse::visible_hq_bytes(g, batch.max_visible);
        auto *kd = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(bytes).data);
        auto *vd = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(bytes).data);
        st = sparse::decode_visible_hq(g, src, batch, kd, vd, &source, stream);
      }
      if (st != nullptr) return fail(st);
    }
    if (const Status st = append(g, kv, batch, k, v, stream)) return fail(st);

    bool gated = false;
    if (as_decode) {
      if (const sparse::Status st = sparse::decode_prompt_far_hq(g, src, batch, prompt_rows, stream)) return fail(st);
      if (const sparse::Status st = sparse::attend_prompt(g, prompt_rows, batch, q, selection, out, stream)) {
        return fail(st);
      }
    } else if (selection.dense) {
      if (const Status st = attend_dense(g, source, kv.slots, batch, q, out, stream)) return fail(st);
    } else {
      const std::size_t partials = sparse::partial_bytes(g, rows, launch);
      void *partial = partials == 0 ? nullptr : scratch.alloc_bytes(partials).data;
      gated = fusion && sparse::splits_for(g, rows, launch) > 1;
      if (const sparse::Status st =
              sparse::attend(g, source, batch, q, selection, out, partial, stream, gated ? qg : nullptr)) {
        return fail(st);
      }
    }
    // Test-only attention-score tap (GitHub #1010, kernel/include/ignis_fn_attention_tap.h): a prompt
    // chunk's query row scored over the keys where the attention read them; one flag load when disarmed.
    if (attention_tap::armed() &&
        attention_tap::record(g, attn_ordinal, batch, q, k, &source, as_decode ? &prompt_rows : nullptr, selection,
                              stream) != 0) {
      return fail(std::string("the attention-score tap: ") + attention_tap::last_error());
    }
    // GitHub #1020: the span's attention readout (attention_readout.h), on the chunk that holds its last
    // position; every other call carries none.
    if (batch.readout != nullptr) {
      if (const std::string why = readout::record(*batch.readout, g, attn_ordinal, batch, q, &source,
                                                  as_decode ? &prompt_rows : nullptr, selection, scratch, stream);
          !why.empty()) {
        return fail(why);
      }
    }
    // GitHub #960: where the o projection takes FP8 activations (not INT8 ones), the gate writes
    // their codes and scales, in the scratch the projection would have quantized them into, and not
    // the BF16 rows nobody else reads.
    if (!gated && batch.fp8_activations && batch.producer_codes && launch == 0 && !w.o_proj.int8 &&
        takes_fp8_activations(w.o_proj, rows)) {
      Fp8Activations codes;
      codes.codes = static_cast<uint8_t *>(scratch.alloc_bytes(static_cast<std::size_t>(rows) * o_width).data);
      codes.scales = static_cast<float *>(scratch.alloc_bytes(static_cast<std::size_t>(rows) * sizeof(float)).data);
      codes.cols = o_width;
      if (const Status st = gate(g, batch, qg, out, stream, &codes)) return fail(st);
      return fn_linear(w.o_proj, out, rows, y, false, scratch, stream, launch, batch.fp8_activations, &codes);
    }
    if (!gated) {
      if (const Status st = gate(g, batch, qg, out, stream)) return fail(st);
    }
    return fn_linear(w.o_proj, out, rows, y, false, scratch, stream, launch, batch.fp8_activations);
  } catch (const std::exception &e) {
    return fail(e.what());
  }
}

int32_t run_keys(const Geometry &g, const Kv &kv, const indexer::Rope &rope, const QsaWeights &w, const Batch &batch,
                 const void *x, ninfer::DeviceArena &scratch, cudaStream_t stream) {
  auto fail = [](const std::string &what) {
    fn_set_error("fn_qsa_keys: " + what);
    return -1;
  };
  if (const Status st = check_geometry(g)) return fail(st);
  const int32_t rows = batch.rows();
  if (rows <= 0 || x == nullptr) return fail("an empty batch or null activations");
  if (!shaped(w.k_proj, kKvWidth, g.hidden) || !shaped(w.v_proj, kKvWidth, g.hidden) || w.k_norm == nullptr) {
    return fail("a weight is missing or has the wrong shape");
  }
  try {
    auto scope = scratch.scope();
    const auto r = static_cast<std::size_t>(rows) * sizeof(__nv_bfloat16);
    auto *k = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(r * kKvWidth).data);
    auto *v = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(r * kKvWidth).data);
    // run's choice of launch, so each projection takes the route run's takes (a grouped segment is
    // written as its own launch would write it: ignis_fp8_linear.h).
    if (fused(Fusion::Qsa) && rows <= IGNIS_FP8_GEMV_MAX_TOKENS && groupable({&w.q_proj, &w.k_proj, &w.v_proj})) {
      const ignis_fp8_segment segments[2] = {{w.k_proj.data, static_cast<uint32_t>(kKvWidth), k},
                                             {w.v_proj.data, static_cast<uint32_t>(kKvWidth), v}};
      if (fn_linear_grouped(segments, 2, g.hidden, x, rows, stream, 0, w.k_proj.format) != 0) {
        return fail(std::string("the grouped projections: ") + fn_last_error());
      }
    } else if (fn_linear(w.k_proj, x, rows, k, false, scratch, stream) != 0 ||
               fn_linear(w.v_proj, x, rows, v, false, scratch, stream) != 0) {
      return -1;
    }
    if (const Status st = prepare_keys(rope, w.k_norm, batch, g.rms_norm_eps, k, stream)) return fail(st);
    if (const Status st = append(g, kv, batch, k, v, stream)) return fail(st);
    return 0;
  } catch (const std::exception &e) {
    return fail(e.what());
  }
}

std::string pool_kv(const Context &ctx, int32_t attn_ordinal, Kv *kv) {
  ignis_seq_pool *pool = ctx.pool;
  if (pool == nullptr) return "no seq pool";
  if (pool->kv_format != ctx.kv_format || pool->kv_head_dim != kHeadDim || pool->kv_num_kv_heads != kKvHeads) {
    return "the seq pool's KV planes are not this load's format and geometry";
  }
  try {
    const auto plane = [&](ignis_kv_plane_role role) {
      return pool->kv_pool.plane(ignis_kv_plane_index(ctx.kv_format, attn_ordinal, role)).data;
    };
    *kv = Kv{};
    kv->kv_format = ctx.kv_format;
    kv->block_tables = static_cast<const int32_t *>(pool->kv_pool.block_tables().data);
    kv->logical_pages = static_cast<int32_t>(pool->kv_pool.logical_page_capacity());
    kv->slots = pool->kv_pool.table_row_count();
    kv->k = plane(IGNIS_KV_PLANE_K);
    kv->v = plane(IGNIS_KV_PLANE_V);
    if (ctx.kv_format == IGNIS_KV_FORMAT_HQ_E8_2B) {
      kv->k_meta = plane(IGNIS_KV_PLANE_K_META);
      kv->v_meta = plane(IGNIS_KV_PLANE_V_META);
      if (pool->has_hq_residual()) {
        kv->residual_k = static_cast<__nv_bfloat16 *>(pool->hq_residual_plane(false, attn_ordinal, 0));
        kv->residual_v = static_cast<__nv_bfloat16 *>(pool->hq_residual_plane(true, attn_ordinal, 0));
        kv->ring = pool->hq_ring_words(0);
      }
    }
  } catch (const std::exception &e) {
    return "attention layer " + std::to_string(attn_ordinal) + ": " + e.what();
  }
  return {};
}

}  // namespace qsa

int32_t fn_qsa_attention(const Context &ctx, int32_t attn_ordinal, const QsaWeights &w, const Batch &batch,
                         const void *x, const Selection &selection, void *y, ninfer::DeviceArena &scratch,
                         cudaStream_t stream, const Fp8Activations *x_codes) {
  qsa::Kv kv;
  if (const std::string why = qsa::pool_kv(ctx, attn_ordinal, &kv); !why.empty()) {
    fn_set_error("fn_qsa_attention: " + why);
    return -1;
  }
  return qsa::run(ctx.g, kv, indexer::rope_from(ctx.rope), w, batch, x, selection, y, scratch, stream, x_codes,
                  attn_ordinal);
}

int32_t fn_qsa_keys(const Context &ctx, int32_t attn_ordinal, const QsaWeights &w, const Batch &batch, const void *x,
                    ninfer::DeviceArena &scratch, cudaStream_t stream) {
  qsa::Kv kv;
  if (const std::string why = qsa::pool_kv(ctx, attn_ordinal, &kv); !why.empty()) {
    fn_set_error("fn_qsa_keys: " + why);
    return -1;
  }
  return qsa::run_keys(ctx.g, kv, indexer::rope_from(ctx.rope), w, batch, x, scratch, stream);
}

// The activations, the widest hq decode a dense, decode or verify call makes (dense_threshold()
// visible rows, or the listed rows of `listed_rows` rows), and the sparse route's partials. A
// sparse PREFILL call under hq-e8-2b also decodes every visible row (S3's decode_visible_hq,
// 2 * visible_hq_bytes(g, max_visible)): that scales with max_visible, so it is S3's plan line,
// not this one (coordinator, 2026-10-05). GitHub #831: a call of sparse::kOneRowSplitRows rows may
// split into more partials than a wider one (Qwen4-35B-A3B's rows split as one-row calls), so a
// wider call's line is at least that call's; GitHub #838: a verify call in launches of
// `launch_rows` (heads.h's verify_launch_rows) splits every row as a one-row call. GitHub #891: a
// Qwen4-35B-A3B dense call decodes its prompt rows (sparse::prompt_hq_bytes), the S3 line too. GitHub
// #986: and a verify call's listed rows their index (sparse::listed_index_bytes).
std::size_t fn_qsa_attention_scratch_bytes(const Geometry &g, int32_t rows, int32_t listed_rows, int32_t launch_rows) {
  if (rows <= 0) return 0;
  const auto line = [&](int32_t r, int32_t launch) {
    const int32_t dense = g.dense_threshold();
    const std::size_t decoded = std::max(sparse::listed_hq_bytes(g, std::min(r, listed_rows)),
                                         sparse::prompt_hq_bytes(g, std::min(r, dense), dense));
    return qsa::activation_bytes(g.q_heads, r) + 2 * qsa::aligned(decoded) +
           qsa::aligned(sparse::listed_index_bytes(g, std::min(r, listed_rows))) +
           qsa::aligned(sparse::partial_bytes(g, r, launch));
  };
  return std::max({line(rows, 0), line(rows, launch_rows), line(std::min(rows, sparse::kOneRowSplitRows), 0)});
}

}  // namespace ignis::flash_next
