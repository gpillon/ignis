// ignis kernel leaf: the kernels of the DFlash2 drafter's window (kernel/src/dflash2_window.h), over
// any number of query and key heads -- an ADAPTED op (ADR 0051 tier 2; GitHub #812).
//
// Upstream: the reference, gpillon/ninfer, commit a00648cb828457986cf5b4b4f712b4cbcd7af0d1 (the
// commit kernel/vendor/manifest.json pins, ADR 0010), Apache-2.0 (kernel/vendor/LICENSE), restated:
// src/ops/kernel/bidirectional_gqa_attention.cuh `noncausal_gqa_split_partial_body` in its cyclic,
// split form and `bidirectional_gqa_stage_tile`, as `window_attention_kernel` and `stage_tile`, and
// `swa_reduce_kernel` as `window_reduce_kernel`. Called and not copied: its tensor-core, shuffle and
// exponential helpers (ops/common/{mma,warp,math}.cuh). Changed here: the query and key heads are the
// template's where they were 32 over 8, so a key head answers `QueryHeads / KvHeads` query heads and a
// block's warps follow; a block may be causal; the paged context, the direct route and their branches are gone, a window of
// at most one split taking the two launches too. At 32 over 8 the bits are the vendored op's
// (kernel/tests/test_dflash2_window.cu).
#pragma once

#include "ops/common/math.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstdint>

namespace ignis::dflash2::window_kernels {

inline constexpr int kHeadDim = 128;
// The keys one step of a block reads, and the most splits of a window's keys.
inline constexpr int kKeyBlock = 32;
inline constexpr int kMaxSplits = 32;

template <int QueryHeads, int KvHeads, int Tokens> struct Shape {
  static_assert(QueryHeads % KvHeads == 0);
  static constexpr int kGroup = QueryHeads / KvHeads;
  // A block's rows: the query heads of one key head, each of the lane's columns, 16 to a warp.
  static constexpr int kRows = Tokens * kGroup;
  static constexpr int kWarps = (kRows + 15) / 16;
  static constexpr int kStagedRows = kWarps * 16;
  static_assert(kStagedRows <= 2 * kKeyBlock, "the query rows stage in the key and value tiles");
  static constexpr std::int64_t kQueryElements = std::int64_t{kHeadDim} * QueryHeads * Tokens;
  static constexpr std::int64_t kKvElements = std::int64_t{kHeadDim} * KvHeads * Tokens;
  static constexpr std::int64_t kStats = std::int64_t{QueryHeads} * Tokens;

  __device__ static __forceinline__ std::int64_t query(int head, int d, int token) {
    return d + std::int64_t{kHeadDim} * (head + std::int64_t{QueryHeads} * token);
  }
  __device__ static __forceinline__ std::int64_t partial(int head, int d, int token, int split) {
    return d + std::int64_t{kHeadDim} * (head + std::int64_t{QueryHeads} * (token + std::int64_t{Tokens} * split));
  }
  __device__ static __forceinline__ std::int64_t stat(int head, int token, int split) {
    return head + std::int64_t{QueryHeads} * (token + std::int64_t{Tokens} * split);
  }
};

__device__ __forceinline__ int swizzle(int row, int col) { return (((col >> 3) ^ (row & 7)) << 3) | (col & 7); }

// One tile of keys or values, from the window or from the block's own columns, into shared memory.
template <int KvHeads, int Threads>
__device__ __forceinline__ void stage_tile(__nv_bfloat16 *dst, const __nv_bfloat16 *context,
                                           const __nv_bfloat16 *block, int key0, int valid_keys, bool from_block,
                                           int kv_head, int padded_context, int window, int tid) {
  constexpr int kVectorsPerRow = kHeadDim / 8;
  for (int chunk = tid; chunk < kKeyBlock * kVectorsPerRow; chunk += Threads) {
    const int row = chunk / kVectorsPerRow;
    const int d = (chunk - row * kVectorsPerRow) * 8;
    const bool live = row < valid_keys;
    const int safe_row = live ? row : 0;
    const int slot = (live ? key0 + row : 0) & (window - 1);
    const std::int64_t at = from_block
                                ? d + std::int64_t{kHeadDim} * (kv_head + std::int64_t{KvHeads} * safe_row)
                                : d + std::int64_t{kHeadDim} * (slot + std::int64_t{padded_context} * kv_head);
    const __nv_bfloat16 *src = (from_block ? block : context) + at;
    ninfer::ops::cp_async_zfill<16, ninfer::ops::Cache::cg>(&dst[row * kHeadDim + swizzle(row, d)], src, live ? 16 : 0);
  }
}

template <int QueryHeads, int KvHeads, int Tokens>
__launch_bounds__(Shape<QueryHeads, KvHeads, Tokens>::kWarps * 32, 2) __global__ void window_attention_kernel(
    const __nv_bfloat16 *__restrict__ q, const __nv_bfloat16 *__restrict__ query_k,
    const __nv_bfloat16 *__restrict__ query_v, const std::int32_t *__restrict__ positions,
    const std::int32_t *__restrict__ valid_columns, const std::int32_t *__restrict__ lanes,
    const __nv_bfloat16 *__restrict__ context_k, const __nv_bfloat16 *__restrict__ context_v, int padded_context,
    int window, int max_context, int split_capacity, float scale, bool causal,
    __nv_bfloat16 *__restrict__ partial_acc,
    float *__restrict__ partial_m, float *__restrict__ partial_l) {
  using namespace ninfer::ops;
  using S = Shape<QueryHeads, KvHeads, Tokens>;
  constexpr int D = kHeadDim;
  constexpr int kThreads = S::kWarps * 32;
  constexpr int kKeyMmas = kKeyBlock / 8;
  constexpr int kDimSteps = D / 16;
  constexpr int kValueMmas = D / 8;
  constexpr int kKeySteps = kKeyBlock / 16;
  constexpr int kRowBytes = D * static_cast<int>(sizeof(__nv_bfloat16));
  constexpr float kLog2E = 1.4426950408889634074f;
  constexpr unsigned kFullMask = 0xffffffffu;

  const int kv_head = static_cast<int>(blockIdx.x);
  const int split = static_cast<int>(blockIdx.y);
  const int batch = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  q += S::kQueryElements * batch;
  query_k += S::kKvElements * batch;
  query_v += S::kKvElements * batch;
  partial_acc += S::kQueryElements * split_capacity * batch;
  partial_m += S::kStats * split_capacity * batch;
  partial_l += S::kStats * split_capacity * batch;
  positions += std::int64_t{Tokens} * batch;
  const std::int64_t lane_elements = std::int64_t{D} * padded_context * KvHeads;
  context_k += lane_elements * lanes[batch];
  context_v += lane_elements * lanes[batch];
  const int valid = valid_columns[batch];
  const int length = positions[0];
  if (kv_head >= KvHeads || split >= split_capacity || length < 0 || length > max_context || valid < 1 ||
      valid > Tokens) {
    return;
  }

  const int context_count = min(length, window - 1);
  const int context_start = length - context_count;
  const int context_tiles = (context_count + kKeyBlock - 1) / kKeyBlock;
  const int active_splits = context_tiles > 0 ? min(context_tiles, split_capacity) : 1;
  if (split >= active_splits) {
    return;
  }
  const int tile_begin = static_cast<int>((std::int64_t{context_tiles} * split) / active_splits);
  const int tile_end = static_cast<int>((std::int64_t{context_tiles} * (split + 1)) / active_splits);
  const bool owns_block = split == active_splits - 1;
  const int window_tiles = tile_end - tile_begin;
  const int iterations = window_tiles + (owns_block ? 1 : 0);

  extern __shared__ __align__(16) __nv_bfloat16 shared[];
  __nv_bfloat16 *k_s = shared;
  __nv_bfloat16 *v_s = shared + kKeyBlock * D;

  // The query rows stage once where the key and value tiles go, and stay in registers.
  for (int chunk = tid; chunk < S::kStagedRows * (D / 8); chunk += kThreads) {
    const int row = chunk / (D / 8);
    const int d = (chunk - row * (D / 8)) * 8;
    const int token = row / S::kGroup;
    const int q_head = kv_head * S::kGroup + row - token * S::kGroup;
    const bool live = row < S::kRows && token < valid;
    const __nv_bfloat16 *src = q + S::query(live ? q_head : 0, d, live ? token : 0);
    cp_async_zfill<16, Cache::cg>(&shared[row * D + swizzle(row, d)], src, live ? 16 : 0);
  }
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  const int gid = lane >> 2;
  const int lid = lane & 3;
  const int a_mat = lane >> 3;
  const int a_row_offset = (lane & 7) + ((a_mat & 1) << 3);
  const int a_col_offset = (a_mat >> 1) << 3;
  const int b_row = lane & 7;
  const int b_k_offset = ((lane >> 3) & 1) << 3;

  const int warp_row0 = warp * 16;
  const int row0 = warp_row0 + gid;
  const int row1 = row0 + 8;
  const int q_position0 = positions[row0 < S::kRows ? row0 / S::kGroup : 0];
  const int q_position1 = positions[row1 < S::kRows ? row1 / S::kGroup : 0];
  unsigned af_q[kDimSteps][4];
#pragma unroll
  for (int ks = 0; ks < kDimSteps; ++ks) {
    const int row = warp_row0 + a_row_offset;
    const int col = ks * 16 + a_col_offset;
    ldmatrix_x4(af_q[ks][0], af_q[ks][1], af_q[ks][2], af_q[ks][3], smem_addr(&shared[row * D + swizzle(row, col)]));
  }
  __syncthreads();

  float acc[kValueMmas][4];
#pragma unroll
  for (int n = 0; n < kValueMmas; ++n) {
#pragma unroll
    for (int item = 0; item < 4; ++item) {
      acc[n][item] = 0.0f;
    }
  }
  float m0 = -CUDART_INF_F;
  float m1 = -CUDART_INF_F;
  float l0 = 0.0f;
  float l1 = 0.0f;

  const unsigned v_base = smem_addr(v_s) + static_cast<unsigned>(((lane >> 3) & 1) * 8 * kRowBytes) +
                          static_cast<unsigned>(b_row * kRowBytes);
  const unsigned v_side = static_cast<unsigned>((lane >> 4) << 4);
  const unsigned v_row = static_cast<unsigned>(b_row << 4);

  const auto tile_of = [&](int iteration, bool &from_block, int &key0, int &valid_keys) {
    from_block = iteration >= window_tiles;
    key0 = from_block ? 0 : context_start + (tile_begin + iteration) * kKeyBlock;
    valid_keys = from_block ? valid : min(kKeyBlock, length - key0);
  };

  bool from_block = false;
  int key0 = 0;
  int valid_keys = 0;
  tile_of(0, from_block, key0, valid_keys);
  stage_tile<KvHeads, kThreads>(k_s, context_k, query_k, key0, valid_keys, from_block, kv_head, padded_context, window,
                                tid);
  cp_commit();

  for (int iteration = 0; iteration < iterations; ++iteration) {
    cp_wait<0>();
    __syncthreads();
    stage_tile<KvHeads, kThreads>(v_s, context_v, query_v, key0, valid_keys, from_block, kv_head, padded_context,
                                  window, tid);
    cp_commit();

    float score[kKeyMmas][4];
#pragma unroll
    for (int nt = 0; nt < kKeyMmas; ++nt) {
      score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
#pragma unroll
      for (int ks = 0; ks < kDimSteps; ++ks) {
        unsigned bf[2];
        const int row = nt * 8 + b_row;
        const int col = ks * 16 + b_k_offset;
        ldmatrix_x2(bf[0], bf[1], smem_addr(&k_s[row * D + swizzle(row, col)]));
        mma_bf16(score[nt][0], score[nt][1], score[nt][2], score[nt][3], af_q[ks][0], af_q[ks][1], af_q[ks][2],
                 af_q[ks][3], bf[0], bf[1]);
      }
    }
    cp_wait<0>();
    __syncthreads();

    bool next_from_block = false;
    int next_key0 = 0;
    int next_valid = 0;
    if (iteration + 1 < iterations) {
      tile_of(iteration + 1, next_from_block, next_key0, next_valid);
      stage_tile<KvHeads, kThreads>(k_s, context_k, query_k, next_key0, next_valid, next_from_block, kv_head,
                                    padded_context, window, tid);
      cp_commit();
    }

    float block_m0 = -CUDART_INF_F;
    float block_m1 = -CUDART_INF_F;
#pragma unroll
    for (int nt = 0; nt < kKeyMmas; ++nt) {
      const int col0 = nt * 8 + 2 * lid;
      const int col1 = col0 + 1;
      const bool row0_live = row0 < S::kRows && row0 / S::kGroup < valid;
      const bool row1_live = row1 < S::kRows && row1 / S::kGroup < valid;
      // A key of the block is admitted whole, or up to the query's own column where causal; a key of
      // the window, inside the window that ends at the query.
      const auto admits = [&](int row, int col, int q_position) {
        return from_block ? !causal || col <= row / S::kGroup : key0 + col >= q_position - (window - 1);
      };
      const bool key0_in_0 = admits(row0, col0, q_position0);
      const bool key1_in_0 = admits(row0, col1, q_position0);
      const bool key0_in_1 = admits(row1, col0, q_position1);
      const bool key1_in_1 = admits(row1, col1, q_position1);
      score[nt][0] = row0_live && col0 < valid_keys && key0_in_0 ? score[nt][0] * scale : -CUDART_INF_F;
      score[nt][1] = row0_live && col1 < valid_keys && key1_in_0 ? score[nt][1] * scale : -CUDART_INF_F;
      score[nt][2] = row1_live && col0 < valid_keys && key0_in_1 ? score[nt][2] * scale : -CUDART_INF_F;
      score[nt][3] = row1_live && col1 < valid_keys && key1_in_1 ? score[nt][3] * scale : -CUDART_INF_F;
      block_m0 = fmaxf(block_m0, fmaxf(score[nt][0], score[nt][1]));
      block_m1 = fmaxf(block_m1, fmaxf(score[nt][2], score[nt][3]));
    }
    block_m0 = warp_max<4>(block_m0, kFullMask);
    block_m1 = warp_max<4>(block_m1, kFullMask);

    const float next_m0 = fmaxf(m0, block_m0);
    const float next_m1 = fmaxf(m1, block_m1);
    const float alpha0 = m0 == -CUDART_INF_F ? 0.0f : exp2_approx((m0 - next_m0) * kLog2E);
    const float alpha1 = m1 == -CUDART_INF_F ? 0.0f : exp2_approx((m1 - next_m1) * kLog2E);

    unsigned p_frag[kKeySteps][4];
    float block_l0 = 0.0f;
    float block_l1 = 0.0f;
#pragma unroll
    for (int nt = 0; nt < kKeyMmas; ++nt) {
      const float p00 = score[nt][0] > -CUDART_INF_F ? exp2_approx((score[nt][0] - next_m0) * kLog2E) : 0.0f;
      const float p01 = score[nt][1] > -CUDART_INF_F ? exp2_approx((score[nt][1] - next_m0) * kLog2E) : 0.0f;
      const float p10 = score[nt][2] > -CUDART_INF_F ? exp2_approx((score[nt][2] - next_m1) * kLog2E) : 0.0f;
      const float p11 = score[nt][3] > -CUDART_INF_F ? exp2_approx((score[nt][3] - next_m1) * kLog2E) : 0.0f;
      block_l0 += p00 + p01;
      block_l1 += p10 + p11;
      const int pk = nt >> 1;
      if ((nt & 1) == 0) {
        p_frag[pk][0] = pack_bf16x2(p00, p01);
        p_frag[pk][1] = pack_bf16x2(p10, p11);
      } else {
        p_frag[pk][2] = pack_bf16x2(p00, p01);
        p_frag[pk][3] = pack_bf16x2(p10, p11);
      }
    }
    block_l0 = warp_sum<4>(block_l0, kFullMask);
    block_l1 = warp_sum<4>(block_l1, kFullMask);
    l0 = l0 * alpha0 + block_l0;
    l1 = l1 * alpha1 + block_l1;
    m0 = next_m0;
    m1 = next_m1;
#pragma unroll
    for (int n = 0; n < kValueMmas; ++n) {
      acc[n][0] *= alpha0;
      acc[n][1] *= alpha0;
      acc[n][2] *= alpha1;
      acc[n][3] *= alpha1;
    }

    constexpr int kTilePairs = (kValueMmas + 1) / 2;
    constexpr int kLoads = kKeySteps * kTilePairs;
    unsigned vf[2][4];
    ldmatrix_x4_t(vf[0][0], vf[0][1], vf[0][2], vf[0][3], v_base + ((0u | v_side) ^ v_row));
#pragma unroll
    for (int load = 0; load < kLoads; ++load) {
      const int pk = load / kTilePairs;
      const int n2 = (load % kTilePairs) * 2;
      const int cur = load & 1;
      const int next = cur ^ 1;
      if (load + 1 < kLoads) {
        const int next_pk = (load + 1) / kTilePairs;
        const int next_n2 = ((load + 1) % kTilePairs) * 2;
        ldmatrix_x4_t(vf[next][0], vf[next][1], vf[next][2], vf[next][3],
                      v_base + static_cast<unsigned>(next_pk * 16 * kRowBytes) +
                          ((static_cast<unsigned>(next_n2 << 4) | v_side) ^ v_row));
      }
      mma_bf16(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p_frag[pk][0], p_frag[pk][1], p_frag[pk][2],
               p_frag[pk][3], vf[cur][0], vf[cur][1]);
      if (n2 + 1 < kValueMmas) {
        mma_bf16(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3], p_frag[pk][0], p_frag[pk][1],
                 p_frag[pk][2], p_frag[pk][3], vf[cur][2], vf[cur][3]);
      }
    }

    from_block = next_from_block;
    key0 = next_key0;
    valid_keys = next_valid;
  }

  // Each row's unnormalized sum of values, its running maximum and its denominator.
  const auto head_of = [&](int row, int &head, int &token) {
    token = row / S::kGroup;
    head = kv_head * S::kGroup + row - token * S::kGroup;
  };
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int row = half == 0 ? row0 : row1;
    if (row >= S::kRows) {
      continue;
    }
    int head = 0;
    int token = 0;
    head_of(row, head, token);
    if (lid == 0) {
      partial_m[S::stat(head, token, split)] = half == 0 ? m0 : m1;
      partial_l[S::stat(head, token, split)] = half == 0 ? l0 : l1;
    }
#pragma unroll
    for (int n = 0; n < kValueMmas; ++n) {
      const int d0 = n * 8 + 2 * lid;
      store_vec(&partial_acc[S::partial(head, d0, token, split)],
                pack_bf16x2(acc[n][half * 2], acc[n][half * 2 + 1]));
    }
  }
}

// One warp per query head and column: its splits' sums over one denominator, and zero for a column
// past the lane's valid ones.
template <int QueryHeads, int KvHeads, int Tokens>
__launch_bounds__(32, 2) __global__ void window_reduce_kernel(
    const __nv_bfloat16 *__restrict__ partial_acc, const float *__restrict__ partial_m,
    const float *__restrict__ partial_l, const std::int32_t *__restrict__ positions,
    const std::int32_t *__restrict__ valid_columns, int window, int max_context, int split_capacity,
    __nv_bfloat16 *__restrict__ out) {
  using namespace ninfer::ops;
  using S = Shape<QueryHeads, KvHeads, Tokens>;
  constexpr unsigned kMask = 0xffffffffu;
  __shared__ float weights[kMaxSplits];

  const int lane = static_cast<int>(threadIdx.x);
  const int batch = static_cast<int>(blockIdx.z);
  const int token = static_cast<int>(blockIdx.x) / QueryHeads;
  const int head = static_cast<int>(blockIdx.x) - token * QueryHeads;

  partial_acc += S::kQueryElements * split_capacity * batch;
  partial_m += S::kStats * split_capacity * batch;
  partial_l += S::kStats * split_capacity * batch;
  positions += std::int64_t{Tokens} * batch;
  out += S::kQueryElements * batch;

  const int length = positions[0];
  if (length < 0 || length > max_context || token >= valid_columns[batch]) {
#pragma unroll
    for (int item = 0; item < 4; ++item) {
      out[S::query(head, lane + item * 32, token)] = __float2bfloat16(0.0f);
    }
    return;
  }
  const int context_count = min(length, window - 1);
  const int context_tiles = (context_count + kKeyBlock - 1) / kKeyBlock;
  const int active_splits = context_tiles > 0 ? min(context_tiles, split_capacity) : 1;

  float local_m = -CUDART_INF_F;
  for (int split = lane; split < active_splits; split += 32) {
    local_m = fmaxf(local_m, partial_m[S::stat(head, token, split)]);
  }
  const float global_m = warp_max<32>(local_m, kMask);
  float local_l = 0.0f;
  for (int split = lane; split < active_splits; split += 32) {
    const auto at = S::stat(head, token, split);
    const float weight = expf(partial_m[at] - global_m);
    weights[split] = weight;
    local_l += partial_l[at] * weight;
  }
  const float global_l = warp_sum<32>(local_l, kMask);
  __syncwarp(kMask);

#pragma unroll
  for (int item = 0; item < 4; ++item) {
    const int d = lane + item * 32;
    float numerator = 0.0f;
    for (int split = 0; split < active_splits; ++split) {
      numerator += __bfloat162float(partial_acc[S::partial(head, d, token, split)]) * weights[split];
    }
    out[S::query(head, d, token)] = __float2bfloat16(global_l > 0.0f ? numerator / global_l : 0.0f);
  }
}

// The two launches of one call at `Tokens` columns a lane.
template <int QueryHeads, int KvHeads, int Tokens>
cudaError_t launch_attention(const __nv_bfloat16 *q, const __nv_bfloat16 *query_k, const __nv_bfloat16 *query_v,
                             const std::int32_t *positions, const std::int32_t *valid_columns,
                             const std::int32_t *lanes, const __nv_bfloat16 *context_k,
                             const __nv_bfloat16 *context_v, int padded_context, int window, int max_context,
                             int split_capacity, float scale, bool causal, int batch, __nv_bfloat16 *partial_acc, float *partial_m,
                             float *partial_l, __nv_bfloat16 *out, cudaStream_t stream) {
  using S = Shape<QueryHeads, KvHeads, Tokens>;
  constexpr std::size_t kSharedBytes = 2u * kKeyBlock * kHeadDim * sizeof(__nv_bfloat16);
  window_attention_kernel<QueryHeads, KvHeads, Tokens>
      <<<dim3(KvHeads, split_capacity, batch), S::kWarps * 32, kSharedBytes, stream>>>(
          q, query_k, query_v, positions, valid_columns, lanes, context_k, context_v, padded_context, window,
          max_context, split_capacity, scale, causal, partial_acc, partial_m, partial_l);
  if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
    return err;
  }
  window_reduce_kernel<QueryHeads, KvHeads, Tokens><<<dim3(QueryHeads * Tokens, 1, batch), 32, 0, stream>>>(
      partial_acc, partial_m, partial_l, positions, valid_columns, window, max_context, split_capacity, out);
  return cudaGetLastError();
}

} // namespace ignis::dflash2::window_kernels
