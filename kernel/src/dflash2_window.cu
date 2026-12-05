// ignis kernel leaf: the DFlash2 drafter's window at every drafter's heads (GitHub #812;
// kernel/src/dflash2_window.h) -- an ADAPTED op (ADR 0051 tier 2); kernel/src/dflash2_window.cuh
// names the attention's upstream.
//
// The rotation launches the vendored kernel template `rope_fixed_kernel`
// (ops/kernel/rope.cuh, called and not copied) at heads the vendored launcher has no arm for, in its
// `DflashText1D` mode: the launcher's fallback computes the same rotation with an FP32 angle, which
// is 0.03 rad off at a million positions.

#include "dflash2_window.h"
#include "dflash2_window.cuh"

#include "core/layout.h"
#include "ops/kernel/rope.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ignis::dflash2 {

namespace {

using ninfer::DType;
using ninfer::Tensor;

// Qwen3.8-27B's drafter, whose heads the vendored operations run; Qwen4-35B-A3B's, whose heads are
// this file's.
constexpr std::int32_t kVendoredQueryHeads = 32, kVendoredKvHeads = 8;
constexpr std::int32_t kQueryHeads = 16, kKvHeads = 2;
constexpr std::int32_t kMaxColumns = 8;

bool vendored(std::int32_t query_heads, std::int32_t kv_heads) {
  return query_heads == kVendoredQueryHeads && kv_heads == kVendoredKvHeads;
}

[[noreturn]] void no_kernels(const char *what, std::int32_t query_heads, std::int32_t kv_heads) {
  throw std::invalid_argument(std::string("the DFlash2 drafter's ") + what + " runs 32 query heads over 8 key heads and 16 over 2, not " +
                              std::to_string(query_heads) + " over " + std::to_string(kv_heads));
}

void require(bool ok, const char *what, const char *why) {
  if (!ok) {
    throw std::invalid_argument(std::string("the DFlash2 drafter's ") + what + ": " + why);
  }
}

void check(cudaError_t err, const char *what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("the DFlash2 drafter's ") + what + ": " + cudaGetErrorString(err));
  }
}

bool shaped(const Tensor &t, DType dtype, std::int32_t n0, std::int32_t n1, std::int32_t n2, std::int32_t n3) {
  return t.dtype == dtype && t.data != nullptr && t.is_contiguous() && t.ne[0] == n0 && t.ne[1] == n1 &&
         t.ne[2] == n2 && t.ne[3] == n3;
}

bool is_window(const ninfer::CyclicKVCacheLayerView &window, std::int32_t kv_heads) {
  const auto padded = static_cast<std::int32_t>(window.padded_capacity);
  return window.num_kv_heads == kv_heads && window.head_dim == window_kernels::kHeadDim && window.capacity >= 1024 &&
         (window.capacity & (window.capacity - 1)) == 0 && window.padded_capacity >= window.capacity &&
         shaped(window.k, DType::BF16, window_kernels::kHeadDim, padded, kv_heads, window.lane_capacity) &&
         shaped(window.v, DType::BF16, window_kernels::kHeadDim, padded, kv_heads, window.lane_capacity);
}

// One thread a run of 16 values of one head of one column, K and V both, into slot p mod window of the
// lane.
__global__ void window_append_kernel(const __nv_bfloat16 *__restrict__ k, const __nv_bfloat16 *__restrict__ v,
                                            const std::int32_t *__restrict__ positions,
                                            const std::int32_t *__restrict__ counts,
                                            const std::int32_t *__restrict__ lanes,
                                            __nv_bfloat16 *__restrict__ cache_k, __nv_bfloat16 *__restrict__ cache_v,
                                            int kv_heads, int min_count, int max_count, int width, int padded_context,
                                            int window) {
  constexpr int kRun = 16;
  constexpr int kRunsPerHead = window_kernels::kHeadDim / kRun;
  const int batch = static_cast<int>(blockIdx.y);
  const int count = counts[batch];
  if (count < min_count || count > max_count) {
    return;
  }
  const int runs_per_column = kv_heads * kRunsPerHead;
  const int run = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  const int column = run / runs_per_column;
  if (column >= count) {
    return;
  }
  const int in_column = run - column * runs_per_column;
  const int head = in_column / kRunsPerHead;
  const int d = (in_column - head * kRunsPerHead) * kRun;
  const std::int64_t src = d + std::int64_t{window_kernels::kHeadDim} * (head + std::int64_t{kv_heads} * (column + std::int64_t{width} * batch));
  const int slot = positions[std::int64_t{width} * batch + column] & (window - 1);
  const std::int64_t dst =
      d + std::int64_t{window_kernels::kHeadDim} * (slot + std::int64_t{padded_context} * (head + std::int64_t{kv_heads} * lanes[batch]));
  for (int half = 0; half < kRun; half += 8) {
    *reinterpret_cast<int4 *>(&cache_k[dst + half]) = *reinterpret_cast<const int4 *>(&k[src + half]);
    *reinterpret_cast<int4 *>(&cache_v[dst + half]) = *reinterpret_cast<const int4 *>(&v[src + half]);
  }
}

// One CTA a column, one warp a head.
template <int QueryHeads, int KvHeads>
void launch_rotation(const Tensor &positions, const ninfer::ops::RopeFrequencies &frequencies, Tensor *query,
                     Tensor *key, cudaStream_t stream) {
  const std::int32_t tokens = positions.ne[0];
  const auto column_stride = [](const Tensor *t) {
    return t == nullptr ? std::int64_t{0} : t->nb[2] / static_cast<std::int64_t>(sizeof(__nv_bfloat16));
  };
  ninfer::ops::rope_fixed_kernel<ninfer::ops::RopeKernelMode::DflashText1D, QueryHeads, KvHeads>
      <<<tokens, (QueryHeads + KvHeads) * 32, 0, stream>>>(
          static_cast<const std::int32_t *>(positions.data), frequencies,
          query == nullptr ? nullptr : static_cast<__nv_bfloat16 *>(query->data),
          key == nullptr ? nullptr : static_cast<__nv_bfloat16 *>(key->data), tokens, column_stride(query),
          column_stride(key));
  check(cudaGetLastError(), "rotation");
}

// What a call at `tokens` columns a lane runs under `envelope`: the splits of its window's keys.
std::int32_t splits_of(ninfer::ops::SwaContextExecutionEnvelope envelope, std::uint32_t window_tokens) {
  const auto keys = static_cast<std::int32_t>(std::min(envelope.max_context, window_tokens - 1));
  return std::clamp((keys + window_kernels::kKeyBlock - 1) / window_kernels::kKeyBlock, 1, window_kernels::kMaxSplits);
}

struct Partials {
  Tensor acc, m, l;
};

template <class Allocator>
Partials allocate_partials(Allocator &workspace, std::int32_t tokens, std::int32_t splits, std::int32_t lanes) {
  return {workspace.alloc(DType::BF16, {window_kernels::kHeadDim, kQueryHeads, tokens, splits * lanes}),
          workspace.alloc(DType::FP32, {kQueryHeads, tokens, splits * lanes}),
          workspace.alloc(DType::FP32, {kQueryHeads, tokens, splits * lanes})};
}

// `launch(std::integral_constant<int, tokens>)` for the call's columns a lane.
template <int Tokens = 1, class Launch> cudaError_t at_columns(std::int32_t tokens, Launch &&launch) {
  if constexpr (Tokens > kMaxColumns) {
    throw std::logic_error("the DFlash2 drafter's attention: unreachable block width");
  } else if (tokens == Tokens) {
    return launch.template operator()<Tokens>();
  } else {
    return at_columns<Tokens + 1>(tokens, launch);
  }
}

} // namespace

void rotate(const Tensor &positions, const ninfer::ops::RopeFrequencies &frequencies, Tensor &query, Tensor &key,
            cudaStream_t stream) {
  if (vendored(query.ne[1], key.ne[1])) {
    ninfer::ops::rope(positions, window_kernels::kHeadDim, frequencies, query, key, stream);
    return;
  }
  if (query.ne[1] != kQueryHeads || key.ne[1] != kKvHeads) {
    no_kernels("rotation", query.ne[1], key.ne[1]);
  }
  const std::int32_t tokens = positions.ne[0];
  require(shaped(positions, DType::I32, tokens, 1, 1, 1) &&
              shaped(query, DType::BF16, window_kernels::kHeadDim, kQueryHeads, tokens, 1) &&
              shaped(key, DType::BF16, window_kernels::kHeadDim, kKvHeads, tokens, 1),
          "rotation", "queries and keys are contiguous BF16 [128, heads, T] at positions [T]");
  launch_rotation<kQueryHeads, kKvHeads>(positions, frequencies, &query, &key, stream);
}

void rotate_keys(const Tensor &positions, const ninfer::ops::RopeFrequencies &frequencies, Tensor &key,
                 cudaStream_t stream) {
  if (key.ne[1] == kVendoredKvHeads) {
    ninfer::ops::rope(positions, window_kernels::kHeadDim, frequencies, key, ninfer::ops::RopeSide::Key, stream);
    return;
  }
  if (key.ne[1] != kKvHeads) {
    no_kernels("rotation", 0, key.ne[1]);
  }
  const std::int32_t tokens = positions.ne[0];
  require(shaped(positions, DType::I32, tokens, 1, 1, 1) &&
              shaped(key, DType::BF16, window_kernels::kHeadDim, kKvHeads, tokens, 1),
          "rotation", "keys are contiguous BF16 [128, heads, T] at positions [T]");
  launch_rotation<0, kKvHeads>(positions, frequencies, nullptr, &key, stream);
}

std::int32_t max_block_columns(std::int32_t query_heads, std::int32_t kv_heads) {
  if (vendored(query_heads, kv_heads)) {
    return 16;
  }
  if (query_heads != kQueryHeads || kv_heads != kKvHeads) {
    no_kernels("attention", query_heads, kv_heads);
  }
  return kMaxColumns;
}

std::size_t attention_workspace_bytes(std::int32_t query_heads, std::int32_t kv_heads,
                                      ninfer::ops::SwaContextExecutionEnvelope envelope, std::int32_t max_tokens,
                                      std::int32_t lanes) {
  if (vendored(query_heads, kv_heads)) {
    return ninfer::ops::swa_workspace_capacity_bytes(envelope, 1, max_tokens, lanes);
  }
  require(max_tokens >= 1 && max_tokens <= max_block_columns(query_heads, kv_heads) && lanes >= 1, "attention",
          "a lane's block is 1 to 8 columns at 16 query heads over 2 key heads");
  ninfer::WorkspaceLayoutBuilder layout;
  // The widest window, which an envelope alone does not name.
  (void)allocate_partials(layout, max_tokens, splits_of(envelope, 4096), lanes);
  return layout.peak_bytes(1);
}

void attend(const Tensor &query, const Tensor &key, const Tensor &value, const Tensor &positions,
            const Tensor &valid_columns, const Tensor &lanes, float scale, bool causal,
            const ninfer::CyclicKVCacheLayerView &cache,
            ninfer::ops::SwaContextExecutionEnvelope envelope, ninfer::WorkspaceArena &workspace, Tensor &out,
            cudaStream_t stream) {
  if (vendored(query.ne[1], key.ne[1])) {
    require(!causal, "attention", "32 query heads over 8 key heads attend a whole block, never a causal one");
    ninfer::ops::swa(query, key, value, positions, valid_columns, lanes, scale, cache, envelope, workspace, out,
                     stream);
    return;
  }
  if (query.ne[1] != kQueryHeads || key.ne[1] != kKvHeads) {
    no_kernels("attention", query.ne[1], key.ne[1]);
  }
  const std::int32_t tokens = query.ne[2];
  const std::int32_t batch = query.ne[3];
  require(tokens >= 1 && tokens <= kMaxColumns, "attention",
          "a lane's block is 1 to 8 columns at 16 query heads over 2 key heads");
  require(shaped(query, DType::BF16, window_kernels::kHeadDim, kQueryHeads, tokens, batch) &&
              shaped(out, DType::BF16, window_kernels::kHeadDim, kQueryHeads, tokens, batch) &&
              shaped(key, DType::BF16, window_kernels::kHeadDim, kKvHeads, tokens, batch) &&
              shaped(value, DType::BF16, window_kernels::kHeadDim, kKvHeads, tokens, batch) &&
              shaped(positions, DType::I32, tokens, batch, 1, 1) &&
              shaped(valid_columns, DType::I32, batch, 1, 1, 1) && shaped(lanes, DType::I32, batch, 1, 1, 1),
          "attention", "queries, keys and values are contiguous BF16 [128, heads, T, lanes]");
  require(is_window(cache, kKvHeads) && envelope.min_context <= envelope.max_context, "attention",
          "the window is a lane's 2 key heads of 128 over a power of two of positions");

  auto scope = workspace.scope();
  const std::int32_t splits = splits_of(envelope, cache.capacity);
  Partials partial = allocate_partials(workspace, tokens, splits, batch);
  const auto bf16 = [](const Tensor &t) { return static_cast<const __nv_bfloat16 *>(t.data); };
  const auto i32 = [](const Tensor &t) { return static_cast<const std::int32_t *>(t.data); };
  check(at_columns(tokens,
                   [&]<int Tokens>() {
                     return window_kernels::launch_attention<kQueryHeads, kKvHeads, Tokens>(
                         bf16(query), bf16(key), bf16(value), i32(positions), i32(valid_columns), i32(lanes),
                         bf16(cache.k), bf16(cache.v), static_cast<int>(cache.padded_capacity),
                         static_cast<int>(cache.capacity), static_cast<int>(envelope.max_context), splits, scale, causal, batch,
                         static_cast<__nv_bfloat16 *>(partial.acc.data), static_cast<float *>(partial.m.data),
                         static_cast<float *>(partial.l.data), static_cast<__nv_bfloat16 *>(out.data), stream);
                   }),
        "attention");
}

void append(const Tensor &key, const Tensor &value, const Tensor &positions, const Tensor &counts, const Tensor &lanes,
            ninfer::ops::KVCacheAppendPrefixExecutionEnvelope envelope, const ninfer::CyclicKVCacheLayerView &cache,
            cudaStream_t stream) {
  if (key.ne[1] == kVendoredKvHeads) {
    ninfer::ops::kv_cache_append_prefix(key, value, positions, counts, lanes, envelope, cache, stream);
    return;
  }
  if (key.ne[1] != kKvHeads) {
    no_kernels("append", 0, key.ne[1]);
  }
  const std::int32_t width = key.ne[2];
  const std::int32_t batch = key.ne[3];
  require(shaped(key, DType::BF16, window_kernels::kHeadDim, kKvHeads, width, batch) &&
              shaped(value, DType::BF16, window_kernels::kHeadDim, kKvHeads, width, batch) &&
              shaped(positions, DType::I32, width, batch, 1, 1) && shaped(counts, DType::I32, batch, 1, 1, 1) &&
              shaped(lanes, DType::I32, batch, 1, 1, 1),
          "append", "keys and values are contiguous BF16 [128, heads, T, lanes]");
  require(is_window(cache, kKvHeads) && envelope.min_count <= envelope.max_count &&
              envelope.max_count <= static_cast<std::uint32_t>(width) && envelope.max_count <= cache.capacity,
          "append", "a lane's columns, at most the window's positions, go into its 2 key heads of 128");
  if (envelope.max_count == 0) {
    return;
  }
  constexpr int kThreads = 256;
  const int runs = static_cast<int>(envelope.max_count) * kKvHeads * (window_kernels::kHeadDim / 16);
  window_append_kernel<<<dim3((runs + kThreads - 1) / kThreads, batch), kThreads, 0, stream>>>(
      static_cast<const __nv_bfloat16 *>(key.data), static_cast<const __nv_bfloat16 *>(value.data),
      static_cast<const std::int32_t *>(positions.data), static_cast<const std::int32_t *>(counts.data),
      static_cast<const std::int32_t *>(lanes.data), static_cast<__nv_bfloat16 *>(cache.k.data),
      static_cast<__nv_bfloat16 *>(cache.v.data), kKvHeads, static_cast<int>(envelope.min_count),
      static_cast<int>(envelope.max_count), width, static_cast<int>(cache.padded_capacity),
      static_cast<int>(cache.capacity));
  check(cudaGetLastError(), "append");
}

} // namespace ignis::dflash2
