// ignis kernel leaf: the chunk loop of an extended round's attention (kernel/src/extended_attention.h;
// spec #684, GitHub #687, #688) -- restated from the vendored wrapper, ours otherwise.
//
// Upstream: the reference, gpillon/ninfer, commit a00648cb828457986cf5b4b4f712b4cbcd7af0d1 (the
// commit kernel/vendor/manifest.json pins, ADR 0010), Apache-2.0 (kernel/vendor/LICENSE), restated
// and not changed: src/ops/wrapper/gqa_attention.cpp `launch_chunked_small_t` (per chunk of the
// small-T tile a workspace scope, the chunk's split capacity and allocate_small_t_workspace's three
// partial tensors in their order and shapes, then the launcher at the chunk's first column). Called
// and not copied: gqa_small_t_chunk_tokens, gqa_attention_split_capacity and
// gqa_attention_small_t_launch (src/ops/launcher/gqa_attention.h). Changed here: the loop runs at
// every lane count, one lane included, which the vendored resolver sends to its prompt route
// instead, and a chunk runs on ignis's route (kernel/src/hq_decode_attention.h `attend_chunk`) where
// the round takes it (kernel/NOTICE). GitHub #778: or the call runs on ignis's route in one pass
// (`attend_one_pass`), which is ours.
#include "extended_attention.h"

#include "hq_decode_attention.h"
#include "ignis_model.h"

#include "ops/launcher/gqa_attention.h"

#include <algorithm>

namespace ignis::extended_attention {

std::size_t workspace_bytes(Route route, ninfer::DType cache_dtype, ninfer::ops::GqaExecutionEnvelope envelope,
                            std::int32_t lanes, std::int32_t width) {
  if (route == Route::kOursOnePass) {
    return ignis_gqa_one_pass_workspace_bytes(cache_dtype, envelope, lanes, width);
  }
  const std::int32_t tile = ninfer::ops::detail::gqa_small_t_chunk_tokens(cache_dtype);
  return lanes == 1
             ? ninfer::ops::gqa_attention_workspace_capacity_bytes(kIgnisGqaQHeads, cache_dtype, envelope, 1, 1, tile)
             : ninfer::ops::gqa_attention_workspace_capacity_bytes(kIgnisGqaQHeads, cache_dtype, envelope, lanes,
                                                                   width, width);
}

std::size_t reserved_bytes(ninfer::DType cache_dtype, ninfer::ops::GqaExecutionEnvelope envelope,
                           std::int32_t extended_lanes, std::int32_t lanes, std::int32_t width, bool mixed) {
  constexpr std::size_t kAlign = 256;  // each group's span, as DeviceArena::alloc_bytes aligns it
  const auto aligned = [](std::size_t bytes) { return (bytes + kAlign - 1) / kAlign * kAlign; };
  const bool one_pass = ignis::hq_decode_attention::serves_one_pass(kIgnisGqaQHeads, width, cache_dtype, envelope);
  // An extended group of `e` lanes, on the larger of its routes.
  const auto extended = [&](std::int32_t e) {
    const std::size_t chunks = workspace_bytes(Route::kVendored, cache_dtype, envelope, e, width);
    return one_pass ? std::max(chunks, workspace_bytes(Route::kOursOnePass, cache_dtype, envelope, e, width)) : chunks;
  };
  std::size_t bytes = 0;
  for (std::int32_t e = 1; e <= extended_lanes; ++e) {
    bytes = std::max(bytes, extended(e));
  }
  if (mixed) {
    constexpr std::int32_t base_columns = IGNIS_BASE_SHAPE_DRAFT_TOKENS + 1;
    for (const auto &mix : round_layout::kMixTable) {
      const auto w = static_cast<std::int32_t>(mix[0]);
      const auto n = static_cast<std::int32_t>(mix[1]);
      if (w > extended_lanes || w + n > lanes) {
        continue;
      }
      const std::size_t base = ninfer::ops::gqa_attention_workspace_capacity_bytes(
          kIgnisGqaQHeads, cache_dtype, envelope, n, base_columns, base_columns);
      bytes = std::max(bytes, aligned(extended(w)) + aligned(base));
    }
  }
  return bytes;
}

void attend(Route route, const ninfer::Tensor &q, const ninfer::Tensor &k, const ninfer::Tensor &v,
            const ninfer::Tensor &positions, const ninfer::Tensor &valid_columns,
            const ninfer::Tensor &kv_table_rows, const ninfer::Tensor &gate, float scale,
            const ninfer::PagedKVBatchLayerView &cache, ninfer::ops::GqaExecutionEnvelope envelope,
            ninfer::WorkspaceArena &workspace, ninfer::Tensor &out, cudaStream_t stream) {
  const std::int32_t head_dim = q.ne[0];
  const std::int32_t q_heads = q.ne[1];
  const std::int32_t width = q.ne[2];
  const std::int32_t lanes = q.ne[3];
  if (route == Route::kOursOnePass) {
    auto scope = workspace.scope();
    const IgnisOnePassWorkspace partials = ignis_gqa_one_pass_workspace(
        workspace, width, lanes, ignis_gqa_one_pass_splits(cache.dtype, envelope, width));
    ignis::hq_decode_attention::attend_one_pass(q, k, v, positions, valid_columns, kv_table_rows, gate, scale, cache,
                                                envelope, partials, out, stream);
    return;
  }
  const std::int32_t tile = ninfer::ops::detail::gqa_small_t_chunk_tokens(cache.dtype);
  for (std::int32_t begin = 0; begin < width; begin += tile) {
    const std::int32_t count = std::min(tile, width - begin);
    auto chunk_scope = workspace.scope();
    const std::int32_t splits =
        ninfer::ops::detail::gqa_attention_split_capacity(q_heads, count, cache.dtype, envelope);
    ninfer::Tensor acc = workspace.alloc(ninfer::DType::BF16, {head_dim, q_heads, count, splits * lanes});
    ninfer::Tensor m = workspace.alloc(ninfer::DType::FP32, {q_heads, count, splits * lanes});
    ninfer::Tensor l = workspace.alloc(ninfer::DType::FP32, {q_heads, count, splits * lanes});
    if (route == Route::kOurs) {
      ignis::hq_decode_attention::attend_chunk(q, k, v, positions, valid_columns, kv_table_rows, gate, scale, cache,
                                               envelope, begin, count, acc, m, l, out, stream);
    } else {
      ninfer::ops::detail::gqa_attention_small_t_launch(q, k, v, positions, valid_columns, kv_table_rows, gate, scale,
                                                        cache, envelope, begin, count, acc, m, l, out, stream);
    }
  }
}

} // namespace ignis::extended_attention
