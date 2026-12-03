// ignis kernel leaf: the launcher of the 27B's warp-specialized hq-e8-2b attention route in the
// decode and verify rounds, and the rule that picks it at a load -- an ADAPTED op (ADR 0051 tier
// 2; spec #570, GitHub #572; kernel/src/hq_decode_attention.h). The rule (switch_for_load, serves)
// is our own.
//
// The launch restates the vendored call it stands in for, so nothing above the kernel can tell the
// two apart. Upstream: the reference, gpillon/ninfer, commit
// a00648cb828457986cf5b4b4f712b4cbcd7af0d1 (the commit kernel/vendor/manifest.json pins, ADR
// 0010), Apache-2.0 (kernel/vendor/LICENSE), restated and not changed:
//   src/ops/wrapper/gqa_attention.cpp   gqa_attention's small-T branch: one workspace scope, the
//                                       split capacity, and allocate_small_t_workspace's three
//                                       partial tensors in its order and shapes;
//   src/ops/launcher/gqa_attention_decode.cu
//                                       gqa_attention_small_t_launch_for: the hq route's grid and
//                                       arguments (gqa_attention_decode_hq_routes.cuh), then the
//                                       reducer's launch, its block (kReduceBlock, 256), its chunk
//                                       (kDChunk, 64), its grid and its arguments.
// Called and not copied: gqa_attention_split_capacity and gqa_attention_resolve_route
// (ops/launcher/gqa_attention.h), and the reducer itself,
// gqa_attention_small_t_reduce_output_kernel (ops/kernel/gqa_attention_decode.cuh), instantiated
// here for the specializations the vendored launcher instantiates too, from the same header and for
// the same architectures. Changed here: the partials come from ignis's route
// (kernel/src/hq_decode_attention_ws.cu), not the vendored kernel.
//
// GitHub #688 (spec #684): `attend_chunk` restates, from the same commit, one chunk of the
// vendored chunked small-T route: gqa_attention_small_t_launch at a chunk's first column
// (ops/launcher/gqa_attention_decode.cu: the invocation's `full_width` the call's columns a lane,
// its `column_begin` the chunk's) and the launcher's reducer profile at that offset (`Offset` when
// the chunk starts past column 0). The loop over the chunks is kernel/src/extended_attention.cu.
//
// GitHub #778: `attend_one_pass` launches the one pass (kernel/src/hq_decode_onepass_ws.cu), then
// the same two reducers `attend_chunk` launches for the two chunks, at the same offsets.
#include "hq_decode_attention.h"

#include "process_environment.h"

#include "core/pdl.cuh"
#include "ops/kernel/gqa_attention_decode.cuh"
#include "ops/launcher/gqa_attention.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace ignis::hq_decode_attention {
namespace {

using ninfer::DType;
using ninfer::Tensor;
using ninfer::ops::Gqa27Geometry;
using ninfer::ops::kGqaHeadDim;

constexpr const char *kSwitch = "IGNIS_HQ_DECODE_ATTENTION";

void require(bool ok, const char *what) {
  if (!ok) throw std::invalid_argument(std::string("hq_decode_attention: ") + what);
}

bool shaped(const Tensor &t, DType dtype, std::int32_t n0, std::int32_t n1, std::int32_t n2,
            std::int32_t n3) {
  return t.data != nullptr && t.dtype == dtype && t.ne[0] == n0 && t.ne[1] == n1 && t.ne[2] == n2 &&
         t.ne[3] == n3 && t.is_contiguous();
}

// The vendored launcher's reducer launch for the 27B geometry over hq-e8-2b: kDChunk 64, no INT8
// scales, no column offset (the batch body's calls are one pass from column 0). GitHub #688: or a
// chunk of `width` columns of a call `full_width` columns a lane, from its `column_begin`
// (`Offset` past column 0), as the vendored launcher launches a chunk; a call from column 0 passes
// neither and launches as before.
template <bool MultiBatch, bool Masked, bool Offset = false>
cudaError_t reduce(const Tensor &acc, const Tensor &m, const Tensor &l, const Tensor &positions,
                   const std::int32_t *valid_columns, const Tensor &gate, std::int32_t width,
                   std::int32_t batch, std::int32_t splits, Tensor &out, cudaStream_t stream,
                   std::int32_t full_width = 0, std::int32_t column_begin = 0) {
  constexpr int kReduceBlock = 256;
  constexpr int kDChunk = 64;
  const dim3 grid(Gqa27Geometry::QHeads, (kGqaHeadDim + kDChunk - 1) / kDChunk, width * batch);
  return ninfer::pdl::launch_dependent(
      {grid, dim3(kReduceBlock), 0, stream},
      ninfer::ops::gqa_attention_small_t_reduce_output_kernel<Gqa27Geometry, kDChunk, false, MultiBatch,
                                                              Masked, Offset>,
      static_cast<const __nv_bfloat16 *>(acc.data), static_cast<const float *>(m.data),
      static_cast<const float *>(l.data), static_cast<const std::int32_t *>(positions.data),
      valid_columns, static_cast<const __nv_bfloat16 *>(gate.data), width,
      full_width == 0 ? width : full_width, column_begin, batch, splits, static_cast<__nv_bfloat16 *>(out.data));
}

// GitHub #688: the vendored launcher's reducer profile for a chunk at `column_begin` of a call
// `full_width` columns a lane: one lane or many, the dense mask or a lane's valid prefix.
template <bool Offset>
cudaError_t reduce_chunk(const Tensor &acc, const Tensor &m, const Tensor &l, const Tensor &positions,
                         const std::int32_t *masked, const Tensor &gate, std::int32_t count, std::int32_t batch,
                         std::int32_t splits, Tensor &out, cudaStream_t stream, std::int32_t full_width,
                         std::int32_t column_begin) {
  if (batch == 1 && masked == nullptr) {
    return reduce<false, false, Offset>(acc, m, l, positions, masked, gate, count, batch, splits, out, stream,
                                        full_width, column_begin);
  }
  if (batch == 1) {
    return reduce<false, true, Offset>(acc, m, l, positions, masked, gate, count, batch, splits, out, stream,
                                       full_width, column_begin);
  }
  if (masked == nullptr) {
    return reduce<true, false, Offset>(acc, m, l, positions, masked, gate, count, batch, splits, out, stream,
                                       full_width, column_begin);
  }
  return reduce<true, true, Offset>(acc, m, l, positions, masked, gate, count, batch, splits, out, stream,
                                    full_width, column_begin);
}

}  // namespace

Switch switch_for_load() { return ignis::route_switch(kSwitch); }

bool serves(std::int32_t q_heads, std::int32_t width, std::int32_t batch, DType cache_dtype,
            ninfer::ops::GqaExecutionEnvelope envelope) {
  return q_heads == Gqa27Geometry::QHeads && cache_dtype == DType::U8 &&
         ninfer::ops::detail::gqa_attention_resolve_route(q_heads, width, batch, cache_dtype, envelope) ==
             ninfer::ops::detail::GqaAttentionRoute::SmallT;
}

bool serves_chunked(std::int32_t q_heads, std::int32_t width, DType cache_dtype) {
  const std::int32_t tile = ninfer::ops::detail::gqa_small_t_chunk_tokens(cache_dtype);
  return q_heads == Gqa27Geometry::QHeads && cache_dtype == DType::U8 && width > tile && width <= 2 * tile;
}

void attend(const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &positions,
            const Tensor &valid_columns, const Tensor &kv_table_rows, const Tensor &gate, float scale,
            const ninfer::PagedKVBatchLayerView &cache, ninfer::ops::GqaExecutionEnvelope envelope,
            ninfer::WorkspaceArena &workspace, Tensor &out, cudaStream_t stream) {
  constexpr std::int32_t kQHeads = Gqa27Geometry::QHeads;
  constexpr std::int32_t kKvHeads = Gqa27Geometry::KVHeads;
  const std::int32_t width = q.ne[2];
  const std::int32_t batch = q.ne[3];
  require(serves(q.ne[1], width, batch, cache.dtype, envelope),
          "a call of the 27B's 24 query heads over hq-e8-2b on the small-T route (1..8 columns a lane)");
  require(shaped(q, DType::BF16, kGqaHeadDim, kQHeads, width, batch), "q is BF16 [256, 24, W, B]");
  require(shaped(k, DType::BF16, kGqaHeadDim, kKvHeads, width, batch), "k is BF16 [256, 4, W, B]");
  require(shaped(v, DType::BF16, kGqaHeadDim, kKvHeads, width, batch), "v is BF16 [256, 4, W, B]");
  require(shaped(out, DType::BF16, kGqaHeadDim, kQHeads, width, batch), "out is BF16 [256, 24, W, B]");
  require(shaped(gate, DType::BF16, kGqaHeadDim, kQHeads, width, batch), "gate is BF16 [256, 24, W, B]");
  require(shaped(positions, DType::I32, width, batch, 1, 1), "positions are I32 [W, B]");
  require(shaped(kv_table_rows, DType::I32, batch, 1, 1, 1), "the table rows are I32 [B]");
  require(valid_columns.data == nullptr || shaped(valid_columns, DType::I32, batch, 1, 1, 1),
          "the valid columns are empty or I32 [B]");
  require(cache.block_tables.data != nullptr && cache.block_tables.dtype == DType::I32,
          "the cache's block tables are I32");

  auto scope = workspace.scope();
  const std::int32_t splits =
      ninfer::ops::detail::gqa_attention_split_capacity(kQHeads, width, cache.dtype, envelope);
  Tensor acc = workspace.alloc(DType::BF16, {kGqaHeadDim, kQHeads, width, splits * batch});
  Tensor m = workspace.alloc(DType::FP32, {kQHeads, width, splits * batch});
  Tensor l = workspace.alloc(DType::FP32, {kQHeads, width, splits * batch});

  const auto *masked = static_cast<const std::int32_t *>(valid_columns.data);
  PartialLaunch launch;
  launch.grid = dim3(kKvHeads, splits, batch);
  launch.q = static_cast<const __nv_bfloat16 *>(q.data);
  launch.k = static_cast<const __nv_bfloat16 *>(k.data);
  launch.v = static_cast<const __nv_bfloat16 *>(v.data);
  launch.positions = static_cast<const std::int32_t *>(positions.data);
  launch.codes_k = static_cast<std::uint8_t *>(cache.k_pages.data);
  launch.codes_v = static_cast<std::uint8_t *>(cache.v_pages.data);
  launch.meta_k = static_cast<std::uint8_t *>(cache.k_scale_pages.data);
  launch.meta_v = static_cast<std::uint8_t *>(cache.v_scale_pages.data);
  launch.residual_k = static_cast<__nv_bfloat16 *>(cache.residual_k.data);
  launch.residual_v = static_cast<__nv_bfloat16 *>(cache.residual_v.data);
  launch.ring_valid = static_cast<std::uint32_t *>(cache.ring_valid.data);
  launch.block_tables = static_cast<const std::int32_t *>(cache.block_tables.data);
  launch.valid_columns = masked;
  launch.table_rows = static_cast<const std::int32_t *>(kv_table_rows.data);
  launch.table_stride = cache.block_tables.ne[0];
  launch.tokens = width;
  launch.full_width = width;
  launch.column_begin = 0;
  launch.logical_capacity = static_cast<std::int32_t>(envelope.max_visible_keys);
  launch.scale = scale;
  launch.partial_acc = static_cast<__nv_bfloat16 *>(acc.data);
  launch.partial_m = static_cast<float *>(m.data);
  launch.partial_l = static_cast<float *>(l.data);
  launch_partials(launch, stream);

  // The vendored launcher's profile: one lane or many, the dense mask or a lane's valid prefix.
  cudaError_t err = cudaSuccess;
  if (batch == 1 && masked == nullptr) {
    err = reduce<false, false>(acc, m, l, positions, masked, gate, width, batch, splits, out, stream);
  } else if (batch == 1) {
    err = reduce<false, true>(acc, m, l, positions, masked, gate, width, batch, splits, out, stream);
  } else if (masked == nullptr) {
    err = reduce<true, false>(acc, m, l, positions, masked, gate, width, batch, splits, out, stream);
  } else {
    err = reduce<true, true>(acc, m, l, positions, masked, gate, width, batch, splits, out, stream);
  }
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    throw std::runtime_error(std::string("hq_decode_attention: the reducer's launch: ") +
                             cudaGetErrorString(err));
  }
}

void attend_chunk(const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &positions,
                  const Tensor &valid_columns, const Tensor &kv_table_rows, const Tensor &gate, float scale,
                  const ninfer::PagedKVBatchLayerView &cache, ninfer::ops::GqaExecutionEnvelope envelope,
                  std::int32_t column_begin, std::int32_t count, Tensor &acc, Tensor &m, Tensor &l, Tensor &out,
                  cudaStream_t stream) {
  constexpr std::int32_t kQHeads = Gqa27Geometry::QHeads;
  constexpr std::int32_t kKvHeads = Gqa27Geometry::KVHeads;
  const std::int32_t width = q.ne[2];
  const std::int32_t batch = q.ne[3];
  require(serves_chunked(q.ne[1], width, cache.dtype),
          "a call of the 27B's 24 query heads over hq-e8-2b at 9..16 columns a lane");
  require(column_begin >= 0 && count >= 1 &&
              count <= ninfer::ops::detail::gqa_small_t_chunk_tokens(cache.dtype) && column_begin + count <= width,
          "a chunk of at most the small-T tile's columns inside the call");
  require(shaped(q, DType::BF16, kGqaHeadDim, kQHeads, width, batch), "q is BF16 [256, 24, W, B]");
  require(shaped(k, DType::BF16, kGqaHeadDim, kKvHeads, width, batch), "k is BF16 [256, 4, W, B]");
  require(shaped(v, DType::BF16, kGqaHeadDim, kKvHeads, width, batch), "v is BF16 [256, 4, W, B]");
  require(shaped(out, DType::BF16, kGqaHeadDim, kQHeads, width, batch), "out is BF16 [256, 24, W, B]");
  require(shaped(gate, DType::BF16, kGqaHeadDim, kQHeads, width, batch), "gate is BF16 [256, 24, W, B]");
  require(shaped(positions, DType::I32, width, batch, 1, 1), "positions are I32 [W, B]");
  require(shaped(kv_table_rows, DType::I32, batch, 1, 1, 1), "the table rows are I32 [B]");
  require(valid_columns.data == nullptr || shaped(valid_columns, DType::I32, batch, 1, 1, 1),
          "the valid columns are empty or I32 [B]");
  require(cache.block_tables.data != nullptr && cache.block_tables.dtype == DType::I32,
          "the cache's block tables are I32");
  const std::int32_t splits =
      ninfer::ops::detail::gqa_attention_split_capacity(kQHeads, count, cache.dtype, envelope);
  require(shaped(acc, DType::BF16, kGqaHeadDim, kQHeads, count, splits * batch) &&
              shaped(m, DType::FP32, kQHeads, count, splits * batch, 1) &&
              shaped(l, DType::FP32, kQHeads, count, splits * batch, 1),
          "the chunk's partials are BF16 [256, 24, C, S * B] and FP32 [24, C, S * B] at its split capacity");

  const auto *masked = static_cast<const std::int32_t *>(valid_columns.data);
  PartialLaunch launch;
  launch.grid = dim3(kKvHeads, splits, batch);
  launch.q = static_cast<const __nv_bfloat16 *>(q.data);
  launch.k = static_cast<const __nv_bfloat16 *>(k.data);
  launch.v = static_cast<const __nv_bfloat16 *>(v.data);
  launch.positions = static_cast<const std::int32_t *>(positions.data);
  launch.codes_k = static_cast<std::uint8_t *>(cache.k_pages.data);
  launch.codes_v = static_cast<std::uint8_t *>(cache.v_pages.data);
  launch.meta_k = static_cast<std::uint8_t *>(cache.k_scale_pages.data);
  launch.meta_v = static_cast<std::uint8_t *>(cache.v_scale_pages.data);
  launch.residual_k = static_cast<__nv_bfloat16 *>(cache.residual_k.data);
  launch.residual_v = static_cast<__nv_bfloat16 *>(cache.residual_v.data);
  launch.ring_valid = static_cast<std::uint32_t *>(cache.ring_valid.data);
  launch.block_tables = static_cast<const std::int32_t *>(cache.block_tables.data);
  launch.valid_columns = masked;
  launch.table_rows = static_cast<const std::int32_t *>(kv_table_rows.data);
  launch.table_stride = cache.block_tables.ne[0];
  launch.tokens = count;
  launch.full_width = width;
  launch.column_begin = column_begin;
  launch.logical_capacity = static_cast<std::int32_t>(envelope.max_visible_keys);
  launch.scale = scale;
  launch.partial_acc = static_cast<__nv_bfloat16 *>(acc.data);
  launch.partial_m = static_cast<float *>(m.data);
  launch.partial_l = static_cast<float *>(l.data);
  launch_partials(launch, stream);

  const cudaError_t err =
      column_begin == 0
          ? reduce_chunk<false>(acc, m, l, positions, masked, gate, count, batch, splits, out, stream, width, 0)
          : reduce_chunk<true>(acc, m, l, positions, masked, gate, count, batch, splits, out, stream, width,
                               column_begin);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    throw std::runtime_error(std::string("hq_decode_attention: the chunk's reducer launch: ") +
                             cudaGetErrorString(err));
  }
}

bool serves_one_pass(std::int32_t q_heads, std::int32_t width, DType cache_dtype,
                     ninfer::ops::GqaExecutionEnvelope envelope) {
  return serves_chunked(q_heads, width, cache_dtype) && ignis_gqa_one_pass_splits(cache_dtype, envelope, width) > 0;
}

void attend_one_pass(const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &positions,
                     const Tensor &valid_columns, const Tensor &kv_table_rows, const Tensor &gate, float scale,
                     const ninfer::PagedKVBatchLayerView &cache, ninfer::ops::GqaExecutionEnvelope envelope,
                     const IgnisOnePassWorkspace &partials, Tensor &out, cudaStream_t stream) {
  constexpr std::int32_t kQHeads = Gqa27Geometry::QHeads;
  constexpr std::int32_t kKvHeads = Gqa27Geometry::KVHeads;
  constexpr std::int32_t kTile = kIgnisOnePassBandColumns;
  const std::int32_t width = q.ne[2];
  const std::int32_t batch = q.ne[3];
  require(q.ne[1] == kQHeads && cache.dtype == DType::U8 &&
              ninfer::ops::detail::gqa_small_t_chunk_tokens(cache.dtype) == kTile,
          "a call of the 27B's 24 query heads over hq-e8-2b");
  require(serves_one_pass(q.ne[1], width, cache.dtype, envelope),
          "a call of 9..16 columns a lane whose two chunks share their split capacity");
  require(shaped(q, DType::BF16, kGqaHeadDim, kQHeads, width, batch), "q is BF16 [256, 24, W, B]");
  require(shaped(k, DType::BF16, kGqaHeadDim, kKvHeads, width, batch), "k is BF16 [256, 4, W, B]");
  require(shaped(v, DType::BF16, kGqaHeadDim, kKvHeads, width, batch), "v is BF16 [256, 4, W, B]");
  require(shaped(out, DType::BF16, kGqaHeadDim, kQHeads, width, batch), "out is BF16 [256, 24, W, B]");
  require(shaped(gate, DType::BF16, kGqaHeadDim, kQHeads, width, batch), "gate is BF16 [256, 24, W, B]");
  require(shaped(positions, DType::I32, width, batch, 1, 1), "positions are I32 [W, B]");
  require(shaped(kv_table_rows, DType::I32, batch, 1, 1, 1), "the table rows are I32 [B]");
  require(valid_columns.data == nullptr || shaped(valid_columns, DType::I32, batch, 1, 1, 1),
          "the valid columns are empty or I32 [B]");
  require(cache.block_tables.data != nullptr && cache.block_tables.dtype == DType::I32,
          "the cache's block tables are I32");
  const std::int32_t splits = ignis_gqa_one_pass_splits(cache.dtype, envelope, width);
  for (std::int32_t c = 0; c < 2; ++c) {
    const std::int32_t count = c == 0 ? kTile : width - kTile;
    require(shaped(partials.acc[c], DType::BF16, kGqaHeadDim, kQHeads, count, splits * batch) &&
                shaped(partials.m[c], DType::FP32, kQHeads, count, splits * batch, 1) &&
                shaped(partials.l[c], DType::FP32, kQHeads, count, splits * batch, 1),
            "each chunk's partials are BF16 [256, 24, C, S * B] and FP32 [24, C, S * B] at the split capacity");
  }
  require(shaped(partials.band_rows, DType::BF16, kGqaHeadDim, kTile, kKvHeads, 2 * batch) &&
              shaped(partials.band_valid, DType::I32, batch, 1, 1, 1),
          "the band is BF16 [256, 8, 4, 2 * B] and I32 [B]");

  const auto *masked = static_cast<const std::int32_t *>(valid_columns.data);
  OnePassLaunch launch;
  launch.grid = dim3(kKvHeads, splits, batch);
  launch.q = static_cast<const __nv_bfloat16 *>(q.data);
  launch.k = static_cast<const __nv_bfloat16 *>(k.data);
  launch.v = static_cast<const __nv_bfloat16 *>(v.data);
  launch.positions = static_cast<const std::int32_t *>(positions.data);
  launch.codes_k = static_cast<std::uint8_t *>(cache.k_pages.data);
  launch.codes_v = static_cast<std::uint8_t *>(cache.v_pages.data);
  launch.meta_k = static_cast<std::uint8_t *>(cache.k_scale_pages.data);
  launch.meta_v = static_cast<std::uint8_t *>(cache.v_scale_pages.data);
  launch.residual_k = static_cast<__nv_bfloat16 *>(cache.residual_k.data);
  launch.residual_v = static_cast<__nv_bfloat16 *>(cache.residual_v.data);
  launch.ring_valid = static_cast<std::uint32_t *>(cache.ring_valid.data);
  launch.block_tables = static_cast<const std::int32_t *>(cache.block_tables.data);
  launch.valid_columns = masked;
  launch.table_rows = static_cast<const std::int32_t *>(kv_table_rows.data);
  launch.table_stride = cache.block_tables.ne[0];
  launch.full_width = width;
  launch.logical_capacity = static_cast<std::int32_t>(envelope.max_visible_keys);
  launch.scale = scale;
  launch.band_rows = static_cast<__nv_bfloat16 *>(partials.band_rows.data);
  launch.band_valid = static_cast<std::uint32_t *>(partials.band_valid.data);
  for (std::int32_t c = 0; c < 2; ++c) {
    launch.partial_acc[c] = static_cast<__nv_bfloat16 *>(partials.acc[c].data);
    launch.partial_m[c] = static_cast<float *>(partials.m[c].data);
    launch.partial_l[c] = static_cast<float *>(partials.l[c].data);
  }
  launch_one_pass(launch, stream);

  // Each chunk's reducer, as `attend_chunk` launches it at the chunk's offset.
  cudaError_t err = reduce_chunk<false>(partials.acc[0], partials.m[0], partials.l[0], positions, masked, gate,
                                        kTile, batch, splits, out, stream, width, 0);
  if (err == cudaSuccess) {
    err = reduce_chunk<true>(partials.acc[1], partials.m[1], partials.l[1], positions, masked, gate, width - kTile,
                             batch, splits, out, stream, width, kTile);
  }
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    throw std::runtime_error(std::string("hq_decode_attention: the one pass's reducer launch: ") +
                             cudaGetErrorString(err));
  }
}

} // namespace ignis::hq_decode_attention
