// ignis kernel leaf -- fn_indexer_select, the program's entry point to the Flash-Next QSA
// indexer (spec flash-next/04, GitHub #302, slice S3): OURS (ADR 0043). The projection runs on
// fn_linear; the stages (indexer.cu) append the call's keys to the lane's indexer section on every
// call -- a block key needs its tokens' raw keys, which exist only while their x passes through
// the projection, so the state is never skipped -- and select every row's tokens. A separate
// object from the stages, so the stage tests link without the program. indexer::run is the body
// on a section named directly (the benches' and tests' way in, without a seq pool).

#include "indexer.h"

#include "heads.h"

#include "ignis_fn_residual_tap.h"
#include "ignis_seq_internal.h"

namespace ignis::flash_next {

namespace indexer {

namespace {

// run's body: with `out`, select after the keys; without, the keys alone (run_keys).
int32_t keys_then_select(const Geometry &g, const Paged &paged, const Rope &rope, int32_t attn_ordinal,
                         const IndexerWeights &w, const Batch &batch, const void *x, Selection *out,
                         ninfer::DeviceArena &scratch, cudaStream_t stream) {
  namespace ix = indexer;
  if (const ix::Status st = ix::check_geometry(g)) {
    fn_set_error(st);
    return -1;
  }
  if (batch.verify != nullptr && batch.rows() > batch.verify->rows) {
    fn_set_error("fn_indexer_select: a verify call of " + std::to_string(batch.rows()) + " rows overruns its records' " +
                 std::to_string(batch.verify->rows));
    return -1;
  }
  auto scope = scratch.scope();
  const int32_t qk_cols = (g.indexer_heads + g.indexer_kv_heads) * g.indexer_head_dim;
  void *qk = scratch.alloc_bytes(static_cast<size_t>(batch.rows()) * qk_cols * sizeof(__nv_bfloat16)).data;
  // GitHub #838: a Qwen4-35B-A3B verify call past 8 rows in launches of 8, or (GitHub #983) in the one
  // launch of takes_verify_launch.
  if (fn_linear(w.qk_proj, x, batch.rows(), qk, false, scratch, stream, verify_launch_rows(g, batch)) != 0) return -1;
  // Test-only indexer tap (GitHub #950, kernel/include/ignis_fn_residual_tap.h): a prompt chunk's
  // projection of the armed layer is copied with its norms and rope; one flag load when disarmed.
  if (batch.lanes == 1 && batch.tokens > 1 && batch.verify == nullptr) {
    static_assert(sizeof(Rope) == 33 * sizeof(float), "the tap's rope: 32 inverse frequencies, then the factor");
    if (ignis_fn_indexer_tap_record(attn_ordinal, batch.max_visible - batch.rows(), batch.rows(), qk_cols, qk,
                                    w.q_norm, w.k_norm, reinterpret_cast<const float *>(&rope), stream) != 0) {
      fn_set_error(std::string("fn_indexer_select: ") + ignis_fn_residual_tap_last_error());
      return -1;
    }
  }
  // A verify call's raw keys: its tail and pooled blocks advance in place, and the commit rebuilds
  // the tail of the frontier it keeps from these (verify.h).
  if (batch.verify != nullptr) {
    const std::size_t element = 2;  // BF16
    const std::size_t key_bytes = static_cast<std::size_t>(g.indexer_kv_heads) * g.indexer_head_dim * element;
    const auto *keys = static_cast<const unsigned char *>(qk) +
                       static_cast<std::size_t>(g.indexer_heads) * g.indexer_head_dim * element;
    void *record = static_cast<unsigned char *>(batch.verify->indexer_keys) +
                   static_cast<std::size_t>(attn_ordinal) * batch.verify->indexer_layer_bytes;
    if (cudaMemcpy2DAsync(record, key_bytes, keys, static_cast<std::size_t>(qk_cols) * element, key_bytes,
                          static_cast<std::size_t>(batch.rows()), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
      fn_set_error(std::string("fn_indexer_select: recording the verify keys: ") +
                   cudaGetErrorString(cudaGetLastError()));
      return -1;
    }
  }

  ix::Status st = ix::append_keys(g, paged, rope, w.k_norm, batch, qk, stream);
  if (st == nullptr && out != nullptr) st = ix::select(g, paged, rope, w.q_norm, batch, qk, *out, scratch, stream);
  if (st != nullptr) {
    fn_set_error(st);
    return -1;
  }
  return 0;
}

}  // namespace

int32_t run(const Geometry &g, const Paged &paged, const Rope &rope, int32_t attn_ordinal, const IndexerWeights &w,
            const Batch &batch, const void *x, Selection &out, ninfer::DeviceArena &scratch, cudaStream_t stream) {
  return keys_then_select(g, paged, rope, attn_ordinal, w, batch, x, &out, scratch, stream);
}

int32_t run_keys(const Geometry &g, const Paged &paged, const Rope &rope, int32_t attn_ordinal, const IndexerWeights &w,
                 const Batch &batch, const void *x, ninfer::DeviceArena &scratch, cudaStream_t stream) {
  return keys_then_select(g, paged, rope, attn_ordinal, w, batch, x, nullptr, scratch, stream);
}

}  // namespace indexer

namespace {

// The load's checks before fn_indexer_select or fn_indexer_keys reads its section: true, or false
// with fn_set_error.
bool section_ready(const Context &ctx, int32_t attn_ordinal) {
  namespace ix = indexer;
  if (const ix::Status st = ix::check_geometry(ctx.g)) {
    fn_set_error(st);
    return false;
  }
  if (ctx.pool == nullptr || ctx.indexer == nullptr) {
    fn_set_error("fn_indexer_select: no seq pool or indexer sections");
    return false;
  }
  const IndexerLayerState &state = ctx.indexer[attn_ordinal];
  if (state.blocks_per_page != ix::kBlocksPerPage) {
    fn_set_error("fn_indexer_select: indexer pages hold 16 blocks of 4 tokens");
    return false;
  }
  return true;
}

}  // namespace

int32_t fn_indexer_select(const Context &ctx, int32_t attn_ordinal, const IndexerWeights &w,
                          const Batch &batch, const void *x, Selection &out,
                          ninfer::DeviceArena &scratch, cudaStream_t stream) {
  namespace ix = indexer;
  if (!section_ready(ctx, attn_ordinal)) return -1;
  return ix::run(ctx.g, ix::paged_of(ctx, attn_ordinal), ix::rope_from(ctx.rope), attn_ordinal, w, batch, x, out,
                 scratch, stream);
}

int32_t fn_indexer_keys(const Context &ctx, int32_t attn_ordinal, const IndexerWeights &w, const Batch &batch,
                        const void *x, ninfer::DeviceArena &scratch, cudaStream_t stream) {
  namespace ix = indexer;
  if (!section_ready(ctx, attn_ordinal)) return -1;
  return ix::run_keys(ctx.g, ix::paged_of(ctx, attn_ordinal), ix::rope_from(ctx.rope), attn_ordinal, w, batch, x,
                      scratch, stream);
}

namespace indexer {

Paged paged_of(const Context &ctx, int32_t attn_ordinal) {
  const IndexerLayerState &state = ctx.indexer[attn_ordinal];
  Paged paged;
  paged.block_tables = static_cast<const int32_t *>(ctx.pool->kv_pool.block_tables().data);
  paged.logical_pages = static_cast<int32_t>(ctx.pool->kv_pool.logical_page_capacity());
  paged.block_keys = static_cast<__nv_bfloat16 *>(state.block_keys);
  paged.tail_keys = static_cast<__nv_bfloat16 *>(state.tail_keys);
  paged.axis_records = state.axis_records;
  return paged;
}

}  // namespace indexer

std::size_t fn_indexer_select_scratch_bytes(const Geometry &g, int32_t rows, int32_t max_visible) {
  const std::size_t qk = static_cast<std::size_t>(rows) * (g.indexer_heads + g.indexer_kv_heads) *
                         g.indexer_head_dim * sizeof(__nv_bfloat16);
  return (qk + 255) / 256 * 256 + indexer::select_scratch_bytes(g, rows, max_visible);
}

}  // namespace ignis::flash_next
