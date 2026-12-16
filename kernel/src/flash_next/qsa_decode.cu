// ignis kernel leaf -- the Flash-Next decode round's QSA half (OURS, ADR 0043). See qsa_decode.h
// for the route and why its bits are today's. No kernel of its own: the indexer's stages
// (indexer.cu), the attention's (qsa.cu, qsa_sparse.cu) and the FP8 linear, in qsa::run's order
// on the layer's stream but for the indexer (fork) and the K/V append (post).

#include "qsa_decode.h"

#include "ignis_fp8_linear.h"
#include "ignis_seq.h"

#include <cuda_bf16.h>

#include <exception>
#include <string>

namespace ignis::flash_next {

namespace qsa {

namespace {

namespace ix = ignis::flash_next::indexer;

constexpr std::size_t aligned(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

// The indexer's buffers of a decode call, as indexer::run takes them at its one wave: the
// projection, the queries, the scores.
std::size_t qk_bytes(const Geometry &g, int32_t rows) {
  return aligned(static_cast<std::size_t>(rows) * (g.indexer_heads + g.indexer_kv_heads) * g.indexer_head_dim *
                 sizeof(__nv_bfloat16));
}
std::size_t query_bytes(const Geometry &g, int32_t rows) {
  return aligned(static_cast<std::size_t>(rows) * g.indexer_heads * g.indexer_head_dim * sizeof(__nv_bfloat16));
}
std::size_t score_bytes(int32_t rows, int32_t max_visible) {
  return aligned(static_cast<std::size_t>(rows) * static_cast<std::size_t>(max_visible / ix::kCompress) * sizeof(float));
}

// FP8 row-scale, or (GitHub #881) the six-bit form; q, k and v in one of them (groupable).
bool fp8_shaped(const Linear &l, int32_t rows, int32_t cols) {
  return l.data != nullptr && (l.format == WeightFormat::Fp8RowScale || l.format == WeightFormat::F6RowScale) &&
         l.rows == rows && l.cols == cols;
}

const char *last_cuda_error() { return cudaGetErrorString(cudaGetLastError()); }

// The half's terms but for the call's shape (decode_half_admits, verify_half_admits).
bool half_fits(const Geometry &g, const Kv &kv, const QsaWeights &w, const Batch &batch) {
  return check_geometry(g) == nullptr && sparse::check_geometry(g) == nullptr && ix::check_geometry(g) == nullptr &&
         kv.kv_format == IGNIS_KV_FORMAT_HQ_E8_2B && kv.k != nullptr && kv.v != nullptr && kv.k_meta != nullptr &&
         kv.v_meta != nullptr && kv.block_tables != nullptr && kv.logical_pages > 0 && kv.slots > 0 &&
         (kv.residual_k == nullptr) == (kv.ring == nullptr) && (kv.residual_k == nullptr) == (kv.residual_v == nullptr) &&
         batch.lanes >= 1 && batch.lanes <= kMaxDecodeLanes &&
         batch.slots != nullptr && batch.positions != nullptr && batch.rope_positions == nullptr &&
         batch.max_visible > g.dense_threshold() && batch.rows() <= IGNIS_FP8_GEMV_MAX_TOKENS &&
         fp8_shaped(w.q_proj, q_proj_width(g.q_heads), g.hidden) && fp8_shaped(w.k_proj, kKvWidth, g.hidden) &&
         fp8_shaped(w.v_proj, kKvWidth, g.hidden) && groupable({&w.q_proj, &w.k_proj, &w.v_proj}) &&
         w.o_proj.data != nullptr && w.o_proj.rows == g.hidden &&
         w.o_proj.cols == out_width(g.q_heads) && w.q_norm != nullptr &&
         w.k_norm != nullptr && w.indexer.qk_proj.data != nullptr && w.indexer.q_norm != nullptr &&
         w.indexer.k_norm != nullptr &&
         qk_bytes(g, batch.rows()) + query_bytes(g, batch.rows()) + score_bytes(batch.rows(), batch.max_visible) <=
             2 * aligned(sparse::listed_hq_bytes(g, batch.rows()));
}

}  // namespace

bool decode_half_admits(const Geometry &g, const Kv &kv, const QsaWeights &w, const Batch &batch) {
  return batch.verify == nullptr && batch.tokens == 1 && half_fits(g, kv, w, batch);
}

bool verify_half_admits(const Geometry &g, const Kv &kv, const QsaWeights &w, const Batch &batch) {
  return batch.verify != nullptr && batch.verify->indexer_keys != nullptr && batch.tokens >= 2 &&
         batch.rows() <= batch.verify->rows && half_fits(g, kv, w, batch);
}

int32_t run_decode(const Geometry &g, const Kv &kv, const indexer::Paged &paged, const indexer::Rope &rope,
                   const QsaWeights &w, const Batch &batch, const void *x, const Selection &selection, void *y,
                   ninfer::DeviceArena &scratch, cudaStream_t stream, const SideBranch &side,
                   const DecodeRoute &route, int32_t attn_ordinal) {
  // Once anything is forked, the side branch holds work the stream has not waited for: every
  // return after that joins it first.
  bool side_open = false;
  const auto join_side_branch = [&]() {
    if (!side_open) return true;
    side_open = false;
    return cudaEventRecord(side.join, side.stream) == cudaSuccess && cudaStreamWaitEvent(stream, side.join, 0) == cudaSuccess;
  };
  const auto fail = [&](const std::string &what) {
    (void)join_side_branch();
    fn_set_error("qsa decode half: " + what);
    return -1;
  };
  const auto fork_side = [&]() {
    if (cudaEventRecord(side.fork, stream) != cudaSuccess || cudaStreamWaitEvent(side.stream, side.fork, 0) != cudaSuccess) {
      return false;
    }
    side_open = true;
    return true;
  };
  if ((route.fork || route.post) && (side.stream == nullptr || side.fork == nullptr || side.join == nullptr)) {
    return fail("the route needs the side branch");
  }
  if (!decode_half_admits(g, kv, w, batch) && !verify_half_admits(g, kv, w, batch)) {
    return fail("a call of 1.." + std::to_string(kMaxDecodeLanes) +
                " lanes of one token, or a verify call's columns with its records, past dense_threshold(), no span "
                "axes, hq-e8-2b K/V and FP8 q/k/v only");
  }
  if (batch.verify != nullptr && attn_ordinal < 0) return fail("a verify call names its attention layer");
  if (selection.dense || selection.tokens == nullptr || selection.counts == nullptr || x == nullptr || y == nullptr ||
      paged.block_tables == nullptr || paged.block_keys == nullptr || paged.tail_keys == nullptr) {
    return fail("a dense selection, or null activations, lists or indexer section");
  }
  const int32_t q_width = q_proj_width(g.q_heads), o_width = out_width(g.q_heads);
  const int32_t rows = batch.rows();
  const int32_t max_blocks = batch.max_visible / ix::kCompress;

  try {
    auto scope = scratch.scope();
    const auto r = static_cast<std::size_t>(rows);
    // qsa::run's buffers in its order, and the indexer's (indexer::run's) inside the decoded rows'
    // region: the hq rows write it only after the selection's join (decode_half_admits: it fits).
    auto *qg = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(r * q_width * sizeof(__nv_bfloat16)).data);
    auto *k = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(r * kKvWidth * sizeof(__nv_bfloat16)).data);
    auto *v = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(r * kKvWidth * sizeof(__nv_bfloat16)).data);
    auto *q = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(r * o_width * sizeof(__nv_bfloat16)).data);
    auto *out = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(r * o_width * sizeof(__nv_bfloat16)).data);
    const std::size_t listed = sparse::listed_hq_bytes(g, rows);
    auto *kd = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(listed).data);
    auto *vd = static_cast<__nv_bfloat16 *>(scratch.alloc_bytes(listed).data);
    const std::size_t partials = sparse::partial_bytes(g, rows);
    void *partial = partials == 0 ? nullptr : scratch.alloc_bytes(partials).data;
    unsigned char *region = reinterpret_cast<unsigned char *>(kd);
    void *qk = region;
    auto *iq = reinterpret_cast<__nv_bfloat16 *>(region + qk_bytes(g, rows));
    auto *scores = reinterpret_cast<float *>(region + qk_bytes(g, rows) + query_bytes(g, rows));

    // The indexer: indexer::run's stages at a decode call's one wave, on the side branch with fork,
    // the selection's join recorded at its end.
    cudaStream_t ix_stream = stream;
    if (route.fork) {
      if (!fork_side()) return fail(std::string("the indexer's fork: ") + last_cuda_error());
      ix_stream = side.stream;
    }
    if (fn_linear(w.indexer.qk_proj, x, rows, qk, false, scratch, ix_stream) != 0) return fail(fn_last_error());
    // A verify call's raw keys, copied out as indexer::run copies them (the commit rebuilds the tail
    // of the frontier it keeps from these, verify.h).
    const std::size_t head = static_cast<std::size_t>(g.indexer_heads) * g.indexer_head_dim;
    void *record = batch.verify == nullptr ? nullptr
                                           : static_cast<unsigned char *>(batch.verify->indexer_keys) +
                                                 static_cast<std::size_t>(attn_ordinal) * batch.verify->indexer_layer_bytes;
    const bool chain = route.chain && ix::round_keys_admits(batch);
    if (record != nullptr && !chain) {
      const std::size_t head_bytes = static_cast<std::size_t>(g.indexer_head_dim) * 2;
      const std::size_t key_bytes = static_cast<std::size_t>(g.indexer_kv_heads) * head_bytes;
      const std::size_t qk_pitch = static_cast<std::size_t>(g.indexer_heads + g.indexer_kv_heads) * head_bytes;
      const auto *keys = static_cast<const unsigned char *>(qk) + static_cast<std::size_t>(g.indexer_heads) * head_bytes;
      if (cudaMemcpy2DAsync(record, key_bytes, keys, qk_pitch, key_bytes, r, cudaMemcpyDeviceToDevice, ix_stream) !=
          cudaSuccess) {
        return fail(std::string("recording the verify keys: ") + last_cuda_error());
      }
    }
    ix::Status ist = chain ? ix::round_keys(g, paged, rope, w.indexer.q_norm, w.indexer.k_norm, batch, qk, iq, record,
                                            ix_stream, true)
                           : ix::append_keys(g, paged, rope, w.indexer.k_norm, batch, qk, ix_stream);
    // The selection: a decode call's rows in one wave, a verify call's lane by lane, as
    // indexer::select waves them (a score tile shares one lane's keys).
    const int32_t span = batch.tokens == 1 ? rows : batch.tokens;
    for (int32_t first = 0; ist == nullptr && first < rows; first += span) {
      if (!chain) ist = ix::prepare_queries(g, rope, w.indexer.q_norm, batch, first, span, qk, iq, ix_stream);
      const __nv_bfloat16 *wave_q = chain ? iq + static_cast<std::size_t>(first) * head : iq;
      if (ist == nullptr) {
        ist = ix::score(g, paged, batch, first, span, wave_q, max_blocks, scores, max_blocks, ix_stream, ix::kScoreTilePlan,
                        chain);
      }
      if (ist == nullptr) {
        ist = ix::select_blocks(g, batch, first, span, scores, max_blocks, selection.tokens, selection.counts, ix_stream,
                                nullptr, chain, route.select_once);
      }
    }
    if (ist != nullptr) return fail(ist);
    if (route.fork && cudaEventRecord(side.join, side.stream) != cudaSuccess) {
      return fail(std::string("the selection's join: ") + last_cuda_error());
    }

    // q, k and v in one grouped launch (qsa::run's fused route, whose bits are the separate GEMVs'),
    // and their norms and rope.
    const ignis_fp8_segment segments[3] = {{w.q_proj.data, static_cast<uint32_t>(q_width), qg},
                                           {w.k_proj.data, static_cast<uint32_t>(kKvWidth), k},
                                           {w.v_proj.data, static_cast<uint32_t>(kKvWidth), v}};
    if (fn_linear_grouped(segments, 3, g.hidden, x, rows, stream, 0, w.q_proj.format) != 0) {
      return fail(std::string("the grouped projections: ") + fn_last_error());
    }
    if (const Status st = prepare(g, rope, w.q_norm, w.k_norm, batch, qg, q, k, stream, route.chain)) return fail(st);
    if (route.fork) {
      if (cudaStreamWaitEvent(stream, side.join, 0) != cudaSuccess) {
        return fail(std::string("the selection's join: ") + last_cuda_error());
      }
      side_open = false;  // the branch holds nothing more
    }

    // The rows the selection lists, decoded before the append (#258), as qsa::run decodes them.
    sparse::HqSource src;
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
    sparse::KvSource source;
    const bool gated = sparse::splits_for(g, rows) > 1;
    const bool listed_in_attend = rows <= route.listed_rows && gated && sparse::listed_hq_admits(g, batch);
    if (listed_in_attend) {
      if (const sparse::Status st = sparse::attend_listed_hq(g, src, batch, q, selection, out, partial, stream, qg)) {
        return fail(st);
      }
    } else if (const sparse::Status st = sparse::decode_listed_hq(g, src, batch, selection, kd, vd, &source, stream)) {
      return fail(st);
    }
    // The append: after the rows, beside the attention with post.
    if (route.post) {
      if (!fork_side()) return fail(std::string("the append's fork: ") + last_cuda_error());
      if (const Status st = append(g, kv, batch, k, v, side.stream)) return fail(st);
    } else if (const Status st = append(g, kv, batch, k, v, stream)) {
      return fail(st);
    }
    // The attention, the gate in its split combine (qsa::run's fused route), o_proj.
    if (listed_in_attend) {
      // Done above, before the append, which then runs beside o_proj.
    } else if (const sparse::Status st =
            sparse::attend(g, source, batch, q, selection, out, partial, stream, gated ? qg : nullptr,
                           route.chain && route.post)) {
      return fail(st);
    }
    if (!gated) {
      if (const Status st = gate(g, batch, qg, out, stream)) return fail(st);
    }
    if (fn_linear(w.o_proj, out, rows, y, false, scratch, stream) != 0) return fail(fn_last_error());
    if (!join_side_branch()) {
      fn_set_error(std::string("qsa decode half: the branch's join: ") + last_cuda_error());
      return -1;
    }
    return 0;
  } catch (const std::exception &e) {
    return fail(e.what());
  }
}

}  // namespace qsa

bool fn_qsa_decode_half_admits(const Context &ctx, int32_t attn_ordinal, const QsaWeights &w, const Batch &batch) {
  if (ctx.indexer == nullptr || ctx.indexer[attn_ordinal].blocks_per_page != indexer::kBlocksPerPage) {
    return false;
  }
  qsa::Kv kv;
  return qsa::pool_kv(ctx, attn_ordinal, &kv).empty() &&
         (qsa::decode_half_admits(ctx.g, kv, w, batch) || qsa::verify_half_admits(ctx.g, kv, w, batch));
}

int32_t fn_qsa_decode_half(const Context &ctx, int32_t attn_ordinal, const QsaWeights &w, const Batch &batch,
                           const void *x, const Selection &selection, void *y, ninfer::DeviceArena &scratch,
                           cudaStream_t stream, const SideBranch &side) {
  if (ctx.indexer == nullptr) {
    fn_set_error("fn_qsa_decode_half: no indexer sections");
    return -1;
  }
  qsa::Kv kv;
  if (const std::string why = qsa::pool_kv(ctx, attn_ordinal, &kv); !why.empty()) {
    fn_set_error("fn_qsa_decode_half: " + why);
    return -1;
  }
  qsa::DecodeRoute route;
  route.fork = route.post = side.stream != nullptr;
  return qsa::run_decode(ctx.g, kv, indexer::paged_of(ctx, attn_ordinal), indexer::rope_from(ctx.rope), w, batch, x,
                         selection, y, scratch, stream, side, route, attn_ordinal);
}

}  // namespace ignis::flash_next
