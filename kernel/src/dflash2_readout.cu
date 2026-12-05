// ignis kernel leaf - GitHub #267: the DFlash2 proposal readout, a
// test-only measurement seam -- see kernel/include/ignis_dflash2_readout.h
// for the contract.

#include "ignis_dflash2_readout.h"

#include "dflash2_drafter.h"
#include "ignis_seq_internal.h"
#include "ignis_step.h"
#include "model_internal.h"
#include "step_internal.h"

#include "flash_next/dflash2.h"
#include "flash_next/program.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <string>
#include <vector>

namespace {

// The last error message on this thread (ignis_dflash2_readout_last_error):
// this seam's own channel, like every other ABI surface of the leaf.
thread_local std::string g_last_error;

int32_t fail(std::string message) {
  g_last_error = std::move(message);
  return -1;
}

static_assert(IGNIS_DFLASH2_READOUT_TOP_K == kDflash2SelectorTopK,
              "the readout's candidate rows are the selector's top-k");

// GitHub #692: the windows of the load's round shapes, for a refusal: "the load's draft window 7", or
// on a load of two "the load's draft window 15 nor its base shape's 7".
std::string shape_windows(const ignis_model &model) {
  if (model.extended_shape == nullptr) {
    return "the load's draft window " + std::to_string(model.base_shape->window);
  }
  return "the load's draft window " + std::to_string(model.extended_shape->window) + " nor its base shape's " +
         std::to_string(model.base_shape->window);
}

// GitHub #814: the readout of Flash-Next's program's drafter (kernel/src/flash_next/dflash2.h), the
// same contract at its load's one window and its fixed draft: a sampling lane's drafts are the walk's
// too, and q is one-hot on them.
int32_t flash_next_readout(ignis_model *model, ignis_seq_pool *pool, const ignis_seq *seq,
                           const struct ignis_dflash2_readout *readout) {
  ignis::flash_next::FlashNextModel &fn = *model->flash_next;
  if (fn.dflash2 == nullptr) {
    return fail("ignis_dflash2_readout: this model was loaded without the DFlash2 drafter");
  }
  if (!pool->has_dflash2()) {
    return fail("ignis_dflash2_readout: the sequence pool was not built for this model's drafter");
  }
  if (!ignis_seq_belongs_to(*pool, *seq)) {
    return fail("ignis_dflash2_readout: the sequence was not drawn from this pool");
  }
  const std::uint32_t k = fn.draft_tokens;
  if (readout->window != k) {
    return fail("ignis_dflash2_readout: window " + std::to_string(readout->window) + " is not the load's draft window " +
                std::to_string(k));
  }
  if (readout->extent > k) {
    return fail("ignis_dflash2_readout: extent " + std::to_string(readout->extent) +
                " is past the load's window of " + std::to_string(k));
  }
  if (seq->position + readout->extent >= ignis_seq_token_capacity(*seq)) {
    return fail("ignis_dflash2_readout: extent " + std::to_string(readout->extent) +
                " runs past the sequence's capacity at position " + std::to_string(seq->position));
  }
  if (seq->dflash2_position != seq->position) {
    return fail("ignis_dflash2_readout: the sequence's window stands at " + std::to_string(seq->dflash2_position) +
                ", not at its frontier " + std::to_string(seq->position));
  }
  if (readout->sampling != nullptr && !ignis::step::sampling_size_ok(*readout->sampling)) {
    return fail("ignis_dflash2_readout: unrecognized ignis_sampling_params size " +
                std::to_string(readout->sampling->size));
  }
  if (seq->pending_token < 0) {
    return fail("ignis_dflash2_readout: the sequence has no pending token (it was not prefilled)");
  }
  const Dflash2ProposalReadout sink{readout->out_candidate_ids, readout->out_candidate_logits, readout->out_scores,
                                    readout->out_drafter_logits, nullptr};
  std::string error;
  if (ignis::flash_next::dflash2::propose_one(*model, fn, pool, seq->pending_token,
                                              static_cast<std::int32_t>(seq->position),
                                              static_cast<std::int32_t>(readout->extent + 1), seq->slot, &sink,
                                              &error) != 0) {
    return fail("ignis_dflash2_readout: " + error);
  }
  if (const cudaError_t err = cudaMemcpy(readout->out_drafts, fn.dflash2->round.drafts->p, k * sizeof(std::int32_t),
                                         cudaMemcpyDeviceToHost);
      err != cudaSuccess) {
    return fail(std::string("ignis_dflash2_readout: cudaMemcpy(drafts) failed: ") + cudaGetErrorString(err));
  }
  if (readout->out_q != nullptr) {
    constexpr std::uint32_t top_k = IGNIS_DFLASH2_READOUT_TOP_K;
    for (std::uint32_t s = 0; s < k; ++s) {
      for (std::uint32_t i = 0; i < top_k; ++i) {
        readout->out_q[s * top_k + i] = readout->out_candidate_ids[s * top_k + i] == readout->out_drafts[s] ? 1.0f : 0.0f;
      }
    }
  }
  return 0;
}

} // namespace

extern "C" int32_t ignis_dflash2_readout(struct ignis_model *model, struct ignis_seq_pool *pool,
                                         const struct ignis_seq *seq,
                                         const struct ignis_dflash2_readout *readout) {
  if (model == nullptr || pool == nullptr || seq == nullptr || readout == nullptr) {
    return fail("ignis_dflash2_readout: null argument");
  }
  if (readout->size != sizeof(struct ignis_dflash2_readout)) {
    return fail("ignis_dflash2_readout: unrecognized ignis_dflash2_readout size " +
                std::to_string(readout->size));
  }
  if (readout->out_drafts == nullptr || readout->out_candidate_ids == nullptr ||
      readout->out_candidate_logits == nullptr || readout->out_scores == nullptr) {
    return fail("ignis_dflash2_readout: the drafts, candidates, candidate logits and scores "
                "outputs are required");
  }
  if (model->flash_next) {
    return flash_next_readout(model, pool, seq, readout);
  }
  if (model->base_shape == nullptr || model->drafter != IgnisDrafter::kDflash2) {
    return fail("ignis_dflash2_readout: this model was loaded without the DFlash2 drafter");
  }
  if (pool->speculative_backend != model->speculative_backend || !pool->has_dflash2()) {
    return fail("ignis_dflash2_readout: the sequence pool was not built for this model's drafter");
  }
  if (!ignis_seq_belongs_to(*pool, *seq)) {
    return fail("ignis_dflash2_readout: the sequence was not drawn from this pool");
  }
  // GitHub #692: the forward of the round shape the caller's window names --
  // the load's one shape, or on a load of two its base shape (window
  // IGNIS_BASE_SHAPE_DRAFT_TOKENS) or its extended one (the load's window):
  // the drafts the next round at that shape verifies. The caller sized every
  // output by its window and the copies below are the shape's, so a window no
  // shape has would over- or under-run them.
  IgnisVerifyRound *const shape = ignis_round_shape_at(*model, readout->window);
  if (shape == nullptr) {
    return fail("ignis_dflash2_readout: window " + std::to_string(readout->window) + " is not " +
                shape_windows(*model));
  }
  IgnisVerifyRound &verify = *shape;
  const std::uint32_t k = verify.window;
  if (readout->extent > k) {
    return fail("ignis_dflash2_readout: extent " + std::to_string(readout->extent) +
                " is past the round shape's window of " + std::to_string(k));
  }
  const std::uint64_t capacity = ignis_seq_token_capacity(*seq);
  if (seq->position + readout->extent >= capacity) {
    return fail("ignis_dflash2_readout: extent " + std::to_string(readout->extent) +
                " runs past the sequence's capacity at position " + std::to_string(seq->position));
  }
  if (seq->dflash2_pending || seq->dflash2_position != seq->position) {
    return fail("ignis_dflash2_readout: the sequence's window stands at " +
                std::to_string(seq->dflash2_position) + ", not at its frontier " +
                std::to_string(seq->position) +
                (seq->dflash2_pending ? " (it carries an extent-0 round's anchor)" : ""));
  }
  if (readout->out_drafter_logits != nullptr && model->proposal_token_ids != nullptr) {
    return fail("ignis_dflash2_readout: the drafter logits are read over the full head; this "
                "load proposes through the shortlist head");
  }
  if (readout->sampling != nullptr && !ignis::step::sampling_size_ok(*readout->sampling)) {
    return fail("ignis_dflash2_readout: unrecognized ignis_sampling_params size " +
                std::to_string(readout->sampling->size));
  }

  // Lane 0 of a width-1 round, staged where the forward reads it. Host
  // values outlive the synchronize below.
  const std::int32_t anchor        = seq->pending_token;
  if (anchor < 0) {
    return fail("ignis_dflash2_readout: the sequence has no pending token (it was not prefilled)");
  }
  const auto base                  = static_cast<std::int32_t>(seq->position);
  const auto valid_columns         = static_cast<std::int32_t>(readout->extent + 1);
  const std::int32_t slot          = seq->slot;
  const cudaStream_t stream        = model->stream;
  const struct {
    ninfer::DeviceBuffer *buffer;
    const std::int32_t *value;
    const char *what;
  } staged[] = {
      {verify.anchors.get(), &anchor, "anchor"},
      {verify.base_positions.get(), &base, "base position"},
      {verify.valid_columns.get(), &valid_columns, "valid columns"},
      {model->decode_graph_slots.get(), &slot, "slot"},
  };
  for (const auto &stage : staged) {
    const cudaError_t err =
        cudaMemcpyAsync(stage.buffer->p, stage.value, sizeof(std::int32_t), cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) {
      return fail(std::string("ignis_dflash2_readout: cudaMemcpyAsync(") + stage.what +
                  ") failed: " + cudaGetErrorString(err));
    }
  }
  // GitHub #577: under the sampled draft the lane's draw reads its sampling
  // config -- its temperature and seed -- at lane 0, as the round stages it;
  // a NULL `sampling` is a greedy lane, which draws nothing. No penalty row:
  // the readout runs no accept.
  const bool draws = verify.sampled_draft && readout->sampling != nullptr &&
                     readout->sampling->greedy == 0 && readout->sampling->temperature > 0.0f;
  ignis_sampling_params greedy{};
  greedy.size = sizeof(greedy);
  greedy.greedy = 1;
  const ninfer::ops::SamplingConfig config =
      ignis::step::to_sampling_config(readout->sampling != nullptr ? *readout->sampling : greedy, nullptr);
  if (verify.sampled_draft) {
    const cudaError_t err = cudaMemcpyAsync(model->sampling_decode_configs->p, &config, sizeof(config),
                                            cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) {
      return fail(std::string("ignis_dflash2_readout: cudaMemcpyAsync(sampling config) failed: ") +
                  cudaGetErrorString(err));
    }
  }

  try {
    const Dflash2ProposalReadout sink{readout->out_candidate_ids, readout->out_candidate_logits,
                                      readout->out_scores, readout->out_drafter_logits,
                                      draws ? readout->out_q : nullptr};
    ignis_dflash2_propose(model, pool, verify, ignis::round_layout::uniform(1, verify.window, verify.extended()),
                          &sink);
  } catch (const std::exception &e) {
    (void)cudaStreamSynchronize(stream);
    return fail(std::string("ignis_dflash2_readout: ") + e.what());
  }
  cudaError_t err = cudaMemcpyAsync(readout->out_drafts, verify.drafts->p, k * sizeof(std::int32_t),
                                    cudaMemcpyDeviceToHost, stream);
  if (err != cudaSuccess) {
    (void)cudaStreamSynchronize(stream);
    return fail(std::string("ignis_dflash2_readout: cudaMemcpyAsync(drafts) failed: ") +
                cudaGetErrorString(err));
  }
  err = cudaStreamSynchronize(stream);
  if (err != cudaSuccess) {
    return fail(std::string("ignis_dflash2_readout: cudaStreamSynchronize failed: ") +
                cudaGetErrorString(err));
  }
  // GitHub #577: where nothing was drawn, q is one-hot on each walk draft,
  // the fixed draft's distribution.
  if (readout->out_q != nullptr && !draws) {
    constexpr std::uint32_t top_k = IGNIS_DFLASH2_READOUT_TOP_K;
    for (std::uint32_t s = 0; s < k; ++s) {
      float *row = readout->out_q + s * top_k;
      for (std::uint32_t i = 0; i < top_k; ++i) {
        row[i] = readout->out_candidate_ids[s * top_k + i] == readout->out_drafts[s] ? 1.0f : 0.0f;
      }
    }
  }
  return 0;
}

extern "C" int32_t ignis_dflash2_readout_taps(struct ignis_model *model, struct ignis_seq_pool *pool,
                                              struct ignis_seq *seq, const uint16_t *taps, uint32_t count,
                                              uint64_t first_position, int32_t anchor,
                                              const struct ignis_dflash2_readout *readout) {
  if (model == nullptr || pool == nullptr || seq == nullptr || taps == nullptr || readout == nullptr) {
    return fail("ignis_dflash2_readout_taps: null argument");
  }
  if (readout->size != sizeof(struct ignis_dflash2_readout) || readout->out_drafts == nullptr ||
      readout->out_candidate_ids == nullptr || readout->out_candidate_logits == nullptr ||
      readout->out_scores == nullptr) {
    return fail("ignis_dflash2_readout_taps: an unrecognized readout, or one without its required outputs");
  }
  if (!model->flash_next || model->flash_next->dflash2 == nullptr || !pool->has_dflash2()) {
    return fail("ignis_dflash2_readout_taps: a Flash-Next program's DFlash2 load and its pool, not these");
  }
  ignis::flash_next::FlashNextModel &fn = *model->flash_next;
  if (!ignis_seq_belongs_to(*pool, *seq) || seq->position != 0 || seq->pending_token >= 0) {
    return fail("ignis_dflash2_readout_taps: the sequence is not a fresh one of this pool");
  }
  const ignis_dflash2_geometry &d = fn.dflash2->geometry;
  if (count == 0 || count > d.window_tokens || count > fn.prefill_chunk_tokens) {
    return fail("ignis_dflash2_readout_taps: " + std::to_string(count) + " columns, not 1.." +
                std::to_string(std::min<uint32_t>(d.window_tokens, fn.prefill_chunk_tokens)));
  }
  if (readout->window != fn.draft_tokens || readout->extent > fn.draft_tokens) {
    return fail("ignis_dflash2_readout_taps: window " + std::to_string(readout->window) + ", extent " +
                std::to_string(readout->extent) + ": the load's window is " + std::to_string(fn.draft_tokens));
  }
  if (anchor < 0 || static_cast<uint32_t>(anchor) >= d.vocab || first_position + count + fn.draft_tokens >= fn.max_context_tokens) {
    return fail("ignis_dflash2_readout_taps: anchor " + std::to_string(anchor) + " at " +
                std::to_string(first_position + count) + " is no token at a position of this load");
  }
  std::string error;
  {
    ninfer::DeviceArena::Scope scope = model->scratch->scope();
    const std::size_t bytes = static_cast<std::size_t>(count) * ignis::dflash2::tap_width(d) * sizeof(uint16_t);
    void *device = model->scratch->alloc_bytes(bytes).data;
    std::vector<int32_t> scalars;
    if (cudaMemcpyAsync(device, taps, bytes, cudaMemcpyHostToDevice, model->stream) != cudaSuccess ||
        ignis::flash_next::dflash2::append_chunk(*model, pool, device, static_cast<int32_t>(count),
                                                 static_cast<int32_t>(first_position), seq->slot, scalars,
                                                 *model->scratch, model->stream, &error) != 0 ||
        cudaStreamSynchronize(model->stream) != cudaSuccess) {
      (void)cudaStreamSynchronize(model->stream);
      return fail("ignis_dflash2_readout_taps: the append: " + (error.empty() ? std::string(cudaGetErrorString(cudaGetLastError())) : error));
    }
  }
  const Dflash2ProposalReadout sink{readout->out_candidate_ids, readout->out_candidate_logits, readout->out_scores,
                                    readout->out_drafter_logits, nullptr};
  if (ignis::flash_next::dflash2::propose_one(*model, fn, pool, anchor, static_cast<int32_t>(first_position + count),
                                              static_cast<int32_t>(readout->extent + 1), seq->slot, &sink,
                                              &error) != 0) {
    return fail("ignis_dflash2_readout_taps: " + error);
  }
  if (const cudaError_t err = cudaMemcpy(readout->out_drafts, fn.dflash2->round.drafts->p,
                                         fn.draft_tokens * sizeof(std::int32_t), cudaMemcpyDeviceToHost);
      err != cudaSuccess) {
    return fail(std::string("ignis_dflash2_readout_taps: cudaMemcpy(drafts) failed: ") + cudaGetErrorString(err));
  }
  return 0;
}

extern "C" int32_t ignis_verify_readout_logits(struct ignis_model *model, uint32_t lanes, uint32_t window,
                                               uint16_t *out_logits) {
  if (model == nullptr || out_logits == nullptr) {
    return fail("ignis_verify_readout_logits: null argument");
  }
  if (model->base_shape == nullptr) {
    return fail("ignis_verify_readout_logits: this model was loaded without a draft window");
  }
  // GitHub #692: the logits of the round shape the caller's window names --
  // the load's one shape, or on a load of two its base or its extended shape
  // -- read at that shape's stride, `k + 1` rows a lane, which is what the
  // caller sized `out_logits` by. The two shapes write one buffer, each at
  // its own stride, so the rows are that shape's only when the latest verify
  // round ran it: after a round of the other shape the read is refused.
  const IgnisVerifyRound *const verify = ignis_round_shape_at(*model, window);
  if (verify == nullptr) {
    return fail("ignis_verify_readout_logits: window " + std::to_string(window) + " is not " +
                shape_windows(*model));
  }
  const IgnisVerifyRound *const latest = ignis_latest_verify_shape(*model);
  // GitHub #713: a mixed round writes the buffer at each of its groups' strides, on the base shape's
  // handle: read at one stride, its rows would be another lane's.
  if (latest != nullptr && model->mixed_kept_epoch != 0 && latest->kept_epoch == model->mixed_kept_epoch) {
    return fail("ignis_verify_readout_logits: the latest verify round was mixed: its lanes' rows are at each of "
                "its groups' strides, not at one shape's");
  }
  if (latest != nullptr && latest != verify) {
    return fail("ignis_verify_readout_logits: the latest verify round ran the round shape of " +
                std::to_string(latest->window) + " drafts, not the one of " + std::to_string(window) +
                ": its rows are at the other shape's stride");
  }
  // GitHub #336: the round's buffers, its logits included, are sized for the
  // load's decode lanes, not for IGNIS_DECODE_MAX_BATCH; GitHub #692: a
  // shape's rows for at most the lanes it runs.
  if (lanes == 0 || lanes > verify->lanes) {
    return fail("ignis_verify_readout_logits: lanes " + std::to_string(lanes) + " is not in 1.." +
                std::to_string(verify->lanes) +
                (verify->extended() ? ", the extended shape's lanes" : ", the load's decode lanes"));
  }
  // `[vocab, k+1, B]` with the vocabulary fastest: the first `lanes` lanes
  // are one contiguous prefix.
  const std::size_t bytes = static_cast<std::size_t>(model->vocab) * (verify->window + 1) *
                            lanes * sizeof(std::uint16_t);
  cudaError_t err = cudaMemcpyAsync(out_logits, verify->logits->p, bytes,
                                    cudaMemcpyDeviceToHost, model->stream);
  if (err == cudaSuccess) {
    err = cudaStreamSynchronize(model->stream);
  }
  if (err != cudaSuccess) {
    return fail(std::string("ignis_verify_readout_logits: cudaMemcpyAsync failed: ") +
                cudaGetErrorString(err));
  }
  return 0;
}

extern "C" int32_t ignis_verify_readout_mixed_logits(struct ignis_model *model, uint32_t window,
                                                     uint32_t extended_lanes, uint32_t base_lanes,
                                                     uint16_t *out_logits) {
  if (model == nullptr || out_logits == nullptr) {
    return fail("ignis_verify_readout_mixed_logits: null argument");
  }
  if (model->base_shape == nullptr || model->extended_shape == nullptr) {
    return fail("ignis_verify_readout_mixed_logits: a mixed round runs on a DFlash2 load of two round shapes");
  }
  if (window != model->extended_shape->window) {
    return fail("ignis_verify_readout_mixed_logits: window " + std::to_string(window) +
                " is not the load's draft window " + std::to_string(model->extended_shape->window));
  }
  // GitHub #717: the rows of the latest verify round where it was a mixed round, on the base shape's
  // handle, whose logits both shapes write: each group's lanes at its own stride, its columns where
  // the round's layout put them (kernel/src/round_layout.h), the extended group's from column 0 and
  // the base group's after them, so that the round's columns are one contiguous prefix.
  const IgnisVerifyRound *const latest = ignis_latest_verify_shape(*model);
  if (latest == nullptr || model->mixed_kept_epoch == 0 || latest->kept_epoch != model->mixed_kept_epoch) {
    return fail("ignis_verify_readout_mixed_logits: the latest verify round was not mixed");
  }
  if (model->mixed_kept_mix[0] != extended_lanes || model->mixed_kept_mix[1] != base_lanes) {
    return fail("ignis_verify_readout_mixed_logits: the latest mixed round was the mix " +
                std::to_string(model->mixed_kept_mix[0]) + "+" + std::to_string(model->mixed_kept_mix[1]) + ", not " +
                std::to_string(extended_lanes) + "+" + std::to_string(base_lanes));
  }
  const ignis::round_layout::Layout layout = ignis::round_layout::layout_of(
      extended_lanes, model->extended_shape->window, base_lanes, model->base_shape->window);
  const std::size_t bytes = static_cast<std::size_t>(model->vocab) * layout.columns() * sizeof(std::uint16_t);
  cudaError_t err = cudaMemcpyAsync(out_logits, model->base_shape->logits->p, bytes, cudaMemcpyDeviceToHost,
                                    model->stream);
  if (err == cudaSuccess) {
    err = cudaStreamSynchronize(model->stream);
  }
  if (err != cudaSuccess) {
    return fail(std::string("ignis_verify_readout_mixed_logits: cudaMemcpyAsync failed: ") +
                cudaGetErrorString(err));
  }
  return 0;
}

extern "C" int32_t ignis_decode_readout_logits(struct ignis_model *model, uint32_t lanes, uint16_t *out_logits) {
  if (model == nullptr || out_logits == nullptr) {
    return fail("ignis_decode_readout_logits: null argument");
  }
  if (model->flash_next || model->sampling_decode_logits == nullptr) {
    return fail("ignis_decode_readout_logits: the 27B's decode logits only");
  }
  if (lanes == 0 || lanes > model->decode_lanes) {
    return fail("ignis_decode_readout_logits: lanes " + std::to_string(lanes) + " is not in 1.." +
                std::to_string(model->decode_lanes) + ", the load's decode lanes");
  }
  // `[vocab, decode_lanes]` with the vocabulary fastest, lane i's row at
  // column i: the first `lanes` lanes are one contiguous prefix.
  const std::size_t bytes = static_cast<std::size_t>(model->vocab) * lanes * sizeof(std::uint16_t);
  cudaError_t err =
      cudaMemcpyAsync(out_logits, model->sampling_decode_logits->p, bytes, cudaMemcpyDeviceToHost, model->stream);
  if (err == cudaSuccess) {
    err = cudaStreamSynchronize(model->stream);
  }
  if (err != cudaSuccess) {
    return fail(std::string("ignis_decode_readout_logits: cudaMemcpyAsync failed: ") + cudaGetErrorString(err));
  }
  return 0;
}

extern "C" const char *ignis_dflash2_readout_last_error(void) {
  return g_last_error.c_str();
}
