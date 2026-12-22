// ignis kernel leaf -- the Flash-Next verify round's host side and its graphs (spec flash-next/07
// phase C, GitHub #307; OURS, ADR 0043): ignis_program_decode with a speculative window on a
// Flash-Next load. verify.h describes the round; this file stages it, runs its two passes (from
// the width's graphs when captured, eagerly otherwise), cuts each lane's run, and commits it.
// GitHub #829: on a DFlash2 load a round may run at any window from 1 to the width's, each with
// graphs of its own: its lanes verify the drafts their draft length chose (the caller's,
// crates/core/src/draft_length.rs), and the commit drafts the next round at the width's window.
//
// Per lane i, with p its frontier, a its pending token (the anchor) and k the round's window:
//   extent  e = min(k, draft_counts[i], remaining_tokens - 1); no drafts proposes nothing (e = 0)
//   columns [a, d_1 .. d_e, a ..] at positions p .. p + k (columns past e are no transition: the
//           GDN records stop at e + 1, and nothing they write is read before it is rewritten)
//   accept  n drafts (n <= e), licensed = [d_1 .. d_n, t*] (t* the correction or bonus token)
//   run     [a, d_1 .. d_n], cut at its first stop id inclusive: c tokens
//   commit  c columns: the frontier moves p -> p + c, pending <- licensed[c - 1]
// so a lane stands exactly where c one-token rounds over the same text leave it. The round is
// atomic: no lane's frontier moves unless both passes succeeded. GitHub #315 (ADR 0048): with the
// lane's reasoning block open, a stop id among the drafts is cut before and a stop id pending is
// replaced, `</think>` pending in its place (kernel/include/ignis_reasoning_redirect.h).
// GitHub #994 (spec #997): a lane held to a grammar rides the round as any other, its run cut where
// the host says (`ignis_decode_options::host_cut`, the 27B's #590) and its pending token's scores
// kept for a repair (kept_scores.h); every other lane's round is the one it always was.

#include "program.h"

#include "bind.h"
#include "dflash2.h"
#include "embed_head.h"
#include "hc.h"
#include "heads.h"
#include "verify.h"

#include "ignis_reasoning_redirect.h"
#include "ignis_seq_internal.h"
#include "../step_internal.h"
#include "../teacher_forcing.h"

#include "ninfer/ops/sampling.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace ignis::flash_next {

// GitHub #820: a verify round's widest call fits the n-gram gate's block.
static_assert(verify::kMaxRows <= kGateMaxRows, "the verify round's rows fit ngram_gate.h's block");

namespace {

bool check_cuda(cudaError_t err, const std::string &what, std::string *error) {
  if (err == cudaSuccess) return true;
  *error = what + " failed: " + cudaGetErrorString(err);
  return false;
}

// GitHub #829: whether a round of this load may verify fewer drafts than its width's window: a
// DFlash2 load's, whose commit drafts the next round at the width's window whatever this round's.
// GitHub #833: and an MTP load whose head states its drafts' chances (on a draft vocabulary), whose
// commit aligns the head over the round's columns and then drafts the width's window too; the
// whole head states none, so its rounds stay at the width's window.
bool narrow_rounds(const FlashNextModel &fn) {
  return fn.dflash2 != nullptr || (fn.mtp != nullptr && fn.draft_vocab != nullptr);
}

int32_t gdn_layers_of(const FlashNextModel &fn) {
  int32_t gdn = 0;
  for (const LayerWeights &layer : fn.weights->layers) gdn += layer.attention ? 0 : 1;
  return gdn;
}

// The pass of `width` lanes at window k (`window`): save, the forward over k + 1 columns per lane,
// the head on every column, the accept. What a pass graph holds.
int32_t run_pass(ignis_model *model, FlashNextModel &fn, const Context &ctx, const verify::Sections &sections,
                 uint32_t width, uint32_t window, std::string *error) {
  verify::State &state = *fn.verify;
  cudaStream_t stream = model->stream;
  ninfer::DeviceArena &scratch = *model->decode_graph_scratch;
  auto scope = scratch.scope();
  const auto *slots = static_cast<const int32_t *>(fn.slots->p);
  const auto *positions = static_cast<const int32_t *>(fn.positions->p);
  if (verify::save(state, sections, fn.g, width, window, slots, positions, stream, error) != 0) return -1;
  Batch batch;
  batch.lanes = static_cast<int32_t>(width);
  batch.tokens = static_cast<int32_t>(window + 1);
  batch.slots = slots;
  batch.positions = positions;
  batch.max_visible = decode_max_visible(fn);
  batch.verify = &state.records;
  // GitHub #557: a vision load's columns rotate at their positions plus their lane's rope delta.
  batch.rope_deltas = fn.rope_deltas;
  // GitHub #814: a DFlash2 load taps every column; the commit appends the committed ones.
  FeatureTaps taps;
  if (fn.dflash2 != nullptr) {
    taps = fn.dflash2->sink(fn.dflash2->features->p, 0);
    batch.taps = &taps;
  }
  if (forward(fn, ctx, batch, IGNIS_RESIDENCY_DECODE, scratch, stream, error) != 0) return -1;
  if (fn_head(fn.g, fn.weights->final_mixer, fn.weights->head, fn.residual->p, batch.rows(),
              model->sampling_decode_logits->p, scratch, stream, verify_launch_rows(fn.g, batch)) != 0) {
    *error = std::string("the head: ") + fn_last_error();
    return -1;
  }
  if (verify::accept(state, fn.g, width, window, model->sampling_decode_logits->p, model->sampling_decode_configs->p,
                     stream, error) != 0) {
    return -1;
  }
  // GitHub #820: a pass graph captured with the mapped hand-back hands its accept back last
  // (ngram_gate.h).
  if (fn.ngram_gate.publish_accept(static_cast<const int32_t *>(state.licensed->p), width * (window + 1),
                                   static_cast<const int32_t *>(state.accepted->p), width, stream) != 0) {
    *error = std::string("the mapped accept: ") + ngram_gate_error();
    return -1;
  }
  return 0;
}

// The MTP head's drafting between the fold and the restore (spec flash-next/07 phase D): the
// alignment over the pass's stacks and licensed tokens -- entry p + j from the stack at p + j and
// t[p + j + 1] = licensed[j], the committed ones kept -- then each lane's first draft from its last
// committed column's S', the head's section back at the new frontier, then k - 1 chained steps,
// each from the previous step's S' and draft at the next position past the frontier. GitHub #833:
// the alignment's entries past the attention, and the head, run on each lane's last committed
// column alone, the one its first draft reads.
int32_t run_drafts(ignis_model *model, FlashNextModel &fn, const Context &ctx, const verify::Sections &sections,
                   uint32_t width, uint32_t window, std::string *error) {
  verify::State &state = *fn.verify;
  // GitHub #833: the alignment runs over the round's window's columns, and the chain drafts the
  // width's window whatever it was.
  const auto lanes = static_cast<int32_t>(width);
  const auto columns = static_cast<int32_t>(window + 1);
  const auto k = static_cast<int32_t>(state.window(width));
  cudaStream_t stream = model->stream;
  ninfer::DeviceArena &scratch = *model->decode_graph_scratch;
  auto scope = scratch.scope();
  Batch batch;
  batch.lanes = lanes;
  batch.tokens = columns;
  batch.slots = static_cast<const int32_t *>(fn.slots->p);
  batch.positions = static_cast<const int32_t *>(fn.positions->p);
  batch.max_visible = decode_max_visible(fn);
  batch.verify = &state.records;
  // GitHub #557: the head rotates where the trunk does (its vision rows are #564's).
  batch.rope_deltas = fn.rope_deltas;
  auto *picks = static_cast<int32_t *>(state.picks->p);
  auto *chain_tokens = static_cast<int32_t *>(state.chain_tokens->p);
  auto *drafts = static_cast<int32_t *>(state.drafts_out->p);
  void *logits = model->sampling_decode_logits->p;
  // GitHub #833: a draft vocabulary's head states a chance for each pick, and each draft carries its
  // own; the whole head states none.
  const bool stated = fn.draft_vocab != nullptr;
  auto *pick_chances = stated ? static_cast<float *>(state.pick_chances->p) : nullptr;
  auto *chain_chances = stated ? static_cast<float *>(state.chain_chances->p) : nullptr;
  auto *chances = stated ? static_cast<float *>(state.chances_out->p) : nullptr;
  const auto *configs = static_cast<const ninfer::ops::SamplingConfig *>(model->sampling_decode_configs->p);
  const auto head_on = [&](int32_t rows, int32_t step, int32_t *out, float *out_chances, cudaStream_t on) {
    // GitHub #829: on a draft vocabulary, the head's best of its rows (the mixer's rows, then the
    // list's and the context rows' logits); the whole head's argmax otherwise.
    if (fn.draft_vocab != nullptr) {
      auto mixed = scratch.scope();
      void *x = scratch.alloc_bytes(static_cast<std::size_t>(rows) * fn.g.hidden * 2).data;
      // GitHub #976: under the sampled draft a sampling lane's draft is drawn from the head's
      // distribution, kept for the next round's accept, in place of the head's best.
      sampled_chain::Draw drawn{};
      if (state.rule.sampled) {
        drawn = sampled_chain::draw(state.draws, state.rule, configs, batch.positions,
                                    static_cast<const int32_t *>(state.commit->p), lanes, columns, rows != lanes, step);
      }
      if (fn_hc_mix(fn.g, fn.mtp->mixer, fn.residual->p, rows, x, nullptr, scratch, on) != 0 ||
          draft_vocab::top(*fn.draft_vocab, fn.weights->head, x, rows, 1, logits, out, nullptr, on, out_chances,
                           state.rule.sampled ? &drawn : nullptr) != 0) {
        *error = std::string("the MTP head's draft vocabulary: ") + fn_last_error();
        return -1;
      }
      return 0;
    }
    if (fn_head(fn.g, fn.mtp->mixer, fn.weights->head, fn.residual->p, rows, logits, scratch, on) != 0) {
      *error = std::string("the MTP head's logits: ") + fn_last_error();
      return -1;
    }
    if (mtp::argmax(fn.g, logits, rows, out, on) != 0) {
      *error = fn_last_error();
      return -1;
    }
    return 0;
  };
  // GitHub #833: every column's entry writes the head's section, and only each lane's last committed
  // one runs on past the attention, into the head and its first draft (mtp::layer's `last`): every op
  // past the attention takes the decode routes at the lanes' rows, so a lane's S' and pick keep their
  // bits whatever the round's rows (GitHub #986: a row budget past 8 too).
  const auto *commit = static_cast<const int32_t *>(state.commit->p);
  if (mtp_entries(fn, ctx, batch, static_cast<const int32_t *>(state.licensed->p), scratch, stream, error, nullptr,
                  commit) != 0 ||
      head_on(lanes, 0, picks, pick_chances, stream) != 0) {
    return -1;
  }
  if (mtp::first_drafts(fn.g, picks, fn.residual->p, nullptr, lanes, columns, k, drafts,
                        chain_tokens, state.chain_stack->p, stream, pick_chances, chances) != 0) {
    *error = fn_last_error();
    return -1;
  }
  // GitHub #558: the head's section's axis record too, at the round's rotation (its rope deltas).
  // GitHub #833: over the round's columns, which the alignment wrote.
  if (k > 1 && verify::restore_head(state, sections, fn.g, width, window, batch.slots, batch.positions, stream, error,
                                    batch.rope_deltas) != 0) {
    return -1;
  }
  const std::size_t stack_bytes = static_cast<std::size_t>(lanes) * fn.g.residual_width() * 2;
  // GitHub #833: the chain stops where its drafts stop paying (fn.mtp_chain): before each step the
  // decision, on the device, and the step a conditional node of the commit graph, captured on the
  // chain's own stream; eagerly the step runs and a stopped lane appends nothing. GitHub #986: the
  // round's lanes together, as a lane alone.
  const bool stops = stated && fn.mtp_chain.stops();
  auto *go = stops ? static_cast<int32_t *>(state.chain_go->p) : nullptr;
  const auto chain_step = [&](int32_t step, cudaStream_t on) {
    Batch chain;
    chain.lanes = lanes;
    chain.tokens = 1;
    chain.slots = batch.slots;
    chain.positions = static_cast<const int32_t *>(state.chain_positions->p) + (step - 1) * lanes;
    chain.max_visible = batch.max_visible;
    chain.rope_deltas = batch.rope_deltas;
    if (cudaMemcpyAsync(fn.residual->p, state.chain_stack->p, stack_bytes, cudaMemcpyDeviceToDevice, on) !=
        cudaSuccess) {
      *error = std::string("the MTP chain's stacks: ") + cudaGetErrorString(cudaGetLastError());
      return -1;
    }
    if (mtp_entries(fn, ctx, chain, chain_tokens, scratch, on, error) != 0 ||
        head_on(lanes, step, chain_tokens, chain_chances, on) != 0) {
      return -1;
    }
    if (step + 1 < k && cudaMemcpyAsync(state.chain_stack->p, fn.residual->p, stack_bytes, cudaMemcpyDeviceToDevice,
                                        on) != cudaSuccess) {
      *error = std::string("the MTP chain's stacks: ") + cudaGetErrorString(cudaGetLastError());
      return -1;
    }
    if (mtp::append_drafts(chain_tokens, lanes, k, step, drafts, on, chain_chances, chances, go) != 0) {
      *error = fn_last_error();
      return -1;
    }
    return 0;
  };
  for (int32_t step = 1; step < k; ++step) {
    if (!stops) {
      if (chain_step(step, stream) != 0) return -1;
      continue;
    }
    cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
    cudaGraph_t graph = nullptr;
    if (cudaStreamGetCaptureInfo(stream, &capturing, nullptr, &graph) != cudaSuccess) {
      *error = std::string("the MTP chain's capture: ") + cudaGetErrorString(cudaGetLastError());
      return -1;
    }
    const bool conditional = capturing == cudaStreamCaptureStatusActive;
    cudaGraphConditionalHandle handle = 0;
    if (conditional && cudaGraphConditionalHandleCreate(&handle, graph, 0, cudaGraphCondAssignDefault) != cudaSuccess) {
      *error = std::string("the MTP chain's conditional: ") + cudaGetErrorString(cudaGetLastError());
      return -1;
    }
    if (mtp::chain_decide(fn.mtp_chain, chances, lanes, k, step, go, drafts, chances, handle, conditional, stream) != 0) {
      *error = fn_last_error();
      return -1;
    }
    if (!conditional) {
      if (chain_step(step, stream) != 0) return -1;
      continue;
    }
    const cudaGraphNode_t *deps = nullptr;
    const cudaGraphEdgeData *edges = nullptr;
    std::size_t count = 0;
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = handle;
    params.conditional.type = cudaGraphCondTypeIf;
    params.conditional.size = 1;
    cudaGraphNode_t node = nullptr;
    cudaGraph_t body = nullptr;
    if (cudaStreamGetCaptureInfo(stream, &capturing, nullptr, &graph, &deps, &edges, &count) != cudaSuccess ||
        cudaGraphAddNode(&node, graph, deps, edges, count, &params) != cudaSuccess ||
        cudaStreamUpdateCaptureDependencies(stream, &node, nullptr, 1, cudaStreamSetCaptureDependencies) != cudaSuccess ||
        cudaStreamBeginCaptureToGraph(state.chain_stream, params.conditional.phGraph_out[0], nullptr, nullptr, 0,
                                      cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
      *error = std::string("the MTP chain's conditional step: ") + cudaGetErrorString(cudaGetLastError());
      return -1;
    }
    const int32_t rc = chain_step(step, state.chain_stream);
    const cudaError_t ended = cudaStreamEndCapture(state.chain_stream, &body);
    if (rc != 0) return -1;
    if (ended != cudaSuccess) {
      *error = std::string("the MTP chain's conditional step: ") + cudaGetErrorString(ended);
      return -1;
    }
  }
  return 0;
}

// The commit of a pass of `width` lanes at window k (`window`). GitHub #829: a DFlash2 load's next
// round is drafted at the width's window whatever this round's: the next round chooses how many of
// them it verifies.
int32_t run_commit(ignis_model *model, FlashNextModel &fn, const Context &ctx, const verify::Sections &sections,
                   uint32_t width, uint32_t window, std::string *error) {
  const verify::State &state = *fn.verify;
  const uint32_t drafted = state.window(width);
  const auto *slots = static_cast<const int32_t *>(fn.slots->p);
  if (verify::fold(state, sections, width, window, slots, model->stream, error) != 0) return -1;
  // GitHub #829: the round's committed tokens join the draft vocabulary's context rows before the
  // next round is drafted.
  if (fn.draft_vocab != nullptr &&
      draft_vocab::note_committed(*fn.draft_vocab, static_cast<const int32_t *>(state.licensed->p),
                                  static_cast<const int32_t *>(state.commit->p), static_cast<int32_t>(width),
                                  static_cast<int32_t>(window + 1), model->stream) != 0) {
    *error = std::string("the draft vocabulary's context rows: ") + fn_last_error();
    return -1;
  }
  if (fn.mtp != nullptr && run_drafts(model, fn, ctx, sections, width, window, error) != 0) return -1;
  if (verify::restore(state, sections, fn.g, width, window, slots, static_cast<const int32_t *>(fn.positions->p),
                      model->stream, error,
                      fn.rope_deltas) != 0) {
    return -1;
  }
  // GitHub #814: a DFlash2 load's committed columns join their windows, and the next round is drafted
  // from each lane's new pending token at its new frontier (dflash2.h).
  if (fn.dflash2 != nullptr && dflash2::append_and_propose(*model, fn, ctx.pool, width, window, drafted,
                                                           static_cast<const int32_t *>(state.commit->p), error) != 0) {
    return -1;
  }
  // GitHub #820: a commit graph captured with the mapped hand-back hands the next round's drafts back
  // last (ngram_gate.h): the MTP head's, the DFlash2 drafter's with their stated chances (GitHub
  // #829), none on a load without a drafter.
  const int32_t *drafts = fn.mtp != nullptr        ? static_cast<const int32_t *>(state.drafts_out->p)
                          : fn.dflash2 != nullptr ? static_cast<const int32_t *>(fn.dflash2->round.drafts->p)
                                                  : nullptr;
  // GitHub #833: an MTP head on a draft vocabulary states its drafts' chances too.
  const float *chances = fn.dflash2 != nullptr                               ? static_cast<const float *>(fn.dflash2->chances->p)
                         : fn.mtp != nullptr && fn.draft_vocab != nullptr ? static_cast<const float *>(state.chances_out->p)
                                                                          : nullptr;
  if (fn.ngram_gate.publish_drafts(drafts, drafts == nullptr ? 0 : width * drafted, chances, model->stream) != 0) {
    *error = std::string("the mapped drafts: ") + ngram_gate_error();
    return -1;
  }
  return 0;
}

// Begins a capture, runs `body`, ends it and instantiates. A failure leaves *exec null.
template <class Body>
bool capture(cudaStream_t stream, FlashNextModel &fn, cudaGraphExec_t *exec, std::string *failure, Body body) {
  cudaGraph_t graph = nullptr;
  bool ok = check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture",
                       failure);
  // GitHub #836: under the switch the graph opens with the GPU clock's head stamp.
  if (ok && !fn.gpu_clock.head(stream)) {
    ok = false;
    *failure = "the GPU clock's head stamp";
    (void)cudaStreamEndCapture(stream, &graph);
  }
  if (ok) {
    ok = body() == 0;
    // A pass that stopped after a lookahead step left residency's prefetch forked (ignis_residency.h
    // rule (b)): it joins before the capture ends.
    if (!ok) (void)ignis_residency_join(fn.residency, stream);
    const cudaError_t end = cudaStreamEndCapture(stream, &graph);
    if (end != cudaSuccess && ok) ok = check_cuda(end, "cudaStreamEndCapture", failure);
  }
  if (ok) ok = check_cuda(cudaGraphInstantiate(exec, graph, 0), "cudaGraphInstantiate", failure);
  if (graph != nullptr) cudaGraphDestroy(graph);
  if (!ok) {
    *exec = nullptr;
    (void)cudaGetLastError();
    (void)ignis_residency_join(fn.residency, stream);
    (void)cudaGetLastError();
  }
  return ok;
}

// GitHub #836: a verify round's inputs in the mapped block its graphs take them from
// (round_inputs.h), at the load's lanes, the widest call's rows and the widest window: the pass's,
// then the commit's (a DFlash2 load's next proposal's, the MTP head's chain positions), each
// 64-byte aligned.
struct VerifyInputs {
  std::size_t configs = 0, ids = 0, slots = 0, positions = 0, rope_deltas = 0, ngram = 0, valid = 0, extents = 0,
              anchors = 0, drafts = 0, drawn_from = 0;
  std::size_t commit = 0, append_positions = 0, next_anchors = 0, next_bases = 0, next_valid = 0, chain = 0;
  std::size_t total = 0;
};

VerifyInputs verify_inputs_layout(const FlashNextModel &fn) {
  const auto lanes = static_cast<std::size_t>(std::max<uint32_t>(fn.decode_lanes, 1));
  const std::size_t lane_bytes = lanes * sizeof(int32_t);
  const std::size_t row_bytes = static_cast<std::size_t>(fn.g.ngram_heads) * fn.g.ngram_row_bytes();
  VerifyInputs at;
  std::size_t end = 0;
  const auto take = [&](std::size_t bytes) {
    const std::size_t here = end;
    end += (bytes + 63) / 64 * 64;
    return here;
  };
  at.configs = take(lanes * sizeof(ninfer::ops::SamplingConfig));
  at.ids = take(verify::kMaxRows * sizeof(int32_t));
  at.slots = take(lane_bytes);
  at.positions = take(lane_bytes);
  at.rope_deltas = take(fn.vision() ? lane_bytes : 0);
  at.ngram = take(verify::kMaxRows * row_bytes);
  at.valid = take(lane_bytes);
  at.extents = take(lane_bytes);
  at.anchors = take(lane_bytes);
  at.drafts = take(lanes * verify::kMaxWindow * sizeof(int32_t));
  at.drawn_from = take(lane_bytes);
  at.commit = take(lane_bytes);
  at.append_positions = take(lanes * (verify::kMaxWindow + 1) * sizeof(int32_t));
  at.next_anchors = take(lane_bytes);
  at.next_bases = take(lane_bytes);
  at.next_valid = take(lane_bytes);
  at.chain = take((verify::kMaxWindow - 1) * lane_bytes);
  at.total = end;
  return at;
}

// What a pass of `width` lanes at window k takes: the copies program_verify stages for a pass that
// does not take them (a gated pass's rows come from the gate). False when a size does not fit.
bool pass_inputs(const ignis_model &model, const FlashNextModel &fn, uint32_t width, uint32_t k, bool gate,
                 InputCopies *out) {
  const VerifyInputs at = verify_inputs_layout(fn);
  const verify::State &state = *fn.verify;
  const std::size_t lane_bytes = width * sizeof(int32_t);
  const std::size_t rows = static_cast<std::size_t>(width) * (k + 1);
  const std::size_t row_bytes = static_cast<std::size_t>(fn.g.ngram_heads) * fn.g.ngram_row_bytes();
  InputCopies c;
  const bool ok = rows <= verify::kMaxRows && k <= verify::kMaxWindow &&
                  c.add(model.sampling_decode_configs->p, at.configs, width * sizeof(ninfer::ops::SamplingConfig)) &&
                  c.add(fn.token_ids->p, at.ids, rows * sizeof(int32_t)) && c.add(fn.slots->p, at.slots, lane_bytes) &&
                  c.add(fn.positions->p, at.positions, lane_bytes) &&
                  (!fn.vision() || c.add(fn.rope_deltas, at.rope_deltas, lane_bytes)) &&
                  (gate || c.add(fn.ngram_rows->p, at.ngram, rows * row_bytes)) &&
                  c.add(state.valid_columns->p, at.valid, lane_bytes) && c.add(state.extents->p, at.extents, lane_bytes) &&
                  // The accept RNG's position base is the frontier, as program_verify stages it.
                  c.add(state.lengths->p, at.positions, lane_bytes) && c.add(state.anchors->p, at.anchors, lane_bytes) &&
                  c.add(state.drafts->p, at.drafts, static_cast<std::size_t>(width) * k * sizeof(int32_t)) &&
                  (state.draws.from == nullptr || c.add(state.draws.from->p, at.drawn_from, lane_bytes));
  *out = c;
  return ok;
}

// And its commit: the committed counts, a DFlash2 load's append positions and next proposal's
// anchors, bases, valid columns and slots, the MTP head's chain positions (the width's window's, past
// the round's, GitHub #833). A redirected lane's successor is staged by its own copy, at a column
// the round decides.
bool commit_inputs(const ignis_model &model, const FlashNextModel &fn, uint32_t width, uint32_t k, InputCopies *out) {
  const VerifyInputs at = verify_inputs_layout(fn);
  const verify::State &state = *fn.verify;
  const std::size_t lane_bytes = width * sizeof(int32_t);
  InputCopies c;
  bool ok = c.add(state.commit->p, at.commit, lane_bytes);
  if (ok && fn.dflash2 != nullptr) {
    const IgnisVerifyRound &round = fn.dflash2->round;
    ok = c.add(fn.dflash2->append_positions->p, at.append_positions, static_cast<std::size_t>(width) * (k + 1) * sizeof(int32_t)) &&
         c.add(round.anchors->p, at.next_anchors, lane_bytes) && c.add(round.base_positions->p, at.next_bases, lane_bytes) &&
         c.add(round.valid_columns->p, at.next_valid, lane_bytes) && c.add(model.decode_graph_slots->p, at.slots, lane_bytes);
  }
  const uint32_t drafted = state.window(width);
  if (ok && fn.mtp != nullptr && drafted > 1) {
    ok = c.add(state.chain_positions->p, at.chain, static_cast<std::size_t>(drafted - 1) * lane_bytes);
  }
  *out = c;
  return ok;
}

}  // namespace

int32_t capture_verify_graphs(ignis_model *model, ignis_seq_pool *pool, std::string *error) {
  FlashNextModel &fn = *model->flash_next;
  if (fn.verify == nullptr) return 0;
  verify::State &state = *fn.verify;
  Views views = views_of(fn, pool);
  verify::Sections sections;
  if (!verify::sections_of(*pool, fn.g, gdn_layers_of(fn), &sections, error)) return -1;
  cudaStream_t stream = model->stream;
  // GitHub #820: the pass takes the n-gram gate and both graphs the mapped hand-backs as the decode
  // graphs just did (capture_decode_graphs made their block, sized for these columns too); the
  // commit reads no n-gram rows.
  const bool gate = fn.ngram_gate.gated();
  const bool publish = fn.ngram_gate.publishes();
  const auto armed = [&](bool with_gate, auto body) {
    fn.ngram_gate.arm(with_gate, publish);
    const int32_t rc = body();
    fn.ngram_gate.disarm();
    return rc;
  };
  state.narrow_windows = narrow_rounds(fn);
  // GitHub #836: both graphs take their inputs from the verify block (round_inputs.h); a block that
  // cannot be made, or an input the take cannot hold, leaves them staged before each launch.
  bool take = true;
  {
    std::string why;
    if (fn.verify_mapped_inputs.prepare(verify_inputs_layout(fn).total, &why) != 0) {
      take = false;
      *error = why;
    }
    InputCopies unused;
    for (uint32_t width = 1; take && width <= fn.decode_lanes; ++width) {
      for (uint32_t window = 1; take && window <= state.window(width); ++window) {
        take = pass_inputs(*model, fn, width, window, gate, &unused) && commit_inputs(*model, fn, width, window, &unused);
      }
    }
  }
  fn.verify_graphs_take_inputs = false;
  // The graph's first kernel: its inputs, when it takes them.
  const auto taken = [&](bool copies_fit, const InputCopies &copies, std::string *failure, auto body) {
    if (take && (!copies_fit || fn.verify_mapped_inputs.take(copies, stream, failure) != 0)) {
      if (failure->empty()) *failure = "the round inputs' take";
      return -1;
    }
    return body();
  };
  for (uint32_t width = 1; width <= fn.decode_lanes; ++width) {
    const std::size_t at = width - 1;
    for (uint32_t k = 1; k <= verify::kMaxWindow; ++k) {
      for (cudaGraphExec_t *exec : {&state.pass_exec[at][k - 1], &state.commit_exec[at][k - 1]}) {
        if (*exec != nullptr) cudaGraphExecDestroy(*exec);
        *exec = nullptr;
      }
      state.ready[at][k - 1] = false;
    }
    // GitHub #829: a DFlash2 load's narrower windows too, the width's own first.
    const uint32_t widest = state.window(width);
    for (uint32_t window = widest; window >= 1; --window) {
      if (window < widest && !narrow_rounds(fn)) break;
      std::string failure;
      InputCopies pass_copies, commit_copies;
      const bool pass_fits = pass_inputs(*model, fn, width, window, gate, &pass_copies);
      const bool commit_fits = commit_inputs(*model, fn, width, window, &commit_copies);
      const bool ok =
          capture(stream, fn, &state.pass_exec[at][window - 1], &failure,
                  [&] {
                    return taken(pass_fits, pass_copies, &failure, [&] {
                      return armed(gate, [&] { return run_pass(model, fn, views.ctx, sections, width, window, &failure); });
                    });
                  }) &&
          capture(stream, fn, &state.commit_exec[at][window - 1], &failure, [&] {
            return taken(commit_fits, commit_copies, &failure, [&] {
              return armed(false, [&] { return run_commit(model, fn, views.ctx, sections, width, window, &failure); });
            });
          });
      state.ready[at][window - 1] = ok;
      if (!ok) *error = "width " + std::to_string(width) + " window " + std::to_string(window) + " verify: " + failure;
    }
  }
  fn.ngram_gate.set_verify_captured(gate, publish);
  fn.verify_graphs_take_inputs = take;
  return 0;
}

int32_t program_verify(ignis_model *model, ignis_seq_pool *pool, ignis_seq *const *sequences, uint64_t batch_size,
                       const ignis_sampling_params *sampling, int32_t *out_token_ids,
                       const ignis_decode_options *options, const ignis_ngram_rows_source *source) {
  const auto refuse = [](const std::string &why) {
    step::set_error("ignis_program_decode: " + why);
    return -1;
  };
  FlashNextModel &fn = *model->flash_next;
  const Geometry &g = fn.g;
  if (fn.verify == nullptr) return refuse("this Flash-Next load has no speculative decoding");
  verify::State &state = *fn.verify;
  // GitHub #558 (ADR 0087): a vision load's round saves its axis records at the prefill scratch's
  // base (finish_load), which only a prefill call or an encode takes, never during a round.
  if (state.axis_records && model->scratch->used() != 0) {
    return refuse("the prefill scratch, where a vision load's round keeps its axis records, is in use");
  }
  const auto width = static_cast<uint32_t>(batch_size);
  // GitHub #829: the round's window k, the width's own or on a DFlash2 load any narrower one; the
  // next round's drafts are the width's window's, `drafted` a lane, whatever this round's.
  const uint32_t drafted = state.window(width);
  const uint32_t k = options->speculative_window;
  if (drafted == 0 || (k != drafted && !(narrow_rounds(fn) && k >= 1 && k < drafted))) {
    return refuse("speculative_window " + std::to_string(k) + " is not a window a round of " + std::to_string(width) +
                  " lanes runs on this load (" + std::to_string(drafted) +
                  (narrow_rounds(fn) && drafted > 1 ? ", or 1 to " + std::to_string(drafted - 1) : std::string()) + ")");
  }
  if (options->out_committed_counts == nullptr) return refuse("out_committed_counts is null for a verify round");
  // On an MTP load the head drafts each lane's next round at the end of this one (out_drafts);
  // the caller hands them back as this round's drafts, having hashed their n-gram rows. GitHub #814:
  // a DFlash2 load's drafter as well.
  const bool mtp = fn.mtp != nullptr;
  const bool drafts_next = mtp || fn.dflash2 != nullptr;
  const uint32_t columns = k + 1;
  const auto rows = static_cast<std::size_t>(width) * columns;
  // GitHub #872 (test-only): a teacher-forced round, `forced_tokens` `[batch_size][k + 1]`: the pass
  // runs unchanged, then each lane takes its recording's verdict (teacher_forcing.h, the 27B's #267)
  // in place of the accept's -- the leading drafts the recording agrees with and the recorded token
  // after them -- so a walk of a held-out text commits the text. Greedy lanes only, and a load
  // without a drafter, whose commit reads none of the accept's tokens on the card.
  const int32_t *forced = options->forced_tokens;
  if (forced != nullptr && (drafts_next || fn.draft_vocab != nullptr)) {
    return refuse("a teacher-forced round runs on a load without a drafter or a draft vocabulary");
  }
  std::vector<int32_t> forced_licensed(forced != nullptr ? rows : 0, 0), forced_accepted(batch_size, 0);

  std::vector<ninfer::ops::SamplingConfig> configs(batch_size);
  std::vector<int32_t> ids(rows, 0), slots(batch_size), positions(batch_size), extents(batch_size),
      valid(batch_size), anchors(batch_size), drafts(static_cast<std::size_t>(width) * k, 0),
      rope_deltas(batch_size);
  for (uint64_t i = 0; i < batch_size; ++i) {
    ignis_seq *seq = sequences[i];
    const std::string at = " at index " + std::to_string(i);
    if (seq == nullptr || seq->pending_token < 0) return refuse("sequence is null or was not prefilled" + at);
    if (!ignis_seq_belongs_to(*pool, *seq)) return refuse("the sequence was not drawn from this pool" + at);
    if (const char *why = ignis_seq_restore_refusal(*seq)) return refuse(why + at);
    // Every column writes its position, drafted or not, and the head's chain past them: the whole
    // window must fit.
    const uint64_t room = std::min<uint64_t>(ignis_seq_token_capacity(*seq), fn.max_context_tokens);
    const uint32_t written = verify::written_positions(k, drafted, mtp);
    if (seq->position + written > room) {
      return refuse("the lane has no room for the " + std::to_string(written) + " positions a verify round writes" + at +
                    "; run it in a one-token round");
    }
    // GitHub #814: its drafter's window holds every position before the frontier, or the round would
    // draft from a stale one. GitHub #816: every move carries the window and its frontier (a state
    // section), so a restored or claimed lane stands here as one never moved: no path trails.
    if (fn.dflash2 != nullptr && seq->dflash2_position != seq->position) {
      return refuse("the lane's DFlash2 window stands at " + std::to_string(seq->dflash2_position) +
                    ", not at its frontier " + std::to_string(seq->position) + at);
    }
    const ignis_sampling_params &lane = sampling[i];
    if (!step::sampling_size_ok(lane)) return refuse("unrecognized ignis_sampling_params size" + at);
    if (!step::unconstrained(lane)) return refuse("a permitted token set cannot ride a verify round" + at);
    if (lane.stop_id_count != 0 && lane.stop_ids == nullptr) return refuse("stop_ids is null with a count" + at);
    uint32_t extent = options->drafts == nullptr ? 0 : k;
    if (options->draft_counts != nullptr) extent = std::min(extent, options->draft_counts[i]);
    if (lane.remaining_tokens != 0) extent = std::min(extent, lane.remaining_tokens - 1);
    configs[i] = step::to_sampling_config(lane, pool->token_counts_for(seq->slot));
    anchors[i] = seq->pending_token;
    slots[i] = seq->slot;
    positions[i] = static_cast<int32_t>(seq->position);
    if (seq->rope_delta != 0 && !fn.vision()) return refuse("a sequence with a rope delta on a load without vision" + at);
    rope_deltas[i] = seq->rope_delta;
    extents[i] = static_cast<int32_t>(extent);
    valid[i] = static_cast<int32_t>(extent + 1);
    for (uint32_t j = 0; j < columns; ++j) {
      int32_t id = anchors[i];
      if (j >= 1 && j <= extent) {
        id = options->drafts[i * k + (j - 1)];
        if (id < 0 || id >= g.vocab) return refuse("draft id " + std::to_string(id) + at + " is outside the vocabulary");
        drafts[i * k + (j - 1)] = id;
      }
      ids[i * columns + j] = id;
    }
    if (forced != nullptr) {
      if (lane.greedy == 0 && lane.temperature > 0.0F) return refuse("a teacher-forced round is greedy; the lane samples" + at);
      const IgnisForcedVerdict verdict =
          ignis_teacher_forced_verdict(anchors[i], drafts.data() + i * k, forced + i * columns, extents[i],
                                       static_cast<int32_t>(g.vocab), lane.stop_ids, lane.stop_id_count,
                                       forced_licensed.data() + i * columns);
      if (verdict.refused) {
        return refuse("forced token " + std::to_string(forced[i * columns + verdict.accepted]) + " after " +
                      std::to_string(verdict.accepted) + " drafts" + at + " cannot be the run's successor");
      }
      forced_accepted[i] = verdict.accepted;
    }
  }

  // GitHub #976: under the sampled draft, the row each lane's drafts were drawn into by the last round
  // that drafted, or -1 (none drawn there, or drafts a caller made): one-hot on the draft.
  std::vector<int32_t> drawn_from(batch_size, -1);
  for (uint64_t i = 0; state.rule.sampled && i < batch_size; ++i) {
    drawn_from[i] = verify::drawn_row(state, sequences[i]->draws_id, sequences[i]->position, drafts.data() + i * k,
                                      static_cast<uint32_t>(extents[i]));
  }
  // This round's draws overwrite those rows, whether it ends well or not.
  if (state.rule.sampled) {
    for (verify::State::Drawn &d : state.drawn) d = {};
  }

  const auto began = std::chrono::steady_clock::now();
  cudaStream_t stream = model->stream;
  const std::size_t row_bytes = static_cast<std::size_t>(g.ngram_heads) * g.ngram_row_bytes();
  const std::size_t lane_bytes = batch_size * sizeof(int32_t);
  const std::size_t ngram_bytes = rows * row_bytes;
  std::string error;
  verify::Sections sections;
  if (!verify::sections_of(*pool, g, gdn_layers_of(fn), &sections, &error)) return refuse(error);
  const std::size_t at = width - 1;
  const bool use_graph = state.ready[at][k - 1] && fn.captured_pool == pool;
  // GitHub #820: pass graphs captured with the n-gram gate take every column's rows in the gate's
  // mapped block, a source's after the pass's launch (ngram_gate.h); an eager pass stages them
  // before it, a source's asked for first.
  const bool gated = use_graph && fn.ngram_gate.verify_gated();
  const bool rows_after_launch = gated && source != nullptr;
  // And with the mapped hand-backs the pass returns its accept there and the commit the next drafts,
  // unless the round's logits are copied out: that round waits for its stream as before.
  const bool published = use_graph && fn.ngram_gate.verify_publishes() && options->out_logits == nullptr;
  std::vector<uint8_t> sourced;
  const uint8_t *host_rows = options->ngram_rows;
  if (source != nullptr && !rows_after_launch) {
    sourced.resize(ngram_bytes);
    if (source->fill(source->context, sourced.data(), ngram_bytes) != 0) {
      return refuse("the n-gram rows' source has none for this round");
    }
    host_rows = sourced.data();
  }
  uint64_t ticket = 0;
  if (gated || published) {
    // The previous round's graphs are done with the block: its host saw their hand-backs, or
    // synchronized.
    ticket = fn.ngram_gate.begin();
    // A pass with no gate (the whole table in RAM) stages its rows below: the block takes none.
    if (gated && !rows_after_launch) {
      std::memcpy(fn.ngram_gate.rows(), host_rows, ngram_bytes);
      fn.ngram_gate.deliver(ticket);
    }
  }
  const auto stage = [&](void *dst, const void *src, std::size_t bytes, const char *what) {
    return check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream), std::string("staging ") + what,
                      &error);
  };
  // GitHub #836: pass and commit graphs that take their inputs (round_inputs.h) have them written
  // into the verify block and queue no copy; the previous round's graphs took theirs long before
  // its hand-backs.
  const bool mapped = use_graph && fn.verify_graphs_take_inputs;
  const VerifyInputs in = verify_inputs_layout(fn);
  unsigned char *const block = fn.verify_mapped_inputs.host();
  if (mapped) {
    std::memcpy(block + in.configs, configs.data(), batch_size * sizeof(configs[0]));
    std::memcpy(block + in.ids, ids.data(), rows * sizeof(int32_t));
    std::memcpy(block + in.slots, slots.data(), lane_bytes);
    std::memcpy(block + in.positions, positions.data(), lane_bytes);
    if (fn.vision()) std::memcpy(block + in.rope_deltas, rope_deltas.data(), lane_bytes);
    if (!gated) std::memcpy(block + in.ngram, host_rows, ngram_bytes);
    std::memcpy(block + in.valid, valid.data(), lane_bytes);
    std::memcpy(block + in.extents, extents.data(), lane_bytes);
    std::memcpy(block + in.anchors, anchors.data(), lane_bytes);
    std::memcpy(block + in.drafts, drafts.data(), drafts.size() * sizeof(int32_t));
    std::memcpy(block + in.drawn_from, drawn_from.data(), lane_bytes);
    std::atomic_thread_fence(std::memory_order_seq_cst);
  }
  fn.gpu_clock.begin(stream);
  bool ok = mapped ||
            (stage(model->sampling_decode_configs->p, configs.data(), batch_size * sizeof(configs[0]), "the configs") &&
            stage(fn.token_ids->p, ids.data(), rows * sizeof(int32_t), "the ids") &&
            stage(fn.slots->p, slots.data(), lane_bytes, "the slots") &&
            stage(fn.positions->p, positions.data(), lane_bytes, "the positions") &&
            (!fn.vision() || stage(fn.rope_deltas, rope_deltas.data(), lane_bytes, "the rope deltas")) &&
            (gated || stage(fn.ngram_rows->p, host_rows, ngram_bytes, "the n-gram rows")) &&
            stage(state.valid_columns->p, valid.data(), lane_bytes, "the valid columns") &&
            stage(state.extents->p, extents.data(), lane_bytes, "the extents") &&
            // The accept RNG's position base is the frontier, as a one-token round keys its draw.
            stage(state.lengths->p, positions.data(), lane_bytes, "the accept lengths") &&
            stage(state.anchors->p, anchors.data(), lane_bytes, "the anchors") &&
            (k == 0 || stage(state.drafts->p, drafts.data(), drafts.size() * sizeof(int32_t), "the drafts")) &&
            (state.draws.from == nullptr ||
             stage(state.draws.from->p, drawn_from.data(), lane_bytes, "the drawn drafts' rows")));
  if (!ok) return refuse(error);

  Views views = views_of(fn, pool);
  const auto fail = [&](const std::string &what) {
    (void)ignis_residency_join(fn.residency, stream);
    (void)cudaStreamSynchronize(stream);
    return refuse("the verify round failed: " + what + "; its lanes are not usable past it, release them");
  };

  // GitHub #1006: the pass writes a row a column for each lane's window into the decode logits, and an
  // MTP load's commit drafts into the first rows again: every column a repair could read a kept draw
  // from is stamped written over, on the host before the work is enqueued (kept_scores.h). GitHub
  // #994: a lane whose run the host cuts keeps its pending token's column under this stamp.
  const uint64_t pass_stamp = fn.kept_columns.write_all();

  // The pass.
  if (use_graph) {
    // The GPU clock's stamp of the inputs' end, before the launch (GitHub #836).
    fn.gpu_clock.staged(stream, kPassLaunch);
    ok = ignis_residency_join(fn.residency, stream) == 0 &&
         check_cuda(cudaGraphLaunch(state.pass_exec[at][k - 1], stream), "cudaGraphLaunch(verify pass)", &error);
    fn.gpu_clock.launched();
    if (!ok && error.empty()) error = std::string("ignis_residency_join: ") + ignis_residency_last_error();
  } else {
    ok = run_pass(model, fn, views.ctx, sections, width, k, &error) == 0;
  }
  // GitHub #820: a host that will not block in a synchronize flushes the driver's queue once, so the
  // pass starts now; then every column's rows from the source while the pass's first layers run,
  // delivered, or the ticket aborted (the gate then zeroes the device's rows, and the round fails
  // below).
  if (ok && (rows_after_launch || published) && cudaStreamQuery(stream) == cudaErrorNotReady) (void)cudaGetLastError();
  fn.gpu_clock.flushed();
  if (rows_after_launch) {
    if (ok && source->fill(source->context, fn.ngram_gate.rows(), ngram_bytes) == 0) {
      fn.ngram_gate.deliver(ticket);
    } else {
      fn.ngram_gate.abort(ticket);
      if (ok) error = "the n-gram rows' source had none after the pass's launch";
      ok = false;
    }
  }
  std::vector<int32_t> licensed(rows, 0), accepted(batch_size, 0);
  if (published && ok) {
    fn.gpu_clock.end(stream);
    // The pass's last kernel wrote its accept, then the ticket: every node before it is done.
    ok = fn.ngram_gate.await_accepted(ticket, stream, &error) == 0;
    if (ok) {
      std::copy(fn.ngram_gate.licensed(), fn.ngram_gate.licensed() + rows, licensed.begin());
      std::copy(fn.ngram_gate.accepted(), fn.ngram_gate.accepted() + batch_size, accepted.begin());
    }
  } else {
    // The round's logits copy (GitHub #329 item 5): every column's row, read before the commit, whose
    // MTP head writes its own logits into the same buffer.
    ok = ok && (options->out_logits == nullptr ||
                check_cuda(cudaMemcpyAsync(options->out_logits, model->sampling_decode_logits->p,
                                           rows * static_cast<std::size_t>(g.vocab) * sizeof(uint16_t),
                                           cudaMemcpyDeviceToHost, stream),
                           "reading the logits", &error));
    ok = ok &&
         check_cuda(cudaMemcpyAsync(licensed.data(), state.licensed->p, rows * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                    stream),
                    "reading the licensed tokens", &error) &&
         check_cuda(cudaMemcpyAsync(accepted.data(), state.accepted->p, lane_bytes, cudaMemcpyDeviceToHost, stream),
                    "reading the accepted counts", &error);
    fn.gpu_clock.end(stream);
    ok = ok && check_cuda(cudaStreamSynchronize(stream), "the pass's synchronize", &error);
  }
  fn.gpu_clock.add();
  // The rows the gate let through were this round's, or the round fails.
  if (ok && gated) {
    error = fn.ngram_gate.refusal(ticket);
    ok = error.empty();
  }
  if (!ok) return fail(error);
  // GitHub #872: a forced round's verdict is its recording's, decided before the pass.
  if (forced != nullptr) {
    licensed = forced_licensed;
    accepted = forced_accepted;
  }

  // The host half: each lane's run, [a, d_1 .. d_n] with licensed[n] after it, and its cut. GitHub
  // #994: a lane the host cuts keeps the prefix of its run the host returns -- a grammar's, up to its
  // first miss -- and the draft after it waits as its pending token; every other lane keeps its run
  // whole, the cut it always had. NULL on every round no lane of which is held to a grammar.
  const uint8_t *host_cut_lanes = options->host_cut != nullptr ? options->host_cut_lanes : nullptr;
  std::vector<int32_t> committed(batch_size, 0), pending(batch_size, -1), run(columns, 0);
  std::vector<bool> redirected(batch_size, false);
  for (uint64_t i = 0; i < batch_size; ++i) {
    const int32_t n = accepted[i];
    if (n < 0 || n > extents[i]) {
      return fail("the accept reported " + std::to_string(n) + " drafts for an extent of " + std::to_string(extents[i]));
    }
    const int32_t *lane_licensed = licensed.data() + i * columns;
    run[0] = anchors[i];
    for (int32_t j = 0; j < n; ++j) run[j + 1] = lane_licensed[j];
    int32_t keep = n + 1;
    if (host_cut_lanes != nullptr && host_cut_lanes[i] != 0) {
      keep = options->host_cut(options->host_cut_context, i, run.data(), n + 1);
      if (keep < 1 || keep > n + 1) {
        return fail("the host's cut of lane " + std::to_string(i) + " kept " + std::to_string(keep) +
                    " tokens of a run of " + std::to_string(n + 1) + " (1.." + std::to_string(n + 1) +
                    ", or the host failed)");
      }
    }
    const IgnisRoundCut cut = ignis_cut_host_kept_run(run.data(), lane_licensed, keep, sampling[i].stop_ids,
                                                      sampling[i].stop_id_count, sampling[i].reasoning_close_id);
    committed[i] = cut.committed;
    pending[i] = cut.next_pending;
    redirected[i] = cut.redirected;
    for (int32_t j = 0; j < cut.committed; ++j) out_token_ids[i * columns + j] = run[j];
  }

  // GitHub #994: a lane the host cut keeps its pending token's scores -- the pass's column the cut
  // ended at, `committed - 1` of its window's -- for a repair (none for a redirected `</think>`). An
  // MTP load's commit writes its first `width` columns again: a kept column there is copied, one
  // device row before the commit, to one it does not reach (kept_scores.h), under a stamp of its own.
  // Every other lane keeps nothing: no copy.
  std::vector<int32_t> kept_at;
  std::vector<uint64_t> kept_stamps;
  if (host_cut_lanes != nullptr) {
    kept_stamps.assign(batch_size, pass_stamp);
    std::vector<int32_t> cut_columns(batch_size, -1);
    for (uint64_t i = 0; i < batch_size; ++i) {
      if (host_cut_lanes[i] != 0 && !redirected[i]) cut_columns[i] = static_cast<int32_t>(i * columns) + committed[i] - 1;
    }
    kept_at = surviving_columns(cut_columns, mtp ? width : 0, fn.kept_columns.columns());
    const std::size_t row_bytes_kept = static_cast<std::size_t>(g.vocab) * sizeof(uint16_t);
    auto *logits_rows = static_cast<uint8_t *>(model->sampling_decode_logits->p);
    for (uint64_t i = 0; i < batch_size; ++i) {
      if (kept_at[i] < 0 || kept_at[i] == cut_columns[i]) continue;
      if (!check_cuda(cudaMemcpyAsync(logits_rows + static_cast<std::size_t>(kept_at[i]) * row_bytes_kept,
                                      logits_rows + static_cast<std::size_t>(cut_columns[i]) * row_bytes_kept,
                                      row_bytes_kept, cudaMemcpyDeviceToDevice, stream),
                      "keeping a cut lane's scores", &error)) {
        return fail(error);
      }
      kept_stamps[i] = fn.kept_columns.write(static_cast<uint32_t>(kept_at[i]), 1);
    }
  }
  // The MTP head's commit writes its first columns again, one a lane.
  if (mtp) fn.kept_columns.write(0, width);

  // The commit, and on an MTP load the next round's drafts: the head's chain runs at the positions
  // past each lane's new frontier. A redirected lane's successor of its last committed column is
  // `</think>`, not the stop id the pass licensed there: the head's entry and first draft at that
  // column read it from the licensed tokens, so it goes in first.
  // GitHub #836: into the verify block for a commit graph that takes its inputs, else staged; a
  // redirected successor, at a column the round decides, is staged either way.
  const auto put = [&](std::size_t offset, void *dst, const void *src, std::size_t bytes, const char *what) {
    if (!mapped) return stage(dst, src, bytes, what);
    std::memcpy(block + offset, src, bytes);
    return true;
  };
  fn.gpu_clock.begin(stream);
  ok = put(in.commit, state.commit->p, committed.data(), lane_bytes, "the committed counts");
  for (uint64_t i = 0; ok && mtp && i < batch_size; ++i) {
    if (redirected[i]) {
      ok = stage(static_cast<int32_t *>(state.licensed->p) + i * columns + (committed[i] - 1), &pending[i],
                 sizeof(int32_t), "a redirected successor");
    }
  }
  std::vector<int32_t> next_drafts(drafts_next ? static_cast<std::size_t>(width) * drafted : 0, -1);
  // GitHub #829: the chance the DFlash2 drafter states for each of them; GitHub #833: an MTP head on
  // a draft vocabulary states them too.
  const bool mtp_chances = mtp && fn.draft_vocab != nullptr;
  std::vector<float> next_chances(fn.dflash2 != nullptr || mtp_chances ? next_drafts.size() : 0, 0.0F);
  // GitHub #814: what a DFlash2 load's commit reads (dflash2.h): each column's position for the append,
  // and for the next round's proposal each lane's new pending token, its new frontier, the columns
  // its room holds there (of the width's window's block, GitHub #829), and its slot.
  std::vector<int32_t> append_positions, next_anchors, next_bases, next_valid;
  if (ok && fn.dflash2 != nullptr) {
    for (uint64_t i = 0; i < batch_size; ++i) {
      for (uint32_t j = 0; j < columns; ++j) append_positions.push_back(positions[i] + static_cast<int32_t>(j));
      const int64_t room = static_cast<int64_t>(
          std::min<uint64_t>(ignis_seq_token_capacity(*sequences[i]), fn.max_context_tokens));
      next_anchors.push_back(pending[i]);
      next_bases.push_back(positions[i] + committed[i]);
      next_valid.push_back(static_cast<int32_t>(
          std::clamp<int64_t>(room - next_bases.back(), 1, static_cast<int64_t>(drafted) + 1)));
    }
    const IgnisVerifyRound &round = fn.dflash2->round;
    // A commit that takes its inputs reads the slots the pass's took (the block's own, unchanged).
    ok = put(in.append_positions, fn.dflash2->append_positions->p, append_positions.data(),
             append_positions.size() * sizeof(int32_t), "the DFlash2 append's positions") &&
         put(in.next_anchors, round.anchors->p, next_anchors.data(), lane_bytes, "the DFlash2 anchors") &&
         put(in.next_bases, round.base_positions->p, next_bases.data(), lane_bytes, "the DFlash2 base positions") &&
         put(in.next_valid, round.valid_columns->p, next_valid.data(), lane_bytes, "the DFlash2 valid columns") &&
         (mapped || stage(model->decode_graph_slots->p, slots.data(), lane_bytes, "the DFlash2 slots"));
  }
  // GitHub #833: the chain drafts the width's window past the round's.
  if (ok && mtp && drafted > 1) {
    std::vector<int32_t> chain(static_cast<std::size_t>(drafted - 1) * width);
    for (uint32_t step = 1; step < drafted; ++step) {
      for (uint64_t i = 0; i < batch_size; ++i) chain[(step - 1) * width + i] = positions[i] + committed[i] - 1 + step;
    }
    ok = put(in.chain, state.chain_positions->p, chain.data(), chain.size() * sizeof(int32_t), "the chain's positions");
  }
  if (mapped) std::atomic_thread_fence(std::memory_order_seq_cst);
  if (ok && use_graph) {
    fn.gpu_clock.staged(stream, kCommitLaunch);
    ok = check_cuda(cudaGraphLaunch(state.commit_exec[at][k - 1], stream), "cudaGraphLaunch(verify commit)", &error);
    fn.gpu_clock.launched();
    // A host that will not block in a synchronize flushes the driver's queue once (GitHub #820).
    if (ok && published && cudaStreamQuery(stream) == cudaErrorNotReady) (void)cudaGetLastError();
    fn.gpu_clock.flushed();
  } else if (ok) {
    ok = run_commit(model, fn, views.ctx, sections, width, k, &error) == 0;
  }
  if (published && ok) {
    fn.gpu_clock.end(stream);
    // The commit's last kernel wrote the next drafts, then the ticket: every node before it is done.
    ok = fn.ngram_gate.await_drawn(ticket, stream, &error) == 0;
    if (ok) std::copy(fn.ngram_gate.drafts(), fn.ngram_gate.drafts() + next_drafts.size(), next_drafts.begin());
    if (ok) std::copy(fn.ngram_gate.chances(), fn.ngram_gate.chances() + next_chances.size(), next_chances.begin());
  } else {
    ok = ok && (!mtp || check_cuda(cudaMemcpyAsync(next_drafts.data(), state.drafts_out->p,
                                                   next_drafts.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream),
                                   "reading the drafts", &error));
    ok = ok && (!mtp_chances || check_cuda(cudaMemcpyAsync(next_chances.data(), state.chances_out->p,
                                                           next_chances.size() * sizeof(float), cudaMemcpyDeviceToHost,
                                                           stream),
                                           "reading the drafts' chances", &error));
    ok = ok && (fn.dflash2 == nullptr ||
                check_cuda(cudaMemcpyAsync(next_drafts.data(), fn.dflash2->round.drafts->p,
                                           next_drafts.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream),
                           "reading the DFlash2 drafts", &error) &&
                check_cuda(cudaMemcpyAsync(next_chances.data(), fn.dflash2->chances->p,
                                           next_chances.size() * sizeof(float), cudaMemcpyDeviceToHost, stream),
                           "reading the DFlash2 drafts' chances", &error));
    fn.gpu_clock.end(stream);
    ok = ok && check_cuda(cudaStreamSynchronize(stream), "the commit's synchronize", &error);
  }
  fn.gpu_clock.add();
  if (!ok) return fail(error);

  // The penalty rows: at temperature > 0 the accept counted every licensed token; the ones past a
  // cut run were never emitted, so their counts come back off, and a redirected lane's count of the
  // stop id `</think>` replaced moves to `</think>` (the 27B's rule, step.cu).
  std::vector<std::pair<int32_t *, int32_t>> rollback;
  for (uint64_t i = 0; i < batch_size; ++i) {
    if (!(configs[i].temperature > 0.0F) || configs[i].token_counts == nullptr) continue;
    for (int32_t j = committed[i]; j < accepted[i] + 1; ++j) {
      rollback.emplace_back(configs[i].token_counts + licensed[i * columns + j], -1);
    }
    if (redirected[i]) {
      step::redirect_penalty_move(configs[i], licensed[i * columns + committed[i] - 1], pending[i], &rollback);
    }
  }
  if (!rollback.empty()) {
    ok = check_cuda(step::adjust_penalty_counts(rollback, stream), "the penalty rollback", &error);
    if (!ok) return fail(error);
  }

  for (uint64_t i = 0; i < batch_size; ++i) {
    sequences[i]->pending_token = pending[i];
    sequences[i]->kept = ignis_kept_scores{};
    // GitHub #994: a lane the host cut keeps its pending token's column, where the commit left it;
    // its penalty count is the accept's, which the rollback above kept.
    if (!kept_at.empty() && kept_at[i] >= 0) {
      ignis_kept_scores &kept = sequences[i]->kept;
      kept.column = kept_at[i];
      kept.epoch = kept_stamps[i];
      kept.position = positions[i] + committed[i] - 1;
      kept.counted = configs[i].temperature > 0.0F && configs[i].token_counts != nullptr;
    }
    advance_frontiers(sequences[i], static_cast<uint32_t>(committed[i]));
    // GitHub #976: lane i's q is row i's until the next round that drafts.
    if (state.rule.sampled && configs[i].temperature > 0.0F) {
      state.drawn[i] = {sequences[i]->draws_id, sequences[i]->position,
                        std::vector<int32_t>(next_drafts.begin() + static_cast<std::ptrdiff_t>(i * drafted),
                                             next_drafts.begin() + static_cast<std::ptrdiff_t>((i + 1) * drafted))};
    }
    if (fn.dflash2 != nullptr) sequences[i]->dflash2_position = sequences[i]->position;
    // GitHub #829: the next round's drafts are the width's window's, whatever this round's.
    if (options->out_drafts != nullptr) {
      for (uint32_t j = 0; j < drafted; ++j) {
        options->out_drafts[i * drafted + j] = drafts_next ? next_drafts[i * drafted + j] : -1;
      }
    }
    if (options->out_draft_chances != nullptr) {
      for (uint32_t j = 0; j < drafted; ++j) {
        options->out_draft_chances[i * drafted + j] = next_chances.empty() ? 0.0F : next_chances[i * drafted + j];
      }
    }
    options->out_committed_counts[i] = committed[i];
    if (options->out_reasoning_redirected != nullptr) options->out_reasoning_redirected[i] = redirected[i] ? 1 : 0;
    if (options->out_extents != nullptr) options->out_extents[i] = static_cast<uint32_t>(extents[i]);
    if (options->out_permitted_probs != nullptr) options->out_permitted_probs[i] = 0.0F;
  }
  model->last_step_micros = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - began).count());
  model->last_step_kernel_count = static_cast<uint64_t>(g.layers);
  model->last_step_graph_launches = use_graph ? 2 : 0;
  return 0;
}

}  // namespace ignis::flash_next
