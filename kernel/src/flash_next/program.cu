// ignis kernel leaf -- the Flash-Next program (spec flash-next/04, GitHub #302, slice S1; OURS,
// ADR 0043). See program.h for what a load holds and flash_next_internal.h for the layer.
//
// One forward, for a prefill chunk and a decode round alike: embed the call's ids into every
// hyper-connection stream, then per decoder layer
//   the n-gram embedding (its layer only), the attention mix, GDN or (the indexer's selection,
//   then QSA attention), the inject; the MoE mix, this layer's router, the residency step's
//   demand half, the routed experts (the decode route for a round, the prefill route for a
//   chunk), the combine, the inject -- and beside them, the shared expert on a branch of its
//   own (forked after the mix, joined at the combine) and, on the branch residency forks, the
//   next layer's router on the same input (the lookahead residency ranks) and the step's
//   prefetch half;
// then the head (the final mixer and lm_head) on the rows that are drawn from. Since GitHub #306's
// decode fusion (fusion.h) each inject -- the MoE's with its combine -- is handed to the next mix,
// which on a one-lane decode round applies it inside its own first launch, and a round's selection
// is made inside residency's demand launch. Since GitHub #856 a load that holds every expert on the
// card runs neither the residency step nor its branch: its slot tables are fixed at the admission,
// and the router's own launch selects (FlashNextModel::fixed_slots).
//
// A chunk is one lane of up to prefill_chunk_tokens tokens, run eagerly out of the handle's
// scratch arena (at the full width, its forward as one captured graph: prefill_graph.h), its
// frontiers advanced once the chunk's work is confirmed complete. A round is
// 1..decode_lanes lanes of one token, out of the decode arena, with everything that changes
// between rounds (ids, slots, positions, n-gram rows, sampling configs) staged at stable
// addresses first -- so the same op sequence replays from a graph captured per width.

#include "program.h"

#include "dflash2.h"

#include "attention_readout.h"
#include "bind.h"
#include "embed_head.h"
#include "fusion.h"
#include "gdn.h"
#include "heads.h"
#include "hc.h"
#include "hc_prompt8.h"
#include "indexer.h"
#include "int8_prompt.h"
#include "qsa.h"
#include "qsa_decode.h"
#include "mtp.h"
#include "qsa_sparse.h"
#include "routing_trace.h"
#include "verify.h"

#include "ignis_dense_prefill.h"
#include "ignis_f6_linear.h"
#include "ignis_fn_residual_tap.h"
#include "ignis_fp8_linear.h"
#include "ignis_image_gemm.h"
#include "ignis_reasoning_redirect.h"
#include "ignis_seq_internal.h"
#include "../experts_w8a8_tiles.h"
#include "../full_rate.h"
#include "../gdn_prefill.h"
#include "../moe_common.cuh"
#include "../permitted_tokens.h"
#include "../process_environment.h"
#include "../step_internal.h"

#include "ninfer/ops/rope.h"
#include "ninfer/ops/sampling.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <limits>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace ignis::flash_next {

namespace {

std::size_t aligned(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

// The routed experts' decode kernel. The default is the selected route (#824): the register
// kernel's units and bits, each expert's on the tokens that selected it, which a round of several
// rows pays for once per selection instead of once per row. The staged kernel is faster alone at
// one token (20.9 against 25.4 us a layer on Flash-Next) but served it was within noise there and
// its reduction order moves every text (docs/findings/2026-10-08-flash-next-routed-experts-
// staged.md): IGNIS_FN_MOE_STAGED=1 opts in to it, read once per process.
uint32_t moe_decode_route() {
  static const uint32_t route = [] {
    const char *env = std::getenv("IGNIS_FN_MOE_STAGED");
    return env != nullptr && env[0] == '1' ? IGNIS_MOE_DECODE_TICKETS : IGNIS_MOE_DECODE_SELECTED;
  }();
  return route;
}

// Whether routed experts are of Qwen4-35B-A3B's sizes, which some of their kernels are built for alone.
bool qwen4_experts(const ignis_moe_geometry &moe) {
  const ignis_moe_geometry qwen4 = IGNIS_MOE_QWEN4_35B_A3B;
  return moe.hidden == qwen4.hidden && moe.experts == qwen4.experts && moe.top_k == qwen4.top_k &&
         moe.intermediate == qwen4.intermediate;
}

// The routed experts' prefill kernels (GitHub #825, #940): Qwen4-35B-A3B's trellis experts take
// the integer route (W8A8), which moves their prompt's bits within the quality rule; Flash-Next
// the F16 route, its bits until it has passed its own quality checks again; an NVFP4 file's
// experts have their own prompt entry, which reads no route (F16 stands there).
// The measurement switch IGNIS_MOE_PREFILL, read at each load (process_environment.h), names one:
// `f16` on either model; `w8a8` on Qwen4-35B-A3B's trellis experts alone, the integer route being
// theirs, so Flash-Next's load refuses it by name (an NVFP4 file's experts run their own entry
// whatever it names); `w8a8-split` (GitHub #959) the same route's bits on its split kernels, on
// Qwen4-35B-A3B's trellis experts alone as well. Throws std::invalid_argument, naming the variable,
// on that and on any other value; on the `w8a8` route, also on a value of IGNIS_MOE_W8A8_TILES or
// IGNIS_MOE_W8A8_DOWN_WAVE (experts_w8a8_tiles.h, GitHub #959) it does not know.
enum class MoePrefill { Unset, F16, W8a8, W8a8Split };

uint32_t moe_prefill_route(const ignis_moe_geometry &moe, uint32_t expert_format) {
  const MoePrefill named = ignis::named_switch(
      "IGNIS_MOE_PREFILL", MoePrefill::Unset,
      {{"f16", MoePrefill::F16}, {"w8a8", MoePrefill::W8a8}, {"w8a8-split", MoePrefill::W8a8Split}});
  if (expert_format != IGNIS_MOE_FORMAT_TRELLIS) return IGNIS_MOE_PREFILL_F16;
  const bool is_qwen4 = qwen4_experts(moe);
  if ((named == MoePrefill::W8a8 || named == MoePrefill::W8a8Split) && !is_qwen4) {
    throw std::invalid_argument(std::string("IGNIS_MOE_PREFILL=") + (named == MoePrefill::W8a8 ? "w8a8" : "w8a8-split") +
                                " names the integer prefill route, which Qwen4-35B-A3B's trellis experts alone take; this "
                                "load's are Qwen3.8-Flash-Next's: unset it, or name f16");
  }
  if (named == MoePrefill::F16) return IGNIS_MOE_PREFILL_F16;
  if (named == MoePrefill::W8a8Split) return IGNIS_MOE_PREFILL_W8A8_SPLIT;
  if (named != MoePrefill::W8a8 && !is_qwen4) return IGNIS_MOE_PREFILL_F16;
  // GitHub #959 round 3: IGNIS_MOE_W8A8_TILES, read again at each call of the route, refuses the load here;
  // round 4: so does IGNIS_MOE_W8A8_DOWN_WAVE.
  (void)ignis::launch_plan::experts_w8a8_tiles_switch();
  (void)ignis::launch_plan::experts_w8a8_down_wave_switch();
  return IGNIS_MOE_PREFILL_W8A8;
}

// The rows of a span-logits block (the measurement readout): the head over this many rows at a
// time, their logits in the chunk's scratch, then copied out.
constexpr int32_t kSpanLogitRows = 32;

// The MoE workspace's decode regions: the decode route's one launch at the load's widest decode
// call. A verify round past it runs in launches of this many rows, or on a verify route whose rows
// those regions hold already or that takes none of them (fn_moe_experts; GitHub #983, #986), so the
// regions (quadratic in it) stay the default's.
uint32_t moe_decode_tokens(const FlashNextModel &fn) {
  return std::min<uint32_t>(fn.decode_rows, IGNIS_MOE_DECODE_MAX_TOKENS);
}

ignis_moe_workspace moe_workspace(const FlashNextModel &fn) {
  return ignis_moe_workspace{fn.moe_workspace->p, moe_decode_tokens(fn), fn.prefill_chunk_tokens, moe_decode_route(),
                             fn.g.moe(), fn.moe_prefill_route};
}

}  // namespace

// GitHub #831: every decode round and every verify round of the default budget is a call whose rows
// Qwen4-35B-A3B's sparse attention splits as one-row calls.
static_assert(qsa::kMaxDecodeLanes <= sparse::kOneRowSplitRows &&
                  static_cast<int32_t>(verify::kDefaultRows) <= sparse::kOneRowSplitRows,
              "a decode round, and a verify round of the default budget, split as one-row calls");
// GitHub #838: a Qwen4-35B-A3B verify call's launches are calls the decode routes take: the
// attention's one-row split, and the GEMV of the linears that do not take the verify launch
// (takes_verify_launch, GitHub #983).
static_assert(kVerifyLaunchRows == sparse::kOneRowSplitRows && kVerifyLaunchRows <= IGNIS_FP8_GEMV_MAX_TOKENS,
              "a verify call's launches split as one-row calls and take the GEMV");

// The KV positions a decode round's indexer and attention are sized for: the context, past the
// dense threshold so a round is never dense (flash_next_internal.h: a decode graph's selection is
// always written).
int32_t decode_max_visible(const FlashNextModel &fn) {
  return std::max<int32_t>(static_cast<int32_t>(fn.max_context_tokens), fn.g.dense_threshold() + 1);
}

namespace {

// The ops' peak in the arena over one call of `rows` rows, `tokens` per lane, at most
// `max_visible` visible positions. The ops run one after another, each in its own scope; only
// the selection a QSA layer's indexer writes and its attention reads is held across two.
std::size_t call_scratch_bytes(const Geometry &g, int32_t kv_format, int32_t rows, int32_t tokens,
                               int32_t max_visible, bool span_head) {
  const std::size_t selection =
      aligned(static_cast<std::size_t>(rows) * g.selection_width() * sizeof(int32_t)) +
      aligned(static_cast<std::size_t>(rows) * sizeof(int32_t));
  // A decode call's listed hq rows are all its rows (a verify round's columns among them); a
  // prefill call decodes its visible rows instead (below), its listed line kept at a round's lanes.
  const int32_t listed = tokens == 1 ? rows : std::min(rows, qsa::kMaxDecodeLanes);
  std::size_t attention = fn_qsa_attention_scratch_bytes(g, rows, listed, tokens == 1 ? verify_launch_rows(g, rows) : 0);
  if (kv_format == IGNIS_KV_FORMAT_HQ_E8_2B && tokens > 1) {
    // A sparse prefill call decodes every visible row of the lane (S3's plan line); a Qwen4-35B-A3B
    // one its far and window rows (GitHub #891).
    attention += 2 * aligned(sparse::prompt_hq_bytes(g, rows, max_visible));
  }
  const std::size_t qsa = selection + std::max(fn_indexer_select_scratch_bytes(g, rows, max_visible), attention);
  const int32_t head_rows = span_head ? kSpanLogitRows : 1;
  const std::size_t head =
      aligned(static_cast<std::size_t>(head_rows) * g.vocab * sizeof(__nv_bfloat16)) + fn_head_scratch_bytes(g, head_rows);
  const std::size_t peak = std::max({fn_hc_mix_scratch_bytes(g, rows), fn_gdn_layer_scratch_bytes(g, rows), qsa,
                                     fn_ngram_add_scratch_bytes(g, rows), head});
  // Each scope's alignment.
  return peak + 4096;
}

int32_t attention_layers(const FlashNextModel &fn) {
  int32_t n = 0;
  for (const LayerWeights &layer : fn.weights->layers) n += layer.attention ? 1 : 0;
  return n;
}

int32_t gdn_layers(const FlashNextModel &fn) {
  return static_cast<int32_t>(fn.weights->layers.size()) - attention_layers(fn);
}

// The pool's attention sections: the trunk's, and an MTP load's head one past them.
int32_t attention_sections(const FlashNextModel &fn) { return attention_layers(fn) + (fn.mtp != nullptr ? 1 : 0); }

// GitHub #557: the media rows a vision load stages for a prefill chunk -- the trunk's, and on an
// MTP load (GitHub #564) the head's entries' after them.
std::size_t media_row_count(const FlashNextModel &fn) {
  return static_cast<std::size_t>(fn.prefill_chunk_tokens) * (fn.mtp != nullptr ? 2 : 1);
}

// GitHub #558 (ADR 0087): a round's positions [lanes], and on a vision load its rope deltas
// [lanes] after them, in one buffer: the deltas sit in the positions' own 256-byte alignment, so
// a vision load's line is a text load's.
std::size_t positions_bytes(const FlashNextModel &fn) {
  static_assert(2 * IGNIS_DECODE_MAX_BATCH * sizeof(int32_t) <= 256,
                "a round's rope deltas fit in its positions' alignment (max_decode_lanes)");
  return static_cast<std::size_t>(std::max<uint32_t>(fn.decode_lanes, 1)) * sizeof(int32_t) * (fn.vision() ? 2 : 1);
}

// GitHub #557, #558 (ADR 0087): a vision load's prefill chunk inputs -- its three axes (I32
// [3][prefill_chunk_tokens]) and its media rows (media_row_count) -- carved per chunk from the
// decode graph scratch, which no prefill reads: a chunk and a round never overlap (both run on
// the model's stream, and a prefill call synchronizes it before it returns).
std::size_t prefill_vision_inputs_bytes(const FlashNextModel &fn) {
  return aligned(3 * static_cast<std::size_t>(fn.prefill_chunk_tokens) * sizeof(int32_t)) +
         aligned(media_row_count(fn) * sizeof(int32_t));
}

// GitHub #941: the rows the shared expert's FP8 workspace holds: the widest call a prompt chunk makes,
// the load's rows or its prefill chunk, or its solo width under the solo read's loan.
int32_t shared_fp8_rows(const FlashNextModel &fn) {
  return std::max({fn.rows(), static_cast<int32_t>(fn.prefill_chunk_tokens), static_cast<int32_t>(fn.solo_tokens)});
}

// GitHub #977: whether the drafter's chain steps score their draft vocabulary on a four-bit copy of its
// rows (draft_copy.h): the MTP head's, on a list without context rows and a head the copy is made for.
// DFlash2's one head pass a round reads its 16 best from the FP8 rows.
bool drafts_on_copy(const FlashNextModel &fn) {
  return fn.speculative_backend == IGNIS_SPECULATIVE_MTP && !fn.draft_vocab_ids.empty() && !fn.draft_vocab_context &&
         draft_vocab::copy_fits(fn.weights->head, static_cast<uint32_t>(fn.draft_vocab_ids.size()));
}

Sizes plan_sizes(const FlashNextModel &fn) {
  const Geometry &g = fn.g;
  const ignis_moe_geometry moe = g.moe();
  Sizes s;
  const auto chunk = static_cast<int32_t>(fn.prefill_chunk_tokens);
  const auto lanes = static_cast<int32_t>(fn.decode_lanes);
  // A decode call's rows: a round's lanes, or a verify round's columns (whose hq rows are the
  // listed ones, as a round's: sized as one-token rows).
  const auto decode_rows = static_cast<int32_t>(fn.decode_rows);
  s.prefill_scratch = call_scratch_bytes(g, fn.kv_format, chunk, chunk, static_cast<int32_t>(fn.max_context_tokens),
                                         /*span_head=*/true);
  s.decode_scratch = call_scratch_bytes(g, fn.kv_format, decode_rows, 1, decode_max_visible(fn), /*span_head=*/false) +
                     fn_head_scratch_bytes(g, decode_rows);
  const auto rows = static_cast<std::size_t>(fn.rows());
  s.activations = aligned(rows * g.residual_width() * 2) + 2 * aligned(rows * g.hidden * 2) +
                  aligned(2 * rows * g.streams * sizeof(float)) + aligned(rows * sizeof(int32_t)) +
                  aligned(static_cast<std::size_t>(std::max(lanes, 1)) * sizeof(int32_t)) +
                  aligned(positions_bytes(fn)) + aligned(rows * g.ngram_heads * g.ngram_row_bytes());
  const std::size_t router = aligned(rows * g.experts_per_token * sizeof(int32_t)) +
                             aligned(rows * g.experts_per_token * sizeof(float)) +
                             aligned(rows * g.experts * sizeof(float));
  s.moe = aligned(ignis_moe_workspace_bytes(&moe, moe_decode_tokens(fn), fn.prefill_chunk_tokens)) +
          aligned(rows * g.hidden * sizeof(int64_t)) + 2 * router +
          aligned(rows * g.shared_intermediate * sizeof(__nv_bfloat16)) + aligned(rows * g.hidden * sizeof(float));
  // A round's logits, or a verify pass's: one row per column (the head writes them here).
  s.sampling_logits = static_cast<std::size_t>(g.vocab) * std::max<uint32_t>(IGNIS_DECODE_MAX_BATCH, fn.decode_rows) *
                      sizeof(std::uint16_t);
  s.sampling_workspace =
      std::max<std::size_t>(ninfer::ops::sampling_workspace_capacity_bytes(g.vocab, 1, IGNIS_DECODE_MAX_BATCH), 256);
  if (fn.speculative_backend != IGNIS_SPECULATIVE_NONE) {
    // GitHub #558: a vision load's commit also restores its blocks' axis records, whose room the
    // prefill scratch lends (finish_load): the line is a text load's.
    s.verify = verify::plan(g, fn.kv_format, fn.decode_lanes, fn.draft_tokens, fn.draft_row_budget,
                            attention_sections(fn), gdn_layers(fn), fn.mtp != nullptr, fn.vision(), fn.draft_rule.sampled)
                   .total();
  }
  if (fn.mtp != nullptr) {
    // The head's entries' tokens and its expert slot table; its combine beside the layer's ops.
    s.activations += aligned(rows * sizeof(int32_t)) +
                     aligned(static_cast<std::size_t>(g.experts) * 2 * sizeof(ignis_moe_slot));
    s.prefill_scratch = std::max(s.prefill_scratch, mtp::combine_scratch_bytes(g, chunk) + 4096);
    s.decode_scratch = std::max(s.decode_scratch, mtp::combine_scratch_bytes(g, decode_rows) + 4096);
  }
  // GitHub #880: a chunk's FP8 activations (fn_linear) beside the peak of the op that calls it, at
  // the widest input a matrix that takes them reads (the GDN's and the attention's output
  // projections'). GitHub #942: INT8 activations take the same bytes (ignis_dense_rowscale_
  // activation_bytes: codes, then the scales, each 256-byte aligned), and its lever the split's
  // workspace beside them (ignis_dense_rowscale_split_bytes: the card's SMs' partial sums). GitHub
  // #971: and the call's INT8 copy of its matrix, the largest of them (int8_call_copy_bytes).
  if (fn.prompt_fp8 || fn.prompt_int8) {
    const int32_t widest = std::max({g.hidden, g.gdn_value_heads * g.gdn_head_dim, g.q_heads * g.head_dim});
    s.prefill_scratch += fp8_activation_bytes(chunk, widest);
    if (fn.prompt_int8) {
      s.prefill_scratch += aligned(ignis_dense_rowscale_split_bytes()) + aligned(int8_call_copy_bytes(*fn.weights));
    }
  }
  // GitHub #941: the shared expert's own workspace, on the MoE line (its branch runs beside the
  // router and the experts, which take the prefill scratch). GitHub #942: on INT8 activations its
  // own workspace's, which holds the call's INT8 copies of its three matrices too (GitHub #971).
  if (fn.shared_fp8) s.moe += aligned(shared_fp8_bytes(shared_fp8_rows(fn), g.hidden, g.shared_intermediate));
  if (fn.shared_int8) s.moe += aligned(shared_int8_bytes(shared_fp8_rows(fn), g.hidden, g.shared_intermediate));
  // GitHub #943: the INT8 copies of the mixes on INT8, read off their shapes (a plan's descriptors
  // give the load's figure). GitHub #971: the dense matrices' and the shared expert's are their
  // calls' own, in the scratch above, where a load held them here (GitHub #942).
  s.int8_copies = fn.prompt_hc == PromptEightBit::Int8 ? int8_copy_bytes(*fn.weights) : 0;
  // GitHub #558 (ADR 0087): a vision load's prefill chunk inputs ride in the decode graph scratch,
  // which already holds them at any chunk a card serves (a round's scratch is megabytes, the
  // inputs 160 KiB at an 8,192-token chunk with MTP), so the line is a text load's; past that it
  // grows to them.
  if (fn.vision()) s.decode_scratch = std::max(s.decode_scratch, prefill_vision_inputs_bytes(fn));
  // GitHub #814: a DFlash2 load's round buffers, and each chunk's taps and their append beside the
  // forward's own peak.
  if (fn.dflash2 != nullptr) {
    s.drafter = dflash2::plan(fn.dflash2->geometry, fn.decode_lanes, fn.draft_tokens, fn.draft_row_budget).total();
    s.prefill_scratch += dflash2::prefill_scratch_bytes(fn.dflash2->geometry, chunk);
  }
  // GitHub #829: the draft vocabulary's rows, ring and selection, on the drafter's line.
  if (!fn.draft_vocab_ids.empty()) {
    s.drafter += draft_vocab::device_bytes(static_cast<uint32_t>(fn.draft_vocab_ids.size()), g.vocab,
                                           static_cast<int32_t>(fn.decode_rows), fn.draft_vocab_context);
    // GitHub #977: and the MTP head's four-bit copy of its rows.
    if (drafts_on_copy(fn)) s.drafter += draft_vocab::copy_bytes(static_cast<uint32_t>(fn.draft_vocab_ids.size()));
  }
  return s;
}

// The step ABI's sampling staging, as model.cu sizes it for the 27B (the line `reservations`
// reports below).
std::size_t sampling_staging_bytes(const Sizes &s) {
  const std::size_t lanes = IGNIS_DECODE_MAX_BATCH;
  return sizeof(ninfer::ops::SamplingConfig) + 2 * sizeof(int32_t) + sizeof(ninfer::ops::SamplingConfig) * lanes +
         2 * sizeof(int32_t) * lanes + sizeof(int32_t) * lanes * IGNIS_MAX_PERMITTED_TOKENS +
         sizeof(int32_t) * lanes + sizeof(float) * lanes + s.sampling_logits + s.sampling_workspace;
}

// A decode round's inputs in FlashNextModel::round_inputs (GitHub #306, step 7): byte offsets of
// its sampling configs, positions, ids, slots, n-gram rows, permitted sets and their counts, and
// on a vision load its rope deltas (GitHub #557), each 64-byte aligned, at the load's lane count.
struct RoundInputs {
  std::size_t configs = 0, positions = 0, ids = 0, slots = 0, ngram = 0, permitted = 0, counts = 0, rope_deltas = 0,
              total = 0;
};

RoundInputs round_inputs_layout(const FlashNextModel &fn) {
  const auto lanes = static_cast<std::size_t>(std::max<uint32_t>(fn.decode_lanes, 1));
  RoundInputs at;
  std::size_t end = 0;
  const auto take = [&](std::size_t bytes) {
    const std::size_t here = end;
    end += (bytes + 63) / 64 * 64;
    return here;
  };
  at.configs = take(lanes * sizeof(ninfer::ops::SamplingConfig));
  at.positions = take(lanes * sizeof(int32_t));
  at.ids = take(lanes * sizeof(int32_t));
  at.slots = take(lanes * sizeof(int32_t));
  at.ngram = take(lanes * static_cast<std::size_t>(fn.g.ngram_heads) * fn.g.ngram_row_bytes());
  at.permitted = take(lanes * IGNIS_MAX_PERMITTED_TOKENS * sizeof(int32_t));
  at.counts = take(lanes * sizeof(int32_t));
  at.rope_deltas = take(fn.vision() ? lanes * sizeof(int32_t) : 0);
  at.total = end;
  return at;
}

// GitHub #836: what a decode graph of `width` lanes takes from the mapped block (round_inputs.h),
// at round_inputs_layout's offsets: the copies program_decode stages for a round that does not take
// them. A graph with the n-gram gate takes its rows from the gate instead (ngram_gate.h). False
// when a size does not fit the take.
bool decode_inputs(const ignis_model &model, const FlashNextModel &fn, uint32_t width, bool gate, InputCopies *out) {
  const RoundInputs at = round_inputs_layout(fn);
  const std::size_t lane_bytes = width * sizeof(int32_t);
  const std::size_t row_bytes = static_cast<std::size_t>(fn.g.ngram_heads) * fn.g.ngram_row_bytes();
  InputCopies copies;
  const bool ok = copies.add(model.sampling_decode_configs->p, at.configs, width * sizeof(ninfer::ops::SamplingConfig)) &&
                  copies.add(model.sampling_decode_positions->p, at.positions, lane_bytes) &&
                  copies.add(fn.token_ids->p, at.ids, lane_bytes) && copies.add(fn.slots->p, at.slots, lane_bytes) &&
                  copies.add(fn.positions->p, at.positions, lane_bytes) &&
                  (gate || copies.add(fn.ngram_rows->p, at.ngram, width * row_bytes)) &&
                  (!fn.vision() || copies.add(fn.rope_deltas, at.rope_deltas, lane_bytes));
  *out = copies;
  return ok;
}

// A refusal of a geometry this program does not run, or nullptr.
std::string geometry_refusal(const Geometry &g) {
  if (std::string why = heads_refusal(g); !why.empty()) return why;
  if (const char *why = gdn::check_geometry(g)) return why;
  if (const char *why = qsa::check_geometry(g)) return why;
  if (const char *why = sparse::check_geometry(g)) return why;
  if (const char *why = indexer::check_geometry(g)) return why;
  const ignis_moe_geometry moe = g.moe();
  if (ignis_moe_check_geometry(&moe) != 0) return ignis_moe_last_error();
  if (g.shared_intermediate != g.expert_intermediate) {
    return "the shared expert's width is " + std::to_string(g.shared_intermediate) + " and the routed experts' " +
           std::to_string(g.expert_intermediate) + "; the MoE ops run one";
  }
  if (g.streams <= 0 || g.hc_rank <= 0) return "a hyper-connection geometry of no streams";
  if (g.ngram_layer < 0 || g.ngram_layer >= g.layers) return "the n-gram embedding's layer is not a layer";
  return {};
}

std::string pool_refusal(const FlashNextModel &fn, const ignis_seq_pool &pool) {
  const Geometry &g = fn.g;
  const int32_t attention = attention_sections(fn);
  if (pool.kv_format != fn.kv_format) return "the pool's KV format is not this load's";
  if (pool.kv_num_layers != attention || pool.kv_num_kv_heads != g.kv_heads || pool.kv_head_dim != g.head_dim) {
    return "the pool's KV planes are not this model's attention layers";
  }
  if (!pool.has_indexer() || pool.indexer_key_dim != g.indexer_kv_heads * g.indexer_head_dim ||
      pool.indexer_compress_tokens != g.compress_ratio) {
    return "the pool has no indexer section of this model's keys";
  }
  if (!pool.has_ngram_conv() ||
      pool.ngram_conv_slot_bytes != static_cast<std::uint64_t>(g.ngram_conv_state_columns()) * g.residual_width() * 2) {
    return "the pool has no n-gram conv state of this model's";
  }
  if (pool.vocab != g.vocab) return "the pool's penalty rows are not this model's vocab";
  // GitHub #814: a DFlash2 load's lanes keep its drafter's window.
  if (fn.dflash2 != nullptr) {
    const ignis_dflash2_geometry &d = fn.dflash2->geometry;
    if (!pool.has_dflash2() || pool.dflash2_window->layer_count() != d.layers ||
        pool.dflash2_window->capacity() != d.window_tokens ||
        pool.dflash2_window->num_kv_heads() != static_cast<int32_t>(d.kv_heads) ||
        pool.dflash2_window->head_dim() != static_cast<int32_t>(d.head_dim)) {
      return "the pool keeps no window of this load's DFlash2 drafter";
    }
  }
  return {};
}

}  // namespace

Views views_of(const FlashNextModel &fn, ignis_seq_pool *pool) {
  Views v;
  for (int32_t layer = 0; layer < pool->kv_num_layers; ++layer) {
    IndexerLayerState state;
    state.block_keys = pool->indexer_block_keys(layer);
    state.blocks_per_page = static_cast<int32_t>(ninfer::kPagedKVPageSize) / pool->indexer_compress_tokens;
    state.tail_keys = pool->indexer_tail_keys(layer);
    state.axis_records = fn.vision();  // GitHub #558
    v.indexer.push_back(state);
  }
  v.ctx.g = fn.g;
  v.ctx.kv_format = fn.kv_format;
  v.ctx.rope = fn.rope;
  v.ctx.pool = pool;
  v.ctx.indexer = v.indexer.data();
  v.ctx.ngram.conv_columns = pool->ngram_conv->p;
  return v;
}

namespace {

bool check_cuda(cudaError_t err, const std::string &what, std::string *error) {
  if (err == cudaSuccess) return true;
  *error = what + " failed: " + cudaGetErrorString(err);
  return false;
}

// GitHub #814: layer `layer`'s attention input `x` (BF16 [rows][hidden]) into the call's feature taps
// when one of them reads it: each row past the sink's first at its tap's place, one pitched copy.
bool copy_feature_tap(const FeatureTaps &taps, int32_t layer, const void *x, int32_t rows, int32_t hidden,
                      cudaStream_t stream, std::string *error) {
  int32_t tap = -1;
  for (int32_t j = 0; j < taps.taps; ++j) {
    if (taps.layers[j] == layer) tap = j;
  }
  if (tap < 0 || rows <= taps.first_row) return true;
  const auto row_bytes = static_cast<std::size_t>(hidden) * sizeof(__nv_bfloat16);
  return check_cuda(cudaMemcpy2DAsync(static_cast<unsigned char *>(taps.rows) + static_cast<std::size_t>(tap) * row_bytes,
                                      static_cast<std::size_t>(taps.taps) * row_bytes,
                                      static_cast<const unsigned char *>(x) +
                                          static_cast<std::size_t>(taps.first_row) * row_bytes,
                                      row_bytes, row_bytes, static_cast<std::size_t>(rows - taps.first_row),
                                      cudaMemcpyDeviceToDevice, stream),
                    "the feature tap at layer " + std::to_string(layer), error);
}

}  // namespace

namespace {

// GitHub #837: the deferred prefill's rows: its source's fill writes the span's into the host block,
// then the chunk's into the page-locked block they go to the card from; once (GitHub #951: a fresh
// exec's are filled before its launch, which may still fail). An empty string, or what failed.
std::string fill_late_rows(FlashNextModel &fn) {
  FlashNextModel::LateRows &late = fn.late_rows;
  if (!late.filled) {
    late.filled = true;
    if (late.source->fill(late.source->context, late.host, late.span_bytes) != 0) {
      late.fill_error = "the source's fill failed";
    } else {
      std::memcpy(fn.late_rows_pinned->data(), late.host, late.chunk_bytes);
    }
  }
  return late.fill_error;
}

// GitHub #837: an eager chunk's rows, filled in line and queued after the launches before the
// n-gram layer, so the host gathers while the card runs those. Taken (cleared); an empty string, or
// what failed.
std::string take_late_rows(FlashNextModel &fn, cudaStream_t stream) {
  const std::size_t bytes = fn.late_rows.chunk_bytes;
  const std::string filled = fill_late_rows(fn);
  fn.late_rows = FlashNextModel::LateRows{};
  if (!filled.empty()) return filled;
  const cudaError_t err =
      cudaMemcpyAsync(fn.ngram_rows->p, fn.late_rows_pinned->data(), bytes, cudaMemcpyHostToDevice, stream);
  return err == cudaSuccess ? std::string{} : std::string("staging them: ") + cudaGetErrorString(err);
}

// GitHub #951: a graphed chunk's rows, which the host fills after the graph's launch: under the
// capture, the late-rows gate's host node (prefill_graph.h), then their copy from the page-locked
// block, so the graph's n-gram layer waits for them and the launches before it run meanwhile. Left
// to fill (fn.late_rows.gated); an empty string, or what failed.
std::string gate_late_rows(FlashNextModel &fn, cudaStream_t stream) {
  cudaError_t err = cudaLaunchHostFunc(stream, LateRowsGate::node, &fn.late_gate);
  if (err == cudaSuccess) {
    err = cudaMemcpyAsync(fn.ngram_rows->p, fn.late_rows_pinned->data(), fn.late_rows.chunk_bytes,
                          cudaMemcpyHostToDevice, stream);
  }
  if (err != cudaSuccess) return std::string("gating them: ") + cudaGetErrorString(err);
  fn.late_rows.gated = true;
  return {};
}

// GitHub #983: whether a verify call's `rows` (past 8, or from the load's, GitHub #987) take the shared expert
// in one launch a product (takes_verify_launch on its three matrices), and that shared expert:
// ignis_moe_shared_expert's, summed in the verify route's order. An empty string, or what failed.
bool shared_expert_takes_verify(const ignis_moe_geometry &moe, const MoeWeights &w, int32_t rows) {
  const WeightFormat format = w.shared_f6 ? WeightFormat::F6RowScale : WeightFormat::Fp8RowScale;
  return takes_verify_launch(format, static_cast<int32_t>(moe.hidden), rows) &&
         takes_verify_launch(format, static_cast<int32_t>(moe.intermediate), rows);
}

std::string shared_expert_verify(const ignis_moe_geometry &moe, const MoeWeights &w, const void *x, uint32_t tokens, void *h,
                                 float *shared, cudaStream_t side) {
  const ignis_fp8_segment down{w.shared_down, moe.hidden, shared};
  if (ignis_fp8_linear_verify_swiglu(w.shared_gate, w.shared_up, moe.intermediate, moe.hidden, x, tokens, h, side) != 0 ||
      ignis_fp8_linear_verify(&down, 1, moe.intermediate, h, tokens, 1, side) != 0) {
    return ignis_fp8_linear_last_error();
  }
  return {};
}

// GitHub #881: ignis_moe_shared_expert on the six-bit form: up to its GEMV's rows that GEMV's SwiGLU
// and down projection, past them the three's E4M3 codes staged (MoeWeights::shared_stage) and the
// FP8 shared expert on them. GitHub #941: with `fp8_workspace` (a prompt chunk of a load that runs the
// shared expert on FP8 activations), that FP8 shared expert runs on FP8 activations, on the codes the
// staging wrote, as the FP8 matrix of the rounded codes would. An empty string, or what failed.
std::string shared_expert_f6(const ignis_moe_geometry &moe, const MoeWeights &w, const void *x, uint32_t tokens,
                             void *h, float *shared, cudaStream_t side, void *fp8_workspace = nullptr,
                             bool x_quantized = false) {
  const uint32_t inter = moe.intermediate, hidden = moe.hidden;
  if (tokens <= IGNIS_F6_MAX_TOKENS) {
    const ignis_fp8_segment down{w.shared_down, hidden, shared};
    if (ignis_f6_linear_swiglu(w.shared_gate, w.shared_up, inter, hidden, x, tokens, h, side) != 0 ||
        ignis_f6_linear_grouped(&down, 1, inter, h, tokens, 1, side) != 0) {
      return ignis_f6_linear_last_error();
    }
    return {};
  }
  // GitHub #957: the three's codes where the load staged them once, else staged now.
  const void *gate = w.shared_gate_staged, *up = w.shared_up_staged, *down = w.shared_down_staged;
  if (gate == nullptr || up == nullptr || down == nullptr) {
    auto *stage = static_cast<uint8_t *>(w.shared_stage);
    const std::size_t gate_bytes = (ignis_fp8_payload_bytes(inter, hidden) + 255) / 256 * 256;
    gate = stage;
    up = stage + gate_bytes;
    down = stage + 2 * gate_bytes;
    if (ignis_f6_to_fp8(w.shared_gate, inter, hidden, stage, side) != 0 ||
        ignis_f6_to_fp8(w.shared_up, inter, hidden, stage + gate_bytes, side) != 0 ||
        ignis_f6_to_fp8(w.shared_down, hidden, inter, stage + 2 * gate_bytes, side) != 0) {
      return ignis_f6_linear_last_error();
    }
  }
  if (fp8_workspace != nullptr) {
    if (fn_shared_expert_fp8(gate, up, down, static_cast<int32_t>(hidden), static_cast<int32_t>(inter), x,
                             static_cast<int32_t>(tokens), fp8_workspace, h, shared, side, x_quantized) != 0) {
      return fn_last_error();
    }
    return {};
  }
  if (ignis_moe_shared_expert(&moe, gate, up, down, x, tokens, h, shared, side) != 0) return ignis_moe_last_error();
  return {};
}

}  // namespace

// The call's whole forward to the final residual: embed (and the media runs over their rows),
// every layer. `phase` is residency's.
int32_t forward(FlashNextModel &fn, const Context &ctx, const Batch &batch, uint32_t phase,
                ninfer::DeviceArena &scratch, cudaStream_t stream, std::string *error,
                const std::vector<MediaRun> *media) {
  const Geometry &g = fn.g;
  const ignis_moe_geometry moe = g.moe();
  const Weights &w = *fn.weights;
  const int32_t rows = batch.rows();
  // GitHub #838: a Qwen4-35B-A3B verify call past 8 rows runs its mixes in launches of 8. GitHub #983: its
  // shared expert and its layers' linears too where they do not take the verify launch
  // (takes_verify_launch); GitHub #986: and its mixes where they do not (HcWeights::verify_launch). GitHub
  // #987: `launch` is set from the load's rows (Geometry::verify_launch_from), so for a call within 8 rows
  // where it names fewer than 9: its rows then are one launch of 8 or fewer wherever launches of 8 run.
  const int32_t launch = verify_launch_rows(g, batch);
  auto *residual = fn.residual->p;
  auto *x = fn.x->p;
  auto *y = fn.y->p;
  auto *acc = static_cast<int64_t *>(fn.moe_acc->p);
  const auto fail = [&](const std::string &where, const char *detail) {
    *error = where + ": " + detail;
    return -1;
  };
  // GitHub #306, step 2: a sublayer's inject -- the MoE's with its combine -- is left pending and
  // applied by the next mix (fn_hc_mix_after: inside its down launch on the fused decode route at
  // one row and, with no combine, on the overlap route up to two or four rows; past one row a
  // combine and its inject in one launch first (GitHub #823); else on its own first, as it always
  // ran); the n-gram add and the end of the forward, which read the residual, flush it first. A
  // mix's injection weights alternate between two buffers, so no mix overwrites the weights its
  // pending inject reads. A pending combine leaves the routed
  // accumulator to be zeroed by it: a failure before it ran zeroes it (ignis_moe.h's contract).
  PendingInject pending;
  float *const injections[2] = {static_cast<float *>(fn.injections->p),
                                static_cast<float *>(fn.injections->p) + static_cast<std::size_t>(fn.rows()) * g.streams};
  int32_t next_injections = 0;
  const auto fail_pending = [&](const std::string &where, const char *detail) {
    if (pending.acc != nullptr) {
      (void)cudaMemsetAsync(acc, 0, static_cast<std::size_t>(rows) * g.hidden * sizeof(int64_t), stream);
    }
    return fail(where, detail);
  };

  if (fn_embed(g, w.embed, static_cast<const int32_t *>(fn.token_ids->p), rows, residual, stream) != 0) {
    return fail("the embedding", fn_last_error());
  }
  // GitHub #557: the vision rows replace their placeholders' embeddings before the first layer.
  if (media != nullptr) {
    for (const MediaRun &run : *media) {
      if (fn_embed_columns(g, run.columns, run.rows, run.count, rows, residual, stream) != 0) {
        return fail("the media columns", fn_last_error());
      }
    }
  }
  // GitHub #960: on a prompt chunk of the FP8 route, a mix that can writes x's FP8 activations beside x
  // (fn_hc_mix_after's `codes`), into the shared expert's workspace: they are its x codes on the MoE
  // sublayer, and nothing reads that workspace between a mix and the products that read x (the shared
  // expert's branch is joined before the next mix). The GDN's qkv and z, the attention's query and the
  // shared expert read them and quantize nothing; a mix that writes none leaves them to quantize x. The
  // mixes write them only under IGNIS_PREFILL_PRODUCER_CODES=gdn (the GDN layers' mixes, two passes saved
  // a mix, qkv's and z's) or `all` (every mix): #960's timed session (RTX 5090) measured the up product's
  // codes at +3.3-3.6 us a 1,024-row wave, and a chunk with them from the GDN mixes no faster than one
  // with the gated norm's and the gate's codes alone.
  const bool x_codes_on = batch.fp8_activations && batch.producer_codes && fn.prompt_fp8 && fn.shared_fp8 &&
                          fn.shared_fp8_workspace && launch == 0;
  MixCodes x_codes;
  if (x_codes_on) x_codes.x = shared_fp8_x(fn.shared_fp8_workspace->p, rows, g.hidden);
  int32_t attention_ordinal = 0;
  int32_t gdn_ordinal = 0;
  for (int32_t l = 0; l < g.layers; ++l) {
    const LayerWeights &layer = w.layers[static_cast<std::size_t>(l)];
    const std::string where = "layer " + std::to_string(l);
    if (l == g.ngram_layer) {
      if (fn_hc_flush(g, pending, residual, rows, stream) != 0) {
        return fail_pending(where + " pending inject", fn_last_error());
      }
      pending = PendingInject{};
      // GitHub #837: a deferred prefill's first chunk takes its rows here, the host gathering them
      // while the card runs the launches before this layer; GitHub #951: a graphed one's wait here
      // for the host's fill after the graph's launch.
      if (fn.late_rows.source != nullptr) {
        const std::string why = fn.late_rows.after_launch ? gate_late_rows(fn, stream) : take_late_rows(fn, stream);
        if (!why.empty()) return fail(where + " n-gram rows", why.c_str());
      }
      // GitHub #820: a round's graph captured with the n-gram gate takes its rows here, after its
      // launch (ngram_gate.h).
      if (fn.ngram_gate.wait(fn.ngram_rows->p, rows, stream) != 0) return fail(where + " n-gram gate", ngram_gate_error());
      if (fn_ngram_add(ctx, w.ngram, batch, fn.ngram_rows->p, residual, scratch, stream) != 0) {
        return fail(where + " n-gram embedding", fn_last_error());
      }
    }
    // The attention sublayer.
    float *inj = injections[next_injections];
    next_injections ^= 1;
    x_codes.written = false;  // a mix that is not asked for them writes none (fn_hc_mix_after sets it)
    if (fn_hc_mix_after(g, layer.attn_hc, pending, residual, rows, x, inj, scratch, stream, launch,
                        batch.hc_eight_bit,
                        x_codes_on && ((fn.gdn_mix_codes && !layer.attention) || fn.every_mix_codes) ? &x_codes
                                                                                                      : nullptr) != 0) {
      return fail_pending(where + " attention mix", fn_last_error());
    }
    pending = PendingInject{};
    const Fp8Activations *attention_x_codes = x_codes_on && x_codes.written ? &x_codes.x : nullptr;
    // Test-only attention-input tap (GitHub #813, kernel/include/ignis_fn_residual_tap.h): a prefill
    // chunk's (one lane, at max_visible - rows) is copied for the armed layers; one flag load when
    // disarmed, none in a decode or verify round.
    if (phase == IGNIS_RESIDENCY_PREFILL &&
        ignis_fn_attention_input_tap_record(l, batch.max_visible - rows, rows, g.hidden, x, stream) != 0) {
      return fail(where + " attention-input tap", ignis_fn_residual_tap_last_error());
    }
    // GitHub #814: a DFlash2 load's feature taps (dflash2.h), on the calls that name them.
    if (batch.taps != nullptr && !copy_feature_tap(*batch.taps, l, x, rows, g.hidden, stream, error)) {
      return -1;
    }
    if (layer.attention) {
      auto scope = scratch.scope();
      Selection selection;
      selection.tokens = static_cast<int32_t *>(
          scratch.alloc_bytes(static_cast<std::size_t>(rows) * g.selection_width() * sizeof(int32_t)).data);
      selection.counts =
          static_cast<int32_t *>(scratch.alloc_bytes(static_cast<std::size_t>(rows) * sizeof(int32_t)).data);
      // A decode or verify call the QSA half takes runs it on the side branch, idle until the MoE's
      // fork (qsa_decode.h); every other call (a prefill
      // chunk of several tokens, BF16 K/V, a context at or below the dense threshold, ...) as before.
      if (fn_qsa_decode_half_admits(ctx, attention_ordinal, layer.qsa, batch)) {
        if (fn_qsa_decode_half(ctx, attention_ordinal, layer.qsa, batch, x, selection, y, scratch, stream,
                               fn.shared_branch) != 0) {
          return fail(where + " QSA half", fn_last_error());
        }
      } else if (fn_indexer_select(ctx, attention_ordinal, layer.qsa.indexer, batch, x, selection, scratch, stream) != 0) {
        return fail(where + " indexer", fn_last_error());
      } else if (fn_qsa_attention(ctx, attention_ordinal, layer.qsa, batch, x, selection, y, scratch, stream,
                                  attention_x_codes) != 0) {
        return fail(where + " attention", fn_last_error());
      }
      ++attention_ordinal;
    } else {
      if (fn_gdn_layer(ctx, gdn_ordinal, layer.gdn, batch, x, y, scratch, stream, attention_x_codes) != 0) {
        return fail(where + " GDN", fn_last_error());
      }
      ++gdn_ordinal;
    }
    pending.y = y;
    pending.inj = inj;

    // The MoE sublayer.
    float *mlp_inj = injections[next_injections];
    next_injections ^= 1;
    x_codes.written = false;
    if (fn_hc_mix_after(g, layer.mlp_hc, pending, residual, rows, x, mlp_inj, scratch, stream, launch,
                        batch.hc_eight_bit, x_codes_on && fn.every_mix_codes ? &x_codes : nullptr) != 0) {
      return fail(where + " MoE mix", fn_last_error());
    }
    pending = PendingInject{};
    // GitHub #960: the shared expert's x codes, where the mix wrote them in its workspace.
    const bool shared_x_quantized = x_codes_on && x_codes.written;
    // The shared expert reads only `x`: it runs on a branch of its own (side_branch.h) beside the
    // router, residency and the routed experts, joined before the combine. Every failure after
    // the fork joins that branch and residency's lookahead branch first, so no return leaves
    // either open (a capture would then fail to end) or `x` still being read.
    auto *shared = static_cast<float *>(fn.shared_out->p);
    std::string branch_error;
    const int32_t shared_rc = run_beside(
        fn.shared_branch, stream,
        [&](cudaStream_t side) {
          if (launch > 0 && shared_expert_takes_verify(moe, layer.moe, rows)) {
            branch_error = shared_expert_verify(moe, layer.moe, x, static_cast<uint32_t>(rows), fn.shared_h->p, shared, side);
            return branch_error.empty() ? 0 : -1;
          }
          const int32_t step = launch > 0 ? launch : rows;
          for (int32_t first = 0; first < rows; first += step) {
            const auto at = static_cast<std::size_t>(first);
            if (batch.fp8_activations && fn.shared_int8 && std::min(step, rows - first) > IGNIS_FP8_GEMV_MAX_TOKENS) {
              // GitHub #942: a prompt chunk's shared expert on INT8 activations, on copies the call
              // makes (GitHub #971; a six-bit expert's from its rounded codes), past the GEMV's rows as on FP8.
              if (fn_shared_expert_int8(layer.moe, g.hidden, g.shared_intermediate,
                                        static_cast<const __nv_bfloat16 *>(x) + at * g.hidden,
                                        std::min(step, rows - first), fn.shared_fp8_workspace->p,
                                        static_cast<__nv_bfloat16 *>(fn.shared_h->p) + at * g.shared_intermediate,
                                        shared + at * g.hidden, side) != 0) {
                branch_error = fn_last_error();
                return -1;
              }
            } else if (layer.moe.shared_f6) {
              branch_error = shared_expert_f6(moe, layer.moe, static_cast<const __nv_bfloat16 *>(x) + at * g.hidden,
                                              static_cast<uint32_t>(std::min(step, rows - first)),
                                              static_cast<__nv_bfloat16 *>(fn.shared_h->p) + at * g.shared_intermediate,
                                              shared + at * g.hidden, side,
                                              batch.fp8_activations && fn.shared_fp8 ? fn.shared_fp8_workspace->p
                                                                                     : nullptr,
                                              shared_x_quantized);
              if (!branch_error.empty()) return -1;
            } else if (shared_expert_takes_fp8(batch.fp8_activations, fn.shared_fp8, std::min(step, rows - first))) {
              // GitHub #941: a prompt chunk's shared expert on FP8 activations.
              if (fn_shared_expert_fp8(layer.moe.shared_gate, layer.moe.shared_up, layer.moe.shared_down, g.hidden,
                                       g.shared_intermediate, static_cast<const __nv_bfloat16 *>(x) + at * g.hidden,
                                       std::min(step, rows - first), fn.shared_fp8_workspace->p,
                                       static_cast<__nv_bfloat16 *>(fn.shared_h->p) + at * g.shared_intermediate,
                                       shared + at * g.hidden, side, shared_x_quantized) != 0) {
                branch_error = fn_last_error();
                return -1;
              }
            } else if (ignis_moe_shared_expert(&moe, layer.moe.shared_gate, layer.moe.shared_up, layer.moe.shared_down,
                                        static_cast<const __nv_bfloat16 *>(x) + at * g.hidden,
                                        static_cast<uint32_t>(std::min(step, rows - first)),
                                        static_cast<__nv_bfloat16 *>(fn.shared_h->p) + at * g.shared_intermediate,
                                        shared + at * g.hidden, side) != 0) {
              return -1;
            }
          }
          return 0;
        },
        &branch_error);
    const auto fail_joined = [&](const std::string &what, const char *detail) {
      (void)join_side(fn.shared_branch, stream);
      (void)ignis_residency_join(fn.residency, stream);
      return fail(what, detail);
    };
    if (shared_rc != 0) {
      return fail_joined(where + " shared expert", branch_error.empty() ? ignis_moe_last_error() : branch_error.c_str());
    }
    auto *ids = static_cast<int32_t *>(fn.router_ids->p);
    auto *weights = static_cast<float *>(fn.router_weights->p);
    auto *logits = static_cast<float *>(fn.router_logits->p);
    // GitHub #306, step 5: a decode round's selection is made inside residency's demand launch
    // (the same ids and weights), and the lookahead runs the router's logits only (its selection
    // was never read: the prefetch ranks the logits). GitHub #856: on a load whose slot tables are
    // fixed (fn.fixed_slots) no step runs, in any call: the router selects, as a prompt chunk's
    // always did (the same ids and weights a routed step writes), and the experts read the table.
    // GitHub #930: a prompt chunk's router and its lookahead run their logits on the tensor cores
    // (ignis_moe_router_prefill); a decode or verify round keeps the FP32 one.
    const bool routed = fused(Fusion::Route);
    const bool select_in_step = routed && phase == IGNIS_RESIDENCY_DECODE && !fn.fixed_slots;
    const bool prompt = phase == IGNIS_RESIDENCY_PREFILL;
    const auto route = prompt ? ignis_moe_router_prefill : ignis_moe_router;
    const auto route_logits = prompt ? ignis_moe_router_logits_prefill : ignis_moe_router_logits;
    if (select_in_step ? ignis_moe_router_logits(&moe, x, static_cast<uint32_t>(rows), layer.moe.router, logits, stream) != 0
                       : route(&moe, x, static_cast<uint32_t>(rows), layer.moe.router, ids, weights, logits,
                               stream) != 0) {
      return fail_joined(where + " router", ignis_moe_last_error());
    }
    // The step's demand half on the layer's stream; its lookahead -- the next layer's router on
    // this input, which only the prefetch reads -- on the branch it forks, beside the experts.
    void *branch = nullptr;
    void **lookahead = l + 1 < g.layers ? &branch : nullptr;
    const auto layer_index = static_cast<uint32_t>(l);
    if (!fn.fixed_slots &&
        (select_in_step ? ignis_residency_step_demand_routed(fn.residency, layer_index, phase, logits, ids, weights,
                                                             static_cast<uint32_t>(rows), stream, lookahead)
                        : ignis_residency_step_demand(fn.residency, layer_index, phase, ids,
                                                      static_cast<uint32_t>(rows), stream, lookahead)) != 0) {
      return fail_joined(where + " expert residency", ignis_residency_last_error());
    }
    // GitHub #855: a recorded round's selection, this layer's, once the step (or the router) wrote it.
    if (batch.record_routing &&
        cudaMemcpyAsync(fn.routing_trace->ids(layer_index), ids,
                        static_cast<std::size_t>(rows) * moe.top_k * sizeof(int32_t), cudaMemcpyDeviceToHost,
                        stream) != cudaSuccess) {
      return fail_joined(where + " routing trace", cudaGetErrorString(cudaGetLastError()));
    }
    if (batch.record_routing && branch == nullptr && l + 1 < g.layers) {
      return fail_joined(where + " routing trace", "the residency step forked no lookahead to record");
    }
    if (branch != nullptr) {
      const void *next_router = w.layers[static_cast<std::size_t>(l + 1)].moe.router;
      auto *lookahead_logits = static_cast<float *>(fn.lookahead_logits->p);
      if ((routed ? route_logits(&moe, x, static_cast<uint32_t>(rows), next_router, lookahead_logits, branch)
                  : route(&moe, x, static_cast<uint32_t>(rows), next_router,
                          static_cast<int32_t *>(fn.lookahead_ids->p),
                          static_cast<float *>(fn.lookahead_weights->p), lookahead_logits, branch)) != 0) {
        return fail_joined(where + " lookahead router", ignis_moe_last_error());
      }
      if (cudaEventRecord(fn.lookahead_read, static_cast<cudaStream_t>(branch)) != cudaSuccess) {
        return fail_joined(where + " lookahead event", cudaGetErrorString(cudaGetLastError()));
      }
      if (ignis_residency_step_prefetch(fn.residency, static_cast<const float *>(fn.lookahead_logits->p),
                                        static_cast<uint32_t>(rows)) != 0) {
        return fail_joined(where + " expert prefetch", ignis_residency_last_error());
      }
    }
    const ignis_moe_slot *slots = ignis_residency_slot_table(fn.residency, static_cast<uint32_t>(l));
    const ignis_moe_workspace workspace = moe_workspace(fn);
    // GitHub #939: NULL, an NVFP4 load's prompt rows by each row's own scale.
    const ignis_moe_nvfp4_scales *scales =
        static_cast<std::size_t>(l) < fn.nvfp4_scales.size() && fn.nvfp4_prompt.static_scales
            ? &fn.nvfp4_scales[static_cast<std::size_t>(l)]
            : nullptr;
    const int32_t experts = fn_moe_experts(fn.expert_format, phase == IGNIS_RESIDENCY_DECODE, x,
                                           static_cast<uint32_t>(rows), ids, weights, slots, scales,
                                           fn.nvfp4_prompt.reference, workspace, acc, stream);
    // The routed accumulator must be zero on every op's entry (ignis_moe.h); a failure before
    // the combine re-zeroes what the experts added, or the next call would add into it.
    const auto fail_moe = [&](const std::string &what, const std::string &detail) {
      (void)cudaMemsetAsync(acc, 0, static_cast<std::size_t>(rows) * g.hidden * sizeof(int64_t), stream);
      return fail_joined(where + what, detail.c_str());
    };
    if (experts != 0) {
      return fail_moe(" experts", ignis_moe_last_error());
    }
    if (!join_side(fn.shared_branch, stream)) {
      return fail_moe(" shared expert join", cudaGetErrorString(cudaGetLastError()));
    }
    // The combine and the inject, pending for the next mix.
    pending.y = y;
    pending.inj = mlp_inj;
    pending.acc = acc;
    pending.shared = shared;
    pending.x = x;
    pending.w_gate = layer.moe.shared_expert_gate;
    // The next sublayer's mix rewrites `x`: the lookahead router must have read it.
    if (branch != nullptr && cudaStreamWaitEvent(stream, fn.lookahead_read, 0) != cudaSuccess) {
      return fail_pending(where + " lookahead join", cudaGetErrorString(cudaGetLastError()));
    }
    // GitHub #855: and its lookahead's logits, which the join above orders before this copy; the next
    // layer's lookahead, which rewrites them, forks from this stream after it.
    if (batch.record_routing && branch != nullptr &&
        cudaMemcpyAsync(fn.routing_trace->logits(layer_index), fn.lookahead_logits->p,
                        static_cast<std::size_t>(rows) * moe.experts * sizeof(float), cudaMemcpyDeviceToHost,
                        stream) != cudaSuccess) {
      return fail_pending(where + " routing trace", cudaGetErrorString(cudaGetLastError()));
    }
  }
  if (fn_hc_flush(g, pending, residual, rows, stream) != 0) {
    return fail_pending("the last layer's MoE inject", fn_last_error());
  }
  return 0;
}

// Every per-layer frontier of the sequence moves with its program frontier once a call's device
// work is confirmed complete. All of them, the arrays' entries past Flash-Next's 12 attention and
// 36 GDN layers included: a layer the model does not have is trivially caught up, and the chunk
// boundary a snapshot or a clone checks (ignis_seq_at_chunk_boundary) reads every entry.
void advance_frontiers(ignis_seq *seq, uint32_t tokens) {
  seq->position += tokens;
  for (auto &frontier : seq->gqa_positions) frontier += tokens;
  for (auto &frontier : seq->gdn_positions) frontier += tokens;
}

namespace {

// A decode route's entry (ignis_moe_experts_decode's arguments), trellis's or NVFP4's.
using DecodeEntry = int32_t (*)(const void *, uint32_t, const int32_t *, const float *, const ignis_moe_slot *,
                                const ignis_moe_workspace *, int64_t *, void *);

// `entry` over any `rows`, in launches of at most workspace.decode_tokens rows.
int32_t decode_in_launches(DecodeEntry entry, const void *x, uint32_t rows, const int32_t *ids, const float *weights,
                           const ignis_moe_slot *slots, const ignis_moe_workspace &workspace, int64_t *acc,
                           cudaStream_t stream) {
  const uint32_t launch = workspace.decode_tokens;
  if (rows <= launch || launch == 0) {
    return entry(x, rows, ids, weights, slots, &workspace, acc, stream);
  }
  const ignis_moe_geometry &moe = workspace.geometry;
  for (uint32_t first = 0; first < rows; first += launch) {
    const auto at = static_cast<std::size_t>(first);
    if (entry(static_cast<const __nv_bfloat16 *>(x) + at * moe.hidden, std::min(launch, rows - first),
              ids + at * moe.top_k, weights + at * moe.top_k, slots, &workspace, acc + at * moe.hidden, stream) != 0) {
      return -1;
    }
  }
  return 0;
}

}  // namespace

int32_t fn_moe_experts_decode(const void *x, uint32_t rows, const int32_t *ids, const float *weights,
                              const ignis_moe_slot *slots, const ignis_moe_workspace &workspace, int64_t *acc,
                              cudaStream_t stream) {
  // GitHub #986: Qwen4-35B-A3B's rows past the decode kernel's 8 in one launch, the same bits.
  const uint32_t held = std::min<uint32_t>(workspace.decode_tokens * workspace.decode_tokens, IGNIS_MOE_VERIFY_MAX_TOKENS);
  if (rows > IGNIS_MOE_DECODE_MAX_TOKENS && rows <= held && workspace.decode_route == IGNIS_MOE_DECODE_SELECTED &&
      qwen4_experts(workspace.geometry)) {
    return ignis_moe_experts_verify(x, rows, ids, weights, slots, &workspace, acc, stream);
  }
  return decode_in_launches(ignis_moe_experts_decode, x, rows, ids, weights, slots, workspace, acc, stream);
}

int32_t fn_moe_experts(uint32_t format, bool decode, const void *x, uint32_t rows, const int32_t *ids,
                       const float *weights, const ignis_moe_slot *slots, const ignis_moe_nvfp4_scales *scales,
                       bool nvfp4_reference, const ignis_moe_workspace &workspace, int64_t *acc,
                       cudaStream_t stream) {
  switch (format) {
    case IGNIS_MOE_FORMAT_TRELLIS:
      return decode ? fn_moe_experts_decode(x, rows, ids, weights, slots, workspace, acc, stream)
                    : ignis_moe_experts_prefill(x, rows, ids, weights, slots, &workspace, acc, stream);
    case IGNIS_MOE_FORMAT_NVFP4:
      // GitHub #983: a verify call's rows past the decode kernel's 8 in one launch, the same bits.
      if (decode && rows > IGNIS_MOE_DECODE_MAX_TOKENS && rows <= IGNIS_MOE_NVFP4_VERIFY_MAX_TOKENS) {
        return ignis_moe_nvfp4_experts_verify_mma(x, rows, ids, weights, slots, &workspace, acc, stream);
      }
      // Decode and verify rows on the tensor-core kernel (GitHub #849), held to #847's reference
      // ignis_moe_nvfp4_experts_decode by test_moe_nvfp4_decode.
      if (decode) {
        return decode_in_launches(ignis_moe_nvfp4_experts_decode_mma, x, rows, ids, weights, slots, workspace, acc,
                                  stream);
      }
      // GitHub #939: prompt rows on #847's reference kernels under IGNIS_NVFP4_PROMPT_KERNEL=reference.
      return (nvfp4_reference ? ignis_moe_nvfp4_experts_prefill : ignis_moe_nvfp4_experts_prefill_mma)(
          x, rows, ids, weights, slots, scales, &workspace, acc, stream);
    default:
      return -1;  // refused at load (fn_expert_format_refusal)
  }
}

std::string fn_expert_format_refusal(const char *table, uint32_t format, bool routed,
                                     const ignis_moe_geometry &geometry, bool activation_scales) {
  const ignis_moe_geometry qwen4 = IGNIS_MOE_QWEN4_35B_A3B;
  switch (format) {
    case IGNIS_MOE_FORMAT_TRELLIS:
      return "";
    case IGNIS_MOE_FORMAT_NVFP4:
      if (!routed) {
        return std::string(table) + " are in the expert format nvfp4, which this build serves for the routed experts only";
      }
      if (geometry.hidden != qwen4.hidden || geometry.experts != qwen4.experts || geometry.top_k != qwen4.top_k ||
          geometry.intermediate != qwen4.intermediate) {
        return std::string(table) + " are in the expert format nvfp4, which this build serves for Qwen4-35B-A3B only";
      }
      if (!activation_scales) {
        return std::string(table) +
               " are in the expert format nvfp4, and the load names no activation scales for its layers";
      }
      return "";
    default:
      return std::string(table) + " name the expert format code " + std::to_string(format) +
             ", which no expert kernel of this build serves (trellis, nvfp4)";
  }
}

namespace {

mtp::Buffers mtp_buffers(FlashNextModel &fn) {
  mtp::Buffers b;
  b.residual = fn.residual->p;
  b.x = fn.x->p;
  b.y = fn.y->p;
  b.inj = static_cast<float *>(fn.injections->p);
  b.workspace = moe_workspace(fn);
  // The MTP head's own MoE layer keeps the F16 route: its drafts were measured on those bits.
  b.workspace.prefill_route = IGNIS_MOE_PREFILL_F16;
  b.decode_rows = fn.decode_rows;
  b.expert_format = fn.mtp_expert_format;
  b.acc = static_cast<int64_t *>(fn.moe_acc->p);
  b.router_ids = static_cast<int32_t *>(fn.router_ids->p);
  b.router_weights = static_cast<float *>(fn.router_weights->p);
  b.router_logits = static_cast<float *>(fn.router_logits->p);
  b.shared_h = fn.shared_h->p;
  b.shared_out = static_cast<float *>(fn.shared_out->p);
  return b;
}

}  // namespace

int32_t mtp_entries(FlashNextModel &fn, const Context &ctx, const Batch &batch, const int32_t *tokens,
                    ninfer::DeviceArena &scratch, cudaStream_t stream, std::string *error,
                    const std::vector<MediaRun> *media, const int32_t *last) {
  const mtp::Buffers b = mtp_buffers(fn);
  // GitHub #978: the chain's conditional step forks nothing. Its body is captured on the chain's own stream, and
  // after a branch forked and joined inside it the driver (610.88) faults at the end of the next capture.
  static const SideBranch kNoBranch{};
  const bool conditional = fn.verify != nullptr && stream != nullptr && stream == fn.verify->chain_stream;
  if (mtp::combine(fn.g, *fn.mtp, fn.weights->embed, tokens, batch, b, scratch, stream, media) != 0 ||
      mtp::layer(ctx, attention_layers(fn), *fn.mtp, static_cast<const ignis_moe_slot *>(fn.mtp_slots->p), batch, b,
                 scratch, stream, last, conditional ? &kNoBranch : &fn.shared_branch) != 0) {
    *error = std::string("the MTP head: ") + fn_last_error();
    return -1;
  }
  return 0;
}

int32_t mtp_prompt_entries(FlashNextModel &fn, const Context &ctx, const Batch &batch, const int32_t *tokens,
                           ninfer::DeviceArena &scratch, cudaStream_t stream, std::string *error,
                           const std::vector<MediaRun> *media) {
  const mtp::Buffers b = mtp_buffers(fn);
  if (mtp::combine(fn.g, *fn.mtp, fn.weights->embed, tokens, batch, b, scratch, stream, media) != 0 ||
      mtp::keys(ctx, attention_layers(fn), *fn.mtp, batch, b, scratch, stream) != 0) {
    *error = std::string("the MTP head: ") + fn_last_error();
    return -1;
  }
  return 0;
}

namespace {

float bf16_to_f32(std::uint16_t bits) {
  const std::uint32_t widened = static_cast<std::uint32_t>(bits) << 16;
  float value;
  std::memcpy(&value, &widened, sizeof(value));
  return value;
}

// GitHub #557: a span of a multimodal prompt's inputs, as the 27B's validate_span_multimodal
// (step.cu) admits them: its three axes on a vision load, and with media an embedding of this
// load's whose columns cover the span's strictly increasing placeholder indices. A text span names
// none of them (its rotation is its positions, or its sequence's rope delta).
std::string multimodal_refusal(const ignis_model &model, const ignis_prefill_options &options, uint64_t num_tokens) {
  if (options.mrope_positions == nullptr) {
    if (options.media != nullptr || options.media_column_count != 0 || options.rope_delta != 0) {
      return "media columns and a rope delta need the span's multimodal positions";
    }
    return {};
  }
  if (!model.flash_next->vision()) return "a multimodal span on a Qwen3.8-Flash-Next load without vision";
  if (options.media == nullptr) {
    return options.media_column_count == 0 ? std::string{} : "scatter indices without a media embedding";
  }
  if (options.media->model != &model) return "the media embedding was encoded by another model";
  if (options.media_column_count == 0 || options.media_scatter_indices == nullptr) {
    return "a media embedding needs at least one scatter index";
  }
  if (static_cast<uint64_t>(options.media_first_column) + options.media_column_count >
      static_cast<uint64_t>(options.media->columns)) {
    return "columns " + std::to_string(options.media_first_column) + "+" + std::to_string(options.media_column_count) +
           " exceed the embedding's " + std::to_string(options.media->columns);
  }
  for (uint32_t i = 0; i < options.media_column_count; ++i) {
    const int32_t index = options.media_scatter_indices[i];
    if (index < 0 || static_cast<uint64_t>(index) >= num_tokens ||
        (i > 0 && index <= options.media_scatter_indices[i - 1])) {
      return "scatter index " + std::to_string(i) + " (" + std::to_string(index) + ") is out of order or outside the span";
    }
  }
  return {};
}

// What a Flash-Next prefill's options may ask for: the chunked route at the engine's policy, the
// span's n-gram rows (or, `deferred`, none: GitHub #837), its permitted draw's probability and the
// span-logits readout, (GitHub #557, multimodal_refusal's to admit) a multimodal span's inputs, and
// (GitHub #1020, readout::arm's to admit) an attention readout.
std::string prefill_options_refusal(const ignis_prefill_options *options, bool &span_logits_ok, bool deferred) {
  if (options == nullptr) return "a Flash-Next prefill needs its options: the span's n-gram rows";
  if (options->size != sizeof(ignis_prefill_options)) {
    return "unrecognized ignis_prefill_options size " + std::to_string(options->size);
  }
  if (options->route != IGNIS_PREFILL_ROUTE_CHUNKED) return "Flash-Next runs the chunked route only";
  if (options->compute_policy != IGNIS_PREFILL_COMPUTE_POLICY_ENGINE_DEFAULT) {
    return "Flash-Next has no NVFP4 projection for a compute policy to choose";
  }
  // GitHub #620: the readout of the hiddens the 27B's MTP head reads.
  if (options->out_span_hidden != nullptr) return "out_span_hidden is the 27B's MTP head's readout";
  // GitHub #837: a deferred span's rows come from its source alone.
  if (deferred && options->ngram_rows != nullptr) return "the rows come from their source, not ngram_rows";
  if (!deferred && options->ngram_rows == nullptr) return "a Flash-Next prefill needs the span's n-gram rows";
  span_logits_ok = true;
  return {};
}

// GitHub #557: `count` consecutive columns of `media` from `column` on, over the rows `rows`
// (DEVICE [count]), as a run per pool page they sit in.
std::vector<MediaRun> media_runs(const VisionEmbeddingPool &pool, const Geometry &g, const ignis_media_embedding &media,
                                 int32_t column, int32_t count, const int32_t *rows) {
  std::vector<MediaRun> runs;
  for (int32_t done = 0; done < count;) {
    const int32_t at = column + done;
    const int32_t within = at % pool.page_columns;
    const int32_t take = std::min(count - done, pool.page_columns - within);
    runs.push_back(MediaRun{pool.page_ptr(media.pages[static_cast<std::size_t>(at / pool.page_columns)]) +
                                static_cast<std::size_t>(within) * g.hidden * sizeof(std::uint16_t),
                            rows + done, take});
    done += take;
  }
  return runs;
}

// GitHub #564: whether the MTP head's entry at the span's last position -- built from the next
// prompt token, outside the span -- takes the media's next column. It does when the span ends
// inside its image: its last token a placeholder of an item with columns past the span's, the
// next prompt token the same placeholder id. An item's placeholders are consecutive and take its
// columns in order, so that token is the item's next placeholder, and the next span puts that
// column over it. (An image that starts the next span is not encoded yet: the entry before it
// embeds the placeholder id, the one entry of an image without its vision row; the trunk
// verifies every draft, so speculation stays lossless.)
bool head_continues_media(const ignis_prefill_options &options, const int32_t *token_ids, uint64_t num_tokens,
                          int32_t next_prompt_token) {
  return options.media != nullptr && next_prompt_token >= 0 && num_tokens > 0 &&
         static_cast<uint64_t>(options.media_scatter_indices[options.media_column_count - 1]) == num_tokens - 1 &&
         next_prompt_token == token_ids[num_tokens - 1] &&
         static_cast<uint64_t>(options.media_first_column) + options.media_column_count <
             static_cast<uint64_t>(options.media->columns);
}

}  // namespace

uint32_t max_decode_lanes() {
  return static_cast<uint32_t>(std::min({IGNIS_DECODE_MAX_BATCH, IGNIS_MOE_DECODE_MAX_TOKENS, gdn::kMaxLanes,
                                         qsa::kMaxDecodeLanes}));
}

bool fixed_slots_switch() { return ignis::named_switch("IGNIS_FN_FIXED_SLOTS", true, {{"0", false}, {"1", true}}); }

bool indexer_mma_switch() { return ignis::named_switch("IGNIS_FN_INDEXER_MMA", true, {{"0", false}, {"1", true}}); }

HcActivations hc_activations_switch() {
  return ignis::named_switch("IGNIS_PREFILL_HC_ACTIVATIONS", HcActivations::Follow,
                             {{"bf16", HcActivations::Bf16}, {"fp8", HcActivations::Fp8}, {"int8", HcActivations::Int8}});
}

Nvfp4Prompt nvfp4_prompt_switches() {
  Nvfp4Prompt p;
  p.static_scales = ignis::named_switch("IGNIS_NVFP4_PROMPT_SCALES", true, {{"static", true}, {"token", false}});
  p.reference = ignis::named_switch("IGNIS_NVFP4_PROMPT_KERNEL", false, {{"mma", false}, {"reference", true}});
  return p;
}

int32_t prompt_union_switch() {
  return ignis::named_switch("IGNIS_FN_PROMPT_UNION", -1, {{"0", 0}, {"2", 2}, {"4", 4}, {"8", 8}});
}

// GitHub #949: the rows a load's listed prompt calls attend together, from the load option (`option`, enum
// ignis_prefill_attention_pairs: off, one row at a time; on, the pairs; auto, the card's plan), the measurement
// switch (`union_switch`, -1 unset) and the full-rate rule (`full_rate`, off a card outside it): the one place the
// choice is made, which finish_load and ignis_model_prefill_attention_pairs_here both read.
int32_t prompt_union_rows_for(uint32_t option, int32_t union_switch, bool full_rate) {
  const int32_t by_option = option == IGNIS_PREFILL_ATTENTION_PAIRS_OFF  ? 0
                            : option == IGNIS_PREFILL_ATTENTION_PAIRS_ON ? 2
                                                                         : sparse::union_rows_here();
  return !full_rate ? 0 : union_switch < 0 ? by_option : union_switch;
}

// The current device's compute capability major, 0 where it is not read: what the prompt routes that
// follow the card are decided by (prompt_route_is_fp8, prompt_route_is_int8), at a load and for
// ignis_model_prefill_dense_route_here.
int compute_major_here() {
  int device = 0, major = 0;
  if (cudaGetDevice(&device) == cudaSuccess) {
    (void)cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
  }
  return major;
}

// GitHub #951: the measurement switch IGNIS_PREFILL_GRAPHS=0 runs every prompt chunk eagerly
// (prefill_graph.h), the same kernels on the same arguments, for a comparison graphed against
// eager; unset or 1, the chunks of a graphed shape run as graphs.
bool prefill_graphs_switch() { return ignis::named_switch("IGNIS_PREFILL_GRAPHS", true, {{"0", false}, {"1", true}}); }

int32_t FlashNextModel::rows() const {
  return static_cast<int32_t>(std::max(prefill_chunk_tokens, decode_rows));
}

FlashNextModel::FlashNextModel() = default;
FlashNextModel::~FlashNextModel() {
  if (lookahead_read != nullptr) cudaEventDestroy(lookahead_read);
  shared_branch.destroy();
  gpu_clock.destroy();
  // GitHub #934: buffers carved in the residency's solo block are views; the residency frees it.
  if (solo_base != nullptr) {
    for (const SoloBuffer &buffer : solo_buffers(*this)) {
      if (*buffer.buffer != nullptr) (*buffer.buffer)->p = nullptr;
    }
  }
}

std::vector<SoloBuffer> solo_buffers(FlashNextModel &fn) {
  const Geometry &g = fn.g;
  const ignis_moe_geometry moe = g.moe();
  const auto rows = static_cast<std::size_t>(fn.rows());
  const auto lanes = static_cast<std::size_t>(std::max<uint32_t>(fn.decode_lanes, 1));
  // The same bytes at every width first: the lanes' slots and positions (a vision load's rope
  // deltas after them) and the MTP head's slot table, which the load uploads once.
  std::vector<SoloBuffer> out = {{&fn.slots, lanes * sizeof(int32_t)}, {&fn.positions, positions_bytes(fn)}};
  if (fn.mtp != nullptr) out.push_back({&fn.mtp_slots, static_cast<std::size_t>(g.experts) * 2 * sizeof(ignis_moe_slot)});
  out.insert(out.end(), {{&fn.residual, rows * g.residual_width() * 2},
                         {&fn.x, rows * g.hidden * 2},
                         {&fn.y, rows * g.hidden * 2},
                         {&fn.injections, 2 * rows * g.streams * sizeof(float)},
                         {&fn.token_ids, rows * sizeof(int32_t)},
                         {&fn.ngram_rows, rows * g.ngram_heads * g.ngram_row_bytes()},
                         {&fn.moe_workspace, ignis_moe_workspace_bytes(&moe, moe_decode_tokens(fn), fn.prefill_chunk_tokens)},
                         {&fn.moe_acc, rows * g.hidden * sizeof(int64_t)},
                         {&fn.router_ids, rows * g.experts_per_token * sizeof(int32_t)},
                         {&fn.router_weights, rows * g.experts_per_token * sizeof(float)},
                         {&fn.router_logits, rows * g.experts * sizeof(float)},
                         {&fn.lookahead_ids, rows * g.experts_per_token * sizeof(int32_t)},
                         {&fn.lookahead_weights, rows * g.experts_per_token * sizeof(float)},
                         {&fn.lookahead_logits, rows * g.experts * sizeof(float)},
                         {&fn.shared_h, rows * g.shared_intermediate * sizeof(__nv_bfloat16)},
                         {&fn.shared_out, rows * g.hidden * sizeof(float)}});
  if (fn.mtp != nullptr) out.push_back({&fn.mtp_tokens, rows * sizeof(int32_t)});
  return out;
}

std::unique_ptr<FlashNextModel> bind_model(const ignis_bound_tensor *tensors, uint64_t count,
                                           const ignis_topology &topology, uint32_t prefill_chunk_tokens,
                                           uint32_t max_context_tokens, int32_t kv_format,
                                           const ignis_model_load_options *options, const RopeScaling &rope_scaling,
                                           uint64_t vision_pool_bytes, bool vision_pool_host, std::string *error) {
  auto fn = std::make_unique<FlashNextModel>();
  fn->g = Geometry::from(topology);
  fn->kv_format = kv_format;
  fn->prefill_chunk_tokens = prefill_chunk_tokens;
  fn->max_context_tokens = max_context_tokens;
  fn->vision_pool_bytes = vision_pool_bytes;
  fn->vision_pool_host = vision_pool_bytes != 0 && vision_pool_host;
  fn->decode_lanes = options != nullptr && options->decode_lanes != 0 ? options->decode_lanes : kDefaultDecodeLanes;
  fn->residency = options != nullptr ? options->residency : nullptr;
  if (options != nullptr) {
    // GitHub #934: a narrower width to carve the buffers at, in the residency's solo block.
    if (options->solo_narrow_tokens != 0) {
      if (options->solo_narrow_tokens >= prefill_chunk_tokens || options->solo_narrow_tokens % 128 != 0) {
        *error = "solo_narrow_tokens " + std::to_string(options->solo_narrow_tokens) +
                 " is not a multiple of 128 below prefill_chunk_tokens " + std::to_string(prefill_chunk_tokens);
        return nullptr;
      }
      fn->narrow_tokens = options->solo_narrow_tokens;
      fn->solo_tokens = prefill_chunk_tokens;
    }
    fn->speculative_backend = options->speculative_backend;
    fn->draft_tokens = options->draft_tokens;
    fn->draft_row_budget = options->draft_row_budget;
    fn->expert_format = options->expert_format;
    fn->mtp_expert_format = options->mtp_expert_format;
    // GitHub #951: the VRAM plan's line for the prompt chunk graphs' execs; GitHub #1024: and
    // what the execs kept at once are planned to take of it, a node and once past their nodes.
    fn->prefill_graphs.set_budget(options->prefill_graph_bytes, options->prefill_graph_node_bytes,
                                  options->prefill_graph_margin_bytes);
    // GitHub #949: whether the prompt calls attend their rows in pairs, read by finish_load.
    if (options->prefill_attention_pairs > IGNIS_PREFILL_ATTENTION_PAIRS_ON) {
      *error = "prefill_attention_pairs " + std::to_string(options->prefill_attention_pairs) +
               " is none of auto (0), off (1) or on (2)";
      return nullptr;
    }
    fn->prompt_pairs_option = options->prefill_attention_pairs;
    // GitHub #987: the rows from which the load's verify calls take one launch, before anything is sized
    // by them (call_scratch_bytes); Qwen4-35B-A3B's alone read them (heads.h's verify_launch_rows).
    if (const uint32_t from = options->verify_launch_from; from != 0) {
      if (from < static_cast<uint32_t>(kVerifyLaunchFromMin) || from > static_cast<uint32_t>(kVerifyLaunchFromDefault)) {
        *error = "verify_launch_from " + std::to_string(from) + ": 0, or " + std::to_string(kVerifyLaunchFromMin) +
                 " to " + std::to_string(kVerifyLaunchFromDefault);
        return nullptr;
      }
      fn->g.verify_launch_from = static_cast<int32_t>(from);
    }
    // GitHub #847: the layers' NVFP4 activation scales, copied: every layer's, or none.
    const uint32_t layers = options->nvfp4_activation_scale_layers;
    if (layers != 0 || options->nvfp4_activation_scales != nullptr) {
      if (options->nvfp4_activation_scales == nullptr || layers != static_cast<uint32_t>(fn->g.layers)) {
        *error = "the load names NVFP4 activation scales for " + std::to_string(layers) +
                 " layers, and the model has " + std::to_string(fn->g.layers);
        return nullptr;
      }
      fn->nvfp4_scales.resize(layers);
      for (uint32_t l = 0; l < layers; ++l) {
        const float gate_up = options->nvfp4_activation_scales[2 * l];
        const float down = options->nvfp4_activation_scales[2 * l + 1];
        if (!(std::isfinite(gate_up) && gate_up > 0.0f && std::isfinite(down) && down > 0.0f)) {
          *error = "layer " + std::to_string(l) + "'s NVFP4 activation scales (" + std::to_string(gate_up) + ", " +
                   std::to_string(down) + ") are not finite and positive";
          return nullptr;
        }
        fn->nvfp4_scales[l] = ignis_moe_nvfp4_scales{gate_up, down};
      }
    }
  }
  // GitHub #846: each slot table runs on its records' format's entries (fn_moe_experts); a format
  // this build has none for is refused here, by name, before any launch. NVFP4's (GitHub #847)
  // take every layer's activation scales, which the load names (above): one without is refused too.
  const bool activation_scales = fn->nvfp4_scales.size() == static_cast<std::size_t>(fn->g.layers);
  for (const auto &[table, format, routed] : {std::tuple{"the routed experts", fn->expert_format, true},
                                              std::tuple{"the MTP head's experts", fn->mtp_expert_format, false}}) {
    if (std::string why = fn_expert_format_refusal(table, format, routed, fn->g.moe(), activation_scales);
        !why.empty()) {
      *error = std::move(why);
      return nullptr;
    }
  }
  try {
    fn->moe_prefill_route = moe_prefill_route(fn->g.moe(), fn->expert_format);
  } catch (const std::invalid_argument &e) {
    *error = e.what();
    return nullptr;
  }
  // GitHub #939: an NVFP4 load reads its prompt rows' switches; a load whose routed experts are
  // trellis runs neither, so it never reads them.
  if (fn->expert_format == IGNIS_MOE_FORMAT_NVFP4) {
    try {
      fn->nvfp4_prompt = nvfp4_prompt_switches();
    } catch (const std::invalid_argument &e) {
      *error = e.what();
      return nullptr;
    }
    if (!fn->nvfp4_prompt.static_scales && !fn->nvfp4_prompt.reference) {
      *error = "IGNIS_NVFP4_PROMPT_SCALES=token runs on the reference kernels alone in this build: set "
               "IGNIS_NVFP4_PROMPT_KERNEL=reference beside it";
      return nullptr;
    }
  }
  fn->decode_rows = fn->decode_lanes;
  if (fn->decode_lanes > max_decode_lanes()) {
    *error = "decode_lanes " + std::to_string(fn->decode_lanes) + " is more than the " +
             std::to_string(max_decode_lanes()) + " a Flash-Next round serves";
    return nullptr;
  }
  // The binder first: a set of descriptors is right or wrong whatever the
  // geometry, and a caller learns which before learning whether this
  // program runs the geometry. An MTP load's head tensors (`mtp.*`) bind on
  // their own; on any other load they are the trunk binder's extras.
  const bool mtp = fn->speculative_backend == IGNIS_SPECULATIVE_MTP;
  std::vector<ignis_bound_tensor> trunk, head;
  for (uint64_t i = 0; i < count; ++i) {
    const bool is_head = mtp && tensors[i].name != nullptr && std::strncmp(tensors[i].name, "mtp.", 4) == 0;
    (is_head ? head : trunk).push_back(tensors[i]);
  }
  fn->weights = bind_flash_next(trunk.data(), trunk.size(), topology, error);
  if (fn->weights == nullptr) {
    return nullptr;
  }
  if (mtp) {
    fn->mtp = bind_mtp(head.data(), head.size(), topology, error);
    if (fn->mtp == nullptr) {
      *error = "the MTP head: " + *error;
      return nullptr;
    }
    if (options->mtp_expert_slots != nullptr) {
      const auto entries = static_cast<std::size_t>(Geometry::from(topology).experts) * 2;
      fn->mtp_slot_table.assign(options->mtp_expert_slots, options->mtp_expert_slots + entries);
    }
  } else if (options != nullptr && options->mtp_expert_slots != nullptr) {
    *error = "mtp_expert_slots without the MTP backend";
    return nullptr;
  }
  if (const std::string why = geometry_refusal(fn->g); !why.empty()) {
    *error = "Qwen3.8-Flash-Next's program does not run this geometry (its weights bind): " + why;
    return nullptr;
  }
  // Spec flash-next/07: the verify round, with a test's drafts (VERIFY_ONLY) or the MTP head's.
  if (fn->speculative_backend != IGNIS_SPECULATIVE_NONE) {
    if (const std::string why = verify::refusal(fn->g, fn->decode_lanes, fn->draft_tokens, fn->draft_row_budget,
                                                attention_sections(*fn), gdn_layers(*fn));
        !why.empty()) {
      *error = "Qwen3.8-Flash-Next's verify round: " + why;
      return nullptr;
    }
    fn->decode_rows = verify::decode_rows(fn->decode_lanes, fn->draft_tokens, fn->draft_row_budget);
  }
  // GitHub #814: a DFlash2 load's drafter -- its file's geometry and the layers its taps read, which
  // its companion names (dflash2.h); its weights bind beside the program's (model.cu).
  if (fn->speculative_backend == IGNIS_SPECULATIVE_DFLASH2) {
    if (const std::string why =
            dflash2::refusal(fn->g, options->dflash2, options->dflash2_attention_inputs, fn->draft_tokens);
        !why.empty()) {
      *error = "Flash-Next's program's DFlash2 drafter: " + why;
      return nullptr;
    }
    fn->dflash2 = dflash2::bind(*options->dflash2, options->dflash2_attention_inputs);
  } else if (options != nullptr && (options->dflash2 != nullptr || options->dflash2_attention_inputs != nullptr)) {
    *error = "dflash2 and dflash2_attention_inputs name a DFlash2 drafter, and this load's backend is not DFlash2";
    return nullptr;
  }
  // GitHub #829: the drafter's draft vocabulary, under the MTP head or DFlash2, over an FP8 row-scale
  // head (draft_vocab.h).
  if (options != nullptr && (options->draft_vocab != nullptr || options->draft_vocab_count != 0)) {
    if (fn->speculative_backend != IGNIS_SPECULATIVE_MTP && fn->speculative_backend != IGNIS_SPECULATIVE_DFLASH2) {
      *error = "a draft vocabulary is a drafter's (MTP or DFlash2), and this load drafts with neither";
      return nullptr;
    }
    const Linear &head = fn->weights->head;
    if ((head.format != WeightFormat::Fp8RowScale && head.format != WeightFormat::F6RowScale) || head.cols % 64 != 0 ||
        head.cols > 4096) {
      *error = "a draft vocabulary scores an FP8 row-scale head of at most 4096 columns, a multiple of 64; this "
               "model's is not one";
      return nullptr;
    }
    if (const std::string why = draft_vocab::refusal(options->draft_vocab, options->draft_vocab_count, fn->g.vocab);
        !why.empty()) {
      *error = "Flash-Next's program's draft vocabulary: " + why;
      return nullptr;
    }
    fn->draft_vocab_ids.assign(options->draft_vocab, options->draft_vocab + options->draft_vocab_count);
    fn->draft_vocab_context = options->draft_vocab_context != 0;
  } else if (options != nullptr && options->draft_vocab_context != 0) {
    *error = "draft_vocab_context without a draft vocabulary";
    return nullptr;
  }
  // GitHub #833: the head's chain stops where its drafts stop paying, read from the chances its
  // draft vocabulary states: a rule without them is refused.
  // GitHub #986: priced by its rows, within the rule's.
  static_assert(mtp_length::kNarrowRows == static_cast<int32_t>(verify::kDefaultRows), "a round's one-launch rows");
  if (options != nullptr) {
    const mtp::MtpChain chain{options->mtp_chain_column_cost,   options->mtp_chain_step_cost,
                              options->mtp_chain_threshold,     options->mtp_chain_wide_cost,
                              options->mtp_chain_wide_row_cost, static_cast<int32_t>(options->mtp_chain_rows)};
    for (const float v : {chain.column_cost, chain.step_cost, chain.threshold, chain.wide_cost, chain.wide_row_cost}) {
      if (!std::isfinite(v) || v < 0.0F) {
        *error = "mtp_chain_column_cost, mtp_chain_step_cost, mtp_chain_threshold, mtp_chain_wide_cost and "
                 "mtp_chain_wide_row_cost are finite and not negative";
        return nullptr;
      }
    }
    if (options->mtp_chain_rows > verify::kMaxRows) {
      *error = "mtp_chain_rows " + std::to_string(options->mtp_chain_rows) + ": 0 or at most " +
               std::to_string(verify::kMaxRows);
      return nullptr;
    }
    if (chain.stops() && (fn->speculative_backend != IGNIS_SPECULATIVE_MTP || fn->draft_vocab_ids.empty())) {
      *error = "an MTP chain's stop reads the chances a draft vocabulary's head states: it needs the MTP head on one";
      return nullptr;
    }
    fn->mtp_chain = chain;
    // GitHub #976: the load refused the sampled draft but on the MTP head's draft vocabulary (model.cu).
    if (options->draft_rule == IGNIS_DRAFT_RULE_SAMPLED) {
      fn->draft_rule = {true, options->drafter_temperature_factor, options->drafter_top_p};
    }
  }
  // GitHub #880: FP8 activations for a prompt chunk's dense matrices, Qwen4-35B-A3B's alone: they move
  // bits, and Flash-Next keeps its bits until its quality checks run on them.
  if (options != nullptr && options->prefill_dense_activations != IGNIS_PREFILL_DENSE_ACTIVATIONS_BF16) {
    if (options->prefill_dense_activations > IGNIS_PREFILL_DENSE_ACTIVATIONS_INT8_BELOW_12) {
      *error = "prefill_dense_activations " + std::to_string(options->prefill_dense_activations) +
               " is none of BF16 (0), FP8 (1), auto (2), INT8 (3) or INT8 below compute capability 12 (4)";
      return nullptr;
    }
    if (fn->g.hidden != kQwen4Heads.hidden || fn->g.q_heads != kQwen4Heads.q_heads) {
      *error = "FP8 prefill dense activations are Qwen4-35B-A3B's; this load is another model's (Flash-Next keeps "
               "BF16 activations)";
      return nullptr;
    }
    // GitHub #941: the route by the card's capability (flash_next_internal.h's prompt_route_is_fp8):
    // FP8 named runs, and a card with no image of the GEMM refuses it by name at the prepare below.
    const int compute_major = compute_major_here();
    fn->prompt_fp8 = prompt_route_is_fp8(options->prefill_dense_activations, compute_major);
    // GitHub #942: INT8 named, or auto below compute capability 12 (prompt_route_is_int8); GitHub
    // #971: or a trellis file's default on compute capability 8 to 11.
    fn->prompt_int8 = prompt_route_is_int8(options->prefill_dense_activations, compute_major);
    // The shared expert joins the matrices unless the measurement switch IGNIS_PREFILL_SHARED_FP8, read
    // at each such load (process_environment.h), holds it at BF16: `0`; unset or `1`, it joins them.
    bool shared_on = true;
    try {
      shared_on = ignis::named_switch("IGNIS_PREFILL_SHARED_FP8", true, {{"0", false}, {"1", true}});
      // GitHub #957, round 2: IGNIS_FP8_W8A8_PERSISTENT, read here and kept for the load's calls, refuses
      // the load here; round 3: IGNIS_FP8_W8A8_F6_LOADER too.
      if (fn->prompt_fp8) read_fp8_route_switches();
    } catch (const std::invalid_argument &e) {
      *error = e.what();
      return nullptr;
    }
    fn->shared_fp8 = fn->prompt_fp8 && shared_on;
    fn->shared_int8 = fn->prompt_int8 && shared_on;
    // GitHub #960: the products read their producers' codes unless the measurement switch
    // IGNIS_PREFILL_PRODUCER_CODES, read at each such load, keeps the passes of before: `0`; unset or
    // `1`, they read the gated norm's and the gate's; `gdn`, x's from the GDN layers' mixes too; `all`, x's
    // from every mix too. The same bytes whatever it says.
    try {
      const int codes =
          ignis::named_switch("IGNIS_PREFILL_PRODUCER_CODES", 1, {{"0", 0}, {"1", 1}, {"gdn", 2}, {"all", 3}});
      fn->producer_codes = codes != 0;
      fn->gdn_mix_codes = codes == 2;
      fn->every_mix_codes = codes == 3;
    } catch (const std::invalid_argument &e) {
      *error = e.what();
      return nullptr;
    }
  }
  // GitHub #943, #944: the hyper-connection mixes' prompt products, Qwen4-35B-A3B's alone: the load
  // option prefill_hc_activations, which wins over the dense option (its zeroed FOLLOW takes the dense
  // route's format), and IGNIS_PREFILL_HC_ACTIVATIONS, which wins over both where it is set
  // (flash_next_internal.h's hc_prompt_format). A code past AUTO is refused on any program's load.
  const uint32_t hc_option = options != nullptr ? options->prefill_hc_activations : IGNIS_PREFILL_HC_ACTIVATIONS_FOLLOW;
  if (hc_option > IGNIS_PREFILL_HC_ACTIVATIONS_AUTO) {
    *error = "prefill_hc_activations " + std::to_string(hc_option) +
             " is none of follow (0), BF16 (1), FP8 (2), INT8 (3) or auto (4)";
    return nullptr;
  }
  if (fn->g.hidden == kQwen4Heads.hidden && fn->g.q_heads == kQwen4Heads.q_heads) {
    HcActivations hc = HcActivations::Follow;
    try {
      hc = hc_activations_switch();
    } catch (const std::invalid_argument &e) {
      *error = e.what();
      return nullptr;
    }
    uint32_t code = hc_option;
    if (hc == HcActivations::Bf16) {
      code = IGNIS_PREFILL_HC_ACTIVATIONS_BF16;
    } else if (hc == HcActivations::Fp8) {
      code = IGNIS_PREFILL_HC_ACTIVATIONS_FP8;
    } else if (hc == HcActivations::Int8) {
      code = IGNIS_PREFILL_HC_ACTIVATIONS_INT8;
    }
    int device = 0, compute_major = 0;
    if (cudaGetDevice(&device) == cudaSuccess) {
      (void)cudaDeviceGetAttribute(&compute_major, cudaDevAttrComputeCapabilityMajor, device);
    }
    // GitHub #942: INT8, named or the dense products' INT8 route followed, runs on the load's INT8
    // copies of the mixes (int8_prompt.h).
    fn->prompt_hc = hc_prompt_format(code, fn->prompt_fp8, fn->prompt_int8, compute_major);
    fn->prompt_hc_named = hc_prompt_format_named(code);
    fn->prompt_hc_by_switch = hc != HcActivations::Follow;
  }
  try {
    if (rope_scaling.is_yarn() && topology.trained_positions == 0) {
      *error = "Qwen3.8-Flash-Next's plan: trained_positions is 0, and a YaRN table is built from the model's";
      return nullptr;
    }
    fn->rope = text_rope(topology, rope_scaling);
    fn->sizes = plan_sizes(*fn);
  } catch (const std::exception &e) {
    *error = std::string("Qwen3.8-Flash-Next's plan: ") + e.what();
    return nullptr;
  }
  return fn;
}

ignis_model_reservations reservations(const FlashNextModel &fn) {
  ignis_model_reservations out{};
  out.workspace_bytes = fn.sizes.prefill_scratch;
  out.sampling_bytes = sampling_staging_bytes(fn.sizes);
  out.decode_graph_bytes = fn.sizes.decode_scratch;
  out.activation_bytes = fn.sizes.activations + fn.sizes.moe;
  out.verify_round_bytes = fn.sizes.verify;
  out.drafter_round_bytes = fn.sizes.drafter;
  // GitHub #943: the mixes' INT8 copies, on the dense prefill's line.
  out.trellis_dense_bytes = fn.sizes.int8_copies;
  // GitHub #557: the embedding pool where it takes VRAM; a host-resident one is not in the plan.
  out.media_embedding_bytes = fn.vision_pool_host ? 0 : fn.vision_pool_bytes;
  return out;
}

ignis_model_reservations reserved(const ignis_model &model) {
  const auto bytes = [](const std::unique_ptr<ninfer::DeviceBuffer> &buffer) -> uint64_t {
    return buffer != nullptr ? buffer->bytes : 0;
  };
  const auto capacity = [](const std::unique_ptr<ninfer::DeviceArena> &arena) -> uint64_t {
    return arena != nullptr ? arena->capacity() : 0;
  };
  const FlashNextModel &fn = *model.flash_next;
  ignis_model_reservations out{};
  out.workspace_bytes = capacity(model.scratch);
  out.sampling_bytes = bytes(model.sampling_single_configs) + bytes(model.sampling_single_positions) +
                       bytes(model.sampling_single_out) + bytes(model.sampling_decode_configs) +
                       bytes(model.sampling_decode_positions) + bytes(model.sampling_decode_out) +
                       bytes(model.sampling_decode_logits) + bytes(model.sampling_decode_permitted) +
                       bytes(model.sampling_decode_permitted_counts) + bytes(model.sampling_decode_permitted_probs) +
                       capacity(model.sampling_workspace);
  // GitHub #814: the handle's slots are a DFlash2 load's alone, on its drafter's line.
  out.decode_graph_bytes = capacity(model.decode_graph_scratch) + bytes(model.decode_graph_token_ids);
  for (const auto *buffer : {&fn.residual, &fn.x, &fn.y, &fn.injections, &fn.token_ids, &fn.slots, &fn.positions,
                             &fn.ngram_rows, &fn.moe_workspace, &fn.moe_acc, &fn.router_ids, &fn.router_weights,
                             &fn.router_logits, &fn.lookahead_ids, &fn.lookahead_weights, &fn.lookahead_logits,
                             &fn.shared_h, &fn.shared_out, &fn.shared_fp8_workspace, &fn.mtp_tokens,
                             &fn.mtp_slots}) {
    out.activation_bytes += bytes(*buffer);
  }
  out.verify_round_bytes = fn.verify != nullptr ? fn.verify->device_bytes() : 0;
  out.drafter_round_bytes = fn.dflash2 != nullptr ? dflash2::device_bytes(model, *fn.dflash2) : 0;
  out.drafter_round_bytes += fn.draft_vocab != nullptr ? draft_vocab::held_bytes(*fn.draft_vocab) : 0;
  out.media_embedding_bytes = model.vision_pool.device_bytes();
  out.trellis_dense_bytes = bytes(fn.int8_copies);
  return out;
}

int32_t carve_buffers(ignis_model &model, FlashNextModel &fn, uint32_t width, std::string *error) {
  fn.prefill_chunk_tokens = width;
  const Sizes s = plan_sizes(fn);
  const auto lanes = static_cast<std::size_t>(std::max<uint32_t>(fn.decode_lanes, 1));
  auto *base = static_cast<unsigned char *>(fn.solo_base);
  std::size_t used = 0;
  for (const SoloBuffer &each : solo_buffers(fn)) {
    std::unique_ptr<ninfer::DeviceBuffer> &buffer = *each.buffer;
    if (buffer == nullptr) buffer = std::make_unique<ninfer::DeviceBuffer>();
    buffer->p = base + used;
    buffer->bytes = aligned(each.bytes);
    used += buffer->bytes;
  }
  const std::size_t scratch_at = used;
  used += s.prefill_scratch;
  const uint64_t room = width == fn.narrow_tokens ? fn.solo_narrow_bytes : fn.solo_wide_bytes;
  if (used > room) {
    *error = "the program's buffers at " + std::to_string(width) + " tokens take " + std::to_string(used) +
             " bytes, more than the " + std::to_string(room) + " the residency's solo read's block holds for them";
    return -1;
  }
  try {
    model.scratch = std::make_unique<ninfer::DeviceArena>(ninfer::DeviceSpan{base + scratch_at, s.prefill_scratch});
  } catch (const std::exception &e) {
    *error = std::string("the prefill scratch in the solo read's block: ") + e.what();
    return -1;
  }
  model.prefill_scratch_bytes = s.prefill_scratch;
  if (fn.vision()) fn.rope_deltas = static_cast<int32_t *>(fn.positions->p) + lanes;
  return 0;
}

int32_t carve_solo(ignis_model &model, FlashNextModel &fn, uint32_t width, cudaStream_t stream, std::string *error) {
  if (carve_buffers(model, fn, width, error) != 0) return -1;
  // The MoE workspace and its accumulator zeroed, as ignis_moe_workspace_init leaves them, with no
  // second ignis_moe_prepare: the load prepared the device once and read its switches then.
  const std::string at = " at " + std::to_string(width) + " tokens";
  if (!check_cuda(cudaMemsetAsync(fn.moe_workspace->p, 0, fn.moe_workspace->bytes, stream), "zeroing the MoE workspace" + at,
                  error) ||
      !check_cuda(cudaMemsetAsync(fn.moe_acc->p, 0, fn.moe_acc->bytes, stream), "zeroing the MoE accumulator" + at, error)) {
    return -1;
  }
  return 0;
}

int32_t finish_load(ignis_model &model, std::string *error) {
  FlashNextModel &fn = *model.flash_next;
  const Geometry &g = fn.g;
  const ignis_moe_geometry moe = g.moe();
  if (fn.residency == nullptr) {
    *error = "a Flash-Next load needs its expert residency (ignis_model_load_options.residency)";
    return -1;
  }
  if (ignis_residency_check_router(fn.residency, moe.experts, moe.top_k) != 0) {
    *error = std::string("the expert residency does not fit the model: ") + ignis_residency_last_error();
    return -1;
  }
  // GitHub #926, the full-rate rule (full_rate.h): the prompt routes whose tensor-core products
  // accumulate in fp32 -- the indexer's scores, the Union form, the GDN prefill's prepare -- run on a
  // card outside the rule, compute capability 12.0 and up; an RTX 30 or RTX 40
  // card keeps the routes of before, whatever their switches say (each switch is still read, so a
  // value it does not know refuses the load there too).
  const bool full_rate = ignis::full_rate::f32_accumulate_here();
  fn.prompt_gdn_tensor_cores = full_rate;
  // GitHub #856: the residency is admitted before the model loads (flash_next.rs build_residency).
  try {
    fn.fixed_slots = fixed_slots_switch() && ignis_residency_slots_fixed(fn.residency) == 1;
    // GitHub #931: read beside it, so a value the switch does not know refuses the load by name.
    fn.prompt_indexer_mma = indexer_mma_switch() && full_rate;
    // GitHub #949: so is IGNIS_FN_PROMPT_UNION, on a load whose prompt chunks run the Union form; unset,
    // the load option prefill_attention_pairs: off, one row at a time; on, the pairs; auto, the card's
    // plan (qsa_sparse.h union_rows_here).
    fn.prompt_union_rows = prompt_union_rows_for(fn.prompt_pairs_option, reads_prompt_union(g) ? prompt_union_switch() : 0, full_rate);
    // GitHub #951: and IGNIS_PREFILL_GRAPHS, on every load.
    fn.prefill_graphs.set_on(prefill_graphs_switch());
  } catch (const std::invalid_argument &e) {
    *error = e.what();
    return -1;
  }
  // GitHub #933: ignis's own GDN prefill sets its kernels' attributes on the device here, outside
  // any prompt chunk's capture (prefill_graph.h), and refuses a card it fits on no SM of.
  if (model.gdn_prefill_ours) {
    try {
      (void)ignis::gdn_prefill::recurrence_warps(g.gdn_value_heads);
    } catch (const std::exception &e) {
      *error = std::string("ignis's own GDN prefill: ") + e.what();
      return -1;
    }
  }
  // GitHub #855: the measurement switch IGNIS_ROUTING_TRACE=<dir> (routing_trace.h): every plain
  // decode round's routing recorded to a file of its own there. It records the lookahead, which only
  // the residency step runs, and plain rounds alone, so a load whose slot tables are fixed, or that
  // speculates, is refused by name. It allocates nothing on the card.
  if (const std::string dir = ignis::process_environment("IGNIS_ROUTING_TRACE"); !dir.empty()) {
    if (fn.fixed_slots) {
      *error = "IGNIS_ROUTING_TRACE records the residency step's lookahead, which this load, holding every expert "
               "on fixed slot tables, does not run: set IGNIS_FN_FIXED_SLOTS=0 beside it";
      return -1;
    }
    if (fn.speculative_backend != IGNIS_SPECULATIVE_NONE) {
      *error = "IGNIS_ROUTING_TRACE records plain decode rounds, and this load's speculation decodes in verify "
               "rounds, which it does not record: load it without speculation";
      return -1;
    }
    routing_trace::Shape shape;
    shape.layers = static_cast<uint32_t>(g.layers);
    shape.experts = moe.experts;
    shape.top_k = moe.top_k;
    shape.rows = fn.decode_rows;
    try {
      fn.routing_block = std::make_unique<ninfer::PinnedHostBuffer>(routing_trace::block_bytes(shape));
    } catch (const std::exception &e) {
      *error = std::string("IGNIS_ROUTING_TRACE: its page-locked block: ") + e.what();
      return -1;
    }
    std::string why;
    fn.routing_trace = routing_trace::Recorder::open(dir, shape, fn.routing_block->data(), &why);
    if (fn.routing_trace == nullptr) {
      *error = "IGNIS_ROUTING_TRACE=" + dir + ": " + why;
      return -1;
    }
  }
  model.hidden = static_cast<uint64_t>(g.hidden);
  model.vocab = static_cast<uint64_t>(g.vocab);
  model.rms_norm_eps = g.rms_norm_eps;
  model.prefill_chunk_tokens = fn.prefill_chunk_tokens;
  model.max_context_tokens = fn.max_context_tokens;
  model.kv_format = fn.kv_format;

  // The MoE ops, the FP8 linear and the mix's prefill products configure the device once, here,
  // outside any capture.
  if (ignis_moe_prepare(&moe) != 0) {
    *error = std::string("ignis_moe_prepare: ") + ignis_moe_last_error();
    return -1;
  }
  // After ignis_moe_prepare, which refused an IGNIS_SM120A_ROUTES other than `0` or `1`: the mix's
  // prepare reads the switch again and takes any other value as `0`, refusing nothing (hc_prefill.cu).
  // GitHub #958: a residency that does not hold every expert copies them beside the prompt's kernels.
  fn_hc_prepare(ignis_residency_slots_fixed(fn.residency) != 1);
  // GitHub #880: so does the W8A8 GEMM a chunk's FP8 activations run on, whose image only a card of
  // compute capability 12.0 holds.
  if (fn.prompt_fp8 && ignis_image_gemm_prepare() != 0) {
    const cudaError_t err = cudaGetLastError();
    *error = err == cudaErrorNoKernelImageForDevice || err == cudaErrorInvalidDeviceFunction
                 ? std::string("FP8 prefill dense activations run on the W8A8 GEMM, which this card has no image of "
                               "(compute capability 12.0 alone); prefill_dense_activations 0 keeps BF16")
                 : std::string("ignis_image_gemm_prepare: ") + ignis_image_gemm_last_error();
    return -1;
  }
  // GitHub #942: and the dense prefill's integer GEMM INT8 activations run on, which every card from
  // compute capability 8.6 holds.
  if (fn.prompt_int8 && ignis_dense_prefill_prepare() != 0) {
    *error = std::string("ignis_dense_prefill_prepare: ") + ignis_trellis_last_error();
    return -1;
  }
  // GitHub #943, #944: so do the mixes' 8-bit prompt products. A format a code named (the load option
  // prefill_hc_activations or IGNIS_PREFILL_HC_ACTIVATIONS) on a card without its image refuses the
  // load, naming which; one FOLLOW or AUTO brought keeps BF16 there (the RTX 5090 under
  // IGNIS_SM120A_ROUTES=0, as the mix's #879 route does).
  if (fn.prompt_hc != PromptEightBit::Off && !fn_hc_prepare_eight_bit(fn.prompt_hc)) {
    if (fn.prompt_hc_named) {
      const bool int8 = fn.prompt_hc == PromptEightBit::Int8;
      const std::string named = fn.prompt_hc_by_switch ? std::string("IGNIS_PREFILL_HC_ACTIVATIONS=") + (int8 ? "int8" : "fp8")
                                                       : std::string("prefill_hc_activations ") + (int8 ? "int8" : "fp8");
      // GitHub #942: INT8's integer kernels are in every architecture the build holds.
      *error = int8 ? named + ": this card has no image of the mixes' integer kernels; `bf16` keeps BF16"
                    : named + " runs on the block-scaled FP8 MMA, which this card has no image of (compute "
                              "capability 12.0 alone, and not under IGNIS_SM120A_ROUTES=0); `bf16` or `auto` keeps BF16";
      return -1;
    }
    fn.prompt_hc = PromptEightBit::Off;
  }
  if (!check_cuda(cudaStreamCreate(&model.stream), "cudaStreamCreate", error)) {
    model.stream = nullptr;
    return -1;
  }
  if (!check_cuda(cudaEventCreateWithFlags(&fn.lookahead_read, cudaEventDisableTiming), "the lookahead event",
                  error)) {
    fn.lookahead_read = nullptr;
    return -1;
  }
  if (!fn.shared_branch.create(error)) {
    return -1;
  }
  try {
    const Sizes &s = fn.sizes;
    const auto rows = static_cast<std::size_t>(fn.rows());
    const auto lanes = static_cast<std::size_t>(std::max<uint32_t>(fn.decode_lanes, 1));
    const auto buffer = [](std::size_t bytes) { return std::make_unique<ninfer::DeviceBuffer>(aligned(bytes)); };
    // GitHub #934 (ADR 0113): with the solo read's loan the call scratch, the activations and the
    // MoE block are carved in the residency's solo block at the prefill chunk (carve_solo), below.
    const bool solo = fn.narrow_tokens != 0;

    if (!solo) {
      model.scratch = std::make_unique<ninfer::DeviceArena>(s.prefill_scratch);
      model.prefill_scratch_bytes = s.prefill_scratch;
    }
    model.decode_graph_scratch = std::make_unique<ninfer::DeviceArena>(s.decode_scratch);

    // The sampling staging, as model.cu reserves it for the 27B.
    model.sampling_single_configs = std::make_unique<ninfer::DeviceBuffer>(sizeof(ninfer::ops::SamplingConfig));
    model.sampling_single_positions = std::make_unique<ninfer::DeviceBuffer>(sizeof(int32_t));
    model.sampling_single_out = std::make_unique<ninfer::DeviceBuffer>(sizeof(int32_t));
    model.sampling_decode_configs =
        std::make_unique<ninfer::DeviceBuffer>(sizeof(ninfer::ops::SamplingConfig) * IGNIS_DECODE_MAX_BATCH);
    model.sampling_decode_positions = std::make_unique<ninfer::DeviceBuffer>(sizeof(int32_t) * IGNIS_DECODE_MAX_BATCH);
    model.sampling_decode_out = std::make_unique<ninfer::DeviceBuffer>(sizeof(int32_t) * IGNIS_DECODE_MAX_BATCH);
    model.sampling_decode_logits = std::make_unique<ninfer::DeviceBuffer>(s.sampling_logits);
    // GitHub #1006: a stamp for each of its columns, a row of the widest call each (kept_scores.h).
    fn.kept_columns.resize(static_cast<uint32_t>(s.sampling_logits / (static_cast<std::size_t>(fn.g.vocab) * sizeof(uint16_t))));
    model.sampling_decode_permitted = std::make_unique<ninfer::DeviceBuffer>(
        sizeof(int32_t) * IGNIS_DECODE_MAX_BATCH * IGNIS_MAX_PERMITTED_TOKENS);
    model.sampling_decode_permitted_counts =
        std::make_unique<ninfer::DeviceBuffer>(sizeof(int32_t) * IGNIS_DECODE_MAX_BATCH);
    model.sampling_decode_permitted_probs = std::make_unique<ninfer::DeviceBuffer>(sizeof(float) * IGNIS_DECODE_MAX_BATCH);
    model.sampling_workspace = std::make_unique<ninfer::DeviceArena>(s.sampling_workspace);

    if (!solo) {
      fn.residual = buffer(rows * g.residual_width() * 2);
      fn.x = buffer(rows * g.hidden * 2);
      fn.y = buffer(rows * g.hidden * 2);
      fn.injections = buffer(2 * rows * g.streams * sizeof(float));  // two mixes' (forward)
      fn.token_ids = buffer(rows * sizeof(int32_t));
      fn.slots = buffer(lanes * sizeof(int32_t));
      fn.positions = buffer(positions_bytes(fn));
      fn.ngram_rows = buffer(rows * g.ngram_heads * g.ngram_row_bytes());
      fn.moe_workspace = buffer(ignis_moe_workspace_bytes(&moe, moe_decode_tokens(fn), fn.prefill_chunk_tokens));
      fn.moe_acc = buffer(rows * g.hidden * sizeof(int64_t));
      fn.router_ids = buffer(rows * g.experts_per_token * sizeof(int32_t));
      fn.router_weights = buffer(rows * g.experts_per_token * sizeof(float));
      fn.router_logits = buffer(rows * g.experts * sizeof(float));
      fn.lookahead_ids = buffer(rows * g.experts_per_token * sizeof(int32_t));
      fn.lookahead_weights = buffer(rows * g.experts_per_token * sizeof(float));
      fn.lookahead_logits = buffer(rows * g.experts * sizeof(float));
      fn.shared_h = buffer(rows * g.shared_intermediate * sizeof(__nv_bfloat16));
      fn.shared_out = buffer(rows * g.hidden * sizeof(float));
      // GitHub #558 (ADR 0087): a vision load's rope deltas, after the positions (positions_bytes).
      if (fn.vision()) fn.rope_deltas = static_cast<int32_t *>(fn.positions->p) + lanes;
    }
    // GitHub #941: the shared expert's FP8 workspace, outside the solo read's block (a view of the
    // loan would not hold it), at the widest chunk the load runs.
    if (fn.shared_fp8) {
      fn.shared_fp8_workspace = buffer(shared_fp8_bytes(shared_fp8_rows(fn), g.hidden, g.shared_intermediate));
    }
    // GitHub #957: the six-bit matrices the binder staged once in bytes no weight reads, their codes
    // written here before any chunk (or the INT8 copies below) reads them.
    {
      std::string why;
      if (stage_f6_once(*fn.weights, g.hidden, g.shared_intermediate, nullptr, &why) != 0 ||
          !check_cuda(cudaDeviceSynchronize(), "the six-bit matrices staged once", &why)) {
        *error = "the six-bit matrices staged once: " + why;
        return -1;
      }
    }
    // GitHub #942: on INT8 activations its own workspace there, and the matrices whose prompt calls
    // run INT8 by INT8 marked (GitHub #971: each call converts its own copy). GitHub #943: the mixes'
    // INT8 copies, converted once here from the placed weights before any chunk runs.
    if (fn.shared_int8) {
      fn.shared_fp8_workspace = buffer(shared_int8_bytes(shared_fp8_rows(fn), g.hidden, g.shared_intermediate));
    }
    if (fn.prompt_int8) mark_int8(*fn.weights);
    if (s.int8_copies != 0) {
      fn.int8_copies = buffer(s.int8_copies);
      std::string why;
      if (make_int8_copies(*fn.weights, fn.int8_copies->p, s.int8_copies, nullptr, &why) != 0 ||
          !check_cuda(cudaDeviceSynchronize(), "the INT8 copies", &why)) {
        *error = "the INT8 prompt route's copies: " + why;
        return -1;
      }
    }
    fn.round_inputs = std::make_unique<ninfer::PinnedHostBuffer>(round_inputs_layout(fn).total);
  } catch (const std::exception &e) {
    *error = std::string("Flash-Next's reservations: ") + e.what();
    return -1;
  }
  // GitHub #934 (ADR 0113): the solo read's loan -- the buffers carved at the prefill chunk at the
  // base of the residency's solo block, and the loan lent to the expert cache; a span wider than the
  // chunk takes it back and carves them at the solo width over it (program_prefill).
  // An item past the chunk's scratch and the ring takes the loan to encode, as a wide span does
  // (vision_encode.cu): the plan's item bound is the one at the solo width, as without the loan.
  if (fn.narrow_tokens != 0) {
    if (ignis_residency_solo_block(fn.residency, &fn.solo_base, &fn.solo_narrow_bytes, &fn.solo_wide_bytes) != 0) {
      *error = std::string("a load at a narrower chunk than its solo width (solo_narrow_tokens) needs its residency's "
                           "solo read's block: ") +
               ignis_residency_last_error();
      fn.solo_base = nullptr;
      return -1;
    }
    if (carve_solo(model, fn, fn.narrow_tokens, model.stream, error) != 0) return -1;
    // Lent to the expert cache from the start, so writing has it at every round.
    if (ignis_residency_lend_solo(fn.residency, model.stream) != 0) {
      *error = std::string("lending the solo read's loan to the expert cache: ") + ignis_residency_last_error();
      return -1;
    }
  }
  // GitHub #557: the embedding pool, the 27B's pages at this model's width: in VRAM, or under the
  // host residency in mapped pinned host memory, which the host plan counted -- a host that will
  // not pin it fails the load, never moving the pool to the device.
  if (fn.vision()) {
    VisionEmbeddingPool &pool = model.vision_pool;
    pool.page_columns = IGNIS_MEDIA_EMBEDDING_PAGE_COLUMNS;
    pool.page_bytes = static_cast<std::size_t>(g.hidden) * IGNIS_MEDIA_EMBEDDING_PAGE_COLUMNS * sizeof(std::uint16_t);
    const auto bytes = static_cast<std::size_t>(fn.vision_pool_bytes);
    try {
      if (fn.vision_pool_host) {
        pool.mapped = std::make_unique<MappedHostRegion>(bytes);
      } else {
        pool.buffer = std::make_unique<ninfer::DeviceBuffer>(bytes);
      }
    } catch (const std::exception &e) {
      *error = std::string("the embedding pool of ") + std::to_string(bytes) + " bytes in " +
               (fn.vision_pool_host ? "mapped host memory" : "VRAM") + ": " + e.what() +
               (fn.vision_pool_host ? " -- keep it in VRAM (--vision-residency device) or turn vision off"
                                    : " -- lower --vision-embedding-pool or --vision-max-tokens");
      return -1;
    }
    pool.owner.assign(bytes / pool.page_bytes, nullptr);
    if (!check_cuda(cudaMemset(fn.rope_deltas, 0, std::max<uint32_t>(fn.decode_lanes, 1) * sizeof(int32_t)),
                    "zeroing the rope deltas", error)) {
      return -1;
    }
  }
  if (fn.speculative_backend != IGNIS_SPECULATIVE_NONE) {
    // GitHub #558 (ADR 0087): a vision load's axis records at the prefill scratch's base, which
    // no round reads: only a prefill call and an encode take the prefill scratch, and neither runs
    // while a round does (program_verify checks it is free).
    fn.verify = verify::create(g, fn.kv_format, fn.decode_lanes, fn.draft_tokens, fn.draft_row_budget,
                               attention_sections(fn), gdn_layers(fn), fn.mtp != nullptr, error, fn.vision(),
                               fn.vision() ? model.scratch->base() : nullptr, model.scratch->capacity(), fn.draft_rule);
    if (fn.verify == nullptr) {
      *error = "Flash-Next's verify round: " + *error;
      return -1;
    }
  }
  // GitHub #814: a DFlash2 load's round buffers (dflash2.h).
  if (fn.dflash2 != nullptr &&
      dflash2::allocate(model, *fn.dflash2, fn.decode_lanes, fn.draft_tokens, fn.draft_row_budget, error) != 0) {
    return -1;
  }
  // GitHub #829: the draft vocabulary's state, its context rows empty.
  if (!fn.draft_vocab_ids.empty()) {
    fn.draft_vocab = draft_vocab::create(fn.draft_vocab_ids.data(), static_cast<uint32_t>(fn.draft_vocab_ids.size()),
                                         g.vocab, static_cast<int32_t>(fn.decode_rows), fn.draft_vocab_context, error);
    if (fn.draft_vocab == nullptr) {
      *error = "Flash-Next's program's draft vocabulary: " + *error;
      return -1;
    }
    if (drafts_on_copy(fn) && draft_vocab::add_copy(*fn.draft_vocab, fn.weights->head, nullptr, error) != 0) {
      *error = "Flash-Next's program: " + *error;
      return -1;
    }
  }
  if (fn.mtp != nullptr) {
    // The head's experts are all resident: every slot names a record and a K class.
    if (fn.mtp_slot_table.size() != static_cast<std::size_t>(g.experts) * 2) {
      *error = "an MTP load needs its expert slot table (ignis_model_load_options.mtp_expert_slots)";
      return -1;
    }
    for (std::size_t i = 0; i < fn.mtp_slot_table.size(); ++i) {
      const ignis_moe_slot &slot = fn.mtp_slot_table[i];
      if (slot.record == nullptr || !ignis_moe::valid_k2(slot.k2)) {
        *error = "the MTP head's expert slot " + std::to_string(i) + " names no record or no K class";
        return -1;
      }
    }
    try {
      // GitHub #934: carved with the other buffers in the solo read's block (carve_solo).
      if (fn.narrow_tokens == 0) {
        const auto rows = static_cast<std::size_t>(fn.rows());
        fn.mtp_tokens = std::make_unique<ninfer::DeviceBuffer>(aligned(rows * sizeof(int32_t)));
        fn.mtp_slots =
            std::make_unique<ninfer::DeviceBuffer>(aligned(fn.mtp_slot_table.size() * sizeof(ignis_moe_slot)));
      }
    } catch (const std::exception &e) {
      *error = std::string("the MTP head's reservations: ") + e.what();
      return -1;
    }
    if (!check_cuda(cudaMemcpy(fn.mtp_slots->p, fn.mtp_slot_table.data(),
                               fn.mtp_slot_table.size() * sizeof(ignis_moe_slot), cudaMemcpyHostToDevice),
                    "uploading the MTP head's slot table", error)) {
      return -1;
    }
  }
  const ignis_moe_workspace workspace = moe_workspace(fn);
  if (ignis_moe_workspace_init(&workspace, static_cast<int64_t *>(fn.moe_acc->p), model.stream) != 0) {
    *error = std::string("ignis_moe_workspace_init: ") + ignis_moe_last_error();
    return -1;
  }
  return check_cuda(cudaStreamSynchronize(model.stream), "the load's synchronize", error) ? 0 : -1;
}

namespace {

// GitHub #1006 (spec #997): a held request's prefill draw keeps the row it was drawn from (`logits`, in
// the span's own block, about to go) for a repair, copied into the decode logits' column of the
// sequence's slot -- free between the rounds that use it as a lane column -- and stamped
// (kept_scores.h): the 27B's keep_draw_scores (step.cu). One device copy on the stream before the
// chunk's synchronize; a prefill that is not asked to keep them makes none. A slot past the buffer's
// columns keeps nothing, and a repair of its draw is refused. False and *error on a failed copy.
bool keep_draw_scores(ignis_model &model, FlashNextModel &fn, const ignis_seq &seq, const void *logits,
                      int32_t position, const ignis_sampling_params &sampling, ignis_kept_scores *kept,
                      std::string *error) {
  *kept = ignis_kept_scores{};
  if (seq.slot < 0 || static_cast<uint32_t>(seq.slot) >= fn.kept_columns.columns()) return true;
  const std::size_t row_bytes = static_cast<std::size_t>(fn.g.vocab) * sizeof(uint16_t);
  if (!check_cuda(cudaMemcpyAsync(static_cast<uint8_t *>(model.sampling_decode_logits->p) +
                                      static_cast<std::size_t>(seq.slot) * row_bytes,
                                  logits, row_bytes, cudaMemcpyDeviceToDevice, model.stream),
                  "keeping the draw's scores", error)) {
    return false;
  }
  kept->column = seq.slot;
  kept->epoch = fn.kept_columns.write(static_cast<uint32_t>(seq.slot), 1);
  kept->position = position;
  // The sampler counts a draw in its temperature branch only (step.cu's draw_counts).
  kept->counted = step::to_sampling_config(sampling, nullptr).temperature > 0.0F;
  return true;
}

// program_prefill's span, at the width its buffers are carved at now.
int32_t prefill_span(ignis_model *model, ignis_seq_pool *pool, ignis_seq *seq, const int32_t *token_ids,
                     uint64_t num_tokens, uint64_t start_position, const ignis_sampling_params *sampling,
                     const ignis_prefill_options *options, float *out_logits, const ignis_ngram_rows_source *source) {
  const auto refuse = [](const std::string &why) {
    step::set_error("ignis_program_prefill: " + why);
    return -1;
  };
  if (pool == nullptr || seq == nullptr || token_ids == nullptr || sampling == nullptr || num_tokens == 0) {
    return refuse("null argument or empty span");
  }
  if (!step::sampling_size_ok(*sampling)) return refuse("unrecognized ignis_sampling_params size");
  if (!step::redirect_inputs_ok(*sampling)) return refuse("stop_ids is null with a nonzero stop_id_count");
  FlashNextModel &fn = *model->flash_next;
  const Geometry &g = fn.g;
  bool span_ok = false;
  if (const std::string why = prefill_options_refusal(options, span_ok, source != nullptr); !why.empty()) {
    return refuse(why);
  }
  if (const std::string why = step::next_prompt_token_refusal(g.vocab, *sampling, options, out_logits); !why.empty()) {
    return refuse(why);
  }
  // GitHub #519: a span with a next prompt token draws nothing -- no head, no sample, no pending
  // token -- unless a retained image keeps its draw. GitHub #520: the MTP head's entry at its last
  // position takes that token, so an MTP load needs no draw there either.
  const int32_t next_prompt_token = step::next_prompt_token(options);
  const bool draws = step::span_draws(options);
  if (const std::string why = pool_refusal(fn, *pool); !why.empty()) return refuse(why);
  if (!ignis_seq_belongs_to(*pool, *seq)) return refuse("the sequence was not drawn from this pool");
  if (const char *why = ignis_seq_restore_refusal(*seq)) return refuse(why);
  if (seq->position != start_position) return refuse("start_position does not match the sequence frontier");
  seq->draws_id = ignis_next_draws_id();
  if (num_tokens > ignis_seq_token_capacity(*seq) - seq->position) {
    return refuse("span exceeds the sequence KV capacity");
  }
  if (seq->position + num_tokens > fn.max_context_tokens) {
    return refuse("the span runs past the load's max_context_tokens, which its scratch is sized for");
  }
  for (uint64_t i = 0; i < num_tokens; ++i) {
    if (token_ids[i] < 0 || token_ids[i] >= g.vocab) {
      return refuse("token id " + std::to_string(token_ids[i]) + " at " + std::to_string(i) +
                    " is outside the vocabulary");
    }
  }
  // GitHub #557: what the span rotates at -- a multimodal span's three axes, a text span on a
  // sequence after an image its positions plus the sequence's rope delta (the 27B's three-way
  // pick, gqa_layer.cu), every other span its positions, as before -- and the media columns its
  // placeholder rows take.
  if (const std::string why = multimodal_refusal(*model, *options, num_tokens); !why.empty()) return refuse(why);
  const bool multimodal = options->mrope_positions != nullptr;
  const bool shifted = !multimodal && seq->rope_delta != 0;
  if (shifted && !fn.vision()) return refuse("a sequence with a rope delta on a load without vision");
  // GitHub #1020: the attention readout, read at the span's last position into the load's page-locked
  // staging, made at the first prefill that arms one, after every refusal above; a prefill that names
  // none arms nothing.
  readout::Armed attention;
  if (const std::string why = readout::arm(g, attention_layers(fn), fn.max_context_tokens, *options,
                                           static_cast<int64_t>(start_position + num_tokens) - 1, &attention);
      !why.empty()) {
    return refuse(why);
  }
  const bool reads_attention = readout::names_readout(*options);
  if (reads_attention) {
    if (fn.readout_staging == nullptr) {
      try {
        fn.readout_staging = std::make_unique<ninfer::PinnedHostBuffer>(readout::staging_bytes(g, attention_layers(fn)));
      } catch (const std::exception &e) {
        return refuse(std::string("the attention readout's staging: ") + e.what());
      }
    }
    attention.staging = static_cast<uint8_t *>(fn.readout_staging->data());
  }
  // GitHub #855: the slot's next recorded round starts a sequence (routing_trace.h).
  if (fn.routing_trace != nullptr) fn.routing_trace->prefill(seq->slot);
  const auto began = std::chrono::steady_clock::now();
  cudaStream_t stream = model->stream;
  Views views = views_of(fn, pool);
  const std::size_t row_bytes = static_cast<std::size_t>(g.ngram_heads) * g.ngram_row_bytes();
  // GitHub #837: a deferred span's rows, which its first chunk asks its source for; the later
  // chunks stage theirs from here as a staged span's do. GitHub #951: a span of one chunk (every
  // span the server sends) fills the load's own block, made once at the widest chunk, so it neither
  // allocates nor zeroes them first; a wider span takes a block of its own, as before.
  std::vector<uint8_t> late_wider;
  uint8_t *late_host = nullptr;
  const uint8_t *span_rows = options->ngram_rows;
  if (source != nullptr) {
    try {
      // GitHub #934: at the widest chunk the load runs, its solo width under the loan.
      const std::size_t widest = std::max(fn.prefill_chunk_tokens, fn.solo_tokens) * row_bytes;
      if (fn.late_rows_pinned == nullptr) {
        fn.late_rows_pinned = std::make_unique<ninfer::PinnedHostBuffer>(widest);
        fn.late_rows_host = std::make_unique<uint8_t[]>(widest);
      }
      if (num_tokens * row_bytes <= widest) {
        late_host = fn.late_rows_host.get();
      } else {
        late_wider.resize(num_tokens * row_bytes);
        late_host = late_wider.data();
      }
    } catch (const std::exception &e) {
      return refuse(std::string("the deferred rows' blocks: ") + e.what());
    }
    span_rows = late_host;
  }
  std::uint16_t *span_logits = options->out_span_logits;
  const auto vocab = static_cast<std::size_t>(g.vocab);
  // GitHub #829: the span's latest tokens outside the draft vocabulary become context rows, ahead of
  // the rounds that draft after it.
  if (fn.draft_vocab != nullptr && draft_vocab::note_prompt(*fn.draft_vocab, token_ids, num_tokens, stream) != 0) {
    return refuse(std::string("the draft vocabulary's context rows: ") + fn_last_error());
  }
  // A text chunk's batch of `tokens` rows at `position` on the sequence's lane: the chunk's own, and
  // (GitHub #951) the next chunk's whose graph is readied ahead.
  const auto prompt_batch = [&](int32_t position, int32_t tokens) {
    Batch batch;
    batch.lanes = 1;
    batch.tokens = tokens;
    batch.slots = static_cast<const int32_t *>(fn.slots->p);
    batch.positions = static_cast<const int32_t *>(fn.positions->p);
    batch.max_visible = position + tokens;
    // GitHub #880: the trunk's dense matrices on FP8 activations under the load's option; the MTP
    // head's entries (below) keep BF16.
    batch.fp8_activations = fn.prompt_fp8 || fn.prompt_int8;
    // GitHub #943: and the hyper-connection mixes' products in the load's format.
    batch.hc_eight_bit = fn.prompt_hc;
    // GitHub #960: those products on their producers' codes, under the load's switch.
    batch.producer_codes = fn.producer_codes;
    // GitHub #931: the indexer scores the chunk's blocks on the tensor cores unless the switch says
    // `0`; the MTP head's entries (below) append their keys and score nothing.
    batch.indexer_mma = fn.prompt_indexer_mma;
    // GitHub #949: a listed attention call attends its rows in the load's groups.
    batch.prompt_union_rows = fn.prompt_union_rows;
    // GitHub #933: the GDN layers' prefill on the load's route, the lane's state in place, its
    // prepare's products on the tensor cores where the card runs them at full rate.
    batch.gdn_prefill_ours = model->gdn_prefill_ours;
    batch.gdn_prefill_tensor_cores = fn.prompt_gdn_tensor_cores;
    batch.prompt_slot = seq->slot;
    return batch;
  };
  // GitHub #951: a text chunk of `tokens` rows at `position` as a graph's Key (prefill_graph.h): what
  // its forward's capture reads on the host. The scratch arena as it stands at the forward.
  const auto chunk_key = [&](int32_t position, int32_t tokens, bool late, uint64_t calls) {
    PrefillGraphs::Key key;
    key.slot = seq->slot;
    key.position = position;
    key.tokens = tokens;
    key.dense = position + tokens <= g.dense_threshold();
    key.late = late;
    key.carve = fn.prefill_chunk_tokens;
    key.pool = pool;
    key.scratch = model->scratch->base();
    key.scratch_capacity = model->scratch->capacity();
    key.scratch_used = model->scratch->used();
    key.taps = ignis_fn_taps_generation();
    key.calls = calls;
    return key;
  };
  // GitHub #878: a chunk with no media and no rope delta may run its forward as one graph
  // (prefill_graph.h).
  const bool span_graphable = fn.prefill_graphs.on() && options->media == nullptr && !multimodal && !shifted;
  // GitHub #814: on a DFlash2 load, the first position of the span its drafter's window keeps -- the
  // span's last window_tokens positions, none below the drafter floor (dflash2.h); none without one.
  const uint64_t tap_from = fn.dflash2 == nullptr
                                ? std::numeric_limits<uint64_t>::max()
                                : dflash2::tap_from(start_position, num_tokens, options->drafter_floor,
                                                    fn.dflash2->geometry.window_tokens);
  // GitHub #974: whether the sequence's next span, from `next_at` (named by the caller, else as wide as
  // this `chunk`), keeps nothing for the drafter, so its exec may be readied. Its own floor is the
  // next job's to say and never below this one's (the scheduler's images only lie further on), so a
  // span that ends at or below this floor is untapped; one past it is left to its own call.
  const auto next_untapped = [&](int32_t next_at, int32_t chunk) {
    const uint64_t tokens = options->next_span_tokens != 0 ? options->next_span_tokens : static_cast<uint64_t>(chunk);
    return fn.dflash2 == nullptr || options->drafter_floor >= static_cast<uint64_t>(next_at) + tokens;
  };
  uint64_t offset = 0;
  while (offset < num_tokens) {
    const auto chunk = static_cast<int32_t>(std::min<uint64_t>(fn.prefill_chunk_tokens, num_tokens - offset));
    const bool last = offset + static_cast<uint64_t>(chunk) == num_tokens;
    const auto position = static_cast<int32_t>(seq->position);
    // GitHub #974: a chunk whose rows the drafter's window keeps is tapped, and runs eagerly: its taps
    // are no part of a graph's Key. One wholly below them is the chunk of a load without the drafter.
    // GitHub #1020: so does the chunk an attention readout reads, whose copies are the host's.
    const bool readout_chunk = last && reads_attention;
    const bool graphable = span_graphable && !readout_chunk &&
                           tap_from >= static_cast<uint64_t>(position) + static_cast<uint64_t>(chunk);
    std::string error;
    int32_t successor = -1;
    // GitHub #1006: where the draw's scores are kept, on a held request's last span; none elsewhere.
    ignis_kept_scores kept;
    std::vector<std::uint16_t> host_logits;
    bool ok = [&] {
      auto scope = model->scratch->scope();
      fn.gpu_clock.begin(stream);
      // GitHub #837: a deferred span's first chunk takes its rows in its forward (late_rows).
      const bool late = source != nullptr && offset == 0;
      if (!check_cuda(cudaMemcpyAsync(fn.token_ids->p, token_ids + offset, chunk * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, stream),
                      "staging the chunk's ids", &error) ||
          (!late && !check_cuda(cudaMemcpyAsync(fn.ngram_rows->p, span_rows + offset * row_bytes, chunk * row_bytes,
                                                cudaMemcpyHostToDevice, stream),
                                "staging the chunk's n-gram rows", &error)) ||
          !check_cuda(cudaMemcpyAsync(fn.slots->p, &seq->slot, sizeof(int32_t), cudaMemcpyHostToDevice, stream),
                      "staging the slot", &error) ||
          !check_cuda(cudaMemcpyAsync(fn.positions->p, &position, sizeof(int32_t), cudaMemcpyHostToDevice, stream),
                      "staging the position", &error)) {
        return false;
      }
      Batch batch = prompt_batch(position, chunk);
      if (readout_chunk) batch.readout = &attention;
      // GitHub #557: the chunk's slice of the span's three axes (axis-major [3][chunk]), or the
      // sequence's rope delta; and its media columns, a run per pool page they sit in (the 27B's
      // run_program_chunk, step.cu). GitHub #558 (ADR 0087): the axes and the media rows are
      // carved from the decode graph scratch, free while a chunk runs (prefill_vision_inputs_bytes).
      ninfer::DeviceArena &inputs = *model->decode_graph_scratch;
      if (fn.vision() && inputs.used() != 0) {
        error = "the decode graph scratch, which holds a vision chunk's inputs, is in use";
        return false;
      }
      auto inputs_scope = inputs.scope();
      if (multimodal) {
        auto *axes = static_cast<int32_t *>(inputs.alloc_bytes(3 * static_cast<std::size_t>(chunk) * sizeof(int32_t)).data);
        for (uint64_t axis = 0; axis < 3; ++axis) {
          if (!check_cuda(cudaMemcpyAsync(axes + axis * static_cast<uint64_t>(chunk),
                                          options->mrope_positions + axis * num_tokens + offset,
                                          chunk * sizeof(int32_t), cudaMemcpyHostToDevice, stream),
                          "staging the chunk's three axes", &error)) {
            return false;
          }
        }
        batch.rope_positions = axes;
      } else if (shifted) {
        if (!check_cuda(cudaMemcpyAsync(fn.rope_deltas, &seq->rope_delta, sizeof(int32_t), cudaMemcpyHostToDevice,
                                        stream),
                        "staging the rope delta", &error)) {
          return false;
        }
        batch.rope_deltas = fn.rope_deltas;
      }
      // GitHub #564: and the MTP head's -- its entry r takes token r + 1, so the columns of the
      // span's placeholders at offset + 1 .. offset + chunk over the rows before theirs, and on the
      // span's last chunk the media's next column at its last row when the span ends inside its
      // image (head_continues_media); staged after the trunk's rows, both before the forward.
      std::vector<MediaRun> media;
      std::vector<MediaRun> head_media;
      std::vector<int32_t> media_rows;
      std::vector<int32_t> head_rows;
      if (options->media != nullptr) {
        const int32_t *scatter = options->media_scatter_indices;
        const int32_t *scatter_end = scatter + options->media_column_count;
        const auto from = [&](uint64_t index) {
          return std::lower_bound(scatter, scatter_end, static_cast<int32_t>(index));
        };
        const auto column_of = [&](const int32_t *at) {
          return static_cast<int32_t>(options->media_first_column) + static_cast<int32_t>(at - scatter);
        };
        const int32_t *first = from(offset);
        const int32_t *past = from(offset + static_cast<uint64_t>(chunk));
        for (const int32_t *at = first; at < past; ++at) media_rows.push_back(*at - static_cast<int32_t>(offset));
        const int32_t *head_first = from(offset + 1);
        if (fn.mtp != nullptr) {
          const int32_t *head_past = from(offset + static_cast<uint64_t>(chunk) + 1);
          for (const int32_t *at = head_first; at < head_past; ++at) {
            head_rows.push_back(*at - static_cast<int32_t>(offset) - 1);
          }
          if (last && head_continues_media(*options, token_ids, num_tokens, next_prompt_token)) {
            head_rows.push_back(chunk - 1);
          }
        }
        auto *rows = static_cast<int32_t *>(inputs.alloc_bytes(media_row_count(fn) * sizeof(int32_t)).data);
        int32_t *head_at = rows + fn.prefill_chunk_tokens;
        if ((!media_rows.empty() &&
             !check_cuda(cudaMemcpyAsync(rows, media_rows.data(), media_rows.size() * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream),
                         "staging the chunk's media rows", &error)) ||
            (!head_rows.empty() &&
             !check_cuda(cudaMemcpyAsync(head_at, head_rows.data(), head_rows.size() * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream),
                         "staging the MTP head's media rows", &error))) {
          return false;
        }
        media = media_runs(model->vision_pool, g, *options->media, column_of(first),
                           static_cast<int32_t>(media_rows.size()), rows);
        head_media = media_runs(model->vision_pool, g, *options->media, column_of(head_first),
                                static_cast<int32_t>(head_rows.size()), head_at);
      }
      // GitHub #814: on a DFlash2 load, the chunk's rows from tap_from are tapped, then appended.
      FeatureTaps taps;
      void *tapped = nullptr;
      int32_t tap_first = chunk;
      if (fn.dflash2 != nullptr) {
        tap_first = tap_from <= static_cast<uint64_t>(position)
                        ? 0
                        : static_cast<int32_t>(std::min<uint64_t>(tap_from - static_cast<uint64_t>(position), chunk));
        if (tap_first < chunk) {
          tapped = model->scratch
                       ->alloc_bytes(static_cast<std::size_t>(chunk - tap_first) * fn.dflash2->tap_width() *
                                     sizeof(std::uint16_t))
                       .data;
          taps = fn.dflash2->sink(tapped, tap_first);
          batch.taps = &taps;
        }
      }
      // GitHub #951: a graphable chunk runs as a graph when a kept exec has its shape: the one readied
      // for it while the card ran the chunk before it, or one its capture updates in place (a chunk
      // of the same attention whose rows fill as many of the hyper-connection products' row blocks,
      // which the forward's launches follow); any other runs eagerly. Its late rows are filled after
      // the launch, the graph waiting for them at the n-gram layer, so the host's gather overlaps the
      // launches before it as an eager chunk's does (#837).
      const PrefillGraphs::Key key =
          graphable ? chunk_key(position, chunk, late, fn.program_calls) : PrefillGraphs::Key{};
      // GitHub #951: whether this chunk readies the next one's exec (below: its span's last chunk, a span
      // that draws nothing, the next span named or this chunk of the load's widest width), for which
      // the room is made before its launch, the card idle.
      const bool readies_next =
          graphable && last && !draws && next_untapped(position + chunk, chunk) &&
          (options->next_span_tokens != 0 ||
           chunk == static_cast<int32_t>(std::max(fn.prefill_chunk_tokens, fn.solo_tokens)));
      // GitHub #934: a chunk of the load's widest width, its solo width under the solo read's loan, is
      // instantiated at its call where no kept exec has its shape, as every graphed chunk was before.
      const bool widest = chunk == static_cast<int32_t>(std::max(fn.prefill_chunk_tokens, fn.solo_tokens));
      const bool graphed = graphable && fn.prefill_graphs.on() &&
                           (widest || fn.prefill_graphs.readied(key) ||
                            fn.prefill_graphs.keeps(hc_prompt8::kMaxRows, chunk, key.dense));
      if (late) {
        fn.late_rows = FlashNextModel::LateRows{source, late_host, num_tokens * row_bytes, chunk * row_bytes};
        fn.late_rows.after_launch = graphed;
      }
      const auto eager = [&](std::string *why) {
        return forward(fn, views.ctx, batch, IGNIS_RESIDENCY_PREFILL, *model->scratch, stream, why, &media);
      };
      std::string graph_error;
      // GitHub #951: the fill the graph's gate runs if its node comes to it first (LateRowsGate),
      // armed before the launch. The rows are filled after the launch, while the card runs the
      // launches before the n-gram layer; but the first launch of an exec never uploaded takes tens
      // of ms while the card starts on it, so its gate would wait: its rows are filled first (an
      // exec readied ahead is uploaded there). A fill that fails is kept (fill_error): the graph runs
      // on and the chunk fails after it.
      if (graphed && late) fn.late_gate.arm([&fn] { (void)fill_late_rows(fn); });
      // An exec readied ahead holds the gate its forward put there when it was captured.
      bool readied = false;
      const auto before_fresh_launch = [&] {
        if (late) fn.late_gate.settle();
      };
      const int32_t graph_ran =
          graphed ? fn.prefill_graphs.run(stream, fn.residency, key, widest, readies_next, eager, before_fresh_launch,
                                          &readied, &graph_error)
                  : PrefillGraphs::kNoExec;
      const bool ran_graph = graph_ran == 0;
      if (ran_graph && late) {
        fn.late_gate.settle();
        const std::string late_error =
            fn.late_rows.gated || readied ? fn.late_rows.fill_error : std::string("its graph never asked for them");
        fn.late_rows = FlashNextModel::LateRows{};
        if (!late_error.empty()) {
          error = "layer " + std::to_string(g.ngram_layer) + " n-gram rows: " + late_error;
          return false;
        }
      }
      // A chunk that did not run as a graph takes its rows in line; before its launches, the card idle,
      // the room the next chunk's readiness needs (GitHub #951).
      fn.late_gate.arm(nullptr);
      fn.late_rows.after_launch = fn.late_rows.gated = false;
      if (!ran_graph && graphable) fn.prefill_graphs.before_eager(readies_next);
      const int32_t forwarded = ran_graph ? 0 : eager(&error);
      const bool asked = fn.late_rows.source == nullptr;
      fn.late_rows = FlashNextModel::LateRows{};
      if (forwarded != 0) return false;
      // A graph that failed where its chunk then ran eagerly was the graph's: the load's later chunks
      // run eagerly. A chunk whose shape no kept exec had is no failure.
      if (graph_ran == -1) fn.prefill_graphs.fail(graph_error);
      if (!ran_graph) fn.prefill_graphs.ran_eagerly();
      if (!asked) {
        error = "the forward never asked for the deferred n-gram rows";
        return false;
      }
      std::vector<int32_t> dflash2_scalars;
      if (tapped != nullptr && dflash2::append_chunk(*model, pool, tapped, chunk - tap_first, position + tap_first,
                                                     seq->slot, dflash2_scalars, *model->scratch, stream,
                                                     &error) != 0) {
        return false;
      }
      // Test-only residual-stack tap (kernel/include/ignis_fn_residual_tap.h): one flag load when
      // disarmed.
      if (ignis_fn_residual_tap_record(position, chunk, g.residual_width(), fn.residual->p, stream) != 0) {
        error = ignis_fn_residual_tap_last_error();
        return false;
      }
      const auto residual_row = [&](int32_t row) {
        return static_cast<const unsigned char *>(fn.residual->p) +
               static_cast<std::size_t>(row) * g.residual_width() * sizeof(__nv_bfloat16);
      };
      // The measurement readout: the head over every row, a block at a time.
      if (span_ok && span_logits != nullptr) {
        auto block_scope = model->scratch->scope();
        void *block = model->scratch->alloc_bytes(kSpanLogitRows * vocab * sizeof(std::uint16_t)).data;
        for (int32_t row = 0; row < chunk; row += kSpanLogitRows) {
          const int32_t n = std::min(kSpanLogitRows, chunk - row);
          if (fn_head(g, fn.weights->final_mixer, fn.weights->head, residual_row(row), n, block, *model->scratch,
                      stream) != 0) {
            error = std::string("the span head: ") + fn_last_error();
            return false;
          }
          if (!check_cuda(cudaMemcpyAsync(span_logits + (offset + static_cast<uint64_t>(row)) * vocab, block,
                                          static_cast<std::size_t>(n) * vocab * sizeof(std::uint16_t),
                                          cudaMemcpyDeviceToHost, stream),
                          "copying the span's logits", &error)) {
            return false;
          }
        }
      }
      if (last && draws) {
        // The draw's row is computed in the span readout's own block (the 32-row block of the
        // chunk that holds its last row), so a span's row and the draw's are one computation, bit
        // for bit, whatever the linears' routes do with a row count; the head reads the weights
        // once either way.
        const int32_t block_first = (chunk - 1) / kSpanLogitRows * kSpanLogitRows;
        const int32_t block_rows = chunk - block_first;
        // Its own scope: the MTP head's entries below reuse the arena (the copies out of the block
        // are ordered before them on the stream).
        auto draw_scope = model->scratch->scope();
        auto *block = static_cast<unsigned char *>(
            model->scratch->alloc_bytes(static_cast<std::size_t>(kSpanLogitRows) * vocab * sizeof(std::uint16_t)).data);
        if (fn_head(g, fn.weights->final_mixer, fn.weights->head, residual_row(block_first), block_rows, block,
                    *model->scratch, stream) != 0) {
          error = std::string("the head: ") + fn_last_error();
          return false;
        }
        void *logits = block + static_cast<std::size_t>(block_rows - 1) * vocab * sizeof(std::uint16_t);
        const ninfer::Tensor logits_tensor(logits, ninfer::DType::BF16, {g.vocab, 1, 1, 1});
        if (step::sample_single(model, pool, seq, logits_tensor, *sampling, ninfer::ops::kSamplePurposePrefill,
                                position + chunk - 1, &successor, options->out_permitted_prob) != 0) {
          error = "the draw failed";  // sample_single named it on the step channel
          return false;
        }
        if (options->keeps_scores != 0 &&
            !keep_draw_scores(*model, fn, *seq, logits, position + chunk - 1, *sampling, &kept, &error)) {
          return false;
        }
        if (out_logits != nullptr) {
          host_logits.resize(vocab);
          if (!check_cuda(cudaMemcpyAsync(host_logits.data(), logits, vocab * sizeof(std::uint16_t),
                                          cudaMemcpyDeviceToHost, stream),
                          "copying the logits", &error)) {
            return false;
          }
        }
      }
      // Spec flash-next/07: the MTP head's entries for the chunk's positions, entry p from the
      // trunk's stack at p and token p + 1 -- the span's next id, at the span's last position the
      // prompt's next token (GitHub #520), or on the prompt's last span the token just drawn -- so
      // the head's frontier is the sequence's.
      if (fn.mtp != nullptr) {
        auto *next = static_cast<int32_t *>(fn.mtp_tokens->p);
        const int32_t *following = !last ? token_ids + offset + chunk
                                   : next_prompt_token >= 0 ? &next_prompt_token
                                                            : nullptr;
        const bool staged =
            (chunk == 1 || check_cuda(cudaMemcpyAsync(next, token_ids + offset + 1, (chunk - 1) * sizeof(int32_t),
                                                      cudaMemcpyHostToDevice, stream),
                                      "staging the head's tokens", &error)) &&
            (following == nullptr
                 ? check_cuda(cudaMemcpyAsync(next + chunk - 1, model->sampling_single_out->p, sizeof(int32_t),
                                              cudaMemcpyDeviceToDevice, stream),
                              "staging the drawn token", &error)
                 : check_cuda(cudaMemcpyAsync(next + chunk - 1, following, sizeof(int32_t),
                                              cudaMemcpyHostToDevice, stream),
                              "staging the next token", &error));
        if (!staged) return false;
        const Batch &trunk = batch;
        Batch batch;
        batch.lanes = 1;
        batch.tokens = chunk;
        batch.slots = static_cast<const int32_t *>(fn.slots->p);
        batch.positions = static_cast<const int32_t *>(fn.positions->p);
        batch.max_visible = position + chunk;
        // GitHub #557: the head rotates where the trunk did; GitHub #564: an entry whose token is
        // an image placeholder embeds the vision row the trunk took for it (ADR 0087).
        batch.rope_positions = trunk.rope_positions;
        batch.rope_deltas = trunk.rope_deltas;
        if (mtp_prompt_entries(fn, views.ctx, batch, next, *model->scratch, stream, &error,
                               head_media.empty() ? nullptr : &head_media) != 0) {
          return false;
        }
      }
      fn.gpu_clock.end(stream);
      return true;
    }();
    // GitHub #951: while the card runs this chunk, the next one's graph readied, when another chunk of
    // the prompt follows -- this span draws nothing -- and fits: the sequence's next span as the
    // caller names it (options->next_span_tokens: a solo read's next width, cut where its job is),
    // one chunk at the width its call carves the buffers at, its rows deferred as this span's were.
    // With none named, the next chunk of this width after a chunk of the load's widest, as the
    // server sends a long prompt's spans at a fixed width (a narrower chunk is a prompt's cut, or a
    // rung of a width that grows, whose next span is not its width). Its forward captured with the
    // buffers and the scratch arena as the next call's forward finds them -- carved at that call's
    // width (carve_buffers, no device work) where it crosses the solo read's loan, this chunk's
    // scopes closed -- and its late rows gated; the next call launches it only if its Key is this
    // one.
    const int32_t next_at = position + chunk;
    const bool widest_chunk = chunk == static_cast<int32_t>(std::max(fn.prefill_chunk_tokens, fn.solo_tokens));
    const uint32_t named = options->next_span_tokens;
    const uint32_t next_tokens = named != 0 ? named : widest_chunk ? static_cast<uint32_t>(chunk) : 0;
    // The width the next call carves the buffers at: the solo width over the loan for a span wider
    // than the chunk (program_prefill), else the chunk.
    const uint32_t next_carve =
        fn.solo_tokens == 0 ? fn.prefill_chunk_tokens : next_tokens > fn.narrow_tokens ? fn.solo_tokens : fn.narrow_tokens;
    const uint64_t next_end = static_cast<uint64_t>(next_at) + next_tokens;
    if (ok && last && !draws && graphable && next_untapped(next_at, chunk) && fn.prefill_graphs.on() &&
        next_tokens != 0 && next_tokens <= next_carve &&
        next_end <= fn.max_context_tokens && next_end <= ignis_seq_token_capacity(*seq)) {
      const uint32_t carved = fn.prefill_chunk_tokens;
      std::string carve_error;
      if (next_carve == carved || carve_buffers(*model, fn, next_carve, &carve_error) == 0) {
        const auto tokens = static_cast<int32_t>(next_tokens);
        const PrefillGraphs::Key next = chunk_key(next_at, tokens, source != nullptr, fn.program_calls + 1);
        const Batch batch = prompt_batch(next_at, tokens);
        if (next.late) {
          fn.late_rows = FlashNextModel::LateRows{source, late_host, next_tokens * row_bytes, next_tokens * row_bytes};
          fn.late_rows.after_launch = true;
        }
        fn.prefill_graphs.ready_ahead(stream, fn.residency, next, [&](std::string *why) {
          return forward(fn, views.ctx, batch, IGNIS_RESIDENCY_PREFILL, *model->scratch, stream, why, nullptr);
        });
        fn.late_rows = FlashNextModel::LateRows{};
      }
      // The buffers carved back where this call's are (the same addresses: the carve is a function of
      // the width). A carve that fails leaves nothing readied; one that cannot come back fails the span.
      if (next_carve != carved && carve_buffers(*model, fn, carved, &carve_error) != 0) {
        error = "carving the buffers back after the next chunk's graph: " + carve_error;
        ok = false;
      }
    }
    const bool synced = ok && check_cuda(cudaStreamSynchronize(stream), "the chunk's synchronize", &error);
    fn.gpu_clock.add();
    if (!synced) {
      // A chunk that stops inside a layer may leave residency's prefetch forked.
      (void)ignis_residency_join(fn.residency, stream);
      (void)cudaStreamSynchronize(stream);
      if (error != "the draw failed") {
        step::set_error("ignis_program_prefill: chunk at span offset " + std::to_string(offset) + " (" +
                        std::to_string(chunk) + " tokens) for sequence slot " + std::to_string(seq->slot) +
                        " failed: " + error + "; the sequence is not usable past it, release it");
      }
      return -1;
    }
    advance_frontiers(seq, static_cast<uint32_t>(chunk));
    // GitHub #814: the window holds the chunk's positions it keeps; the ones below the tap start no
    // later window reads (the 27B's rule, kernel/src/step.cu).
    if (fn.dflash2 != nullptr) seq->dflash2_position = seq->position;
    if (last) {
      // -1 on a span that does not draw (GitHub #519).
      seq->pending_token = successor;
      // GitHub #1006: and its scores kept for a repair, or none (a span that does not draw, a request
      // with no grammar).
      seq->kept = kept;
      // GitHub #1020: the attention readout's scores, from the staging its layers copied to.
      if (reads_attention) readout::finish(attention);
      if (out_logits != nullptr) {
        for (std::size_t v = 0; v < vocab; ++v) out_logits[v] = bf16_to_f32(host_logits[v]);
      }
    }
    offset += static_cast<uint64_t>(chunk);
  }
  // GitHub #315 (ADR 0048): the span's draw is the token the first round emits; a stop id drawn
  // with the reasoning block open becomes `</think>`. On an MTP load the head's entry at the span's
  // last position was made from the drawn token inside the chunk, before the host could see it: a
  // redirect leaves that one entry (and nothing the target computes) on the stop id. A span that
  // drew nothing has nothing to redirect (GitHub #519).
  if (!draws) {
    if (options->out_reasoning_redirected != nullptr) *options->out_reasoning_redirected = 0;
  } else if (step::redirect_span_draw(pool, seq, *sampling, stream, options->out_reasoning_redirected) != 0) {
    return -1;
  }
  // GitHub #557: a multimodal span's rope delta is the sequence's: every later round, and every
  // later text span, rotates at its position plus it.
  if (multimodal) seq->rope_delta = options->rope_delta;
  model->last_step_micros = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - began).count());
  model->last_step_kernel_count = static_cast<uint64_t>(g.layers);
  model->last_step_graph_launches = 0;
  return 0;
}

}  // namespace

int32_t take_solo_loan(ignis_model &model, cudaStream_t stream, std::string *error) {
  FlashNextModel &fn = *model.flash_next;
  if (fn.solo_tokens == 0) return 0;
  if (ignis_residency_take_solo(fn.residency, stream) != 0) {
    *error = std::string("the solo read's loan: ") + ignis_residency_last_error();
    return -1;
  }
  return carve_solo(model, fn, fn.solo_tokens, stream, error);
}

int32_t return_solo_loan(ignis_model &model, cudaStream_t stream, std::string *error) {
  FlashNextModel &fn = *model.flash_next;
  if (fn.solo_tokens == 0) return 0;
  if (carve_solo(model, fn, fn.narrow_tokens, stream, error) != 0) return -1;
  if (ignis_residency_lend_solo(fn.residency, stream) != 0) {
    *error = std::string("lending the solo read's loan to the expert cache again: ") + ignis_residency_last_error();
    return -1;
  }
  return 0;
}

int32_t program_prefill(ignis_model *model, ignis_seq_pool *pool, ignis_seq *seq, const int32_t *token_ids,
                        uint64_t num_tokens, uint64_t start_position, const ignis_sampling_params *sampling,
                        const ignis_prefill_options *options, float *out_logits,
                        const ignis_ngram_rows_source *source) {
  if (model == nullptr || model->flash_next == nullptr) {
    step::set_error("ignis_program_prefill: no Flash-Next program");
    return -1;
  }
  // GitHub #951: each program call counted, so a prompt chunk's graph readied ahead serves only the
  // call right after the one that readied it (prefill_graph.h's Key).
  model->flash_next->program_calls += 1;
  // GitHub #934 (ADR 0113): a span wider than the prefill chunk on a load with the solo read's loan
  // runs at the solo width, its buffers carved over the loan, which it takes from the expert cache's
  // LRU for the span alone; when the span ends, however it ends, they are carved back at the chunk
  // and the loan is lent to the cache again, before any lane is decode-ready. A failure to give it
  // back reaches the caller, after the span's own.
  const FlashNextModel &fn = *model->flash_next;
  const bool wide = fn.solo_tokens != 0 && num_tokens > fn.narrow_tokens;
  if (std::string why; wide && take_solo_loan(*model, model->stream, &why) != 0) {
    step::set_error("ignis_program_prefill: " + why);
    // A take that carved part of the way leaves the buffers at the chunk again.
    if (std::string back; return_solo_loan(*model, model->stream, &back) != 0) {
      step::set_error("ignis_program_prefill: " + why + "; giving the loan back: " + back);
    }
    return -1;
  }
  const int32_t ran =
      prefill_span(model, pool, seq, token_ids, num_tokens, start_position, sampling, options, out_logits, source);
  if (std::string why; wide && return_solo_loan(*model, model->stream, &why) != 0) {
    step::set_error(ran == 0 ? "ignis_program_prefill: " + why
                             : std::string(ignis_step_last_error()) + "; and giving the solo read's loan back: " + why);
    return -1;
  }
  return ran;
}

namespace {

// One round's device work after its staging: the forward of `width` lanes of one token, the head
// on every lane into the shared sampling logits, and the batched draw. What a captured graph
// holds, and what the eager path runs (with the permitted mask between the head and the draw).
// `record`: an eager round of a load under IGNIS_ROUTING_TRACE copies its routing to the recorder
// (GitHub #855); a capture never does.
int32_t run_round(ignis_model *model, FlashNextModel &fn, const Context &ctx, uint32_t width, bool constrained,
                  bool record, std::string *error) {
  const Geometry &g = fn.g;
  cudaStream_t stream = model->stream;
  ninfer::DeviceArena &scratch = *model->decode_graph_scratch;
  auto scope = scratch.scope();
  Batch batch;
  batch.lanes = static_cast<int32_t>(width);
  batch.tokens = 1;
  batch.slots = static_cast<const int32_t *>(fn.slots->p);
  batch.positions = static_cast<const int32_t *>(fn.positions->p);
  batch.max_visible = decode_max_visible(fn);
  // GitHub #557: a vision load's lanes rotate at their positions plus their rope deltas (0 for a
  // lane that never saw an image), staged with the positions.
  batch.rope_deltas = fn.rope_deltas;
  batch.record_routing = record && fn.routing_trace != nullptr;
  // GitHub #814: on a DFlash2 load each lane's position joins its window, as a verify round's committed
  // columns do (dflash2.h): a one-token round leaves no hole in it.
  FeatureTaps taps;
  if (fn.dflash2 != nullptr) {
    taps = fn.dflash2->sink(fn.dflash2->features->p, 0);
    batch.taps = &taps;
  }
  if (forward(fn, ctx, batch, IGNIS_RESIDENCY_DECODE, scratch, stream, error) != 0) {
    return -1;
  }
  if (fn.dflash2 != nullptr &&
      dflash2::append_lanes(*model, *fn.dflash2, ctx.pool, width, batch.positions, batch.slots, error) != 0) {
    return -1;
  }
  if (fn_head(g, fn.weights->final_mixer, fn.weights->head, fn.residual->p, batch.lanes,
              model->sampling_decode_logits->p, scratch, stream) != 0) {
    *error = std::string("the head: ") + fn_last_error();
    return -1;
  }
  if (constrained &&
      ignis_permit_mask(model->sampling_decode_logits->p, g.vocab, width,
                        static_cast<const int32_t *>(model->sampling_decode_permitted->p),
                        static_cast<const int32_t *>(model->sampling_decode_permitted_counts->p),
                        IGNIS_MAX_PERMITTED_TOKENS, stream) != 0) {
    *error = "the permitted-set mask launch failed";
    return -1;
  }
  const auto lanes = static_cast<int32_t>(width);
  const ninfer::Tensor logits_tensor(model->sampling_decode_logits->p, ninfer::DType::BF16, {g.vocab, lanes, 1, 1});
  ninfer::Tensor out_tensor(model->sampling_decode_out->p, ninfer::DType::I32, {lanes, 1, 1, 1});
  const ninfer::Tensor positions_tensor(model->sampling_decode_positions->p, ninfer::DType::I32, {lanes, 1, 1, 1});
  try {
    ninfer::DeviceArena::Scope workspace_scope = model->sampling_workspace->scope();
    ninfer::ops::sample(logits_tensor, out_tensor, g.vocab,
                        static_cast<const ninfer::ops::SamplingConfig *>(model->sampling_decode_configs->p),
                        positions_tensor, ninfer::ops::kSamplePurposeDecode, *model->sampling_workspace, stream);
  } catch (const std::exception &e) {
    *error = std::string("the draw: ") + e.what();
    return -1;
  }
  // Spec flash-next/07: on an MTP load every committed position gets its head entry, this round's
  // from its stack and the token it drew; it drafts nothing (the next verify round runs at
  // extent 0 and drafts).
  if (fn.mtp != nullptr &&
      mtp_entries(fn, ctx, batch, static_cast<const int32_t *>(model->sampling_decode_out->p), scratch, stream, error) !=
          0) {
    return -1;
  }
  // GitHub #820: a graph captured with the mapped hand-back hands its draws back last (ngram_gate.h).
  if (fn.ngram_gate.publish(static_cast<const int32_t *>(model->sampling_decode_out->p), width, stream) != 0) {
    *error = std::string("the mapped draw: ") + ngram_gate_error();
    return -1;
  }
  return 0;
}

}  // namespace

int32_t program_decode(ignis_model *model, ignis_seq_pool *pool, ignis_seq *const *sequences, uint64_t batch_size,
                       const ignis_sampling_params *sampling, int32_t *out_token_ids,
                       const ignis_decode_options *options, const ignis_ngram_rows_source *source) {
  const auto refuse = [](const std::string &why) {
    step::set_error("ignis_program_decode: " + why);
    return -1;
  };
  if (pool == nullptr || sequences == nullptr || sampling == nullptr || out_token_ids == nullptr || batch_size == 0) {
    return refuse("null argument or empty batch");
  }
  FlashNextModel &fn = *model->flash_next;
  // GitHub #951: a round between two prompt chunks drops the second's graph readied ahead.
  fn.program_calls += 1;
  const Geometry &g = fn.g;
  if (batch_size > fn.decode_lanes) {
    return refuse("a round of " + std::to_string(batch_size) + " lanes on a load of " +
                  std::to_string(fn.decode_lanes));
  }
  if (options == nullptr || options->size != sizeof(ignis_decode_options)) {
    return refuse("a Flash-Next round needs its options: the lanes' n-gram rows");
  }
  if ((options->ngram_rows == nullptr) == (source == nullptr)) {
    return refuse("a Flash-Next round needs the lanes' n-gram rows, or their source in place of them");
  }
  if (const std::string why = pool_refusal(fn, *pool); !why.empty()) return refuse(why);
  if (fn.captured_pool != nullptr && fn.captured_pool != pool) {
    return refuse("the round's pool is not the one its graphs were captured against");
  }
  // Spec flash-next/07: a speculative window is the verify round (speculative.cu).
  if (options->speculative_window != 0 || options->drafts != nullptr) {
    if (fn.verify == nullptr) return refuse("this Flash-Next load has no speculative decoding");
    return program_verify(model, pool, sequences, batch_size, sampling, out_token_ids, options, source);
  }

  const auto width = static_cast<uint32_t>(batch_size);
  const auto vocab = static_cast<int32_t>(g.vocab);
  std::vector<ninfer::ops::SamplingConfig> configs(batch_size);
  std::vector<int32_t> ids(batch_size), slots(batch_size), positions(batch_size), rope_deltas(batch_size);
  std::vector<int32_t> permitted(batch_size * IGNIS_MAX_PERMITTED_TOKENS, -1), permitted_counts(batch_size, 0);
  bool constrained = false;
  // GitHub #1004: each lane's permitted temperature, staged only when some lane reads its probability at
  // one other than 0 or 1.
  std::vector<float> permitted_temperatures(batch_size, 1.0F);
  bool tempered = false;
  for (uint64_t i = 0; i < batch_size; ++i) {
    ignis_seq *seq = sequences[i];
    const std::string at = " at index " + std::to_string(i);
    if (seq == nullptr || seq->pending_token < 0) return refuse("sequence is null or was not prefilled" + at);
    if (!ignis_seq_belongs_to(*pool, *seq)) return refuse("the sequence was not drawn from this pool" + at);
    if (const char *why = ignis_seq_restore_refusal(*seq)) return refuse(why + at);
    if (seq->position >= ignis_seq_token_capacity(*seq) || seq->position >= fn.max_context_tokens) {
      return refuse("sequence reached its KV capacity" + at);
    }
    if (seq->rope_delta != 0 && !fn.vision()) return refuse("a sequence with a rope delta on a load without vision" + at);
    rope_deltas[i] = seq->rope_delta;
    if (!step::sampling_size_ok(sampling[i])) return refuse("unrecognized ignis_sampling_params size" + at);
    if (!step::redirect_inputs_ok(sampling[i])) return refuse("stop_ids is null with a count" + at);
    const ignis_sampling_params &lane = sampling[i];
    if (!step::unconstrained(lane)) {
      if (lane.permitted_count > IGNIS_MAX_PERMITTED_TOKENS || lane.permitted_ids == nullptr) {
        return refuse("a permitted set of " + std::to_string(lane.permitted_count) + " ids" + at);
      }
      for (uint32_t k = 0; k < lane.permitted_count; ++k) {
        if (lane.permitted_ids[k] < 0 || lane.permitted_ids[k] >= vocab) {
          return refuse("permitted id " + std::to_string(lane.permitted_ids[k]) + at + " is outside the vocabulary");
        }
        permitted[i * IGNIS_MAX_PERMITTED_TOKENS + k] = lane.permitted_ids[k];
      }
      permitted_counts[i] = static_cast<int32_t>(lane.permitted_count);
      constrained = true;
      permitted_temperatures[i] = lane.permitted_temperature;
      tempered = tempered || step::tempered(lane);
    }
    configs[i] = step::to_sampling_config(lane, pool->token_counts_for(seq->slot));
    ids[i] = seq->pending_token;
    slots[i] = seq->slot;
    positions[i] = static_cast<int32_t>(seq->position);
  }
  if (constrained && options->out_logits != nullptr) {
    return refuse("out_logits cannot ride a round with a permitted set: its mask writes into the rows");
  }
  // GitHub #872 (test-only): a teacher-forced round, `forced_tokens` `[batch_size][1]`: each lane's
  // successor is its recorded token in place of its draw, so a walk of a held-out text reads every
  // position through the round. Greedy lanes only, which count nothing a forced token would undo,
  // and a load without a drafter, whose round makes no head entry or window from the draw.
  const int32_t *forced = options->forced_tokens;
  if (forced != nullptr) {
    if (fn.mtp != nullptr || fn.dflash2 != nullptr || fn.draft_vocab != nullptr) {
      return refuse("a teacher-forced round runs on a load without a drafter or a draft vocabulary");
    }
    if (constrained) return refuse("a teacher-forced round takes no permitted set");
    for (uint64_t i = 0; i < batch_size; ++i) {
      const std::string at = " at index " + std::to_string(i);
      if (sampling[i].greedy == 0 && sampling[i].temperature > 0.0F) {
        return refuse("a teacher-forced round is greedy; the lane samples" + at);
      }
      if (forced[i] < 0 || forced[i] >= vocab) {
        return refuse("forced token " + std::to_string(forced[i]) + at + " is outside the vocabulary");
      }
    }
  }

  const auto began = std::chrono::steady_clock::now();
  cudaStream_t stream = model->stream;
  const std::size_t row_bytes = static_cast<std::size_t>(g.ngram_heads) * g.ngram_row_bytes();
  const std::size_t config_bytes = batch_size * sizeof(ninfer::ops::SamplingConfig);
  const std::size_t lane_bytes = batch_size * sizeof(int32_t);
  const std::size_t permitted_bytes = permitted.size() * sizeof(int32_t);
  const std::size_t ngram_bytes = batch_size * row_bytes;
  // A constrained round runs eagerly: its mask sits between the head and the draw, as the 27B's. So
  // does every round of a load under IGNIS_ROUTING_TRACE (GitHub #855): its copies, and the host's
  // read of them after the round's synchronize, are the eager forward's.
  const bool use_graph = model->decode_graph_ready[width - 1] && !constrained && fn.routing_trace == nullptr;
  // GitHub #820: a graph captured with the n-gram gate takes its rows in the gate's mapped block, a
  // source's after its launch (ngram_gate.h); every other round stages them before it, a source's
  // asked for first.
  const bool gated = use_graph && fn.ngram_gate.gated();
  const bool rows_after_launch = gated && source != nullptr;
  // And one captured with the mapped hand-back returns its draws there, unless the round's logits are
  // copied out: that round waits for its stream as before.
  const bool published = use_graph && fn.ngram_gate.publishes() && options->out_logits == nullptr;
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
    // The previous round's graph is done with the block: its host saw its draws, or synchronized.
    ticket = fn.ngram_gate.begin();
    // A graph with no gate (the whole table in RAM) stages its rows below: the block takes none.
    if (gated && !rows_after_launch) {
      std::memcpy(fn.ngram_gate.rows(), host_rows, ngram_bytes);
      fn.ngram_gate.deliver(ticket);
    }
  }
  const void *src_configs = configs.data();
  const void *src_positions = positions.data();
  const void *src_ids = ids.data();
  const void *src_slots = slots.data();
  const void *src_ngram = host_rows;
  const void *src_permitted = permitted.data();
  const void *src_counts = permitted_counts.data();
  const void *src_rope_deltas = rope_deltas.data();
  // GitHub #306, step 7: the copies' sources gathered into page-locked memory first, so each
  // copy is queued without the driver's pageable staging pass (fusion.h's Staging). The buffer
  // is rewritten only after the previous round's synchronize. GitHub #836: a graph that takes its
  // inputs (round_inputs.h) has them written into the mapped block, at the same offsets, and the
  // round queues no copy; the previous round's graph took its own long before its hand-back.
  const bool mapped = use_graph && fn.graphs_take_inputs;
  if (mapped) {
    const RoundInputs at = round_inputs_layout(fn);
    unsigned char *base = fn.mapped_inputs.host();
    std::memcpy(base + at.configs, configs.data(), config_bytes);
    std::memcpy(base + at.positions, positions.data(), lane_bytes);
    std::memcpy(base + at.ids, ids.data(), lane_bytes);
    std::memcpy(base + at.slots, slots.data(), lane_bytes);
    if (!gated) std::memcpy(base + at.ngram, host_rows, ngram_bytes);
    if (fn.vision()) std::memcpy(base + at.rope_deltas, rope_deltas.data(), lane_bytes);
    std::atomic_thread_fence(std::memory_order_seq_cst);
  } else if (fn.round_inputs != nullptr && fused(Fusion::Staging)) {
    const RoundInputs at = round_inputs_layout(fn);
    auto *base = static_cast<unsigned char *>(fn.round_inputs->data());
    const auto put = [&](std::size_t offset, const void *src, std::size_t bytes) -> const void * {
      std::memcpy(base + offset, src, bytes);
      return base + offset;
    };
    src_configs = put(at.configs, configs.data(), config_bytes);
    src_positions = put(at.positions, positions.data(), lane_bytes);
    src_ids = put(at.ids, ids.data(), lane_bytes);
    src_slots = put(at.slots, slots.data(), lane_bytes);
    if (!gated) src_ngram = put(at.ngram, host_rows, ngram_bytes);
    if (constrained) {
      src_permitted = put(at.permitted, permitted.data(), permitted_bytes);
      src_counts = put(at.counts, permitted_counts.data(), lane_bytes);
    }
    if (fn.vision()) src_rope_deltas = put(at.rope_deltas, rope_deltas.data(), lane_bytes);
  }
  std::string error;
  fn.gpu_clock.begin(stream);
  const bool staged =
      mapped ||
      (check_cuda(cudaMemcpyAsync(model->sampling_decode_configs->p, src_configs, config_bytes, cudaMemcpyHostToDevice,
                                  stream),
                  "staging the sampling configs", &error) &&
      check_cuda(cudaMemcpyAsync(model->sampling_decode_positions->p, src_positions, lane_bytes,
                                 cudaMemcpyHostToDevice, stream),
                 "staging the sampling positions", &error) &&
      check_cuda(cudaMemcpyAsync(fn.token_ids->p, src_ids, lane_bytes, cudaMemcpyHostToDevice, stream),
                 "staging the ids", &error) &&
      check_cuda(cudaMemcpyAsync(fn.slots->p, src_slots, lane_bytes, cudaMemcpyHostToDevice, stream),
                 "staging the slots", &error) &&
      check_cuda(cudaMemcpyAsync(fn.positions->p, src_positions, lane_bytes, cudaMemcpyHostToDevice, stream),
                 "staging the positions", &error) &&
      (gated ||
       check_cuda(cudaMemcpyAsync(fn.ngram_rows->p, src_ngram, ngram_bytes, cudaMemcpyHostToDevice, stream),
                  "staging the n-gram rows", &error)) &&
      (!fn.vision() || check_cuda(cudaMemcpyAsync(fn.rope_deltas, src_rope_deltas, lane_bytes,
                                                  cudaMemcpyHostToDevice, stream),
                                  "staging the rope deltas", &error)) &&
      (!constrained ||
       (check_cuda(cudaMemcpyAsync(model->sampling_decode_permitted->p, src_permitted, permitted_bytes,
                                   cudaMemcpyHostToDevice, stream),
                   "staging the permitted sets", &error) &&
        check_cuda(cudaMemcpyAsync(model->sampling_decode_permitted_counts->p, src_counts, lane_bytes,
                                   cudaMemcpyHostToDevice, stream),
                   "staging the permitted counts", &error) &&
        // GitHub #1004: into the probabilities' row, which the probability kernel reads each lane's
        // temperature from before it writes there.
        (!tempered ||
         check_cuda(cudaMemcpyAsync(model->sampling_decode_permitted_probs->p, permitted_temperatures.data(),
                                    batch_size * sizeof(float), cudaMemcpyHostToDevice, stream),
                    "staging the permitted temperatures", &error)))));
  if (!staged) {
    // Copies queued before the failure may still read round_inputs, which the next round rewrites.
    (void)cudaStreamSynchronize(stream);
    return refuse(error);
  }

  // GitHub #1006: the round writes its lanes' rows into the decode logits' first `width` columns,
  // which a repair reads as the scores each lane's draw came from. Stamped on the host before the
  // work is enqueued (kept_scores.h), so a round that fails after writing them leaves no sequence
  // believing the scores it kept there are its own; the graph replays unchanged.
  const uint64_t kept_stamp = fn.kept_columns.write(0, width);
  bool ok = true;
  if (use_graph) {
    // The GPU clock's stamp of the inputs' end (GitHub #836); the prefetch copies of eager work
    // before this replay join first (ignis_residency.h).
    fn.gpu_clock.staged(stream, kRoundLaunch);
    ok = ignis_residency_join(fn.residency, stream) == 0 &&
         check_cuda(cudaGraphLaunch(model->decode_graph_exec[width - 1], stream), "cudaGraphLaunch", &error);
    fn.gpu_clock.launched();
    if (!ok && error.empty()) error = std::string("ignis_residency_join: ") + ignis_residency_last_error();
  } else {
    Views views = views_of(fn, pool);
    ok = run_round(model, fn, views.ctx, width, constrained, /*record=*/true, &error) == 0;
  }
  // GitHub #820: a host that will not block in a synchronize flushes the driver's queue once, so the
  // graph starts now rather than at the next submission; then the rows from the source while the
  // graph's first layers run, delivered, or the ticket aborted (the gate then zeroes the device's
  // rows, and the round fails below).
  if (ok && (rows_after_launch || published) && cudaStreamQuery(stream) == cudaErrorNotReady) (void)cudaGetLastError();
  fn.gpu_clock.flushed();
  if (rows_after_launch) {
    if (ok && source->fill(source->context, fn.ngram_gate.rows(), ngram_bytes) == 0) {
      fn.ngram_gate.deliver(ticket);
    } else {
      fn.ngram_gate.abort(ticket);
      if (ok) error = "the n-gram rows' source had none after the graph's launch";
      ok = false;
    }
  }
  if (ok && constrained && options->out_permitted_probs != nullptr) {
    ok = ignis_permit_probability(model->sampling_decode_logits->p, vocab, width,
                                  static_cast<const int32_t *>(model->sampling_decode_permitted->p),
                                  static_cast<const int32_t *>(model->sampling_decode_permitted_counts->p),
                                  IGNIS_MAX_PERMITTED_TOKENS, static_cast<const int32_t *>(model->sampling_decode_out->p),
                                  tempered ? static_cast<const float *>(model->sampling_decode_permitted_probs->p)
                                           : nullptr,
                                  static_cast<float *>(model->sampling_decode_permitted_probs->p), stream) == 0 &&
         check_cuda(cudaMemcpyAsync(options->out_permitted_probs, model->sampling_decode_permitted_probs->p,
                                    batch_size * sizeof(float), cudaMemcpyDeviceToHost, stream),
                    "copying the permitted probabilities", &error);
  }
  // The round's logits copy (GitHub #329 item 5): the draw only reads the rows.
  ok = ok && (options->out_logits == nullptr ||
              check_cuda(cudaMemcpyAsync(options->out_logits, model->sampling_decode_logits->p,
                                         batch_size * static_cast<std::size_t>(vocab) * sizeof(uint16_t),
                                         cudaMemcpyDeviceToHost, stream),
                         "copying the logits", &error));
  std::vector<int32_t> successors(batch_size, -1);
  if (published && ok) {
    fn.gpu_clock.end(stream);
    // The graph's last kernel wrote the draws, then the ticket: every node before it is done.
    ok = fn.ngram_gate.await_drawn(ticket, stream, &error) == 0;
    if (ok) std::copy(fn.ngram_gate.drawn_ids(), fn.ngram_gate.drawn_ids() + batch_size, successors.begin());
  } else {
    ok = ok &&
         check_cuda(cudaMemcpyAsync(successors.data(), model->sampling_decode_out->p, batch_size * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost, stream),
                    "copying the drawn ids", &error);
    fn.gpu_clock.end(stream);
    ok = ok && check_cuda(cudaStreamSynchronize(stream), "the round's synchronize", &error);
  }
  fn.gpu_clock.add();
  // The rows the gate let through were this round's, or the round fails.
  if (ok && gated) {
    error = fn.ngram_gate.refusal(ticket);
    ok = error.empty();
  }
  if (!ok) {
    (void)ignis_residency_join(fn.residency, stream);
    (void)cudaStreamSynchronize(stream);
    return refuse("the round failed: " + error + "; its lanes are not usable past it, release them");
  }
  // GitHub #855: the round's routing, its copies done (an eager round synchronized above).
  if (fn.routing_trace != nullptr && !fn.routing_trace->round(width, slots.data(), positions.data(), &error)) {
    return refuse("the routing trace (IGNIS_ROUTING_TRACE): " + error +
                  "; its lanes are not usable past it, release them");
  }
  if (!constrained && options->out_permitted_probs != nullptr) {
    std::fill(options->out_permitted_probs, options->out_permitted_probs + batch_size, 0.0F);
  }
  // GitHub #872: a forced lane's successor is its recorded token, cut as a draw is.
  if (forced != nullptr) std::copy(forced, forced + batch_size, successors.begin());
  // GitHub #315 (ADR 0048): each lane's draw, after the anchor this round fed -- a stop id drawn with
  // the lane's reasoning block open becomes `</think>`, and its counted occurrence moves with it. On
  // an MTP load the round's head entry was made from the drawn token, as the prefill's is.
  std::vector<IgnisRoundCut> cuts(batch_size);
  std::vector<std::pair<int32_t *, int32_t>> moves;
  for (uint64_t i = 0; i < batch_size; ++i) {
    cuts[i] = ignis_cut_and_redirect(&ids[i], 1, successors[i], sampling[i].stop_ids, sampling[i].stop_id_count,
                                     sampling[i].reasoning_close_id);
    if (cuts[i].redirected) step::redirect_penalty_move(configs[i], successors[i], cuts[i].next_pending, &moves);
  }
  if (!moves.empty()) {
    if (const cudaError_t err = step::adjust_penalty_counts(moves, stream); err != cudaSuccess) {
      return refuse(std::string("moving a redirected draw's penalty count failed: ") + cudaGetErrorString(err) +
                    "; its lanes are not usable past it, release them");
    }
  }
  if (options->out_reasoning_redirected != nullptr) {
    for (uint64_t i = 0; i < batch_size; ++i) options->out_reasoning_redirected[i] = cuts[i].redirected ? 1 : 0;
  }
  if (options->out_committed_counts != nullptr) {
    std::fill(options->out_committed_counts, options->out_committed_counts + batch_size, 1);
  }
  if (options->out_extents != nullptr) {
    std::fill(options->out_extents, options->out_extents + batch_size, 0U);
  }
  // The round is atomic: every lane commits its pending token and draws its next one together.
  for (uint64_t i = 0; i < batch_size; ++i) {
    out_token_ids[i] = sequences[i]->pending_token;
    sequences[i]->pending_token = cuts[i].next_pending;
    // GitHub #1006: where this draw's scores are kept -- the lane's column as the round left it (a
    // lane masked with a short set keeps the masked row) -- none for a draw the redirect replaced,
    // whose pending token is the close, or a forced lane's, whose is the text's.
    sequences[i]->kept = ignis_kept_scores{};
    if (!cuts[i].redirected && forced == nullptr) {
      sequences[i]->kept.column = static_cast<int32_t>(i);
      sequences[i]->kept.epoch = kept_stamp;
      sequences[i]->kept.position = positions[i];
      sequences[i]->kept.counted = configs[i].temperature > 0.0F;
    }
    advance_frontiers(sequences[i], 1);
    if (fn.dflash2 != nullptr) sequences[i]->dflash2_position = sequences[i]->position;
  }
  model->last_step_micros = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - began).count());
  model->last_step_kernel_count = static_cast<uint64_t>(g.layers);
  model->last_step_graph_launches = use_graph ? 1 : 0;
  return 0;
}

int32_t capture_decode_graphs(ignis_model *model, ignis_seq_pool *pool, uint32_t *out_ready_mask,
                              std::string *error) {
  FlashNextModel &fn = *model->flash_next;
  *out_ready_mask = 0;
  if (const std::string why = pool_refusal(fn, *pool); !why.empty()) {
    *error = "ignis_decode_graph_capture: " + why;
    return -1;
  }
  Views views = views_of(fn, pool);
  cudaStream_t stream = model->stream;
  // Eager work before a capture leaves residency's prefetch to join first.
  if (ignis_residency_join(fn.residency, stream) != 0 || cudaStreamSynchronize(stream) != cudaSuccess) {
    *error = std::string("ignis_decode_graph_capture: ignis_residency_join: ") + ignis_residency_last_error();
    return -1;
  }
  // GitHub #820: the n-gram gate and the mapped hand-backs (ngram_gate.h), their block sized for the
  // load's widest call (a verify round's columns too, capture_verify_graphs); a block that cannot be
  // made leaves the graphs without them, their rounds staging their rows and synchronizing as
  // before, never the capture failed.
  bool block = true;
  {
    std::string why;
    const std::size_t row_bytes = static_cast<std::size_t>(fn.g.ngram_heads) * fn.g.ngram_row_bytes();
    if (fn.ngram_gate.prepare(fn.decode_rows, row_bytes, &why) != 0) {
      block = false;
      *error = "ignis_decode_graph_capture: " + why;
    }
  }
  // The gate only where a round's rows may come from disk: with the whole table in RAM the host has
  // them before the round could start, and the graphs stage them as before the gate. The mapped
  // hand-back rides the block either way.
  const bool gate = block && !fn.ngram_gate.rows_in_ram();
  fn.ngram_gate.set_captured(gate, block);
  // GitHub #836: the graphs take their inputs from the mapped block (round_inputs.h); a block that
  // cannot be made, or an input the take cannot hold, leaves them staged before the launch as before.
  bool take = true;
  {
    std::string why;
    if (fn.mapped_inputs.prepare(round_inputs_layout(fn).total, &why) != 0) {
      take = false;
      *error = "ignis_decode_graph_capture: " + why;
    }
    InputCopies unused;
    for (uint32_t width = 1; take && width <= fn.decode_lanes; ++width) {
      take = decode_inputs(*model, fn, width, gate, &unused);
    }
  }
  fn.graphs_take_inputs = false;
  for (uint32_t width = 1; width <= fn.decode_lanes; ++width) {
    std::string failure;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    bool ok = check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture",
                         &failure);
    // GitHub #836: under the switch the graph opens with the GPU clock's head stamp; then it takes
    // the round's inputs.
    if (ok && !fn.gpu_clock.head(stream)) {
      ok = false;
      failure = "the GPU clock's head stamp";
      (void)cudaStreamEndCapture(stream, &graph);
    }
    if (ok && take) {
      InputCopies inputs;
      if (!decode_inputs(*model, fn, width, gate, &inputs) || fn.mapped_inputs.take(inputs, stream, &failure) != 0) {
        ok = false;
        if (failure.empty()) failure = "the round inputs' take";
        (void)cudaStreamEndCapture(stream, &graph);
      }
    }
    if (ok) {
      fn.ngram_gate.arm(gate, block);
      ok = run_round(model, fn, views.ctx, width, /*constrained=*/false, /*record=*/false, &failure) == 0;
      fn.ngram_gate.disarm();
      if (!ok) {
        // A round that stopped after a step with a lookahead left residency's prefetch forked:
        // it joins before the capture ends (ignis_residency.h rule (b)), or the end fails and
        // the fork outlives the capture.
        (void)ignis_residency_join(fn.residency, stream);
      }
      const cudaError_t end = cudaStreamEndCapture(stream, &graph);
      if (end != cudaSuccess && ok) {
        ok = check_cuda(end, "cudaStreamEndCapture", &failure);
      }
    }
    if (ok) {
      ok = check_cuda(cudaGraphInstantiate(&exec, graph, 0), "cudaGraphInstantiate", &failure);
    }
    if (graph != nullptr) cudaGraphDestroy(graph);
    if (model->decode_graph_exec[width - 1] != nullptr) {
      cudaGraphExecDestroy(model->decode_graph_exec[width - 1]);
      model->decode_graph_exec[width - 1] = nullptr;
    }
    model->decode_graph_ready[width - 1] = ok;
    if (ok) {
      model->decode_graph_exec[width - 1] = exec;
      *out_ready_mask |= 1U << (width - 1);
    } else {
      // A failed capture degrades this width to the eager round; it never refuses service.
      // A forward that stopped inside the capture after a lookahead step left residency's
      // prefetch fork on the dead capture: one join, outside any capture, clears it (dc4af5b)
      // before the next width begins its own.
      (void)cudaGetLastError();
      (void)ignis_residency_join(fn.residency, stream);
      (void)cudaGetLastError();
      *error = "ignis_decode_graph_capture: width " + std::to_string(width) + ": " + failure;
    }
  }
  fn.graphs_take_inputs = take;
  // Spec flash-next/07: the verify round's pass and commit graphs, after the rounds'.
  if (fn.verify != nullptr) {
    std::string failure;
    (void)capture_verify_graphs(model, pool, &failure);
    if (!failure.empty()) *error = "ignis_decode_graph_capture: " + failure;
  }
  fn.captured_pool = pool;
  return 0;
}

uint32_t verify_ready_mask(const ignis_model &model) {
  const FlashNextModel &fn = *model.flash_next;
  return fn.verify != nullptr ? fn.verify->ready_mask() : 0;
}

}  // namespace ignis::flash_next

void ignis::flash_next::FlashNextModelDeleter::operator()(FlashNextModel *model) const {
  delete model;
}

// GitHub #949: whether a Qwen4-35B-A3B load of `option` on the current device attends its listed prompt calls in
// pairs (declared in ignis_model.h), for the load's configuration line before the load runs.
extern "C" int32_t ignis_model_prefill_attention_pairs_here(uint32_t option) {
  int32_t union_switch = -1;
  try {
    union_switch = ignis::flash_next::prompt_union_switch();
  } catch (const std::invalid_argument &) {
    // the load refuses a value the switch does not know, by name
  }
  return ignis::flash_next::prompt_union_rows_for(option, union_switch, ignis::full_rate::f32_accumulate_here()) > 1 ? 1 : 0;
}

// GitHub #971: the route a Qwen4-35B-A3B load of `option` runs its dense prompt products on, on the
// current device (declared in ignis_model.h), from the resolvers the load reads.
extern "C" uint32_t ignis_model_prefill_dense_route_here(uint32_t option) {
  const int major = ignis::flash_next::compute_major_here();
  return ignis::flash_next::prompt_route_is_fp8(option, major)    ? IGNIS_PREFILL_DENSE_ACTIVATIONS_FP8
         : ignis::flash_next::prompt_route_is_int8(option, major) ? IGNIS_PREFILL_DENSE_ACTIVATIONS_INT8
                                                                   : IGNIS_PREFILL_DENSE_ACTIVATIONS_BF16;
}
