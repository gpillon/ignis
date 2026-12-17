// ignis kernel leaf -- the Flash-Next MTP head's step (spec flash-next/07 phase D, GitHub #307;
// OURS, ADR 0043): the checkpoint's own draft layer, run on the trunk's state.
//
// One step over a Batch of entries, entry r built from a 4-stream stack S_r and a token t_r and
// stored at the batch's position for row r (the KV index of the stack's own position: the entry
// built from (S_p, t[p+1]) sits at p, so the head's frontier is the trunk's):
//
//   e   = RMSNorm(embed_tokens(t), pre_fc_norm_embedding)                     [hidden]
//   n_s = RMSNorm_s(S[s], pre_fc_norm_hidden[s])            s = 0..streams-1   (grouped, conv. a)
//   X_s = bf16(fc_hidden(n_s) + fc_embedding(e))            the two BF16 linears summed in fp32
//   X  -> one Flash-Next decoder layer (QSA on the head's own attention section + MoE whose
//         experts are all resident) -> S'    [streams * hidden], the block's pre-mixer stack
//   logits = lm_head(hyper_connection_mixer(S'))            the trunk's head
//
// Every RMSNorm is x * rsqrt(mean(x^2) + eps) * (1 + w) in fp32, rounded once (the prototype's
// `rms`, tools/flash-next-mtp/mtp.py). A chained draft feeds S' back as the next step's stack
// (convention chain a). The layer is the trunk's layer sequence (flash_next_internal.h) with the
// experts' slot table fixed at load, so no residency step runs. GitHub #564: where t is an image
// placeholder of the prompt, embed_tokens(t) is the vision row the trunk took for it (combine).

#pragma once

#include "side_branch.h"
#include "bind.h"
#include "embed_head.h"
#include "flash_next_internal.h"
#include "mtp_length.h"

#include "ignis_moe.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ignis::flash_next::mtp {

// Where a step reads and writes, every buffer [rows] of the program's activations.
struct Buffers {
  void *residual = nullptr;      // BF16 [rows][streams * hidden]: the stacks in, S' out
  void *x = nullptr;             // BF16 [rows][hidden]
  void *y = nullptr;             // BF16 [rows][hidden]
  float *inj = nullptr;          // fp32 [rows][streams]
  // The MoE block's (ignis_moe.h).
  ignis_moe_workspace workspace{};
  uint32_t decode_rows = 0;      // the widest call the decode route takes (fn_moe_experts_decode)
  uint32_t expert_format = IGNIS_MOE_FORMAT_TRELLIS;  // the head's table's entries (fn_moe_experts; GitHub #846)
  int64_t *acc = nullptr;
  int32_t *router_ids = nullptr;
  float *router_weights = nullptr;
  float *router_logits = nullptr;
  void *shared_h = nullptr;
  float *shared_out = nullptr;
};

// The step's own scratch beside the layer's ops: the embedding's stacks, the normed inputs and
// the two projections.
std::size_t combine_scratch_bytes(const Geometry &g, int32_t rows);

// X = the head's input for `batch.rows()` entries: `tokens` DEVICE [rows], the stacks in
// `b.residual` (overwritten by X).
//
// GitHub #564 (ADR 0087; the reference has no MTP head, so the rule is ours): `media` (or null)
// the runs of vision columns over the entries whose token is an image placeholder -- each such
// entry's e embeds the column the trunk took for that placeholder in place of the placeholder
// id's row, as the trunk's embedding does (fn_embed_columns). Rows no run names embed their ids.
int32_t combine(const Geometry &g, const MtpWeights &w, const Linear &embed, const int32_t *tokens,
                const Batch &batch, const Buffers &b, ninfer::DeviceArena &scratch, cudaStream_t stream,
                const std::vector<MediaRun> *media = nullptr);

// The head's layer over X in `b.residual`, in place, on attention section `attention_ordinal`.
// `experts`: DEVICE [experts * 2] slots, every projection resident. Decode route up to the
// load's decode rows (b.decode_rows), the prefill route past them.
//
// GitHub #833: with `last` (DEVICE [batch.lanes], each lane's committed count after a verify round),
// every entry runs the attention sublayer, which writes the head's section at its position, and
// only each lane's last committed entry, row lane * batch.tokens + last[lane] - 1, runs the MoE
// sublayer, gathered first into the residual's row `lane`: S' is left in rows 0 .. lanes - 1. The
// other entries' S' is read by nothing, and every op past the attention is row for row the same at
// any width up to the decode rows, so a lane's S' has the bits it had among all the entries.
// GitHub #978: with `side`, a branch idle for the call, a chain step's attention runs as the decode half
// (qsa_decode.h) where the half admits it: the same bits, the indexer beside q, k and v.
int32_t layer(const Context &ctx, int32_t attention_ordinal, const MtpWeights &w, const ignis_moe_slot *experts,
              const Batch &batch, const Buffers &b, ninfer::DeviceArena &scratch, cudaStream_t stream,
              const int32_t *last = nullptr, const SideBranch *side = nullptr);

// GitHub #837: the part of `layer` that writes the head's section, for entries whose S' nothing
// reads (a prompt's): the attention mix, then the indexer's and the attention's state updates
// (fn_indexer_keys, fn_qsa_keys), the section left as `layer` leaves it. No selection, attention,
// inject or MoE sublayer; `b.residual` keeps X.
int32_t keys(const Context &ctx, int32_t attention_ordinal, const MtpWeights &w, const Batch &batch, const Buffers &b,
             ninfer::DeviceArena &scratch, cudaStream_t stream);

// The argmax of each of `rows` BF16 logits rows into `out` DEVICE [rows] (the lowest id among
// equal maxima: the draft a greedy proposal names).
int32_t argmax(const Geometry &g, const void *logits, int32_t rows, int32_t *out, cudaStream_t stream);

// After an alignment over `columns` columns per lane: each lane's first draft -- the pick at its
// last committed column, commit[l] - 1 -- into drafts[l][0] and chain_tokens[l], and that column's
// S' (`residual`'s row) into chain_stack[l]. `width` is the drafts' row stride (the window).
// GitHub #833: with `commit` null, the picks and S' are already each lane's own, row l (layer's
// `last`).
// GitHub #833: with `pick_chances` (FP32 [rows], the head's chance for each pick) and `chances`
// (FP32 [lanes][width]), the first draft's chance into chances[l][0]; both null states none.
int32_t first_drafts(const Geometry &g, const int32_t *picks, const void *residual, const int32_t *commit,
                     int32_t lanes, int32_t columns, int32_t width, int32_t *drafts, int32_t *chain_tokens,
                     void *chain_stack, cudaStream_t stream, const float *pick_chances = nullptr,
                     float *chances = nullptr);

// drafts[l][step] = chain_tokens[l] for every lane; GitHub #833: with `chain_chances` (FP32
// [lanes]) and `chances`, chances[l][step] = chain_chances[l] too; with `go` (I32 [lanes],
// chain_decide's), only for the lanes whose chain went on.
int32_t append_drafts(const int32_t *chain_tokens, int32_t lanes, int32_t width, int32_t step, int32_t *drafts,
                      cudaStream_t stream, const float *chain_chances = nullptr, float *chances = nullptr,
                      const int32_t *go = nullptr);

// GitHub #833: how a verify round's commit stops the head's chain (ignis_model.h's mtp_chain_*): the
// costs' rule, or a threshold rule on the drafts' joint chance (a measurement's arm); all 0 drafts the
// whole window. GitHub #986: the costs price a round by its rows (mtp_length.h), within `rows` rows
// (0: the width's window).
struct MtpChain {
  float column_cost = 0.0F;
  float step_cost = 0.0F;
  float threshold = 0.0F;
  float wide_cost = 0.0F;
  float wide_row_cost = 0.0F;
  int32_t rows = 0;
  bool stops() const { return column_cost > 0.0F || step_cost > 0.0F || threshold > 0.0F; }
  IGNIS_MTP_LENGTH_HD mtp_length::Price price() const { return {column_cost, wide_cost, wide_row_cost, step_cost}; }
};

// GitHub #833: after `drafted` drafts (1 <= drafted < width), whether the lanes draft one more, by
// `rule` on their chances so far (`chances` FP32 [lanes][width]): go[l] (I32 [lanes]) is its previous
// value (1 at drafted 1) and the rule's answer. GitHub #986: under the costs the round's lanes go on
// together while a longer window, each lane's later drafts taken as often as its last, would commit
// more tokens a unit of round time (mtp_length.h's price, the chain's steps counted) than the best
// window they hold, within the rule's rows; the threshold arm decides a lane at a time. A lane that
// stops has drafts[l][drafted..width) set to -1 and their chances to 0, so it hands on the drafts it
// made. With `handle` set (`conditional`), a commit graph's conditional is set to whether any lane
// goes on, which runs the next chain step or skips it; eagerly the step runs and a stopped lane's
// draft is not appended (append_drafts' `go`), so both hand on the same drafts. Graph-safe.
int32_t chain_decide(const MtpChain &rule, const float *chances, int32_t lanes, int32_t width, int32_t drafted,
                     int32_t *go, int32_t *drafts, float *chances_out, cudaGraphConditionalHandle handle,
                     bool conditional, cudaStream_t stream);

}  // namespace ignis::flash_next::mtp
