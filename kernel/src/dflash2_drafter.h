// ignis kernel leaf - P5-05 (GitHub #155): the DFlash2 drafter's program
// glue, shared by the prefill chunk (kernel/src/step.cu), the verify round's
// traversal (kernel/src/decode_graph.cu) and its commit (step.cu). Ours, not
// vendored (ADR 0010): every numerical step is a vendored op, and the op
// sequences are the reference's `dflash2_append_context_impl` and
// `dflash2_propose_batch_impl` (targets/qwen3_6/impl/runtime/dflash2_impl.h
// at the pinned commit). Leaf-internal, never across the C ABI.
//
// Each function only enqueues work on the model's stream and throws
// `std::exception` on a kernel or argument error; the caller owns the
// synchronization and the error channel.

#pragma once

#include "ignis_nvfp4_a16_mma.h"
#include "ignis_seq_internal.h"
#include "model_internal.h"

#include "ninfer/ops/kv_cache_append_prefix.h"

#include "core/arena.h"
#include "core/tensor.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

// GitHub #812: every size and constant below is the drafter's geometry's
// (`Dflash2Weights::geometry`, kernel/include/ignis_dflash2.h): Qwen3.8-27B's,
// or Qwen4-35B-A3B's, whose block is causal, in one build.
//
// The drafter's context append over `[width, batch]` columns of feature taps
// (P5-03, GitHub #152, generalized to a batch here): `features` is BF16
// `[taps x hidden, width * batch]`, lane-major, the target's tapped layers'
// vectors concatenated per column; `positions` is device I32 `[width, batch]`
// (each column's absolute position); `counts` and `lanes` are device I32
// `[batch]` -- how many leading columns of each lane are appended, and the
// pool slot whose window lane receives them. The features are projected and
// normalized once, then every drafter layer's keys (normalized and roped at
// their absolute positions) and values land in ring slot `p mod window` of
// the lane. A lane with count 0 writes nothing. Allocations come from `arena`,
// under the caller's scope. GitHub #521: `call` names the projections' route
// widths, `IgnisA16Call::PrefillTaps` from a prefill chunk's taps,
// `IgnisA16Call::General` from the verify round and a carried anchor.
void ignis_dflash2_append_context(ignis_model *model, ignis_seq_pool *pool,
                                  ninfer::DeviceArena &arena, const ninfer::Tensor &features,
                                  const ninfer::Tensor &positions, const ninfer::Tensor &counts,
                                  const ninfer::Tensor &lanes,
                                  ninfer::ops::KVCacheAppendPrefixExecutionEnvelope envelope,
                                  IgnisA16Call call);

// The drafter's forward for a verify round at shape `verify` (GitHub #686:
// the round's), its lanes laid out as `layout` (GitHub #713,
// kernel/src/round_layout.h): each lane's
// anchor and `k` mask tokens at positions `base + j`, five layers of two-tap
// dynamic conv and sliding-window attention over the lane's window, the
// target's output head over the `k` draft columns, the per-column top-k and
// the selector lattice walk -- writing the round's drafts straight into
// `verify.drafts` (`[k, width]`). GitHub #576: on a load under the
// sampled draft, each sampling lane's drafts are drawn from the drafter's
// distribution over the same lattice instead (`ignis_sampled_draft_draw`),
// which it keeps in `draft_candidates`/`draft_q` for the accept. Reads the
// round's staged anchors, base positions, valid columns, sampling configs and
// pool slots; writes nothing but the drafts, that distribution and its own
// scratch, so a lane's window is read, never written.
// Every address is model- or pool-owned and the attention envelope is the
// load's whole context, so the same call runs eagerly and records into a
// verify graph. GitHub #713: the ops that see only columns run once over the
// round's columns, those that see a lane's block (the masked block, the
// dynamic convs, the window attention, the draft columns' copy and the
// selector, its walk and its draw) once a group on its slice, a mixed round's
// base group on the branch beside its extended group (`ignis_each_group`),
// each lane's drafts at its draft base.
//
// GitHub #267: with a `readout`, the forward also copies what its selector
// read -- the candidates, their unary logits, the transition scores and,
// when asked, the proposal head's logits -- into those host buffers, on the
// model's stream (the caller synchronizes). Test-only: only
// `ignis_dflash2_readout` (kernel/include/ignis_dflash2_readout.h) passes
// one, eagerly, at a uniform round; the verify round and its graphs pass none,
// so what they run and record is unchanged. A null member skips that copy. GitHub #577: under
// the sampled draft the readout draws as the round does, and `q` receives the
// distribution each sampling lane's draft was drawn from.
//
// GitHub #577 (test-only): with `verify.forced_tokens` set (a
// teacher-forced round, eagerly), the draw drafts along the recording.
struct Dflash2ProposalReadout {
  std::int32_t *candidate_ids = nullptr; // I32 [width][k][top_k]
  float *candidate_logits     = nullptr; // F32 [width][k][top_k]
  float *scores               = nullptr; // F32 [width][k][top_k (pred)][top_k (succ)]
  std::uint16_t *head_logits  = nullptr; // BF16 [width * k][head rows]
  float *q                    = nullptr; // F32 [width][k][top_k], under the sampled draft
};

// GitHub #812: what the forward borrows of the model it drafts for -- the
// target's token embedding of the block's ids, BF16 `[hidden, columns]`, and
// its output head over the draft columns' hidden, BF16 `[vocab, drafts]` --
// where they are not the 27B program's (a null `target`).
// GitHub #829: with `candidates`, the target picks each draft column's top-k itself -- token ids
// `[top_k, drafts]` and their logits, best first, from the draft columns' hidden -- in place of
// `head` and the top-k over the whole head (Flash-Next's program's draft vocabulary,
// kernel/src/flash_next/draft_vocab.h); the readout's head logits are then not there to copy.
// GitHub #829: with `chances`, after each group's walk the target reads what the walk read -- the
// group's transition scores, FP32 `[top_k, top_k, k, lanes]` -- for its drafts from the round's
// `first_draft` on: the chance its drafter states for each.
struct Dflash2Target {
  std::function<void(const ninfer::Tensor &ids, ninfer::Tensor &embedded, cudaStream_t)> embed;
  std::function<void(const ninfer::Tensor &hidden, ninfer::Tensor &logits, cudaStream_t)> head;
  std::function<void(const ninfer::Tensor &hidden, ninfer::Tensor &ids, ninfer::Tensor &values, cudaStream_t)>
      candidates;
  std::function<void(const ninfer::Tensor &scores, std::size_t first_draft, cudaStream_t)> chances;
};
void ignis_dflash2_propose(ignis_model *model, ignis_seq_pool *pool, IgnisVerifyRound &verify,
                           const ignis::round_layout::Layout &layout,
                           const Dflash2ProposalReadout *readout = nullptr,
                           const Dflash2Target *target = nullptr);

// The verify round's half of the append: the committed columns' feature
// taps (`verify.features`, written by the traversal) at the round's
// positions, `verify.append_counts` columns per lane (staged by the
// caller after the cut), into each lane's window; `verify` is the round's
// shape. GitHub #712: `layout` its lanes' places in those buffers
// (kernel/src/round_layout.h), a group's lanes at a time. GitHub #713: a
// mixed round's projections run once over its columns, and each group's
// keys and values land in its lanes' windows, the base group's on the
// branch beside the extended group's.
void ignis_dflash2_append_round(ignis_model *model, ignis_seq_pool *pool, const IgnisVerifyRound &verify,
                                const ignis::round_layout::Layout &layout);

// GitHub #814: what Flash-Next's program borrows of the 27B's load for a DFlash2 drafter
// (kernel/src/flash_next/dflash2.h), all at the geometry handed in (kernel/src/model.cu): the
// scratch a prefill chunk's taps and their append add, the round scratch at window `window` across
// `lanes`, and the binder of the drafter's `dflash2/*` tensors into `w` -- every one required and
// nothing else accepted, false and *error naming the first fault.
std::size_t ignis_dflash2_prefill_scratch_bytes(const ignis_dflash2_geometry &d, std::int32_t chunk);
std::size_t ignis_dflash2_round_scratch_bytes(const ignis_dflash2_geometry &d, std::int32_t window, uint32_t lanes);
bool ignis_dflash2_bind(const ignis_bound_tensor *tensors, uint64_t count, const ignis_dflash2_geometry &d,
                        Dflash2Weights &w, std::string *error);
