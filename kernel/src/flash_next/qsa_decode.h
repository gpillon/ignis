// ignis kernel leaf -- the Flash-Next decode round's QSA half (OURS, ADR 0043): one attention
// layer's indexer selection and attention sublayer for a decode call, the outputs and stores of
// indexer::run then qsa::run (fn_indexer_select then fn_qsa_attention) bit for bit, with less of
// it on the layer's critical path.
//
// Those two run one after another: the indexer's projection, its key append (blocks, tail),
// queries, score and select; then q/k/v, prepare, the hq rows the selection lists, the K/V
// append, the attention and its combine (with the gate), o_proj. Only the hq rows read the
// selection, and under hq-e8-2b nothing in the attention reads the append (it reads the decoded
// rows, the call's own K/V among them as its fresh rows). So, each a switch of the route:
//   fork  the indexer runs on the side branch beside q/k/v and prepare, joined before the hq rows;
//   post  the K/V append runs on the side branch beside the attention, after the hq rows (it
//         rewrites the residual-window slot of position - 512, which those rows may read: #258),
//         joined at the half's end -- before the next attention layer's hq rows read the ring
//         words the layers share, and before the half's scratch is released.
// Every value is computed by the same kernels on the same operands, so every bit is today's; only
// the order of independent work moves. The indexer's buffers live in the decoded rows' region,
// which the hq rows write only after the selection's join, so the half takes qsa::run's scratch
// and the plan's line for it does not grow. The side branch is the forward's (side_branch.h), idle
// during the attention sublayer: every return joins it, so no capture is left open.
//
// The program takes the half for a call of one token a lane when fusion.h's QsaBranch is on and the
// call is one decode_half_admits takes -- a decode round's, or an eager one-token prefill chunk past
// the dense threshold, which is the same call -- and for a verify call as below; any other call
// (a prefill chunk of several tokens, BF16 K/V, a context at or below the dense threshold, ...)
// runs as before.
//
// A verify call (k + 1 columns a lane, Batch::verify) takes the half too, with QsaBranchVerify on
// beside it: the indexer records the call's raw keys first (indexer::run's copy) and selects lane by
// lane (indexer::select's waves), and the rest is the decode call's, because the same order holds
// for its columns: a column's own lane's earlier columns are fresh rows of the call (the hq rows
// read them from q/k/v's outputs, never from the pages), so the attention again reads nothing the
// append writes, and the append still follows the hq rows that read the ring slots it rewrites.
#pragma once

#include "qsa.h"
#include "side_branch.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ignis::flash_next {

namespace qsa {

struct DecodeRoute {
  bool fork = true;
  bool post = true;
};

// Whether run_decode takes the call: one token per lane, 1..kMaxDecodeLanes lanes, no verify
// records, no span axes, a decode graph's bound (past dense_threshold()), hq-e8-2b K/V, FP8
// row-scale q/k/v, and an indexer whose buffers fit the decoded rows' region (a bound below about
// four million tokens).
bool decode_half_admits(const Geometry &g, const Kv &kv, const QsaWeights &w, const Batch &batch);

// decode_half_admits with fusion.h's QsaBranch on: the program's test.
bool decode_half_taken(const Geometry &g, const Kv &kv, const QsaWeights &w, const Batch &batch);

// Whether run_decode takes a verify call: decode_half_admits's terms but for its shape -- a verify
// call with its indexer records, 1..kMaxDecodeLanes lanes of 2 or more columns within its records'
// rows (and the GEMV's 8).
bool verify_half_admits(const Geometry &g, const Kv &kv, const QsaWeights &w, const Batch &batch);

// verify_half_admits with fusion.h's QsaBranch and QsaBranchVerify on: the program's test.
bool verify_half_taken(const Geometry &g, const Kv &kv, const QsaWeights &w, const Batch &batch);

// One attention layer's indexer (on `paged`) and attention (on `kv`) for a call decode_half_admits
// or verify_half_admits takes: the selection into `selection`, the output into y, the stores of
// indexer::run then qsa::run -- a verify call's raw keys among them, at attention layer
// `attn_ordinal`'s records. 0, or -1 with fn_set_error; the side branch joined either way. Its
// scratch is qsa::run's (fn_qsa_attention_scratch_bytes(g, rows, rows)).
int32_t run_decode(const Geometry &g, const Kv &kv, const indexer::Paged &paged, const indexer::Rope &rope,
                   const QsaWeights &w, const Batch &batch, const void *x, const Selection &selection, void *y,
                   ninfer::DeviceArena &scratch, cudaStream_t stream, const SideBranch &side,
                   const DecodeRoute &route = DecodeRoute{}, int32_t attn_ordinal = 0);

}  // namespace qsa

// The program's: whether attention layer `attn_ordinal`'s call takes the decode half (its K/V and
// indexer section in the load's seq pool, decode_half_taken or verify_half_taken), and the half
// itself (run_decode, fork and post, on the forward's side branch).
bool fn_qsa_decode_half_admits(const Context &ctx, int32_t attn_ordinal, const QsaWeights &w, const Batch &batch);
int32_t fn_qsa_decode_half(const Context &ctx, int32_t attn_ordinal, const QsaWeights &w, const Batch &batch,
                           const void *x, const Selection &selection, void *y, ninfer::DeviceArena &scratch,
                           cudaStream_t stream, const SideBranch &side);

}  // namespace ignis::flash_next
