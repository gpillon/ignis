// ignis kernel leaf -- the Flash-Next decode round's GDN chain (OURS, ADR 0043, but for the two
// recurrence kernels gdn_decode.cu adapts, ADR 0051): a decode call's layer core, the same outputs
// and lane states as gdn::run's, bit for bit, in fewer serial stages and with each stage after the
// first a programmatic dependent of the one before it.
//
// gdn::run at decode takes five launches after its mix: the grouped FP8 projections (qkv, z, a,
// b), the convolution with the gating, the vendored recurrence, the gated norm and the out
// projection. Here, fused, three:
//   projections  the grouped GEMV, each output row's sum the FP8 GEMV route's, its epilogue the
//                convolution and SiLU of a qkv channel (that channel's taps rewritten in place),
//                g of an a row, beta of a b row, z stored;
//   recurrence   one CTA per (value head, lane): the vendored recurrence's own per-token step
//                (recurrent.cuh, as verify.cu's fold runs it) over the head's 128 value rows,
//                then the head's gated norm;
//   out          the out projection's GEMV.
// Unfused, the five stages again, the GEMVs these kernels, the recurrence the vendored one. With
// `pdl` each launch after the first may start while the one before it runs: that one releases its
// dependent at entry, and the dependent loads what does not depend on its producer (its weight
// rows, its lane state) and only then waits for the producer (pdl_launch.cuh, which also keeps all
// of it off cards below compute capability 9.0). Every value is computed by the same operations in
// the same order as gdn::run's, so the bits are its bits.
//
// The chain's two ends, on every route: the projections launch plainly, so they start once every
// launch before them on the stream is done -- their loads before the wait (the conv taps, the
// weights) then read nothing a launch still running may write, and a recurrence that may start
// beside them reads no state an earlier call still writes -- and the out projection releases
// nothing, so a launch after the chain starts once the chain is done, even one launched as a
// programmatic dependent that reads before its wait. In the program neither costs anything: the
// mix's up launch before the chain releases nothing early, and the mix's down launch after it is a
// plain launch.
//
// A verify call (Batch::verify: k + 1 columns a lane, the state left as it is, the records the
// commit's fold reads) runs the same three launches in its verify form, fused only:
//   projections  the epilogue convolves a qkv channel at column j over the lane's columns j - 3 ..
//                j - 1 (the warp holds every column's sum, rounded as that column's lane rounds it)
//                or its taps, as conv_kernel's keep_taps call does, leaves the taps and stores the
//                projection to the layer's conv-input record (gdn::run's copy of qkv);
//   recurrence   one CTA per (value head, lane): the vendored replay record's per-token step
//                (recurrent.cuh's Record mode) over the lane's valid columns from its slot's state,
//                which it does not write, the raw keys, values and gates to the records as that
//                mode stores them, an invalid column's readout exact zero; then each column's gated
//                norm;
//   out          the out projection's GEMV over every column.
//
// The kernels are compiled once per model of heads.h (GitHub #819): Flash-Next's hidden 2560 and
// 48 value heads, Qwen4-35B-A3B's 2048 and 32. A call of any other hidden and value heads is not
// admitted and keeps gdn::run's route.

#pragma once

#include "gdn.h"

namespace ignis::flash_next::gdn {

struct DecodeRoute {
  bool fused = true;
  bool pdl = true;
  // The fused recurrence's warps per (value head, lane) CTA: 8, 16 or 32.
  int32_t recurrence_warps = 8;
};

// Whether run_decode takes the call: one token per lane, 1..kMaxLanes lanes, no verify records, the
// hidden and value heads of a model of heads.h, all five projections FP8 row-scale.
bool decode_chain_admits(const Geometry &g, const GdnWeights &w, const Batch &batch);

// gdn::run's output and state updates for a call decode_chain_admits takes. 0, or -1 with
// fn_set_error. Its scratch is gdn::run's (fn_gdn_layer_scratch_bytes).
int32_t run_decode(const Geometry &g, const State &state, const GdnWeights &w, const Batch &batch, const void *x,
                   void *y, ninfer::DeviceArena &scratch, cudaStream_t stream, const DecodeRoute &route);

// Whether run_verify takes the call: a verify call (with its records' valid columns and GDN planes)
// of 1..kMaxLanes lanes of kMinRecordColumns or more columns, at most IGNIS_FP8_GEMV_MAX_TOKENS rows
// and within its records' rows, the hidden and value heads of a model of heads.h, all five
// projections FP8 row-scale.
bool verify_chain_admits(const Geometry &g, const GdnWeights &w, const Batch &batch);

// gdn::run's output and records for a verify call verify_chain_admits takes, GDN layer `ordinal`'s
// records: the conv inputs of every column, each lane's valid columns' raw keys, values and gates,
// every column's output; every slot's state and taps left as they were. The fused route only
// (route.fused); 0, or -1 with fn_set_error. Its scratch is gdn::run's.
int32_t run_verify(const Geometry &g, const State &state, const GdnWeights &w, const Batch &batch, const void *x,
                   void *y, ninfer::DeviceArena &scratch, cudaStream_t stream, int32_t ordinal,
                   const DecodeRoute &route);

}  // namespace ignis::flash_next::gdn
