// ignis kernel leaf -- the Flash-Next decode round's GDN chain (OURS, ADR 0043): a decode call's
// layer core, the same outputs and lane states as gdn::run's, bit for bit, in fewer serial stages
// and with each stage a programmatic dependent of the one before it.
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
// `pdl` each launch may start while the one before it runs: it releases its own dependent at
// entry, loads what does not depend on its producer (its weight rows, its lane state, the conv
// taps) and only then waits for the producer (pdl_launch.cuh, which also keeps all of it off
// cards below compute capability 9.0). Every value is computed by the same operations in the
// same order as gdn::run's, so the bits are its bits.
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

}  // namespace ignis::flash_next::gdn
