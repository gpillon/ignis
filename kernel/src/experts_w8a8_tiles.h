// ignis kernel leaf: the trellis experts' 8-bit prompt route's tiles, as a measurement switch names them -- OURS
// (GitHub #959).
//
// IGNIS_MOE_W8A8_TILES, read at each Qwen4-35B-A3B load whose prompt runs the 8-bit route
// (flash_next/program.cu) and at each call of the route (moe_prefill_w8a8.cu), so a graph keeps the
// tiles its capture read: unset, the tiles the launch plan picks for the card (launch_plan.h
// experts_w8a8_plan); `64` round 2's 64-row tiles in both GEMMs; `down` down's 128 x 128 tile beside
// gate/up's 64-row one; `128` both GEMMs on 128 rows, gate/up's stages handed over by mbarriers;
// `128-barrier` the same with a CTA barrier a k-block; `128-ahead` with each gate/up warp decoding the
// next k-block between this one's MMAs. The same bits whatever it names: only which CTA
// multiplies which rows, and in what schedule. Throws std::invalid_argument, naming the variable, on any
// other value.
#pragma once

#include "launch_plan.h"
#include "process_environment.h"

namespace ignis::launch_plan {

inline ExpertsW8a8Tiles experts_w8a8_tiles_switch() {
  return ignis::named_switch("IGNIS_MOE_W8A8_TILES", ExpertsW8a8Tiles::Default,
                             {{"64", ExpertsW8a8Tiles::Rows64},
                              {"down", ExpertsW8a8Tiles::Down128},
                              {"128", ExpertsW8a8Tiles::Rows128},
                              {"128-barrier", ExpertsW8a8Tiles::Rows128Barrier},
                              {"128-ahead", ExpertsW8a8Tiles::Rows128Ahead}});
}

}  // namespace ignis::launch_plan
