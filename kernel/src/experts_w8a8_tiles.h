// ignis kernel leaf: the trellis experts' 8-bit prompt route's tiles, as a measurement switch names them -- OURS
// (GitHub #959).
//
// IGNIS_MOE_W8A8_TILES, read at each Qwen4-35B-A3B load whose prompt runs the 8-bit route
// (flash_next/program.cu) and at each call of the route (moe_prefill_w8a8.cu), so a graph keeps the
// tiles its capture read: unset, the tiles the launch plan picks for the card (launch_plan.h
// experts_w8a8_plan); `64` round 2's 64-row tiles in both GEMMs; `down` down's 128 x 128 tile beside
// gate/up's 64-row one; `128` both GEMMs on 128 rows, gate/up's stages handed over by mbarriers;
// `128-barrier` the same with a CTA barrier a k-block; `128-ahead` with each gate/up warp decoding the
// next k-block between this one's MMAs; `128-split` (round 4) with gate/up's warps split, producer warps
// decoding the weights the consumer warps multiply; `128-hybrid` with the producers decoding half of the
// column tiles and the other consumers their own. The same bits whatever it names: only which CTA
// multiplies which rows, and in what schedule. Throws std::invalid_argument, naming the variable, on any
// other value.
//
// IGNIS_MOE_W8A8_DOWN_WAVE (round 4), read at each call of the route: a wave's tokens for down's token
// waves on its 128 x 128 tiles (launch_plan.h experts_down_wave_chunks), a positive multiple of the
// grouping's 64-token chunk; unset, the waves the plan sizes from the card's L2; a value of at least the
// call's tokens runs it as one wave. The same bits: only the order of down's CTAs and which rows each
// takes. Throws std::invalid_argument, naming the variable, on any other value.
#pragma once

#include "launch_plan.h"
#include "process_environment.h"

#include <stdexcept>
#include <string>

namespace ignis::launch_plan {

inline ExpertsW8a8Tiles experts_w8a8_tiles_switch() {
  return ignis::named_switch("IGNIS_MOE_W8A8_TILES", ExpertsW8a8Tiles::Default,
                             {{"64", ExpertsW8a8Tiles::Rows64},
                              {"down", ExpertsW8a8Tiles::Down128},
                              {"128", ExpertsW8a8Tiles::Rows128},
                              {"128-barrier", ExpertsW8a8Tiles::Rows128Barrier},
                              {"128-ahead", ExpertsW8a8Tiles::Rows128Ahead},
                              {"128-split", ExpertsW8a8Tiles::Rows128Split},
                              {"128-hybrid", ExpertsW8a8Tiles::Rows128Hybrid}});
}

// The tokens a down wave IGNIS_MOE_W8A8_DOWN_WAVE names, 0 when unset or empty.
inline int32_t experts_w8a8_down_wave_switch() {
  const std::string named = ignis::process_environment("IGNIS_MOE_W8A8_DOWN_WAVE");
  if (named.empty()) return 0;
  long long tokens = 0;
  bool digits = named.size() <= 9;
  for (const char c : named) {
    digits = digits && c >= '0' && c <= '9';
    if (digits) tokens = 10 * tokens + (c - '0');
  }
  if (!digits || tokens <= 0 || tokens % kExpertsGroupChunkTokens != 0) {
    throw std::invalid_argument("IGNIS_MOE_W8A8_DOWN_WAVE is a wave's tokens, a positive multiple of 64, not `" + named + "`");
  }
  return static_cast<int32_t>(tokens);
}

}  // namespace ignis::launch_plan
