// ignis kernel leaf -- the models whose attention and GDN heads one build runs (GitHub #799): OURS
// (ADR 0043). The attention (qsa.h, qsa_sparse.h) and GDN (gdn.h) kernels are compiled once per
// model below and a load launches the ones of its own dimensions; a set of dimensions that is no
// model's is refused by name, never run on a neighbour's kernels.

#pragma once

#include "flash_next_internal.h"

#include <cstdint>
#include <string>

namespace ignis::flash_next {

struct ModelHeads {
  const char *model;
  int32_t hidden;
  int32_t q_heads;
  int32_t gdn_value_heads;
};

inline constexpr ModelHeads kFlashNextHeads{"Flash-Next", 2560, 24, 48};
inline constexpr ModelHeads kQwen4Heads{"Qwen4-35B-A3B", 2048, 16, 32};

// Why a load of `g` has no kernels of its heads, or empty.
inline std::string heads_refusal(const Geometry &g) {
  const auto named = [](int32_t hidden, int32_t q_heads, int32_t value_heads) {
    return "hidden " + std::to_string(hidden) + ", " + std::to_string(q_heads) + " query heads and " +
           std::to_string(value_heads) + " GDN value heads";
  };
  std::string runs;
  for (const ModelHeads &m : {kFlashNextHeads, kQwen4Heads}) {
    if (g.hidden == m.hidden && g.q_heads == m.q_heads && g.gdn_value_heads == m.gdn_value_heads) return {};
    runs += std::string(runs.empty() ? "" : ", ") + m.model + " (" + named(m.hidden, m.q_heads, m.gdn_value_heads) + ")";
  }
  return "the attention and GDN layers run " + runs + ", not " + named(g.hidden, g.q_heads, g.gdn_value_heads);
}

}  // namespace ignis::flash_next
