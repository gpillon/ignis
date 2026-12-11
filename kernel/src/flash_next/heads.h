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

// GitHub #838: the rows of a launch of a Qwen4-35B-A3B verify call past them. Such a call runs its
// linears, hyper-connection mixes, shared expert and head in launches of this many rows and splits
// its attention as one-row calls (qsa_sparse.h), so every row takes the routes of a round within
// them -- the decode routes, whose rows do not depend on the others' -- and has the bits of its
// one-row call (ADR 0056). 0, the call's rows at once, for any other call: a decode or prefill call,
// a verify call within them, and Flash-Next's verify calls, whose routes follow their rows until
// #826.
inline constexpr int32_t kVerifyLaunchRows = 8;

// The launch rows of a verify call of `rows` rows on `g` (0: all at once).
inline int32_t verify_launch_rows(const Geometry &g, int32_t rows) {
  return g.q_heads == kQwen4Heads.q_heads && rows > kVerifyLaunchRows ? kVerifyLaunchRows : 0;
}

// The launch rows of `batch` on `g`: a verify call's, else 0.
inline int32_t verify_launch_rows(const Geometry &g, const Batch &batch) {
  return batch.verify != nullptr ? verify_launch_rows(g, batch.rows()) : 0;
}

// GitHub #933: whether a load of `g` runs ignis's own GDN prefill (kernel/src/gdn_prefill.h) where
// its card's generation does, as the 27B's does (gdn_prefill::route_for_load's `model_takes_ours`):
// Qwen4-35B-A3B's, whose prompt KLD decides it at the end of spec #926; not Flash-Next's, which
// keeps the vendored chunked kernels until its own KLD and first token can run (GitHub #539).
// IGNIS_GDN_PREFILL names either route on both.
inline bool gdn_prefill_ours_by_default(const Geometry &g) {
  return g.gdn_value_heads == kQwen4Heads.gdn_value_heads;
}

// GitHub #932: whether a load of `g` reads IGNIS_FN_PROMPT_PAIRS (program.h prompt_pairs_switch), and
// GitHub #949 IGNIS_FN_PROMPT_UNION (prompt_union_switch): Qwen4-35B-A3B's, the one model whose prompt
// chunks attend over PromptRows (qsa_sparse.h); a Flash-Next load never runs the Pairs or the Union
// form, so it never reads the switches or refuses their values.
inline bool reads_prompt_pairs(const Geometry &g) { return g.q_heads == kQwen4Heads.q_heads; }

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
