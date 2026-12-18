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

// GitHub #838: the rows of a launch of a Qwen4-35B-A3B verify call past them (GitHub #987: of a verify call
// from the load's Geometry::verify_launch_from rows, 9 unless it names fewer). Such a call runs its
// hyper-connection mixes in launches of this many rows (GitHub #986: in one launch a product where the
// load's dense matrices take theirs in one, HcWeights::verify_launch) and splits its attention as one-row calls
// (qsa_sparse.h), each the route of a round within them, whose rows do not depend on the others'. Its
// linears, its shared expert and its head take all its rows in one launch where takes_verify_launch
// says so (GitHub #983; ADR 0056: equivalent to the one-row call's, not its bits), and launches of this
// many elsewhere. 0, the call's rows at once, for any other call: a decode or prefill call, a verify call
// of fewer rows than the load's, and Flash-Next's verify calls, whose routes follow their rows until #826.
inline constexpr int32_t kVerifyLaunchRows = 8;
// GitHub #987: the fewest rows a load may name for it, and the rows of a load that names none: past the
// decode route's. A call of one row is a decode call's, whatever the load names.
inline constexpr int32_t kVerifyLaunchFromMin = 2, kVerifyLaunchFromDefault = kVerifyLaunchRows + 1;

// The launch rows of a verify call of `rows` rows on `g` (0: all at once).
inline int32_t verify_launch_rows(const Geometry &g, int32_t rows) {
  return g.q_heads == kQwen4Heads.q_heads && rows >= g.verify_launch_from ? kVerifyLaunchRows : 0;
}

static_assert(Geometry{}.verify_launch_from == kVerifyLaunchFromDefault, "a load that names no rows");

// The launch rows of `batch` on `g`: a verify call's, else 0.
inline int32_t verify_launch_rows(const Geometry &g, const Batch &batch) {
  return batch.verify != nullptr ? verify_launch_rows(g, batch.rows()) : 0;
}

// GitHub #949: whether a load of `g` reads IGNIS_FN_PROMPT_UNION (program.h prompt_union_switch):
// Qwen4-35B-A3B's, the one model whose prompt chunks attend over PromptRows (qsa_sparse.h); a
// Flash-Next load never runs the Union form, so it never reads the switch or refuses its value.
inline bool reads_prompt_union(const Geometry &g) { return g.q_heads == kQwen4Heads.q_heads; }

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
