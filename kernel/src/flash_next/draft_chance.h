// ignis kernel leaf -- the chance a DFlash2 drafter states for each draft (GitHub #829; OURS, ADR 0043).
//
// The drafter's selector scores, at each draft position, each of the column's candidates after the
// candidate it took at the position before (the transition-score lattice, ninfer's
// dflash2_selector_scores), and its walk takes the best (dflash2_selector_walk: the first of the
// largest). A draft's stated chance is the share of that best among the candidates' scores after
// the same predecessor, a softmax over them:
//
//   chance[s] = 1 / sum_i exp(score[i, pred_s, s] - score[best_s, pred_s, s])
//
// so 1 where the selector had no rival and 1/16 where all 16 tied. A candidate whose score is not
// finite takes no share; a position with no finite score states 0. What the walk took is found again
// here by its own rule, so the chances are the walked drafts', whatever the lattice. The round's
// draft length rule reads them (crates/core/src/draft_length.rs); nothing else does, and the drafts
// are the walk's either way. No instruction past sm_86.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace ignis::flash_next::draft_chance {

// The chances of `lanes` lanes' walks over `positions` positions of `top_k` candidates each:
// `scores` FP32 [lanes][positions][top_k pred][top_k succ] (the selector's), `out` FP32
// [lanes][positions]. 1 <= top_k <= 32. Graph-safe. 0, or -1 with fn_set_error.
int32_t chances(const float *scores, int32_t top_k, int32_t positions, int32_t lanes, float *out,
                cudaStream_t stream);

}  // namespace ignis::flash_next::draft_chance
