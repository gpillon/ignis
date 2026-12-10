// ignis kernel leaf: what the dense prefill shares with its test and bench -- OURS (GitHub #509,
// kernel/include/ignis_dense_prefill.h): the GEMM's tile plan, the per-device state the plan
// reads, and a launch at a plan the caller names, so the test holds every tile height, depth and
// raster to the integer reference and the bench times each one against the plan's own choice.
// Not part of the flat C ABI.
#ifndef IGNIS_DENSE_PREFILL_INTERNAL_CUH
#define IGNIS_DENSE_PREFILL_INTERNAL_CUH

#include "ignis_dense_prefill.h"

#include <cstdint>

namespace ignis_dense {

// The GEMM's instantiations: tile heights (tokens) and main-loop depths (cp.async stages).
constexpr int kTileHeights[2] = {256, 128};
constexpr int kDepths[2] = {3, 4};

// Token tiles fastest (0) or output tiles fastest (1).
enum Raster : int { kTokensFastest = 0, kOutputsFastest = 1 };

struct Plan {
  int bm = 256;      // 256 or 128
  int stages = 3;    // 3 or 4
  int raster = kTokensFastest;
};

// What ignis_dense_prefill_prepare records for the current device: the SM count and, per
// instantiation [bm == 128][stages == 4], the GEMM's resident CTAs per SM; GitHub #942: and the
// row-scale GEMM's, which the row-scale ops' plans read (rowscale_state).
struct State {
  int sms = 0;  // 0: not prepared
  int resident[2][2] = {};
  int rowscale_resident[2][2] = {};
  int split_resident[2][2] = {};  // GitHub #942's lever: the split row-scale GEMM's
};

// GitHub #942's lever: how a row-scale GEMM splits its last wave. Tiles 0 .. dp_tiles - 1 (in the
// plan's raster order) run whole, one CTA each; the `ctas` CTAs after them share the remaining
// tiles' main-loop stages out evenly, a tile's partial sums added by the CTA that arrives last.
// ctas 0: no split.
struct Split {
  int dp_tiles = 0;
  int ctas = 0;
};

struct SplitPlan {
  Plan plan;
  Split split;
};

// A row-scale call's plan with its split (ignis_dense_rowscale_linear's rule): the whole-tile
// plan (plan() on the row-scale state), unless a tile height whose last wave is split, on a card
// where that kernel runs one CTA an SM, costs fewer stages: its whole waves but the last, then
// its last wave and the leftover tiles shared out over the SMs, plus kSplitFixupStages of its
// stages and kSplitFixupFixed 256-row stages (dense_prefill.cu), a 128-row tile's rows weighed as
// in plan().
SplitPlan rowscale_plan(const State &st, uint32_t tokens, uint32_t in, uint32_t out);

// rowscale_plan with what a split costs beyond its stages given: `fixup_stages` of its tile's and
// `fixup_fixed` 256-row stages (kSplitFixupStages and kSplitFixupFixed in rowscale_plan), so a
// bench can time the split where it costs nothing.
SplitPlan rowscale_plan_at(const State &st, uint32_t tokens, uint32_t in, uint32_t out, long long fixup_stages,
                           long long fixup_fixed);

// GitHub #942's lever: ignis_dense_rowscale_linear at `plan` (a split any the device's state
// admits: ctas up to its SM count, the split tiles up to twice that, one stage a CTA or more),
// after the same argument checks, so a test holds any split to the whole GEMM's bytes.
int32_t rowscale_linear_at(const char *op, const SplitPlan &plan, const void *x, uint32_t tokens, const void *dense,
                           uint32_t in, uint32_t out, void *activations, void *split,
                           const ignis_dense_rowscale_output *y, void *stream);

// GitHub #942: `st` with the row-scale GEMM's resident CTAs in place of the trellis GEMM's, the
// State plan() reads for a row-scale call.
State rowscale_state(const State &st);

// The current device's state; -1 (with the error set) when it was not prepared.
int32_t state(const char *op, State *out);

// The tile plan of a call (the rule ignis_dense_prefill_gemm runs):
//   bm      128 when its waves of resident CTAs times its rows, weighed by kTile128RowCostPercent
//           (dense_prefill.cu) for what a row costs in the smaller tile (GitHub #530), stay under
//           256's, else 256 (the larger tile reuses each operand twice as much);
//   stages  4 for a 128-token tile or a K of 8192 or more (the longest main loops), else 3;
//   raster  output tiles fastest when the activations outweigh the matrix (tokens > out), so
//           the larger operand is the one each wave reads once; token tiles fastest otherwise.
Plan plan(const State &st, uint32_t tokens, uint32_t in, uint32_t out);

// The GEMM at `plan` (ignis_dense_prefill_gemm, or with `acc` non-null ignis_dense_prefill_
// accumulate), after the same argument checks.
int32_t gemm_at(const char *op, const Plan &plan, const ignis_trellis_weight *w, const void *dense,
                const ignis_dense_prefill_activations *a, uint32_t tokens, const ignis_dense_prefill_output *out,
                int32_t *acc, uint32_t ldacc, void *stream);

// GitHub #942: the row-scale GEMM at `plan` (ignis_dense_rowscale_gemm), after the same argument
// checks; with `acc` non-null its int32 accumulators [tokens][ldacc] instead of y, so a test holds
// the integer MMA at every plan to an exact reference.
int32_t rowscale_gemm_at(const char *op, const Plan &plan, const void *dense, uint32_t in, uint32_t out,
                         const void *activations, uint32_t tokens, const ignis_dense_rowscale_output *y,
                         int32_t *acc, uint32_t ldacc, void *stream);

}  // namespace ignis_dense

#endif  // IGNIS_DENSE_PREFILL_INTERNAL_CUH
