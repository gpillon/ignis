// ignis kernel leaf -- what the draft length of Qwen4-35B-A3B's MTP head reads (GitHub #986; OURS): the
// chance a draft states, corrected to the share of such drafts a round takes, and the price of a verify
// round by its rows. Host and device: the chain's stop (mtp.cu) prices a round with `round_price`, and
// the host's allotment (crates/core/src/draft_length.rs `RowPrice::round`) with its twin, which a CPU
// test holds to the worked values kernel/tests/test_flash_next_mtp.cu holds this one to.
#pragma once

#include <math.h>

#include <cstdint>

#if defined(__CUDACC__)
#define IGNIS_MTP_LENGTH_HD __host__ __device__
#else
#define IGNIS_MTP_LENGTH_HD
#endif

namespace ignis::flash_next::mtp_length {

// The head's calibration, a property of its weights and not of a card: drafts it states at chance c are
// taken sigmoid(kSlope * logit(c) - kShift) of the time, c held within [kLowest, kHighest]. Fitted on the
// prototype of GitHub #986 (branch qwen4-wide-round-levers, the RTX 5090, the NVFP4 file) from the chances
// its served rounds stated and the drafts they took: on lanes that sample, drafts stated at 0.95 were
// taken 64 times in 100.
inline constexpr float kSlope = 0.55F;
inline constexpr float kShift = 1.1F;
inline constexpr float kLowest = 1e-4F;
inline constexpr float kHighest = 0.9995F;

// The chance a draft states from `c`, the head's own (its pick's share, or on a lane that samples its
// square root): the share of such drafts a round takes. A row with no distribution (c 0, its logits
// NaN) states 0.
IGNIS_MTP_LENGTH_HD inline float taken(float c) {
  if (!(c > 0.0F)) return 0.0F;
  const float x = fminf(fmaxf(c, kLowest), kHighest);
  return 1.0F / (1.0F + expf(kShift - kSlope * logf(x / (1.0F - x))));
}

// The rows a round takes in one launch a product on every card (verify::kDefaultRows).
inline constexpr int32_t kNarrowRows = 8;

// A round's costs as shares of a round of one row: `row` each row past the first up to kNarrowRows rows
// (spec.draft_column_cost), past them a base `wide` and `wide_row` each row (spec.draft_wide_round_cost,
// spec.draft_wide_row_cost), and `step` each chain step the head drafted (spec.draft_step_cost).
struct Price {
  float row = 0.0F;
  float wide = 0.0F;
  float wide_row = 0.0F;
  float step = 0.0F;
};

// What a round of `rows` rows after `steps` chain steps costs: 1 + row * (rows - 1) up to kNarrowRows
// rows, wide + wide_row * rows past them, plus step * steps. Fused multiply-adds, so the host's twin
// (f32::mul_add) gives the same bits.
IGNIS_MTP_LENGTH_HD inline float round_price(const Price &p, int32_t rows, int32_t steps) {
  const float r = static_cast<float>(rows);
  const float round = rows <= kNarrowRows ? fmaf(p.row, r - 1.0F, 1.0F) : fmaf(p.wide_row, r, p.wide);
  return fmaf(p.step, static_cast<float>(steps), round);
}

}  // namespace ignis::flash_next::mtp_length
