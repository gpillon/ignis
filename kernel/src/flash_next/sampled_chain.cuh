// ignis kernel leaf -- one drawn draft (GitHub #976; OURS): the device half of sampled_chain.h's draw,
// which draft_vocab.cu's selection runs where it has the head's candidates and chance. The arithmetic
// is kernel/src/sampled_draft.cuh's.
#pragma once

#include "mtp_length.h"
#include "sampled_chain.h"

#include "../sampled_draft.cuh"

#include "ops/kernel/sampling_device.cuh"

namespace ignis::flash_next::sampled_chain {

// Whether row `t` of the call is of a lane that samples.
__device__ __forceinline__ bool samples(const Draw &d, int32_t t) {
  return d.configs[d.every_column ? t / d.columns : t].temperature > 0.0F;
}

// GitHub #986: the chance a draft states, `share` its head's best's: on a lane that samples its square
// root, then the share of such drafts a round takes (mtp_length::taken). The one place the head's
// chances are made, so the chain's stop and the host's allotment read them as they are.
__device__ __forceinline__ float stated(float share, bool sampled) {
  return mtp_length::taken(sampled ? sqrtf(share) : share);
}

// One thread a row: the chance row `t` states, `share` the head's best's, and, in the row a sampling
// lane drafts from, its draft into picks[t] and its q kept for the accept. `ids` and `scores`: the row's
// kCandidates candidates and their logits in any order that is the same on every run, an absent one -1
// and -inf. q is stated over these alone, so the text is the target's whichever they are.
__device__ __forceinline__ void draw_row(const Draw &d, int32_t t, float share, const int32_t *ids, const float *scores,
                                         int32_t *picks, float *chances) {
  if (!samples(d, t)) {
    chances[t] = stated(share, false);
    return;
  }
  chances[t] = stated(share, true);
  const int32_t lane = d.every_column ? t / d.columns : t;
  if (d.every_column && t % d.columns != d.commit[lane] - 1) return;
  const ninfer::ops::SamplingConfig cfg = d.configs[lane];
  float q[kCandidates];
  if (!(share > 0.0F)) {  // no distribution to draw from (a NaN logit): the head's best, one-hot
    const std::size_t at = static_cast<std::size_t>(lane * kWindow + d.step) * kCandidates;
    for (int i = 0; i < kCandidates; ++i) {
      d.q_ids[at + i] = i == 0 ? picks[t] : -1;
      d.q_probs[at + i] = i == 0 ? 1.0F : 0.0F;
    }
    return;
  }
  ignis_drafter_distribution(scores, kCandidates, cfg.temperature * d.temperature_factor, d.top_p, q);
  const float u = ninfer::ops::sampling_uniform(cfg.seed, d.positions[lane] + d.commit[lane] + d.step + 1,
                                                kIgnisSamplePurposeDraft, 0u);
  picks[t] = ids[ignis_draw_draft(q, kCandidates, u)];
  const std::size_t at = static_cast<std::size_t>(lane * kWindow + d.step) * kCandidates;
  for (int i = 0; i < kCandidates; ++i) {
    d.q_ids[at + i] = ids[i];
    d.q_probs[at + i] = q[i];
  }
}

}  // namespace ignis::flash_next::sampled_chain
