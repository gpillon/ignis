---
status: proposed
---

# Qwen4-35B-A3B's DFlash2 lanes verify the drafts that pay, by the chance the drafter states and the measured cost of a column

A Qwen4-35B-A3B DFlash2 lane verifies, each round, those of its drafter's drafts that pay for the columns they take
(#829): the length `k` that gives the most tokens a unit of round time, from the chance the drafter states for each
draft and the measured cost of a verified draft column (`spec.draft_column_cost`, 0 verifies the whole window). The
lanes of a round run one window, chosen over all their chances (#834). The rule and its acceptance by stated chance
are `crates/core/src/draft_length.rs`'s.

- **The chance is the drafter's own.** Its selector already scores each column's 16 candidates after the draft
  before it; the share the walked draft holds of them is what the drafter knew before the verify, and a draft it
  was sure of is accepted far more often than one it was not
  ([finding](../findings/2026-12-05-qwen4-35b-a3bs-dflash2-draft-length.md)). Every committed token is the
  target's; a round's width is ADR 0056's numerical class, so the text is spec-off's under the near-tie rule, and
  at each window a rejected draft is still a draft never made.
- **The length rides the drafts.** Chosen when the drafts are handed back, it is the drafts the lane keeps, which
  its next round verifies and a moved conversation carries (ADR 0110): no state of its own.
- **The cost is measured, not learned.** A fixed setting, measured on the RTX 5090: the same text gives the same
  lengths, and bits, on every run.
- **Lanes together choose one window** (#834). A round runs at its lanes' longest length, on graphs captured at load
  for every window of every width (about 10 MiB outside the VRAM plan at the default row budget, 180 MiB at 32); the
  drafter proposes its whole block every round at the same cost. The batch is uniform, so a round of several lanes
  takes the window that commits the most tokens a unit of time over all their chances, a column costing each lane's
  row (`1 + cost * lanes * k`), within the width's window and within the decode route's 8 rows, past which a round
  costs the RTX 5090 about twice a round of 8 ([finding](../findings/2026-12-06-qwen4-35b-a3bs-dflash2-round-cost-by-rows-across-lanes.md));
  each lane verifies its drafts up to it, riding columns the round computes anyway. Until #831 a round's rows move a
  lane's attention in its last bits, so a lane's state is that of draft-free rounds of the same shapes.
- **The MTP head chooses too, on its draft vocabulary** (#833). Its chance for a draft is its pick's softmax share
  of the rows the list scored (`draft_vocab::top`'s chances), and its rounds verify the drafts that pay at the same
  column cost, alone or beside other lanes, the round at that length. Its drafts come one chain step each, so a lane
  alone also stops its chain where one more draft would not pay for its column and its step
  (`spec.draft_step_cost`, measured): the commit's chain steps are conditional nodes of its graph, the decision
  taken on the device from the chances. The alignment runs over the round's own columns and the chain drafts the
  width's window past them; two lanes or more draft the window. On the whole head (Flash-Next) the head states no
  chance and keeps its window.

## Considered Options

- **A threshold on the joint chance**, another open-source engine's rule: it reads no cost, so it cuts code and
  prose alike where a column costs one price.
- **The lane's recent acceptance**: one figure for a stretch of text, where the chance moves draft by draft, and a
  state the blob would carry.
- **Round times learned online**: the lengths, and so the rounds, would depend on timing.
- **Lanes together at the width's window** (#829's first rule): unlikely drafts paid for the whole window every
  round; the state it kept apart was the attention's split by rows (#831), not the drafts.
- **Each lane its own length, the round at the longest**: it prices a column at one row, not each lane's.
- **Lanes of different lengths in one round**, the rows to the lanes that use them: every layer's kernels would take
  a length a lane, and the graphs every mix.
- **For the MTP head, another open-source engine's cut**: one more draft while the product of the drafts' acceptances,
  read from a table by probability bin, stays above a constant (0.35 there, lowered per request as its drafts are
  taken). Replayed on the head's own drafts at the measured costs it is 0.6% slower to 0.4% faster than drafting
  2 every round, where the costs' rule is 1.7% faster at the shipped costs (#833's finding): it reads no cost, and
  the head's first drafts, 80% taken, are cut by it where they pay. It stays a measurement's arm
  (`ignis_model_load_options::mtp_chain_threshold`).
