---
status: accepted
---

# Qwen4-35B-A3B's DFlash2 lanes verify the drafts that pay, by the chance the drafter states and the measured cost of a column

A Qwen4-35B-A3B DFlash2 lane verifies, each round, those of its drafter's drafts that pay for the columns they take
(#829): the length `k` that gives the most tokens a unit of round time, from the chance the drafter states for each
draft and a measured cost: a verified draft column's (`spec.draft_column_cost`, 0 verifies the whole window), or
where the card's profile names them, the rounds measured on it at each width and window (`spec.draft_round_costs`,
#890). The lanes of a round run one window, chosen over all their chances (#834). The rule and its tables are
`crates/core/src/draft_length.rs`'s.

- **The chance is the drafter's own**: the share the walked draft holds of its selector's candidates, what the
  drafter knew; a draft it was sure of is accepted far more often
  ([finding](../findings/2026-12-05-qwen4-35b-a3bs-dflash2-draft-length.md)). Every committed token is the target's,
  and a length is the target's verdict on fewer drafts, never another pick: up to 8 rows a row has speculation off's
  bits, past them it is numerically equivalent (ADR 0056).
- **The length rides the drafts.** Chosen when the drafts are handed back, it is the drafts the lane keeps, which
  its next round verifies and a moved conversation carries (ADR 0110): no state of its own.
- **The cost is measured, not learned**, on the RTX 5090, and timed again when a round's work changes
  (`qwen4_dflash2_round_costs --shaped`, whose medians `RoundCosts` holds, #882): the same text gives the same
  lengths on every run.
- **Lanes together choose one window** (#834), the batch being uniform: the one that commits the most tokens a unit
  of time over all their chances, within the width's window, on graphs captured at load for every narrower window.
- **A measured round beats a linear price** (#890). Past 8 rows a round's work steps up (1.4 to 2.4 ms on the RTX 5090
  with the round in one launch, #984; 3.3 to 4.1 in launches of 8), which a column cost cannot see, and at the same rows
  a round of more lanes takes longer, which a price by the rows cannot
  ([finding](../findings/2026-12-18-qwen4-35b-a3bs-dflash2-rounds-on-the-rtx-5090-timed-again-with-a-round-past-8-rows-in-one-launch.md)):
  priced linearly, rounds went past 8 rows more often than their drafts paid, hence
  a row cap (`spec.draft_length_rows`, #869;
  [finding](../findings/2026-12-06-qwen4-35b-a3bs-dflash2-round-cost-by-rows-across-lanes.md)). At its measured
  time a round goes past them only where its drafts pay for the step, so the cap holds the column cost alone.
  Widths and windows not measured keep the column cost.
- **The MTP head chooses too, on its draft vocabulary** (#833): its chance is its pick's share of the rows the list
  scored, and on a lane that samples, whose drafts are drawn, the square root of the best row's share, whatever was
  drawn (#976, ADR 0090), corrected where the leaf makes it to the share of such drafts taken (#986: the head states
  them too sure). Its rounds are priced by their rows, a cost a row up to 8 rows and past them a base and a smaller
  cost a row (`spec.draft_wide_round_cost`, `spec.draft_wide_row_cost`; where no one names them, measured on the
  RTX 5090 and, for compute capability 8.x, on an RTX 3090), plus its chain's steps
  (`spec.draft_step_cost`). The round's lanes stop their chain
  together, on the device, where a longer window would not pay. Beside a lane that samples, the host then
  leaves out the last draft or none: past 8 rows the best window can turn on a chance an earlier draft's draw moved,
  which would keep that draft for what was drawn and take the text off the target's distribution. Where a round past 8 rows runs in one launch a
  product (the dense matrices in FP8), a load naming no row budget takes the widest
  (`spec.draft_rows`) and allots within it; elsewhere the narrow one. On the whole head (Flash-Next, or Qwen4-35B-A3B with its list off) it states no
  chance and keeps its window.

## Considered Options

- **A threshold on the joint chance**: it reads no cost, so it cuts code and prose alike. For the MTP head it stays
  a measurement's arm (`ignis_model_load_options::mtp_chain_threshold`), slower than the cost rule (#833's finding).
- **The lane's recent acceptance**: one figure where the chance moves draft by draft.
- **Round times learned online**, or timed at start: the lengths, and so the rounds, would depend on timing.
- **A table of round times per card** for the MTP head (#986): a price by rows, with settings for its costs, fits the
  one-launch rounds of every card that runs them, where a table holds only the card it was timed on.
- **A column cost for each lane count**: still linear in the window, blind to the step past 8 rows.
- **Lanes together at the width's window** (#829's first rule): unlikely drafts paid for the whole window every
  round.
- **Each lane its own length, the round at the longest**: it prices a column at one row.
- **Lanes of different lengths in one round**: every kernel would take a length a lane, the graphs every mix.
