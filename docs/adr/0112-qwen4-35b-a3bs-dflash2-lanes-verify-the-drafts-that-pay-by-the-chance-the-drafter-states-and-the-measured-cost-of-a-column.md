---
status: accepted
---

# Qwen4-35B-A3B's DFlash2 lanes verify the drafts that pay, by the chance the drafter states and the measured cost of a column

A Qwen4-35B-A3B DFlash2 lane verifies, each round, those of its drafter's drafts that pay for the columns they take
(#829): the length `k` that gives the most tokens a unit of round time, from the chance the drafter states for each
draft and a measured cost: a verified draft column's (`spec.draft_column_cost`, 0 verifies the whole window), or
where the card's profile names them, the rounds measured on it at each width and window (`spec.draft_round_costs`,
#890). The lanes of a round run one window, chosen over all their chances (#834). The rule, its tables and its
acceptance by stated chance are `crates/core/src/draft_length.rs`'s.

- **The chance is the drafter's own**: the share the walked draft holds of its selector's candidates, what the
  drafter knew before the verify; a draft it was sure of is accepted far more often
  ([finding](../findings/2026-12-05-qwen4-35b-a3bs-dflash2-draft-length.md)). Every committed token is the target's,
  and a row has speculation off's bits at any width and window (ADR 0056), so the length never changes the text.
- **The length rides the drafts.** Chosen when the drafts are handed back, it is the drafts the lane keeps, which
  its next round verifies and a moved conversation carries (ADR 0110): no state of its own.
- **The cost is measured, not learned**, on the RTX 5090, and timed again when a round's work changes:
  `qwen4_dflash2_round_costs --shaped` times a round at each window at one to four lanes under row budgets of 8 and
  16; `RoundCosts` holds its medians (#882). The same text gives the same lengths on every run.
- **Lanes together choose one window** (#834), the batch being uniform: the one that commits the most tokens a unit
  of time over all their chances, within the width's window, on graphs captured at load for every narrower window
  (`draft_length_graphs` in the VRAM plan). Each lane verifies its drafts up to it, riding columns computed anyway.
- **A measured round beats a linear price** (#890). Past 8 rows a round runs in launches of 8 (#838), a step in its
  time a column cost cannot see: so priced, rounds went past 8 rows more often than their drafts paid, hence a row
  cap at 8 (`spec.draft_length_rows`, #869;
  [finding](../findings/2026-12-06-qwen4-35b-a3bs-dflash2-round-cost-by-rows-across-lanes.md)). At its measured
  time a round of one to four lanes goes past them only where its drafts pay for the step, faster at two to four
  lanes on #829's recorded rounds (#882's replay), so the cap holds the column cost alone. Widths and windows not
  measured, and the MTP head, keep the column cost.
- **The MTP head chooses too, on its draft vocabulary** (#833): its chance is its pick's share of the rows the list
  scored. A lane alone also stops its chain where one more draft would not pay for its column and its step
  (`spec.draft_step_cost`), on the device by conditional nodes of the commit's graph; two lanes or more draft the
  window. On the whole head (Flash-Next, or Qwen4-35B-A3B with its list off) it states no chance and keeps its window.

## Considered Options

- **A threshold on the joint chance**: it reads no cost, so it cuts code and prose alike. For the MTP head it stays
  a measurement's arm (`ignis_model_load_options::mtp_chain_threshold`), slower than the cost rule (#833's finding).
- **The lane's recent acceptance**: one figure where the chance moves draft by draft, and a state to carry.
- **Round times learned online**: the lengths, and so the rounds, would depend on timing.
- **A column cost for each lane count**: still linear in the window, blind to the step past 8 rows.
- **Lanes together at the width's window** (#829's first rule): unlikely drafts paid for the whole window every
  round.
- **Each lane its own length, the round at the longest**: it prices a column at one row, not each lane's.
- **Lanes of different lengths in one round**: every kernel would take a length a lane, the graphs every mix.
