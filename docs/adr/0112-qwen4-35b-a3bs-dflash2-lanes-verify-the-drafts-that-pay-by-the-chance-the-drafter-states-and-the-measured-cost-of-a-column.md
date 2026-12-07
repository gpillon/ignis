---
status: accepted
---

# Qwen4-35B-A3B's DFlash2 lanes verify the drafts that pay, by the chance the drafter states and the measured cost of a column

A Qwen4-35B-A3B DFlash2 lane verifies, each round, those of its drafter's drafts that pay for the columns they take
(#829): the length `k` that gives the most tokens a unit of round time, from the chance the drafter states for each
draft and the measured cost of a verified draft column (`spec.draft_column_cost`, 0 verifies the whole window). The
lanes of a round run one window, chosen over all their chances (#834). The rule and its acceptance by stated chance
are `crates/core/src/draft_length.rs`'s.

- **The chance is the drafter's own.** Its selector scores each column's candidates after the draft before it; the
  share the walked draft holds of them is what the drafter knew before the verify, and a draft it was sure of is
  accepted far more often than one it was not
  ([finding](../findings/2026-12-05-qwen4-35b-a3bs-dflash2-draft-length.md)). Every committed token is the target's,
  and a row has speculation off's bits at any width and window (ADR 0056), so the length never changes the text.
- **The length rides the drafts.** Chosen when the drafts are handed back, it is the drafts the lane keeps, which
  its next round verifies and a moved conversation carries (ADR 0110): no state of its own.
- **The cost is measured, not learned.** A fixed setting measured on the RTX 5090, as is the row cap, and timed
  again when a round's work changes (`qwen4_dflash2_round_costs`, #882): the same text gives the same lengths on
  every run.
- **Lanes together choose one window** (#834). A round runs at its lanes' longest length, on graphs captured at load
  for every narrower window of every width, a line of the VRAM plan (`draft_length_graphs`). The batch is uniform,
  so a round of several lanes takes the window that commits the most tokens a unit of time over all their chances,
  a column costing each lane's row, within the width's window and a row cap (`spec.draft_length_rows`, #869),
  by default the decode route's 8 rows: past them a round costs more than its drafts commit (#838,
  [finding](../findings/2026-12-06-qwen4-35b-a3bs-dflash2-round-cost-by-rows-across-lanes.md)). Each lane verifies
  its drafts up to that window, riding columns the round computes anyway.
- **The MTP head chooses too, on its draft vocabulary** (#833). Its chance for a draft is its pick's share of the
  rows the list scored, and its rounds verify the drafts that pay at the same column cost. A lane alone also stops
  its chain where one more draft would not pay for its column and its step (`spec.draft_step_cost`), the decision
  taken on the device by conditional nodes of the commit's graph; two lanes or more draft the window. On the whole
  head (Flash-Next, or Qwen4-35B-A3B with its list off) the head states no chance and keeps its window.

## Considered Options

- **A threshold on the joint chance**: it reads no cost, so it cuts code and prose alike. For the MTP head it stays
  a measurement's arm (`ignis_model_load_options::mtp_chain_threshold`), slower than the cost rule (#833's finding).
- **The lane's recent acceptance**: one figure for a stretch of text, where the chance moves draft by draft, and a
  state the blob would carry.
- **Round times learned online**: the lengths, and so the rounds, would depend on timing.
- **Lanes together at the width's window** (#829's first rule): unlikely drafts paid for the whole window every
  round.
- **Each lane its own length, the round at the longest**: it prices a column at one row, not each lane's.
- **Lanes of different lengths in one round**: every layer's kernels would take a length a lane, and the graphs
  every mix.
