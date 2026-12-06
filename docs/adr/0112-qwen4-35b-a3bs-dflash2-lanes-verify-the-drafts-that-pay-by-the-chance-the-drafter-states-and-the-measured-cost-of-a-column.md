---
status: proposed
---

# Qwen4-35B-A3B's DFlash2 lanes verify the drafts that pay, by the chance the drafter states and the measured cost of a column

A Qwen4-35B-A3B DFlash2 lane alone in its rounds verifies, each round, those of its drafter's drafts that pay for
the columns they take (#829): the length `k` that gives the most tokens a unit of round time, from the chance the
drafter states for each draft and the measured cost of a verified draft column (`spec.draft_column_cost`, 0 verifies
the whole window). The rule and its acceptance by stated chance are `crates/core/src/draft_length.rs`'s.

- **The chance is the drafter's own.** Its selector already scores each column's 16 candidates after the draft
  before it; the share the walked draft holds of them is what the drafter knew before the verify, and a draft it
  was sure of is accepted far more often than one it was not
  ([finding](../findings/2026-12-05-qwen4-35b-a3bs-dflash2-draft-length.md)). The drafts are the walk's whatever
  the length and every committed token is the target's; a round's width is ADR 0056's numerical class (its logits
  move in their last bits with it), so the text is spec-off's under the near-tie rule, as at the whole window, and
  at each window a rejected draft is still a draft never made.
- **The length rides the drafts.** It is chosen when the drafts are handed back, and the lane keeps that many: they
  are what its next round verifies and what a moved conversation carries (ADR 0110), so a lane drafts and verifies
  as one never moved, and no state of its own is added.
- **The cost is measured, not learned.** A fixed setting, measured on the RTX 5090, so the same text gives the same
  lengths, and so the same bits, on every run; a round's time read live would make them depend on the machine's
  load.
- **A lane alone chooses; lanes together keep the window.** A one-lane round runs at the lane's length, on graphs
  captured at load for every window (about 10 MiB outside the VRAM plan at the default row budget, 180 MiB at 32);
  the drafter proposes its whole block every round, whose cost is the same at any length. Two lanes or more keep the
  width's window, which the row budget already cuts (3 drafts at two lanes, 1 at three and four): two lanes at a
  narrower window leave a state, and at 6 rows a text, the same rounds with no drafts do not, the fault three lanes
  show at their window, which waits on its own cause.
- **The MTP head keeps its window.** Its chain drafts as many as its round verified and states no chance.

## Considered Options

- **A threshold on the joint chance**, another open-source engine's rule: the drafts kept while the product of
  their acceptances stays above a constant. It reads no cost, so the same threshold cuts code and prose alike where
  a column costs this card one price.
- **The lane's recent acceptance**: one figure for a whole stretch of text, where the chance moves draft by draft;
  and a state the blob would have to carry.
- **Round times learned online**: the lengths, and so the rounds, would depend on timing.
- **Two lanes at their longest length**: a round of 4 or 6 rows, whose state the drafts move (above).
- **Lanes of different lengths in one round**: the program's batch is uniform.
