# Qwen4-35B-A3B's DFlash2 writes no slower at the MTP head's column cost of 0.2 than at its own 0.075, and what holds it behind the head is how few of its drafts recorded agent requests take

- Kind: experiment
- Status: current
- Observed: 2026-12-15
- Last verified: 2026-12-15
- Scope: Qwen4-35B-A3B's DFlash2 drafter on the trellis `.ignis` file holding the `c93e56b8` MTP head, at a column cost of
  0.2 against 0.075, on the RTX 5090 whole (linear round costs and the `rtx5090` profile's measured ones) and held to 16 GB,
  Windows, ignis `develop` at `cbdb2ff`
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/973, https://github.com/gpillon/ignis/issues/972,
  [the head's draft length](2026-12-14-qwen4-35b-a3bs-updated-mtp-head-and-its-draft-length.md),
  [DFlash2's round cost by rows](2026-12-06-qwen4-35b-a3bs-dflash2-round-cost-by-rows-across-lanes.md),
  [ADR 0112](../adr/0112-qwen4-35b-a3bs-dflash2-lanes-verify-the-drafts-that-pay-by-the-chance-the-drafter-states-and-the-measured-cost-of-a-column.md)
- Superseded by: none
- Summary: On the RTX 5090, whole and held to 16 GB, DFlash2 at a column cost of 0.2 wrote no slower than at 0.075. Against the MTP head it writes recorded agent requests about 30% slower: 2.4 tokens a round against 3.9.

## Question

Since #972 every built-in profile prices a verified column of Qwen4-35B-A3B's rounds at 0.2 of a round, a cost tuned
for the MTP head, and DFlash2 reads the same field; #871 and #890 had measured DFlash2's at 0.075. Does DFlash2 write
slower at 0.2, and is that why it writes agent requests slower than the head?

## Evidence

`ignis-bench qwen4-compare` with the `develop` build `cbdb2ff` (the Windows zip of the release page), the same server as
both builds, the candidate with `--spec-draft-column-cost 0.075`, on `qwen4_35b_a3b.ignis` with the `c93e56b8` head;
`--exact-only --no-kernels --read-tokens 0 --longest-tokens 0`, the long prompts from the text bank, the 6 recorded
agent requests, two starts a build in mirrored order (baseline, candidate, candidate, baseline), 262,144 tokens of
context. Every answer was identical to the baseline's first start's, in every run. Three runs, 2026-12-15, the script
and raw tables in `.scratch/973/`:

1. **The whole card, linear**: both builds with `--spec-draft-round-costs linear`, the pricing of every profile but
   `rtx5090` (the DGX Spark's among them), 8 lanes, DFlash2 and the MTP head at its profile's 7 drafts.
2. **16 GB** (`--16gb`, the `rtx-16gb` profile, 4 lanes). The run calls itself VOID: one start measured a CUDA context of
   444,362,752 bytes against 452,161,536, which the 16 GB plan's check refuses; every start planned the same budget,
   and the four agree within 1% where the two builds price alike.
3. **The `rtx5090` profile as it ships**: measured round costs for one to four lanes, the column cost from five.

tok/s, the median of a build's two starts, 0.2 against 0.075:

| | whole card, linear | 16 GB | `rtx5090` profile |
|---|--:|--:|--:|
| code | 771 / 768 | 339 / 311 | 786 / 724 |
| JSON | 731 / 743 | 545 / 518 | 745 / 675 |
| conversation | 440 / 443 | 363 / 340 | 450 / 418 |
| prose | 347 / 339 | 299 / 278 | 355 / 336 |
| 2 at once, t=0 | 654 / 690 | 321 / 311 | |
| 4 at once, t=0 | 769 / 800 | 251 / 249 | |
| 5 at once, t=0 | | | 809 / 792 |
| 8 at once, t=0 | 970 / 1022 | | 1015 / 1016 |
| agent requests, t=0 | 396 / 387 | 218 / 194 | 375 / 373 |
| agent requests, t=1 | 372 / 354 | 209 / 189 | 353 / 359 |

The starts themselves moved more than the costs did. The first start of the session wrote every measure 7% to 11%
slower than the same build's second (code 743 against 798): without it, the whole card's 0.2 wrote code 798, prose
365, 8 at once 1027 and agent requests 412 and 387. Under the `rtx5090` profile a request alone is priced by the
measured rounds, so both builds drafted the same rounds alone (the same 570 code rounds at 5.39 tokens), yet the
candidate's two starts wrote code 715 and 732 against the baseline's 779 and 793, the GPU's work 1.97 ms a token
against 1.86: in this session the two middle starts of a run were 2% to 10% slower than the outer two, whatever they
priced.

The MTP head in the same linear run, both builds at 7 drafts and the head's step cost of 0.2:

| | MTP head | DFlash2 |
|---|--:|--:|
| code | 741 | 771 |
| JSON | 741 | 731 |
| conversation | 472 | 440 |
| prose | 364 | 347 |
| 4 at once, t=0 | 846 | 769 |
| 8 at once, t=0 | 998 | 970 |
| agent requests, t=0 / t=1 | 585 / 519 | 396 / 372 |

On the agent requests alone at temperature 0 the head committed 3.86 tokens a round and DFlash2 2.43, the first draft
taken in 86% and 63% of the rounds that verified one; on code 5.17 and 5.21, 94% and 90%.

## Finding

Observed: at 0.075 DFlash2 wrote faster than at 0.2 in no measure beyond what the starts moved, on the whole card under
either pricing and held to 16 GB. At 0.2 it verified fewer drafts and took fewer tokens a round (2.43 against 2.50
on the agent requests, 1.80 against 1.89 on prose, linear), and lost nothing for it. Where 0.2 read faster (16 GB
alone, 5% to 12%),
the order of the starts moves as much, so that it is faster is not established.

Observed: what keeps DFlash2 behind the MTP head on Qwen4-35B-A3B is the agent requests, about 30% slower at either cost,
because they take fewer of its drafts: 2.4 tokens a round against the head's 3.9, its first draft taken 63% of the
time against 86%. On code it writes 4% to 8% faster than the head; on JSON, conversation, prose and several requests at
once the same or up to 9% slower.

Inferred: one column cost, 0.2, serves both drafters, and the price #972 gave DFlash2 is not why it writes agent requests
slower.

## Implications

- The profiles keep one `spec.draft_column_cost` for Qwen4-35B-A3B's two drafters: 0.2 is now measured for DFlash2 too
  (#973's second step). No drafter-scoped cost is needed.
- A DGX Spark's DFlash2 run under `dgx-spark` measures that profile with its backend switched, at a cost measured for
  both drafters.
- Making DFlash2 Qwen4-35B-A3B's drafter for agents would take a drafter whose drafts agent requests take more often,
  not a cost.

## Limits and unknowns

- Two starts a build, in one session whose starts moved 5% to 11%: differences under about 8% are not resolved, and the
  first start of a run is slow. An A/A run (the same arguments for both builds) would measure the order's effect.
- The 16 GB run is VOID by its own check (a CUDA context 2% smaller on one start); its figures are reported, not ruled on.
- One card, Windows, the trellis file. The NVFP4 file has no DFlash2 drafter (#852).
- With `--at-once 8` the bench could not build eight 8,192-token prompts ("the samples do not all diverge at the same
  token"), so the first token of 8 requests at once is missing; the writing measures are unaffected.

## Follow-ups

- #852 (DFlash2 for the NVFP4 file) and #877 (fewer launches in its round) are open; neither changes how often its
  drafts are taken.
