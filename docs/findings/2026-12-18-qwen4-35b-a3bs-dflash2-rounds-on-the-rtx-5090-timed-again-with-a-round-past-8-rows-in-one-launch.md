# Qwen4-35B-A3B's DFlash2 rounds on the RTX 5090, timed again with a round past 8 rows in one launch: the first window past 8 rows adds 1.4 to 2.4 ms where it added 3.3 to 4.1, and a 16-row budget now writes code 19% faster at four requests

- Kind: experiment
- Status: current
- Observed: 2026-12-18
- Last verified: 2026-12-18
- Scope: core / the times `spec.draft_round_costs: rtx5090` prices a DFlash2 round at
  (`RoundCosts::QWEN4_DFLASH2_RTX5090`, `crates/core/src/draft_length.rs`)
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/984,
  [ADR 0112](../adr/0112-qwen4-35b-a3bs-dflash2-lanes-verify-the-drafts-that-pay-by-the-chance-the-drafter-states-and-the-measured-cost-of-a-column.md),
  [the round's cost by rows across lanes](2026-12-06-qwen4-35b-a3bs-dflash2-round-cost-by-rows-across-lanes.md)
- Superseded by: none
- Summary: DFlash2 round times on the RTX 5090 read again: past 8 rows 13 to 20% below the old table, the first window past them still +1.4 to 2.4 ms; served at 16 rows the new table +0 to 3.5%, and 16 rows beat 8 by 19 to 21% at four requests on code

## Question

The table that prices a DFlash2 round under `spec.draft_round_costs: rtx5090` was timed when a round past 8 rows ran in
launches of 8. Since #983 and #986 such a round reads its dense FP8 matrices, its mixes and its experts once. What does
a round cost now, does the new table serve faster than the old, and is a table by lanes still the rule to price it by?

## Evidence

**Round times.** `qwen4_dflash2_round_costs <out> --budgets 8,16 --tokens 128 --shaped` on the RTX 5090, trellis file,
under the GPU lock with no build on the host: five passes, the median of each window's rounds with the drafter that
hands no draft (every lane in every round), then the median of the five. Three passes ran on `main`'s kernels and two
on #985's, which the kernel bench holds within 0.1% of them. Four passes are within about 2% of the median at every
window; one had two windows 9 and 14% up and six more 2 to 4%.

| ms a round | 1 draft | 2 | 3 | 4 | 5 | 6 | 7 |
|---|--:|--:|--:|--:|--:|--:|--:|
| one lane | 5.44 | 5.92 | 6.30 | 6.78 | 7.11 | 7.47 | 7.71 |
| two lanes | 6.81 | 7.65 | 8.49 | **9.84** | 10.14 | 10.35 | 10.81 |
| three lanes | 7.93 | **10.28** | 10.83 | 11.28 | | | |
| four lanes | 9.44 | **11.59** | 12.23 | | | | |

In bold, the first window past 8 rows. Against the table it replaces: within 8 rows 0 to 6% more (5.14 to 5.44 at one
lane and one draft, 9.40 to 9.44 at four), past 8 rows 13 to 20% less (two lanes at 7 drafts 13.46 to 10.81, three at 4
13.92 to 11.28, four at 3 14.83 to 12.23). Speculation off: 3.77, 4.42, 5.13 and 5.79 ms at one to four lanes.

**The step is still there.** Two lanes from 3 drafts to 4 (8 rows to 10): 1.36 ms where launches of 8 took 3.32. Three
lanes from 1 draft to 2 (6 rows to 9): 2.35 ms, from 3.93. Four lanes from 1 to 2 (8 rows to 12): 2.15 ms, from 4.15.
Those windows add 2, 3 and 4 rows: net of what as many rows cost within 8 (about 0.42 ms each), the step is about 0.5,
1.1 and 0.5 ms. Past it a row costs 0.11 to 0.23 ms, where within 8 rows it costs 0.24 to 0.48.

**Rows alone do not give the time.** At 12 rows a round takes 10.14 ms at two lanes, 10.83 at three and 11.59 at four;
at 16 rows 10.81 at two lanes and 12.23 at four.

**Served.** `ignis-server` with DFlash2 at 7 drafts, 8 lanes loaded, context 131,072, no config file, each arm started
twice in alternation, 900-token answers, the tokens a second of all requests over the window where all write; `code` is
greedy, `sampled` at temperature 1. Old and new table at a 16-row budget, and the new build at the default 8:

| tok/s (two starts) | old table, 16 rows | new table, 16 rows | 8 rows |
|---|--:|--:|--:|
| trellis, code, 2 requests | 776 (761, 790) | 792 (789, 796) | 757 |
| trellis, code, 4 | 1035 (1032, 1038) | 1055 (1044, 1065) | 887 |
| trellis, sampled, 2 | 534 (547, 522) | 553 (569, 538) | 567 |
| trellis, sampled, 4 | 737 (739, 734) | 744 (740, 748) | 747 |
| NVFP4, code, 2 | 784 (782, 786) | 794 (796, 791) | 796 |
| NVFP4, code, 4 | 1082 (1071, 1092) | 1083 (1083, 1082) | 895 |
| NVFP4, sampled, 2 | 574 (573, 575) | 585 (574, 596) | 613 |
| NVFP4, sampled, 4 | 779 (788, 770) | 792 (807, 776) | 768 |

The new table verifies more drafts a round (code, two requests: 5.4 a round against 3.8; sampled, four: 2.8 against
1.4). On the NVFP4 file, `draft_round_costs: linear` at a 16-row budget with the default `draft_length_rows: 8`, which
stays within 8 rows up to four requests: 748, 834, 589 and 731 tok/s in the table's order.

The column cost let past 8 rows (`draft_round_costs: linear`, `draft_rows: 16`, `draft_length_rows: 16`) against the
new table at the same budget, a later session, two starts an arm, tok/s (drafts a round):

| File, text, requests | column cost | table | table against it |
|---|--:|--:|--:|
| trellis, code, 2 | 773 (3.0) | 798 (5.4) | +3.2% |
| trellis, code, 4 | 890 (1.3) | 1054 (3.2) | +18.4% |
| trellis, sampled, 2 | 546 (1.9) | 531 (3.6) | -2.8% |
| trellis, sampled, 4 | 711 (1.0) | 753 (2.8) | +5.9% |
| NVFP4, code, 2 | 764 (2.9) | 789 (5.3) | +3.3% |
| NVFP4, code, 4 | 892 (1.3) | 1095 (3.2) | +22.8% |
| NVFP4, sampled, 2 | 565 (1.8) | 550 (3.7) | -2.6% |
| NVFP4, sampled, 4 | 728 (1.0) | 797 (2.8) | +9.5% |

Allowed 16 rows, the column cost (the load's default, with the host's settings file as it stood) still verifies 1.0
to 3.0 drafts a round, about what 8 rows leave it; why it prices the further drafts out was not looked into.

## Finding

- Past 8 rows a DFlash2 round costs 13 to 20% less than the table said, and the table now holds the times above.
- Served, the new table is 0 to 3.5% ahead of the old in all eight cells, which two starts an arm do not tell from
  nothing cell by cell (starts differ by up to 6%).
- A 16-row budget is no longer slower than 8, as 0.11.3's release check found it in launches of 8: with four requests
  writing code it is 19% faster on the trellis file and 21% on the NVFP4 one, with two it is level to 5% faster, and on
  sampled text it is between 4.5% slower (two requests, NVFP4) and 3% faster.
- A table by lanes is still the rule. Served at the same 16 rows, the column cost writes code 18 to 23% slower than the
  table at four requests and 3% slower at two, sampled text 6 to 10% slower at four and 3% faster at two (within what
  two starts tell apart). The first window past 8 rows still adds 1.4 to 2.4 ms, and at the same rows a round of four
  lanes takes 1.4 ms more than one of two, which a price by the rows alone cannot see.

## Implications

- `RoundCosts::QWEN4_DFLASH2_RTX5090` holds these times, and the draft length's worked choices in its tests moved with
  them: two lanes at even chances of 0.8 verify 7 drafts each where they verified 3.
- The default row budget of DFlash2 stays 8. Moving it to 16 is the owner's call: it loses up to 4.5% on sampled text
  at two requests, and one, three and five to eight requests were not served at it, nor the memory it takes read.

## Limits and unknowns

- One, three and five to eight requests were not served; a round of five lanes or more is priced by the column cost.
- The times are the trellis file's. The tool's own load of the NVFP4 file is not the served one (speculation off takes
  4.7 ms at one lane and 18.5 at four there), so its rounds were not used; the served arms ran both files.
- RTX 5090 only. No other card has a table.

## Follow-ups

- DFlash2's default row budget, served at every request count: https://github.com/gpillon/ignis/issues/988.
