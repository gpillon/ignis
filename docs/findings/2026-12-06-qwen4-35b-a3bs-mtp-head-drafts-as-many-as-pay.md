# Qwen4-35B-A3B's MTP head drafts as many as pay: its stages on the RTX 5090, its stated chance, a chain that stops on the device, and an alignment whose layer runs on the last committed column

- Kind: experiment
- Status: current
- Observed: 2026-12-06
- Last verified: 2026-12-06
- Scope: kernel / the MTP head's drafting on Flash-Next's program (`flash_next/speculative.cu`, `flash_next/mtp.cu`,
  `flash_next/draft_vocab.cu`, `flash_next/verify.cu`) and its rule (`crates/core/src/speculation.rs`,
  `crates/core/src/draft_length.rs`)
- Topic: flash-next
- Related: [GitHub #833](https://github.com/gpillon/ignis/issues/833), [GitHub #810](https://github.com/gpillon/ignis/issues/810),
  [ADR 0112](../adr/0112-qwen4-35b-a3bs-dflash2-lanes-verify-the-drafts-that-pay-by-the-chance-the-drafter-states-and-the-measured-cost-of-a-column.md),
  [ADR 0110](../adr/0110-qwen4-35b-a3b-has-two-drafters-its-mtp-head-by-default-which-the-recorded-agent-requests-chose.md),
  [ADR 0056](../adr/0056-speculation-past-eight-verify-rows-is-numerically-equivalent.md)
- Superseded by: none
- Summary: RTX 5090, Qwen4-35B-A3B's MTP head: a column 0.109 and a chain step 0.066 of a 1-draft round; 3 drafts a round -6.6%, a chain stopped where a draft stops paying +1.7% (replay), the other engine's cut -0.3%; a lighter alignment, same drafts

## Question

#833: the MTP head is Qwen4-35B-A3B's default drafter, and it verified 2 drafts every round, aligned its layer and
head over every column of a verify round, and ran its own experts on the trunk's route. What does each stage cost,
how does the other open-source engine of #810 draft with the same head, and what makes each cheaper?

## Evidence

**The stages.** The release server of 810-integration with #829's two parts (278b6112), under
`nsys profile --trace=cuda --cuda-graph-trace=node`, `--profile rtx5090`, hq-e8-2b, the six greedy 256-token
requests of #829's capture (code, conversation, Italian, JSON, German, Japanese), one at a time unless said. Graph
spans (inflated by the node trace, about 1.33 times an untraced round) and kernel sums of the commit graph:

| arm | verify pass span (us) | commit span (us) | tokens a round | span a token (us) |
|---|--:|--:|--:|--:|
| no drafting (plain rounds) | 3,280 | - | 1.00 | 3,280 |
| 1 draft (2 columns) | 3,843 | 332 | 1.76 | 2,372 |
| 2 drafts (3 columns, rtx5090's window) | 4,309 | 595 | 2.10 | 2,335 |
| 3 drafts (4 columns) | 4,751 | 922 | 2.17 | 2,614 |
| 2 drafts, two requests at once | 5,600 | 782 | 3.91 for two lanes | - |

So a verified column costs about 455 us of span and a chain step about 275, 0.109 and 0.066 of a round with one
draft. At 2 drafts, one lane, the commit's kernels sum to 52 us of fold, 299 of alignment (the head's draft
vocabulary over 3 rows 105.6, the head's routed experts 38.5, its dense FP8 linears 52.8, of which `fc_hidden` over
its 12 stacks 16.4 on the FP8 linear's tiled route since #822, 61 before; hyper-connections 30.6; attention 37.7),
239 a chain step (head 102, experts 24.5) and 10 of restore; at two requests the alignment is 356 (experts 55.9 over
6 rows). The head's experts in drafting run the trunk's decode route; no f16 route is pinned for them on this branch
(that pin was #825's, unmerged, and only for the head's prompt entries).

**The other engine, read in its source** (its Qwen4 path; nothing taken but the ideas): its MTP head states the
probability of its argmax over its draft vocabulary and drafts one more while the product of its drafts'
acceptances, read from a table by probability bin, stays at or above 0.35 (lowered per request as its drafts beat
the table), up to 7; its chain is one CUDA graph whose further steps are conditional nodes, the device applying the
same rule; after a verify round it catches the layer's keys and values up over the window and runs the layer and the
head on the last accepted row only; its head's experts are 2-bit and resident.

**The head's stated chance.** Its pick's softmax share of the rows the draft vocabulary scored. On 16 texts (the G1
prompts, four reference windows, eight dump texts), hq-e8-2b, one lane, every one of 3 drafts verified, 1,697 rounds
(`qwen4_mtp_lengths`): the first draft is taken about as often as its chance says (0.80 overall), the second and
third less than theirs (0.53 and 0.37 overall; a second draft stated at 0.95-0.99 taken 0.78 of the time). The
drafts all taken: 0.80 the first, 0.43 the first two, 0.13 all three on chat and code, 0.22 on prose.

**Replayed** on those rounds at the costs above (a round's tokens min(accepted, verified) + 1; untimed):

| how many the head drafts and verifies | tokens a second against 2 every round |
|---|--:|
| 3 every round | -6.6% |
| 1 every round | -4.7% |
| 2, verifying 1-2 by #829's rule | +0.9% |
| 3, verifying 1-3 by #829's rule | -2.2% |
| the other engine's cut (0.35; 0.25), up to 2 drafts | -0.3%; +0.4% |
| the other engine's cut (0.35; 0.25), up to 3 drafts | -0.6%; -0.3% |
| one more while it pays for its column and its step, verifying by #829's rule, up to 2: deciding at the shipped costs (column 0.075, step 0.066); at the head's own column (0.109) | +1.65%; +1.84% |
| the same, up to 3 | +1.58%; +1.94% |

The other engine's cut reads no cost: on this head, whose first drafts are taken 80% of the time, it cuts drafts
that pay. A rule from the costs (one more while p q C > (column + step) E, p the chance all drafts so far are taken,
q the latest's chance, E their tokens and C their round's time) stops the chain where the second draft would not
pay and keeps it where it does.

**Both rules run.** The same 16 texts written by the built rules (`qwen4_mtp_lengths`, hq-e8-2b, one lane, 256
tokens each), the chain stopped on the device:

| rule, up to | tokens a round | drafts verified a round | rounds handing on one draft / two / three |
|---|--:|--:|--:|
| the costs' (0.075, 0.066), 2 | 2.267 | 1.75 | 444 / 1,363 / - |
| the other engine's cut (0.35), 2 | 2.209 | 1.75 | 459 / 1,395 / - |
| the costs', 3 | 2.315 | 1.98 | 487 / 822 / 460 |
| the other engine's cut, 3 | 2.136 | 2.00 | 550 / 804 / 564 |

At the same drafts verified and chain steps a round the costs' rule commits 2.6% more tokens a round than the cut up
to 2 drafts, and 8.4% more up to 3, where the cut drafts a third that is seldom taken.

**The alignment.** Every column's entry must write the head's attention section, so the attention runs on every
column; past it only the lane's last committed column is read (its S' and first draft). Running the MoE sublayer and
the head on that column alone, where the alignment has at most 8 rows (the decode routes' rows, every op past the
attention row for row the same there), handed back the same texts and drafts, bit for bit, as the base build on
the 16 texts at one, two and three lanes in BF16 KV and one lane under hq-e8-2b (`qwen4_mtp_lengths` digests). Chunking
`fc_hidden`'s 12 stacks into GEMV calls would take 16.4 to about 8 us and move the drafts' bits: not done.

**After** (the release server of 0cf8126f, the same capture with the chain stop off so that no conditional node is
traced; nsys's node trace stalled a start whose commit graphs hold them, which start and serve in 15 s without the
profiler): the alignment 280.1 us (298.8 before: the head over one row 101.2, its experts 25.9, its
hyper-connections 24.5) and a chain step 237.1 (238.7), each with the head's chance pass, 4.6 us a step (14.2 in its
first form); the commit graph spans 578 us (595). The head stays 2.10 tokens a round with the chain stop off. Served
without the profiler, three greedy requests of 256 tokens: 365 verify rounds and 650 drafts verified with the chain
stop and the rule, against 360 and 710 before, 403 and 408 drafts taken; the whole n-gram table in RAM in both
(`ignis.ngram.hot_rows` `whole_table`).

## Conclusions

- The head's cost a round is mostly its verified columns (0.109 of a 1-draft round each) and chain steps (0.066):
  a third draft every round loses 6.6%, and the rule that pays is the one that reads both costs.
- Stopping the chain on the device, the other engine's mechanism, with a rule from the measured costs is the head's
  draft count: about 1.7% over 2 drafts every round, replayed at the shipped costs (the column cost DFlash2's
  0.075, where the head's own measures 0.109 and would give 1.8%); the window stays 2 (3 is not faster).
- The other engine's binned cut is no better than today on this head; it stays a measurement's arm.
- The alignment's layer past the attention on the last committed column keeps the drafts bit for bit and takes
  about 23 us off a one-lane alignment (18.7 with the chance pass it now pays); the head's experts gain that much
  (38.5 to 25.9 us) and no more without a new expert format.
- A served build whose commit graphs hold conditional nodes is profiled with `--spec-draft-column-cost 0` (no
  chain stop) or a graph-level trace: the node trace stalled its start.
- Not adopted: the head's experts on 2 bits (the other engine's): a new conversion of the head whose cost in
  accepted drafts is unmeasured. Its ceiling is the head's routed experts' whole kernel time, 63 us of a 2-draft
  round's commit at one lane (38.5 in the alignment, 24.5 in the chain step) before this change; fewer bits take
  less than that, since the decode kernel's time is its units' work, not its bytes (#824). A decision for the owner.

## Not verified

- Served speed: #811's command on the release pair (`.scratch/810/exes/833-0-278b6112.exe` and the after build).
- The head's chain stop timed untraced; the replay assumes a skipped step and column save what they cost traced.
- Flash-Next's real artifact: the gathered alignment is on there (its device code changed; same bits by
  construction, held on Qwen4-35B-A3B only); the rule and the chain stop are not (its head states no chance).
- The served rounds' time: the counters above are untimed; #811's command on the release pair decides.

## Raw material

`.scratch/833/` in the worktree that ran them: `design.md`, `mtp_stages.py`, `replay.py`, `nsys-0/`, `nsys-2/` (trace CSVs only;
the captures, which embed the environment, deleted), `calib-1/`, `calib-3/`, `start-*/`, `../baseline/833/`.
