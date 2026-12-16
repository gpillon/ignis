# Qwen4-35B-A3B's MTP head drawing its drafts from its own distribution on lanes that sample commits about 16% more tokens a round on agent requests, and the chance a drawn draft states must not depend on the draft drawn

- Kind: experiment
- Status: current
- Observed: 2026-12-16
- Last verified: 2026-12-16
- Scope: the MTP head of Qwen4-35B-A3B's NVFP4 `.ignis` file at the `rtx5090` profile's settings (7 drafts, 8 rows, costs
  of 0.2 a column and a chain step), requests at temperature 1, top-p 0.95 and top-k 20, every expert on the card,
  RTX 5090, Windows, ignis after `1c2fa7dee`, the last run with the head's four-bit copy (#977)
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/976, https://github.com/gpillon/ignis/issues/975,
  [the sampled draft on the 27B](2026-11-13-the-sampled-draft-served-on-the-27b.md),
  [the chain step on a four-bit copy](2026-12-16-qwen4-35b-a3bs-mtp-head-drafts-from-a-four-bit-copy-of-its-draft-vocabulary.md),
  [the head's draft length](2026-12-14-qwen4-35b-a3bs-updated-mtp-head-and-its-draft-length.md),
  [ADR 0090](../adr/0090-the-27bs-sampled-lanes-draw-their-drafts-and-take-them-by-an-accept-of-ignis-s-own.md),
  [ADR 0112](../adr/0112-qwen4-35b-a3bs-dflash2-lanes-verify-the-drafts-that-pay-by-the-chance-the-drafter-states-and-the-measured-cost-of-a-column.md)
- Superseded by: none
- Summary: At temperature 1 the head's drafts drawn from its own distribution commit 16% more tokens a round on agent requests and write 8% faster on the RTX 5090; a drawn draft's stated chance must not read the draft drawn.

## Question

At a temperature above 0 the head proposed its best token and the round took it with the model's probability of it
(the fixed draft). The 27B's DFlash2 draws its drafts from its own distribution q and takes draft d with probability
min(1, p(d)/q(d)), drawing from max(p - q, 0) on a refusal (the sampled draft, ADR 0090). What would that bring
Qwen4-35B-A3B's MTP head, at which q, and what should its draft length read as a drawn draft's chance? The ticket's
gate was 4% more tokens a round, priced before anything was built.

## Evidence

### Priced on recorded text

A throwaway seam, not kept in the tree, made the head score the tokens a recorded text goes on with. For each text (the
prompts of recorded agent requests, cut to at most 24,000 tokens), the model sampled 220 tokens, then a forced walk
read, with the round's anchor at every one of them, the model's 20 best logits at each column and the head's 16 best
at each draft of the next 7. From those, the expected tokens of a round under either rule are exact sums over p and q;
a walk over the text, round by round with the length rule as it runs (`DraftLength::allot`, the chain stop), gives
tokens a round where rounds start where they really do. An average over all anchors overstates the fixed draft, for
rounds start more often than that after a refusal, where the head is unsure. The time of a round was modelled as 2.6 ms
+ 0.5 a verified row + 0.28 a chain step. 95% intervals resample the texts.

11 agent texts, 1,888 anchors; the fixed draft commits 3.196 tokens a round at 2.78 drafts, 0.789 of them taken:

| q: temperature, the chance a draft states | tokens a round | drafts | taken | modelled tok/s |
|---|---|---|---|---|
| 0.70 T, the head's best's share | +4.5% (+3.2 to +5.9) | 2.82 | 0.830 | +3.9% |
| 0.85 T, the same | +5.3% (+3.9 to +6.9) | 2.83 | 0.835 | +4.6% |
| 1.00 T, the same | +5.6% (+4.1 to +7.3) | 2.84 | 0.837 | +4.8% |
| 1.00 T, top-p 1, the same | +5.1% (+3.6 to +6.8) | 2.84 | 0.832 | +4.3% |
| 1.00 T, the largest q | +7.8% (+6.1 to +9.3) | 2.95 | 0.828 | +5.3% |
| 1.00 T, the share to the power 0.7 | +11.1% (+9.1 to +12.9) | 3.12 | 0.818 | +6.2% |
| **1.00 T, the share's square root** | **+17.1%** (+14.0 to +19.9) | 3.49 | 0.787 | **+6.5%** (+4.8 to +8.2) |
| the fixed draft at costs of 0.12 | +8.4% (+6.1 to +10.4) | 3.38 | 0.728 | -0.3% (-1.8 to +1.3) |

Top-p is 0.95 where not named. The last row says that longer rounds alone bring nothing: the fixed draft's extra tokens
cost their time.

**Where the gain is.** A drawn draft is taken with probability sum min(p, q), which is far above the head's best's share
where the head hesitates: 0.62 where the largest q is 0.25, 0.69 at 0.45, 0.76 at 0.85, 0.97 at 0.99. The head's own
share therefore stops the chain too early; its square root lies near those figures.

### The length must not read the draft drawn

A column the round does not verify emits a draw from p. If whether column j is verified depends on the draft drawn at j
(its q(d), or an acceptance chance that reads d), the drafts kept are not distributed as q, and the text is not
distributed as p. An exact enumeration over a three-token model and head (`sampled_chain_length` in
`crates/core/tests/core_cpu/`) is within 1e-12 of the target with a chance that is a function of q, at costs of 0 to
0.7, and off by more than 0.01 of probability with q(d) as the chance. The rule's window at j reads the chances of
drafts 1 to j alone (its increments never grow), and the chance of draft j is a function of the drafts before it, so
the head's share, or any function of it, is safe.

### Built and run

The round as it is built (`kernel/src/flash_next/sampled_chain.h`): q at 0.9 T and top-p 0.95 (the server's defaults,
between the priced 0.85 and 1.0), the square root as the chance. The engine wrote the same prompts under
`spec.draft_rule` `fixed` and `sampled`, same seeds, up to the end of turn:

| run | requests at once | tokens a round | tok/s | drafts a round |
|---|---|---|---|---|
| agent requests, 12 texts x 2 seeds, 256 tokens, as it ships (drawn from the four-bit copy's candidates, #977) | 1 | 3.057 to 3.539, **+15.8%** (+8.2 to +24.5) | 516 to 557, **+8.1%** (+3.7 to +12.7) | 2.67 to 3.32 |
| code, chat and prose, 4 texts x 2 seeds, 256 tokens, the same build | 1 | 2.845 to 3.109, +9.3% (+3.7 to +19.8) | 496 to 517, +4.1% (-0.4 to +11.1) | 2.61 to 3.14 |
| agent requests, 12 texts x 3 seeds, 256 tokens, drawn from the FP8 list's 16 best, before #977 | 1 | 2.998 to 3.596, +19.9% (+9.9 to +31.3) | 484 to 523, +8.2% (+1.9 to +15.3) | 2.64 to 3.35 |
| code, chat and prose, 6 texts x 3 seeds, 400 tokens, the same earlier build | 1 | 3.320 to 3.948, +18.9% (+8.2 to +26.4) | 536 to 565, +5.3% (-0.8 to +9.9) | 3.03 to 3.85 |
| agent requests, 6 pairs, 256 tokens, the same earlier build | 2 | 2.613 to 3.113, +19.1% (+9.3 to +28.1) | 638 to 713, +11.9% (+3.6 to +19.2) | 2.38 to 2.76 |

The texts go their own way after the first draw that differs, so two seeds of one rule are as far apart as the two
builds. The earlier build ran the candidates, the draw and the chance in three launches more a chain step, which cost a
greedy request 1.9% of its speed; they run in the launches that find the head's best since, and the greedy cost was
not measured again.

`qwen4_sampled_draft_gpu` holds the same rounds to the target: 3,834 sampled tokens in four runs of the last build, each in the support of
the distribution its round's logits give, their count of first choices and their surprise within 2.2 standard deviations
of what that distribution says; a greedy lane's tokens, drafts and chances are the fixed draft's.

### Served

One request at a time, the two builds alternated A B B A, medians: 8 runs of each fixture a build (the
structured text at temperature 0, conversation and prose at 0.6) and recorded agent requests (temperature 0, and
temperature 1 at top-p 0.95 and top-k 20), the latter over three seeds: #977's build before and this change after:

| text | before, tok/s | after | a round, ms | after |
|---|--:|--:|--:|--:|
| agent requests, temperature 1 | 624 | 692 | 4.97 | 5.21 |
| agent requests, temperature 0 | 749 | 755 | 5.02 | 4.98 |
| structured | 979 | 977 | 7.78 | 7.79 |
| conversation | 527 | 533 | 4.93 | 5.34 |
| prose | 420 | 404 | 4.56 | 4.91 |

At temperature 1 the agent requests commit 3.61 tokens a round where they committed 3.10. Conversation and prose are one
text a build here. On nine prompts (three each of prose, chat and code, one prose and one chat in Italian) by three
seeds, up to 500 tokens, `fixed` to `sampled` on this build: prose 431 to 437 tok/s at temperature 0.6 and 428 to 435 at
1, chat 476 to 466 and 456 to 465, code 527 to 537 and 491 to 537; two requests at once at temperature 1, 648 to 664
together, four 870 to 883.

## Finding

- Observed: drawing the head's drafts commits 16 to 20% more tokens a round on agent requests and writes them about 8%
  faster; on chat, code and prose it commits 9 to 19% more, a gain in speed the runs do not resolve from none.
- Observed: the temperature of q hardly matters between 0.7 T and 1.0 T; the chance the length rule reads does.
- Observed: the speed gains less than the tokens a round do, for the rounds are longer: each verifies more drafts.
- Inferred: the chance has to be a function of q's source alone, or the text leaves the target's distribution; the
  enumeration shows the failure, and no test of a served text would have at the size of the effect.

## Implications

- `spec.draft_rule`, whose default is `sampled`, counts on Qwen4-35B-A3B's MTP head from 0.12.0, with the drafter's
  temperature factor and top-p beside it.
- Any change to the draft length of a lane that samples must keep its chances free of the draft drawn. The measured
  rounds' tables (`draft_round_costs`) are not unimodal in the window, so a lane priced with them would read later
  chances: the head does not use them.

## Limits and unknowns

- The speeds are the engine's, one or two requests on the RTX 5090, but for the served section's.
- The modelled gain of the square root over the share to the 0.7 (+6.5% against +6.2%) is inside the noise, and on the
  three other texts priced (code, chat) neither was resolved from the plain share.
- The costs of 0.2 were tuned at temperature 0 for the fixed draft; they were not tuned again for drawn drafts.
- Other temperatures, top-p and top-k, penalties and grammars were not priced. The text is the target's at any of them.
- Flash-Next's head, which has no draft vocabulary, and DFlash2 on this model draft the fixed draft as before.
- Whether the four-bit copy's candidates (those near its best, at most 16) take fewer drafts than the FP8 list's 16 best
  was not resolved: 15.8% against 20.8% on the same texts and seeds, inside either's interval.
- A head with no four-bit copy (the six-bit form of older cards) draws from its list's 16 best, as the earlier build;
  that path is held by its kernel test alone. The other cards were not measured.

## Follow-ups

- The costs of a column and a chain step for lanes that sample.
