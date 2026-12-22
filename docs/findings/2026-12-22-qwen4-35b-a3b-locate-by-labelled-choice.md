# Qwen4-35B-A3B answers a `locate` by a labelled `choice` over every segment, up to the number of segments at which it holds the 27B's bars

- Kind: experiment
- Status: current
- Observed: 2026-12-22
- Last verified: 2026-12-22
- Scope: serving / `/v1/decide` `locate` on Qwen4-35B-A3B by `choice`, the shortlist's last labelled `choice` alone over every
  segment, on its trellis and NVFP4 files on the RTX 5090; sets F, R3, P3 and J3; tools / `choice_ladder.py`
- Topic: decide-locate
- Related: [GitHub #1009](https://github.com/gpillon/ignis/issues/1009), [GitHub #997](https://github.com/gpillon/ignis/issues/997),
  [GitHub #992](https://github.com/gpillon/ignis/issues/992), [ADR 0042](../adr/0042-locate-copies-over-a-folded-state.md),
  [the shortlist's acceptance](2026-09-28-locate-shortlist-acceptance-partial.md),
  [locate through `/v1/decide`](2026-09-27-locate-through-decide.md),
  [the zero-decode exploration](2026-09-28-zero-decode-locate-exploration.md),
  [`tools/locate-sets/choice_ladder.py`](../../tools/locate-sets/choice_ladder.py)
- Superseded by: none
- Summary: Registered before the runs: the labelled `choice` is served up to the most segments at which it holds spec 22's floors on sets F, R3, P3 and J3 on both of Qwen4-35B-A3B's files; under 16, not at all.

## Question

On the 27B a `locate` is answered by calibrated attention heads: they vote,
or they narrow a long text to sixteen candidates that a labelled `choice`
decides (ADR 0042). Qwen4-35B-A3B has no calibrated heads (GitHub #992
studies them), so `/v1/decide` refused its `locate`. The shortlist's last
step needs no head: the candidates labelled in the evidence, one `choice`
over them, the same `choice` with a "none" option and, for a log, a yes/no
(spec 22 § Not found). Asked over every segment of the evidence, with
nothing before it to narrow the text, how often is it right on this model,
by the number of segments it chooses among, and up to how many does it
hold the bar the 27B's `locate` was admitted on? The exploration on the 27B
saw the same `choice` read 93-98% among sixteen near-duplicates and 80-88%
among 64 or 256: a reader of short lists.

### The bars, the sets and the rule, registered before any run

This section is committed before the first question was asked on this
model, and is not changed after.

- **The sets** are the ones the 27B's `locate` was admitted on, none ever
  asked on Qwen4-35B-A3B: set F (spec 18 phase B's acceptance and spec 22's
  rule 11: 240 questions, 201 present), and spec 22's acceptance sets R3
  (real logs: 120 present, 120 with the target line removed, 42 authored
  absent), P3 (prose: 108 present) with its absent set P3abs (72 with the
  gold paragraphs removed, 12 from another window) and J3 (records: 90
  present, 18 absent). Manifest sha256 (R3's, P3's, P3abs's and J3's as
  spec 22's banner registers them):
  F `389a8c2c7b3c5949d9194cd6bd604553ff2cc3c25c88527e277b0dd049dee550`,
  R3 `19ee6376a81567ec4c9b4955e762800d9fb3cc46118d1b1cc3f6a71897edc9a2`,
  P3 `34eea67ae01f7607834eed451c97927c85f3c2d8f0e90d4265d7d8f90ad1d721`,
  P3abs `e249c30a553b7420b02bf07fc2ddfeecd2a159c0ec76319cceeea27b92136cff`,
  J3 `a8f7d66f3beda649c7e00cf5c82c7abef712c8d3dfece56428b1e2186d956481`.
- **The request** is a caller's: the evidence as the `state`, one `locate`
  with the instruction as written and no other field. On this model that is
  `kind: auto`, `method: choice`, `compression: none`.
- **The ladder.** A rung is a number of candidates, the segments the
  `choice` labels: a target's lines or elements with content, and for prose
  not its `# ` titles. The rungs are 4, 8, 16, 32, 64, 128, 256 and 623
  (with "none", the 624 labels this model's tokenizer writes as one token).
  At each rung every question whose state holds that many candidates is asked
  over a window of that many consecutive candidates of its state, holding its
  target at a position drawn uniformly (a target drawn among a prose
  question's gold sentences); an absent question's window is drawn around a
  candidate drawn uniformly, an R3 target-removed question's around the
  removed line, at its present twin's position. A text's window opens on the
  first line with content after the previous candidate, a prose paragraph's
  title with it. Seed 1009 per question and rung (`choice_ladder.py build`).
- **Scoring**, spec 22's: a present question is **right** when the answer
  names a target and `found` is at least 0.5; an absent one is **flagged**
  when `found` is under 0.5; a refusal or an error is neither.
- **The floors**, spec 22's, each judged at every rung on that rung's
  questions, and not judged where fewer than 10 are asked:

  | Rule | Set | Floor |
  |---|---|---|
  | 1 logs right | R3 present | 85% |
  | 4 prose right | P3 present | 85% |
  | 5 records right | J3 present | 90% |
  | 6 logs: found kept / target-removed flagged / authored flagged | R3 | 95% / 60% / 65% |
  | 7 prose: found kept / gold-removed flagged / other-window flagged | P3, P3abs | 95% / 50% / 90% |
  | 8 records: found kept / absent flagged | J3 | 95% / 90% |
  | 11 short states right: logs / records / prose | F present | 39/43, 44/46, 56/67 as rates |

  "Found kept" counts the present questions whose pick is a target.
  Not carried, because nothing here can move them: rule 2 (the heads' part),
  3 (the heads' latency), 4's paragraph pointer F1, 9 (`auto`, reported),
  10 (the vote). P3's ~1M windows are judged with the rest, and J3's
  10,000-record arrays with its others: a window removes the length that set
  them apart.
- **The rule.** For each file the supported number of segments is the
  largest rung at which that rung and every rung below it hold every judged
  floor. The rungs are asked from the smallest up, and the first rung that
  fails ends the climb. The served limit, the default of
  `decide.locate_choice_segments`, is the smaller of the two files'. Under
  16 on either file, the number of candidates the 27B's shortlist hands its
  last `choice`, the fork misses: nothing is served and the figures are
  reported.
- **The run**: both files on the RTX 5090, each question through the
  server's own route in the process (`main`'s load under `--profile
  rtx5090`, no drafter), one `locate` per request, one after another;
  `choice_ladder.py judge` applies the rule.

## Evidence

The runs follow the commit of the section above.

## Finding

After the runs.

## Implications

After the runs.

## Limits and unknowns

After the runs.

## Follow-ups

After the runs.
