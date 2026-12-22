# Qwen4-35B-A3B's labelled `choice` over every segment misses the 27B's `locate` bars from four segments: its picks hold, its `found` does not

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
- Summary: RTX 5090, trellis file: over windows of 4 to 64 segments the labelled `choice` misses spec 22's floors at every rung, prose from 4 (right 56/108, `found` rejecting right picks); logs alone hold to 32. Not served.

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

- **The run**: 2026-12-22, the trellis file
  (`qwen4_35b_a3b_trellis_3p0-v2.ninfer`, 624 one-token labels) on the RTX
  5090, the method as committed on branch
  `prototype/997-1009-choice-unserved` (464f5a9e6, whose code the measured
  binary was built from), rungs 4 to 64 in one hold of 13.4 minutes:
  `make gpu-run CMD='IGNIS_LOCATE_LADDER=<ladder> IGNIS_LOCATE_LADDER_RUNGS=4,8,16,32,64 IGNIS_LOCATE_LADDER_OUT=<answers> cargo test -p ignis-server --features cuda --test qwen4_locate_choice_ladder_gpu -- --ignored --nocapture'`,
  then `choice_ladder.py judge`. Every question was answered (no refusal, no
  error). The answers, the judge's report and the run's log are in the main
  checkout's `.scratch/997/wt-1009/1009/`; the ladder is `build`'s, seed 1009.
  The file is the `.ninfer` source the tests load (`IGNIS_QWEN4_DIR`), not the
  served container `qwen4_35b_a3b.ignis` that GitHub #992 and #993 dumped;
  the two files' weights were not compared, so a reading of #992's beside
  these figures is across two files.
- **Each rule, hits over questions** (the floors above; a miss in bold):

  | Rung | 1 R3 right | 6 R3 kept / removed / authored | 11 F logs | 5 J3 right | 8 J3 kept / absent | 11 F records | 4 P3 right | 7 P3 kept / gold-removed / other | 11 F prose |
  |---|---|---|---|---|---|---|---|---|---|
  | 4 | 119/120 | 119/120, 98/120, 42/42 | 67/67 | 86/90 | 86/88, 18/18 | 66/67 | **56/108** | **56/95**, 71/72, 12/12 | **24/67** |
  | 8 | 117/120 | 117/120, 100/120, 42/42 | 67/67 | 85/90 | **85/90**, 18/18 | **62/67** | **50/108** | **50/97**, 72/72, 12/12 | **33/66** |
  | 16 | 116/120 | 116/120, 101/120, 41/42 | 67/67 | **76/90** | **76/90**, 18/18 | **58/67** | **31/108** | **31/92**, 72/72, 12/12 | **23/65** |
  | 32 | 115/120 | 115/116, 101/120, 42/42 | 62/67 | 83/90 | 83/87, 18/18 | **41/43** | **46/108** | **46/77**, 55/72, 11/12 | **33/50** |
  | 64 | **93/120** | **93/100**, 107/120, 42/42 | **37/46** | **51/90** | **51/60**, 18/18 | **30/43** | **24/108** | **24/55**, 72/72, 12/12 | 1/2, not judged |

- **The pick**, the answer's segment or, under `found` 0.5, its ranking's
  first, over every present question of the kind (sets pooled), with `found`'s
  AUC between present and absent questions and the median time of a question
  (its three or two prefills):

  | Rung | logs: pick, AUC, ms | records: pick, AUC, ms | prose: pick, AUC, ms |
  |---|---|---|---|
  | 4 | 100%, 0.974, 84 | 98.7%, 1.000, 72 | 85.7%, 0.955, 70 |
  | 8 | 100%, 0.960, 112 | 100%, 0.999, 86 | 86.2%, 0.953, 79 |
  | 16 | 100%, 0.950, 170 | 100%, 0.998, 128 | 86.1%, 0.924, 101 |
  | 32 | 95.2%, 0.960, 306 | 97.7%, 0.994, 231 | 74.1%, 0.821, 146 |
  | 64 | 82.5%, 0.964, 647 | 70.7%, 0.970, 403 | 50.9%, 0.912, 269 |

- **Where `found` fails.** On records the lexical questions keep every right
  pick (80/80 at 4 and at 16); the paraphrased ones lose them to "none"
  (72 of 75 right picks kept at 4, 54 of 77 at 16): "Which employee works
  from the capital of New Zealand?" picks the Wellington record at 0.99999
  and answers "none" at 0.84 when "none" is offered (set F, 8 segments). On
  P3 "none" takes 39 of 95 right picks at 4 and 61 of 92 at 16, on both
  splits: a window of a few
  sentences holds one of a two-hop question's gold sentences, which helps
  answer it and answers nothing alone. Absent questions are flagged as
  spec 22 asks on every rung.
- **`auto`** reads a short window of a log as prose (216 of 362 log windows
  at 4, 101 at 16, 3 at 64), where `found` is the "none" step alone, without
  the yes/no; the log rules hold either way.

## Finding

Observed: on the trellis file the labelled `choice` over every segment holds
none of the rungs: prose misses rules 4, 7 and 11 from four segments, records
miss rules 8 and 11 from eight, logs miss from 64. By the rule registered
before the run there is no supported number of segments, which is under the
16 the fork asks: **the fork misses**, and `locate` stays refused on
Qwen4-35B-A3B.

What was promising, observed: the pick itself. Up to 16 segments it names the
target of every present log and record question (100%) and 86% of prose's,
in 70 to 170 ms; at 32 still 95% of logs and 98% of records. On logs every
rule holds at 4, 8, 16 and 32, `found` included (R3 115/120 right at 32,
every absent kind flagged above its floor). Inferred: what fails is the
"none" step that `found` rests on, which on this model answers "none" over a
right pick for a paraphrased record and for a sentence that only helps answer
a question; the absent questions it flags well (AUC 0.82 to 1.0).

## Implications

- Nothing is served: the method, its limit and its refusal stay on branch
  `prototype/997-1009-choice-unserved`, measured, for the owner.
- A design that held would be a new registration, not this one read again:
  a limit per kind (logs to 32 held every log rule), a `found` measured on
  this model's own "none" and yes/no, or no `found` where it fails. Each
  changes what a caller is told, and is the owner's to choose.
- For GitHub #992 and #1012: a last `choice` over sixteen candidates the
  heads hand it picks right on this model, on these windows, 100% for logs
  and records and 86% for prose; its `found` is the weak step.

## Limits and unknowns

- One file. The rule takes the smaller of the two files' limits, and the
  trellis file's is none, so the NVFP4 file was not run; nor were rungs 128,
  256 and 623, the climb ending at its first rung.
- The windows cut a prose question's paragraphs apart: at a few sentences the
  second gold sentence of a two-hop question is usually outside, which a
  caller's whole text would not do. The prose rules may read harder here than
  on a caller's text; the record paraphrase failures do not depend on it.
- The "none" and yes/no wordings are the 27B's, measured there and never
  tried on this model.
- The sets were built for the 27B and read by it before; none was ever
  asked on this model.

## Follow-ups

- [GitHub #1009](https://github.com/gpillon/ignis/issues/1009): the owner's
  decision on the miss and on what is worth registering again.
- [GitHub #992](https://github.com/gpillon/ignis/issues/992) compares the
  heads against these figures (the command and the files above).
