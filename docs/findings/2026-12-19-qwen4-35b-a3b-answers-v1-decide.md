# Qwen4-35B-A3B answers `/v1/decide`: its declared options hold the answer mass on both files, 128 and 130 of 144 authored decisions are right against the 27B's 139, and every constrained decode reads its evidence

- Kind: experiment
- Status: current
- Observed: 2026-12-19
- Last verified: 2026-12-19
- Scope: serving / `/v1/decide` on Qwen4-35B-A3B (`noul`, `choice`, `score`, `number`, `scalar`, `point` and `box` by the digit chain), its trellis and NVFP4 files on the RTX 5090; tests / `qwen4_decide_gpu`
- Topic: decide-options
- Related: [GitHub #990](https://github.com/gpillon/ignis/issues/990), [GitHub #561](https://github.com/gpillon/ignis/issues/561), [GitHub #462](https://github.com/gpillon/ignis/issues/462), [typed-option logit readout](2026-09-19-typed-option-logit-readout.md), [the evidence belongs in the system block](2026-09-20-the-evidence-belongs-in-the-system-block.md), [the decide regression sets under both exception weights](2026-11-18-the-decide-regression-sets-under-both-exception-weights.md), [ADR 0034](../adr/0034-the-leaf-answers-without-generating.md)
- Superseded by: none
- Summary: RTX 5090, Qwen4-35B-A3B through `/v1/decide`: 142 (trellis) and 136 (NVFP4) of 144 choices hold over 0.9995 of the mass, 128 and 130 are right, 27 of 27 numbers read, a decision takes 35 to 42 ms.

## Question

`/v1/decide` answered `model_unsupported` on Qwen4-35B-A3B, as on Flash-Next,
whose program it runs. Its questions read from the logits (`noul`, `choice`,
`score`) and its constrained decodes (`number`, `scalar`, a `point` or `box`
by the digit chain) need nothing that program lacks: the prefill hands over
the last position's logits and a round takes a permitted set. What was not
known is the model: whether its next-token mass sits on the answer labels the
endpoint assigns, how its answers compare with the 27B's on the same sets,
and whether its two drafters leave a constrained decode alone.

## Evidence

One GPU test, `crates/server/tests/qwen4_decide_gpu.rs`, on main 4d3d42f12
with the endpoint opened to the model, RTX 5090, Windows. Each run loads the
file the way `main` does, under `--profile rtx5090` with vision on, and asks
through the route:

```
IGNIS_GPU_PROFILE=1 [IGNIS_TEST_QWEN4_EXPERTS=nvfp4] cargo test -p ignis-server --features cuda --test qwen4_decide_gpu -- --ignored --nocapture --test-threads=1
```

The trellis file is the container of content hash `88a134e4d6ac1d5f`, the
NVFP4 one the `.ignis` file of content hash `a090c0140040e45d`. The raw lines
are in `.scratch/990/`.

**The 144 authored decisions as `choice` questions** (`fixtures/semif/`, three
options each, no drafter). The mass is `ignis_decision_answer_mass`, read off
the metrics listener around the set, so it is known by bucket.

| | Trellis | NVFP4 | 27B, served layout |
|---|---:|---:|---:|
| Right | 128 | 130 | 139 |
| Balanced accuracy | 0.896 | 0.908 | 0.963 |
| Mass above 0.9995 | 142 | 136 | median 0.9988 |
| Lowest mass bucket taken | 0.999 to 0.9995 (2) | 0.95 to 0.98 (1) | min 0.9596 |
| Top probability at least 0.9 | 133, of which 123 right | 121, of which 116 right | not read |
| One decision, median | 35 to 36 ms | 41 to 42 ms | 36.5 ms |

The 27B's column is [the earlier measurement](2026-09-20-the-evidence-belongs-in-the-system-block.md)
of the same rows on the same prompt layout, and its time
[the raw prefill's](2026-09-19-typed-option-logit-readout.md), without the
route around it. Qwen4-35B-A3B's times are whole requests through the router,
at a median of 146 prompt tokens. On a load that drafts with the MTP head the
same decision took 55 ms on the trellis file: the prefill also writes the
head's state.

The misses by the fixture's families: on the trellis file 12 candidate
selections, 2 evidence interpretations and 2 rule applications; on the NVFP4
one 7, 1 and 6.

**Wide option sets** (the support-desk taxonomy of
`classify_option_ceiling_gpu.rs`, 16 tickets, a ticket asked at a width that
holds its category). No decision at any width has half the mass or less off
the declared options:

| Options | Decisions | Trellis: above 0.9995, lowest | NVFP4: above 0.9995, lowest |
|---:|---:|---|---|
| 8 | 2 | 2 | 1, one in 0.999 to 0.9995 |
| 32 | 6 | 6 | 6 |
| 64 | 11 | 10, one in 0.998 to 0.999 | 9, one in 0.95 to 0.98 |
| 128 | 16 | 15, one in 0.999 to 0.9995 | 12, one in 0.98 to 0.99 |
| 192 | 16 | 15, one in 0.998 to 0.999 | 13, three in 0.999 to 0.9995 |
| 256 | 16 | 15, one in 0.99 to 0.995 | 12, one in 0.5 to 0.9 |

**The entailment set's twenty `noul` cases** (`fixtures/entailment/`): 17
labels of 20 on each file, and not the same 17. The logits, `ln(p/(1-p))`:

| Case | Label | Trellis | NVFP4 |
|---:|---|---:|---:|
| 1 | yes | +9.000 | +3.750 |
| 2 | no | -8.000 | -11.875 |
| 3 | yes | +4.375 | +4.375 |
| 4 | no | -11.375 | -13.000 |
| 5 | no | -10.875 | -12.500 |
| 6 | no | **+1.500** | 0.000 |
| 7 | no | -6.500 | -12.500 |
| 8 | no | **+2.750** | -1.125 |
| 9 | no | -9.625 | -7.625 |
| 10 | yes | +4.750 | +2.750 |
| 11 | no | -9.125 | -11.125 |
| 12 | yes | +7.125 | +4.375 |
| 13 | yes | **-2.000** | **-4.625** |
| 14 | no | -9.875 | -16.500 |
| 15 | no | -3.500 | -11.250 |
| 16 | yes | +3.375 | +3.750 |
| 17 | yes | +3.000 | **-0.625** |
| 18 | yes | +8.000 | +5.750 |
| 19 | yes | +4.500 | +5.125 |
| 20 | yes | +8.500 | +4.125 |

The 27B reads 16 to 19 of the twenty over its fourteen arms, with case 13
wrong on every one. On a load that drafts with the MTP head and on one that
drafts with DFlash2 at 7 tokens, each file's twenty logits are the ones above
to the last digit.

**The constrained decodes**: the four whole numbers of
`decide_number_width_gpu.rs` as a `number` at every width that holds them (21
questions) and the six cases of `decide_scalar_gpu.rs` as a `scalar`, a
negative and a decimal among them. 27 of 27 read their evidence on both
files, on a load without a drafter, with the MTP head and with DFlash2.

**An image as the `state`**, on both files: the red square is read by a
`choice` (p above 0.9999), 47 and 3 by a `number`. A `point` with no `method`
is answered by the digit chain and lands inside the button on the three 4096
px pointing scenes, 3 to 10 px from its centre, in 5.0 to 5.4 s for a prompt
of 16,517 tokens, and in 0.9 to 1.1 s when the same image is asked again.

**What is refused**, each before any prefill: a `locate`
(`locate_uncalibrated`), a `point` or a `box` with `"method": "head"`
(`pointing_head_unavailable`), thinking (`thinking_unsupported`).

## Finding

Observed:

- The declared options hold the answer mass on Qwen4-35B-A3B as they do on the
  27B, on both files and up to 256 options. The NVFP4 file spreads a little
  more of it: 136 of 144 above 0.9995 against 142.
- It is right on 128 and 130 of the 144 authored decisions, 9 to 11 fewer
  than the 27B on the same layout.
- A top probability of 0.9 or more is right 92% of the time on the trellis
  file (123 of 133) and 96% on the NVFP4 one (116 of 121).
- A decision costs what it costs on the 27B: 35 to 42 ms for about 146 prompt
  tokens, with no token decoded.
- Every constrained decode measured reads its evidence, and neither drafter
  changes one: a lane with a permitted set takes no draft.
- The two files disagree on three entailment cases (6, 8, 17), each right on
  one of them alone.

Inferred:

- The entailment tiers recorded for the 27B do not carry over: two of its
  gate cases (6, 8) are wrong on the trellis file. The sixteen cases right by
  at least one logit on both files are this model's gates.
- The 9 to 11 rows are the model's reading and not the readout: the mass is
  where the options are.

## Implications

- `/v1/decide` serves `noul`, `choice`, `score`, `number`, `scalar`, and a
  `point` or `box` by the digit chain on Qwen4-35B-A3B (GitHub #990).
- `qwen4_decide_gpu` holds the model to these readings: at least 120 authored
  decisions right, at most two with 0.9 of the mass or less and none with
  half, the sixteen entailment gates, every number, the images and the
  refusals.
- A caller that acts on `confidence` should take the threshold from its own
  data: at 0.9 one answer in thirteen was wrong on the trellis file.

## Limits and unknowns

- One card, one run of each set per file: the sets are deterministic on a
  load, and nothing here says how they move across routes, contexts or rope
  tables, as the 27B's were shown to.
- The authored fixture is model-reviewed, not human-adjudicated, and has nine
  distinct option descriptions: 128, 130 and 139 compare models on it and are
  no quality claim for another task.
- The taxonomy's accuracy is not reported: a wider option set holds
  categories that fit a ticket as well as the one its label names.
- `score` was not measured apart: it is read from the same position as a
  `choice`.
- The mass is known by histogram bucket, not by decision.
- The 16 and 12 GB loads, where part of the experts sits in host RAM, were
  not run; the weights are the same.
- The 27B's 139 is the earlier measurement, not a run of this test.

## Follow-ups

- `locate` and the attention heads on this model need a read of attention its
  program does not have, and a calibration of its own
  ([GitHub #561](https://github.com/gpillon/ignis/issues/561),
  [GitHub #462](https://github.com/gpillon/ignis/issues/462)).
