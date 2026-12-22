# Flash-Next answers `/v1/decide`: 137 of 144 authored decisions right against Qwen4-35B-A3B's 128 and 130 and the 27B's 139, every constrained decode and image read, the same answers under its MTP head, at about 0.8 s a decision

- Kind: experiment
- Status: current
- Observed: 2026-12-22
- Last verified: 2026-12-22
- Scope: serving / `/v1/decide` on Flash-Next (`noul`, `choice`, `score`, `number`, `scalar`, `point` and `box` by the
  digit chain), its trellis file on the RTX 5090; tests / `flash_next_decide_gpu`
- Topic: decide-options
- Related: [GitHub #1007](https://github.com/gpillon/ignis/issues/1007), [GitHub #997](https://github.com/gpillon/ignis/issues/997), [Qwen4-35B-A3B answers `/v1/decide`](2026-12-19-qwen4-35b-a3b-answers-v1-decide.md), [the undetermined option's wording and what `hidden` costs](2026-12-22-the-undetermined-options-wording-and-what-hidden-costs.md), [a reasoned decision on the entailment set](2026-12-22-a-reasoned-decision-on-the-entailment-set.md), [a constrained decode ends on the round that draws its last token](2026-12-22-a-constrained-decode-ends-on-the-round-that-draws-its-last-token.md), [GitHub #561](https://github.com/gpillon/ignis/issues/561)
- Superseded by: none
- Summary: RTX 5090, Flash-Next through `/v1/decide`: 137 (off) and 136 (hidden) of 144 authored right, all over 0.9 of the mass, 27/27 numbers, entailment 17/20 read and 20/20 reasoned, MTP alike; ~0.8 s a decision.

## Question

`/v1/decide` answered `model_unsupported` on Flash-Next. The model runs the
program Qwen4-35B-A3B runs, which since GitHub #990 serves the questions read
from the logits (`noul`, `choice`, `score`) and the ones drawn under a
constraint (`number`, `scalar`, a `point` or `box` by the digit chain): the
prefill hands over the last position's logits and a round takes a permitted
set. Nothing in the program stood in the way; what was not known is the
model: whether its next-token mass sits on the answer labels the endpoint
assigns, how its answers compare with the 27B's and Qwen4-35B-A3B's on the
same sets, what the fields #997 added (the undetermined option, the reasoned
decision) give on it, and whether its MTP head leaves a decision's answer
alone.

## Evidence

One GPU test, `crates/server/tests/flash_next_decide_gpu.rs`, on the branch
that opens the endpoint to the model, after the integration branch's tip of
2026-12-22 (9c002abc8), RTX 5090, Windows. It loads Flash-Next's trellis file
(`qwen3_8_flash_next_trellis_a25-v2.ninfer`, with its vision and MTP
companions) the way `main` does, under `--profile rtx5090` with vision on, no
retained host slot and no KV tier in RAM or on disk, first with no drafter
(expert cache 16.8 GB) and then drafting with its MTP head at two drafts
(15.5 GB), and asks through the route:

```
IGNIS_GPU_PROFILE=1 cargo test -p ignis-server --features cuda --test flash_next_decide_gpu -- --ignored --nocapture --test-threads=1
```

One run, both loads in 581 s; the raw lines are in `.scratch/1007/`. The
tokenizer writes 624 of the endpoint's 738 answer labels as one token, as the
other two models' do.

**The 144 authored decisions as `choice` questions** (`fixtures/semif/`,
three options each, no drafter), under `undetermined: off`, the prompt the
other two were measured on, and under the server's default, `hidden`. The
mass is `ignis_decision_answer_mass`, read off the metrics listener around the
set, so it is known by bucket. The other columns are the earlier
measurements': Qwen4-35B-A3B's
[under `off`](2026-12-19-qwen4-35b-a3b-answers-v1-decide.md), the 27B's on the
same prompt layout.

| | Flash-Next, `off` | Flash-Next, `hidden` | Qwen4-35B-A3B trellis | Qwen4-35B-A3B NVFP4 | 27B |
|---|---:|---:|---:|---:|---:|
| Right | 137 | 136 | 128 | 130 | 139 |
| Balanced accuracy | 0.952 | 0.946 | 0.896 | 0.908 | 0.963 |
| Mass above 0.9995 | 0 | 0 | 142 | 136 | median 0.9988 |
| Lowest mass bucket taken | 0.9 to 0.95 (4) | 0.9 to 0.95 (1) | 0.999 to 0.9995 (2) | 0.95 to 0.98 (1) | min 0.9596 |
| Top probability at least 0.9 | 129, of which 125 right | 121, of which 117 right | 133, of which 123 right | 121, of which 116 right | not read |
| One decision, median | 782 ms | 809 ms | 33 to 36 ms | 37 to 42 ms | 36.5 ms, the prefill alone |

Flash-Next's mass under `off`, by bucket: 4 in 0.9 to 0.95, 52 in 0.95 to
0.98, 61 in 0.98 to 0.99, 26 in 0.99 to 0.995, 1 in 0.995 to 0.998; under
`hidden` 1, 45, 69, 21 and 8. Its times are whole requests through the router
at a median of 135 prompt tokens (152 under `hidden`, which adds the option).

Its seven misses under `off` are 4 candidate selections, 2 rule applications
and 1 evidence interpretation; six of the seven are decisions labelled
`insufficient` read as a definite option. Under `hidden` the same seven miss
and one more labelled `insufficient`, whose top declared option holds 0.129:
the undetermined share took the rest, the one share over 0.5 of the set (mean
0.024). `hidden` costs one decision against `off`, inside the 0 to 3
[the other two models lose](2026-12-22-the-undetermined-options-wording-and-what-hidden-costs.md).

**Wide option sets** (the support-desk taxonomy of
`classify_option_ceiling_gpu.rs`, 16 tickets, a ticket asked at a width that
holds its category). No decision at any width has half the mass or less off
the declared options:

| Options | Decisions | Routed as named | Lowest mass bucket taken | One decision, median |
|---:|---:|---:|---|---:|
| 8 | 2 | 1 | 0.98 to 0.99 (2) | 837 ms |
| 32 | 6 | 6 | 0.98 to 0.99 (1) | 1,077 ms |
| 64 | 11 | 9 | 0.99 to 0.995 (6) | 1,203 ms |
| 128 | 16 | 14 | 0.98 to 0.99 (2) | 1,362 ms |
| 192 | 16 | 12 | 0.98 to 0.99 (4) | 1,476 ms |
| 256 | 16 | 13 | 0.98 to 0.99 (2) | 1,569 ms |

Qwen4-35B-A3B's lowest at 256 options was 0.99 to 0.995 on the trellis file
and 0.5 to 0.9 on the NVFP4 one; the 27B's 0.9588, at 128.

**The entailment set's twenty `noul` cases** (`fixtures/entailment/`): 17
labels of 20, a readout taking 883 ms (median). The logits,
`ln(p/(1-p))`, beside Qwen4-35B-A3B's:

| Case | Label | Flash-Next | Qwen4-35B-A3B trellis | Qwen4-35B-A3B NVFP4 |
|---:|---|---:|---:|---:|
| 1 | yes | +6.125 | +9.000 | +3.750 |
| 2 | no | -7.000 | -8.000 | -11.875 |
| 3 | yes | +4.250 | +4.375 | +4.375 |
| 4 | no | -5.500 | -11.375 | -13.000 |
| 5 | no | -6.500 | -10.875 | -12.500 |
| 6 | no | **+1.125** | **+1.500** | **0.000** |
| 7 | no | -5.750 | -6.500 | -12.500 |
| 8 | no | **+1.125** | **+2.750** | -1.125 |
| 9 | no | -3.625 | -9.625 | -7.625 |
| 10 | yes | +4.375 | +4.750 | +2.750 |
| 11 | no | -5.750 | -9.125 | -11.125 |
| 12 | yes | +3.250 | +7.125 | +4.375 |
| 13 | yes | **-0.250** | **-2.000** | **-4.625** |
| 14 | no | -4.125 | -9.875 | -16.500 |
| 15 | no | -3.500 | -3.500 | -11.250 |
| 16 | yes | +4.000 | +3.375 | +3.750 |
| 17 | yes | +2.500 | +3.000 | **-0.625** |
| 18 | yes | +5.125 | +8.000 | +5.750 |
| 19 | yes | +6.063 | +4.500 | +5.125 |
| 20 | yes | +6.188 | +8.500 | +4.125 |

Wrong in bold. The 27B reads 16 to 19 of the twenty over its fourteen arms,
with case 13 wrong on every one.

**The same twenty reasoned** at `medium`, under `off`, the reasoning sampled
from one seed (1002) and its text returned: 20 of 20 right, at a mean of 143
reasoning tokens a case (409 at most, on case 6) and 1.9 to 4.9 s a case.
[Reasoned at its template's default](2026-12-22-a-reasoned-decision-on-the-entailment-set.md),
the 27B was right on 19 at `medium` and Qwen4-35B-A3B's NVFP4 file on 20 at
`high`, at 220 and 119 tokens a case.

**The constrained decodes**: the four whole numbers of
`decide_number_width_gpu.rs` as a `number` at every width that holds them (21
questions) and the six cases of `decide_scalar_gpu.rs` as a `scalar`, a
negative and a decimal among them. 27 of 27 read their evidence, at 783 ms a
decode (median), with a first digit at 0.833 to 0.998 and a scalar's
uncertainty at 0.0002 to 0.0524.

**Under its MTP head**: the 27 constrained answers, every digit's probability
included, and the twenty logits are the ones of the load without a drafter,
to the last digit, at 846 ms a decode and 969 ms a readout. Neither load runs
a verify round over the decodes or the readouts; a chat of 16 tokens on the
drafting load runs 6.

**A `score`** over a text, three levels: the complaint reads `Frustrated` at
0.914 (`Very angry` 0.085, `Calm` 0.001); Qwen4-35B-A3B gave `Frustrated`
0.9999.

**An image as the `state`**: the red square is read by a `choice` (0.998, in
1,011 ms for 168 prompt tokens) and by a `noul` each way (0.9998 that it is
red, 0.0018 that it is blue), 47 by a `number` and by a `scalar`, 3 by a
`number`, and the three circles by a `score` of four levels (0.9988 on
`Three circles`). A `point` with no `method` is answered by the digit chain
and lands inside the button on the three 4096 px pointing scenes, 3 to 9 px
from its centre, in 8.6 to 8.8 s for a prompt of 16,506 tokens (Qwen4-35B-A3B:
4.8 to 5.6 s). A `box` with no `method` is the chain's too: on the large
scene it overlaps the button at an IoU of 0.980 (Qwen4-35B-A3B: 0.903 and
0.926).

**What is refused**, each by its code: a `locate` (`locate_uncalibrated`), a
`point` or a `box` with `"method": "head"` (`pointing_head_unavailable`),
thinking (`thinking_unsupported`); `enable_thinking: false` is answered.

## Finding

Observed:

- Flash-Next reads 137 of the 144 authored decisions right under `off` and
  136 under `hidden`: 7 to 9 more than Qwen4-35B-A3B's files and 2 fewer than
  the 27B on the same layout. Six of its seven misses read a definite option
  where the evidence is insufficient.
- Its declared options hold the answer mass, every decision above 0.9 and up
  to 256 options above 0.98, but less of it than on the other two: no
  decision above 0.998, where Qwen4-35B-A3B put 136 to 142 above 0.9995.
- A top probability of 0.9 or more is right 125 of 129 times under `off`
  (97%) and 117 of 121 under `hidden`; Qwen4-35B-A3B's was right 92 and 96%
  of the time under `off`.
- It misses the entailment cases the other models miss (6, 8, 13) and reads
  the other 17 by 2.5 logits or more; reasoned at `medium` it is right on all
  twenty.
- Every constrained decode reads its evidence, every kind read from the logits
  or drawn under a constraint answers over an image as over a text, and the
  chain's `box` frames its button at an IoU of 0.98.
- The MTP head changes no answer and no probability, and no decision runs a
  verify round.
- A decision takes about 0.8 s through the route (782 to 969 ms medians),
  about twenty times Qwen4-35B-A3B's 33 to 42 ms on the same card, and more with
  more options (1.57 s at 256); a `point` on a 4,096 px image 8.6 to 8.8 s.

Inferred:

- The time is the prompt's read: a readout generates nothing, a decode a few
  tokens, and Flash-Next reads the experts its cache on the card lacks from
  host RAM, as its decode does
  ([Why ignis: Flash-Next](../user/why-ignis/flash-next.md)). Where the
  0.8 s goes was not measured stage by stage.
- The sixteen gates Qwen4-35B-A3B holds do not carry over as they are: this
  model's gates are the seventeen it reads right, each by 2.5 logits or more.

## Implications

- `/v1/decide` serves `noul`, `choice`, `score`, `number`, `scalar`, and a
  `point` or `box` by the digit chain on Flash-Next (GitHub #1007), with the
  undetermined option and the reasoned decision.
- `flash_next_decide_gpu` holds the model to these readings: at least 132
  authored decisions right under `off` and 131 under `hidden` (the measured
  count less the five #999 saw flip between two starts of one file), at most
  two with 0.9 of the mass or less and none with half, at every width none
  with half, the seventeen entailment gates, 19 reasoned right, every number,
  a `score`, the images under each kind, the chain's `point` and `box`, the
  refusals, and under its MTP head the answers of the load without one with no
  verify round.
- A caller that asks many decisions and waits for each pays about 0.8 s a
  decision on Flash-Next against tens of milliseconds on the other two models.
- A threshold on `confidence` is measured on Flash-Next itself: its options
  hold less of the mass, and its top probabilities read differently.

## Limits and unknowns

- One run, one start, one seed for the reasonings, Flash-Next's trellis file
  alone, on a load with no retained host slot: the host's retained slots
  [move Qwen4-35B-A3B's readouts](2026-12-22-what-each-models-confidence-is-worth-on-v1-decide.md),
  and a served start with them was not measured here.
- The temperature that fits its confidence, the weight of the options'
  order and the twin set were not measured on this model (`make
  bench-decisions` was not run on it).
- The reasoned set ran at `medium`, not at each template's default.
- No 16 GB class load was measured.

## Follow-ups

- The decisions' scenario (`make bench-decisions`) on a served Flash-Next
  start, for the confidence table's row.
- Where a decision's 0.8 s goes on Flash-Next.
