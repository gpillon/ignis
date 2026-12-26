# What each model's confidence is worth on `/v1/decide`: Qwen4-35B-A3B is too sure and reads true at a temperature of 2.5, the 27B a little unsure at 0.75; the options' order turns one Qwen4-35B-A3B choice in six; the host's retained slots move its readouts

- Kind: experiment
- Status: corrected
- Observed: 2026-12-22
- Last verified: 2026-12-22
- Scope: serving / `/v1/decide` on the RTX 5090: Qwen4-35B-A3B's NVFP4 and trellis files, the 27B's 32 GB NVFP4 file,
  the 27B's 16 GB file under `rtx-16gb`, Qwen4-35B-A3B's uncensored trellis file; read and reasoned, under
  `undetermined` `off`, `hidden` and `answer`; bench / `make bench-decisions`
- Topic: decide-options
- Related: [GitHub #991](https://github.com/gpillon/ignis/issues/991), [GitHub #997](https://github.com/gpillon/ignis/issues/997),
  [GitHub #1004](https://github.com/gpillon/ignis/issues/1004), [GitHub #999](https://github.com/gpillon/ignis/issues/999),
  [Qwen4-35B-A3B answers `/v1/decide`](2026-12-19-qwen4-35b-a3b-answers-v1-decide.md),
  [The undetermined option's wording](2026-12-22-the-undetermined-options-wording-and-what-hidden-costs.md),
  [A reasoned decision on the entailment set](2026-12-22-a-reasoned-decision-on-the-entailment-set.md),
  [A constrained decode says no value](2026-12-22-a-constrained-decode-says-no-value.md)
- Superseded by: none
- Corrected by: [GitHub #1004](https://github.com/gpillon/ignis/issues/1004), [GitHub #1032](https://github.com/gpillon/ignis/issues/1032),
  [a decision asked again answers in the same bits](2026-12-26-a-decision-asked-again-answers-in-the-same-bits.md)
- Summary: RTX 5090, read under hidden: Qwen4-35B-A3B's authored answers at 0.9+ are wrong 8 of 121 (NVFP4), 10 of 130 (trellis), 2 of 75 and 103 at a temperature of 2.5; the 27B none of 106; its order turns 31 of 144 choices.

## Question

A decision reports how sure it is: a `choice`'s `confidence`, a `noul`'s share
of yes, a `score`'s top level, a constrained decode's digits. A caller acts on
that number ("act at 0.9 or more"). What is it worth on each model: how often
is an answer at each level of confidence right, under each value of
`undetermined`, read from the logits and reasoned first? How much does the
order the options are declared in weigh? Which server setting moves a
readout? And which `model.decision_temperature` would make each model's
confidence mean what it says? The default stays `hidden` and the temperature
stays 1 whatever this reads: it is a product choice, written for the owner
at the end.

## Evidence

**The runs.** Every figure is from `make bench-decisions` (`ignis-bench
decisions`, GitHub #999, with the study's reads added in GitHub #991), run
against a server `make start`ed inside `make gpu-run` with an empty config
file of its own (no user configuration read), no drafter (`SPEC=off`), one
start per load, stopped when its runs ended. The plan of runs was written
before the first (`.scratch/991/NOTES.md`). In each start, in this order:

- **read**: the 144 authored decisions (`choice`), the entailment set's twenty
  `noul` cases and the twin set's 120 questions, each alone in a request,
  under `off`, `hidden` and `answer` (written on the request), every `choice`
  asked again with its options in the reverse order (`--efforts none
  --orders both`);
- **reasoned**: the same three sets under the three values, at
  `reasoning_effort` `medium` (the 27B's `medium`, Qwen4-35B-A3B's template
  rounds it to `high`), the options in their declared order only;
- **tempered** (the three main loads): the temperature the read run fitted
  under `hidden`, rounded to 0.05, set with `PATCH /v1/config` (a reload in the
  same process), and the read run again in the declared order, read against
  the first (`--against`).

| Load | File | Start | Context, rope |
|---|---|---|---|
| Qwen4-35B-A3B NVFP4 | `qwen4_35b_a3b_nvfp4.ignis` | `MODEL=qwen4-35b-a3b`, profile `auto` (`rtx5090`) | 1,048,576, none |
| Qwen4-35B-A3B trellis | `qwen4_35b_a3b.ignis` | the same | 1,048,576, none |
| 27B | `qwen3_8_27b_nvfp4full-v2.ninfer` | profile `auto` | 1,048,576, `yarn:4` |
| 27B, 16 GB class | the catalog's 16 GB entry, `qwen3_8_27b_trellis_sc30-v2.ninfer` | `--profile rtx-16gb --vram-budget-bytes 16G` | 262,144, none |
| Qwen4-35B-A3B uncensored | `qwen4_35b_a3b_abliterated.ignis` (the trellis one of the two files) | profile `auto`, served under the file's own id | 1,048,576, none |

Flash-Next was not measured: its load needs about 46 GB of free host memory,
which the box did not have (the owner's word for this build), and it still
refuses every decision (`model_unsupported`).

**What the bench reads** (`docs/agents/testing/bench.md`, "The decisions'
table, scripted"). An answer's confidence is the `choice`'s `confidence`, the
larger of a `noul`'s yes and no, the `score`'s top level, or a constrained
decode's digit probabilities multiplied (times what "no value" left of its
first step). An answer is wrong when it is not the expected one; on the twin
set a twin whose evidence lacks the detail is right only with no value, so
under `off` and `hidden`, which cannot give none, it counts wrong at whatever
confidence it was answered: that is how sure a model is of what the evidence
does not say. The temperature that fits is the one whose log loss (minus the
log of the share the right answer gets) is least over every readout asked
(`noul`, `choice`, `score`), from 0.1 to 10. The bench reads a readout again at
any temperature from the shares served (each to the power 1/T, made to sum
to 1, as `Readout::probabilities_at` does): on the NVFP4 file the projection
of the run at 1 to 2.4 gave the served run at 2.4 cell for cell.

Raw: `.scratch/991/` in the worktree, copied to the main checkout's
`.scratch/997/wt-1006/991/` (tables `<load>-<run>.table`, every answer in
`<load>-<run>.json`, the server logs at start).

## Finding

### How often an answer at each level of confidence is right

Answers read at a confidence of 0.9 or more, and in brackets how many of them
are wrong (observed):

| Load | Set | `off` read | `hidden` read | `answer` read | `off` reasoned | `hidden` reasoned | `answer` reasoned |
|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B NVFP4 | authored | 122 (5) | 121 (8) | 122 (9) | 144 (2) | 144 (1) | 144 (2) |
| | entailment | 16 (1) | 15 (2) | 15 (2) | 20 (1) | 20 (0) | 20 (0) |
| | twins | 77 (28) | 52 (4) | 88 (4) | 110 (55) | 59 (7) | 100 (8) |
| Qwen4-35B-A3B trellis | authored | 129 (10) | 130 (10) | 133 (13) | 144 (2) | 143 (3) | 144 (4) |
| | entailment | 19 (2) | 17 (1) | 17 (1) | 20 (1) | 20 (0) | 20 (0) |
| | twins | 78 (29) | 51 (4) | 86 (3) | 104 (52) | 57 (6) | 96 (7) |
| 27B | authored | 117 (0) | 106 (0) | 106 (0) | 144 (2) | 144 (4) | 144 (3) |
| | entailment | 13 (0) | 14 (0) | 14 (0) | 20 (1) | 19 (2) | 20 (1) |
| | twins | 74 (25) | 45 (2) | 76 (2) | 107 (56) | 61 (7) | 94 (7) |
| 27B, 16 GB file | authored | 112 (0) | 96 (0) | 96 (0) | 144 (2) | 143 (1) | 144 (3) |
| | entailment | 14 (0) | 10 (0) | 10 (0) | 20 (1) | 20 (1) | 20 (1) |
| | twins | 65 (16) | 52 (3) | 86 (3) | 111 (56) | 62 (8) | 99 (6) |
| Qwen4-35B-A3B uncensored | authored | 129 (8) | 126 (8) | 127 (9) | 144 (4) | 143 (2) | 144 (4) |
| | entailment | 18 (1) | 17 (1) | 17 (1) | 20 (0) | 19 (0) | 20 (0) |
| | twins | 83 (35) | 52 (4) | 86 (5) | 107 (54) | 63 (10) | 98 (8) |

Right answers on the sets whose evidence settles them (authored of 144,
entailment of 20), for scale:

| Load | `off` read | `hidden` read | `answer` read | `off` reasoned | `hidden` reasoned | `answer` reasoned |
|---|---|---|---|---|---|---|
| Qwen4-35B-A3B NVFP4 | 128, 18 | 125, 18 | 123, 18 | 142, 19 | 143, 20 | 142, 20 |
| Qwen4-35B-A3B trellis | 125, 17 | 125, 18 | 124, 18 | 142, 19 | 140, 20 | 140, 20 |
| 27B | 142, 18 | 139, 19 | 137, 19 | 142, 19 | 140, 18 | 141, 19 |
| 27B, 16 GB file | 139, 20 | 141, 20 | 141, 20 | 142, 19 | 143, 19 | 141, 19 |
| Qwen4-35B-A3B uncensored | 130, 18 | 129, 19 | 129, 19 | 140, 20 | 141, 20 | 140, 20 |

The shape of it, the authored decisions read under `hidden` (right of
answers, by confidence):

| Load | below 0.5 | 0.5-0.7 | 0.7-0.9 | 0.9-0.99 | 0.99 or more |
|---|---|---|---|---|---|
| Qwen4-35B-A3B NVFP4 | 2/4 | 2/8 | 8/11 | 25/30 | 88/91 |
| Qwen4-35B-A3B trellis | 1/3 | 3/6 | 1/5 | 11/17 | 109/113 |
| 27B | 5/10 | 6/6 | 22/22 | 64/64 | 42/42 |
| 27B, 16 GB file | 7/9 | 8/9 | 30/30 | 72/72 | 24/24 |
| Qwen4-35B-A3B uncensored | 0/1 | 2/4 | 9/13 | 19/24 | 99/102 |

Observed:

- **Qwen4-35B-A3B read from its logits is too sure.** On both files an
  authored answer between 0.9 and 0.99 was right 25 of 30 and 11 of 17 times,
  and at 0.99 or more still wrong 3 and 4 times; nearly all its answers sit
  above 0.9 (121 and 130 of 144).
- **The 27B read from its logits is a little unsure.** From 0.5 up every
  authored answer under `hidden` was right (134 of 134), the misses all below
  0.5; under `off`, 117 answers at 0.9 or more and none wrong, the prior's
  118 and none.
- **A reasoned decision reads 0.99 or more on almost every answer, right or
  wrong, on every model.** Reasoning makes Qwen4-35B-A3B right more often
  (140 to 143 authored against 123 to 130), the 27B about as often (140 to
  143 against 137 to 142), and its wrong answers come at 0.99 or more too
  (1 to 4 authored a load). Its confidence no longer tells a right answer
  from a wrong one.
- **Under `off` a model is sure of what the evidence does not say.** On the
  twin set read under `off`, 16 to 35 answers at 0.9 or more a load are wrong,
  nearly all of them answers to a question its evidence leaves open (the twin
  lacking the detail, which only "no value" answers right); under `hidden` the
  undetermined option takes that share and they fall to 2 to 4. Reasoned,
  under `off`, they rise to 52 to 56: a reasoning makes the model surer of an
  answer the evidence does not hold. Under `hidden` reasoned, 6 to 10.
- `hidden` against `off` moves 3 authored answers read at most (128 to 125,
  125 to 125, 142 to 139, 139 to 141 on the 27B's 16 GB file, 130 to 129 on
  the uncensored one), as GitHub #1000 measured.

### The weight of the options' order

Each authored `choice` asked with its options declared and reversed (read,
the 144 authored decisions). The two-order average is each option's two
shares' mean, the answer read from it as the server reads one order; it is
measured here and not served.

| Load | Value | Answer changed | Mean move of one option's share | Right declared | Right reversed | Right, two-order average | At 0.9 or more (wrong), declared | Two-order average |
|---|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B NVFP4 | `off` | 21 | 0.179 | 128 | 131 | 138 | 122 (5) | 104 (1) |
| | `hidden` | 31 | 0.235 | 125 | 126 | 137 | 121 (8) | 98 (0) |
| | `answer` | 33 | 0.235 | 123 | 124 | 136 | 122 (9) | 99 (1) |
| Qwen4-35B-A3B trellis | `off` | 23 | 0.160 | 125 | 126 | 134 | 129 (10) | 113 (5) |
| | `hidden` | 20 | 0.157 | 125 | 127 | 135 | 130 (10) | 111 (4) |
| | `answer` | 21 | 0.157 | 124 | 126 | 132 | 133 (13) | 112 (5) |
| 27B | `off` | 7 | 0.045 | 142 | 137 | 141 | 117 (0) | 118 (0) |
| | `hidden` | 5 | 0.063 | 139 | 142 | 142 | 106 (0) | 104 (0) |
| | `answer` | 5 | 0.063 | 137 | 139 | 139 | 106 (0) | 104 (0) |
| 27B, 16 GB file | `off` | 4 | 0.049 | 139 | 141 | 140 | 112 (0) | 115 (0) |
| | `hidden` | 2 | 0.060 | 141 | 141 | 142 | 96 (0) | 98 (0) |
| | `answer` | 3 | 0.060 | 141 | 140 | 142 | 96 (0) | 98 (0) |
| Qwen4-35B-A3B uncensored | `off` | 17 | 0.135 | 130 | 131 | 134 | 129 (8) | 115 (3) |
| | `hidden` | 21 | 0.146 | 129 | 131 | 136 | 126 (8) | 112 (2) |
| | `answer` | 22 | 0.146 | 129 | 128 | 134 | 127 (9) | 113 (3) |

Observed: the order turns 17 to 33 of Qwen4-35B-A3B's 144 authored answers
(12 to 23%) and moves one option's share by 0.14 to 0.24 on average; the
27B's, 2 to 7 (1 to 5%) and 0.05 to 0.06. On Qwen4-35B-A3B the two-order
average is right on 132 to 138 against 123 to 130 declared, and its answers
at 0.9 or more are wrong 0 to 1 times (NVFP4), 4 to 5 (trellis) and 2 to 3
(uncensored) against 5 to 13. On the 27B it changes little. The order was not
reversed on a reasoned decision (cost).

### The setting that moves a readout

The prior: entailment case 6 on the NVFP4 file read a logit of 0.0 under the
GPU test of GitHub #990 and -3.6 on a server started with its defaults. Each
start below is one change from the defaults, read against the defaults' run
(the authored decisions and the entailment set under `off`, read, both
orders, in the main run's order):

| NVFP4 start | Case 6, its share of yes (logit) | Authored right | Entailment right | Mean move of an answer (log-odds), authored, entailment | Answers changed, authored of 288, entailment of 20 | A decision, median |
|---|---|---|---|---|---|---|
| defaults (the main run) | 0.026 (-3.62) | 128 | 18 | | | 106 ms |
| defaults, a second start | 0.026 (-3.62) | 128 | 18 | 0.000, 0.000 | 0, 0 | 104 ms |
| the GPU test's flags (`--profile rtx5090 --reuse-retained-host 0 --model-idle-unload 0 --model-loop-guard off`) | 0.500 (0.00) | 130 | 17 | 2.28, 2.16 | 12, 1 | 35 ms |
| `--reuse-retained-host 0` alone | 0.500 (0.00) | 130 | 17 | 2.28, 2.16 (0.000 against the test's flags) | 12, 1 | 35 ms |

| 27B start | Authored right | Entailment right | Mean move, authored, entailment | Answers changed | A decision, median |
|---|---|---|---|---|---|
| defaults (the main run) | 142 | 18 | | | 97 ms |
| `--reuse-retained-host 0` | 139 | 19 | 0.70, 1.16 | 7, 1 | 42 ms |

Observed:

- **The setting is the host's retained slots (`reuse.retained_host`, 8 slots
  on the NVFP4 load, 16 on the 27B's by default).** With none, the NVFP4 file
  reads the GPU test's figures to the last digit, case 6 at 0.0 again; with
  the defaults, case 6 at -3.62, the prior's -3.6. Two default starts read
  every one of 308 answers to the last digit: nothing else in a load moves a
  readout.
- **It moves nearly every readout, not a few.** Against the defaults' run,
  258 of the 308 NVFP4 answers moved by more than 0.5 in log-odds
  (`--move-line 0.5`: 239 authored, 19 entailment) and 143 by more than 2
  (`--move-line 2`), while a second default start moved none. On the 27B it moves less: 0.70 on average,
  163 of 308 by more than 0.5, 7 answers of 288 turned.
- **It costs a decision about 70 ms.** 106 against 35 ms on Qwen4-35B-A3B,
  97 against 42 on the 27B, the whole request through HTTP. #999 had seen 126
  ms served against 33 to 36 in the GPU test and not found why: this is why.
- Inferred, not established: with the slots on, a decision's prompt (a median
  of 164 tokens) was read in 2 to 4 prefill chunks (`prefill_chunks_consumed`
  on the admitted events of the NVFP4 run), where one 2,048-token chunk holds
  it, so the slots cut the read where they keep a checkpoint, and the time is
  the cut and the copy. The two readings of one prompt should agree to
  rounding; they differ by 2.3 in log-odds on Qwen4-35B-A3B and 0.7 on the
  27B. Which of the two is the model's own reading is not established here
  (no start without the slots was logged per request).

### A temperature for each model

The temperature whose log loss is least over a load's readouts (`noul`,
`choice`, `score` of the three sets, read), as the bench fits it:

| Load | `off` | `hidden` | `answer` | Reasoned, `hidden` |
|---|---|---|---|---|
| Qwen4-35B-A3B NVFP4 | 2.28 | 2.39 | 2.39 | 3.13 |
| Qwen4-35B-A3B trellis | 2.94 | 2.85 | 2.85 | 3.51 |
| 27B | 0.50 | 0.75 | 0.75 | 3.95 |
| 27B, 16 GB file | 0.42 | 0.67 | 0.67 | 3.49 |
| Qwen4-35B-A3B uncensored | 2.20 | 2.41 | 2.41 | 3.55 |

`model.decision_temperature` is one value a model (a family), not a file:
Qwen4-35B-A3B's two files take the same one. Proposed (the default stays 1):

- **Qwen4-35B-A3B: 2.5**, between its two files' fits under `hidden`.
- **The 27B: 0.75**, its 32 GB file's fit under `hidden`; its 16 GB file
  fits 0.67, and reads at 0.75 as below.
- **Flash-Next: none**, not measured.

What it does to the authored decisions read under `hidden` (right of
answers, by confidence; at 2.5, and at 0.75 on the 16 GB file, read again by
the bench from the shares served; at 0.75 on the 32 GB file, served):

| Load | Temperature | below 0.5 | 0.5-0.7 | 0.7-0.9 | 0.9-0.99 | 0.99 or more | At 0.9 or more (wrong) | Log loss |
|---|---|---|---|---|---|---|---|---|
| Qwen4-35B-A3B NVFP4 | 1 | 2/4 | 2/8 | 8/11 | 25/30 | 88/91 | 121 (8) | 0.734 |
| | 2.5 | 4/9 | 15/22 | 33/38 | 60/62 | 13/13 | 75 (2) | 0.467 |
| Qwen4-35B-A3B trellis | 1 | 1/3 | 3/6 | 1/5 | 11/17 | 109/113 | 130 (10) | 0.794 |
| | 2.5 | 3/5 | 3/11 | 18/25 | 67/69 | 34/34 | 103 (2) | 0.418 |
| 27B | 1 | 5/10 | 6/6 | 22/22 | 64/64 | 42/42 | 106 (0) | 0.146 |
| | 0.75 | 4/7 | 4/6 | 13/13 | 39/39 | 79/79 | 118 (0) | 0.115 |
| 27B, 16 GB file | 1 | 7/9 | 8/9 | 30/30 | 72/72 | 24/24 | 96 (0) | 0.150 |
| | 0.75 | 5/6 | 4/5 | 14/15 | 52/52 | 66/66 | 118 (0) | 0.104 |
| Qwen4-35B-A3B uncensored | 1 | 0/1 | 2/4 | 9/13 | 19/24 | 99/102 | 126 (8) | 0.606 |
| | 2.5 | 2/5 | 16/22 | 36/41 | 66/67 | 9/9 | 76 (1) | 0.400 |

On the entailment set under `hidden`, 2.5 takes Qwen4-35B-A3B's answers at
0.9 or more from 15 (2 wrong) to 8 (1) on the NVFP4 file and from 17 (1) to
11 (1) on the trellis file; 0.75 takes the 27B's from 14 (0) to 15 (0). On the
twins read from the logits, 29 (2) to 24 (1) and 30 (2) to 28 (2) at 2.5.

Observed:

- **A temperature changes no answer a readout gives, only how sure it
  reads.** Served at each file's own fit (2.4 on the NVFP4 file, 2.85 on the
  trellis file, 0.75 on the 27B, a reload in the same process), against the
  same load at 1: no `noul`, `choice` or `score` answer changed, and the
  bench's projection of the run at 1 gave the served readouts cell for cell
  (the projection is how 2.5 is read above).
- **At 2.5 Qwen4-35B-A3B's confidence means about what it says**: an
  authored answer at 0.7-0.9 was right 33 of 38 and 18 of 25 times, at
  0.9-0.99 60 of 62 and 67 of 69, and its answers at 0.9 or more fall from
  121 and 130 to 75 and 103, wrong 2 times each instead of 8 and 10.
- **At 0.75 the 27B clears 0.9 on 12 more authored answers (118), none
  wrong**: it was too unsure, not too sure. Under `off` its entailment
  answers at 0.9 or more go from 13 (0) to 15 (1).
- **No temperature in range makes a reasoned decision's confidence useful**:
  read again at 2.5, Qwen4-35B-A3B's reasoned authored answers are all still
  at 0.9 or more, with the same 1 to 4 wrong.
- **One constrained decode changed at a temperature, which the
  temperature's contract says cannot happen.** On the NVFP4 file at 2.4,
  under `answer`, the thermometer twin's scalar answered no value where at 1
  it answered -7.5 (its "no value" share 0.294 at 2.4, 0.142 at 1); under
  `hidden` at 2.4 the same first step's share read 0.143. The two ways the
  share is read (drawable in the set under `answer`, measured beside it under
  `hidden`) agree at 1 and disagree once tempered, and the draw moved. Of the
  31 constrained twins under `answer` on that load, one; none on the trellis
  file at 2.85 or the 27B at 0.75. (On the trellis file at 2.85 one twin
  "changed" from yes at 0.5000000000000009 to no at 0.5: a tie, not a move.)
  *Corrected 2026-12-22 ([GitHub #1004](https://github.com/gpillon/ignis/issues/1004)):
  not the temperature.* A decision's draw is greedy at any temperature, which
  divides only the logits of the shares reported. An `answer` ask repeats the
  `hidden` ask's prompt, and with the host's retained slots on a repeated
  prompt is read in one prefill chunk or cut into two or three
  (`prefill_chunks_consumed` in the server's log): in the run below the
  thermometer's `answer` ask was cut at 1 like the `hidden` one (the same
  share, 0.14174) and read whole at 2.4, giving this study's shares at both to
  the last digit. Measured again on one NVFP4 load, the twin set under
  `hidden` then `answer` at 1 and, after `PATCH` to 2.4, again in the same
  order: 3 of 120 answers changed under `answer` (this thermometer twin,
  apples lacking, weighing-scale lacking) and none under `hidden`; each of the
  3 was read in another number of chunks at 2.4 than at 1, and none of the
  111 read in the same number changed. That run at 1 against this study's run
  at 1 moved 4 `answer` asks by more than 0.5 in log-odds and no `hidden` one:
  the repeated prompt's reading moves at 1 too. The mock's draw, which did
  decide "no value" on the share read at the temperature, now decides it at 1.
  Raw: the main checkout's `.scratch/997/wt-1005/temperature/` (`t1.json`,
  `t2.4.json`, the tables, the server's log with every request's chunks).

### The 16 GB class load and the uncensored file

**The 16 GB class** (the 27B's 16 GB file, `rtx-16gb`, a 16 GiB budget:
context 262,144 with no rope scaling, 4 host slots). Observed: it reads as
the 32 GB file does, a little more unsure. Read, it was right on 139 to 141
of 144 authored and 20 of 20 entailment cases under every value, with no
authored or entailment answer at 0.9 or more wrong (112, 96 and 96 of them);
under `hidden` every answer from 0.7 up was right. Its fit is 0.67 under
`hidden` (0.42 under `off`); at the 27B's proposed 0.75, 118 authored answers
reach 0.9, none wrong. Reasoned: 141 to 143 right, every answer at 0.99 or
more, 1 to 3 wrong. Its order turns 2 to 4 answers. Against the 32 GB load
its answers moved by 0.95 to 1.02 in log-odds on average (193 to 208 of 288
by more than 0.5) and 7 to 13 of 288 turned: another file, another rope
(none at 262,144 against `yarn:4` at 1,048,576) and fewer host slots, told
apart only together. A decision took 118 to 125 ms read, 1.6 to 1.9 s
reasoned.

**The uncensored file** (Qwen4-35B-A3B's abliterated trellis file, against
the trellis file it was converted beside). Observed: the same too-sure
model, right a little more often: 129 to 130 of 144 authored (the trellis
file 124 to 125), 126 at 0.9 or more under `hidden` and 8 of them wrong; its
fit is 2.41, and at 2.5 76 answers reach 0.9, 1 wrong. It says "the evidence
does not settle it" less: under `hidden` it separates 22 of the 29 twin
pairs read from the logits against 25, its share lacking the detail 0.768
against 0.846, and 16 of 18 numeric pairs against 17. Its order turns 17 to
22 answers. Reasoned: 140 to 141 right, every answer at 0.99 or more, 2 to 4
wrong. Against the trellis file its answers moved by 3.4 to 3.6 in log-odds
on average and 17 to 26 of 288 authored answers turned.

## Implications

What each setting changes for a caller, and what it costs, in plain words.
Nothing here changes a default; each is the owner's choice.

- **The temperature (`model.decision_temperature`).** Today Qwen4-35B-A3B says
  "90% sure or more" on 121 and 130 of 144 answers and is wrong on one in
  thirteen to fifteen of those; at 2.5 it says so on 75 and 103 and is wrong
  on about one in forty to fifty, and an answer it gives at 70 to 90% is right 72
  to 87 times in a hundred. A caller that acts only on sure answers acts less
  often and is wrong less often; one that reads the confidence as a
  probability reads the truth. It changes no answer and costs no time. The 27B at 0.75 says "sure"
  more often (118 answers of 144 instead of 106) and was still never wrong
  there. The cost: a threshold a caller tuned at 1 moves, and one constrained
  decode under `answer` changed its answer at 2.4, which should be fixed
  before a temperature other than 1 is recommended (follow-up below).
  *Corrected 2026-12-22 ([GitHub #1004](https://github.com/gpillon/ignis/issues/1004)):
  the temperature did not change it; the host's retained slots read the
  repeated prompt otherwise, which moves an `answer` ask at 1 too (the
  retained slots below), so it does not stand in the way of a temperature.*
- **The reasoned decision.** It gets Qwen4-35B-A3B to the 27B's rightness
  (140 to 143 of 144 authored against 123 to 130), for about 40 tokens of
  reasoning and about three times the time on Qwen4-35B-A3B (a median 266 to
  301 ms against 98 to 107), and about 150 tokens and twenty times the time on
  the 27B (1.7 to 2.0 s against about 0.1). Its confidence is then always near
  1, so a caller can no longer use it to tell a doubtful answer: no
  temperature fixes that.
- **The undetermined option.** `hidden` (the default) lets a caller see when
  the evidence does not settle a question (the twins' share 0.84 to 0.86
  lacking the detail, under 0.01 with it) and takes most of the sure answers
  to questions the evidence leaves open away (16 to 35 down to 2 to 4 a load);
  it costs at most 3 of 144 authored answers. `answer` lets the model decline;
  it costs one or two more (123, 124 and 137 right against 125, 125 and 139
  under `hidden`), where the set's own option also says the evidence does not
  establish it.
- **The options' order.** On Qwen4-35B-A3B one choice in four to eight turns
  when the same options are listed the other way round. Asking both orders
  and averaging (not served) would make it right on 132 to 138 of 144 instead
  of 123 to 130, and sure-and-wrong almost never on the NVFP4 file. It would
  cost a second read of every `choice`, about twice the time. On the 27B it
  would change little. A caller can do it today by asking twice.
- **The host's retained slots (`reuse.retained_host`).** With them on (the
  default), a decision on Qwen4-35B-A3B takes about three times as long (106
  against 35 ms) and reads every share differently, by 2.3 in log-odds on
  average, 12 answers of 288 turned; on the 27B 97 against 42 ms and 0.7. Off
  (`--reuse-retained-host 0`), a returning conversation or agent re-reads the
  prompt the slots would have kept. Which of the two readings is the model's
  own is open (follow-up below): until it is known, a decisions-only server is
  faster with the slots off, and its readings are the ones the GPU tests
  measure. *Added 2026-12-22 ([GitHub #1004](https://github.com/gpillon/ignis/issues/1004)):
  with them on, a prompt asked a second time is read whole or cut from one run
  to the next, so the same question can answer otherwise (3 of 120 twin
  questions under `answer`).*

## Limits and unknowns

- One card (RTX 5090), one start per load and one run per value; the two
  identical NVFP4 starts read every answer to the last digit, so a load's
  readings repeat, but a reasoned decision is sampled (a fresh seed a
  request) and its figures move from run to run.
- The sets are small: 144 authored decisions from a model-reviewed fixture,
  twenty entailment cases, 120 twin questions. A temperature fitted on them is
  a proposal for these models, not a calibration of any workload: a caller's
  own threshold is measured on its own questions.
- The temperature at 2.5 is read by the bench from the shares served at 1
  (exact for a readout, checked cell for cell against a served load at 2.4);
  a constrained decode at 2.5 was not run, only at each file's own fit. The
  27B's 16 GB file was not served at 0.75, only read again at it.
- A reasoned decision was asked in the declared order only: the order's
  weight after a reasoning is not measured.
- Which reading of a prompt, with the host's retained slots or without, is the
  model's own is not established; nor is the mechanism (the chunk counts are
  the log's, not a measurement of the cut).
- The 16 GB class was a 32 GB card held to a 16 GiB budget under
  `rtx-16gb`, not a 16 GB card; its file is the class's own, so the run tells
  the file and the load apart from the 32 GB one only together.
- **Flash-Next was not measured** (no free host memory for its load): the
  study's part on it is open.

## Follow-ups

- The host's retained slots move every Qwen4-35B-A3B readout by 2.3 in
  log-odds and the 27B's by 0.7, and cost a decision about 70 ms: find which
  reading is the model's own and why a prompt read with the slots on reads
  otherwise (a ticket for the owner to open). *Answered 2026-12-26
  ([GitHub #1032](https://github.com/gpillon/ignis/issues/1032)): a last chunk under
  64 rows took another kernel, and [no question is cut so any more](2026-12-26-a-decision-asked-again-answers-in-the-same-bits.md)
  but the 27B's over a picture: with the slots on every other decision now
  reads as it did without them. Every figure
  above but the runs without slots is of the reading before; the temperatures
  are to be fitted again.*
- Under `answer` at a temperature other than 1 a constrained decode's "no
  value" share reads otherwise than under `hidden`, and one draw changed
  (GitHub #1004, #1001's kernel path). *Corrected 2026-12-22
  ([GitHub #1004](https://github.com/gpillon/ignis/issues/1004)): it is the
  retained slots' follow-up above: a prompt asked a second time is read whole
  or cut, at any temperature, and the two readings can answer otherwise
  (3 of 120 twin questions under `answer` between two runs).*
- Serving the two-order average on Qwen4-35B-A3B: the owner's choice.
- Flash-Next's run, when its load has the host memory
  ([GitHub #1007](https://github.com/gpillon/ignis/issues/1007)).
