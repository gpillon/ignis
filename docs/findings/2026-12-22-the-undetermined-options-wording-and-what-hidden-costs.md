# The undetermined option's wording is `None of the above can be told from the evidence`, by one twin pair of 87 over the next candidate, and `hidden` costs 0 to 3 of 144 authored decisions against `off`

- Kind: experiment
- Status: current
- Observed: 2026-12-22
- Last verified: 2026-12-22
- Scope: serving / `/v1/decide`'s undetermined option (`decide.undetermined_wording`, `decide.undetermined`) on the
  27B and Qwen4-35B-A3B's trellis and NVFP4 files on the RTX 5090; bench / `make bench-decisions`
- Topic: decide-options
- Related: [GitHub #1000](https://github.com/gpillon/ignis/issues/1000), [GitHub #997](https://github.com/gpillon/ignis/issues/997), [GitHub #998](https://github.com/gpillon/ignis/issues/998), [GitHub #999](https://github.com/gpillon/ignis/issues/999), [Qwen4-35B-A3B answers `/v1/decide`](2026-12-19-qwen4-35b-a3b-answers-v1-decide.md), [ADR 0116](../adr/0116-a-decision-carries-the-undetermined-option-hidden-unless-asked-otherwise.md)
- Superseded by: none
- Summary: RTX 5090, 27B and Qwen4-35B-A3B's two files: of five wordings, `None of the above can be told from the evidence` separates 77 of 87 twin pairs, the next 76; `hidden` answers 139/125/125 of 144 authored decisions right, `off` 142/125/128.

## Question

A decision under `hidden` or `answer` offers one option beside the ones its
question declares, the undetermined option, described in the prompt by
`decide.undetermined_wording`. The wording is chosen once, by measurement
among a few candidates, and is then the same text for every model, every
question and every kind of evidence. Which candidate does the rule below
pick, and what does `hidden` cost against `off` on the questions whose
evidence settles them?

This section was committed before any of the runs below.

**The candidates.** None names a kind of evidence (a text, an image, a log,
a document): each reads the same over every state. In the order the rule's
last tie-break uses:

1. `The evidence does not settle this` (GitHub #998's first candidate, the
   field's default until this choice)
2. `Cannot be determined from what is given`
3. `Not enough information to decide`
4. `None of the above can be told from the evidence`
5. `Undetermined`

**The rule.** The candidate that best separates the twins (a share above one
half on the evidence that lacks the detail, below on its twin), ties broken
by the authored decisions kept right. Counted as follows:

- A pair of the twin set is separated when, under `hidden`, the undetermined
  share is above 0.5 on the twin that lacks the detail and below 0.5 on the
  twin that has it (`make bench-decisions`'s `separated`, `--share-line 0.5`).
  Today only the twins read from the logits carry a share under `hidden`
  (29 pairs): a constrained decode's is GitHub #1001's.
- The best separation is the most separated pairs summed over the three
  loads: the 27B, Qwen4-35B-A3B's trellis file and its NVFP4 file.
- A tie goes to the candidate with the most authored decisions (the 144 of
  `fixtures/semif/`) answered right under `hidden`, summed over the same
  three loads.
- A tie left after that goes to the candidate written first above.

**The runs.** One server start per file, with no user configuration read
and no drafter, the candidates changed live (`PATCH /v1/config`,
`decide.undetermined_wording`) between runs of the scenario, so that the
candidates are compared within one load: GitHub #999 saw rows near the 0.5
line flip between two starts of the same file. Per load, one run under
`off` and then one run per candidate under `hidden`, in the order above,
each asking the authored decisions, the entailment set and the twin set.
What `hidden` costs is read within the same load: the picked candidate's run
against the `off` run, on the authored decisions and the entailment set.

## Evidence

Each load is one server start on the RTX 5090 (Windows, card shared with
other agents' runs between the loads, never during one), from the release
build of branch `997-1000` on `997-integration` 927318573, `make start` with
no drafter and a configuration file of its own that holds nothing, so that no
user configuration is read:

```
make gpu-run CMD='sh .scratch/1000/leg.sh <load> [MODEL=qwen4-35b-a3b] ARTIFACT=<file> SPEC=off'
# leg.sh: make start GPU_LOCKED= <args> ARGS='--config <empty yaml>'
#         make bench-decisions DECISIONS_ARGS='--undetermined off --out <load>-off.json'
#         then per candidate: PATCH /v1/config {"decide":{"undetermined_wording":"<candidate>"}}
#                             make bench-decisions DECISIONS_ARGS='--undetermined hidden --out <load>-c<n>.json'
```

The 27B's start read FP8 exception weights (the `rtx5090` profile's
default), a context of 1,048,576 tokens and its rope table `yarn:4`, vision
on, from `F:/ai/q38/ninfer-models/qwen3_8_27b_nvfp4full-v2.ninfer`;
Qwen4-35B-A3B's the trellis file `qwen4_35b_a3b.ignis` and the NVFP4 file
`qwen4_35b_a3b_nvfp4.ignis`, vision on. The NVFP4 load ran on the same
code with `decide.undetermined`'s default turned to `hidden`, which the
scenario overrides on every request. Each table head read back the wording
the run was asked under (`GET /v1/config`). The scenario asks every question
alone in a request, one at a time: the 144 authored decisions as `choice`
questions, the entailment set's twenty `noul` cases and the twin set; under
`hidden` the twins drawn under a constraint (numeric, zero count, spatial)
are refused `undetermined_not_served` until GitHub #1001, so the twins read
here are the 29 pairs read from the logits (`noul`, `choice`, `score`, over a
text and over an image). The reports, every answer in them, are in
`.scratch/1000/` of the branch's worktree (`<load>-off.json`,
`<load>-c<n>.json`, `<load>-*.table`), with `summarize.py`, `tables.py` and
`cost.py`, which read them.

Twin pairs separated (the share above 0.5 lacking the detail, below with it,
of 29 per load) and authored decisions right under `hidden` (of 144):

| candidate | the 27B | Qwen4-35B-A3B, trellis | Qwen4-35B-A3B, NVFP4 | sum |
|---|---|---|---|---|
| 1. `The evidence does not settle this` | 24 / 141 | 25 / 125 | 26 / 123 | 75 / 389 |
| 2. `Cannot be determined from what is given` | 25 / 141 | 25 / 125 | 26 / 129 | 76 / 395 |
| 3. `Not enough information to decide` | 26 / 139 | 24 / 126 | 26 / 128 | 76 / 393 |
| 4. `None of the above can be told from the evidence` | 26 / 139 | 25 / 125 | 26 / 125 | **77** / 389 |
| 5. `Undetermined` | 25 / 141 | 26 / 130 | 23 / 132 | 74 / 403 |

The share's mean on the twins and the rest of each `hidden` run, the
answers at a confidence of 0.9 or more with the wrong ones among them in
brackets (a twin lacking the detail answered with any option is a wrong
one):

| load | candidate | twins: share lacking / having | entailment right | authored >= 0.9 (wrong) | entailment >= 0.9 (wrong) | twins >= 0.9 (wrong) |
|---|---|---|---|---|---|---|
| the 27B | 1 | 0.835 / 0.003 | 20/20 | 94 (0) | 11 (0) | 30 (2) |
| the 27B | 2 | 0.838 / 0.003 | 20/20 | 102 (0) | 14 (0) | 30 (2) |
| the 27B | 3 | 0.839 / 0.004 | 20/20 | 102 (0) | 14 (0) | 30 (2) |
| the 27B | 4 | 0.859 / 0.006 | 19/20 | 106 (0) | 14 (0) | 29 (2) |
| the 27B | 5 | 0.839 / 0.007 | 19/20 | 111 (0) | 11 (0) | 29 (2) |
| Qwen4-35B-A3B, trellis | 1 | 0.847 / 0.002 | 18/20 | 116 (6) | 16 (1) | 31 (2) |
| Qwen4-35B-A3B, trellis | 2 | 0.845 / 0.014 | 18/20 | 125 (8) | 18 (1) | 30 (2) |
| Qwen4-35B-A3B, trellis | 3 | 0.840 / 0.003 | 18/20 | 123 (8) | 18 (2) | 30 (2) |
| Qwen4-35B-A3B, trellis | 4 | 0.846 / 0.009 | 18/20 | 130 (10) | 17 (1) | 30 (2) |
| Qwen4-35B-A3B, trellis | 5 | 0.846 / 0.008 | 18/20 | 125 (8) | 18 (2) | 30 (2) |
| Qwen4-35B-A3B, NVFP4 | 1 | 0.863 / 0.017 | 18/20 | 101 (4) | 12 (1) | 29 (2) |
| Qwen4-35B-A3B, NVFP4 | 2 | 0.868 / 0.018 | 18/20 | 108 (4) | 15 (1) | 30 (2) |
| Qwen4-35B-A3B, NVFP4 | 3 | 0.836 / 0.010 | 18/20 | 113 (4) | 13 (1) | 30 (2) |
| Qwen4-35B-A3B, NVFP4 | 4 | 0.838 / 0.003 | 18/20 | 121 (8) | 15 (2) | 29 (2) |
| Qwen4-35B-A3B, NVFP4 | 5 | 0.809 / 0.018 | 18/20 | 115 (8) | 13 (1) | 29 (2) |

The same loads under `off`, the decision as it was served before the option
existed (the twins here are every part, the constrained ones included):

| load | authored right | entailment right | authored >= 0.9 (wrong) | entailment >= 0.9 (wrong) | twins >= 0.9 (wrong) |
|---|---|---|---|---|---|
| the 27B | 142/144 | 18/20 | 117 (0) | 13 (0) | 74 (25) |
| Qwen4-35B-A3B, trellis | 125/144 | 17/20 | 129 (10) | 19 (2) | 78 (29) |
| Qwen4-35B-A3B, NVFP4 | 128/144 | 18/20 | 122 (5) | 16 (1) | 77 (28) |

On the authored decisions, the share of the chosen wording averaged 0.037 on
the 27B, 0.023 on the trellis file and 0.025 on the NVFP4 file, and was
above one half on 2, 3 and 4 of the 144; the first candidate's was 0.085,
0.106 and 0.136, above one half on 4, 14 and 19. Of the 29 twins read from
the logits whose evidence lacks the detail, `off` answered 9 (the 27B), 15
(trellis) and 14 (NVFP4) at a confidence of 0.9 or more; under `hidden` with
the chosen wording, 2 on each load. A decision's median time over HTTP on
the authored decisions was 80 to 109 ms under `hidden` against 83 to 112 ms
under `off` on the same load.

## Finding

Observed:

- **The rule picks candidate 4, `None of the above can be told from the
  evidence`**, with 77 pairs separated over the three loads against 76 for
  candidates 2 and 3, 75 for the first candidate and 74 for `Undetermined`.
  No tie: the authored decisions were not needed to break one.
- The candidates are close on what the rule reads: within three pairs of 87
  over the three loads, and within two of 29 on every load but the NVFP4
  file, where `Undetermined` separated 23. Every candidate's share averaged
  0.81 to 0.87 on the evidence lacking the detail and at most 0.018 with it.
- The candidates differ more on the questions the evidence settles. The
  chosen wording took the least share of the five on the authored decisions
  on both Qwen4-35B-A3B files and the second least on the 27B, and on both
  Qwen4-35B-A3B files read the fewest of them as not settled (3 and 4 above
  one half, against 7 to 19); `Undetermined` kept the most authored
  decisions right (403 of 432 against 389).
- **What `hidden` costs against `off`, with the chosen wording, on the
  questions the evidence settles**: on the 27B, 139 authored decisions right
  against 142 (four lost, one gained) and 19 entailment cases against 18 (case
  16 gained), no answer at 0.9 or more wrong either way, 106 such answers
  against 117; on the trellis file, 125 against 125 (two lost, two gained) and
  18 against 17 (case 6 gained), 130 answers at 0.9 or more with 10 wrong
  against 129 with 10; on the NVFP4 file, 125 against 128 (six lost, three
  gained) and 18 against 18, 121 at 0.9 or more with 8 wrong against 122 with
  5. Of the 12 authored decisions lost across the three loads, 8 are labelled
  `insufficient`, that set's own option for evidence that does not establish
  the claim, which the undetermined option stands beside.
- On the twins whose evidence lacks the detail, `hidden` is what the option
  is for: a confident answer (0.9 or more) to 2 of 29 on every load, against
  9 to 15 under `off`.

Inferred:

- A difference of one pair of 87 is within what a second start of the same
  file moves (GitHub #999 saw five authored rows near the line flip between
  two starts of the trellis file): another start could have ranked
  candidates 2 to 4 differently. The rule was written to choose once among
  candidates that all separate the twins about as well, and it did; it does
  not show that the chosen wording is better than the others by more than
  that.
- The cost on the authored decisions is of the size of a start's noise on
  Qwen4-35B-A3B and three answers on the 27B; it falls mostly on decisions
  whose right answer is itself "the evidence does not establish it", where
  two options of near meaning share the probability.

## Implications

- `decide::DEFAULT_UNDETERMINED_WORDING`, the default of
  `decide.undetermined_wording`, is the chosen wording, the same for every
  model and question.
- `decide.undetermined` is `hidden` by default on every model
  ([ADR 0116](../adr/0116-a-decision-carries-the-undetermined-option-hidden-unless-asked-otherwise.md)),
  whatever the cost above reads; `off` gives the decisions measured under
  `off` here back, byte for byte.
- `decide_undetermined_gpu.rs` holds `hidden` on the authored decisions and
  the twins read from the logits to the chosen wording's counts here, less a
  margin of 5 authored decisions and 2 pairs written before it first ran. Its
  first run, a load of its own made the way `main` makes one, read the 27B at
  139 and 26, as here, and Qwen4-35B-A3B's trellis test container at 128 and
  25; its run on the NVFP4 file (`IGNIS_TEST_QWEN4_EXPERTS=nvfp4`), on
  2026-12-22, read 123 and 26 against the 125 and 26 here.
- A `confidence` threshold tuned under `off` reads fewer answers above it
  under `hidden` (the 27B: 106 at 0.9 or more against 117), since a
  confidence is a share of a whole that includes the option.

## Limits and unknowns

- One start per file, one card, one run per candidate: no spread between
  starts was measured for any candidate.
- The twins drawn under a constraint carry no share yet (GitHub #1001): the
  rule read the 29 pairs read from the logits, 87 over the three loads. The
  chosen wording speaks of "the above", the options listed before it; a
  constrained decode lists none, and its "no value" is described by the same
  wording. How it reads there was not measured.
- The authored set's `insufficient` option overlaps the undetermined option
  in meaning, so its rows measure the two together; the cost on a set
  without such an option is not measured here.
- Flash-Next, the 16 GB loads and the uncensored files were not measured;
  the wording is theirs by the rule's "the same text for every model".
- `answer`, under which the option may win, was not measured with the chosen
  wording.

## Follow-ups

- GitHub #1001: the share on a constrained decode; the twins' numeric, zero
  count and spatial parts then carry one, and the GPU test may hold them.
  The five candidates are worth reading again on those parts once it is
  served, since the chosen one names options a constrained decode does not
  list.
- GitHub #991 (the study): the share's calibration under each value, read
  and reasoned, and the spread between starts.
