# The undetermined option's wording, chosen on the twin set, and what `hidden` costs against `off`

- Kind: experiment
- Status: current
- Observed: 2026-12-22
- Last verified: 2026-12-22
- Scope: serving / `/v1/decide`'s undetermined option (`decide.undetermined_wording`, `decide.undetermined`) on the
  27B and Qwen4-35B-A3B's trellis and NVFP4 files on the RTX 5090; bench / `make bench-decisions`
- Topic: decide-options
- Related: [GitHub #1000](https://github.com/gpillon/ignis/issues/1000), [GitHub #997](https://github.com/gpillon/ignis/issues/997), [GitHub #998](https://github.com/gpillon/ignis/issues/998), [GitHub #999](https://github.com/gpillon/ignis/issues/999), [Qwen4-35B-A3B answers `/v1/decide`](2026-12-19-qwen4-35b-a3b-answers-v1-decide.md)
- Superseded by: none
- Summary: The rule and the five candidate wordings of the undetermined option, written down before any run; the figures and the wording the rule picks follow.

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

Written after the runs.

## Finding

Written after the runs.

## Implications

Written after the runs.

## Limits and unknowns

Written after the runs.

## Follow-ups

Written after the runs.
