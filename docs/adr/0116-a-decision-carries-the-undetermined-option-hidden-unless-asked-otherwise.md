---
status: proposed
---

# A decision carries the undetermined option, hidden, unless it is asked otherwise

A `noul`, `choice` or `score` whose request and question leave `undetermined` unset is answered under the server's
`decide.undetermined`, and that default is `hidden` on every model. The prompt offers the undetermined option after
the declared options, with an answer token of its own, described by `decide.undetermined_wording`
(`decide::DEFAULT_UNDETERMINED_WORDING`); the option takes its share and never wins. The declared options'
probabilities are then shares of the whole and sum to less than 1, a `choice`'s `confidence` is its winner's share
of that whole, and the answer carries the option's share as `undetermined`. `off` stays the decision as it was served
before the option existed, prompt and answer byte for byte, and the configuration turns the default to `off` or
`answer`. The default does not reach a constrained decode (`number`, `scalar`, `point`, `box`) until its "no value"
is served (GitHub #1001), nor a `locate`, which keeps its own not-found.

Without the option a readout's probability is spread among the declared options alone, so a model asked a question
its evidence does not settle still answers one of them, often at a confidence near 1: under `off`, 9 to 15 of the twin
set's 29 questions read from the logits over an evidence that lacks the deciding detail came back at 0.9 or more, on
the 27B and on Qwen4-35B-A3B's two files. With the option hidden, the same answer says how much of the model's belief
went to "the evidence does not settle this", and what a caller reads as the answer, a declared option, a yes or a no,
a level, is still there. The figures, what `hidden` costs against `off` on the questions the evidence settles, and
how the wording was chosen are in the
[finding](../findings/2026-12-22-the-undetermined-options-wording-and-what-hidden-costs.md).

This departs from the decision API whose wire shape `/v1/decide` copies (ADR 0034). A client of that API sends no
`undetermined` and reads probabilities that sum to 1; it now reads probabilities that sum to less, and one key more.
Its answer is still one of its own options, since a hidden option never wins. A client that needs that API's
arithmetic asks `off`, on the request or by the server's `decide.undetermined`.

The wording names no kind of evidence and is the same text for every model and every question, so a share means the
same thing on a text and on an image, and two models' shares can be compared. It was chosen once among five
candidates by a rule written before the run (the finding): the most twin pairs separated, summed over the three
loads.

## Considered Options

- **`off` by default, as the copied API answers.** The signal stays one a caller must know to ask for, and a caller
  who never learns of the field keeps reading a confident answer to a question its evidence does not settle.
- **`answer` by default.** A `choice` may then come back with no option, which a client of the copied API cannot
  read.
- **A default or a wording for each model.** A share would then mean something different on each model.

## Consequences

- A threshold on `confidence` tuned before the option existed is tuned again, or asked with `off`.
- The 27B's decision GPU gates and Qwen4-35B-A3B's of GitHub #990 answer under `off`, the prompt they were recorded
  on (`decide_arms::recorded_decide`); `decide_undetermined_gpu.rs` holds `hidden`, the default, on the authored
  decisions and the twin set.
