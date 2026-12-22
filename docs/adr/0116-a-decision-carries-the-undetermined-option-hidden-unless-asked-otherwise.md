---
status: proposed
---

# A decision carries the undetermined option, hidden, unless it is asked otherwise

A `noul`, `choice` or `score` whose request and question leave `undetermined` unset is answered under the server's
`decide.undetermined`, `hidden` by default on every model. The prompt offers the undetermined option after the
declared options, with an answer token of its own, described by `decide.undetermined_wording`; the option takes its
share and never wins. The declared options' probabilities then sum to less than 1, a `choice`'s `confidence` is its
winner's share of the whole, and the answer carries the option's share as `undetermined`. A `number`, a `scalar`, and
a `point` or `box` by the digit chain carry it as "no value": `null` offered at the decode's first step beside the
digits, said in the prompt by `decide.no_value_wording`, the value drawn from the digits all the same. The default
passes by a `locate`, which keeps its own not-found, a `point` or `box` the attention heads answer, which read no
"no value", and a constrained decode on a load whose tokenizer does not spell `null` as one token. `off` is the
decision as it was served before the option existed, prompt and answer byte for byte.

Without the option a readout's probability is spread among the declared options alone, so a model asked a question
its evidence does not settle still answers one of them, often at a confidence near 1: under `off`, 9 to 15 of the twin
set's 29 readouts over an evidence that lacks the deciding detail came back at 0.9 or more, on the 27B and on
Qwen4-35B-A3B's two files. Hidden, the option says how much belief went to "the evidence does not settle this", and
the answer a caller reads is still there
([finding](../findings/2026-12-22-the-undetermined-options-wording-and-what-hidden-costs.md)).

This departs from the decision API whose wire shape `/v1/decide` copies (ADR 0034): its client reads probabilities
that sum to less than 1, and one key more, though its answer is still one of its own options. A client that needs that
API's arithmetic asks `off`, on the request or by `decide.undetermined`.

Both texts name no kind of evidence and each is one text for every model, the wording for every readout and the "no
value" text for every constrained kind, so a share means the same on a text and on an image, and two models' shares
compare. Each was chosen among five candidates by a rule written before its run (the finding above,
and [the "no value" one](../findings/2026-12-22-a-constrained-decode-says-no-value.md)).

## Considered Options

- **`off` by default, as the copied API answers.** The signal stays one a caller must know to ask for, and a caller
  who never learns of the field keeps reading a confident answer to a question its evidence does not settle.
- **`answer` by default.** A `choice` may then come back with no option, which a client of the copied API cannot
  read.
- **A default or a wording for each model.** A share would then mean something different on each model.

## Consequences

- A threshold on `confidence` tuned before the option existed is tuned again, or asked with `off`.
- A constrained decode asked with no `undetermined` runs a prompt that offers `null`, and its value can move: with the
  chosen text both models kept the 34 answers measured before and moved one settled twin each. The option costs no
  step; under `answer` a decode the evidence does not settle ends at its prefill.
- The 27B's decision GPU gates and Qwen4-35B-A3B's of GitHub #990 answer under `off`, the prompt they were recorded
  on (`decide_arms::recorded_decide`); `decide_undetermined_gpu.rs` holds `hidden` on the readouts and
  `decide_no_value_gpu.rs` on the constrained decodes.
