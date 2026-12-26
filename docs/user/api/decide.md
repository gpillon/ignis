---
title: "Decisions: a System One-compatible API"
description: "POST /v1/decide and POST /v1/systemone: the System One API's typed decisions, answered from one prefill of the model's distribution, plus locating a line or an item."
sidebar:
  order: 10
  label: "Decisions (System One)"
---

ignis serves the **System One API**, the typed-decision API the Jev model is
served under, on its own model. The same handler answers on two routes,
**`POST /v1/systemone`**, System One's own, and `POST /v1/decide`, so a client
written for System One reaches ignis by changing its base URL. The wire shape
is copied, not invented: one `state`, a map of `questions`, typed answers with
a probability on each, and System One's own error statuses (a request body
that fails validation is a `422`). The one field that differs is `model`: leave
it out or name the model ignis serves, since a Jev model name is refused with
`422 model_not_found`. A decision runs in the `agent` lane class where every
other route defaults to `interactive`, since it holds no residency and takes no
decode lane; a caller whose single decision really is interactive says so with
an `@interactive` suffix on `model`. A fan-out of two or more questions keeps
the longest common prefix of its rendered questions until the fan-out ends;
questions of different kinds do not share their system text, so they have
none.

System One's three primitives (`noul`, `choice`, `score`) are read from the
logits of named answer tokens at a single position: **nothing is generated**,
they cost one prefill, and `usage.output_tokens` is 0 unless they
[reason first](#reasoning-before-the-answer). ignis adds five of its
own: `number`, `scalar`, `point` and `box` generate one constrained token per
step, so they cost a prefill plus a round per token after the first (a `point`
or `box` read off the calibrated attention heads costs the prefill alone), and
`locate` names a line or an item ([below](#finding-a-line-or-an-item)).

`number`, `scalar`, and a `point` or `box` answered by the digit chain are
constrained decodes: each step draws
from a permitted set of at most 32 tokens, and a set the leaf cannot honour is
refused, never truncated, since a constraint silently narrowed is a wrong
answer that looks like a right one. `number` reads a number digit by digit into
a field of fixed width, and `point` and `box` two or four of those; a `point`
is a digit chain only when asked for with `"method": "chain"`, on a load with
no calibrated pointing head, or, from 0.12.2, on an image outside the sizes a
file's heads answer, as it is or enlarged
([Qwen4-35B-A3B's](#pointing-from-the-heads-on-qwen4-35b-a3b)), and a `box`
may be asked for with `"method": "head"` instead where a file's head box was
admitted. `scalar` adds the closing brace to the alphabet, so
a number that is complete closes its own object instead of filling a field, and
its `digits` is a maximum. Its sign is the minus a model writes
after the answer's forced opening `{"value":`, a space and a `-`, wherever the
tokenizer spells that as one token.
The first token of a run is drawn by its prefill,
not by its first decode round, because a round returns the token the previous
call made ready. Each later token leaves with the round that draws it, so a run
ends on the round that draws its last token, and on a load with a drafter none
of its rounds drafts: each holds a permitted set. From 0.12.2 the first step
may also offer "no value", `null`, for a value the evidence does not hold
([below](#a-number-a-scalar-a-point-or-a-box-with-no-value)).

A `scalar`'s `uncertainty` is in units of the value: each digit's doubt,
`1 - p`, weighted by its place. A negative `scalar`
also answers with `sign`, `{"probability": p}`, the minus as the run drew it,
and its `uncertainty` counts it as `(1 - p) * 2 * |value|`, the distance to the
same number on the other side of zero. A positive answer has no `sign`: its first
digit was drawn against the minus, so that doubt is in the digit's.

A `point` or `box` read off the heads says `"method": "head"` in its answer. Its
`uncertainty` is the reading's resolution, not a spread: half an image token per
axis on a load with a head set, one token for a `point` on a load with the
pointing head alone. `region.share` is the confidence to act on, and not a
calibrated probability. With a head set the `point` is the centre of the
object's `extent`, which the answer carries in the image's pixels; without one
there is no `extent`, the point sits on the part of the object the pointing head
reads, and a head `box` is refused.

The body is one `state` and a map of `questions`:

```bash
curl http://127.0.0.1:8000/v1/decide \
  -H 'Content-Type: application/json' \
  -d '{"state":"Help! My payouts have been failing for 3 days.",
       "questions":{"queue":{"type":"choice",
                             "instructions":"Which queue should this ticket land in?",
                             "criteria":{"payouts":"Money leaving the account",
                                         "billing":"Money coming in",
                                         "fraud":"Suspected fraud or account takeover"}}}}'
```

From 0.12.2 the answer to a `noul`, `choice` or `score` also carries
`undetermined`, the share that went to "the evidence does not settle this",
and its probabilities sum to less than 1
([when the evidence does not settle the question](#when-the-evidence-does-not-settle-the-question)).

Object key order is preserved on the way in and out: options are answered in the
order the body declares them. A `state` that is an image — or an image plus
words — is what `point` and `box` answer against, in the image's own pixels.

Why the endpoint exists, what its confidence means, and the one failure nothing
in the response can show (the **answer mass**, charted on the metrics listener):
[ADR 0034](../../adr/0034-the-leaf-answers-without-generating.md). The Playground's
**Decide** tab builds these requests and shows the full distribution behind each
answer.

## Which models answer

| Model | What it answers |
|---|---|
| Qwen3.8-27B | every question |
| Qwen4-35B-A3B, from 0.12.2 | `noul`, `choice`, `score`, `number`, `scalar`, a `point` read off its attention heads on an image of at least its file's size, or on one the server enlarges to it, and by the digit chain on a smaller one ([below](#pointing-from-the-heads-on-qwen4-35b-a3b)), and a `box` by the digit chain, on a text `state` and on an image; a `locate` over the kinds each file serves, logs on both standard files and records on all four files ([its own](#a-locate-on-qwen4-35b-a3b)) |
| Qwen3.8-Flash-Next, from 0.12.2 | `noul`, `choice`, `score`, `number`, `scalar`, and a `point` or `box` by the digit chain, on a text `state` and on an image |

On Flash-Next no attention head is calibrated, so a `locate` is refused with
`422 locate_uncalibrated` and a `point` or `box` asked with
`"method": "head"` with `422 pointing_head_unavailable`; a `point` with no
`method` is answered by the digit chain, a prefill and a round per token
after the first. On Qwen4-35B-A3B a `locate` is answered over the kinds each
file serves ([below](#a-locate-on-qwen4-35b-a3b)), a `box` asked of the heads
is refused `pointing_head_unavailable`, and its heads answer a `point` from
the size its file was measured to pass at, a smaller image enlarged first.
0.12.1 answers `model_unsupported` to every decision on these two models.

Each model's answers are its own. On the 144 authored decisions the 27B
reads 139 right, Qwen4-35B-A3B's trellis file reads 128 and its NVFP4 file
130; its declared options hold the answer mass as the 27B's do, and a
decision takes 33 to 42 ms on an RTX 5090
([the measurement](../../findings/2026-12-19-qwen4-35b-a3b-answers-v1-decide.md)),
about 106 ms through HTTP on a server with the host's retained slots on, its
default ([what each model's confidence is worth](#what-each-models-confidence-is-worth)).
Flash-Next reads 137 right (136 under `hidden`), its declared options holding
over 0.9 of the mass on every decision, every number and image the other two
read, and the same answers with its MTP head as without; a decision takes
about 0.8 s on the same card, and a `point` on a 4,096 px image about 9 s
([its measurement](../../findings/2026-12-22-flash-next-answers-v1-decide.md)).
A threshold on `confidence` tuned on one model is measured again on another.

### Pointing from the heads on Qwen4-35B-A3B

From 0.12.2. On an image of at least its file's **head size**, counted in
image cells, Qwen4-35B-A3B answers a `point` with no `method` from its
attention heads in one pass, with the 27B's answer: `"method": "head"`, the
`region` with its `share`, and the object's `extent`. A smaller image, down to
the file's **enlarging floor**, the server enlarges to the head size for that
`point` alone, and the same heads answer, the `pixels`, `extent` and
`uncertainty` in the image you sent
([what it costs](#a-smaller-image-enlarged-for-the-heads)). On an image under
the floor the digit chain answers, as before, and its answer says
`"method": "chain"`. An image cell is one merged image token, 32 by 32 pixels
of the image as the server prepares it, so a square of side `s` pixels has
`(s / 32)²` cells and an image of any shape its own count: a 2,560 px square
is 6,400, a 1,920 by 1,080 px screenshot 2,040.

| File | A `point` from the heads | From a smaller image, enlarged | A `box` |
|---|---|---|---|
| Trellis | from 6,400 cells (a 2,560 px square) to 16,384 (4,096 px) | from 2,304 cells (a 1,536 px square) | the digit chain |
| NVFP4 | from 4,096 cells (2,048 px) to 16,384 | from 2,040 cells (1,920 by 1,080 px) | the digit chain |
| Uncensored trellis | from 6,400 cells, the trellis file's heads | from 2,304 cells | the digit chain |
| Uncensored NVFP4 | from 6,400 cells, the NVFP4 file's heads | from 2,040 cells | the digit chain |

Past 16,384 cells, the largest image measured, the chain answers too. Each
file's heads are keyed to its content hash, so a file of its own (a
fine-tune, a requantization) answers by the chain until it is calibrated.
`"method": "chain"` is the chain on every image, read as you sent it.
`"method": "head"` on an image under the floor or past the largest is refused
before any prefill, `422 image_outside_head_size`, naming the file's sizes and
the image's cells: send a larger image, or ask for the chain. No file's head
`box` was admitted, so a `box` with no `method` is the chain's on every image and one
asked of the heads is refused `422 pointing_head_unavailable`. With a
`reasoning_effort` the heads do not answer: a `point` with no `method` is the
chain's, and one asked of the heads is refused
`422 heads_uncalibrated_after_reasoning`. As on the 27B, a question the heads
answer refuses its own `undetermined: hidden` or `answer` (`422
undetermined_unsupported`), and the request's value and the server's pass it
by; a `point` the chain answers takes them as any chain answer does. On an
image under the head size, a `point` that sets its own `undetermined` to
`hidden` or `answer` and names no `method` is the chain's, on the image as
you sent it.

The sizes are the load's `model.point_head_cells`, `model.point_enlarge_cells`
and `model.box_head_cells`
([configuration](../reference/configuration.md#modelpoint_head_cells)),
patchable with a reload: unset, the file's own, as in the table; set, the
heads answer from that many cells instead, and an image is enlarged from that
many. A field moves only what the file's
calibration serves: no Qwen4-35B-A3B file serves a head `box`, so there
`model.box_head_cells` does nothing and a `box` stays the chain's. The
largest image is the file's own, 16,384 cells, the largest size measured: a
field set past it refuses the load, naming the field and the bound, and so
does an enlarging floor set under the file's own, the smallest that passed
([troubleshooting](../troubleshooting.md#a-load-refuses-a-head-size-past-the-largest-measured-or-an-enlarging-floor-under-the-smallest)).
On a file with no calibrated heads, and on a load without vision, they do
nothing.
The load says the heads and the sizes at start, on
`ignis.decide.pointing_head` (`point_cells`, `point_enlarge_cells`,
`point_largest_cells`, `box_cells`).

The sizes were measured on 240 fresh button scenes and 240 rectangle scenes
at each size, against the 27B's admission floors (230 of 240 buttons and
216 of 240 rectangles inside the target) and against the model's own digit
chain on the same scenes: the heads answer from the smallest size at which
they cleared the floors and the chain there and at every larger size
([the study](../../findings/2026-12-23-qwen4-35b-a3bs-pointing-heads-by-image-size.md)).
Buttons inside, heads against the chain:

| Size | Trellis | NVFP4 |
|---|---|---|
| 4,096 px | 230 / 213 | 235 / 210 |
| 3,072 px | 231 / 214 | 233 / 216 |
| 2,560 px | 237 / 209 | 234 / 210 |
| 2,048 px | 228 / 216, under the floor | 232 / 221 |
| 1,536 px | not read | 217 / 209, under the floor |

Rectangles land inside 237 to 240 of 240 at every size read. Under the
head sizes the heads still land inside more scenes than the chain and miss
only the floor. Asked again through this route on scenes no study read, one
size above each file's, the trellis file's heads landed inside 231 of 240
buttons and 239 of 240 rectangles at 3,072 px against the chain's 209 and
233, and the NVFP4 file's 237 and 240 at 2,560 px against 219 and 236. Their box, read in the point's pass, missed the buttons'
floor at 4,096 px (213 and 211 of 240), though it lands inside more boxes
than the chain's box.

#### A smaller image, enlarged for the heads

A `point` the heads answer on an enlarged image needs nothing from you: the
image you send is resized by the server to the file's head size, its aspect
ratio kept, and the answer is in your image's pixels. What changes is the
cost, and only for that question:

- **Time and context.** The question's prompt holds the enlarged image's
  tokens, at least 6,400 (4,096 on the NVFP4 file), whatever the image you
  sent, and takes 1.5 to 3 times the chain's time.
- **What it shares.** The enlarged image is the `point`'s own. The other
  questions of the request, a `box` and a `point` asked with
  `"method": "chain"` included, read the image as you sent it, so they do not
  share its prefill with the `point`, and neither does a chat over the same
  image; two `point`s the heads answer share the enlarged one, in one request
  or in two.
- **Room.** Where the load's `vision.max_tokens` or the request's other images
  leave no room for the enlarged image, or the text beside it and the
  enlarged image pass the context together, a `point` with no `method` is read
  on the image as you sent it, by the chain, and its answer says
  `"method": "chain"`. Asked of the heads by name it is refused: with no room
  in the vision budget, `422 image_outside_head_size`, which says so; past the
  context, `422 context_exceeded`, which gives the prompt's tokens and the
  context and does not name the enlargement.

Name `"method": "chain"` for the faster answer. To turn the enlargement off
for every request, set `model.point_enlarge_cells` to the file's head size:
a smaller image is then the chain's.

The floors were measured through this route, on 240 fresh button scenes and
240 rectangle scenes a size, against the same floors and the chain on the
same scenes
([the route test](../../findings/2026-12-24-qwen4-35b-a3bs-heads-answer-a-point-on-an-image-the-server-enlarges.md)).
Inside, heads against the chain, and the median time of a whole question on
an RTX 5090 in a release build, the host shared with other work:

| File, image sent | Buttons | Rectangles | Time, heads / chain |
|---|---|---|---|
| Trellis, 2,560 by 1,440 px | 233 / 203 | 240 / 234 | 1.30 / 0.63 s |
| Trellis, 1,536 px square | 231 / 213 | 238 / 234 | 1.26 / 0.43 s |
| NVFP4, 1,920 by 1,080 px | 231 / 220 | 240 / 234 | 0.77 / 0.51 s |
| NVFP4, 1,024 px square | 228 / 213, under the floor of 230 | 240 / 236 | 0.77 / 0.28 s |
| Uncensored trellis, 1,536 px square | 236 / 221 | 240 / 236 | 1.23 / 0.42 s |
| Uncensored NVFP4, 1,920 by 1,080 px | 234 / 202 | 240 / 238 | 1.31 / 0.50 s |

The standard files' floors pass by one button each, within what another set
of scenes could move. The sizes between a file's floor and its head size are
served on the floor's measurement: a 1,536 px square on the NVFP4 file was
read by this route on 60 scenes only, 57 buttons inside, where the floor's
share would be 58. The scenes are drawn, not screenshots.

## When the evidence does not settle the question

From 0.12.2. A `noul`, `choice` or `score` shares its probability among the
options it declares, so a model asked to choose between two options the
evidence does not mention still answers one of them, and may answer it at
0.97. A decision therefore offers one more option, the undetermined option,
standing for "the evidence does not settle this", with an answer token of its
own. `undetermined` says how: on the request, for every question, and on a
question, which wins over the request's. Left out of both, the server's
`decide.undetermined` applies, and that is `hidden` on every model unless
the server is configured otherwise:

```bash
curl http://127.0.0.1:8000/v1/decide \
  -H 'Content-Type: application/json' \
  -d '{"state":"Marco has to go to school.",
       "questions":{"scarf":{"type":"choice",
                             "instructions":"Which scarf does Marco put on?",
                             "criteria":{"red":"The red scarf","green":"The green scarf"}}}}'
```

The answer has this shape (the figures are an illustration, not a
measurement):

```json
{"type": "choice", "choice": "red", "probabilities": {"green": 0.08, "red": 0.21},
 "confidence": 0.21, "undetermined": 0.71}
```

- **`hidden`**, the default: the option takes its share and never wins. The
  declared options' `probabilities` are shares of the whole and **sum to less
  than 1**, the answer carries the option's share as `undetermined`, and a
  `choice`'s `confidence` is its winner's share of that whole. A `noul` is
  yes's share: a no is `1 - noul - undetermined`, told apart from "the
  evidence does not say".
- **`answer`**: as `hidden`, and the option may win. A `choice` it wins comes
  back with `"choice": null`, its `confidence` the option's share. A `noul`
  and a `score`, which have no winner, read as under `hidden`.
- **`off`**: no option. The prompt, the answer tokens and the answer are the
  ones served before the option existed, byte for byte, so a threshold tuned
  on them keeps its meaning.

**What the share means.** `undetermined` is how much of the model's
probability, over the declared options and the undetermined option together,
went to "the evidence does not settle this". Above one half, the model reads
the evidence as not settling the question. On the twin set, questions asked
of an evidence that lacks the detail deciding them and of the same evidence
with it, the share averaged 0.84 to 0.86 without the detail and under 0.01
with it, on the 27B and on both Qwen4-35B-A3B files, and was above one half
without the detail and below it with it on 25 or 26 of 29 pairs; under
`off`, 9 to 15 of the 29 questions without the detail were answered at a
confidence of 0.9 or more, under `hidden` 2. It is a reading of the model,
not a calibrated probability. On the questions the evidence settles it costs
a few answers: of the 144 authored decisions the 27B answered 139 right
against 142 under `off`, Qwen4-35B-A3B's trellis file 125 against 125 and
its NVFP4 file 125 against 128, and of the entailment set's twenty, 19, 18
and 18 against 18, 17 and 18
([the measurement](../../findings/2026-12-22-the-undetermined-options-wording-and-what-hidden-costs.md)).

**The answers served before 0.12.2.** Ask with `"undetermined": "off"`, on
the request or on a question, and the decision is the one served before the
option existed, byte for byte: its probabilities sum to 1, as a client
written for the System One API expects, and a `confidence` threshold tuned on
them keeps its meaning. An operator turns the default for every request that
says nothing to `off`, or to `answer`, with `--decide-undetermined off`
(`decide.undetermined: off` in the config file); the field changes live
([prompting](../configuration/prompting.md)).

A `score`'s `score` and `confidence` are computed on its levels alone, as if
the option's share were not there, so it does not drag a rating towards the
lowest level; its `probabilities` are shares of the whole, `undetermined`
beside them. The option costs no prefill of its own: it is one more entry in
the prompt's list of options, after the declared ones, which keep their
letters. A question that already uses every letter the model's tokenizer can
name has none left for it: the server's default passes it by, and asked for,
on the question or by the request, the option is refused
(`alphabet_exhausted`).

`decide.undetermined_wording` is what the prompt says the option means:
`None of the above can be told from the evidence` by default, the same text
for every model, question and kind of evidence, chosen by measurement among
five candidates that name no kind of evidence
([the measurement](../../findings/2026-12-22-the-undetermined-options-wording-and-what-hidden-costs.md)).
It changes live too; a wording of your own is one nobody has measured.

Refused before any prefill, `422`: a value other than `hidden`, `answer` or
`off`, on the request or on a question (`undetermined_unknown`); the field
on a `locate`, which keeps its own `found`
([below](#finding-a-line-or-an-item)), and `hidden` or `answer` on a `point`
or `box` the heads answer, which reads no "no value", both of which the
request's value passes by (`undetermined_unsupported`); and `hidden` or
`answer` asked of a `number`, `scalar`, `point` or `box`, on the question or
by the request, on a model
whose tokenizer does not spell `null` as one token
(`undetermined_unnameable`): ask them with `"undetermined": "off"`. The
server's default does not reach them on such a model, nor a `locate`.

### A number, a scalar, a point or a box with no value

A `number`, a `scalar`, and a `point` or `box` answered by the digit chain take
`undetermined` too, from 0.12.2. Their first step offers **"no value"**, `null`
in the answer's own object (`{"value":null}`, `{"x":null}`, `{"x0":null}`),
beside the digits, and the prompt says so after the reply's form in a text of
its own, `decide.no_value_wording`, the same on every model and for every one
of these kinds (the option's wording describes one more option in a list, and
these questions list none). The probability that step gives `null` is the
answer's `undetermined`:

- **`hidden`**: the value is drawn from the digits all the same, as under
  `off`, and the answer carries `null`'s share beside it.
- **`answer`**: `null` may be drawn. Where it is, the decode ends there, one
  token generated, and the answer has no value: `"number": null`,
  `"value": null` on a `scalar`, `"pixels": null` on a `point` or `box`,
  nothing to point at, with `undetermined` and none of the reading's other
  fields.

The answer then has this shape (an illustration):

```json
{"type": "number", "number": null, "undetermined": 0.93}
```

A value's digits keep their probabilities among the digits alone, so its
`uncertainty` reads as under `off`, and `undetermined` stands beside it. Zero
is a number: on the twin set's five counts of zero both models answered 0
under `hidden` and under `answer`. The option takes no
step of its own, so a decode costs what it costs under `off`, and one that
draws `null` costs its prefill alone; a `point` or `box` the attention heads
answer reads no "no value" and refuses `hidden` or `answer` on its question
(`undetermined_unsupported`), while the request's and the server's pass it by.
Under the `hidden` default every other constrained decode carries it, and its
prompt is not the one served before 0.12.2: ask with `"undetermined": "off"`
for that one.
`null` must be one token of the model's tokenizer, which the load checks: on
the 27B and Qwen4-35B-A3B it is.

`decide.no_value_wording` is `If the evidence does not give the answer, reply
with {null} instead.` by default, where `{null}` stands for the answer's
object with no value; a `{form}` in a text of your own puts the question's
sentence giving the reply's form where it stands, and a text without one
follows it. The default was chosen among five candidates, on the 27B and on
Qwen4-35B-A3B, as the only one that kept every answer measured before and
separated the numeric pairs below on both; it changes live, and a text of
your own is one nobody has measured. A sentence
saying that a count of none is 0 made the share fall where the evidence
lacks the value, to 6 of 18 numeric pairs on Qwen4-35B-A3B.

On the twin set's eighteen numeric pairs the share was over one half without
the value and under it with it on 17 on the 27B (0.88 against 0.01 on
average) and on 17 on Qwen4-35B-A3B's trellis file (0.93 against 0.04); a
weighing scale with its display hidden read as a value on both. The prompt
that offers `null` is not the one served under `off`, and it moved a settled
value on one question in eighteen on each model: three apples in a two-digit
field read 30 on the 27B, and a thermometer's -7.5 read 7.5 on Qwen4-35B-A3B;
ask with `"undetermined": "off"` for the values served before. Of 34
questions measured before the option, both models answered all right under
`hidden`
([the measurement](../../findings/2026-12-22-a-constrained-decode-says-no-value.md)).

## A temperature for each model's answers

From 0.12.2 an operator can soften or sharpen what a model's decisions
report, without touching a client: `model.decision_temperature`, 1 by default,
one value for each text model (`--model-decision-temperature 1.5`, or a single
model's own with `--qwen435ba3b-model-decision-temperature 1.5` or
`model.qwen435ba3b.decision_temperature` in the config file; the
[configuration reference](../reference/configuration.md) lists it). It takes
0.1 to 10 and is read when the model loads.

Every probability a decision reports comes from the model's logits divided by
it: a `noul`, the `probabilities` and `confidence` of a `choice` and a
`score` (and so the `score` itself), the `undetermined` share beside them
(a constrained decode's "no value" share too),
and the probability of each digit a `number`, `scalar`, `point` or `box`
draws, with the `uncertainty` summed from them. Above 1 the answers soften
toward even odds; below 1 they sharpen. What is answered does not move: a
`choice` has the same winner and a number the same digits at any
temperature. At 1 every figure is the one the model reads, to
the last digit. An answer that did change between two temperatures was read
another way, which a question asked again no longer is on Qwen4-35B-A3B and
can still be on the other models
([the same question asked again](#the-same-question-asked-again)).

A `locate` reads its candidates at 1 whatever the setting, so its `found` and
its `pointers` keep the thresholds they were measured at, and a `point` or
`box` read from the attention heads has no logits to divide. The answer mass
on the metrics listener is the model's own at any temperature.

### What each model's confidence is worth

Measured on an RTX 5090 over the 144 authored decisions read under `hidden`,
the default, each model served with its defaults
([the study](../../findings/2026-12-22-what-each-models-confidence-is-worth-on-v1-decide.md)):

| Model | Right | Answers at 0.9 or more, of them wrong | The temperature that fits | At the one proposed |
|---|---|---|---|---|
| Qwen4-35B-A3B, NVFP4 file | 125 | 121, 8 wrong | 2.39 | 2.5: 75, 2 wrong |
| Qwen4-35B-A3B, trellis file | 125 | 130, 10 wrong | 2.85 | 2.5: 103, 2 wrong |
| 27B | 139 | 106, none wrong | 0.75 | 0.75: 118, none wrong |
| 27B, 16 GB file (`rtx-16gb`) | 141 | 96, none wrong | 0.67 | 0.75: 118, none wrong |
| Qwen4-35B-A3B, uncensored trellis file | 129 | 126, 8 wrong | 2.41 | 2.5: 76, 1 wrong |
| Flash-Next | not measured | | | |

Qwen4-35B-A3B is too sure: an answer it gives at 0.9 or more is wrong one
time in thirteen to sixteen, and at 2.5 one or two times in 75 to 103, with
fewer answers that sure. The 27B is a little unsure: every answer it gave at
0.5 or more was right, and at 0.75 more of them clear 0.9, still none wrong.
The default stays 1 for every model: a threshold on `confidence` you tuned at
1 moves with the temperature, so measure it again after setting one.

A reasoned decision (`reasoning_effort`, below) is right more often on
Qwen4-35B-A3B (140 to 143 of the 144 against 123 to 130 read), and reports
0.99 or more on nearly every answer, the wrong ones too, at any of these
temperatures: its `confidence` no longer tells a doubtful answer.

Two more things move what a decision reports:

- **The order of the options.** Asked again with its options listed the
  other way round, Qwen4-35B-A3B answers differently on 17 to 33 of the 144
  authored choices, the 27B on 2 to 7. The mean of each option's two shares
  would be right on 132 to 138 on Qwen4-35B-A3B, against 123 to 130 in the
  declared order; ignis serves the declared order alone, and a client can ask
  twice.
- **Where the prompt was cut, before this was held.** The table was read
  while the host's retained slots, on by default, made a decision's last
  tokens a short piece of their own, which the model computes otherwise: a
  share read so was 2.3 in log-odds from the same one read with
  `--reuse-retained-host 0` on Qwen4-35B-A3B, with 12 answers of 288 turned,
  and 0.7 on the 27B. From 0.12.2 no question is cut so
  ([below](#the-same-question-asked-again)), and its shares are the ones read
  without the slots. The temperatures proposed here have not been fitted again
  on them.

## Reasoning before the answer

From 0.12.2. A `noul`, `choice` or `score` read from the logits is the
model's answer before any reasoning. On the twenty cases of `/v1/decide`'s
entailment set, read from the logits, the 27B is right on 17 and
Qwen4-35B-A3B on 18; asked to reason first, at each model's default effort on
an RTX 5090 under `"undetermined": "off"`, the 27B was right on 19 and
Qwen4-35B-A3B's NVFP4 file on all 20
([the measurement](../../findings/2026-12-22-a-reasoned-decision-on-the-entailment-set.md)).
`reasoning_effort` asks for such a **reasoned decision**: the model writes a
short reasoning first, and its answer is then read exactly as an unreasoned
one is.
It goes on the request, for every question, and on a question, which wins
over the request's:

```bash
curl http://127.0.0.1:8000/v1/decide \
  -H 'Content-Type: application/json' \
  -d '{"state":"The renewal was signed on 3 March, after the price review.",
       "reasoning_effort":"low",
       "include_reasoning":true,
       "questions":{"supported":{"type":"noul",
                                 "instructions":"Does the text show the price review came before the renewal?"}}}'
```

- **What it takes.** The efforts chat completions takes, rounded to one the
  loaded model's template takes as there: the 27B's are `low`, `medium` and
  `xhigh`, Qwen4-35B-A3B's `low`, `high` and `xhigh`
  ([reasoning](../concepts/reasoning.md#thinking-and-its-budget)). `none`, the
  default, is the decision without a reasoning, prompt and answer the ones
  served before, and costs no token. The server's own thinking defaults for
  chat never reach a decision: one that names no effort is not reasoned.
- **How it is answered.** Each reasoned question writes its reasoning in a
  request of its own, which holds a decode lane while it writes, as any
  request that generates does; questions do not share a reasoning. The
  answer is then read at the position after the reasoning's `</think>` and
  the answer's opening: from the answer tokens' logits for a `noul`, `choice`
  or `score`, under the forced opening and its digits for a `number`,
  `scalar`, or a `point` or `box` by the digit chain. It is never parsed from
  the text, so its shape, its probabilities and `undetermined` are the ones
  [above](#when-the-evidence-does-not-settle-the-question), under each of its
  values. The read claims the prompt its reasoning was written after, so
  the state is not prefilled again while the server has room to keep it.
- **Which questions take one.** Every question read from the logits or
  drawn under a constraint: `noul`, `choice`, `score`, `number`, `scalar`,
  and a `point` or `box` by the digit chain. A `locate` by the shortlist
  reasons before its last labelled `choice` and nowhere else: each step of
  that last request (the `choice`, its "none" variant, a folded log's yes/no)
  reasons on its own, over the candidates the heads kept, which are the ones
  the `locate` has without an effort. The narrowing is not reasoned. Its
  `reasoning_content` is that `choice`'s, and its usage counts every step's.
  The attention heads were chosen reading right after the question, so a
  `point` or `box` they answer and a `locate` by the vote are read after a
  reasoning only where the loaded file's calibration admits it, by a
  measurement on the scenes they were admitted on. On the 27B
  ([measured](../../findings/2026-12-22-the-27b-heads-after-a-reasoning.md))
  the heads' `point` takes a reasoning: with no `method` or with
  `"method": "head"` it is read off the heads after it, about ninety tokens
  and half a second more on a 1024 px image. The head `box` and the vote do
  not: a `box` or `locate` asked with `"method": "head"` or `"vote"` refuses
  the effort, and a `box` with no `method`, the digit chain's, reasons as
  any chain answer does. Where a load's calibration does not admit the
  heads' point either, a `point` with no `method` asked with an effort is
  answered by the digit chain (its answer says `"method": "chain"`), as
  on every Qwen4-35B-A3B file.
- **The limit.** A reasoning still open after `decide.thinking_budget`
  tokens (`--decide-thinking-budget`, 2,048 by default, patchable live) is
  closed for the model, with the sentence and the `</think>` chat completions
  forces at its own thinking budget, and the answer is read all the same.
  `max` runs under the same limit.
- **What it costs.** The reasoning's tokens, and a second, short prefill
  for the read. On the entailment set Qwen4-35B-A3B reasoned 119 tokens a
  case on average and the 27B 220, the longest about 600 on either, and a
  case took 0.13 to 1.2 seconds on Qwen4-35B-A3B and 0.4 to 2.5 on the 27B
  on an RTX 5090, where a readout takes a few tens of milliseconds. The
  tokens are in `usage.output_tokens`, and in
  `usage.output_tokens_details.reasoning_tokens`, which is there only when a
  question reasoned, a question whose answer then failed included; what the
  server fed after a reasoning (a close, the answer's opening) is in
  `usage.input_tokens`. A reasoned question is held to one request timeout,
  its reasoning and its read together, counted from when it is asked
  ([deadlines](deadlines.md)).
- **Its text.** With `"include_reasoning": true` each reasoned answer carries
  its reasoning, as written, in `reasoning_content`; an answer that is an
  `error` carries none. Its tokens are counted either way.
- **When it is worth it.** For a question the evidence settles only through
  an inference: whether a text supports a claim, an order of events, a count
  or a comparison. A question whose answer the evidence states outright gains
  nothing from a reasoning and pays for it. The reasoning is sampled as a
  chat's is, so the same request can reason, and answer, differently twice;
  a threshold tuned on unreasoned answers is measured again reasoned.

Refused before any prefill, `422`: an effort that is not one of `none`,
`minimal`, `low`, `medium`, `high`, `xhigh` or `max` (`off` is `none`), on
the request or on a question (`reasoning_effort_unknown`); an effort, the
request's or a question's, beside `"enable_thinking": false`
(`malformed_request`); a template that cannot
close a reasoning before a decision's answer (`reasoning_effort_unsupported`);
a state whose prompt, with a reasoning at its limit, would not fit the
context (`context_exceeded`); and an effort, on the question or by the
request, on a `point` or `box` asked with `"method": "head"` or a `locate` by
the vote where the loaded file's calibration does not admit its heads after a
reasoning (`heads_uncalibrated_after_reasoning`; on the 27B a head `box` and a
vote, on Qwen4-35B-A3B a `point` asked of the heads): ask them with
`"reasoning_effort": "none"`, a `point` or `box` with `"method": "chain"`, or
a `locate` by the shortlist. Thinking turned on by
`enable_thinking` or `chat_template_kwargs` is refused
`thinking_unsupported`: only `reasoning_effort` closes the reasoning before
the answer is read.

## Finding a line or an item

To ask *which* line of a log, element of a list or sentence of a text answers an
instruction, ask a `locate` (GitHub #275, #278). It generates nothing and
writes nothing into the state: calibrated attention heads narrow the text to a
few candidates, and a labelled `choice` decides among them. The text may be far
longer than the context — a log of a million tokens, a document, an API's
answer of thousands of records:

```bash
curl http://127.0.0.1:8000/v1/decide \
  -H 'Content-Type: application/json' \
  -d '{"state":{"service":"billing","log":"09:21 INFO gateway: GET /v1/orders 200\n09:21 ERROR billing: provider returned 503\n09:22 INFO auth: user 61 signed in"},
       "questions":{"cause":{"type":"locate",
                             "instructions":"Which line says the card processor was unavailable?",
                             "within":"/log"}}}'
```

```json
{"type": "locate", "kind": "prose", "method": "shortlist", "compression": "none",
 "found": 0.98,
 "segment": 1, "value": "09:21 ERROR billing: provider returned 503", "confidence": 0.999,
 "ranking": [{"segment": 1, "share": 0.999}, {"segment": 0, "share": 0.0004}, {"segment": 2, "share": 0.0001}],
 "pointers": [{"segment": 1, "value": "09:21 ERROR billing: provider returned 503", "share": 0.999}],
 "shortlist": {"candidates": 3, "rows": 3, "segments": 3}}
```

- **The target** is the `state`, or the part `within` names (a JSON Pointer): a
  string, whose segments are its lines split on `\n` exactly, or a non-empty
  array, whose segments are its elements. `segment` numbers them from 0, the
  way `split("\n")` or the array index would — always into the state you
  sent, whatever was folded or windowed — and `value` is the segment as you
  sent it. A segment's keys are the prompt tokens holding most of its bytes,
  found from the byte range recorded as the state was written, never by
  searching the text, so two identical lines are two segments; an empty or
  all-whitespace one keeps its index and owns no key. The reading prompt puts
  the evidence alone in the system message (layout L1) and reads at the copy
  scaffold `{"quote":"`.
- **`kind`** names the reading: `log`, `prose` or `records`, or `auto` (the
  default). `auto` says `records` for an array of two or more JSON objects;
  otherwise it folds the target's first 2,000 non-blank segments into
  templates and says `log` when at least half of them fall in templates of
  two or more, `prose` otherwise, as over the three unlike lines above. The
  answer names what it resolved.
- **`compression`**: `template_fold` (the default for a log) folds the log
  into templates and their values first, so nothing near its length is ever
  prefilled; `none` (the default for prose and records) reads the text as it
  is.
- **`method`**: `shortlist` (the default) or `vote`, the head vote served
  before GitHub #278, unchanged — one prefill over at most 4,554 tokens on the
  served artifact (`locate_too_long` past that), no `found`, `pointers` its
  winner alone. Its `confidence` is how much the heads agree, not a calibrated
  probability.

What each combination does, costs and measured
([spec 22, issue #278](https://github.com/gpillon/ignis/issues/278); the
acceptance run's numbers are in
[the shortlist's acceptance](../../findings/2026-09-28-locate-shortlist-acceptance-partial.md)):

| | reads | cost | measured (exploratory) |
|---|---|---|---|
| `log` + `template_fold` (default) | the end heads keep 5 templates, a `choice` picks one; they keep 16 of its rows, a last `choice` over those rows' original lines picks the line; `found` | a few short prefills: 0.7-2.6 s median at 100K-1M tokens | 21 of 23 on a fresh cluster capture of 100K to 1M tokens |
| `log` + `none` | the end heads over the whole log, window by window, keep 16 lines; a `choice`; no `found` | each window's prefill | — |
| `prose` + `none` (default) | the sum heads keep 16 sentences; a `choice` over them inside their paragraphs; `found` | first question: each window's prefill (45-68 s per 200K tokens); then 1-4 s per window | a gold sentence picked 91.7% up to 200K tokens, 58% at 1M |
| `records` + `none` (default) | the end heads keep 16 records; a `choice` over them as one-line JSON; `found` | as prose | 58 of 60 up to 3,500 records, 29 of 30 at 10,000 |
| `records` + `template_fold` | the log route over the records as one-line JSON; no `found` | no long prefill: 1.3-1.7 s median | 52 of 60 |
| `vote` + `none` | the head vote | one prefill | 93.6% on short states |

Refused before any prefill: an unknown value (`kind_unknown`,
`method_unknown`, `compression_unknown`, each naming the accepted ones); a fold
under `vote` or of prose (`compression_unsupported`); `kind: records` on a
state that is not an array of objects, or `log`/`prose` on one
(`kind_mismatch`); `kind` or `compression` on any other type
(`kind_unsupported`, `compression_unsupported`); one segment longer than a
window (`locate_segment_too_long`); a load whose artifact nobody calibrated
(`locate_uncalibrated` — the load says which at start, `ignis.decide.locate`,
naming its heads and window); a fold's level-1 text past the context
(`context_exceeded`). Content-parts states are refused too. A step rendered
from an earlier step's answer — a fold's level 2, every `choice` — is known
only after the first prefill, so a fault there (say a `choice` over sixteen
lines too long for the context) is that question's `error` answer with its
code, beside its siblings' answers, not a 422.

**`found`** — on `log` + `template_fold`, `prose` + `none` and `records` +
`none` — says whether any of the lines, sentences or records the last `choice`
was given answers, not whether the text does (`shortlist`, below). The last
`choice` is asked again, in the same request, with one more option "no line
(sentence) of the evidence answers the criterion", and for a folded log with a
yes/no "Is there a line in the evidence that answers this question: …". `found` is `1 -
p(none)` (averaged with the yes/no's `p(yes)` for a log): the 27B's rule;
Qwen4-35B-A3B reads its own ([below](#a-locate-on-qwen4-35b-a3b)). **Below 0.5** the
answer names nothing: `segment`, `value` and `confidence` are `null` and
`pointers` is empty, but `ranking` still lists the candidates — apply your own
threshold, or take the best guess knowingly. The other routes always name a
segment and carry no `found`.

**`shortlist`**, from 0.12.2 and on every answer of this method, says how much
of the text the last `choice` was given:

| Field | What it counts |
|---|---|
| `candidates` | the rows the last `choice` was given, at most 16 |
| `rows` | the rows they were kept from. With `compression: none`, every segment that can answer: a line or record with content, a sentence that is not a `# ` title. Folded, the rows of the one template the first `choice` picked, lines identical but for their time being one row |
| `segments` | the target's segments with content. The lines of the templates a fold did not pick are counted here and not in `rows`: their template was set aside, and the last `choice` read none of them |

**An answer that names nothing says that none of its `candidates` answers**, not
that the text lacks the line. Only where `rows` equals `segments` and
`candidates` equals `rows` was the whole text given. Where `candidates` is less
than `rows`, some rows were left out. Where `rows` is less than `segments`, a
fold may have set whole templates aside, whose lines were not read either: that
or lines repeated but for their time, and the answer does not tell which.
Before you take it for an absence, ask again with `compression: "none"` (it
always names a line on the 27B: check it), with a question that quotes more of
the line, or over less text (`within`, or a shorter `state`).

**`confidence`, `ranking` and `pointers`** are the last `choice`'s
probabilities — under a fold, times the probability of the template the first
`choice` picked — **never calibrated probabilities**. `ranking` is the
candidates by that share, at most five, the pick first; `pointers` is every
candidate at 0.05 or more, the pick always among them: one answer, or the
several sentences a two-part answer needs.

- **Several lines identical but for their time** are one row of the fold; the
  answer is the first of them.
- **A fold's rows keep ids.** A row leaves out what its template's values
  share at their ends (`request=`, a closing quote), and from 0.12.2 only back
  to one of `" , ; ( ) [ ] { } = |`. An id, an address or a number written
  without them stays whole, so a question can name a line by it: `r4024`,
  `10.0.0.11:7001`, and also `1,234` and the `==` that ends an encoded value.
  One written with them is cut there: of `a[1]` and `a[2]` the rows keep `1`
  and `2`. Through 0.12.1 the cut fell anywhere, `r4024` among `r4023` and
  `r4025` was read as `24`, and a line asked for by such an id was often
  answered absent
  ([what it lost](../../findings/2026-12-25-a-folded-logs-heads-drop-the-row-an-id-names.md)).
- **Folding removes order and neighbours.** Level 1 drops every time, a
  line's neighbours are not read, and a bracket-opened line (`[svc-a] …`) is
  read as a source label — unless the bracket holds a time
  (`[Sun Dec 04 04:47:44 2005] …`), which is then the line's timestamp. A question that needs context across lines, or
  names a line by its time alone, is better asked with `compression: "none"`.
- **Windows.** A text the heads read that is longer than 200,000 tokens is cut
  at segment boundaries — at paragraph breaks where there are any — and each
  window is read as its own prefill, with the window alone as its state. A
  window's prefix is kept while the questions over it run, so a second
  question over the same text costs its own short prefills, not the text's.
- **A step that finds its prompt gone is refused, not read again.** Where
  `found` is read by a request of its own (the "none" variant, a yes/no, the
  undetermined option asked apart), that request claims the candidates the
  labelled `choice` kept. From 0.12.2, on every model, one that finds them
  gone, their retained slot given up to other requests meanwhile or none free
  to keep them, answers its question with the error `locate_prefix_lost`:
  `found` was measured over a kept prompt alone. 0.12.1 reads the
  whole prompt there and answers, saying nothing. Retry it
  ([troubleshooting](../troubleshooting.md#a-locate-answers-locate_prefix_lost)).
  From 0.12.2 the questions of one request do not do this to each other,
  however many they are: only as many are asked together as the load's slots
  hold the prompts of, and each one's steps finish before the next ones' take
  the slots. Nor do earlier requests' prompts, of either class: what the
  questions being asked have kept holds its slots until their steps are
  answered, and theirs are given up instead. What is left is other decisions
  answered at the same time, whose questions compete for the slots, and a KV
  pool short of pages. On a load that keeps no retained prefix (`--reuse-prompt off`,
  or no slot) every one of these steps reads its whole prompt, and none is
  refused for it.
- **Which reads are refused, and which are answered from a whole prompt.**
  Refused where the prompt kept for them is gone: the requests `found` is
  read from, on every model, and the heads' reading of records on
  Qwen4-35B-A3B. **Answered all the same, from the whole prompt**: the heads'
  other readings, any on the 27B, the vote's among them, and a log's on
  Qwen4-35B-A3B; and the read of any question that reasoned first, whose
  reasoning you have paid for. Read whole, such an answer is from 0.12.2 the
  one the same question gets when its prompt is still kept, but on the 27B
  past 480 tokens of prompt or over an image, where it can differ and nothing
  in it says so
  ([the same question asked again](#the-same-question-asked-again)). From
  0.12.2 the metric `ignis_decide_follower_steps_total` counts
  both: `prefix="lost"` with `step="found"` is a refusal, with
  `step="reasoned"` an answer read whole, and with `step="reading"` a refusal
  for records on Qwen4-35B-A3B and an answer read whole elsewhere
  ([metrics](../reference/metrics.md)).
- **Every prefill is billed**: `usage.input_tokens` counts windows, their
  content-free baselines, a fold's levels and every `choice`; `output_tokens`
  is 0 unless the `locate` reasons
  ([`reasoning_effort`](#reasoning-before-the-answer)).
- The Playground's **Decide** tab asks one (GitHub #277, #278): it counts the
  segments `within` cuts before you send, offers the kind, method and
  compression, and shows the answer's pointers and `found`.

### A `locate` on Qwen4-35B-A3B

From 0.12.2 Qwen4-35B-A3B answers a `locate` by the shortlist, with the 27B's
request and answer, for each kind of evidence its study passed on the file
loaded, up to the longest it was measured on, in one window
([the study](../../findings/2026-12-23-qwen4-35b-a3b-locate-with-a-found-rule-measured-on-it.md)).
Its heads, its `found` rule and its cuts are keyed to each file's content
hash, as the 27B's are:

| File | Log read whole (`"compression": "none"`) | Log folded (`template_fold`, a log's default) | Records | Prose |
|---|---|---|---|---|
| trellis (`qwen4_35b_a3b.ignis`) | to 10,500 lines; `found` by the undetermined option, cut 0.9929 | to 30,000 lines; `found` by the yes/no on the pick, cut 0.3924 | to 3,300 records; `found` by the undetermined option asked apart from the pick, cut 0.003028 | refused |
| NVFP4 (`qwen4_35b_a3b_nvfp4.ignis`) | to 10,500 lines; undetermined, cut 0.9991 | to 30,000 lines; undetermined, cut 0.1966 | to 3,300 records; undetermined asked apart, cut 0.1101 | refused |
| uncensored trellis | refused | refused | to 3,300 records; undetermined asked apart, cut 0.003028 | refused |
| uncensored NVFP4 | refused | to 30,000 lines; undetermined, cut 0.1966 | to 3,300 records; undetermined asked apart, cut 0.1101 | refused |

What a `locate` over a log answers, read through this endpoint at these cuts
on fresh synthetic logs
([the check](../../findings/2026-12-24-qwen4-35b-a3b-logs-found-cut-that-keeps-every-right-pick.md)):

| File | Log | Right segment named | Flagged, target line removed | Flagged, written to have no answer |
|---|---|---|---|---|
| trellis | read whole | 155 of 156 | 153 of 156 | 52 of 52 |
| trellis | folded | 180 of 180 | 162 of 180 | 57 of 60 |
| NVFP4 | read whole | 154 of 156 | 150 of 156 | 51 of 52 |
| NVFP4 | folded | 180 of 180 | 154 of 180 | 51 of 60 |
| uncensored NVFP4 | folded | 176 of 180 | 158 of 180 | 50 of 60 |

So of the questions a folded log does not answer, about one in eleven still
gets a line named on the trellis file and one in seven on the NVFP4 files;
read whole, 3 of 208 on the trellis file and 7 of 208 on the NVFP4 file. The
cut rejected none of the right lines picked on the standard files, and 2 of
178 on the uncensored one. The cuts of a log read whole are close to 1, so a
right line the model doubts a little (0.7% on the trellis file, 0.09% on the
NVFP4 file) is not named: the `ranking` still lists it, and a lower
`model.locate_log_cut` names it.

What a `locate` over records answers on the trellis files, read the same way on
500 short arrays and 24 of 1,000 and 3,300 records
([the check](../../findings/2026-12-24-qwen4-35b-a3b-trellis-records-found-under-its-own-bars.md)):

| File | Right record named, long arrays | Right record named, short arrays | Flagged, not in the array | Right picks `found` rejected |
|---|---|---|---|---|
| trellis | 177 of 192 | 485 of 500 | 92 of 96 | 9 of 671 |
| uncensored trellis | 185 of 192 | 497 of 500 | 77 of 96 | 1 of 683 |

So of the questions an array does not answer, one in 24 still gets a record
named on the trellis file, and one in five on the uncensored one: check the
record before acting on it.

What the study read, on its own fresh sets, against the 27B's floors as
proportions: records 94 of 96 right on the trellis file, and on the NVFP4
file 90 of 96 right and 22 of 24 absent ones flagged. Each
uncensored file serves, on its standard file's heads, rule and cut, what the
same check passed on it: the trellis one's records 94 of 96, the NVFP4 one's
folded logs above, and its records, picked by the plain `choice` with `found`
read apart, on the NVFP4 file's own fresh questions below, 90 of 96, 130 of
133 short arrays and 22 of 24 absent ones flagged. Prose missed on every file:
the right paragraph was picked, but the pointers named the second half of a
two-part answer too rarely (paragraph F1 0.64 and 0.66 against 0.75). Asked
again through this endpoint on fresh questions, the trellis file's records
held their floors; the NVFP4 file's records missed
two by one question each (43 of 48 right, 64 of 67 short arrays)
([the check](../../findings/2026-12-23-qwen4-35b-a3b-served-locate-on-fresh-questions.md)),
every wrong pick made by the `choice` that read `found` too. Picked by the
plain `choice` instead, `found` read apart from it, and asked on fresh
questions of their own, they held every floor: 92 of 96 right, 129 of 133
short arrays, 92 of 92 right picks kept and 23 of 24 absent ones flagged
([their second check](../../findings/2026-12-23-qwen4-35b-a3b-nvfp4-records-picked-by-the-plain-choice.md));
on a larger set, 176 of 192, 481 of 500, 176 of 181 and 94 of 96
([the larger set](../../findings/2026-12-24-qwen4-35b-a3b-records-floors-held-by-a-margin.md)).

**How `found` is read.** The 27B's "none" option rejected right picks on
this model (a paraphrased record picked at 0.99999 and then answered "none"
at 0.84), so each kind reads the rule its study chose for it:

- **The undetermined option**: the last `choice` is asked once with the
  [undetermined option](#when-the-evidence-does-not-settle-the-question)
  under `hidden`, in its default wording (whatever `decide.undetermined_wording`
  says), and `found` is one minus its share. The pick, `ranking`, `pointers`
  and `confidence` are that same `choice`'s shares, of the whole, so they sum
  to `found`. One request where the 27B's rule asks two or three.
- **The yes/no on the pick**: once the `choice` has picked, a yes/no `Does the
  line labelled <label> answer this question: <instruction>` over the same
  labelled lines; `found` is its yes.
- **The undetermined option asked apart** (every file's records): the
  plain `choice` picks, with no undetermined option, and its shares are the
  `ranking`'s, the `pointers`' and the `confidence`; then the same `choice`
  is asked once more under `hidden`, over the same labelled records, and
  `found` is one minus that option's share. Two requests where the
  undetermined option alone asks one, the second over the first's labelled
  records: on the trellis file it added 0.10 s a question, 0.71 s against
  0.61 s for the pick alone on the same 344 questions (0.07 s over a short
  array, 0.17 s over one of 3,300 records).

Below the file's cut the answer names no segment and keeps its `ranking`, as
on the 27B. `found` is no probability to read against 0.5, only against its
cut: a log's is the highest that kept every right line of the study's
calibration questions, records' the least that flagged their absent ones at
the 27B's rate. A lower cut names more lines and flags fewer absent
questions. The trellis file's records first missed the NVFP4 file's floors
with this `found` ([that check](../../findings/2026-12-24-qwen4-35b-a3b-trellis-records-with-found-read-apart.md)): one of
them, short arrays right, the picks alone held by no answer to spare. It is
served by bars written for that file, which judge what `found` adds: 75% of
the absent questions flagged, 95% of the right picks kept.

Records are narrowed by the end heads and the sum heads together, a log by
the end heads, each over the keys the attention read (past 2,051 keys this
model's attention reads the keys its indexer lists, and a key it did not
read weighs nothing). The rows are host memory: the load reserves nothing
for them. Every question over a text is read over the prefix its
content-free baseline keeps in the host's retained slots, on by default, as
the study read it. With `--reuse-retained-host 0` each question reads its
whole prompt instead: about four times slower on logs of 10,500 lines, and a
reading under which a check on fresh questions held the logs' floors and
missed the records'
([the check](../../findings/2026-12-23-qwen4-35b-a3b-served-locate-on-fresh-questions.md)).
So on such a load a `locate` over records is refused before any prefill
(`locate_kind_unserved`, naming the logs it serves), and logs are answered.
From 0.12.2 a load with no retained slots answers them at the lower cuts that
check read, 0.002995 read whole and 0.02763 folded on the trellis file,
0.01173 and 0.01537 on the NVFP4 files, which flag fewer absent questions than
the table above, unless you set the cut yourself.
With the slots on, a records question that finds no prefix of its baseline's
left to claim (its slot given up to other requests meanwhile, or none free)
read its whole prompt, and answers with an error, `locate_prefix_lost`,
rather than from that reading, as a yes/no on the pick or an undetermined
option asked apart does that finds the `choice`'s candidates gone: retry it
([troubleshooting](../troubleshooting.md#a-locate-answers-locate_prefix_lost)).
An array of a few small records, its prompt under about 128 tokens, is too
short for a slot to keep: the heads read it whole each time, and it is
answered. Every one of its records goes to the labelled `choice`, so what the
heads read cannot leave one out.

Refused before any prefill, `422`, on this model:

- a kind the loaded file serves no way, prose on every file and a log on
  the uncensored trellis file, or records on a load without the host's retained slots
  (`locate_kind_unserved`, naming the kinds it serves and their lengths).
  `auto` resolves first: it reads a short log as prose more often than a
  long one (it judges by how many of the first 2,000 lines share a
  template), so name `"kind": "log"` for a log of a few dozen lines;
- a compression it does not serve that kind with: folded records, a log read
  whole on the uncensored NVFP4 file (`compression_unsupported`, naming what
  it serves);
- a target with more lines or records than its kind is served to
  (`locate_too_long`, naming the limit and the field that moves it);
- a text longer than the one window this model's heads read in, a folded
  log's rows of one template included (`locate_too_long`): the window its
  study measured, 200,000 tokens, or less where `model.max_context` leaves
  less room beside the prompt. No field raises it, and raising a length field
  past it does not either;
- `"method": "vote"`: the head vote missed its floor here
  (`locate_vote_unserved`);
- a `reasoning_effort` other than `none`, on the question or by the request:
  its `found` was chosen on unreasoned steps
  (`locate_uncalibrated_after_reasoning`).

`undetermined` on a `locate` is refused as on every model. Each refusal has
its [troubleshooting entry](../troubleshooting.md#a-locate-on-qwen4-35b-a3b-is-refused).

**Configuration.** Each cut and length is a field of the model, unset by
default, which takes the loaded file's value above (a cut you set is used with
retained slots and without): `model.locate_log_cut`,
`model.locate_folded_log_cut`, `model.locate_records_cut`,
`model.locate_log_lines`, `model.locate_folded_log_lines` and
`model.locate_records_count` (`--qwen435ba3b-model-locate-log-cut 0.9`, or
`model.qwen435ba3b.locate_log_cut` in the config file;
[the reference](../reference/configuration.md)). Read when the model loads. A
file whose route has no such value ignores the field, without a warning: the
27B keeps its own rule and reads any length window by window, and a route
with no `found` has no cut. The load's `ignis.decide.locate` event names each
kind's route: `log="shortlist found=undetermined cut=0.9929252313509408
segments=10500"`, `prose="refused"`.

A `choice` over labelled segments is what the shortlist asks in its last step,
and you can still ask it yourself over a short text (Jev's "line search"):

- Prefix every non-empty line of a string `state` with its label and `: `, or
  turn an array into an object from label to element, in order.
- Declare the `choice`'s options under the same labels, in the same order, each
  with no description (`null`).
- Use the endpoint's own label order: `A`-`Z`, `a`-`z`, `0`-`9`, then the
  uppercase bigrams this tokenizer reads as one token (`AA`, `AB`, … — not
  `BQ`, which is two). The endpoint shows the model each option under the label
  at its position in that order, so options named with it put the same label in
  the state and in the answer.
- At most 256 segments, the endpoint's option ceiling — past about 16 to 32
  near-duplicates it degrades, which is why the shortlist narrows first.

## The same question asked again

From 0.12.2 a question asked again answers the same to the last digit of its
probabilities, from what the server has kept of its prompt or from none of it,
but over an image on the 27B and on Flash-Next (below). Up to 0.12.1 it could
differ: what the retained slots held decided where the prompt was cut, and a
last piece under 64 tokens is computed otherwise. Now the last piece of a
question's prompt always holds 64 tokens or more, and a `number` or a `scalar`
no longer leaves a state right before its first digit. A prompt under about
128 tokens is read whole.

What holds, on the same server started the same way:

- **On Qwen4-35B-A3B**, a question read without a reasoning answers the same
  whatever was asked before, with the retained slots on or off, whatever the
  context size. One exception is known: 2 of 24 questions over folded logs
  read 0.0017 or less apart with the slots on and off.
- **On the 27B, over text**, so does one whose prompt is at most 480 tokens. A longer
  one repeats too as long as the server resumes it from the same place. That
  is usual when the same requests come again, and not certain. It may move
  where the server resumes from another request's state, reads the prompt whole, or reads it
  while other requests are writing: this model computes a token's attention
  from its exact neighbours in the piece being read, and from the compressed
  cache beyond them. On an array of 60 records a sure answer moved by 0.003,
  and a doubtful one from 0.52 to 0.62; of 64 questions over folded logs of
  3,000 lines 14 moved when asked again, each right both times.
- **On Flash-Next, over text**, a question repeats where the server resumes it
  from the same place, at any length. This is read from the code: it has not
  been measured.
- **On the 27B and on Flash-Next, over an image**, no repeat is promised:
  every kind of question, over an image of any size, is read and kept as up to
  0.12.1. In the measurement none of 304 answers of the 27B moved when asked
  again, but one can where the server has kept something else meanwhile. Read
  the way Qwen4-35B-A3B reads an image (below), the 27B was faster and wrong
  more often: 32 of 40 answers over large images right, against 36
  ([the measurement](../../findings/2026-12-26-a-decision-asked-again-answers-in-the-same-bits.md)).

What does not repeat:

- **A reasoned decision** (`reasoning_effort`): its reasoning is sampled.
- **Two builds, two cards or two artifacts**, and a load whose settings change
  the arithmetic (the KV format, the prompt's precision): the same answer
  almost always, in other digits.

**On Qwen4-35B-A3B a question over an image keeps the image.** The state is kept inside it,
at the last page with 64 tokens of the image left, and a question that resumes
there reads those last 64 to 127 tokens again, then its own text: every
question of a request but the first, a `number` or a `scalar` from its second
ask, any other from the third question over the same `state`
([what the server keeps](#keeping-a-state-for-later-requests)). Up to 0.12.1 a
short question usually read the whole image each time. On the RTX 5090 at 450 W, over
an image of 4,000 tokens (2,560 by 1,600 px):

| Question, asked again | Qwen4-35B-A3B |
|---|---|
| `noul` or `choice` | 56 to 95 ms, 217 to 281 before |
| `number` or `scalar` | 85 to 165 ms, 80 to 148 before |
| four `noul` in one request | 225 to 247 ms, 897 to 960 before |

On the 27B and on Flash-Next a short question still reads the whole image each
time, on the 27B in 344 to 378 ms over this one, and a `number` or a `scalar`
asked again resumes right before its first digit.

The server keeps the encoded image too, while the images asked meanwhile leave
it room; encoding this one again adds about 0.35 s. With several images, one
before the last is not kept part way: a `state` that adds an image to the one
before it reads that one again, once.

## Keeping a state for later requests

A `state` given as content parts sits in the user turn, past the end of the
system block where a chat's shared prefix is kept
([what is kept](../concepts/kv-cache-and-prompt-reuse.md#what-is-kept)), so the
server keeps it at points of its own:

- **A fan-out's head**: the longest common prefix of its rendered questions,
  kept until the fan-out ends (above).
- **An observed fork**: the end of the longest run of leading content parts
  that a recent request's `state` also began with. The second request that
  repeats a run keeps it, and the third and later ones resume from it.
- **A reuse marker**: `"cache_control": {"type": "ephemeral"}` on a content
  part keeps the state up to the end of that part, and a `state` that carries
  one gets no observed fork. At most four per `state`, since each takes a
  retained slot: more is a `422 too_many_reuse_markers`. Any other value, a
  `ttl` included, is a `422 malformed_reuse_marker`, because what is kept goes
  when the device needs the room, never after a time. `"cache_control": null`
  is no marker. A string or JSON `state` has no parts and so no markers.

A fork or a marker changes no byte of the prompt and never what a request may
reuse, which is matched by content: it only chooses where state is kept. Each
point is rounded down to whole KV pages. From 0.12.2 it leaves at least 64
tokens of every question it is for to read after it, and may end inside the
last image, at one place alone
([above](#the-same-question-asked-again)). Up to 0.12.1, and still for a
`state` with an image on the 27B and on Flash-Next, it never ends inside an
image, so one placed after a picture usually keeps the text before it.
