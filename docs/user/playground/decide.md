---
title: "Decide"
description: "The Decide view: many questions over one piece of evidence, answered from one prefill with the whole distribution behind each answer."
sidebar:
  order: 6
---

**Decide** builds a request for [`POST /v1/decide`](../api/decide.md), the
same handler as ignis's **System One-compatible** `POST /v1/systemone`, sends
it, and draws what comes back. A decision is one piece of **evidence** (text,
a JSON record or an image) and any number of **questions** over it. The server
prefills the evidence once and reads each answer straight off the model's
distribution: a yes/no, a choice or a score generates no token at all, so
twenty questions cost about what one costs, and every answer comes with the
probability of each option instead of a sentence to parse.

![A text decision: a yes/no, a choice with its distribution and a score](../images/playground/decide-text.png)

The view has three columns: **Decisions** on the left (kept in this browser,
like the chat's sessions), the **answers** in the middle, and the **bench** on
the right, where the evidence and the questions are written.

<div class="ignis-video ignis-tour not-content">
  <iframe src="https://www.youtube-nocookie.com/embed/Nlc95n5ofRM" title="Ignis Decide: many questions over one piece of evidence, answered from one prefill" loading="lazy" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" referrerpolicy="strict-origin-when-cross-origin" allowfullscreen></iframe>
</div>

Panel tour 2 on YouTube: [Ignis Decide: many questions over one piece of evidence, answered from one prefill](https://www.youtube.com/watch?v=Nlc95n5ofRM).

## Start from an example, or from your file

The opening screen offers your own file (a log, a document or a JSON file,
chosen or dropped anywhere on the tab) and nine examples. An example fills the
bench and sends nothing:

| Example | Shows |
|---|---|
| Triage one message | three questions over one message: a yes/no, a choice of department, a frustration score |
| Route to one of twelve | a wide choice whose distribution stays readable |
| Ask the Three Laws | eight dilemmas, each option an action and the law that would justify it |
| Read a structured record | evidence as JSON, not prose |
| Count something | a number, generated a digit at a time, each digit with its confidence |
| Ask without a width | a scalar that closes itself: `2.5`, `-0.75` |
| Find the line in a log | `locate`: which line of a log answers a question, read off attention heads |
| Pick one from a list | `locate` within part of a JSON state |
| Find it on an image | a point and a box in the pixels of the picture |

## The evidence

**Text**, **JSON** or **Image**: switching keeps what each shape held. A file
loaded from disk shows as a card with its line count, a strip of the whole
file with errors and warnings tinted, and how it begins and ends; a JSON file
becomes a record, anything else text. Loading a file into an empty decision
adds a `locate` question for it. An image can carry words beside it; a point
or a box answers in the pixels of the first image.

The tab sends an image at most 1,568 px on its longest side, so at most
2,401 image cells, under the size Qwen4-35B-A3B's attention heads answer a
`point` from. From 0.12.2 the server enlarges an image of 2,304 cells or more
for them on its trellis file, and of 2,040 on its NVFP4 file
([pointing from the heads](../api/decide.md#pointing-from-the-heads-on-qwen4-35b-a3b)),
which of the tab's images only a nearly square one has: a point over that one
is the heads'. The image example's, and one over a wide screenshot (1,568 by
882 px at 16:9 is 1,372 cells), is the digit chain's, and asked there with
method head it is refused `image_outside_head_size`. A `box` is the chain's.
On the 27B the example's point is the heads', as before.

## The questions

Each card is one question: its **type**, what the model should decide, the
type's own fields, and the **answer name** it comes back under.

| Type | Answers | Generated tokens |
|---|---|---|
| `noul` | yes or no, as the probability of yes | none |
| `choice` | one of the options you declare, with the distribution over all of them | none |
| `score` | a value across ordered levels: the weighted average, so it can land between two | none |
| `number` | a whole number, a digit at a time, each digit with its probability | one per digit |
| `scalar` | a number that ends when it is complete, fractional or negative | one per character |
| `point` | a position on the image, in its own pixels | one per digit, or none off the calibrated heads |
| `box` | a rectangle on the image | one per digit, or none off the calibrated heads |
| `locate` | which line, sentence or list element answers the instruction | none |

The order of a choice's options is part of the prompt, and kept as written.
**JSON** switches the bench to the request body itself, for anything the
builder does not cover; it is exactly what **Decide** sends.

## When the evidence does not settle it, and a reasoning first

From 0.12.2. A row between the evidence and the questions sets what the
request asks of every question:

- **Undetermined**: the
  [undetermined option](../api/decide.md#when-the-evidence-does-not-settle-the-question),
  one more answer standing for "the evidence does not settle this".
  **server default** sends no field, and the server's `decide.undetermined`
  applies: `hidden` unless it is configured otherwise. **hidden**, **answer**
  and **off** send `"undetermined"` with that value; the sentence under the
  row says what the one chosen does.
- **Reasoning**: a
  [reasoned decision](../api/decide.md#reasoning-before-the-answer). Each
  question writes a reasoning first, at that effort, and its answer is then
  read as an unreasoned one is, never parsed from the text. **none** sends no
  field; the other efforts are the loaded model's own, the ones the chat's
  settings offer, sent as `"reasoning_effort"`.
- **Show the reasoning**, there once a question reasons: sends
  `"include_reasoning": true`, and each reasoned answer comes back with its
  reasoning's text.

Under a card's **Answer name**, **More** holds the same two choices for that
question alone, and wins over the row: its first choice, **request's (…)**,
names what the question takes from the request and sends no field, and a
question's own **none** reads it with no reasoning whatever the request asks.
More is open on a question that has a choice of its own. A `locate` keeps its
own not-found, so it is offered the reasoning alone. A `point` or `box` asked
of the heads by name reads no "no value": the request's setting passes it by,
so More names **off (heads)** and offers **off** alone, the one the server
takes there. A `point` with no method follows the load, the heads where it has
a calibrated pointing head, which nothing the Playground reads says: More
keeps every value and says so, and on such a load the server refuses its own
`hidden` or `answer`, naming why, while the request's passes it by.

![The request's row set to a reasoning at low with its text shown, and each answer with the undetermined share under it](../images/playground/decide-request.png)

The answers show what came back:

- **The undetermined share**, when the answer carries one: a hatched bar under
  a rule, below the options' bars and on the same scale from 0 to 1. Beside a
  `noul`, a `choice` or a `score` the probabilities are shares of the whole,
  so the options' own add to less than 1 and to 1 with it; a score's value
  reads its levels alone. Beside a `number`, `scalar`, `point` or `box` it is
  the share the first step gave "no value", the digits keeping theirs. An
  answer asked under `off` carries none and shows none.
- **An answer with no value**, under `answer`: a choice the option won reads
  **undetermined (no option chosen)**, its confidence the option's share, and
  a `number`, `scalar`, `point` or `box` that drew "no value" reads
  **no value**, both in grey where a winner is in orange: an answer, not an
  error.
- **A reasoned answer** carries **reasoned · low** (its effort) beside its
  type and, when **Show the reasoning** was ticked, a closed **Reasoning**
  holding the text. The cost under the answers names the **reasoning
  tokens**, which are among the generated ones; the response counts them for
  the whole request, not per question.

## Dictating a question or the evidence

Each prose field has a mic of its own: a question's card on its top row
(**Dictate into Question**), a **Text** evidence beside its heading
(**Dictate into Evidence**). It works as the
[chat's mic](chat.md#dictating-a-prompt) does, Ctrl+Shift+Space included, in
the field it belongs to: the field keeps an ember border while you speak, the
strip sits under it, the text lands at its cursor, and nothing is sent until
you press **Decide**, which waits while any field is being dictated into. A
JSON evidence, a file loaded as the evidence and the **JSON** request body
have no mic: speech is for prose.

The context a dictation sends is the other prose on the bench first and the
field's own text last: the questions, then the evidence, for the evidence; the
evidence, then the question, for a question. JSON never goes in, nor an
evidence loaded from a file. Pressing another field's mic ends the dictation
under way: it is committed, and its text lands in its own field when it
comes, while the new field listens.

## The answers

**Decide** sends one request; the footer says `N questions, one request`.
Answers come back in the request's order:

- a **yes/no** shows the winning word, its confidence and `p(yes)`;
- a **choice** shows the winner and a bar per option with its probability;
- a **score** shows the value on a bar chart over its levels;
- a **number** or **scalar** shows the value with its spread and a **digit trace**: the probability of each digit the model wrote; a negative **scalar** also shows how sure the model was of its sign;
- a **point** or **box** is drawn on the picture with its uncertainty, beside a table in pixels;
- a **locate** shows the line it picked, the lines around it, how the candidates ranked, and a strip of the whole text with the pick marked;
- the undetermined share, an answer with no value and a reasoned answer read as [above](#when-the-evidence-does-not-settle-it-and-a-reasoning-first).

![A point and a box on an image](../images/playground/decide-image.png)

![A locate over a log: the line it picked and how the candidates ranked](../images/playground/decide-log.png)

Under them: the prompt tokens, the tokens generated (zero when every answer
is a readout and nothing reasoned), the reasoning tokens when a question
reasoned, the time the browser measured, and the model. **Response body**
opens the raw JSON. These probabilities are shared among the answers the
prompt offered; under the server's default one of those stands for "the
evidence does not settle this", and its share, the response's `undetermined`,
is the hatched bar under an answer, so the options' own may add to less
than 1
([when the evidence does not settle the question](../api/decide.md#when-the-evidence-does-not-settle-the-question)).
How much of the model's own distribution the offered answers held, the
**answer mass**, is in the [Monitor](monitor.md) and the metric
`ignis_decision_answer_mass`.

## Read more

- [System One decisions, without decoding](../why-ignis/decisions.md): how it works and what was measured.
- [`/v1/decide`](../api/decide.md): the request and the response, field by field.
