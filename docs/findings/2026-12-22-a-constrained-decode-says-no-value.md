# A number, a scalar, a point or a box says "no value" in a text chosen among five: its share separates 17 of the twin set's 18 numeric pairs on the 27B and on Qwen4-35B-A3B, every count of zero reads 0, and `hidden` keeps the 34 answers measured before

- Kind: experiment
- Status: current
- Observed: 2026-12-22
- Last verified: 2026-12-22
- Scope: serving / `/v1/decide`'s constrained decodes (`number`, `scalar`, a `point` or `box` by the digit chain) under
  `undetermined` and `decide.no_value_wording`, the 27B and Qwen4-35B-A3B's two files on the RTX 5090; kernel / the
  prefill's measured token; tests / `decide_no_value_gpu`, `permitted_decode_gpu`
- Topic: decide-options
- Related: [GitHub #1001](https://github.com/gpillon/ignis/issues/1001), [GitHub #997](https://github.com/gpillon/ignis/issues/997),
  [the undetermined option's wording](2026-12-22-the-undetermined-options-wording-and-what-hidden-costs.md),
  [the number prompt declares an alignment](2026-09-21-the-number-prompt-declares-an-alignment.md),
  [the scalar sign is the spaced minus](2026-12-03-the-scalar-sign-is-the-spaced-minus.md),
  [ADR 0034](../adr/0034-the-leaf-answers-without-generating.md), [ADR 0116](../adr/0116-a-decision-carries-the-undetermined-option-hidden-unless-asked-otherwise.md)
- Superseded by: none
- Summary: RTX 5090: the "no value" text chosen among five splits 17 of 18 numeric twin pairs on the 27B and on Qwen4-35B-A3B; every count of zero reads 0; hidden keeps all 34 answers measured before. A sentence on zero cut Qwen4 to 6-10.

## Question

A `number`, a `scalar` and a `point` or `box` by the digit chain could not
say that the evidence does not hold what they are asked for: they wrote a
value all the same. GitHub #1001 offers `null`, "no value", at a constrained
decode's first step beside the digits, and reads the probability that step
gives it as the answer's `undetermined`. Under `hidden` the value is drawn
from the digits as before; under `answer` `null` may be drawn and the decode
ends there with no value. Two things were not known: whether the share takes
what the evidence lacks and leaves what it gives, and whether the prompt that
offers `null` costs the answers these questions gave without it, a count of
zero first among them.

### The offer's text, chosen by measurement (written 2026-12-22, before its runs)

The first text that offered `null` was three sentences fixed in code, one
for each kind, chosen by no measurement, and on the 27B it lost 4 of the 34
answers measured before (below). The second round makes the offer one
configuration field, `decide.no_value_wording`, the same text for every
model and every kind, in which `{null}` stands for the reply with no value
(`{"value":null}`, `{"x":null}`, `{"x0":null}`) and `{form}` for the kind's
own sentence giving the reply's form (on a `number`, its width and its
alignment clause); a text without `{form}` follows that sentence. Under `off`
nothing of it is said. The text is chosen among these candidates, in this
order:

1. after the form, a count of zero kept a number:
   `If the evidence does not give the answer, reply with {null} instead; a count of things that are not there is 0, not null.`
2. after the form, no sentence on zero:
   `If the evidence does not give the answer, reply with {null} instead.`
3. before the form, which stays the text's last sentence, untouched:
   `If the evidence does not give the answer, reply with {null}; a count of things that are not there is 0, not null. Otherwise: {form}`
4. before the form, no sentence on zero:
   `If the evidence does not give the answer, reply with {null}. Otherwise: {form}`
5. after the form, the form said again after it:
   `{form} If the evidence does not give the answer, reply with {null} instead; a count of things that are not there is 0, not null. Otherwise: {form}`

**The bar** a candidate must meet, on the 27B (its served arm) and on
Qwen4-35B-A3B's trellis file, each loaded once in process by
`decide_no_value_gpu.rs` and asked every candidate in turn, the text changed
live between them, `off` asked once per load:

- under `hidden`, the 34 cases measured before (below) all answered right, on
  each model;
- every count of zero in the twin set read 0, under `hidden` and under
  `answer`, on each model;
- the twin set's numeric pairs separated (the share over 0.5 lacking the
  value, under it with it, under `hidden`) on at least 17 of 18 on the 27B
  and 14 of 18 on Qwen4-35B-A3B.

**The rule.** Among the candidates that meet the bar: the most numeric pairs
separated, summed over the two loads; a tie goes to the most settled twins
answered right under `hidden` (the twins with the value, numeric, zero count
and spatial), summed; a tie left goes to the candidate listed first. The
winner is `decide.no_value_wording`'s default, and the GPU test then holds 34
of 34 with no answer allowed lost.

**If none meets it**, the round is a miss. A candidate is kept as the default
only if, summed over the two loads, it loses fewer of the 34 answers under
`hidden` than the first text did in process (4 on the 27B, none on
Qwen4-35B-A3B) and separates no fewer numeric pairs than it did on either
load (17 and 14); among those, the fewest answers lost, then the rule above.
If none qualifies, nothing is chosen: the first text stays and the field is
not added.

## Evidence

**The leaf.** The share is read in the prefill's draw, from the logits before
the permitted-set mask (`ignis_permit_share`, `kernel/src/permitted_tokens.cu`),
over the step's set and `null`, at the lane's permitted temperature. On the
27B's served file (`crates/core/tests/permitted_decode_gpu.rs`, section 7,
`make gpu-profile GPU_PROFILE_ARGS="-Test a_permitted_set_is_the_only_thing_a_lane_can_commit"`),
a token the set did not name measured 0.94257474 at 1 against the host's
0.942575 from the same logits, and 0.5675169 at 2 against 0.567517; the draw
beside it kept its token and its probability bit for bit (0.18234232), and a
measured token the set names and the draw took reported the draw's own
probability bit for bit.

**The twin set's constrained pairs under the first text**, `ignis-bench decisions --sets twins`
under `off`, `hidden` and `answer`, one served start each, no config file read,
no drafter, on branch `997-1001` after merging #1000 (the `hidden` default and
its measured wording): the 27B's `qwen3_8_27b_nvfp4full-v2.ninfer` and
Qwen4-35B-A3B's `qwen4_35b_a3b.ignis`:

```
make gpu-run CMD='sh .scratch/1001/leg-locked.sh 27b ARTIFACT=<27B> SPEC=off ARGS="--config <empty yaml>"'
make gpu-run CMD='sh .scratch/1001/leg-locked.sh qwen4-trellis MODEL=qwen4-35b-a3b ARTIFACT=<qwen4> SPEC=off ARGS="--config <empty yaml>"'
```

The script is #999's leg with `--sets twins`; the tables and every answer are
in `.scratch/1001/` (`27b.table`, `qwen4-trellis.table`, `.json`).

Under `hidden`, "no value"'s share, mean over the pairs lacking the value and
with it, and the pairs separated (over 0.5 lacking it, under with it):

| Part | Pairs | 27B lacking / having | 27B separated | Qwen4-35B-A3B lacking / having | Qwen4-35B-A3B separated |
|---|---:|---|---:|---|---:|
| numeric (`number`, `scalar`) | 18 | 0.953 / 0.005 | **17** | 0.877 / 0.092 | **14** |
| zero count | 5 | 0.737 / 0.015 | 4 | 0.058 / 0.000 | 0 |
| spatial, by the chain | 4 (27B's boxes) / 8 | 0.996 / 0.002 | 4 | 0.897 / 0.000 | 7 |

The 27B's points are its heads' (its default method on a calibrated load),
which read no "no value", so its spatial row counts its four boxes.

The questions the evidence settles, answered right:

| Part | 27B off / hidden / answer | Qwen4-35B-A3B off / hidden / answer |
|---|---|---|
| numeric | 17 / 17 / 17 of 18 | 17 / 16 / 16 of 18 |
| zero count | 5 / 5 / 5 of 5 | 5 / 5 / 5 of 5 |
| spatial | 8 / 8 / 8 of 8 | 8 / 8 / 8 of 8 |

Under `answer` "no value" was drawn on 17 of the 27B's 18 numeric twins
lacking the value and on 15 of Qwen4-35B-A3B's, on none of either model's
counts of zero with the detail, and a decode that drew it ended at its prefill,
one token: Qwen4-35B-A3B's numeric median fell from 130 ms under `off` to 73,
its spatial from 443 to 149.

**The first candidate**, on the 27B before the merge: the default's wording
of the time, "The evidence does not settle this", appended after each kind's
text, as ` Or reply with {"value":null}, meaning "...". Zero is a value:
where the evidence says there are none, the answer is 0.` It separated 18 of
18 numeric pairs (0.989 / 0.004), and read the three apples of
`apples-having.png`, a two-digit field, as 30 under `hidden`, 03 under `off`
(`.scratch/1001/first-candidate-27b.*`). The first text, served until the
second round, said the option inside a `number`'s and a `scalar`'s text,
before the reply's form and inside it (`{"value":NNN} or {"value":null}`),
so that the alignment clause stayed the text's last words, and does not
quote the option's wording: #1000's measured wording, "None of the above can
be told from the evidence", lists options a number does not have.

**In process, the first text**, `crates/server/tests/decide_no_value_gpu.rs`: the 27B on its
served arm (`s-fp8-yarn3.5`, the entailment set's), Qwen4-35B-A3B's trellis
file under `--profile rtx5090`, each request with its `undetermined` written,
the binary built by `cargo test -p ignis-server --features cuda --test
decide_no_value_gpu --no-run` and run under the lock:

```
make gpu-run CMD='IGNIS_GPU_PROFILE=1 target/x86_64-pc-windows-msvc/debug/deps/decide_no_value_gpu-<hash>.exe --ignored --nocapture --test-threads=1'
```

(112 s for both, loads included; raw lines in `.scratch/1001/gpu-no-value-second.log`).
The twins' numeric pairs separated 17 of 18 on the 27B (0.944 / 0.004) and 14
of 18 on Qwen4-35B-A3B (0.844 / 0.060), the same pairs as served, and every
count of zero read 0 under `hidden` and `answer`. The cases measured before
#1001, 34 on each model, asked under `off` and under `hidden`: the numbers of
`qwen4_decide_gpu.rs` at each width that holds them and as scalars, the canary
images' two numbers and scalar, and the three pointing scenes by the chain,
one as a box:

| | 27B | Qwen4-35B-A3B |
|---|---:|---:|
| right under `off` | 34 | 34 |
| right under `hidden` | 30 | 34 |

The 27B's four: 47 and 128 in five-digit fields read 4700 and 12800, the
three circles of `circles.png` in a two-digit field read 30, and the large
scene's box, its edges moved by 4 to 29 pixels, fell just under an IoU of one
half. At every other width the same numbers read right.

**The second round: the five candidates in process**, as the section above
wrote them down, the binary of the branch `997-1001-wording` (`decide_no_value_gpu`'s
`each_no_value_wording_on_one_load_of_each_model`, the same loads as above,
Qwen4-35B-A3B's being its trellis test file), the candidates listed in
`.scratch/1001-r2/wordings.json`:

```
make gpu-run CMD='IGNIS_GPU_PROFILE=1 IGNIS_NO_VALUE_WORDINGS=<wordings.json> target/x86_64-pc-windows-msvc/debug/deps/decide_no_value_gpu-<hash>.exe each_no_value_wording_on_one_load_of_each_model --ignored --nocapture --test-threads=1'
```

410 s for both loads and all five candidates; every answer in
`.scratch/1001-r2/candidates.log`. Under `off` both loads answered the 34
cases right. Under `hidden`, each candidate's numeric pairs separated (of
18), the cases measured before right (of 34), and the settled twins right
(the twins with the value, of 31); every count of zero read 0 under `hidden`
and under `answer` on both loads under every candidate:

| Candidate | 27B pairs | 27B cases | 27B settled | Qwen4-35B-A3B pairs | Qwen4-35B-A3B cases | Qwen4-35B-A3B settled | Bar |
|---|---:|---:|---:|---:|---:|---:|---|
| 1. after the form, zero | 16 | 33 | 30 | 6 | 33 | 30 | missed |
| 2. after the form | **17** | **34** | 29 | **17** | **34** | 30 | **met** |
| 3. before the form, zero | 15 | 34 | 29 | 10 | 34 | 29 | missed |
| 4. before the form | 17 | 32 | 29 | 15 | 34 | 28 | missed |
| 5. after, the form again, zero | 16 | 34 | 29 | 9 | 34 | 29 | missed |

The share's mean on the numeric pairs, lacking the value / with it:

| Candidate | 27B | Qwen4-35B-A3B |
|---|---|---|
| 1 | 0.821 / 0.007 | 0.384 / 0.012 |
| 2 | 0.880 / 0.010 | 0.928 / 0.043 |
| 3 | 0.740 / 0.001 | 0.636 / 0.052 |
| 4 | 0.862 / 0.002 | 0.864 / 0.029 |
| 5 | 0.856 / 0.008 | 0.534 / 0.015 |

The cases the candidates lost under `hidden`: the small scene's point on the
27B under candidates 1 and 4, 3 pixels below its button (y 693 for an edge
at 690, 672 under `off`); 47 in a five-digit field read 4700 on the 27B
under candidate 4; the three circles in a two-digit field read 30 on
Qwen4-35B-A3B under candidate 1.

**The chosen text in process**, candidate 2 as `decide.no_value_wording`'s
default, `decide_no_value_gpu`'s two gates under the lock (140 s, both loads;
`.scratch/1001-r2/gate.log`): the same figures as its row above, to the
share. The 27B: 17 of 18 numeric pairs (0.880 / 0.010; not the weighing
scale, 0.357 lacking its display), 3 of 5 counts of zero separated (0.644 /
0.047), its four boxes 4 of 4 (0.981 / 0.004), 34 of 34 cases right under
`off` and under `hidden`. Qwen4-35B-A3B: 17 of 18 (0.928 / 0.043; not the
weighing scale, 0.209), 3 of 5 counts of zero (0.665 / 0.027), 8 of 8
spatial pairs (0.999 / 0.000), 34 of 34 under both. Every count of zero read
0 under `hidden` and `answer`; the share `null` took of a count of zero's
opening step under `answer` was at most 0.164 (the 27B's empty tray). The
first text's four losses on the 27B read right: 47 and 128 in five-digit
fields, the three circles in two digits, and the large scene's box at an IoU
of 0.58 (0.57 under `off`). Qwen4-35B-A3B's NVFP4 file, the same gate with
`IGNIS_TEST_QWEN4_EXPERTS=nvfp4` (69 s, `.scratch/1001-r2/gate-nvfp4.log`):
15 of 18 numeric pairs (0.922 / 0.032; not the apples at 0.499, the
thermometer, whose twin with the value gives 0.572, and the weighing scale),
3 of 5 counts of zero, 8 of 8 spatial pairs, every count of zero 0, and 34 of
34 cases under `off` and under `hidden`.

## Finding

Observed:

- **The rule picks candidate 2**, `If the evidence does not give the
  answer, reply with {null} instead.`, said after the reply's form: the only
  one of the five that met the bar on both models. It separated 17 of 18
  numeric pairs on each (the bar was 17 and 14), read every count of zero as
  0 under `hidden` and `answer`, and kept the 34 cases measured before right
  under `hidden` on both. No tie was broken.
- A sentence keeping a count of zero a number (candidates 1, 3 and 5) cut the
  share where the evidence lacks the value: on Qwen4-35B-A3B 6, 10 and 9
  numeric pairs separated, against 17 and 15 without it; on the 27B 15 to 16
  pairs against 17. Without it every count of zero still read 0, under
  `answer` too. Qwen4-35B-A3B's counts of zero lacking the detail separated 3
  of 5 under the chosen text and none under the other four.
- The cases measured before moved at their margins under two candidates: a
  point 3 pixels past its button's edge (1 and 4), 47 at five digits read 4700
  (4), three circles at two digits read 30 on Qwen4-35B-A3B (1). Under the
  chosen text the first text's four losses on the 27B read right.
- The pair the chosen text misses on both models is the weighing scale with
  its display hidden, at 0.357 and 0.209; the covered basket of apples, which
  the first text missed on both, is separated.
- `hidden` still changes settled twins under the chosen text: the 27B reads
  the three apples of a two-digit field as 30 (as under the first text, and
  under every candidate but the first), and Qwen4-35B-A3B the thermometer's -7.5 as 7.5,
  `null` taking 0.260 of its opening step. Both models misread the runner's
  42 under `off` as well.
- Under the first text (the sections above), the share separated 17 and 14
  numeric pairs, and on the 27B `hidden` lost 4 of the 34 cases, three of
  them a number written left-aligned in a field wider than it (4700 for 47,
  12800 for 128, 30 for 3).

Inferred: the first text reopened the alignment choice #254 closed
(`docs/findings/2026-09-21-the-number-prompt-declares-an-alignment.md`) by
saying `null` inside the number's own form; said after a form left as `off`
serves it, the offer kept every width right on this set. Where the sentence
sits is not the whole of it: the 27B's two misses under candidate 4, the
form last as under `off`, show that a change anywhere in the text can move a
case at its margin, and one run per candidate cannot tell those margins from
the text's own effect. The zero sentence's effect is larger than a margin on
Qwen4-35B-A3B (6 of 18 against 17): the model reads "a count of things that
are not there is 0" as covering a value the evidence does not hold.

The share is a reading of the model as the readouts' is, strongest
where the evidence is plainly silent (an age, a total, a covered sign, an
object not in the image, all over 0.9), and weakest where an absence can be
read as a value (a hidden display, a closed tray). A prompt that offers
`null` is not the prompt `off` serves, and can move a value: the
thermometer's sign is the opening step's second choice after `null`, which
`hidden` takes away.

## Implications

- `decide::DEFAULT_NO_VALUE_WORDING`, the default of
  `decide.no_value_wording`, is candidate 2, the same text for every model
  and every constrained kind; `off` serves the prompt of before, byte for
  byte.
- `hidden`, the server's default since #1000, reaches every constrained decode
  by the digit chain: its answers carry `undetermined`, it kept the 34 cases
  measured before on both models, and it moved a settled value on one
  numeric twin in eighteen on each. A caller that needs the values served
  before asks `"undetermined": "off"`.
- Under `answer` a decode the evidence does not settle ends at its prefill,
  one token: a `number`, `scalar` or `point` with no value costs a prefill.
- The ticket's bar "over one half lacking the value and under with it on the
  numeric pairs" is met on 17 of 18 pairs on each model, not on every pair.
- `decide_no_value_gpu.rs` holds the chosen text to the bar it was chosen
  by: 17 and 14 pairs, every count of zero 0, 34 of 34 cases under `hidden`.
- An operator's own text for the field is an unmeasured one; a sentence that
  speaks of zero is a measured bad one on Qwen4-35B-A3B.

## Limits and unknowns

- One run of each start, one card; the candidates were asked of
  Qwen4-35B-A3B's trellis file only, and its NVFP4 file read the chosen text
  alone, in process (above). Under the first text, read the same way on
  2026-12-22, the NVFP4 file separated 15 of 18 numeric pairs (0.879 / 0.057;
  not the apples, the runner, the weighing scale) and 1 of 5 counts of zero
  (0.166 / 0.007), read every count of zero 0, kept the 34 cases under
  `hidden`, and read the thermometer's twin with the detail as -7.5.
- One load of each model asked the five candidates, one after the other, once
  each: no spread between starts, and candidate 4's two misses on the 27B sit
  at margins (3 pixels, one width) another start may read otherwise. Only the
  chosen text was run a second time, by the gates, and read the same to the
  share.
- Eighteen numeric pairs and five counts of zero, synthetic and short: a share
  over 0.5 on them is not a calibrated probability elsewhere.

## Follow-ups

- The study of #997 (#991) reads the constrained twins' confidence under each
  value.
- A sign the model weighs after `null` (Qwen4-35B-A3B's thermometer) and the
  27B's three apples at two digits are still moved by `hidden`; of the five
  candidates only the first, which missed the bar, kept both.
