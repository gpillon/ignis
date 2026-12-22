# A number, a scalar, a point or a box says "no value": its share separates 17 of the twin set's 18 numeric pairs on the 27B and 14 on Qwen4-35B-A3B, every count of zero reads 0, and on the 27B `hidden` loses 4 of 34 answers measured before

- Kind: experiment
- Status: current
- Observed: 2026-12-22
- Last verified: 2026-12-22
- Scope: serving / `/v1/decide`'s constrained decodes (`number`, `scalar`, a `point` or `box` by the digit chain) under
  `undetermined`, the 27B and Qwen4-35B-A3B's trellis file on the RTX 5090; kernel / the prefill's measured token; tests /
  `decide_no_value_gpu`, `permitted_decode_gpu`
- Topic: decide-options
- Related: [GitHub #1001](https://github.com/gpillon/ignis/issues/1001), [GitHub #997](https://github.com/gpillon/ignis/issues/997),
  [the undetermined option's wording](2026-12-22-the-undetermined-options-wording-and-what-hidden-costs.md),
  [the number prompt declares an alignment](2026-09-21-the-number-prompt-declares-an-alignment.md),
  [the scalar sign is the spaced minus](2026-12-03-the-scalar-sign-is-the-spaced-minus.md),
  [ADR 0034](../adr/0034-the-leaf-answers-without-generating.md), [ADR 0116](../adr/0116-a-decision-carries-the-undetermined-option-hidden-unless-asked-otherwise.md)
- Superseded by: none
- Summary: RTX 5090: "no value"'s share splits 17 of 18 numeric twin pairs on the 27B, 14 on Qwen4-35B-A3B; every count of zero reads 0; hidden lost 4 of 34 measured answers on the 27B (left-aligned numbers), none on Qwen4.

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

**The twin set's constrained pairs**, `ignis-bench decisions --sets twins`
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
(`.scratch/1001/first-candidate-27b.*`). The final text says the option
before the reply's form, so that the form and the number's alignment clause
stay the text's last sentence, and does not quote the option's wording:
#1000's measured wording, "None of the above can be told from the
evidence", lists options a number does not have.

**In process**, `crates/server/tests/decide_no_value_gpu.rs`: the 27B on its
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

## Finding

Observed:

- "No value"'s share takes what the evidence lacks and leaves what it gives on
  most constrained pairs, but not on every one: 17 of 18 numeric pairs on the
  27B and 14 of 18 on Qwen4-35B-A3B. The pairs it misses:
  - the 27B's and Qwen4-35B-A3B's `apples`: a cloth covers the basket, and the
    models read it as holding no apples, at 0.437 and 0.000;
  - Qwen4-35B-A3B's `weighing-scale`, lacking its display (0.018), its
    `runner`, whose having twin it cannot read under `off` either (234 for
    42) and gives 0.978, and its `thermometer`, whose having twin it gives
    0.634;
- every count of zero reads 0, under `hidden` and under `answer`, on both
  models: the prompt keeps zero an answer;
- the counts of zero whose evidence lacks the detail are not undetermined to
  Qwen4-35B-A3B (0.058, none separated), which reads "the office was open
  every day this week" as no complaints; the 27B separates 4 of 5;
- `hidden` changed settled answers on the twins: on the 27B the apples in a
  two-digit field read 30 for 3 (under both candidates), and the runner's 42,
  misread 21 under `off`, read right; on Qwen4-35B-A3B the thermometer's -7.5
  read 7.5, its sign lost where `null` took 0.634 of the opening step;
- on the cases measured before, the 27B lost 4 of 34 under `hidden`, three of
  them a number written left-aligned in a field wider than it (4700 for 47,
  12800 for 128, 30 for 3), and Qwen4-35B-A3B none.

Inferred: on the 27B the prompt that offers `null` reopens the alignment
choice #254 closed (`docs/findings/2026-09-21-the-number-prompt-declares-an-alignment.md`):
the same clause is in the text and still read at most widths, but not at all
of them. Saying the option before the reply's form, as the final text does, did
not keep the apples, which the first candidate lost too.

The share is a reading of the model as the readouts' is, strongest
where the evidence is plainly silent (an age, a total, a covered sign, an
object not in the image, all over 0.9), and weakest where an absence can be
read as a value (a covered basket, a closed tray), which is the case the
prompt's zero sentence pulls toward 0. A prompt that offers `null` is not the
prompt `off` serves, and can move a value: the thermometer's sign is the
opening step's second choice after `null`, which `hidden` takes away.

## Implications

- `hidden`, the server's default since #1000, reaches every constrained decode
  by the digit chain: its answers carry `undetermined`, and it lost a settled
  value on one numeric twin in eighteen on each model and, on the 27B, 4 of
  34 cases measured before, most of them a `number` in a field wider than its
  value. A caller that needs the values served before asks
  `"undetermined": "off"`; on the 27B a `scalar`, which fills no field, read
  every one of its cases right under `hidden`.
- Under `answer` a decode the evidence does not settle ends at its prefill,
  one token: a `number`, `scalar` or `point` with no value costs a prefill.
- The bar "over one half lacking the value and under with it on the numeric
  pairs" is met on 17 of 18 pairs on the 27B and 14 of 18 on Qwen4-35B-A3B,
  not on every pair.

## Limits and unknowns

- One run of each start, one card, Qwen4-35B-A3B's trellis file only; the
  NVFP4 file is unmeasured.
- The sentence that offers `null` is one text, not chosen among candidates on
  the twin set; the first candidate's figures are on the 27B alone.
- Eighteen numeric pairs and five counts of zero, synthetic and short: a share
  over 0.5 on them is not a calibrated probability elsewhere.

## Follow-ups

- The study of #997 (#991) reads the constrained twins' confidence under each
  value.
- Whether the 27B's alignment under `hidden` and a sign the model weighs after
  `null` (the thermometer's) can be kept: a prompt that keeps them is the
  owner's call against the default reaching `number` on that model.
