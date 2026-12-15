---
title: "Speed options"
description: "The options that make a model faster and move the bits of its answers: which are on by default, by file and card, and one switch, --speed-options on, for the rest; what each one changes, what it gains and what it costs."
sidebar:
  order: 13
---

Some options make a model faster by computing in a lower
precision, and so move the bits of its answers: greedy text with one on is not
the text the model writes with it off. Each such option has its own field.
From 0.12.0, those whose quality price stays within the quality rule on a
file and a card are on by default there, [the default set](#the-default-set);
0.11.3 has none. The rest are off by default:
`--speed-options on` (`IGNIS_SPEED_OPTIONS=on`, in the file
`speed: { options: on }`) turns all of them on at once, for the models they
apply to.

The quality rule: the prompt's KLD against the original model at most 1.05x
the same build's with the option off, and the top-1 agreement within 0.5
points, both for the prompt and for what is written after it.

```sh
ignis-server --speed-options on                     # every speed option on
ignis-server --speed-options on --model-prefill-dense-activations bf16   # all but one
ignis-server --model-prefill-dense-activations fp8  # one, without the switch
ignis-server --model-dense-six-bit true             # another, without the switch
```

## The default set

From 0.12.0, what a Qwen4-35B-A3B prompt reads at 8 bits with nothing named,
by its file and the card. Writing (the decode and verify rounds, the MTP head)
keeps its precision either way. The load's `ignis.runtime.prompt_routes` line
names what a load runs: `prompt activations: dense matrices bf16, shared
expert bf16, hyper-connection mixes fp8` on the trellis file on an RTX 50
card, and `dense matrices int8, shared expert int8, hyper-connection mixes
int8` on an RTX 30 or RTX 40 card.

| Piece | Its field | Trellis file, RTX 50 or RTX PRO | Trellis file, RTX 30 or RTX 40 | NVFP4 file (RTX 50 or RTX PRO) |
|---|---|---|---|---|
| The routed experts' prompt products, weights and inputs in 8 bits on the integer tensor cores (W8A8) | none: `IGNIS_MOE_PREFILL=f16` [for a measurement](../contributing/testing.md) | on | on | their own NVFP4 kernels |
| The hyper-connection mixes' two products | [`--model-prefill-hc-activations`](context-and-speculation.md) `auto` | FP8 | INT8 by INT8, on copies of the mixes made at load (0.34 GB) | FP8 |
| The dense FP8 matrices and the shared expert | [`--model-prefill-dense-activations`](context-and-speculation.md) `auto` | BF16: a speed option | INT8 by INT8, each call on a copy of its matrix it converts first (no VRAM held); 0.12.0-beta.1: BF16 | FP8 |

Their quality price, measured on the RTX 5090 on 0.12.0's code against the
same build with every piece off, with the prompt's KLD against the original
model and the top-1 points, then the same for what is written after the
prompt:

| Pieces on | File | Prompt | After the prompt | Within the rule |
|---|---|--:|--:|---|
| W8A8 experts | trellis | 1.005x, +0.01 | 0.999x, -0.05 | yes |
| the mixes on FP8 | trellis | 1.010x, +0.03 | 1.001x, +0.04 | yes |
| W8A8 experts and the mixes on FP8: **the default** | trellis | 1.013x, -0.12 | 1.005x, -0.09 | yes |
| the dense matrices and the shared expert on FP8 (experts on f16) | trellis | 1.050x, -0.23 | 1.005x, -0.02 | yes, 8,192-token prompts 1.063x |
| W8A8 experts and the dense matrices on FP8 | trellis | 1.052x, -0.22 | 1.003x, -0.05 | no |
| W8A8 experts, the dense matrices and the mixes on FP8 | trellis | 1.053x, -0.23 | 1.002x, -0.07 | no |
| W8A8 experts and the dense matrices INT8 by INT8 | trellis | 1.021x, +0.01 | 1.007x, -0.10 | yes |
| W8A8 experts, the dense matrices and the shared expert INT8 by INT8 | trellis | 1.019x, -0.02 | 0.998x, -0.05 | yes |
| W8A8 experts and the mixes INT8 by INT8 (0.12.0-beta.1's default on an RTX 30 or RTX 40 card) | trellis | 1.018x, -0.01 | 1.011x, -0.02 | yes |
| W8A8 experts, the mixes and the dense matrices INT8 by INT8 | trellis | 1.041x, -0.06 | 1.002x, +0.15 | yes |
| every piece INT8 by INT8: **the default on an RTX 30 or RTX 40 card** | trellis | 1.038x, -0.13 | 1.000x, -0.03 | yes |
| the dense matrices, the shared expert and the mixes on FP8: **the default** | NVFP4 | 1.041x, -0.15 | 0.997x, -0.08 | yes |

So on the trellis file, on an RTX 50 or RTX PRO card, the dense matrices stay
a speed option on FP8: alone they are within the rule, but not beside the
experts that are on by default.

On an RTX 30 or RTX 40 card every piece runs INT8 by INT8 by default from
0.12.0, the mixes and the dense matrices with the shared expert, each coded
after a rotation that holds it inside the rule
([the mixes](../../findings/2026-12-15-qwen4-35b-a3bs-int8-prompt-pieces-lose-their-quality-in-codes-of-the-values-themselves-a-128-wide-hadamard-first-holds-it.md),
[the dense matrices](../../findings/2026-12-15-qwen4-35b-a3bs-dense-int8-prompt-products-rotated-on-copies-each-call-converts-every-piece-on-int8-inside-the-rule-no-copy-held.md)).
On a rented RTX 3090 a 16,395-token prompt's first token comes after 2.60 s
where it took 4.90 s with no INT8 piece and 4.00 s with the mixes alone
(0.12.0-beta.1's default), and a 65,547-token one's after 11.3 s where it took
20.3 and 16.8; six texts are written at 177.4 tokens a second on average
against 176.5 and 175.5, every expert in its fixed place on the card; a turn of about 90
new tokens after a reused prefix answers in 0.10 s against 0.13
([the measure](../../findings/2026-12-15-qwen4-35b-a3b-on-an-rtx-3090-with-every-int8-prompt-piece-rotated-and-the-dense-copies-made-by-each-call-the-first-token-47-percent-sooner-the-writing-held.md)).
The dense matrices' INT8 copies are made by each call: no VRAM is held for
them. `--model-prefill-dense-activations bf16` keeps the dense matrices and
the shared expert on BF16 activations there, 0.12.0-beta.1's prompt.

What they gain, by the kernels alone on the RTX 5090 at a 65,536-token
prompt: the W8A8 experts 611 ms of expert products instead of 1,233 ms; the
mixes about 230 ms less (a 2,048-token chunk's 80 mixes 9.7 ms instead of
16.8 ms); the dense matrices with the shared expert about 423 ms of products
instead of 1,100 ms (326 ms INT8 by INT8), the shared expert's part a
2,048-token chunk's 40 in 1.4 ms instead of 4.0 ms. From 0.12.0 the gated
delta net's gated norm and the attention's output gate write the FP8 codes
their output projections read, in place of their 16-bit output and the pass
that quantized it: 40 launches fewer a 2,048-token chunk, with the same bits.
By the kernels alone on the RTX 5090 that is within the noise at a
2,048-token chunk and 0.38 ms less at a 4,096-token one.

Served on the RTX 5090 with the MTP head, each file on its default set
against 0.12.0's code before it, every prompt cold (the 16 GB plan is the
RTX 5090 held to a 16 GB card's VRAM budget, not that card;
[the finding](../../findings/2026-12-10-qwen4-35b-a3b-prompt-products-at-8-bits-after-937.md)):

| File, plan | First token, 8,192 tokens | 65,536 tokens | Agent requests | Writing |
|---|--:|--:|--:|--:|
| Trellis, whole card | 0.54 s to 0.43 s, 20% sooner | 4.14 s to 3.30 s, 20% sooner | 1.78 s to 1.43 s, 20% sooner | -2% to +3% |
| Trellis, 16 GB plan | 0.63 s to 0.54 s, 13% sooner | 4.38 s to 3.56 s, 19% sooner | 2.84 s to 2.80 s, 1.5% sooner | -3% to +4% |
| NVFP4, whole card | 0.43 s to 0.34 s, 22% sooner | 3.28 s to 2.49 s, 24% sooner | 1.44 s to 1.11 s, 23% sooner | -5% to +1% |
| NVFP4 by its path, 16 GB plan | 0.91 s, the same | 5.29 s to 5.04 s, 5% sooner | 6.36 s to 6.39 s, the same | -2% to +8% |

A prompt of about 254,000 tokens, timed under the profiler: 17.6 s to 14.5 s
on the trellis file on the whole card, 19.7 s to 16.9 s at the 16 GB plan,
14.3 s to 11.4 s on the NVFP4 file on the whole card and 24.5 s to 24.8 s at
the 16 GB plan, where the expert copies from host RAM bound the read.
Writing runs the same kernels either way: its spread is that of other texts,
the prompt's bits having moved.

From 0.12.0, after the prompt path's remaining kernels (the hyper-connection
mixes, the dense products, the trellis experts, the attention in pairs, the
indexer and the prompt graphs), measured the same way on the RTX 5090 with the
MTP head, each file on its default set, a cold prompt, against the build
before them ([the finding](../../findings/2026-12-12-qwen4-35b-a3b-prompt-read-before-and-after-954.md)):

| File, plan | First token, 8,192 tokens | 65,536 tokens | Agent requests | Writing, one request, temperature 0 |
|---|--:|--:|--:|--:|
| Trellis, whole card | 0.44 s to 0.36 s, 17.5% sooner | 3.35 s to 2.74 s, 18% sooner | 1.42 s to 1.16 s, 18% sooner | -0.1% to +0.6% |
| Trellis, 16 GB plan | 0.65 s to 0.64 s, 1.6% sooner | 3.57 s to 3.22 s, 10% sooner | 1.77 s to 1.64 s, 7% sooner | -0.7% to +0.1% |
| NVFP4, whole card | 0.35 s to 0.29 s, 17.6% sooner | 2.58 s to 2.13 s, 17% sooner | 1.10 s to 0.91 s, 18% sooner | -0.8% to 0% |
| NVFP4 by its path, 16 GB plan | 1.17 s, the same | 4.92 s to 4.86 s, 1% sooner | 2.78 s to 2.83 s, 1.6% later | -1.0% to -1.7% |

A prompt of about 254,000 tokens, timed under the profiler: 14.5 s to 11.4 s
on the trellis file on the whole card, 14.4 s to 12.0 s at the 16 GB plan,
11.7 s to 9.2 s on the NVFP4 file on the whole card and 19.8 s to 18.8 s at
the 16 GB plan. The 16 GB plan on the NVFP4 file reads its experts from host
RAM, and the copies over the bus bind the read, so the kernels gain little
there. On that file at that plan a load's first long reads are level with the
build before: the first 8,192-token read after a load took 1.32 s before and
1.35 s now, the 65,536-token read after it 5.40 s before and 5.38 s now
(both timed under the profiler), since a load's first read
[starts at the widest span](context-and-speculation.md#qwen4-35b-a3bs-auto). At the 16 GB plan the
NVFP4 file's agent requests write 2% faster and its single requests 1.0% to
1.7% slower than the build before, within the 2-3% by which that build's own
runs differ.

## The options

| Option | Models | What it changes | Gain | Quality price | Owner's decision | Release |
|---|---|---|---|---|---|---|
| `--model-prefill-dense-activations fp8` ([details](context-and-speculation.md)) | Qwen4-35B-A3B | A prompt chunk's dense FP8 matrices take FP8 activations instead of BF16, on any chunk of more than 8 tokens: the gated delta net's qkv, z and output projections and the attention's query and output projections, and the shared expert's gate, up and down. From 0.12.0 the hyper-connection mixes take their own field, [in the default set](#the-default-set). Writing is unchanged. The format of the 8-bit products is its own field, [`--model-prefill-dense-format`](context-and-speculation.md) (`auto`: FP8 on compute capability 12.0, INT8 below it). On an RTX 30 or RTX 40 card the trellis file runs them INT8 by INT8 with nothing named, [in the default set](#the-default-set): there this option changes nothing. | Kernels: 20.8 ms less on a 2,048-token chunk on the RTX 5090; from 0.12.0, with the shared expert, a 65,536-token prompt's dense products about 423 ms instead of 1,100 ms, and a 2,048-token chunk's 40 shared experts 1.4 ms instead of 4.0 ms. Served on the RTX 5090, against the same build with it off and no drafting: the first token of an 8,192-token prompt 11.3% sooner (12.7% with four requests at once), of a 65,536-token prompt 12.3% sooner (4.60 s to 4.04 s), of the agent requests 12.2% sooner; writing unchanged. | At 0.11.3, without the shared expert: the prompt's KLD against the original model 1.047x on `hq-e8-2b` KV (top-1 -0.22 points), within the 1.05x limit; 1.053x on `bf16` KV, past it. From 0.12.0, with the shared expert, on `hq-e8-2b` KV: 1.050x alone (-0.23 points; 8,192-token prompts 1.063x), and beside the trellis file's default W8A8 experts 1.052x (-0.22), past the limit; after the prompt 1.003x. [The default set](#the-default-set) has the rest. | From 0.12.0 `auto` by default: on for the NVFP4 file, where with the shared expert and the mixes it costs 1.041x, within the rule, and off for the trellis file; 0.11.3's default is off. On through the switch or its own field. The switch turns it on only on a card of compute capability 12.0 (RTX 50, RTX PRO), where it runs FP8. Named with its own field, it runs on an RTX 30 or RTX 40 card too, INT8 by INT8 under `--model-prefill-dense-format` `auto` or `int8`, from 0.12.0 on a copy of each matrix its call converts (0.12.0-beta.1 held every copy from load, 1.39 GB of VRAM); its quality on those routes, measured on the RTX 5090 with them named, is inside the rule beside the default pieces ([the table above](#the-default-set)). | 0.11.3 |
| `--model-dense-six-bit true` ([details](context-and-speculation.md)) | Qwen4-35B-A3B | The dense FP8 matrices are held in six bits: the load rewrites the gated delta net's, the attention's and the indexer's projections, the shared expert's, the n-gram embedding's and the output head from 8 bits to 6 in place, each 16 values sharing one shift, the small values of a group rounded to its step. Decode and verify rounds and the drafters' head scoring read a quarter fewer bytes of them; a prompt chunk reads the same rounded values. The VRAM the load holds is unchanged. | Kernels: the dense matrices' decode chains take 7.2-13.5% less at 1 to 7 rows on the RTX 5090, about the same at 8; the output head 10-21% less. Served: with the switch, [below](#both-on-served). | The KLD against the original model, relative to the 8-bit load's: 1.020x on `hq-e8-2b` KV both for a prompt and for writing on 4 lanes (top-1 -0.13 and -0.11 points), 1.024x and 1.022x on `bf16` KV (-0.18 and -0.12 points), within the 1.05x limit. No domain goes past 1.10x (the most, 1.056x: 2,048-token math writing on `bf16` KV); three lose more than 0.5 top-1 points: 2,048-token English (-0.71) and Chinese (-0.62) prompts, and 2,048-token prose writing on `bf16` KV (-0.66). | Off by default, the owner's call with both measured; on through the switch or its own field. Runs on every card. | 0.11.3 |
| `--model-prefill-attention-pairs on` ([details](context-and-speculation.md)) | Qwen4-35B-A3B | A prompt chunk's selected rows are attended in pairs past the first 2,048 tokens on `hq-e8-2b` KV: the keys either row of a pair lists are read once for both, the two rows multiplied together on the tensor cores. Writing is unchanged. | A cold 65,536-token read's sparse attention takes 18-24% less on the RTX 5090: 457 to 374 ms on the trellis file's whole card, 437 to 333 ms on the NVFP4 file at the 16 GB plan; by the kernel alone on real selection lists 16-26% under one row at a time ([the finding](../../findings/2026-12-12-qwen4-35b-a3b-prompt-read-before-and-after-954.md)). | The rows' softmax steps over the other row's keys too, so the logits move in their last bits. The prompt's KLD against the original model on `hq-e8-2b` KV, pairs against one row at a time beside [the default set](#the-default-set): 0.999x on the trellis file (top-1 +0.09 points) and 0.998x on the NVFP4 file (+0.02), what is written after it 0.999x and 1.003x; alone 1.000x and 0.998x. Within the rule. | `auto` by default from 0.12.0, the card's plan: on for an RTX 50 or RTX PRO card, its price being within the rule; `off` attends one row at a time, as 0.12.0-beta.1 did unless named. Runs on compute capability 12.0 alone: below it one row at a time, whatever it says. | 0.12.0 |

An option comes on by default only where its quality price, measured,
stays within the rule and the owner has seen its served gain next to it:
that is a change of the option's own default (from 0.12.0, `auto` on the
NVFP4 file for the dense activations), and the switch then has nothing left
to turn on for it there.

## Both on, served

Measured on the RTX 5090 at 0.11.3's release check: Qwen4-35B-A3B on the
`rtx5090` profile, `--speed-options on` against the same build with it off.

| | MTP head (2 drafts) | DFlash2 |
|---|--:|--:|
| writing, one request (code, JSON, conversation, prose) | +3.1% to +4.5% | -2.1% (code) to +3.3% |
| writing, two to four requests at once | -1.2% to +4.2% | -0.4% to +12.0% |
| writing, agent requests | about +8%, within the spread of the starts | +3.6% to +7.4% |
| first token, 8,192-token prompt | 11.4% sooner | 4.7% sooner |
| first token, 65,536-token prompt | 16.2% sooner (5.00 s to 4.19 s) | 6.3% sooner |
| first token, agent requests | 14.1% sooner | 5.5% sooner |
| first token, a short prompt | 29% later (44 ms to 57 ms) | 20% later |

A short prompt's first token is later because the six-bit form widens each
dense matrix back to 8 bits for every prompt chunk, a fixed cost that a long
prompt's FP8 activations more than pay back. From 0.12.0 the load widens once,
in bytes the rewrite left unread, every matrix that fits there, and a chunk
widens only the largest again (101 of 322 matrices on Qwen4-35B-A3B); the
figures here were measured before.

From 0.12.0, measured the same way beside [the default set](#the-default-set)
with the MTP head, on the build of spec #954 ([the finding](../../findings/2026-12-12-qwen4-35b-a3b-prompt-read-before-and-after-954.md)):
on the trellis file the switch adds the dense matrices with the shared expert
and the six-bit form. On the whole card the first token of an 8,192-token
prompt comes 13.8% sooner, of a 65,536-token prompt 15.4% sooner (2.74 s to
2.32 s), of the agent requests 15.1% sooner and of a short prompt 27% later;
writing alone is 2% to 8% faster, four requests at once 1-2% slower. At the
16 GB plan a 65,536-token prompt comes 8.1% sooner (3.22 s to 2.96 s). On the
NVFP4 file, which runs the dense matrices on FP8 by default, the switch adds
the six-bit form alone: on the whole card a long prompt's first token 1.5% to
2.4% later, for writing alone 4.7% to 5.3% faster and four requests at once
1.5% to 2.3% slower; at the 16 GB plan its agent requests write 2.6% to 3.7%
slower.

Their quality price together, measured the same way on `hq-e8-2b` KV: the
prompt's KLD against the original model is 1.064x the default build's (top-1
-0.38 points), past the 1.05x limit, with 2,048-token prose (1.139x) and
8,192-token code (1.107x) past 1.10x and 2,048-token Chinese and English
losing 1.00 and 0.81 top-1 points; writing on 4 lanes is 1.020x (top-1 -0.11
points). Together they cost a prompt more than each one alone does, so neither
is on by default. From 0.12.0, beside the trellis file's default set (the W8A8
experts and the mixes on FP8), with the shared expert among the dense
matrices: the prompt's KLD 1.072x (top-1 -0.32 points), and what is written
after the prompt 1.020x (-0.19 points).

## How the switch decides

- **Off** (the default): every option runs at its own field's value, and with
  none named the model runs exactly as a build without the switch.
- **`auto`**, an option's own default from 0.12.0
  (`--model-prefill-dense-activations`), is said as the route the file gets:
  on the NVFP4 file the start line, the metrics and the Monitor show `fp8`,
  on, with the file's default as its source; on the trellis file `bf16`, off,
  on an RTX 50 or RTX PRO card, and `int8`, on, on an RTX 30 or RTX 40 card.
  The load's `ignis.runtime.prompt_routes` line says the same.
- **On**: every option whose own field is not set takes its faster value, on
  a card that runs it. On a card that does not, the option keeps its own
  value and the start line says it is off: the switch never makes a load
  fail. An option that runs on some cards alone takes a card the server could
  not read at start for one that does not.
- **An option's own field always wins**, on or off, set anywhere the operator
  sets values: a flag, an env var, the config file or a live change, even at
  the value of its default. `--speed-options on
  --model-prefill-dense-activations bf16` runs every option but that one.
- **Only the models an option names take it.** Qwen3.8-27B and
  Qwen3.8-Flash-Next take none of today's options: the switch changes nothing
  on them.

So the precedence of an option's value is: flag, env var, config file, the
switch, profile, built-in default. An option you name on a card that cannot
run it is refused by the load, naming it ([Troubleshooting](../troubleshooting.md)).

The switch is fixed for the life of the load: a change to it, live or at the
next start, reloads a model that takes an option, and only that model.

`config generate` writes the switch and leaves each option you did not name
out of the file, so a start reading the file follows the switch, its own or a
flag's. An option you named is written and keeps its value against the
switch. Any file that names an option, at whatever value, holds it against
the switch: delete its line to let the switch decide.

## Where you see it

- **The start line.** Every text model's load says the switch and each option
  the model takes, with its value and what set it, as the
  `ignis.config.speed_options` event:
  `speed options on: 3 of 3 on for Qwen4-35B-A3B; on: model.prefill_dense_activations fp8 (--speed-options), model.dense_six_bit true (--speed-options), model.prefill_attention_pairs on (--speed-options)`.
  With the switch off: `speed options off: 2 of 3 on for Qwen4-35B-A3B; on:
  model.prefill_dense_activations fp8 (the file's default),
  model.prefill_attention_pairs on (the card's plan); off:
  model.dense_six_bit false (default); --speed-options on turns them on`
  (the NVFP4 file on an RTX 50 or RTX PRO card, where the pairs run; the trellis
  file says `bf16 (the file's default)` among the off ones, and a card below
  compute capability 12.0 says `model.prefill_attention_pairs off (the card's plan)`). A model that takes none: `speed options on: none for
  Qwen3.8-27B`.
- **`GET /v1/config`** shows the switch under `speed.options` and each
  option's value in force in its model's section
  (`model.qwen435ba3b.prefill_dense_activations`,
  `model.qwen435ba3b.dense_six_bit`).
  `GET /v1/config/origins` says where it came from: `speed_options` for an
  option the switch turned on, spelled by the switch's own flag, env var or
  file key, else the option's own source.
- **The Playground.** The Server view's row of an option the switch turned
  on reads `Turned on by --speed-options`; the Monitor's
  [Speed options](../playground/monitor.md) panel shows the switch and each
  option of the loaded model, on or off, its value and what set it.
- **`/metrics`**: `ignis_speed_options_switch` and one
  `ignis_speed_option_info` series per option the loaded model takes
  ([metrics](../reference/metrics.md)).
