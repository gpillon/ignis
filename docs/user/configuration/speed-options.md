---
title: "Speed options"
description: "One switch, --speed-options on, for every option that makes a model faster and moves the bits of its answers: what each one changes, what it gains and what it costs."
sidebar:
  order: 13
---

Some options make a model faster by computing in a lower
precision, and so move the bits of its answers: greedy text with one on is not
the text the model writes with it off. Each such option is off by default and
has its own field. `--speed-options on` (`IGNIS_SPEED_OPTIONS=on`, in the file
`speed: { options: on }`) turns all of them on at once, for the models they
apply to.

```sh
ignis-server --speed-options on                     # every speed option on
ignis-server --speed-options on --model-prefill-dense-activations bf16   # all but one
ignis-server --model-prefill-dense-activations fp8  # one, without the switch
ignis-server --model-dense-six-bit true             # another, without the switch
```

## The options

| Option | Models | What it changes | Gain | Quality price | Owner's decision | Release |
|---|---|---|---|---|---|---|
| `--model-prefill-dense-activations fp8` ([details](context-and-speculation.md)) | Qwen4-35B-A3B | A prompt chunk's dense FP8 matrices take FP8 activations instead of BF16, on any chunk of more than 8 tokens: the gated delta net's qkv, z and output projections and the attention's query and output projections, and the shared expert's gate, up and down, and from 0.12.0 the hyper-connection mixes' two products. Writing is unchanged. The format of the 8-bit products is its own field, [`--model-prefill-dense-format`](context-and-speculation.md) (`auto`: FP8 on compute capability 12.0, INT8 below it). | Kernels: 20.8 ms less on a 2,048-token chunk on the RTX 5090; the hyper-connection mixes 5.1 ms less (from 0.12.0). Served on the RTX 5090, against the same build with it off and no drafting: the first token of an 8,192-token prompt 11.3% sooner (12.7% with four requests at once), of a 65,536-token prompt 12.3% sooner (4.60 s to 4.04 s), of the agent requests 12.2% sooner; writing unchanged. | Measured before the shared expert and the hyper-connection mixes joined the option (spec #937); measured again for the release that ships it. The prompt's KLD against the original model: 1.047x on `hq-e8-2b` KV (top-1 -0.22 points), within the 1.05x limit; 1.053x on `bf16` KV, past it. Two domains go past 1.10x, both on `bf16` KV: 2,048-token prose (1.105x) and 8,192-token code (1.117x). | Off by default, the owner's call with both measured; on through the switch or its own field. The switch turns it on only on a card of compute capability 12.0 (RTX 50, RTX PRO), where it runs FP8. Named with its own field, it runs on an RTX 30 or RTX 40 card too, INT8 by INT8 under `--model-prefill-dense-format` `auto` or `int8`, whose copies of the matrices take 1.72 GB of VRAM; its quality there is not measured yet. | 0.11.3 |
| `--model-dense-six-bit true` ([details](context-and-speculation.md)) | Qwen4-35B-A3B | The dense FP8 matrices are held in six bits: the load rewrites the gated delta net's, the attention's and the indexer's projections, the shared expert's, the n-gram embedding's and the output head from 8 bits to 6 in place, each 16 values sharing one shift, the small values of a group rounded to its step. Decode and verify rounds and the drafters' head scoring read a quarter fewer bytes of them; a prompt chunk reads the same rounded values. The VRAM the load holds is unchanged. | Kernels: the dense matrices' decode chains take 7.2-13.5% less at 1 to 7 rows on the RTX 5090, about the same at 8; the output head 10-21% less. Served: with the switch, [below](#both-on-served). | The KLD against the original model, relative to the 8-bit load's: 1.020x on `hq-e8-2b` KV both for a prompt and for writing on 4 lanes (top-1 -0.13 and -0.11 points), 1.024x and 1.022x on `bf16` KV (-0.18 and -0.12 points), within the 1.05x limit. No domain goes past 1.10x (the most, 1.056x: 2,048-token math writing on `bf16` KV); three lose more than 0.5 top-1 points: 2,048-token English (-0.71) and Chinese (-0.62) prompts, and 2,048-token prose writing on `bf16` KV (-0.66). | Off by default, the owner's call with both measured; on through the switch or its own field. Runs on every card. | 0.11.3 |

Each option stays off by default until the owner has seen its served gain
next to its quality price; bringing one to the default is a change of that
option's own default, and the switch then has nothing left to turn on for it.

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
prompt's FP8 activations more than pay back.

Their quality price together, measured the same way on `hq-e8-2b` KV: the
prompt's KLD against the original model is 1.064x the default build's (top-1
-0.38 points), past the 1.05x limit, with 2,048-token prose (1.139x) and
8,192-token code (1.107x) past 1.10x and 2,048-token Chinese and English
losing 1.00 and 0.81 top-1 points; writing on 4 lanes is 1.020x (top-1 -0.11
points). Together they cost a prompt more than each one alone does, so neither
is on by default.

## How the switch decides

- **Off** (the default): every option runs at its own field's value, and with
  none named the model runs exactly as a build without the switch.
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
  `speed options on: 2 of 2 on for Qwen4-35B-A3B; on: model.prefill_dense_activations fp8 (--speed-options), model.dense_six_bit true (--speed-options)`.
  With the switch off: `speed options off: 0 of 2 on for Qwen4-35B-A3B; off:
  model.prefill_dense_activations bf16 (default), model.dense_six_bit false
  (default); --speed-options on turns them on`. A model that takes none: `speed options on: none for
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
