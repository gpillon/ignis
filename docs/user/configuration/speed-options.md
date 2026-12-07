---
title: "Speed options"
description: "One switch, --speed-options on, for every option that makes a model faster and moves the bits of its answers: what each one changes, what it gains and what it costs."
sidebar:
  order: 13
---

From 0.11.3. Some options make a model faster by computing in a lower
precision, and so move the bits of its answers: greedy text with one on is not
the text the model writes with it off. Each such option is off by default and
has its own field. `--speed-options on` (`IGNIS_SPEED_OPTIONS=on`, in the file
`speed: { options: on }`) turns all of them on at once, for the models they
apply to.

```sh
ignis-server --speed-options on                     # every speed option on
ignis-server --speed-options on --model-prefill-dense-activations bf16   # all but one
ignis-server --model-prefill-dense-activations fp8  # one, without the switch
```

## The options

| Option | Models | What it changes | Gain | Quality price | Owner's decision | Release |
|---|---|---|---|---|---|---|
| `--model-prefill-dense-activations fp8` ([details](context-and-speculation.md)) | Qwen4-35B-A3B | A prompt chunk's dense FP8 matrices take FP8 activations instead of BF16, on a chunk of 512 tokens or more: the gated delta net's qkv, z and output projections and the attention's query and output projections. Writing is unchanged. | Kernels: 20.8 ms less on a 2,048-token chunk on the RTX 5090. Served on the RTX 5090, against the same build with it off and no drafting: the first token of an 8,192-token prompt 11.3% sooner (12.7% with four requests at once), of a 65,536-token prompt 12.3% sooner (4.60 s to 4.04 s), of the agent requests 12.2% sooner; writing unchanged. | The prompt's KLD against the original model: 1.046x on `hq-e8-2b` KV (top-1 -0.28 points), within the 1.05x limit; 1.053x on `bf16` KV, past it. Two domains go past 1.10x: 2,048-token prose (1.105x, both KV formats) and 8,192-token code (1.117x, `bf16` KV). | Off by default, the owner's call with both measured; on through the switch or its own field. Runs on a card of compute capability 12.0 (RTX 50, RTX PRO). | 0.11.3 |

Each option stays off by default until the owner has seen its served gain
next to its quality price; bringing one to the default is a change of that
option's own default, and the switch then has nothing left to turn on for it.

## How the switch decides

- **Off** (the default): every option runs at its own field's value, and with
  none named the model runs exactly as a build without the switch.
- **On**: every option whose own field is not set takes its faster value, on
  a card that runs it. On a card that does not, or one the server could not
  read at start, the option keeps its own value and the start line says it is
  off: the switch never makes a load fail.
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
  `speed options on: 1 of 1 on for Qwen4-35B-A3B; on: model.prefill_dense_activations fp8 (--speed-options)`.
  With the switch off: `speed options off: 0 of 1 on for Qwen4-35B-A3B; off:
  model.prefill_dense_activations bf16 (default); --speed-options on turns
  them on`. A model that takes none: `speed options on: none for
  Qwen3.8-27B`.
- **`GET /v1/config`** shows the switch under `speed.options` and each
  option's value in force in its model's section
  (`model.qwen435ba3b.prefill_dense_activations`).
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
