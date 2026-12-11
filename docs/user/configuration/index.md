---
title: "Configuration"
description: "Fields, groups, flags, env vars and the config file; precedence, per-model scopes, profiles and live changes."
sidebar:
  order: 1
---

Every setting is one **field** in a **group** — `server`, `model`, `speed`
([speed options](speed-options.md)), `vram`,
`reuse`, `switch`, `spec`, `vision`, `media`, `image`, `speech`, `download`, `ngram`, `kv_disk`,
`connector` ([the connector](../guides/connector.md#the-settings)) — and has the same name on every surface
([ADR 0046](../../adr/0046-one-declaration-per-config-field.md)):

| Surface | Spelling | Example |
|---|---|---|
| flag | `--<group>-<field>` | `--reuse-kv-host-pool-bytes 8G` |
| env var | `IGNIS_<GROUP>_<FIELD>` | `IGNIS_REUSE_KV_HOST_POOL_BYTES=8G` |
| config file | `<group>: { <field>: … }` | `reuse: { kv_host_pool_bytes: 8G }` |

`ignis-server help --fields` prints every field — flag, env var, file key,
default, rule, the models that take it — from the table the server itself is
built from; it is the reference, and the tables below add the why. (`--format
json` gives the same list to a tool.) A bool's flag may stand bare
(`--server-ui` is `--server-ui true`) or take its value (`--server-ui false`).

**Precedence**, highest first: flag, env var, config file, profile, built-in
default. An empty value is an unset one. `--speed-options on` sits
between the config file and the profile for the options it turns on
([speed options](speed-options.md)).

**Per model.** A field several models take but want sized differently has a
family-scoped variant beside it — `qwen38` for Qwen3.8-27B, `qwen38flashnext`
for Qwen3.8-Flash-Next, `qwen435ba3b` for Qwen4-35B-A3B:
`--qwen38flashnext-reuse-kv-host-pool-bytes 1G`,
`IGNIS_QWEN38FLASHNEXT_REUSE_KV_HOST_POOL_BYTES`, or in the file
`reuse: { qwen38flashnext: { kv_host_pool_bytes: 1G } }`. Within each source
the family's value wins over the general one, and a model switch takes the
target model's own. A field only one model has (`--model-prefill-attention`,
the Flash-Next knobs) is refused at start when set for the other model, and
dropped with a log line when a switch moves to the other model. Qwen4-35B-A3B
takes the settings of Flash-Next's expert cache and n-gram table, each in its
own section, and ignores the vision ones.

**The config file.** JSON or YAML, named by `--config <path>` /
`IGNIS_CONFIG` (it must exist). With neither, a start looks for
`./ignis.config.yaml`, `./ignis.config.json`, then `%APPDATA%\ignis\config.yaml`
(Windows) or `$XDG_CONFIG_HOME/ignis/config.yaml` / `~/.config/ignis/config.yaml`
(Linux); the first found is used. The startup line `ignis.config.source` says
which (`explicit`, `discovered` or `none`). An unknown key or a bad value in it
refuses the start naming the key.

```sh
ignis-server config generate --out ignis.config.yaml   # every default, plus any flags given
ignis-server config print                              # what would run: file + env + flags
ignis-server config patch --model-max-context 131072   # change the file in place
```

**Profiles.** `--profile <name>` / `IGNIS_PROFILE` / the file's `profile:`
names a bundle of hardware-shaped defaults, below the file and above the
built-in defaults. Six are built in, and the default, `--profile auto`,
picks one by the card's total memory as NVML reports it — on the DGX Spark's
unified memory, where NVML has no figure, through `cudaMemGetInfo`
([the DGX Spark guide](../guides/dgx-spark.md)): under 14 GiB
(a 12 GB card) `rtx-12gb`, from 14 GiB up to 20 GiB
(a 16 GB card) `rtx-16gb`, from 20 GiB up
to 28 GiB (an RTX 3090 or RTX 4090)
`rtx-24gb`, 28 to 40 GiB (a 5090) `rtx5090`, 88 to 104 GiB
(an RTX PRO 6000) `rtxpro6000`, 112 to 144 GiB (a 128 GB machine, the
DGX Spark) `dgx-spark`. A card of any other size, or a total no read
reaches, is refused, naming `--profile` — at a start, and at `config
generate|print|patch` and `model list|download` too, which resolve exactly as a
start would, except that the `model` commands need no card: to them a total
no read reaches (no NVIDIA driver) is no card, as on a build without CUDA; a
profile you name (`--profile`, `IGNIS_PROFILE`, the
file's `profile:`, `none` included) always wins and the card is not consulted
for the choice. The start's log line `ignis.config.source` names the profile
chosen and the total it was chosen by; `GET /v1/config` and the Playground show
the profile it resolved to. A build without CUDA has no card, so `auto` there is
`none`.
- `rtx5090` holds numbers measured on that card. Under it
  Flash-Next keeps its calibration-hottest 2 GiB of experts in VRAM, its
  expert cache's fixed part
  (`--vram-pinned-expert-bytes 2G`, [the pinned hot set](host-ram.md#host-ram-for-flash-next)):
  2.1 GB less RAM for at most ~1% of three-lane decode. `--vram-pinned-expert-bytes 0`
  turns it off. Where Qwen4-35B-A3B's experts stream, the profiles split its
  cache by the LRU's bytes instead (`--vram-expert-lru-bytes`). The 27B prefills 2,048 tokens a chunk (`--model-prefill-chunk`):
  with vision on that costs no VRAM, and long prompts prefill ~2% faster
  ([finding](../../findings/2026-10-21-the-27b-prefill-chunk-at-2048.md)).
  It drafts up to 15 tokens a round with DFlash2:
  structured output 25 to 64% faster than at 7, free text within 2% of it
  ([Profiles and defaults](../concepts/profiles.md#rtx5090)).
  Flash-Next prefills 8,192, as `make` always started it: each of its chunks
  streams its experts once
  ([finding](../../findings/2026-10-07-flash-next-prefill-chunk-and-decode-share.md)).
- `rtxpro6000` is the RTX PRO 6000 Blackwell series (Workstation, Max-Q,
  Server Edition, 96 GB each), measured on a Server Edition under Linux
  ([finding](../../findings/2026-10-18-rtxpro6000-profile-measured.md)). Both
  models get 1,048,576 tokens of context (both with YaRN at 4, which `auto` rope scaling picks for them). Flash-Next gets 8 decode
  lanes, MTP speculation with 3 draft tokens
  ([Flash-Next speculation (MTP)](flash-next-mtp.md)) and `--ngram-hot-bytes auto`: the
  whole n-gram table in RAM when the host plan leaves room for it
  ([Flash-Next n-gram startup cache](ngram-cache.md)). Everything else is as on the
  5090, except that the 27B's VRAM headroom stays at its default and
  it drafts 7 tokens a round where the 5090 drafts 15: no window past
  7 is measured on this card yet. `--profile
  auto` picks it on this card; `--profile rtxpro6000` names it.
- `dgx-spark` is the DGX Spark (GB10 Grace Blackwell, 128 GB of unified
  LPDDR5x, compute capability 12.1): `rtxpro6000`'s values derived onto it,
  nothing of them measured on a Spark yet, and the memory plan still treats
  the device and the host as two pools where the card has one
  ([Profiles and defaults](../concepts/profiles.md#dgx-spark),
  [the DGX Spark guide](../guides/dgx-spark.md)). `--profile
  auto` picks it on a card of 112 to 144 GiB; `--profile dgx-spark` names it.
- `rtx-16gb` is the 16 GB class (RTX 5060 Ti 16 GB, 5070 Ti, 5080, and the
  RTX 4060 Ti 16 GB and RTX 4080): derived,
  not measured, since no 16 GB card exists in the project. The 27B at
  262,144 tokens of context on two decode lanes, with DFlash2 at 7 draft
  tokens and the drafter's head `auto`, vision on at 4,096 tokens an image (the tower and pool in host RAM, so
  no context lost while no image is in flight), the VRAM headroom of the
  5090's 27B (1200M) and a 1,024-token prefill chunk, at that width with no
  lane decoding too ([the solo width](context-and-speculation.md#the-solo-width)
  pinned to it).
  It names no model: a start with no artifact takes the catalog's 16 GB entry
  of the default id.
- `rtx-12gb` is the 12 GB class (RTX 5070, the 12 GB RTX 4070
  family, RTX 3060 12 GB, RTX 3080 Ti): measured on the 5090 held to a 12 GiB
  budget, not on a 12 GB card. The 27B at 131,072 tokens of context, which
  adapt 16,384 at a time (`--model-adapt-context-step`) to what the card's
  free memory holds: on a real card with a desktop, less
  ([on a real 12 GB card](vram-and-kv-pool.md#on-a-real-12-gb-card)); on one decode lane,
  drafting with its MTP head at 7 draft tokens, vision on at 4,096 tokens an
  image in host RAM, a VRAM headroom of 512M and a 512-token prefill chunk,
  the solo width pinned to it. It names no model: a start with no artifact
  takes the catalog's 12 GB entry of the default id, `qwen3.8-27b-12g`
  ([Profiles and defaults](../concepts/profiles.md#rtx-12gb)).
- `rtx-24gb` is the 24 GB class (RTX 3090, RTX 4090): the 5090 profile's
  values for the 27B but its draft window (VRAM headroom 1200M, a 2,048-token
  prefill chunk, DFlash2 at 7 draft tokens where `rtx5090` drafts 15,
  vision on with the tower and pool in host RAM,
  the default lanes and drafter's head) at 1,048,576 tokens of context (YaRN
  at 4 under `auto` rope scaling), the 27B's whole compressed-KV attention
  envelope, measured on the 5090 held to a 24 GiB budget
  ([Profiles and defaults](../concepts/profiles.md#rtx-24gb)). No catalog
  entry states the 24 GB class, so the 27B is the catalog's 16 GB entry here
  too, and the profile names no model. The 27B's solo width is pinned to its
  2,048-token chunk, as on the 16 GB class.

**Adaptation.** A profile's values, and the built-in defaults, are what the
27B asks for, not what it insists on: when the VRAM plan cannot hold them in
the memory the start finds free, the load lowers them, in this order, and
plans again after each step. Before any of them it settles
[the solo width](context-and-speculation.md#the-solo-width): `auto` keeps a
wider chunk only where the plan holds it with nothing below adapted and room
for a second request, else the prefill chunk, and a width you named falls to
the prefill chunk as the first step (`prefill_chunk_solo 8192 -> 2048`), the
one named value that adapts.

1. the drafter's head: a `shortlist` from a profile falls to `full` (the
   shortlist is bound beside the full head and costs ~357 MB);
2. `--model-max-context`, down `--model-adapt-context-step` tokens at a time
   (65,536; 16,384 under `rtx-12gb`) to one step, keeping the largest context at which the KV pool
   holds one whole sequence and a spare reservation of
   `--vram-adapt-spare-tokens` (65,536) for a second request (at one lane,
   the sequence alone);
3. `--spec-decode-lanes` to 1, after which the context steps down again from
   the profile's value.

A start that fits as configured changes nothing, even when its pool has no
room for a second request: a budget one byte smaller can therefore run a
smaller context that has that room. A value you name (a flag, an env var, the
config file, a live patch -- even one equal to the default) never adapts. With
the lanes named, a context with room for the spare reservation still wins
first; only when none has it does the load keep the largest context the plan
holds, and the log says `one sequence only`. The `ignis.runtime.vram_plan` log
event lists every step taken in `adapted`, empty when none was -- on the 5090
under `rtx5090`, a budget that holds one lane of 327,680 tokens and no eight
lanes gives `decode_lanes 8 -> 1, max_context 1048576 -> 327680
(adapt_context_step 65536, one lane)`. `GET /v1/models`
reports the same steps in `adapted`, beside the context the load runs
(`max_model_len`) and its decode lanes (`decode_lanes`), while `GET /v1/config`
keeps the values configured. When not even one step's context on one lane
fits, the start is refused with that plan's deficit and every step it tried.
DFlash2 is never switched off; a budget named with
`--vram-allow-oversubscription` never adapts, nor does a named
`--vram-kv-pool-bytes` below one sequence (refused by name, as before).
`make` leaves the 27B's context to the profile, so it adapts; `MAX_CONTEXT=n`
names one, which does not.

From 0.12.0 an expert model (Qwen4-35B-A3B, Flash-Next) adapts its context alone, and for
another reason: not because its plan is refused, since its expert cache takes
what the plan leaves, but because every routed expert on the card is faster
than experts streamed from host memory. When the context the profile or the
default gave leaves no room for every expert beside one whole sequence,
`--vram-context-priority` (0 to 100) says who pays the bytes missing: the
context 100 less it percent, lowered `--model-adapt-context-step` tokens at a
time by the fewest steps that save that share, never below one step, and the
experts the rest, streamed from host memory
([context or experts](../concepts/vram-plan.md#context-or-experts)). At 0 the
context goes down until every expert fits, or to its last step; at 100, the
default, it never moves; the `rtx5090` and `rtxpro6000` profiles give
Qwen4-35B-A3B 0 and Flash-Next 100. The log event
`ignis.runtime.flash_next_plan` names the step in `adapted` -- for example
`max_context 1048576 -> 917504 (adapt_context_step 65536, every expert in
VRAM)`, or `(adapt_context_step 65536, context_priority 50, experts
offloaded)` where the experts pay a share -- as `GET /v1/models` does, beside
`max_context_configured`, `context_priority` and `experts_offloaded_bytes`,
which `GET /v1/config` names in its `plan`. A context you name, or a
`--vram-kv-pool-bytes` you size, is never lowered: the priority is ignored,
and `context_priority_ignored` says beside which. `make` leaves
Qwen4-35B-A3B's context to the profile; Flash-Next's make default names
262,144 tokens, which does not adapt.

A file's `profiles: { <name>: { <group>: { … } } }` defines one for any other
card. `auto` picks the class's profile by name, the lookup a named profile
goes through, so a file whose `profiles:` redefines `rtx-16gb`, `rtx-24gb`,
`rtx5090` or `rtxpro6000` replaces what `auto` picks for that class. A profile
called `none` or `auto` is refused when the file is read: both words mean
something to `--profile`, so such a profile could never be reached.

`config generate` writes every resolved value as a value of the FILE, the
profile's among them: a file generated under `auto` carries the numbers of the
card class it was generated on, and a value in a file never adapts to the card
that reads it. Two exceptions: the 27B's shape policy where a
profile gave it (`rtx5090`'s `mixed`), which the file leaves to the profile:
a start from it takes the profile's again, the NVFP4 artifact's
([speculative decoding](../concepts/speculative-decoding.md#where-a-draft-setting-counts));
and each speed option you did not name, which the file leaves to
the switch it writes ([speed options](speed-options.md)). Generate with `--profile none` for a file that does not depend on
the card.

**At runtime.** `GET /v1/config` shows the running configuration (fields
declared visible only: never the API key); `GET /v1/config?format=yaml` shows
it as the config file it amounts to, the text `config print` writes.
From 0.12.0 both answers name the adaptations the load took beside it, in the
`ignis-model-adapted` header, as `GET /v1/models` spells them in `adapted`
(`max_context 1048576 -> 917504 (adapt_context_step 65536, every expert in
VRAM)`); a load that adapted nothing sends no such header, and 0.11.3 sends it
on no load.
Both are in the file's shape: a group key holds the shared value, and a model
family's section (the loaded model's too) sits beside it wherever that family's
value differs, so what the loaded model runs with is its section's, else the
group's.
`PATCH /v1/config` takes a partial document in the file's shape: a change to
the deadlines, the message policies, the thinking defaults or the switch
knobs applies at once, and so does a value the loaded model does not run with
— one in the other model's family section, or a group value the loaded model
overrides in its own — which that model uses when it next loads; a change to
anything the loaded model's load is built from reloads it with the whole
patch, as a model switch does. A `null` removes a key: in a family's section,
so the group's value applies to that model again; at a group key, so the
profile's or the built-in default applies — a flag or an env var that sets the
field still outranks the file, and the answer names it. A field only some
models take (`spec.draft_rows`) is set and removed in the loaded model's
section, or, when that model does not take it, in Flash-Next's or the 27B's,
whichever takes it; the key that names it does not matter. Turning speculation off takes one step:
`{"spec":{"qwen38flashnext":{"backend":"off"}}}` is enough. Such a
patch leaves the draft options where they are, in the file and in the patches
before it, ignored while speculation is off, so a patch that sets the backend
again runs them; a count named beside `off`, or set by a flag or an env var, is
ignored too ([where a draft setting counts](../concepts/speculative-decoding.md#where-a-draft-setting-counts)).
Either way it is
written to the config file in use once it has taken, a removed key and the
section it empties taken out. `GET /v1/config/fields` says what each of those fields
is: its key, kind, default, rule, the model families that take it, and whether
a change is live, needs a reload, or can only be made at start — the same
declarations as `ignis-server help --fields --format json`, minus the fields
`GET /v1/config` hides; `?group=` and `?names=` (a comma list of
`<group>.<field>` keys) ask for some of them. `GET /v1/config/origins` says where each value in force
comes from, for the shared value and for each model family: the default, the
profile, the card, the speed options' switch, the file, an env var, a flag or a live change, whether it
was set for that family itself, and the flag, env var, file key or profile
that set it, the card that decided it (the prompt attention's integer band
and the dense prefill on a card below compute capability 12.0), or the
switch's own spelling for an option `--speed-options on` turned on
([speed options](speed-options.md)).
A family's own value in the file or from a live change is the one a group
change does not reach and a `null` removes.
