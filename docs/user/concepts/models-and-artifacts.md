---
title: "Models and artifacts"
description: "What a .ninfer artifact is, the model families ignis serves, how a served id maps to a catalog entry, and how each family uses VRAM and host RAM."
sidebar:
  order: 2
---

A model reaches ignis as an **artifact**, is identified to clients by a
**served id**, and belongs to a **family** that decides how it runs. This page
explains those three words and what differs between the families in memory.
Fetching and pointing at a model is covered in
[Get a model](../guides/models.md).

## The artifact

An artifact is a `.ninfer` container: the weights, the tokenizer and the chat
template in one file, plus, for the 27B, a grafted DFlash2 drafter module and
the checkpoint's own multi-token-prediction (MTP) head, its two drafters
([ADR 0002](../../adr/0002-load-ninfer-artifact.md)). It is loaded as it is
stored; the kernels read the weight planes directly, with no conversion on the
host at load.

Next to it sits a **provenance sidecar**, `<artifact>.graft.json` or
`<artifact>.conversion.json`, which records how the container was produced.
The load verifies the artifact against it, and a mismatch refuses the start.
The catalog pins the same files by byte count and SHA-256, so a download is
checked before it is renamed into place.

A few facts about an artifact are read from the file, never configured:

- **The family.** The container's own header says which architecture it runs
  as; no flag can override it.
- **The body format.** How the transformer layers are stored. The 27B in the
  built-in catalog is NVFP4 (4-bit floating point with a scale per 16 values)
  with a few BF16 exception tensors; Flash-Next's experts are stored in a
  trellis code at 2 to 4 bits per expert projection, 2.5 on average.
- **The expert format.** A mixture-of-experts file stores all its
  routed experts in one expert format, trellis or NVFP4. A file with an expert in
  any other format, or with experts in both, is refused at the start, naming
  the expert. NVFP4 experts load on a Blackwell card only, those the card
  cannot hold in host RAM as trellis ones are
  ([the VRAM plan](vram-plan.md)).
- **The identity of a retained state.** Retained prompt state carries the
  artifact's structural hash, so state captured under one artifact is never
  written into another
  ([the KV cache and prompt reuse](kv-cache-and-prompt-reuse.md)).

Flash-Next has two **companion containers** beside the main one, each holding
one optional part of the model. The **MTP companion** (about 1 GB) holds the
multi-token-prediction head, and is bound only when MTP speculation is on
([speculative decoding](speculative-decoding.md)). The **vision companion**
(about 0.5 GB) holds the checkpoint's vision encoder: its tower, every
matrix at 8 bits, and the merger that writes Flash-Next's 2,560-wide
embeddings. Each records which main container it belongs to, and a mismatched
pair is refused by name. The catalog downloads both with the model, whether
or not the part is used.

### A `.ignis` model

ignis also loads a model kept as `.ignis`, a format that holds the
whole model: the text weights, the MTP head, the vision encoder and what ignis
otherwise reads from the files beside them. It needs no sidecar and no companion
container. Every `.ninfer` artifact loads as before. In the catalog,
Qwen4-35B-A3B is one `.ignis` file, and every other model is still `.ninfer`.
ignis tells the two apart by what is in the file, not by its name.

- **One file or several.** A `.ignis` model can be one file, a file for each of
  its parts, or pieces of a given size. Keep them in one folder and point
  `--model-artifact` at any of them: nothing has to be joined first.
- **A part that is off takes no VRAM.** The MTP head and the vision encoder are
  loaded only when you turn them on. For a mixture-of-experts model, whose head
  and encoder come as separate containers in `.ninfer`, the file that holds only
  such a part can stay undownloaded: the text model runs without it, and a start
  that turns the part on names the missing file.
- **A part that comes later.** A part loaded on its own that the model's file
  does not hold, such as Qwen4-35B-A3B's DFlash2 drafter, can come in a file of
  its own beside it, named after the model's file: `qwen4_35b_a3b.dflash2.ignis`
  beside `qwen4_35b_a3b.ignis`. Whoever has the model adds that file alone,
  and the model's file stays as it is. The catalog publishes no such file:
  both of Qwen4-35B-A3B's files hold the drafter
  ([its drafter](speculative-decoding.md#qwen4-35b-a3bs-two-drafters)).
  ignis looks for it when the part is
  turned on, and refuses by its name one that is another model's; given to
  `--model-artifact` in place of the model, it is refused too.
- **What a start checks.** It reads the model's index and the size of each file,
  which takes no time, and refuses by its name a file that is incomplete, another
  model's, or needed and missing. It does not read every byte:
  `ignis-artifact-file check` does, against the hashes in the file.

`ignis-artifact-file` is a command of the source tree (`cargo run --release -p
ignis-artifact --bin ignis-artifact-file -- <command>`). It needs no GPU and
never converts the weights again:

| Command | What it does |
|---|---|
| `repack --main model.ninfer --part mtp=head.ninfer --smallest-card 32 --date 2026-12-04 --out model.ignis` | makes a `.ignis` of a `.ninfer` model and its companions |
| `repack --main other.ninfer --parts-of model.ignis --smallest-card 16 --date 2026-12-13 --out other.ignis` | makes a `.ignis` of a `.ninfer` model of the same family and other weights, such as an abliteration, with the parts of `model.ignis` that load on their own (its MTP head, vision tower and drafter) carried in as they are, byte for byte; it refuses a file of another model, one with the same weights id, and a part also given with `--part` |
| `replace model.ignis --part mtp=head.ninfer --main model.ninfer --date 2026-12-14 --out new.ignis` | writes the model again with a part that loads on its own, such as its MTP head, from a later conversion of it, every other part as it is, byte for byte, so the model keeps its name; the companion must be pinned to a `.ninfer` of the model's family, and the part's version is the next one unless `--version` says; it refuses a part the model does not hold, a companion of another kind and the conversion the file holds already |
| `split model.ignis --out cut.ignis --piece-mib 4096` | writes it in pieces of at most 4 GiB; `--parts` writes a file for each part |
| `join cut-00001-of-00003.ignis --out model.ignis` | writes one file again |
| `add model.ignis --part dflash2=drafter.ninfer --main model.ninfer --date 2026-12-06` | writes a part the model's file lacks in a file of its own beside it, `model.dflash2.ignis`, from the companion and the `.ninfer` it is pinned to, which must be the model's |
| `check model.ignis` | reads every byte and names the damaged parts, of a model or of a file of added parts |
| `set model.ignis smallest_card_gb 16` | changes the metadata in place |

A piece is never smaller than the model's largest tensor, such as Flash-Next's
n-gram table ([the format](../../formats/ignis-file.md)).

`ignis-artifact-experts`, another command of the source tree, builds a
Qwen4-35B-A3B file whose routed experts are NVFP4, from the published NVFP4
checkpoint and the trellis file, which gives it everything else as it is. It
needs no GPU; the catalog's `qwen4-35b-a3b-nvfp4` is the file it builds
([its two files](#its-two-files)):

| Command | What it does |
|---|---|
| `python -I tools/qwen4-nvfp4-experts/fetch.py --dest src` | lists the checkpoint's files at its pinned revision, stops at any it does not expect, then downloads its shards and JSON files and checks each shard's SHA-256 |
| `convert --checkpoint src --base qwen4_35b_a3b.ignis --work work` | writes the experts as NVFP4 records, each layer checked against the checkpoint before it is done; a layer done already is kept |
| `pack --base qwen4_35b_a3b.ignis --work work --weights-id <id> --date 2026-12-08 --smallest-card 32 --out qwen4_35b_a3b_nvfp4.ignis` | writes the file, then checks it as `check` does; the trellis file's parts go in as they are, its DFlash2 drafter among them where it holds one, as the catalog's does; `--added-part dflash2` puts in it instead the drafter added beside a trellis file without one, `qwen4_35b_a3b.dflash2.ignis`, as it is, and refuses one that is not there, is another model's, or is a part the trellis file holds already |
| `check --base qwen4_35b_a3b.ignis --work work --file qwen4_35b_a3b_nvfp4.ignis` | reads both files whole: everything but the routed experts is the trellis file's, byte for byte, its drafter included where it holds one, every expert is the converted one, and a drafter added beside the trellis file is the one there |

## The families

| Family | What it is | Artifact | Where it runs |
|---|---|---|---|
| Qwen3.8-27B | Dense, 64 layers: 16 full-attention layers and 48 linear-attention (GDN) layers | 18.1 GiB | Entirely in VRAM |
| Qwen3.8-Flash-Next | 125B mixture of experts, 6B active per token, 48 layers, 512 routed experts per layer, 10 chosen per token | 68.2 GiB with its two companions | Trunk in VRAM; experts in a VRAM cache backed by host RAM |
| Qwen4-35B-A3B | Mixture of experts, 3B active per token, 40 layers, 256 routed experts per layer, 8 chosen per token | 25.7 GiB with trellis experts, 31.3 GiB with NVFP4 ones, one `.ignis` file with its MTP head, vision tower and DFlash2 drafter | Trunk and every expert in VRAM on a 32 GB card; the trellis file on a 24 GB card too, and on a 16 or 12 GB card with part of its experts in host RAM; measured on an RTX 3090, and below 24 GB on RTX 50 cards of 16 and 12 GB |
| Qwen-Image-2.1-Turbo | Image model: a Qwen3-VL text encoder, a 7B diffusion transformer and a VAE | 15.6 GiB | Reached by a switch; never loaded beside a text model |

The family is not the same thing as the model name. Several artifacts can
share one family: the abliterated 27B below is a second artifact of the 27B's
family, loaded by the same program, with the same drafter.

### Qwen3.8-27B

The 27B is the default. Its 16 attention layers keep a KV cache that grows
with the context; its 48 linear-attention layers keep a fixed-size recurrent
state per sequence instead (about 144 MiB). That is why a decode lane costs its
state rather than a whole context, and why the KV pool can be shared by lanes
([the KV cache](kv-cache-and-prompt-reuse.md)).

It serves a fixed eight decode lanes, takes image input when
`--vision-enabled` is set, and drafts with DFlash2, every profile's drafter,
or with its own MTP head when `--spec-backend mtp` names it, one or the other
for the life of a load
([the 27B's two drafters](speculative-decoding.md#the-27bs-two-drafters)).

Memory:

- **VRAM**: the weights, the lanes' state, workspaces and graphs, and then a
  KV pool that takes what is left ([the VRAM plan](vram-plan.md)). The vision
  tower and its embedding pool are there only under `--vision-residency device`.
- **Host RAM**: the token embedding (1.35 GB) is held in pinned host memory
  rather than VRAM, and the card reads one row per token over PCIe. This hands
  the 1.35 GB to the KV pool ([ADR 0062](../../adr/0062-the-token-embedding-lives-in-host-memory.md)).
  With vision on, under the default `host` residency, the vision tower
  (297 MB) and the embedding pool are there too, and each image's encode
  copies the tower to the card
  ([where they live](../configuration/vision.md#where-the-vision-tower-and-the-embedding-pool-live)).
  With the host retained slots and the KV-RAM arena, the `make` defaults on a
  32 GB card need about 18.6 GB of available RAM
  ([host RAM](../configuration/host-ram.md)).

### Qwen3.8-Flash-Next

Flash-Next is a mixture of experts: each layer holds 512 small MLPs and a
router picks ten per token. Only 6B parameters work on a given token, which is
why a 125B model decodes at about 100 tokens per second at one lane on a
32 GB card on a PCIe 3.0 host (README, measured on a 5090). The cost is that
the experts are far too large for VRAM at that size, so where they live decides
the machine it needs.

- **On a 32 GB card** (an RTX 5090) a VRAM **expert cache** holds the experts
  in use, in two parts: a **fixed part**, the calibration-hottest experts kept
  for the load's life with no copy in RAM, and an **LRU**, whose experts are
  replaced least-recently-used. Every expert outside the fixed part sits in
  the **expert pool** in pinned host RAM, about 38 GB of them. A token whose
  experts are not in the cache waits for them to be copied over PCIe, so
  decode on this card is bound by the link. The cache is what the KV pool
  leaves; below its 12 GiB floor, which is not measured, the start warns
  ([the KV pool](../configuration/vram-and-kv-pool.md#the-kv-pool)). The KV pool is reserved first
  (524,288 tokens shared by the lanes by default) and the cache takes the rest
  ([the VRAM plan](vram-plan.md)). Serving needs about 46-47 GB of available
  RAM; the `rtx5090` profile's 2 GiB fixed part (`--vram-pinned-expert-bytes`)
  gives back 2.1 GB of it, and `--vram-expert-lru-bytes` sizes the split by
  the LRU instead
  ([host RAM](../configuration/host-ram.md#host-ram-for-flash-next)).
- **On a card that holds every expert** (around 96 GB) the experts are read from
  the artifact straight into their VRAM slots and never again copied; no
  host expert pool exists and the load needs about 9 GB of available RAM
  ([ADR 0054](../../adr/0054-a-device-only-load-keeps-its-experts-only-in-vram.md)).
  Where each expert sits is fixed at load, so no layer of a
  round or a prompt chunk looks its experts up, and the cache counts no hits
  ([the Monitor](../playground/monitor.md)).
- **The n-gram table**: Flash-Next also has a hashed n-gram embedding table of
  28.8 GB. It is never put on the device: rows are read from NVMe through a
  RAM cache of hot rows (1 GiB by default), or the whole table is held in RAM
  when `--ngram-hot-bytes` covers it ([n-gram cache](../configuration/ngram-cache.md)).
- **Images**: Flash-Next takes image input when `--vision-enabled` is set,
  from a vision companion beside its artifact (482 MB, fetched with the
  model). Under the default `host` residency the tower and its embedding pool
  sit in host RAM and an image is encoded in the prefill scratch the text
  already reserves, so a vision load keeps the expert cache of a text-only one
  ([Flash-Next's vision](../configuration/vision.md#flash-next)).
- **Decisions**: from 0.12.2 it answers
  [`/v1/decide`](../api/decide.md#which-models-answer) as Qwen4-35B-A3B
  does, whose program it runs: the questions read from its logits and the
  ones drawn under a constraint, not a `point` or `box` read off the
  attention heads, nor a `locate`, which Qwen4-35B-A3B's calibration answers
  on its own files alone (0.12.1 answers `model_unsupported` to every
  decision).
- **Structured output**: from 0.12.2 it serves
  [structured output](../api/structured-output.md) (`response_format`,
  `text.format`) with its MTP head kept, as Qwen4-35B-A3B does; 0.12.1
  refuses it. It holds no tool's call: `strict: true` stays inert there
  ([Held tools](../api/structured-output.md#held-tools-strict-true)).

Because the two layouts differ so much, a few knobs exist for one family only.
A field only one family takes is refused at start when set for the other, and
dropped with a log line when a switch moves to the other family
([configuration](../configuration/index.md)).

### Qwen4-35B-A3B

ignis serves Qwen4-35B-A3B, as `qwen4-35b-a3b`, from its built-in
catalog: `ignis-server model download qwen4-35b-a3b` fetches it, and
`ignis-server --model-id qwen4-35b-a3b` loads it, fetching it first when it is
not under `--download-path` ([Get a model](../guides/models.md)).
`qwen4-35b-a3b` is the family's name: the catalog lists a model's files by
their expert format, one entry each, and the name answers with the file that
is the default of the card's class. There are two
([its two files](#its-two-files)): the trellis file,
`qwen4-35b-a3b-trellis-3bpw`, and the NVFP4 file,
`qwen4-35b-a3b-nvfp4`. On a Blackwell card of the 32 GB
class or larger the family's name answers with the NVFP4 file, so a start or a download
naming `qwen4-35b-a3b` fetches 34 GB, even with the trellis file already on
disk; so does `model download` on a machine with no card read. The server runs under the
id of the file it loaded, and each file loads by its own id wherever it did:
`--model-id qwen4-35b-a3b-trellis-3bpw` keeps the trellis file, found under
`--download-path` and never fetched again. A request naming
`qwen4-35b-a3b` is served by the loaded model when it is either file, with
no switch; from another model it switches to the card's default.
Each entry is
one `.ignis` file, its MTP head, vision tower and n-gram table inside it, for a
card of the 32 GB class or larger and of the Blackwell generation, such as the
RTX 5090; the trellis file is for a card of the 12 GB class or
larger of every generation, the RTX 3060 12 GB, the RTX 4080 and the RTX 3090
among them, and the family's name answers with it on every card that loads it
and not the NVFP4 file. It was measured on an RTX 3090, an RTX 5080, an RTX
5060 Ti and an RTX 5070; no RTX 30 or RTX 40 card of 12 or 16 GB has loaded it yet
([on each card class](#qwen4-35b-a3b-on-each-card-class)). On a card a file does not load
on, it is listed as unavailable, with the reason, and its download is refused
before a byte is fetched
([Where each model loads](../reference/models.md#where-each-model-loads)). Its
architecture is Flash-Next's at smaller sizes, so its experts fit whole in a
24 GB card's budget: they are then read straight into VRAM, and none has a copy
in host RAM. On a 16 or 12 GB card the ones the card cannot hold stay in host
RAM. The start's plan says how the card's memory is divided
([the VRAM plan](vram-plan.md)).

What it needs beside the card:

- **Disk**: 28 GB (25.7 GiB) for the trellis file, 34 GB (31.3 GiB) for the
  NVFP4 file, under `--download-path`.
- **Host RAM**: its n-gram table, 11.5 GB, held whole in RAM where the host has
  room for it, and in part where it has less, the rest read from the file on
  disk; images take 0.6 GB more, and on a 16 or 12 GB card its experts 12.1 GB
  more, pinned
  ([host RAM](../configuration/host-ram.md#host-ram-for-qwen4-35b-a3b)).

It answers text and images on `/v1/chat/completions` and `/v1/responses`,
with [its own reasoning efforts](reasoning.md#thinking-and-its-budget), and
calls [tools](../api/chat-completions.md) in its own format. Its images go
through its own vision tower, a part of its `.ignis` file
([Qwen4-35B-A3B's vision](../configuration/vision.md#qwen4-35b-a3b)). From
0.12.2 it answers [`/v1/decide`](../api/decide.md#which-models-answer) too:
the questions read from its logits and the ones drawn under a constraint, a
`point` read off its attention heads on a large enough image
([pointing from the heads](../api/decide.md#pointing-from-the-heads-on-qwen4-35b-a3b))
and a [`locate`](../api/decide.md#a-locate-on-qwen4-35b-a3b) over logs and,
on the trellis file, records, not a `box` read off the heads (0.12.1 answers `model_unsupported`
to every decision), and serves
[structured output](../api/structured-output.md) (`response_format`,
`text.format`) and [held tools](../api/structured-output.md#held-tools-strict-true)
(`strict: true`, `--model-tool-arguments held`), which 0.12.1 refuses. This is
refused, with an error that names the model:

| Request | Code |
|---|---|
| a video part | `video_unsupported` |

A conversation's next turn reads only what is new
([prompt reuse](kv-cache-and-prompt-reuse.md)). Speculative decoding uses the model's
[own MTP head](speculative-decoding.md#mtp-for-qwen4-35b-a3b), or, for its
[DFlash2 drafter](speculative-decoding.md#qwen4-35b-a3bs-two-drafters), the
drafter's own file beside the artifact, its `.ignis` file's `dflash2` part, or
`qwen4_35b_a3b.dflash2.ignis` beside a `.ignis` file without one.

Its trellis file reads a prompt with its experts' products on
8-bit integers, the form RTX 30, 40 and 50 cards run at full rate: each
trellis weight is taken to 8 bits as it is read, and each input to 8 bits per
128 values, so nothing more sits in VRAM; the tokens it writes use 16 bits. A
token is computed the same way wherever a prompt is cut into chunks, and a
greedy answer can differ from an earlier release's at a near-tie, where two
tokens are almost equally likely
([ADR 0007](../../adr/0007-correctness-is-self-checked-not-matched-against-a-reference-engine.md)).

Its settings are its own: a flag, an env var or a config section named
`qwen435ba3b` sets a field for it alone
([per model](../configuration/index.md)). The `rtx5090` profile sizes it: a context of 1,048,576 tokens, the most the model
was trained for, 8 decode lanes and [MTP](speculative-decoding.md#mtp-for-qwen4-35b-a3b).
`rtx-24gb` gives a 24 GB card the same values, which an RTX 3090
loaded with nothing adapted ([profiles](profiles.md#rtx-24gb)).
`rtx-16gb` gives a 16 GB card a context of 524,288 tokens, 4
decode lanes and its MTP head, at up to 7 drafts, a row budget
of 8 and costs of 0.2 as on every profile
([MTP](speculative-decoding.md#mtp-for-qwen4-35b-a3b)), so its
companion is needed there as under `rtx5090`, and `rtx-12gb` gives a 12 GB card
262,144 tokens on 4 lanes and the same head: each keeps its context whatever the
experts cost ([profiles](profiles.md#rtx-16gb),
[on each card class](#qwen4-35b-a3b-on-each-card-class)).
On any other card a start takes the built-in defaults: a context of 40,960 tokens
(`--model-max-context` raises it) and 3 decode lanes.
On a card that cannot hold every expert, the rest sit in host RAM and stream,
as Flash-Next's do: the profile's LRU bytes split its expert cache into an
LRU and a fixed part with no copy in RAM, none on a 12 or 16 GB card, whose
whole cache is the LRU, and a cache below its own floor, 3.5 GiB, starts with
a warning
([host RAM](../configuration/host-ram.md#host-ram-for-qwen4-35b-a3b)).
On a 24 or 32 GB card, which holds them all, no layer looks its experts up
while it serves, as on Flash-Next's 96 GB card.

#### Qwen4-35B-A3B on each card class

The trellis file loads on every card class from 12 GB. On a 16 or
12 GB card the profile keeps the context and the expert cache takes what the
VRAM plan leaves; the experts it does not hold stay in pinned host RAM and
cross to the card when a token needs them. Each class's values were tuned on
the RTX 5090 held to its whole memory (`--vram-budget-bytes`,
[finding](../../findings/2026-12-09-qwen4-35b-a3b-on-12-and-16-gb-budgets-on-the-rtx-5090.md)), then measured on a card of the class under
`--profile auto`: an RTX 5070, an RTX 5060 Ti, an RTX 5080 and an RTX 3090
([finding](../../findings/2026-12-09-qwen4-35b-a3bs-trellis-and-nvfp4-files-on-an-rtx-5070-and-an-rtx-5080.md)):

| Class, profile | Context | Lanes, drafter | Experts in VRAM | Experts in host RAM |
|---|---|---|---|---|
| 32 GB, `rtx5090` | 1,048,576 | 8, MTP | all, 12.1 GB | none |
| 24 GB, `rtx-24gb` | 1,048,576 | 8, MTP | all | none |
| 16 GB, `rtx-16gb` | 524,288 | 4, MTP | 6.9 GB on an RTX 5080, 7.3 GB on an RTX 5060 Ti, 57-60% of them | all 12.1 GB, pinned |
| 12 GB, `rtx-12gb` | 262,144 | 4, MTP | 5.2 GB on an RTX 5070, 43% of them | all 12.1 GB, pinned |

What each class gives on a card of its own, under its profile: one request
writing code (up to 1,024 tokens, thinking off), four short answers at once
(up to 512 tokens each), and the first token of a prompt, every sample cold:

| Card | Writing alone, tokens a second | Four at once, in all | First token, 8,192 / 65,536 tokens |
|---|--:|--:|--:|
| RTX 3090, 24 GB | 167 | 450 | not measured / 11.3 s |
| RTX 5080, 16 GB, PCIe 5.0 x16 | 311 | 405 | 1.0 s / 8.1 s |
| RTX 5060 Ti, 16 GB, PCIe 4.0 x8 | 161 | 188 | 2.2 s / 18.1 s |
| RTX 5070, 12 GB, PCIe 5.0 x8 | 205 | 246 | 1.5 s / 12.6 s |

The RTX 3090's row is of a later build than the others': answers of 900 tokens
about source files at a context of 131,072 tokens, where eight at once write
604 ([finding](../../findings/2026-12-17-qwen4-35b-a3bs-mtp-head-at-32-rows-by-default.md),
[finding](../../findings/2026-12-18-on-an-rtx-3090-a-qwen4-35b-a3b-verify-round-within-8-rows-is-faster-in-one-launch.md)),
and the prompt with every product on INT8, a 16K one's first token in 2.60 s
([finding](../../findings/2026-12-15-qwen4-35b-a3b-on-an-rtx-3090-with-every-int8-prompt-piece-rotated-and-the-dense-copies-made-by-each-call-the-first-token-47-percent-sooner-the-writing-held.md)).

The MTP head pays alone on both small classes: against no drafting, the RTX
5070 wrote 41% faster alone and 6% slower four at once, the RTX 5080 53%
faster and 8% slower, the RTX 5060 Ti 44% faster and 10% slower, the first
token within 2%, at the 2 drafts the profiles gave it then. They give it up to 7 drafts at a row budget of 8 and costs of 0.2, with the
head Qwen published at `c93e56b8`: on a rented RTX 5070 Ti held to the 16 GB
class's plan and an RTX 3060 12 GB, four requests at once write 2% and 7%
faster than no drafting where 2 drafts wrote 7% and 5% slower, and code alone
21% and 22% faster than 2 drafts
([finding](../../findings/2026-12-14-qwen4-35b-a3bs-updated-mtp-head-and-its-draft-length.md)).
`--qwen435ba3b-spec-backend off` turns it off. On the RTX 5090 held to 12 GiB, writing
alone fell by about 27 tokens a second for each GB of expert cache a desktop
on the card takes.

On a 16 GB card `--vram-context-priority` trades the context for experts in
VRAM; `rtx-16gb` gives 100, the context kept. Priority 100 keeps 524,288
tokens on either file, 50 keeps 131,072 on the trellis file and 65,536 on the
NVFP4 file, and 0 keeps 65,536 on either, on both cards measured:

| Priority | Trellis file: context kept | Trellis file on the RTX 5080: writing alone, four at once | On the RTX 5060 Ti | NVFP4 file by its path: context kept |
|---|--:|--:|--:|--:|
| 100 | 524,288 | 311, 405 | 161, 188 | 524,288 |
| 50 | 131,072 | 326, 435 | 174, 210 | 65,536 |
| 0 | 65,536 | 342, 478 | 190, 244 | 65,536 |

On a 12 GB card the priority does nothing: `rtx-12gb` sizes the KV pool,
beside which it is ignored, and every priority keeps 262,144 tokens.

On a 16 or 12 GB card the host RAM is the price: the expert pool pins all
12.1 GB of experts, each the LRU's copy source, on top of what a 24 GB card's
load holds. With its n-gram table whole (11.5 GB), the KV-RAM arena (2 GiB),
the host slots and the vision tower, the trellis file pinned 26.98 GB on the
RTX 5070, the RTX 5060 Ti and the RTX 5080 alike, as its plan said, beside the plan's 4 GiB
margin, so a host with 31.3 GB available holds it all; with less, the n-gram
table holds part of itself, and below about 19.8 GB, the rest of the plan with
no table row, the start is refused, naming the bytes short
([host RAM](../configuration/host-ram.md#host-ram-for-qwen4-35b-a3b)). The
NVFP4 file, loaded by its path on the two 16 GB cards, pinned 32.98 GB, its
experts 18.1 GB of it. A 24 GB card pins none of the experts: about 14.4 GB, the
n-gram table whole among it (planned on the RTX 5090 held to 24 GiB).

#### Its two files

Qwen4-35B-A3B has two files in the catalog, which differ only in
their routed experts. The NVFP4 file, `qwen4_35b_a3b_nvfp4.ignis`, holds them in
NVFP4, as the published NVFP4 checkpoint stores them, and runs them on a
Blackwell card's tensor cores; everything else in it is the trellis file's, byte for
byte: its MTP head, whose experts stay trellis, its vision tower, its n-gram
table and the [DFlash2 drafter](speculative-decoding.md#qwen4-35b-a3bs-two-drafters),
the `dflash2` part of both, so DFlash2 drafts with no other file.

| | Trellis file | NVFP4 file |
|---|---|---|
| Id | `qwen4-35b-a3b-trellis-3bpw` | `qwen4-35b-a3b-nvfp4` |
| Download | 28 GB (25.7 GiB) | 34 GB (31.3 GiB) |
| Experts | 3 bits per weight on average | 4-bit floating point, 18.1 GB |
| Where its experts run | In VRAM on a 32 GB card, and on a 24 GB card of every generation; on a 16 or 12 GB card of every generation, the rest stream from host RAM | On a Blackwell card: in VRAM where the card holds them, as on a 32 GB card at the context its profile adapts to; at a `--vram-context-priority` above 0, a context you name, past the context's last step or on a smaller card loaded by its path, the rest stream from host RAM |
| DFlash2 drafter | Inside it; 0.11.3's file holds none ([to get it](speculative-decoding.md#qwen4-35b-a3bs-two-drafters)) | Inside it |

A written token multiplies the NVFP4 experts with its activations in 16 bits;
a prompt's tokens, with them in 4 bits too, scaled by each layer's scale from
the checkpoint. Against the BF16 model, measured on the RTX 5090 with the
reference expert kernels, the written tokens' divergence is 0.85 times the
trellis file's, and the prompt's 1.13 times
([the finding](../../findings/2026-12-08-qwen4-35b-a3bs-nvfp4-experts-against-bf16-on-the-reference-kernels.md)):
better where the model writes, a little worse where it reads. Served on the
RTX 5090 against the trellis file, each on its
[default prompt products](../configuration/speed-options.md#the-default-set),
it gives a prompt's first token 22-24% sooner and writes within -4% and +3%
of it ([the served finding](../../findings/2026-12-10-qwen4-35b-a3b-prompt-products-at-8-bits-after-937.md);
15-18% sooner before those products,
[measured earlier](../../findings/2026-12-08-qwen4-35b-a3bs-nvfp4-file-served-on-the-rtx-5090-against-the-trellis-file.md)).

#### Which file `qwen4-35b-a3b` loads

The family's name answers with one file on each card: a start
naming `qwen4-35b-a3b` loads it, fetching it first when it is not under
`--download-path`, and `model download qwen4-35b-a3b` fetches it. On a card
Qwen4-35B-A3B loads on:

| Card | `qwen4-35b-a3b` loads | Host RAM | The other file |
|---|---|---|---|
| Blackwell, 32 GB or more: the RTX 5090, the RTX PRO 6000 | The NVFP4 file, 34 GB | None of its experts where the card holds them, as at the context the profile adapts to (at a `--vram-context-priority` above 0, a context you name or past the last step, the rest stream from it): its n-gram table, up to 11.5 GB, and 0.6 GB more with images | The trellis file, by its id: `--model-id qwen4-35b-a3b-trellis-3bpw`, or `model download qwen4-35b-a3b-trellis-3bpw`; 0.11.3's file under `--download-path` is loaded as it is, with no DFlash2 drafter, and `model download` refuses it, naming its size: move it aside to fetch the one that holds the drafter |
| A DGX Spark, whose memory the CPU shares | The trellis file, 28 GB: it reads fewer bytes a token, and that memory's bandwidth is what bounds writing there | None of its experts; about 14.4 GB of the same memory beside the GPU's, its n-gram table most of it | The NVFP4 file, by its id; not measured there |
| Blackwell, below 32 GB | The trellis file, 28 GB | 26.98 GB pinned on a 12 or 16 GB card, measured on an RTX 5070, an RTX 5060 Ti and an RTX 5080: all 12.1 GB of its experts, its n-gram table whole and the rest ([host RAM](../configuration/host-ram.md#host-ram-for-qwen4-35b-a3b)) | The NVFP4 file, by its path (`--model-artifact`): its id is refused below the 32 GB class, `409 model_above_card_class`, and `model download` refuses it there too; the file is in [its repository](https://huggingface.co/gpillon/Qwen4-35B-A3B-NVFP4-ignis) |
| RTX 30 or RTX 40 | The trellis file, 28 GB | The same 27.0 GB on a 12 or 16 GB card, as planned on the RTX 5090; on a 24 GB card none of its experts, about 14.4 GB ([host RAM](../configuration/host-ram.md#host-ram-for-qwen4-35b-a3b)) | None: NVFP4 experts run on a Blackwell card only, so the NVFP4 file is refused by its id with `409 model_above_gpu_generation`, and by its path at the load |

Below 32 GB the name answers with the trellis file because it writes faster
there: on an RTX 5080 and an RTX 5060 Ti, the 16 GB class's two ends, both at
524,288 tokens, the NVFP4 file wrote 23-27% slower alone and 31-32% slower four
at once, for a first token between 9% sooner and 3% later
([finding](../../findings/2026-12-09-qwen4-35b-a3bs-trellis-and-nvfp4-files-on-an-rtx-5070-and-an-rtx-5080.md)).

With no card read, `model download qwen4-35b-a3b` fetches the NVFP4 file, the
largest class's. `--model-id` with either id loads that file wherever its
entry loads, whatever the name answers with.

### The image model

Qwen-Image-2.1-Turbo is served on OpenAI's `/v1/images/generations` and
`/v1/images/edits` routes. It is a different kind of model: it produces pixels
rather than tokens, so lanes, KV and generation caps do not apply to it. It is
reached by a switch from a text model, and the VRAM its load leaves after the
weights sets a **condition budget**, the number of prompt and input-image
tokens an edit can hold; larger inputs are scaled down rather than refused.
Its weights are under the Qwen Research License, for non-commercial use
([images](../api/images.md),
[ADR 0050](../../adr/0050-ignis-serves-an-image-model.md)).

## The served id and the catalog

The **served id** is the name a client puts in `model` and `GET /v1/models`
reports. It tells artifacts of one family apart: `qwen3.8-27b` and
`qwen3.8-27b-abliterated` are the same family under two ids. It is the
operator's `--model-id`, or the family's default when none is named.

The **catalog** is the set of models the server knows how to fetch
([ADR 0047](../../adr/0047-a-catalog-the-operator-can-extend.md)). Eighteen entries
are built into the binary, each pinned file by file at a fixed revision of its
Hugging Face repository: fourteen text and image models, `qwen3.8-27b`,
`qwen3.8-27b-16g`, `qwen3.8-27b-12g`, `qwen3.8-27b-abliterated`,
`qwen3.8-27b-abliterated-16g`, `qwen3.8-27b-abliterated-12g`,
`swift-1.5-27b`, `swift-1.5-27b-16g`, `qwen3.8-flash-next`,
`ignis-image-2.1-turbo`, `qwen4-35b-a3b-trellis-3bpw` and
`qwen4-35b-a3b-nvfp4` (both answering to the family's name
`qwen4-35b-a3b`) and `qwen4-35b-a3b-abliterated-trellis-3bpw` and
`qwen4-35b-a3b-abliterated-nvfp4`, Qwen4-35B-A3B's
[uncensored files](../guides/uncensored.md#qwen4-35b-a3b), both answering to
`qwen4-35b-a3b-abliterated`, plus three speech
models and a diarizer. Each of the
fourteen states the smallest **card class** it loads on: 32 GB for all but the
three `-16g` entries, which load on 16 GB and answer to `qwen3.8-27b`, to
`qwen3.8-27b-abliterated` and to `swift-1.5-27b` on a 16 or 24 GB card, the
two `-12g` entries, which load on 12 GB and answer to `qwen3.8-27b` and to
`qwen3.8-27b-abliterated` on a 12 GB card, and `qwen4-35b-a3b-trellis-3bpw` and `qwen4-35b-a3b-abliterated-trellis-3bpw`,
which load on 12 GB
([ADR 0064](../../adr/0064-a-catalog-entry-states-its-card-class.md),
[ADR 0098](../../adr/0098-the-12-gb-card-class-serves-the-27b-from-a-recipe-of-our-own-under-a-byte-ceiling-on-one-lane-drafting-with-mtp.md))
([the catalog](../guides/models.md#the-catalog)). All but the trellis
entries (`-16g`, `-12g` and Qwen4-35B-A3B's) also state the oldest **GPU generation** they load on, Blackwell: on an
RTX 30 or RTX 40 card the trellis entries serve the ids they answer to, and the
rest are refused
([ADR 0079](../../adr/0079-a-catalog-entry-states-the-oldest-gpu-generation-it-loads-on.md),
[Where each model loads](../reference/models.md#where-each-model-loads)).
An operator can add entries
with a catalog file of the same format, but cannot re-pin a built-in id; a
variant of a built-in model is a new id
([operator catalog](../guides/operator-catalog.md)). The abliterated variant
and Swift 1.5 are **fine-tunes** of the 27B: another party's post-training of
its checkpoint, the same family under their own ids and licenses
([fine-tunes](../guides/fine-tunes.md)).

A request may name any **servable** model: the loaded one, plus every model
whose artifact is on disk. Naming one other than the loaded model switches the
server to it ([model switching](switching-and-idle-unload.md)). A switch never
starts a download; fetching is a separate step (`ignis-server model download`,
or **Download** on the Playground's [Server view](../playground/server.md#downloading-a-model)).

## The abliterated variant

`qwen3.8-27b-abliterated` is the 27B with a published abliteration applied. It
is the same container: 1,255 of its 1,325 objects are byte-identical to the
default artifact, and only the 70 matrices the abliteration changed are
re-encoded. Memory use is therefore the same as the default 27B. On a 16 GB
card it is served by `qwen3.8-27b-abliterated-16g`, the 16 GB artifact with the
same 70 matrices re-quantized, and on a 12 GB card, by
`qwen3.8-27b-abliterated-12g`, the 12 GB artifact with them re-quantized the
same way. It does not
refuse requests, so guardrails belong in the layer that executes tools. The
DFlash2 drafter loads unchanged; it was fitted to the default weights, and
because the target verifies every draft, a mismatch can only lower the
acceptance rate. The same holds of the MTP head, which every 27B artifact
carries as the base checkpoint has it, the abliterated and Swift ones
included ([the uncensored variant](../guides/uncensored.md)).

## What differs, side by side

| | Qwen3.8-27B | Flash-Next on a 32 GB card | Flash-Next on 96 GB |
|---|---|---|---|
| Weights in VRAM | All but the token embedding; the vision tower only under `device` | Trunk, plus an expert cache; the vision tower only under `device` | Trunk and every expert; the vision tower only under `device` |
| Weights in host RAM | Token embedding (1.35 GB); the vision tower (297 MB) under `host` | Experts outside the cache's fixed part (~38 GB, 2.1 GB less under `rtx5090`), n-gram rows; the vision tower (483 MB) under `host` | No expert pool; the vision tower under `host` |
| The KV pool is | What VRAM leaves | Reserved first, 524,288 tokens | What VRAM leaves |
| Decode is bound by | Streaming the weights | Copying experts over PCIe | Few PCIe copies |
| Available RAM to start | ~18.6 GB under `make` defaults on a 32 GB card | ~46-47 GB | ~9 GB |
| Decode lanes | 1 to 8 (default 8) | 1 to 8 (default 3) | 1 to 8 |

The image model has none of these rows: lanes, token decode and generation caps
are text-model terms and do not apply to it.
