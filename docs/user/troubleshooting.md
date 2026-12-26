---
title: "Troubleshooting"
description: "Symptoms and error messages, grouped by when they appear, with the cause and the fix for each."
sidebar:
  order: 1
---

Each entry starts with what you see: the message as the server prints it, or the
behaviour. Messages are quoted from the server; a figure in one, such as a byte
count, differs from run to run. Error bodies on `/v1` are OpenAI's
`{"error": {message, type, code}}`; the `code` is what a client should match
([The API](api/index.md)).

## Starting

### `this build's kernels run on compute capability 12.0 (RTX 50, RTX PRO), built for 120a; the card is … (8.9), which they were not built for`

The card is not one the build's kernels were compiled for. The full message
names the card as NVML does and its compute capability, here an RTX 40 card at
8.9, and ends with a link to the guide's
[What it runs on](start/index.md#what-it-runs-on). A build from a checkout by
default is compiled for `120a` only: compute capability 12.0, the RTX 50 and
RTX PRO 6000 Blackwell cards. A release is compiled for `86;120a`, which adds
the RTX 30 and RTX 40 cards, so it refuses a card older than those, such as an
RTX 20. The server checks the card before anything else, whatever `--profile`
says, because a load could only
fail at its first kernel with CUDA's own "no kernel image is available for
execution on the device". `model download`, `model list` and the `config`
commands load nothing and still run on such a card.

On an RTX 30 or RTX 40 card, use the latest release, or build for it
([Other card architectures](contributing/building.md#other-card-architectures)):
the RTX 3090 and 3090 Ti are supported, and the RTX 4090 and the 16 GB RTX 40
cards are verified for correctness: the release's sm_86 gate passed on an Ada
Lovelace card (sm_89)
([the finding](../findings/2026-11-08-sm86-gate-on-the-release-range.md)).
A report of how ignis runs on such a card, or of a start it refuses, goes on
[issue #643](https://github.com/gpillon/ignis/issues/643). On a machine with more
than one card, ignis uses CUDA device 0; when that is the other card,
`CUDA_VISIBLE_DEVICES` names the supported one.

### `… needs kernels this build compiles for 120a alone, which run on compute capability 12.0 (RTX 50, RTX PRO); the card is … (8.6)`

Only a build for older cards than Blackwell says it
([Other card architectures](contributing/building.md#other-card-architectures)),
on such a card. The model or the route named first has kernels for Blackwell
alone: the 27B's NVFP4 artifact (its W4A4 prefill GEMMs), the image model, or
Flash-Next's staged expert decode (`IGNIS_FN_MOE_STAGED=1`). The load is
refused before it starts, under the event `ignis.model.route_unsupported`; a
switch to it is refused the same way and the loaded model keeps serving. Load
the 27B from its trellis artifact (`--model-id qwen3.8-27b-16g`, or
`qwen3.8-27b-12g` on a 12 GB card), and unset `IGNIS_FN_MOE_STAGED`.

On the same card `--model-exception-weights fp8` is refused naming that
spelling, whatever its source (a flag, the environment, a config file or a
`PATCH`). Unset, the 27B's prompt attention there runs the
integer band (INT8 scores, `--model-prefill-attention int8`, also what a named
`8bit` or `fp8` means on such a card) and its trellis prefill the dense one
(`--model-prefill-linear int8`), and its exception tensors stay BF16;
`--model-prefill-attention fp16` and `--model-prefill-linear fp16` name the
FP16 band and the fused prefill instead. The gated delta net prefill runs
ignis's own kernels there, as on every card, with no option. An
RTX 50 or RTX PRO card keeps the FP8 band and the fused prefill unless `int8`
is named.

### `FP8 prefill dense activations run on the W8A8 GEMM, which this card has no image of (compute capability 12.0 alone); prefill_dense_activations 0 keeps BF16`

Qwen4-35B-A3B was started with `--model-prefill-dense-activations fp8` and
`--model-prefill-dense-format fp8` on a
card other than an RTX 50 or RTX PRO card (compute capability 12.0), whose FP8
tensor cores the option's GEMM runs on. The load is refused before it serves.
Unset the format: the load then starts on such a card, and the prompt runs
INT8 by INT8 instead, the card's full-rate form (the trellis
file's default there, with neither field named).
`--model-prefill-dense-activations bf16` keeps BF16 activations.
On the 27B and Flash-Next a named value is refused before the load instead,
naming the option and the model, whatever the card: the option is
Qwen4-35B-A3B's alone.

### `prefill_hc_activations fp8 runs on the block-scaled FP8 MMA, which this card has no image of (compute capability 12.0 alone, and not under IGNIS_SM120A_ROUTES=0); ...`

Qwen4-35B-A3B was started with
`--model-prefill-hc-activations fp8` on a card other than an RTX 50 or RTX PRO
card (compute capability 12.0), or on one under `IGNIS_SM120A_ROUTES=0`,
whose FP8 tensor cores the hyper-connection mixes' 8-bit products run on. The
load is refused before it serves. Unset the option or name `auto`, which on
an RTX 30 or RTX 40 card multiplies INT8 by INT8, or name `bf16`. The same
refusal starting
`IGNIS_PREFILL_HC_ACTIVATIONS=fp8` names the measurement switch instead
([the switch](contributing/testing.md)). On the 27B and Flash-Next a named
value is refused before the load, naming the option and the model.

### `` `--model-prefill-linear int8` names the dense prefill, which decodes the trellis body's matrices, and this artifact's body is NVFP4 ``

The dense prefill was named for the 27B's NVFP4 artifact, whose body has no
trellis matrices to decode. Only an RTX 50 or RTX PRO card gets this far (an
RTX 30 or RTX 40 card refuses the NVFP4 artifact first), and only for a named
`int8`: unset, that card runs the fused prefill. The message names the option
as it was given, `IGNIS_MODEL_PREFILL_LINEAR` or a config file's key included,
and the load is refused before it starts, under the event
`ignis.model.route_unsupported`. Name `fp16` or unset the option, or load the
trellis artifact (`--model-id qwen3.8-27b-16g`, or `qwen3.8-27b-12g`
on a 12 GB card).

### A start under `--profile auto` is refused, naming `--profile`

The card's total memory is not one the built-in profiles serve (under 20 GiB,
which is two classes, under 14 and from 14 up to 20; from 20 up to
28, 28 to 40, 88 to 104, and 112 to 144 where the CPU shares the memory), or it could not be read. Name the profile that fits the
card, or `none` for the hardcoded defaults
([Profiles and defaults](concepts/profiles.md)).

### `no NVIDIA driver (libcuda.so.1) on this machine`

On Windows the library is `nvcuda.dll`. The full message continues: "a GPU load
needs the host's NVIDIA driver (in a container, the NVIDIA container runtime
provides it on a GPU node)".

The CUDA build links none of the driver's libraries and reaches them only when
a model loads, so the server and `model download` start without a driver and a
GPU load is refused. Install the driver on the host. In a container, pass the
GPU in (`--device nvidia.com/gpu=all` for podman, `--gpus all` for docker) and
check the host has the NVIDIA container runtime
([Install](start/install.md#the-container-image)).

On a machine that has no GPU on purpose (a Kubernetes CPU node), the same image
can still fetch models: `ignis-server model download <id>`
([Get a model](guides/models.md#fetching-one-ignis-server-model-download)).

### `the NVIDIA driver on this machine supports CUDA X but this build's CUDA runtime is Y: update the NVIDIA driver to one that supports CUDA Z or newer`

The driver's CUDA major version is lower than the build's runtime. A lower
minor version is fine; a lower major is refused. Update the NVIDIA driver on
the host.

### The server starts but the text is placeholder and every reply ends with `finish_reason: "length"`

That is the CPU mock. The server runs it when it was built without
`--features cuda`, when `--download-enabled false` is set with no artifact, or
in the container smoke test that passes `--download-enabled false` ([Install](start/install.md#the-container-image)).
The release archives and container images of v0.9.0 and v0.9.1 were built
without `cuda` by mistake, so they serve the mock whatever the model: use
v0.9.2 or later ([#408](https://github.com/gpillon/ignis/issues/408)).
The mock has no EOS token, so every completion ends `length`. Start a GPU build
with a model: [Quick start](start/quick-start.md).

### `VRAM budget: free memory is unreadable`

The server reads the card's free memory before it creates the CUDA context and
refuses to start when that fails. Check that `nvidia-smi` runs and shows the
card on this machine. On a DGX Spark, whose memory NVML has no figure for, the
server reads the system's from `/proc/meminfo` instead
([DGX Spark](guides/dgx-spark.md)).

### `the VRAM budget of … bytes (--vram-budget-bytes) is more than the … bytes free at start`

You named a `--vram-budget-bytes` larger than the memory free on the card.
Another program holding VRAM is the usual cause: check what is using the card
(`nvidia-smi`; in a checkout, `make gpu-status`). Lower the budget, free the
card, or pass `--vram-allow-oversubscription` to start anyway; on Windows that
pages ([VRAM budget](configuration/vram-and-kv-pool.md)).

Without `--vram-budget-bytes` the budget is the free memory at start minus
`--vram-headroom-bytes` (`1536M`), so a busy card gives a smaller budget
instead of this refusal, and the next message may follow.

### `the KV pool of … (--vram-kv-pool-bytes) holds … pages of 64 tokens … fewer than the … it must hold`

The VRAM plan cannot hold one full context. The message ends with the knobs
that fix it: "name a larger --vram-kv-pool-bytes, or a smaller
--model-max-context, --reuse-retained-device or --reuse-retained-host". On the
27B's MTP load the floor also holds a page a lane and a page a retained slot
for the head's holders, which the message names. The
plan is printed as `ignis.runtime.vram_plan` (`ignis.runtime.flash_next_plan`
on Flash-Next) ([VRAM budget and the KV pool](configuration/vram-and-kv-pool.md#the-kv-pool),
[ADR 0030](../adr/0030-device-memory-reserved-at-load.md)). On a card that
another program shares, closing that program is the other fix.

### `` `--model-prefill-chunk-solo …` is narrower than `--model-prefill-chunk …` ``

`--model-prefill-chunk-solo` is the chunk while no lane decodes, so it is at
least the one while a lane does. The start is refused when you named both and
the solo width is the narrower; the message names both spellings. Name a wider
solo width, or leave it `auto`
([the solo width](configuration/context-and-speculation.md#the-solo-width)).
Below a chunk a profile gave, it is not refused: it is that chunk, and the load
line says so (`prefill_chunk_solo 4096 -> 8192 (= prefill_chunk)`).

### `` `--model-prefill-chunk-solo …` exceeds `--model-max-context …` ``

A chunk is never wider than one sequence, so a solo width past the context is
refused. Name one at most `--model-max-context`, or leave it `auto`, which
never tries a width past the context
([the solo width](configuration/context-and-speculation.md#the-solo-width)).

### An expert model warns, or refuses the start, because the expert cache is below its floor

An expert cache below its model's floor starts the model with an
`ignis.runtime.expert_cache_below_floor` warning: writing slows roughly in
proportion to the bytes the cache lacks. The floor is 3.5 GiB on
Qwen4-35B-A3B, about half its speed with every expert on the card, and
12 GiB on Flash-Next, which is not measured. On a 12 GB card a desktop's
VRAM can put Qwen4-35B-A3B there. With
`--vram-allow-expert-cache-below-floor false` the start is refused instead.
The refusal names the bytes missing and the knobs that lift the cache, which
the warning names too, all but the context priority: a smaller
`--vram-kv-pool-bytes`, `--model-prefill-chunk` or `--vram-headroom-bytes`,
fewer `--reuse-retained-device`, the drafter off (`--spec-backend off`), or a
lower `--vram-context-priority`, which lets a context you did not set pay part
of the shortfall ([context or experts](concepts/vram-plan.md#context-or-experts)).
A lower `--vram-expert-cache-floor-bytes` moves the floor. A cache too small
for one decode step's experts is refused whatever the setting says
([VRAM budget](configuration/vram-and-kv-pool.md#the-kv-pool)).
Qwen4-35B-A3B's NVFP4 file has the family's floor, the trellis
file's, in the same bytes of cache
([the VRAM plan](concepts/vram-plan.md)).

### A named solo width is refused because the expert cache does not hold its loan

From 0.12.2, a Qwen4-35B-A3B start at a `--model-prefill-chunk-solo` wider
than the prefill chunk, with part of the experts in RAM, is refused with
`the expert cache does not hold the solo read's …-byte loan beside its
…-byte fixed part, each class keeping its widest decode step's selection
with the loan out and the whole step with it lent`. The scratch that width
adds is lent from the expert cache's LRU, never its fixed part
([the solo read's loan](configuration/vram-and-kv-pool.md#the-solo-reads-loan)),
and a small `--vram-expert-lru-bytes`, or a cache left little memory, keeps
too few LRU slots beside the fixed experts for it. 0.12.1 started such a load
with fewer fixed experts, for writing too. Name a narrower solo width, or
leave it `auto`, which takes the widest one whose loan the cache holds; or
give the LRU more bytes, or the cache more memory with the knobs of the
entry above ([ADR 0113](../adr/0113-a-solo-read-borrows-the-scratch-its-width-adds-from-the-expert-caches-lru-and-gives-it-back.md)).

### `the routed experts are in the expert format nvfp4, whose kernels run on a card of the Blackwell generation (…) only: … is of the … generation`

A Qwen4-35B-A3B file whose routed experts are NVFP4,
`qwen4-35b-a3b-nvfp4`, runs them on kernels built for Blackwell cards (RTX 50,
RTX PRO) alone. On an RTX 30 or RTX 40 card the start is refused before
anything loads, naming the card and its generation. The catalog lists the
entry as unavailable there, and its download is refused. Its trellis file,
`qwen4-35b-a3b-trellis-3bpw`, loads on such a card of 12 GB or more, and
`qwen4-35b-a3b` answers with it there
([Qwen4-35B-A3B](concepts/models-and-artifacts.md#its-two-files)).

### `required artifact object is missing: layers.0.mlp.experts.….input_scale…` on an NVFP4 file

A file whose routed experts are NVFP4 holds each layer's
activation scales from the checkpoint, which a prompt's tokens are multiplied
by, and a start of one without them is refused naming the first it lacks. The
converter writes them: build the file again with `ignis-artifact-experts`,
`convert` then `pack`
([a `.ignis` model](concepts/models-and-artifacts.md#a-ignis-model)), or
download the catalog's file, `ignis-server model download qwen4-35b-a3b-nvfp4`.

### `the metrics listener's default address could not be bound`

This is the WARN `ignis.server.metrics_unavailable`: another server on the host
holds `127.0.0.1:9464`. The server runs without the metrics listener, and
`/ui/metrics` still answers. Name another address with `--server-metrics-bind`,
or turn metrics off with `--server-metrics false`. An address you named that
cannot be bound refuses the start instead
([Access](configuration/access.md)).

### `make run` or `make start` refuses a stale binary

`run` and `start` only launch the last build. The refusal names the files that
changed; `make build` is the fix ([Working with make](contributing/make.md)).
Before GPU work, `make gpu-status` shows who holds the card, and a CUDA `run`
or `start` runs a GPU guard that refuses when it is held (`GPU_CHECK=0` skips
it). A GPU lock another run holds refuses the start too, naming
that run's pid, worktree and command, and `GPU_CHECK=0` does not skip it: wait
for that run, or ask whoever started it.

## Loading a model

### The first start downloads for a long time, or asks `[y/N]`

With no `--model-artifact`, a GPU build looks for the model under
`--download-path` (default `./models`) and fetches the whole entry when it is
not there: 18.1 GiB for the default 27B, 68.2 GiB for Flash-Next. On a terminal
it asks first; in a container, a daemon or CI nobody can answer, so it
downloads. Every file is checked against its pinned size and SHA-256, an
interrupted download resumes from its `.part`, and a failed fetch refuses the
start. Downloading ahead with `model download` (no GPU needed), pointing
`--download-path` at a directory you keep, and mirrors for air-gapped machines
are in [Get a model](guides/models.md#letting-the-server-fetch-it) and
[Air-gapped machines](guides/air-gapped.md).

### The model is downloaded again on every container start

With no `IGNIS_MODEL_ARTIFACT` the image fetches into its own working
directory (`/home/ignis/models`) and loses it with the container. Mount a
directory and pass `--download-path /models`
([Install](start/install.md#the-container-image)).

### The load fails reading the model directory

The server runs as `ignis` (uid 10001). A model directory, or a Hugging Face
cache, that root wrote with `0700` directories is not readable by it. Make
what you mount readable by uid 10001
([Install](start/install.md#the-container-image)).

### A file at its name is refused and left alone

A download keeps a file at its name with its pinned size and refuses one with
another size without touching it. Delete or move the wrong file and run
`ignis-server model download <id>` again. A `--model-artifact` path that is
missing, or an artifact that does not verify against its provenance sidecar
(`.graft.json` or `.conversion.json`), refuses the start
([Get a model](guides/models.md)).

### `no sidecar next to … (looked for … and …)`

The `--model-artifact` file is there but its provenance sidecar,
`<artifact>.graft.json` or `<artifact>.conversion.json`, is not beside it, so
the start is refused before the file is read. When the file is a
catalog entry's artifact placed by hand, the refusal goes on to name the
command that fetches the sidecar:

```
…; the catalog lists it: `ignis-server model download <id> --download-path <dir>` fetches the sidecar beside it and keeps the artifact
```

Run that command as it is written: `<dir>` is the artifact's own folder. The
artifact, already there at its published size, is kept without being fetched
again, and the sidecar alone is downloaded and checked against the catalog's
pins. For an entry of an [operator catalog](guides/operator-catalog.md) the
command names that catalog with `--download-catalog`. An artifact no catalog
lists needs its sidecar from wherever the artifact came from.

### A `.ignis` model's piece is missing, incomplete or another model's

A [`.ignis` model](concepts/models-and-artifacts.md#a-ignis-model)
in several files starts only when those it needs are in one folder under their
own names, at their own sizes. The refusal names the file: copy or download it
again. One that names the `mtp` or the `vision` part also goes away with that
part off (`--spec-backend off`, `--vision-enabled false`). A refusal that names a
feature this ignis does not have, or a newer version of the format, means the
file needs a newer ignis. A file of
[added parts](concepts/models-and-artifacts.md#a-ignis-model), such as
`qwen4_35b_a3b.dflash2.ignis`, is not a model: a start given it in place of the
model's file is refused, naming it; point `--model-artifact` at the model's
file beside it. If a model starts and answers wrongly,
`ignis-artifact-file check <file>` reads every byte and names the damaged part.

### `--qwen435ba3b-spec-backend dflash2` on Qwen4-35B-A3B: name its window

Qwen4-35B-A3B's DFlash2 drafter takes no window but one named for it,
and the window a profile gives the model's MTP head (2 under `rtx5090` and
`rtx-16gb`) is the
head's. Add `--qwen435ba3b-spec-draft-tokens N`, N from 1 to 7 (7 drafts the
most a round), or `--spec-draft-tokens N` for every model. A switch from the
27B drops a DFlash2 named with no window or with the 27B's past 7, and a live
change that names it so is refused naming the same flags. A start or a switch
whose drafter file is missing, incomplete or another model's is refused before
anything loads, as `ignis.model.dflash2_drafter_refused`, naming the file: put
`qwen4_35b_a3b_dflash2_nvfp4-v2.ninfer` beside the artifact, use a `.ignis`
file that holds the `dflash2` part, as both of the catalog's files do,
put `qwen4_35b_a3b.dflash2.ignis` beside a `.ignis` file without one,
or draft with the head. 0.11.3's trellis file holds none: move it aside, and
`ignis-server model download qwen4-35b-a3b-trellis-3bpw` fetches the one that
does, about 27.6 GB
([Qwen4-35B-A3B's two drafters](concepts/speculative-decoding.md#qwen4-35b-a3bs-two-drafters)).

### `… is already being downloaded into …, by … (process …)`

Another fetch of the same entry into the same folder holds its lock, and the
message names it with its process id: `a server`, downloading it from its
Server view or at its start (or removing it), or `ignis-server model download`.
`model download` then fails that entry and exits 1, and a start that would
fetch it is refused; nothing was fetched or written. Wait for the other fetch
to end, or stop that process, and run again: a partial download resumes from
its `.part`. A killed or crashed fetch leaves no lock behind, and the
`<artifact>.lock` file it names stays for the next fetch
([one writer per entry](guides/models.md#one-writer-per-entry)).

### The Server view's Download is refused, or fails

**Download** (`POST /v1/models/download`) answers with the server's reason,
shown above the Models tab's list
([Downloading from the Server view](guides/models.md#downloading-from-the-server-view-post-v1modelsdownload)):

- `403 download_disabled`: `--download-enabled false` or
  `--download-from-ui false`, named in the message; the row then offers the
  `model download` command to copy. Turn the field on and restart the server,
  or run the command on the server's machine.
- `409 download_in_progress`: one download runs at a time; its row shows its
  progress. Download the next one once it ends.
- `409 download_locked`: `ignis-server model download`, or another server on
  the same `--download-path`, is fetching the entry. Download it once that
  ends, or let the command land it.
- `409 model_already_downloaded`: the entry is on disk; **Load** switches to it.
- `409 model_above_card_class`, `409 model_above_gpu_generation`: the card
  cannot load the entry, by its class or by its GPU generation (**Not for
  this card**).
- `500 download_failed`: the download could not begin, the message says why:
  most often the entry's `<artifact>.lock` cannot be opened, because the
  server cannot create or write to `--download-path`. Give the server's user
  write access to that folder, or point `--download-path` at one it can write.
- `507 download_no_room`: the models folder has no room for the entry; the
  reason shows under its row instead of above the list
  ([`not enough room for … under …`](#not-enough-room-for--under-)).

A download that began and failed keeps its reason under its row,
`Download failed: …`, until its next download or a restart, or until the entry
is complete on disk another way (`ignis-server model download`). `GET …: 401
Unauthorized: the endpoint wants a token and none was sent`, or `403 Forbidden:
the endpoint refused the token sent`, is a gated or private repository: set
`IGNIS_DOWNLOAD_TOKEN` (`download.token`), or `HF_TOKEN` for huggingface.co,
where the server starts, restart it, and press **Download** again; the page
never takes a token. Any other reason is the transfer's, as `model download`
prints it, and the row's **Resume** (its **Download**, when nothing landed)
continues from what is on disk.

### The Server view's Remove is refused

**Remove** (`POST /v1/models/remove`) answers with the server's reason, shown above
the Models tab's list
([Removing a model](guides/models.md#removing-a-model-post-v1modelsremove)):

- `409 model_in_use`: the entry is the model loaded (also unloaded while idle,
  or served from its files under another id), the one a load is loading, the
  speech model or the diarizer loaded beside it, or the one the
  server is downloading. Load another model first, **Cancel** its download, or wait for
  the speech worker to unload it (`--speech-idle-unload` seconds after its last
  transcription).
- `409 download_locked`: `ignis-server model download`, or another server on
  the same `--download-path`, is fetching the entry. Remove it once that ends.
- `409 model_not_downloaded`: nothing of it is under `--download-path`; a row
  that still reads `On disk` is a known model's path, which is never removed.
- `403 removal_disabled`: `--download-from-ui false`; delete the files on the
  server's machine, or turn the field on and restart the server.
- `500 removal_failed`: a file could not be deleted, named in the message with
  what was deleted before it: on Windows, a process holding it open. Close it
  and press **Remove** again.

After a removal the line above the list names any file kept because another entry also lists
it: that entry is on disk or being downloaded, and the entry removed reads
partly downloaded until the other one goes too.

### `not enough room for … under …`

A download, from the Server view, `ignis-server model download` or the start's
own fetch, checks before it writes a byte that the volume holding
`--download-path` has room for the entry's bytes still missing plus
`--download-free-margin` (`1G` by default), and is refused when it has not:
`<n> bytes needed (<missing> still missing plus download.free_margin <margin>),
<free> bytes free`. Nothing was written. Free that much space on the volume, or
point `--download-path` at a larger one, or lower `--download-free-margin` and
restart the server (it is read at start), then download again: what is already
on disk counts, so a partial entry needs only the rest
([Room on the disk](guides/models.md#room-on-the-disk---download-free-margin)).

### `not enough RAM: the load holds … and keeps 4 GiB free for the system, so it needs … available`

The host plan refused the load, before anything was pinned. Flash-Next needs
about 46-47 GB of available RAM; the 27B about 18.6 GB under the `make` defaults
on a 32 GB card.
In a Linux container on cgroup v2, "available" is capped by the container's
memory limit, so give the container more. The message names the plan line to
shrink and the flag that shrinks it, and the same refusal in exact bytes is the
event `ignis.runtime.flash_next_host_plan_refused` (the 27B's is
`ignis.runtime.qwen27b_host_plan_refused`; after a switch,
`GET /v1/models` carries `last_switch.host_plan`). Close other applications,
or lower the retained slots, the KV-RAM arena, `--ngram-hot-bytes` or the
margin; each costs something
([Host RAM for Flash-Next](configuration/host-ram.md#host-ram-for-flash-next),
[for the 27B](configuration/host-ram.md#host-ram-for-the-27b)).

When it names `crossing_line: load_staging`, no flag shrinks those layer
buffers: close other applications. When it names `crossing_line:
vision_tower` or `vision_pool`, a vision tower or its embedding pool (the
27B's, or Flash-Next's companion's) does not fit in pinned RAM under
`--vision-residency host`, and when Flash-Next's experts no longer fit beside
them its message says so: start with
`--vision-residency device` to keep both in VRAM, or without vision
([Where the vision tower and the embedding pool live](configuration/vision.md#where-the-vision-tower-and-the-embedding-pool-live)).

### WARN `ignis.runtime.cuda_context_fallback`

"the CUDA context could not be measured (…): the VRAM plan charges it 452595712
bytes, the RTX 5090's figure under Windows". The first load
measures the CUDA context it creates, from the card's free memory read just
before and after, and the plan charges that figure. When a reading fails, or
the free memory did not fall because another program freed memory at that
moment, the plan charges the fixed figure instead and the load goes on; the
plan event says `cuda_context_source: fallback`. Where this card's context is
larger than the fixed figure the plan charges too little by the difference,
which comes out of the headroom. Restart the server while the card is quiet
to measure it again ([Every byte planned](why-ignis/every-byte-planned.md#how-it-works)).

### WARN `ignis.runtime.verify_graph_capture_incomplete`

"verify graph capture: these widths of the round shape run this graph's part of
their verify rounds eagerly", with the shape's draft `window`, the `graph`
(`verify`, or `drafter_append`: DFlash2's append after the round), its `widths`
and the capture's `error`. A 27B load captures each round shape's
verify graphs, and a DFlash2 load the drafter's append after them, at every
lane count it serves (a DFlash2 load past 7 draft tokens has two shapes,
[past seven drafts](concepts/speculative-decoding.md#past-seven-drafts-two-round-shapes)).
A width whose graph could not be captured still serves: that part of its
rounds runs eagerly, the same tokens without the graph's speed. The load goes
on. Usually the card was short of memory for the graph at load; restart the
server with the card quiet, or with more `--vram-headroom-bytes`.

### WARN `ignis.runtime.prefill_graphs_off`

"a prompt chunk's graph failed and the chunk ran eagerly; the load's later
chunks run eagerly too", with the `reason`. A Flash-Next or
Qwen4-35B-A3B load runs a prompt chunk as one captured graph where it keeps a
graph of the chunk's shape and where a DFlash2 drafter's window
keeps none of its rows, inside its
[VRAM plan](concepts/vram-plan.md#what-the-plan-counts) (`prefill_graphs`). A
chunk whose graph could not be captured, updated or launched still
prefills: it runs eagerly, the same tokens without the graph's speed, and so
does every later chunk of the load, which goes on. The `reason` names what
failed; when it is the card's memory, restart the server with the card quiet,
or with more `--vram-headroom-bytes`. The metrics count it
(`ignis_prefill_graph_failures_total`), and `ignis_prefill_chunks_total`
says how the load's chunks ran, graphed or eager
([Metrics](reference/metrics.md)).

### WARN `ignis.runtime.mixed_graph_capture_incomplete`

"mixed graph capture: the grant stops short of these mixes, at the last mix
the load holds", with the `mixes` (each `w+n`, `w` extended lanes beside `n`
base lanes) and the capture's `error`. A DFlash2 load of the 27B at
15 draft tokens that asks for mixed rounds (rounds whose lanes take both
[round shapes](concepts/speculative-decoding.md#past-seven-drafts-two-round-shapes))
captures the graphs of every mix its lanes hold, inside its
[VRAM plan](concepts/vram-plan.md#what-the-plan-counts). A load with a mix
whose graphs could not be captured still serves: the shape policy `mixed`
grants no round at such a mix, its grant stopping at the last mix the load
holds, and a round at a lane count where it holds none runs every lane at the
one shape `aggregate` would give them, the same tokens without the mix's gain,
never refused and never eager. The load goes on. As for the verify graphs, restart
the server with the card quiet, or with more `--vram-headroom-bytes`.

### WARN `ignis.runtime.mixed_rounds_hold_no_mix`

"the shape policy mixed: this load holds no mix (...), so it runs aggregate",
with the load's `lanes` and `gdn_slots`. A mixed round of `w`
extended lanes beside `n` base lanes takes `w + n` of the load's lanes and
`2w + n` of its pool's GDN slots (the lanes and the device retained slots), so
a load you gave `mixed` (`--spec-backend dflash2 --spec-draft-tokens 15
--spec-shape-policy mixed`, or the same in a config file) whose pool holds
no mix, two lanes without a device retained slot (`rtx-16gb`'s) or one lane,
runs `aggregate`, and its load log's `speculation` says
`shape_policy=aggregate shape_policy_given=mixed`. The load serves as
`aggregate` serves. One device retained slot (`--reuse-retained-device 1`)
gives two lanes the 1+1 mix
([Built-in profiles](concepts/profiles.md#rtx-16gb)). The `rtx5090`
profile's own `mixed` gives no WARN: a load of it that holds no mix (one or
two lanes named, lanes its adaptation lowered, a trellis artifact) runs
`aggregate`, and its load log says
`shape_policy=aggregate shape_policy_profile=mixed`. A window other than 15
is the next WARN's.

### WARN `ignis.runtime.mixed_rounds_need_15_drafts`

"the shape policy mixed runs mixed rounds at 15 drafts only, so this load of
N drafts runs aggregate", with the load's `draft_tokens` and
`shape_policy_source`, where `mixed` came from: `profile` for the `rtx5090`
profile's (or a profile of your own under `profiles:`), `flag`, `env`, `file`
or `patch` for yours. A load whose policy is `mixed` at a DFlash2
window other than 15, the one mixed rounds run at, says so: under `rtx5090`
with `--spec-draft-tokens 10` named, or with `--spec-shape-policy mixed` beside
a window of 1 to 14 (at 7 or fewer the load holds one round shape, and the
policy changes nothing else). The load serves as `aggregate` serves, and its load log's
`speculation` says `shape_policy=aggregate` (`shape_policy_given=mixed`
beside it where the policy was yours). Name 15 drafts for mixed rounds, or
`--spec-shape-policy aggregate` to say what runs. A profile's `mixed` on a
trellis artifact, which runs `aggregate` there, gives no WARN.

### `--spec-backend mtp` refuses the start

Flash-Next's MTP head needs its companion container
(`qwen3_8_flash_next_mtp_3p0-v2.ninfer`) beside the artifact. `model download
qwen3.8-flash-next` fetches both
([Flash-Next speculation](configuration/flash-next-mtp.md)).

Qwen4-35B-A3B needs its own, `qwen4_35b_a3b_mtp_3p0-v2.ninfer`, which
nothing downloads yet, or the `mtp` part of a `.ignis` file that holds it.
Every built-in profile drafts with it unasked, so a start under one needs it
too, or `--qwen435ba3b-spec-backend off`. A refusal that names `pair.main` or a `model_id` means the
companion beside the artifact is another model's, or was made for another copy of
the artifact: use the one converted with yours
([speculative decoding](concepts/speculative-decoding.md#mtp-for-qwen4-35b-a3b)).


### `` `--spec-shape-stay-accepted …`: an extended round of `--spec-draft-tokens …` takes at most … drafts ``

Past 7 draft tokens, a request keeps the extended round shape
while its extended rounds take at least `--spec-shape-stay-accepted` drafts
(default 6), and an extended round takes no more drafts than the window. A
threshold past `--spec-draft-tokens` could never keep a request there, so the
start is refused. Lower the threshold to the window or below, or raise the
window ([speculative decoding](concepts/speculative-decoding.md#past-seven-drafts-two-round-shapes)).

### Flash-Next refuses the start for its vision companion

With vision on, Flash-Next's start opens its vision companion
(`qwen3_8_flash_next_vision-v2.ninfer`) beside the artifact and refuses the
start, naming the file, when it is missing (`model download
qwen3.8-flash-next` fetches it, or start without vision) or is not this
artifact's: built for another main container, a merger of another width, or
another encoding of the tower than the build reads (the reason names both
weights ids; an older download leaves one). Download the model again, so the
pair is one revision's: a file already there at another size is left alone, so
move the companion and its `.conversion.json` aside first
([Flash-Next's vision](configuration/vision.md#flash-next)).

Qwen4-35B-A3B refuses its start the same way for its own tower,
`qwen4_35b_a3b_vision-v2.ninfer` beside a `.ninfer` artifact, or the `vision`
part of its `.ignis` file (the refusal names the file and the part): use a
`.ignis` file that holds the part, or start without vision, which the `rtx5090`
profile turns on for it (`--qwen435ba3b-vision-enabled false`)
([Qwen4-35B-A3B's vision](configuration/vision.md#qwen4-35b-a3b)).

### `` `--qwen38flashnext-vision-max-tokens …` requires vision on for Qwen3.8-Flash-Next ``

A vision or media option named for one model (a `--qwen38flashnext-…` or
`--qwen38-…` flag, its `IGNIS_QWEN38FLASHNEXT_…` variable, a
`vision.qwen38flashnext` section of the config file) is that model's alone,
and that model's vision is off: every built-in profile turns vision on for the
27B and leaves it off on Flash-Next. Turn it on for that model
(`--qwen38flashnext-vision-enabled`, or `--vision-enabled` for every model), or drop
the option. The same option named for every model (`--vision-max-tokens`) is
taken while one has vision on, and the start's `ignis.config.vision_options`
line names the models it applies to
([Flash-Next's vision](configuration/vision.md#flash-next)).

### A flag is refused for this model

A field only one model takes is refused at start when set for the other
(`--model-prefill-attention` and Flash-Next, the n-gram flags and the 27B,
`--spec-decode-lanes` and the 27B). Remove it, or give it in the model's own
family section of the config file. On a model switch it is dropped instead,
with a log line ([Configuration](configuration/index.md)). The 27B's MTP load
is the exception: what it refuses (DFlash2's own settings named, a window of 0
on Flash-Next) is refused on a switch too, since it was named for the model
loading.

## Serving requests

### `401` on every request

An API key is set and the request does not carry it. Send
`Authorization: Bearer <key>`; a request refused `401` loads nothing
([Connect a client](start/connect-a-client.md#the-api-key)).

### `503 server_not_ready`

The model is still loading, or the first warm-up request has not run. Every
`/v1` route answers this with `Retry-After: 5` until it has; `/health` answers
`200` throughout. Wait and retry; point a load balancer at `/ready`, never a
restarting probe ([Deadlines](api/deadlines.md)). One case differs: after a failed switch that could reload nothing, `/ready`
answers it with no `Retry-After`, and only a successful switch helps.

### `503 engine_full`

Every lane is in use. The response carries `Retry-After`, an estimate of when a
lane frees (1 to 60 s). The OpenAI SDKs honour it; other clients should retry
after it. Only the Responses API's WebSocket mode queues a request instead
([The API](api/index.md)).

### `503 model_switching`

A switch or a reload is running, and every other `/v1` route answers this with
`Retry-After: 5` until it ends. `GET /v1/models` shows `status: "switching"`
with `switching: {from, to}`. Retry. If it keeps happening, see
[the switch storm](#the-server-keeps-switching-between-two-models) below
([Switching models](api/model-switching.md)).

### `409 switch_in_progress`

A second `POST /v1/models/switch` while one runs, or a switch sent while an
idle unload, or one a client asked for, was tearing the model down. Wait until
`GET /v1/models` says `serving` (or `unloaded`) and send it again
([Idle unload](api/idle-unload.md)).

### `409 model_busy`

`POST /v1/ignis/models/unload` found the model in use — a request
admitted, waiting or running on it — or a load, a reload or another unload
under way, or a model not loaded from an artifact, which could not be loaded
again; or `POST /v1/ignis/models/load` saw a switch or an unload begin before
it answered. Nothing was changed and no request was ended. Send it again once
the requests are answered, or `GET /v1/models` says `serving` or `unloaded`
([Unloading and loading on request](api/idle-unload.md#unloading-and-loading-on-request)).

### `409 vision_companion_missing`

A `POST /v1/models/switch` to Flash-Next with vision on lacks its
vision companion (`qwen3_8_flash_next_vision-v2.ninfer`) beside the artifact,
or the one there is not its own; the message names the file. Vision is on for
Flash-Next when it is named on for it, or when the switch carries it from the
model serving: a 27B on a built-in profile serves images, so a switch from it
needs the companion. Nothing was unloaded, and the old model serves on. Fetch
the companion (`ignis-server model download qwen3.8-flash-next`), or name
Flash-Next's vision off (`--qwen38flashnext-vision-enabled false`) to switch
without images ([Model switching](api/model-switching.md)). A switch to
Qwen4-35B-A3B is refused the same way for its own tower
(`qwen4_35b_a3b_vision-v2.ninfer`), which its `.ignis` file holds as its
`vision` part: switch to that file, or name its vision off
(`--qwen435ba3b-vision-enabled false`). A switch a request
begins by naming Flash-Next is refused for the same reason before anything is
unloaded, as `503 model_switch_failed` below.

### `503 model_switch_failed` or `503 model_load_failed`

`model_switch_failed`: the switch a request began did not land. There is no
`Retry-After`, because each retry would unload and reload the serving model
again. The `reason` says why; for a host-RAM refusal it is the message above.
`GET /v1/models` shows `status: "failed"` with a `reason` and `last_switch`
with the outcome (`refused`, `restored` or `failed`).

`model_load_failed`: the model was unloaded, while idle or on request, and
loading it again failed. The next request, or `POST /v1/ignis/models/load`,
tries again ([Switching models](api/model-switching.md),
[Idle unload](api/idle-unload.md)).

### `503 server_stopping`

The server received SIGTERM while a load was running, or while the request
waited for one, and will not begin another. Send the request again once the
server is back ([Install](start/install.md#the-container-image)). The process
exits at once while it is still downloading or loading; its last line is
`ignis.process.stopped`, naming the `phase` it was in.

### `404 model_not_found`

The `model` is not loaded, not listed with `--switch-known-models`, not a
catalog entry whose artifact is on disk, or `--switch-allow-implicit false` is
set. These are exactly the ids `GET /v1/models` does not list. For a catalog
entry that is not on disk, the message names the
`ignis-server model download <id>` that fetches it; a switch never starts a
download ([Get a model](guides/models.md), [Switching models](api/model-switching.md)).

### `404 connector_disabled`

`/v1/mcp` or `/v1/connector/skill` answers it when the server was
started with the connector off, `--connector-enabled false` (`connector.enabled`
in the config file, `IGNIS_CONNECTOR_ENABLED`), named in the message. The field
takes effect at start only, so `PATCH /v1/config` refuses it: turn it on where
the server starts and restart it ([The connector](guides/connector.md#the-settings)).

### `409 model_above_card_class`

The request or the switch names a catalog entry that needs a larger card than
this one, such as Flash-Next on a 16 GB card. The message names both classes,
and the loaded model keeps serving. Name an entry the card loads on
([Get a model](guides/models.md)). On a 12 GB card, that is
`qwen3.8-27b-12g` or `qwen3.8-27b-abliterated-12g` among the text and image
models: a client or a start naming a 16 GB entry is refused there, and so is
one naming Swift 1.5, which has no 12 GB build; name `qwen3.8-27b` or
`qwen3.8-27b-abliterated`, which the 12 GB entries serve there, or those
entries by their ids. When an entry that fits answers to the id as
an alias but its artifact's header names another model family than the id's,
the message names both families: that entry's files, or the `family` its
catalog states, are wrong ([an operator catalog](guides/operator-catalog.md#an-entrys-family-and-an-alias-of-your-own)).

### `409 model_above_gpu_generation`

The request, the switch or the download names a catalog entry that needs a
newer GPU generation than this card's: an entry that states `generation:
blackwell` (the NVFP4 builds, Qwen4-35B-A3B's NVFP4 file among them,
Flash-Next, the image model; Qwen4-35B-A3B's trellis file states
none) on an RTX 30 or RTX 40 card. The message names the generation the entry needs and the card,
its name, compute capability and generation, and the entry's class as well
when that is above the card's too; the loaded model keeps serving, and a start
that would load it is refused. On such a card name `qwen3.8-27b`,
`qwen3.8-27b-abliterated` or `swift-1.5-27b`, which their 16 GB entries serve
there (on a 12 GB card, only `qwen3.8-27b` and
`qwen3.8-27b-abliterated`, which their 12 GB entries serve), or one of
those entries by its own id ([Get a model](guides/models.md#the-catalog)). An
operator entry that states a `generation` its artifact does not need is
fixed in its catalog ([an operator catalog](guides/operator-catalog.md)).

### `409 model_kind_mismatch`

A route of the wrong kind for the loaded model (an image route with a text
model loaded, or the reverse). The message names both kinds and the loaded id. Name a
known model of the route's kind and the server switches to it, or switch
explicitly ([Image generation](api/images.md)).

### `503 speech_unavailable`

The speech model cannot serve, and the message says why, with no `Retry-After`
(waiting changes nothing): `speech.model` is `off`; its files are not under
`download.path` (fetch them with `ignis-server model download qwen3-asr-1.7b`;
nothing downloads by itself); the CPU lacks AVX2; or the model could not be
loaded (the message carries the reason). `GET /v1/models` carries the same
reason in its `speech` object ([Speech to text](api/transcriptions.md)).

### `400` on a transcription naming `file`

The format is not one the server decodes: WAV, FLAC, MP3, AAC, and the Ogg and
Matroska/WebM containers holding FLAC are. Opus (what a browser's recorder
produces) is not decoded yet: send WAV, or convert it. A clip longer than
`speech.max_clip_seconds` (1200 s) is refused too, and never split.

### A live transcription session will not open, or will not commit

- `400` naming `intent`: the URL must be `/v1/realtime?intent=transcription`
  with no `model` in it. A `model` in the URL opens a Realtime conversation
  session, which the server does not serve.
- `503 engine_full` with `Retry-After`: `speech.max_sessions` sessions are open;
  close one, or raise the field.
- `503 speech_unavailable`: the speech model is off, missing or cannot run
  here; the message says why. A browser cannot read a refused upgrade's
  status, so ask the route with a plain `GET` (no upgrade): it is answered what
  the upgrade would be, or `400 upgrade_required` when the socket could open,
  which then points at a proxy that does not carry WebSockets.
- A commit answered `input_audio_buffer_commit_empty` although audio was sent:
  the session runs `server_vad`, the default, and heard no speech since its
  last item (or already committed it on a silence). Let the server commit, or
  send `turn_detection: null` to commit yourself
  ([turn detection](api/realtime-transcription.md#turn-detection)).
- Items cut at short pauses, or speech never heard: raise
  `silence_duration_ms`, or lower `threshold` (higher in a noisy room); the
  server's defaults are `speech.vad_*`.
- An `error` refusing `turn_detection` `semantic_vad`: it is not served. Send
  `server_vad`, or `null` and commit with `input_audio_buffer.commit`.
- A WARN `ignis.speech.stable_text_revised`: the speech executor's transcript
  did not begin with the stable text it had already sent as deltas, so that
  item's deltas do not join to its `completed.transcript` (which is still the
  model's text). The executor promises never to revise stable text: report it,
  with the server's version.
- A WARN `ignis.speech.transcription` with `outcome: "failed"`: the speech
  model failed that transcription or item; its `reason` is the executor's own
  words (a load that failed names the file). The client got `engine_error`, or
  `speech_unavailable` for a load.
- The server refuses to start with `ignis.config.speech_invalid`:
  `speech.model` names a catalog entry that is not a speech model, or a
  `speech.compat_names` entry is an id of the catalog in use (an operator's
  `--download-catalog` among it). The error names the field and the id.
- An `error` `ignis_audio_queue_full` refusing an append: the session holds
  `speech.max_queued_audio_seconds` (120) of audio that the speech model or
  the diarizer has not computed yet, so the client sends faster than this CPU
  computes. The append went nowhere and the session stays open: send it again
  once the session catches up, pace the audio nearer real time, or raise the
  field ([sending audio](api/realtime-transcription.md#sending-audio)).
- An `error` `ignis_diarizer_unavailable` refusing
  `session.ignis.diarization`: the diarizer cannot serve, and the message says
  why (`diarizer.model` is `off`, the catalog has no diarizer entry, its files
  are not downloaded, the CPU lacks AVX2); `GET /v1/models` carries the same
  reason in `speech.diarizer`, with the fix for each
  ([turning it on](api/transcriptions.md#turning-it-on)). The session stays
  open, without speakers. Refused naming `turn_detection` instead: speakers
  need `server_vad`, so the session is on manual commit.
- An `error` `ignis_diarizer_failed`, with a WARN `ignis.speech.diarizer_failed`
  in the log: the diarizer failed in the middle of a session (its weights would
  not load, or a step failed); the WARN's `reason` is its own words. The
  session goes on without speakers, and the items waiting for theirs complete
  without one. A load that names a file points at the download; anything else,
  report it with the server's version.
- The server refuses to start with `ignis.config.diarizer_invalid`:
  `diarizer.model` names a catalog entry that is not a diarizer (a text, image
  or speech model's id, in the catalog in use, an operator's
  `--download-catalog` among it). The error names the field and the id: name a
  `kind: diarizer` entry, `auto` or `off`.

### `vision_disabled`, or `media_budget_exceeded`

`vision is disabled for this server`: an `image_url` part was sent and the
server runs without `--vision-enabled`, whatever the artifact holds. Start with
`--vision-enabled`.
A switch carries the vision of the model it replaces, so after a
switch a model serves without vision only when the model before it had none,
or when vision is named off for it (`--qwen38flashnext-vision-enabled false`,
its env var or its config file section), which the switch's
`ignis.model.switch_vision_off` line names
([Model switching](api/model-switching.md)).

`media_budget_exceeded`: several images that together pass
`--vision-max-tokens` (32,768 by default) or the 256 MiB media byte budget are
not refused: the oldest are dropped and the model reads a line of text
where each was ([Vision](configuration/vision.md)); a single oversized image is
downscaled. What is still refused, wherever the image sits in the request: one
image whose encoded bytes pass the byte budget, or whose frame passes the
decoded-pixel limit (64 Mi pixels); more images than the item cap; image URLs
whose fetched bytes together pass the byte budget (send them inline, as a
harness does).

`video_unsupported`: a `video_url` part, which no model takes; the
message names the model serving (`video input is not supported:
Qwen3.8-27B takes no videos`).

Every media refusal, these two and `invalid_media`, `video_unsupported`,
`media_fetch_failed` or `media_fetch_timeout`, leaves a WARN line
`ignis.media.refused` in the server's log, with the `code`, the
`part` refused and, for a budget, the `budget`, its `limit` and the amount
`requested` ([telemetry](guides/telemetry.md)): the request was
answered before admission, so no `ignis.request.*` line names it.

### A `400` naming a `param`

`unsupported_value` refuses a field whose value asks for something the server
does not do; `invalid_sampling_parameter` an out-of-range sampling value, which
is never clamped. Fix or remove the field the `param` names
([Chat completions](api/chat-completions.md)).

### A `400` naming `response_format`

`json_object` and `json_schema` are served on the 27B, and from 0.12.2 on
Qwen4-35B-A3B and Flash-Next. A schema
the grammar refuses answers with the refusal's own `code` and a message naming
the keyword or the limit and where: under `strict: true`, a keyword outside
OpenAI's strict subset (`unsupported_keyword`), an object that is not closed
(`additional_properties_not_false`) or a property `required` does not list
(`not_all_required`); `strict` or not, a schema past one of OpenAI's limits
(`too_many_properties`, ...). Fix the schema, or send it without `strict` to
have the keyword served inert. 0.12.1 answers `model_unsupported` naming
Qwen4-35B-A3B or Flash-Next: send it to the 27B, or `{"type": "text"}`, or
update. A tokenizer whose
`<tool_call>` is not one token refuses `tools` a turn may call beside
structured output; send `tool_choice: "none"`
([Structured output](api/structured-output.md#what-is-refused)).

### A `400` naming `tools[i].function.parameters` or `tools[i].function.name`

A strict tool (`strict: true`) is held on the 27B and, from 0.12.2, on
Qwen4-35B-A3B, and its schema is read as `response_format`'s is under
`strict: true`: one outside OpenAI's strict subset answers with the same
`code`, and a message naming the keyword
and where, ``tools[1].function.parameters: strict tool refused, `minLength` at #/properties/a: `minLength` is outside the strict subset``.
The Responses API holds strict tools too, and there the `param` names the flat
tool: `tools[i].parameters`, `tools[i].name`.
Agent SDKs that send `strict: true` close their objects and require every
property; a hand-written schema often does neither
(`additional_properties_not_false`, `not_all_required`). A tool the model's
call dialect cannot hold is refused by name too: a name holding `>`
(`tool_name_unwritable`), a name another tool shares (`duplicate_tool_name`),
a parameter whose name holds `>` (`parameter_name_unwritable`), a held string
none of whose values fits on one line (`no_writable_value`). Fix the schema,
or send the tool with `strict: false` to have its calls served as the model
writes them ([Held tools](api/structured-output.md#held-tools-strict-true)),
unless the operator holds every tool (below).
On the Responses API a tool sent without `strict` is never refused: it is
held where its schema normalizes and served free where it does not
([A tool sent without `strict`](api/structured-output.md#a-tool-sent-without-strict)),
as is every tool not sent `strict: true` under `--model-tool-arguments held`
([Holding every tool](api/structured-output.md#holding-every-tool)).

### A `400` `model_unsupported` naming `tools` on Qwen4-35B-A3B

0.12.1 holds no call of this model to a schema; from 0.12.2 it holds them as
the 27B's are, and this refusal is gone. On 0.12.1, where the `param` is a
tool's `strict`, send that tool `strict: false`; where it is `tools`, the
server runs with `--model-tool-arguments held`: set it to `as-sent`
([Holding every tool](api/structured-output.md#holding-every-tool)).

### `422 image_outside_head_size` on a `point` asked with `"method": "head"`

From 0.12.2. The loaded file's attention heads answer a `point` from a size,
in image cells, and on a smaller image enlarged to it from the file's
enlarging floor, and the image is under that floor or past the largest image
they were measured on; the message names them. On Qwen4-35B-A3B the heads
answer from 6,400 cells (a 2,560 px square) on its trellis file and 4,096
(2,048 px) on its NVFP4 file, up to 16,384, and on an enlarged image from
2,304 cells (a 1,536 px square) and 2,040 (1,920 by 1,080 px). Send the image at a larger size,
ask for `"method": "chain"`, or leave `method` out: on an image the heads do
not answer, the digit chain does. A message that names the load's vision
budget is about an image of a size the heads answer, which the load has no
room for enlarged: raise `vision.max_tokens`, send fewer images, or ask for
the chain. Where the enlarged image fits that budget and passes the context
with the text beside it, the refusal is `context_exceeded` instead: shorten
the text, raise `model.max_context`, or ask for the chain
([pointing from the heads](api/decide.md#pointing-from-the-heads-on-qwen4-35b-a3b)).

### A load refuses a head size past the largest measured, or an enlarging floor under the smallest

From 0.12.2. ERROR `ignis.config.head_cells_unmeasured`: "`model.point_head_cells`
is … image cells, past the 16384 the loaded file's heads were measured to
answer a point on (the largest size measured)". The field sets the size the
heads answer from; the largest image they answer on is the file's own, the
largest its study measured, and no field moves it. Set the field at most that
size, or leave it unset for the file's own size. The same ERROR names
`model.point_enlarge_cells` set "under the … the loaded file's heads were
measured to answer a point on enlarged": the field raises the smallest image
the server enlarges for the heads and never lowers it, so set it at least that
size, or leave it unset. The message names the field
as you gave it (flag, environment variable or file key). Without
`--vision-enabled` the fields are ignored
([pointing from the heads](api/decide.md#pointing-from-the-heads-on-qwen4-35b-a3b)).

### A `locate` answers that a line of the log is absent

`segment` is `null` and `found` is low, and the line is there. The last
`choice` answers for the candidates it was given, not for the whole text: the
answer's `shortlist`, from 0.12.2, says how many they were (`candidates`), of
how many `rows` and `segments`. Unless the three are equal, there may be lines
it was not given: a fold also sets whole templates aside. Ask again with
`"compression": "none"`, with a question that quotes more of the line, or over
less text ([`shortlist`](api/decide.md#finding-a-line-or-an-item)). Through
0.12.1 this was the usual answer for a line asked for by an id in sequence, as
`r4024` among `r4023` and `r4025`: a fold cut such ids short.

### A `locate` on Qwen4-35B-A3B is refused

From 0.12.2. Qwen4-35B-A3B answers a `locate` only the ways its study
passed on the loaded file, and refuses the rest with `422` before any
prefill, each by its code
([a locate on Qwen4-35B-A3B](api/decide.md#a-locate-on-qwen4-35b-a3b)):

- **`locate_kind_unserved`**: the kind, as named or as `auto` read it, is
  not served on this file (prose on every file, a log on the uncensored
  trellis file, records on a load with `--reuse-retained-host 0`). The message names the
  kinds served and their lengths. For a short log `auto` may read as prose,
  name `"kind": "log"`.
- **`compression_unsupported`**: the kind is served another way; the message
  names it (a log read whole on the uncensored NVFP4 file: leave
  `compression` out).
- **`locate_vote_unserved`**: `"method": "vote"`; this model's head vote
  missed its floor. Leave `method` out.
- **`locate_uncalibrated_after_reasoning`**: a `reasoning_effort` other than
  `none`, on the question or the request: `found` was chosen on unreasoned
  steps. Send the `locate` without one, or in a request of its own.
- **`locate_too_long`**: more lines or records than the kind is served to
  (the message names the limit and its `model.locate_*` field), or a text
  past the one window this model's heads read in, a folded log's rows of one
  template included (the message names the window: the one its study
  measured, or less where `model.max_context` leaves less room). Send a
  shorter target, or split it with `within`.

### A `locate` answers `locate_prefix_lost`

From 0.12.2, as an answer's `error` with `200`: one of the `locate`'s
requests came to claim a prompt an earlier one of the same question had kept
in a retained slot, and found it gone (given up to other requests, or no slot
was free to keep it). These readings were measured over a kept prompt, so the
question is not answered from a whole one. The message says which request it
was:

- **the heads' reading** of records on Qwen4-35B-A3B, over what its
  content-free baseline kept: records were measured only on that prefix;
- **the step `found` is read from**, on any model, over the candidates the
  labelled `choice` kept.

Retry the question. A prompt is kept while a step of its request still follows
it, whatever the request's class and whatever earlier requests left in the
slots, and a request asks its questions a few at a time, as many as the slots
hold the prompts of. Two causes are left:

- **other decisions at the same time.** Each asks as many questions together
  as if it had every slot, so two can need more slots than there are. One that
  finds them all held by the other's questions keeps nothing, and one left
  with a few gives up its own prompts for its next ones: either way, some of
  its steps are refused. The slots come free each time a few questions are
  answered, not only when the other decision ends, so a retry usually finds
  some. If not, send one decision at a time, ask fewer questions a request, or
  keep more slots with `--reuse-retained-host`
  ([a locate on Qwen4-35B-A3B](api/decide.md#a-locate-on-qwen4-35b-a3b));
- **the KV pool is short of pages.** A request that needs them to run takes
  them from kept prompts once nothing else gives any.

The cost is to interactive use: while a decision's questions hold the slots,
the prompts earlier conversations left there go to KV-RAM where it has room,
and a turn that ends meanwhile may leave nothing for the next one to reuse.

`ignis_decide_follower_steps_total{step="found",prefix="lost"}` counts the
refused steps `found` is read from. The other `prefix="lost"` series are not all refusals:
`step="reasoned"` counts reasoned questions, and `step="reading"` heads
readings other than those records, that found their prompt gone and were
**answered from the whole prompt**, which can answer differently
([which reads are refused](api/decide.md#finding-a-line-or-an-item)).

### WARN `ignis.structured.vocabulary_unreadable`

"the tokenizer's vocabulary cannot be read as bytes: structured output is
refused". Logged once, on the first request with a `response_format` (or a
Responses `text.format`) after a load: a token of the artifact's tokenizer
cannot be spelled as bytes, so no grammar can be held over its vocabulary.
From then on every structured request answers `400 unsupported_value`, "this
server's tokenizer cannot be read as bytes, so no answer can be held to a
grammar here", and the rest is served as before. The built-in artifacts'
tokenizers read; an artifact packed from another checkpoint may not. Load one
from the [catalog](reference/models.md), or send no `response_format`
([Structured output](api/structured-output.md)).

### ERROR `ignis.request.engine_error`

A request the engine ends because a step it ran on the card failed leaves this
line. The client gets `500 engine_error` ("the engine
could not run the request; see the server log"), an `error` chunk on a stream,
or `response.failed` on `/v1/responses`; the other requests are served on. The
line names the request (`request_id`), the step (`stage`: `prefill` or
`decode`) and the kernel leaf's error (`error`, `kernel error (rc = …)`).

- **`prefill`**: a failed prompt chunk runs at most three times in a row, once
  only if its request was already partway through its prompt. `attempts` says
  how many ran, and `first_error` gives the first error where it differs
  from the last. `start_position` is where the chunk started. `claim` is what
  the chunk was built from: `none`, `shared prefix of request …, … tokens`, or
  `prompt checkpoint of request …, … tokens, from device` (`kv_ram`, `disk`).
  `batch` lists the requests whose chunks ran in the same call, since the
  leaf's error does not say whose chunk failed.
- **`decode`**: a failed round ends every request on it, each with its own line;
  `lanes` is the number of lanes in the round.

Neither is the client's fault: send the request again, and report the line with
the server's version.

### ERROR `ignis.structured.repair_failed` or `ignis.structured.no_pending_token`

A request held to a grammar ended with an engine error: the engine could not
sample a missed position again (`repair_failed`, whose `error` says why: the
scores the token was sampled from were already written over, the kernel
leaf refused, or the grammar permitted no token there, "the mask permits no
token", which a tokenizer that cannot write the call's tags would reach), or a round did not report the token it sampled for a request
it was asked to check (`no_pending_token`; a prefill that did not
report it logs the same line). The client gets `500 engine_error`
("the engine could not run the request; see the server log"), an `error`
chunk on a stream, or `response.failed` on `/v1/responses`; the other requests
are served on. Neither is a client's fault: send the request again, and report
the line with the server's version and the request's `response_format`.

### The answer stops short with `finish_reason: "length"`

Either the `max_tokens` you sent was reached, or, with none sent, the
`--model-default-max-tokens` default (38,912, reasoning included) was. Send a
larger `max_tokens`, or start with `--model-default-max-tokens 0` for none. The
reasoning spends the same budget as the answer, and the thinking budget always
leaves 2,048 tokens for the answer ([Chat completions](api/chat-completions.md),
[Prompting](configuration/prompting.md)). A structured answer cut this way is
an unfinished object ([Structured output](api/structured-output.md#cuts)).

The deadline can also cut an answer short: it is then a `200` with
`finish_reason: "length"` and the header `ignis-stopped-by: request_timeout`.

### `504 request_timeout`, or a response `incomplete` with `max_output_tokens`

The request ran past `--server-request-timeout` or `--server-stream-timeout`
(2400 s each by default; `0` is none). With `--server-timeout-reply partial`
(the default) a chat answer is returned with what was generated; with `error`
it is a `504 request_timeout`. A decision's question and an image job are an
error either way. The log line `ignis.request.cancelled` says `cause: timeout`
([Deadlines](api/deadlines.md),
[ADR 0058](../adr/0058-every-route-has-a-deadline-and-a-passed-one-answers-what-was-generated.md)).

### The reasoning shows `[LOOP DETECTED, REWINDING n TOKENS / m CHARS · h]`

That is the loop guard: it saw the model repeating itself in its reasoning,
took the repeated text back and nudged the model on. It is working as
designed, and `usage` reports the tokens as `rewound_tokens`. The
log line `ignis.loop_guard.rewound` says which signal saw it: `signal:
compression`, with its `ratio`, or `signal: repeat`, a block written twice back
to back, with its `period_chars` and `copies`. To only log
loops, set `--model-loop-guard log`; `off` turns the guard off
([Prompting](configuration/prompting.md)).

### A Flash-Next request ends with an error naming the staging ring

The `ignis.runtime.leaf_error` line names the `expert cache
hand-back` or `expert cache lend`, or carries a refusal ending `hand it back
first (ignis_residency_hand_back)`: `a prefill step of layer N while the
staging ring is lent would stage over lent slots`, or, for an image encode,
`the staging ring is lent to the class pools`. Between prefills the ring is lent
to the expert cache and handed back before every prefill and image encode
([the staging ring lent](configuration/vram-and-kv-pool.md#the-staging-ring-lent-to-the-expert-cache));
when a lend fails on the card, the decode round it came before ends with this
error, and when a hand-back fails, the prefill or the encode that needs the
ring is refused rather than written over the experts lent there and its
request ends with this error. Either way the ring counts as lent, and the next
prefill or encode hands it back again.
A failure on the card usually leaves it unusable until the server restarts;
`--vram-expert-lend off` keeps the ring for prefills alone.

## Performance

### The first request after a quiet spell takes 13-33 seconds

The model was unloaded for being idle (`--model-idle-unload`, 300 s by
default) and the request loads it again. `GET /v1/models` showed
`status: "unloaded"`. Raise the value or set it to `0` to never unload; it can
be patched live. A benchmark should always run with `0`
([Idle unload](api/idle-unload.md)).

### The server keeps switching between two models

A client with two different model ids makes the server reload back and forth,
13-33 s per switch. opencode's `small_model`, Open WebUI's task model and
Hermes set to another listed id do it. Make both ids the same, or start with
`--switch-allow-implicit false`
([Connect a client](start/connect-a-client.md#two-model-ids-make-the-server-switch),
[Switching models](api/model-switching.md)).

### Flash-Next gets slower with MTP on several lanes

On a 5090 the MTP head pays at one active request and costs 7-15% at two or
three lanes. It is off by default there; leave it off when several agents
decode together, or use `--spec-draft-rows 3`
([Flash-Next speculation](configuration/flash-next-mtp.md)).

### A Flash-Next answer pauses, then goes on

The disk under the artifact stopped answering while a decode round waited for
its n-gram rows: the round waits for them as long as the disk takes, then goes
on, so the request pauses (with part of the table in RAM, it
waits on the card, the round already started). Something else saturating the
disk, or a failing drive, causes it. Holding more rows in RAM
(`--ngram-hot-bytes`) reads the disk less; the whole table reads it only at
start.

A disk that answers none of the n-gram reads for
`--ngram-read-timeout` (30 s) fails the round, or the prompt being read in:
the requests in it end with an error, and the `ignis.runtime.leaf_error` line
says `no n-gram read from <artifact> came back for 30s: the disk holding it
stopped answering`. The model serves on, and the next request reads the disk
again. A read the operating system never returns keeps one of the server's
n-gram reader threads in it; the others read on. An unload or a switch waits
for that one while the disk answers, as a round does, and leaves it in its read
once `--ngram-read-timeout` passes with no read back, saying so as
`ignis.ngram.readers_left`. A read that fails outright
ends the requests decoding in that round with an error: the
`ignis.runtime.leaf_error` line names the n-gram rows and the read
([n-gram cache](configuration/ngram-cache.md#the-rows-of-a-decode-round)).

### Flash-Next prefill is slow with the n-gram table on disk

N-gram rows not held in RAM are read from NVMe when a step needs them. Raise
`--ngram-hot-bytes` if the host has RAM to spare (`auto` takes what the plan
leaves). A start that is slow because it rebuilds the rows is the next entry
([Host RAM](configuration/host-ram.md#host-ram-for-flash-next),
[n-gram cache](configuration/ngram-cache.md)).

## Container

### WARN `n-gram cache not writable; reading the artifact`

The artifact's directory is a read-only mount, or one uid 10001 cannot write,
and `--ngram-persist-path` defaults to `model`. The server still starts, but
every start rebuilds the n-gram hot rows from the artifact. Give it a writable
directory (`-v /path/to/ignis-cache:/cache -e IGNIS_NGRAM_PERSIST_PATH=/cache`),
owned by uid 10001 (rootless podman: `podman unshare chown 10001 /path/to/ignis-cache`)
([Install](start/install.md#the-container-image),
[n-gram cache](configuration/ngram-cache.md)).

### WARN `ignis.kv_disk.off`

"the volume has no room above its margin: the KV-disk tier is off". The tier's
files go next to the artifact by default (`--kv-disk-path model`). The volume
has no room above the 10 GiB margin, or the directory is a read-only mount
([Install](start/install.md#the-container-image)). The load runs without KV-disk: a sequence KV-RAM cannot hold is
prefilled again instead of restored. Point `--kv-disk-path` at a writable
volume with space, or accept it on the 27B, where the tier is off by default
([KV-disk](configuration/kv-disk.md)).

### The Prometheus listener is unreachable from outside the container

The keyless listener stays on the container's own loopback. Add
`-e IGNIS_SERVER_METRICS_BIND=0.0.0.0:9464 -p 9464:9464`; the Playground's
Monitor reads `/ui/metrics` on port 8000 either way
([Install](start/install.md#the-container-image)).

### The pod does not scale to zero

An open Responses WebSocket counts as a connection in flight, and a visible
Monitor tab polls `/ui/metrics` and counts as traffic. The server closes a
socket left idle for `--server-socket-idle-close` seconds (300 by default);
lower it. A hidden tab sends nothing ([Run behind Knative](guides/knative.md)).

### The container does not stop on SIGTERM promptly

While the model downloads or loads, the process exits at once; once it serves
it drains in-flight requests and unloads the model first. A second signal ends
it at once (`phase: shutting_down`). Its last line `ignis.process.stopped`
names the phase. Do not put an init in front: the server is PID 1 on purpose
([Install](start/install.md#the-container-image)).

## Still stuck

- The startup line `ignis.config.source` says which config file was used, and
  `ignis-server config print` shows what would run. `GET /v1/config/origins`
  says where each value comes from ([Configuration](configuration/index.md)).
- `IGNIS_LOG_LEVEL` raises the log level; the lifecycle of a request is the
  `ignis.request.*` events ([Telemetry](guides/telemetry.md)).
- Every config field: [Configuration reference](reference/configuration.md).
- How the server plans memory and schedules requests:
  [How ignis serves](concepts/how-ignis-serves.md).
