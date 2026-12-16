---
title: "Glossary"
description: "The terms the ignis guide uses, in alphabetical order, each with a short definition and a link to the page that explains it."
sidebar:
  order: 90
---

**Abliterated variant.** `qwen3.8-27b-abliterated`, the 27B with a published
abliteration applied: the same container with 70 matrices re-encoded, it does not
refuse requests. On a 16 GB card `qwen3.8-27b-abliterated-16g`, the 16 GB
artifact with the same 70 matrices re-quantized, serves it, and on a 12 GB
card, `qwen3.8-27b-abliterated-12g`, the 12 GB artifact with
them re-quantized the same way. See [models and artifacts](../concepts/models-and-artifacts.md)
and [the uncensored variant](../guides/uncensored.md).

**Acceptance.** How many of a round's drafted tokens the model agrees with, and so
how many tokens a speculative round yields. See
[speculative decoding](../concepts/speculative-decoding.md).

**Adaptation.** A 27B load lowering the values its profile or the built-in
defaults gave until its VRAM plan fits: the drafter's head, then the context
in steps (65,536 tokens; 16,384 under `rtx-12gb`), then the decode lanes. An
expert model's load (Qwen4-35B-A3B, Flash-Next) lowers such a context alone,
by the same steps, as far as its *context priority* says. A value you name
never adapts, and the plan event's `adapted` lists every step taken. See
[profiles](../concepts/profiles.md#when-a-profile-does-not-fit).

**Admission.** The step where the server decides whether a request runs, on which
lane and in what rank, checking the KV pool and looking for retained state. See
[how ignis serves a request](../concepts/how-ignis-serves.md).

**Agent.** One of the two lane tags. An `agent` request, such as a subagent's,
ranks below an `interactive` one and is the first to move to host RAM when memory
is short. See *Lane tag*.

**Artifact.** The container a model is served from: weights, tokenizer and chat
template in one `.ninfer` file, checked against its sidecar, or a `.ignis` model,
which needs none. See
[models and artifacts](../concepts/models-and-artifacts.md).

**Base shape.** The 27B's verify round at 8 columns a lane, the anchor and 7
drafts, at every lane count: the one round shape of a load at 7 drafts or fewer,
and, beside the *extended shape*, the base shape of a DFlash2 load
past 7. See [speculative decoding](../concepts/speculative-decoding.md#past-seven-drafts-two-round-shapes).

**Body format.** How an artifact stores its transformer layers (NVFP4 or
trellis). It is read from the artifact, never configured. See
[models and artifacts](../concepts/models-and-artifacts.md).

**Alias.** A second id a catalog entry answers to, within its own model family
and only on a card it loads on: on a 16 GB card or an RTX 3090,
`qwen3.8-27b-16g` answers to `qwen3.8-27b`, and on a 12 GB card,
`qwen3.8-27b-12g`; where both fit, the entry of the larger class answers, and
within one class the *class default*. See
[Get a model](../guides/models.md).

**Card.** The GPU ignis runs on. The built-in profiles are written for the
12 GB class, the 16 GB class, the 24 GB class, a 32 GB RTX 5090 and a 96 GB RTX PRO 6000, and
`--profile auto` picks one by the card's memory. See [profiles](../concepts/profiles.md).

**Card class.** The cards one built-in profile serves, named by their memory
(12, 16, 24, 32 or 96 GB, or 128 GB the CPU shares; 12 GB, a total below 14 GiB), and the smallest
one a catalog entry loads on. An entry above the card is refused before anything
is unloaded or fetched. See [models and artifacts](../concepts/models-and-artifacts.md)
and [profiles](../concepts/profiles.md).

**Catalog.** The models the server knows how to fetch: eighteen entries built
into the binary from 0.12.0, fourteen text and image models, three speech
models and a diarizer,
pinned file by file, plus any an operator adds. See
[models and artifacts](../concepts/models-and-artifacts.md) and
[Get a model](../guides/models.md).

**Checkpoint.** See *Prompt checkpoint*.

**Chunk.** The slice of a prompt that one prefill call processes
(`--model-prefill-chunk`; the *solo width* while no lane decodes). Decode
rounds run between chunks. See
[how ignis serves a request](../concepts/how-ignis-serves.md).

**Class default.** From 0.12.0, the one catalog entry of a card class that
states `default: true` among the entries of that class answering to one id:
the file a *family name* loads on a card of the class. See
[operator catalog](../guides/operator-catalog.md).

**Committed run.** The tokens a verify round emits for one lane: the anchor plus
the accepted drafts, between 1 and the draft count plus one. The first round
after a prompt sends only its accepted drafts: its anchor is the first token,
which left with the prefill. See
[speculative decoding](../concepts/speculative-decoding.md).

**Context priority.** `vram.context_priority`, 0 to 100: on Qwen4-35B-A3B
and Flash-Next, whether the context or the experts give way when every expert
and one full sequence do not fit on the card together. The context pays 100
less it percent of the bytes missing, the experts the rest, streamed from host
memory: at 0 the context goes down until every expert fits, at 100 it never
moves. A context or a KV pool you set is never lowered. See
[the VRAM plan](../concepts/vram-plan.md#context-or-experts).

**Continuation.** The request a loop-guard rewind submits: the same input, extended
by the reasoning kept before the cut and a nudge. See
[reasoning and the loop guard](../concepts/reasoning.md).

**Deadline.** How long a request may run before the server cuts it
(`--server-request-timeout`, `--server-stream-timeout`). See
[deadlines](../api/deadlines.md).

**Decision.** An answer read from the logits at one position after prefilling the
evidence, with no token decoded. It is the `POST /v1/decide` endpoint. See
[decisions](../api/decide.md).

**Decode lane.** See *Lane*.

**Decode round.** One traversal of the model that advances every decoding lane by a
token, replayed from a CUDA graph for the exact number of lanes. See
[how ignis serves a request](../concepts/how-ignis-serves.md).

**Decode share.** The part of the time decoding lanes keep while a prompt
prefills (`--model-decode-share`, 25 percent by default). See
[how ignis serves a request](../concepts/how-ignis-serves.md).

**DFlash2.** A speculative-decoding drafter: a five-layer, sliding-window model
beside the target. The 27B's is its default, grafted into its artifact, and
proposes 1 to 15 tokens per round; Qwen4-35B-A3B's, in a file of its
own beside the model, proposes 1 to 7 when you choose it. See
[speculative decoding](../concepts/speculative-decoding.md).

**Draft.** A token a drafter proposes ahead of the model, to be verified in the same
pass. See [speculative decoding](../concepts/speculative-decoding.md).

**Draft tokens.** The most tokens a lane drafts per round
(`--spec-draft-tokens`), the draft window: 1 to 15 for the 27B's DFlash2
(past 7 the load holds a *base shape* and an *extended shape*), 1 to 7 for
Qwen4-35B-A3B's DFlash2 (named for it), 1
to 7 for Flash-Next's and Qwen4-35B-A3B's MTP heads, and 0 to 7 for the 27B's MTP head, where 0
loads no speculation. See
[speculative decoding](../concepts/speculative-decoding.md).

**Drafter.** Whatever proposes the drafts, one per load: DFlash2 or its own MTP
head for the 27B (DFlash2 by default, MTP opt-in), the MTP head or DFlash2 for
Qwen4-35B-A3B (the head by default, DFlash2 opt-in), the MTP head for
Flash-Next. See [the 27B's two drafters](../concepts/speculative-decoding.md#the-27bs-two-drafters)
and [Qwen4-35B-A3B's](../concepts/speculative-decoding.md#qwen4-35b-a3bs-two-drafters).

**Expert cache.** On an expert model (Flash-Next, Qwen4-35B-A3B), the pools of
VRAM, one per K class, that hold the experts in use. When the card cannot hold
every expert it is a fixed part, the pinned hot set, and an LRU. It takes what
the KV pool leaves and warns below its model's floor (12 GiB on Flash-Next,
3.5 GiB on Qwen4-35B-A3B, `--vram-expert-cache-floor-bytes`). Its bytes are fixed
for the load; their split among the pools follows the decode traffic
(rebalancing). See [models and artifacts](../concepts/models-and-artifacts.md),
[the VRAM plan](../concepts/vram-plan.md) and [host RAM](../configuration/host-ram.md).

**Expert cache floor.** The expert cache below which an expert model's load
starts with a warning when its experts stream, each model's own unless
`--vram-expert-cache-floor-bytes` names another: a rule of speed, not a limit,
since writing slows roughly in proportion to the bytes the cache lacks (12 GiB
on Flash-Next, not measured; 3.5 GiB on Qwen4-35B-A3B, about half its speed
with every expert on the card). With `--vram-allow-expert-cache-below-floor
false` the start is refused instead, naming the bytes missing. See
[the KV pool](../configuration/vram-and-kv-pool.md#the-kv-pool).

**Expert pool.** The host RAM an expert model holds its experts in when the card
cannot hold them all: every expert outside the expert cache's fixed part, the
copies the LRU reads its misses from. See [host RAM](../configuration/host-ram.md).

**Extended shape.** The 27B's verify round at the window + 1 columns
a lane (9 to 16), at up to 4 lanes in a round of one shape, and at 15 drafts up
to 3 lanes beside lanes at the base shape in a *mixed round*: the second round
shape of a DFlash2 load past 7 drafts, on the *base shape*'s buffers. See
[speculative decoding](../concepts/speculative-decoding.md#past-seven-drafts-two-round-shapes).

**Family.** The architecture an artifact runs as (Qwen3.8-27B, Qwen3.8-Flash-Next,
Qwen-Image-2.1), read from the artifact's header. Several artifacts can share one
family. See [models and artifacts](../concepts/models-and-artifacts.md).

**Family name.** From 0.12.0, a model's own id that no catalog entry has, which
each of its files answers to: `qwen4-35b-a3b` loads the card's *class
default*, the NVFP4 file on a Blackwell card of 32 GB or more and the trellis
file on any other card of 12 GB or more, and a request naming it is served by whichever of
its files is loaded. See
[Qwen4-35B-A3B](../concepts/models-and-artifacts.md#qwen4-35b-a3b).

**Field.** One setting, named the same as a flag, an `IGNIS_*` variable and a file
key. See [configuration](../configuration/index.md).

**Fine-tune.** A catalog entry of a model family whose weights are another
party's post-training of the family's checkpoint: the same family under its own
served id, published under its own license. The abliterated variant and Swift
1.5 (`swift-1.5-27b`) are fine-tunes of the 27B. See
[fine-tunes](../guides/fine-tunes.md).

**Fixed draft.** The way the releases before 0.11.0 drafted for a request that
samples, and Flash-Next's MTP head, the 27B's and Qwen4-35B-A3B's DFlash2
always do: the drafter proposes its single best draft and the round takes it
with the model's probability of it. `--spec-draft-rule fixed` selects it for
the other two. See
[speculative decoding](../concepts/speculative-decoding.md#acceptance-under-sampling).

**Fixed part.** The part of an expert cache whose experts never move, kept for
the life of the load with no copy in RAM: the *pinned hot set*. See
[host RAM](../configuration/host-ram.md).

**Flash-Next.** Qwen3.8-Flash-Next, the 125B mixture-of-experts model with 6B
active parameters. See [models and artifacts](../concepts/models-and-artifacts.md).

**Generation cap.** The most a request may generate, reasoning included: its
`max_tokens`, or `--model-default-max-tokens`. See
[chat completions](../api/chat-completions.md).

**GPU generation.** The family of NVIDIA cards a card belongs to, read from its
compute capability at start: Ampere (RTX 30), Ada (RTX 40) or Blackwell (RTX 50,
RTX PRO). A catalog entry may state the oldest one it loads on, and an entry
newer than the card is refused `409 model_above_gpu_generation`. See
[Get a model](../guides/models.md#the-catalog).

**Group.** The section a field belongs to (`server`, `model`, `vram`, `reuse`,
`switch`, `spec`, `vision`, `media`, `download`, `ngram`, `kv_disk`). See
[configuration](../configuration/index.md).

**Hand-back.** Flash-Next's expert cache returning the staging
ring it was lent during decode, before every prefill (an overtaking prompt's
too) and every image encode: each pool evicts its least recently used experts
and copies the rest out of the ring. See [the staging ring lent](../configuration/vram-and-kv-pool.md#the-staging-ring-lent-to-the-expert-cache).

**Headroom.** The device memory a derived VRAM budget leaves to the desktop and
other programs (`--vram-headroom-bytes`, 1,536 MiB by default). See
[the VRAM plan](../concepts/vram-plan.md).

**hq-e8-2b.** The serving KV format: a compressed cache at 9,216 bytes per token on
the 27B, against 65,536 for BF16. See
[the KV cache and prompt reuse](../concepts/kv-cache-and-prompt-reuse.md).

**Idle unload.** Unloading a model after `--model-idle-unload` seconds with no
request, while the server stays up; the next request loads it again. See
[model switching and idle unload](../concepts/switching-and-idle-unload.md).

**Implicit switch.** A switch a request triggers by naming another known model in
`model`. It is controlled by `--switch-allow-implicit`. See
[model switching and idle unload](../concepts/switching-and-idle-unload.md).

**Interactive.** The default lane tag: a request from a person waiting on the
answer. It ranks above `agent`. See *Lane tag*.

**KV-disk.** The tier below KV-RAM: a file per evicted state, so a sequence resumes
where it stopped. On by default for Flash-Next. See
[KV-disk](../configuration/kv-disk.md) and
[the KV cache and prompt reuse](../concepts/kv-cache-and-prompt-reuse.md).

**KV page.** A fixed block of 64 tokens of key and value cache, the unit the KV
pool counts. See
[the KV cache and prompt reuse](../concepts/kv-cache-and-prompt-reuse.md).

**KV pool.** The device memory for KV pages, shared by all lanes. See
[the VRAM plan](../concepts/vram-plan.md) and
[VRAM budget and the KV pool](../configuration/vram-and-kv-pool.md).

**KV-RAM.** The host-RAM tier of pinned memory that holds evicted sequences and
retained state. It is held whole for the life of the load. See
[the KV cache and prompt reuse](../concepts/kv-cache-and-prompt-reuse.md).

**Lane.** A concurrent decode slot. A request holds one while it generates; the
27B has eight, Flash-Next 1 to 8. See
[how ignis serves a request](../concepts/how-ignis-serves.md).

**Lane tag.** A request's own statement of its class, `interactive` or `agent`,
carried in the `class` field or an `@<lane>` suffix on the model name. It drives
protection and eviction order. See
[how ignis serves a request](../concepts/how-ignis-serves.md).

**Last switch.** How the most recent switch or reload ended, kept on
`GET /v1/models`. See
[model switching and idle unload](../concepts/switching-and-idle-unload.md).

**Lending.** Flash-Next's staging ring held by the expert cache as
more slots of its pools while no prefill runs (`--vram-expert-lend`), and
handed back before the next prefill or image encode. See
[the staging ring lent](../configuration/vram-and-kv-pool.md#the-staging-ring-lent-to-the-expert-cache).

**Loop guard.** The task that scores a request's reasoning for repetition as it
streams, and takes a persistent loop back. See
[reasoning and the loop guard](../concepts/reasoning.md).

**LRU (expert cache).** The part of the expert cache whose experts move, replaced
least-recently-used, each with its copy in the expert pool
(`--vram-expert-lru-bytes`): the cache less its pinned hot set. Rebalancing and
lending act on it. See [host RAM](../configuration/host-ram.md).

**Mixed round.** A verify round of the 27B at 15 drafts whose
requests run at both round shapes: one to three at the *extended shape*, 16
columns each, beside one to six at the *base shape*, 8 columns each, 64 columns
at most. Only the shape policy `mixed` grants one (the `rtx5090` profile's on
the NVFP4 artifact; elsewhere `--spec-backend dflash2 --spec-draft-tokens 15
--spec-shape-policy mixed`), request by request, and
only at a mix whose graphs the load holds. See
[speculative decoding](../concepts/speculative-decoding.md#past-seven-drafts-two-round-shapes).

**MTP.** Multi-token prediction: a model's own draft head. The 27B's is in every
27B artifact and drafts in place of DFlash2: the default under `rtx-12gb`
and opt-in elsewhere (`--spec-backend mtp`), smaller
weights and no drafter window, for one more attention layer in every KV page.
Flash-Next's is shipped in a companion container, off on the RTX 5090 and on
under the `rtxpro6000` profile. See
[speculative decoding](../concepts/speculative-decoding.md).

**Nudge.** The sentence in the model's own voice that a rewind adds to the
reasoning before it goes on. See
[reasoning and the loop guard](../concepts/reasoning.md).

**Overtake.** Short prompts running their whole prompt in the
next prefill call at a chunk boundary of the prompt prefilling, which then
resumes where it stopped. See
[overtakes](../configuration/context-and-speculation.md#overtakes).

**Overtake share.** The part of a prompt's prefill time overtakes may take
from it (`--model-overtake-share`), 25% by default; 0 is none. See
[overtakes](../configuration/context-and-speculation.md#overtakes).

**Pending token.** The token a sequence has drawn and not yet sent: the next
round's anchor. A prompt's first token is one, and it is sent as soon as the
prompt's prefill ends, before any decode round. See
[how ignis serves a request](../concepts/how-ignis-serves.md).

**Pinned hot set.** The expert cache's fixed part: the calibration-hottest
experts, kept in the expert cache for the life of the load with no copy in RAM.
One setting sizes it: its own bytes (`--vram-pinned-expert-bytes`), or the LRU's,
the fixed part taking the rest (`--vram-expert-lru-bytes`). See
[host RAM](../configuration/host-ram.md) and [profiles](../concepts/profiles.md).

**Prefill.** Reading the prompt through the model once to fill its KV and state and
draw the first token. See
[how ignis serves a request](../concepts/how-ignis-serves.md).

**Prefill lane.** The single slot where one prompt prefills at a time; others queue
behind it, and a short one may overtake it at a chunk boundary
(*Overtake*). See [how ignis serves a request](../concepts/how-ignis-serves.md).

**Prefix reuse.** Skipping the prefill of a prompt head an earlier request already
read, by resuming from retained state that matches by content. See
[the KV cache and prompt reuse](../concepts/kv-cache-and-prompt-reuse.md).

**Profile.** A named bundle of hardware-shaped defaults, below the config file and
above the built-in defaults: `rtx-12gb`, `rtx-16gb`, `rtx-24gb`,
`rtx5090`, `rtxpro6000` and `dgx-spark` are built in, one for each card class, and `auto`
picks the card's. See [profiles](../concepts/profiles.md).

**Prompt checkpoint.** The whole state of a request at its generation opener, kept
after it ends so the next turn resumes there. See
[the KV cache and prompt reuse](../concepts/kv-cache-and-prompt-reuse.md).

**Provenance sidecar.** See *Sidecar*.

**Reasoning.** The model's thinking, written between `<think>` and `</think>` and
returned as `reasoning_content`. See
[reasoning and the loop guard](../concepts/reasoning.md).

**Rebalancing.** The expert cache's pools, one per K class, sharing
its bytes as the decode traffic does: every few rounds an extent of one pool's
slots moves from its donor class to the recipient, the class whose missed
experts it would save the most bytes of. See
[the expert cache's split](../configuration/vram-and-kv-pool.md#the-expert-caches-split).

**Restore floor.** The prompt tokens a match in a lower tier must reuse beyond the
best match above it to be worth the crossing. See
[the KV cache and prompt reuse](../concepts/kv-cache-and-prompt-reuse.md).

**Retained prefix.** A shared prefix, ending at the system and tools block, kept
alive with no request holding it so the next subagent can claim it. See
[the KV cache and prompt reuse](../concepts/kv-cache-and-prompt-reuse.md).

**Retained slot.** A place reserved at load for one image of mutable state, on the
device or in pinned host memory. See
[the KV cache and prompt reuse](../concepts/kv-cache-and-prompt-reuse.md).

**Retained state.** Prompt checkpoints and retained prefixes: state no live request
needs, first to go for the room it holds. See
[the KV cache and prompt reuse](../concepts/kv-cache-and-prompt-reuse.md).

**Rewind.** The loop guard's action: cancel the request and continue it from the
text before the loop, with a nudge. See
[reasoning and the loop guard](../concepts/reasoning.md).

**Round shape.** The columns a lane and the most lanes of a 27B verify round:
the *base shape*, or on a DFlash2 load past 7 drafts the *extended
shape*, which the *shape rule* and the *shape policy* choose for each of a
round's lanes; the policies `aggregate` and `all` give all of a round's lanes
one shape. See
[speculative decoding](../concepts/speculative-decoding.md#past-seven-drafts-two-round-shapes).

**Row budget.** The most rows one Flash-Next MTP verify round may take across all
lanes (`--spec-draft-rows`, 8 by default). See
[speculative decoding](../concepts/speculative-decoding.md).

**Sampled draft.** A way for the 27B's DFlash2 and Qwen4-35B-A3B's MTP head to
draft for a request that samples (`--spec-draft-rule sampled`): the drafter draws each draft
from its own distribution and the round takes it by the ratio of the model's
probability to the drafter's, so the text keeps the model's distribution. See
[speculative decoding](../concepts/speculative-decoding.md#acceptance-under-sampling).

**Shape policy.** On a DFlash2 load past 7 drafts, how a verify
round's lanes take their shapes from what its requests ask
(`--spec-shape-policy`): `aggregate`, the default on every profile but
`rtx5090`, a round of 1 to 4 lanes
extended when the drafts the asking requests are expected to take past position
7 exceed what the wider round costs every request in it, from each request's own
recent rounds; `all`, extended only when every request asks, so no request pays
for another; `mixed`, each asking request of 2 to 7 granted the extended shape on
its own when its expected gain beats what its columns cost every request, so a
round may mix both shapes (at 15 drafts, on either artifact; elsewhere it runs
`aggregate`), the `rtx5090` profile's default on the NVFP4 artifact. A request
alone runs at the shape
it asks under each. See
[speculative decoding](../concepts/speculative-decoding.md#past-seven-drafts-two-round-shapes).

**Shape rule.** On a DFlash2 load past 7 drafts, what each request
asks of its next verify round from its own earlier rounds: the *extended shape*
after a base round that took all 7 drafts, while its extended rounds take 6 or
more (`--spec-shape-enter-accepted`, `--spec-shape-stay-accepted`), the *base
shape* otherwise. The *shape policy* turns a round's asks into each request's
shape. See
[speculative decoding](../concepts/speculative-decoding.md#past-seven-drafts-two-round-shapes).

**Shortfall.** On an expert model, the bytes by which every expert and one full
sequence at the context given pass the VRAM budget: what the *context priority*
splits between the context and the experts. See
[the VRAM plan](../concepts/vram-plan.md#context-or-experts).

**Scope.** A model family's own section of a field: `qwen38` for the 27B,
`qwen38flashnext` for Flash-Next. A value in a scope wins over the general one
for that family. See [configuration](../configuration/index.md).

**Served id.** The name a client puts in `model` and `GET /v1/models` reports:
the id of the catalog entry that loaded, whichever id named it (an *alias* or a
*family name*). It tells artifacts of one family apart. See
[models and artifacts](../concepts/models-and-artifacts.md).

**Sidecar.** The file beside an artifact (`.graft.json` or `.conversion.json`) that
records its provenance, checked at load. See
[models and artifacts](../concepts/models-and-artifacts.md).

**Solo width.** The prefill chunk a prompt takes while no lane is decoding
(`--model-prefill-chunk-solo`), at least the prefill chunk and planned at load
beside it. "Solo" names the absence of decoding lanes, not of users. See
[the solo width](../configuration/context-and-speculation.md#the-solo-width).

**Speculation.** Drafting tokens ahead and verifying them in one pass, so a round
can yield several tokens. See
[speculative decoding](../concepts/speculative-decoding.md).

**Staging ring.** The VRAM plan's `prefill_staging` line on Flash-Next when the
experts stream from RAM: two layers of the experts outside the cache's fixed
part, which a prefill's misses pass through and an image encode also uses.
It is lent to the expert cache between prefills (lending). See
[the staging ring lent](../configuration/vram-and-kv-pool.md#the-staging-ring-lent-to-the-expert-cache).

**Switch.** Replacing the loaded model with another, as a full reload, without
restarting the server. See
[model switching and idle unload](../concepts/switching-and-idle-unload.md).

**Thinking budget.** The most reasoning tokens before the server forces the close
(`--model-thinking-budget`, 32,768 by default). See
[reasoning and the loop guard](../concepts/reasoning.md).

**TTFT.** Time to first token: how long a request waits before the first token.
Prefix reuse and the decode share both move it. See
[the KV cache and prompt reuse](../concepts/kv-cache-and-prompt-reuse.md).

**Verify round.** A decode round in which each lane carries its anchor and drafts and
the model checks them all in one traversal. See
[speculative decoding](../concepts/speculative-decoding.md).

**VRAM budget.** The device memory the whole process may hold, weights included:
the free memory at start minus the headroom, or a named figure. See
[the VRAM plan](../concepts/vram-plan.md).

**VRAM plan.** The layout of every byte of the budget, decided and printed at load;
nothing is allocated on the device while serving. See
[the VRAM plan](../concepts/vram-plan.md).

**WDDM.** The Windows display driver model, which pages device allocations to system
RAM instead of failing them. See [the VRAM plan](../concepts/vram-plan.md).

**YaRN.** The rope-scaling method that stretches the checkpoint's trained 262,144
positions to a longer context; chosen by `auto` from `--model-max-context`. See
[context, KV and speculation](../configuration/context-and-speculation.md).
