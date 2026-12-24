---
title: "The VRAM plan"
description: "How a load decides every byte of device memory before the first request, why a start is refused instead of running out of memory later, and what Windows does differently."
sidebar:
  order: 4
---

When the server loads a model it does not allocate as it goes. It first works
out, from the card's free memory, how every byte of VRAM will be used, prints
that plan, and reserves it. Nothing is allocated on the device while requests
are served. This page explains the plan, what it counts, and why a start is
refused rather than started and left to fail
([ADR 0030](../../adr/0030-device-memory-reserved-at-load.md)).

## The budget

The plan starts from a **VRAM budget**: the device memory the whole ignis
process may hold, weights included, which is the figure Task Manager shows for
the process. It is either named (`--vram-budget-bytes`) or derived:

```text
budget = device memory free at start  -  headroom
```

The **headroom** (`--vram-headroom-bytes`, 1,536 MiB by default) is what the
plan leaves to everything else on the card: the desktop, a browser, other
programs. Because the budget is derived from free memory, whatever the desktop
already holds is counted out before the plan begins, and the same flags can give
a smaller plan on a busier machine.

## What the plan counts

The plan carves the budget into lines, in a fixed order, and prints them as the
`ignis.runtime.vram_plan` event (`ignis.runtime.flash_next_plan` for
Flash-Next and Qwen4-35B-A3B, whose `model` field names which). The lines
include:

- the **weights** (the 27B's vision tower among them only under
  `--vision-residency device`);
- **workspaces**: the prefill scratch, sized for the wider of
  `--model-prefill-chunk` and
  [the solo width](../configuration/context-and-speculation.md#the-solo-width),
  or for the prefill chunk alone on an expert model under
  [the solo read's loan](../configuration/vram-and-kv-pool.md#the-solo-reads-loan),
  whose expert cache holds what the solo width adds and lends it to each read
  that needs it, and
  for the prefill routes the load runs (the dense prefill and ignis's gated
  delta net prefill hold less of it than the fused prefill and the vendored
  kernels; on Qwen4-35B-A3B, it also holds the routed experts' prepared prompt
  inputs, an FP16 row for each of a chunk's tokens' 8 experts: 64 MiB at its
  2,048-token chunk, and under
  [`--model-prefill-dense-activations fp8`](../configuration/context-and-speculation.md)
  (the trellis file's default on an RTX 30 or RTX 40 card)
  a chunk's activations in FP8 at its widest input: 8.4 MB at 2,048 tokens, and when
  they run INT8 by INT8 the integer GEMM's split workspace beside them, 128 KiB an SM:
  22.3 MB on the RTX 5090, 4.7 MB on a 36-SM card, which the shared expert's own
  workspace holds once more, and the INT8 copy of the matrix a call
  multiplies by, converted by the call itself: 16.8 MB, the largest matrix's, and
  3.2 MB for the shared expert's three); with vision on, the image encoder's workspace shares it and the line is the larger
  of the two (under `--vision-residency host` the encoder's share includes the
  slots its weights are copied through,
  [Vision](../configuration/vision.md#where-the-vision-tower-and-the-embedding-pool-live));
- on the 27B's 16 GB trellis entries, the **trellis workspace** its matrices
  share and, when the load runs the dense prefill (`--model-prefill-linear
  int8`, the default on an RTX 30 or RTX 40 card), the **dense prefill buffer** (`trellis_dense`): the largest matrix
  decoded to INT8, 89 MB, which every matrix of a prefill chunk is decoded into
  in turn, so it costs the KV pool about that much and no more;
- on Qwen4-35B-A3B where the hyper-connection mixes read the
  prompt INT8 by INT8 (by default on an RTX 30 or RTX 40 card, whatever the
  dense products take, and under
  [`--model-prefill-hc-activations int8`](../configuration/context-and-speculation.md)
  on any card), the same line, `trellis_dense`, holds the **INT8 copies** of
  the mixes, converted once at load: 0.34 GB (`bf16` there gives it back).
  They are held beside the
  8-bit weights the decode and verify rounds keep reading, so the KV pool and
  the expert cache have that much less (the start's
  `ignis.runtime.flash_next_plan` line gives them as `trellis_dense_bytes`).
  The dense prompt matrices and the shared experts, when they run INT8 by INT8
  ([`--model-prefill-dense-format int8`](../configuration/context-and-speculation.md),
  or `auto` on an RTX 30 or RTX 40 card, with 8-bit prompt activations on),
  take nothing on this line: each call converts the copy it multiplies by
  into the workspaces above;
- on Windows, on the 27B's NVFP4 entries on an RTX 50 or RTX PRO
  card, the **TMA descriptor slots** (`tma_descriptors`): 512 bytes for each of a prompt
  chunk's matrix products (247 on the 27B) at every chunk width from 1,024
  tokens up to the wider of `--model-prefill-chunk` and the solo width, in
  steps of 256: 0.6 MB at a 2,048-token chunk, 3.7 MB at 8,192. They keep each
  product's tensor maps on the device instead of allocating and copying them
  before every product, so the first request after a load
  allocates nothing a later one does not
  ([ADR 0030](../../adr/0030-device-memory-reserved-at-load.md)).
  0 on Linux, which passes the maps by value, on every
  other entry and card, and below a 1,024-token chunk;
- the **lane state** of every decode lane (on the 27B, about 144 MiB per lane
  for the linear-attention layers);
- the **decode and drafter graphs**' staging buffers;
- on a 27B DFlash2 load of either artifact at 15 drafts that
  asks for mixed rounds (rounds whose lanes take both
  [round shapes](speculative-decoding.md#past-seven-drafts-two-round-shapes);
  `--spec-shape-policy mixed` asks, which the `rtx5090` profile gives on the NVFP4 artifact, or the measurement switch
  `IGNIS_MIXED_ROUNDS=1`, [Testing](../contributing/testing.md)), the **mixed rounds' graphs**
  (`mixed_graphs`): a verify graph and a drafter graph for each mix of extended
  and base lanes the load's lanes and its pool hold (a mix of `w` extended
  lanes beside `n` base lanes takes `2w + n` of the pool's slots, the lanes'
  and the device retained slots'): all twelve at 8 lanes at what the RTX 5090
  measured their captures to take, 66 MiB (at most 118 KV pages) on the NVFP4
  artifact and 70 MiB (125) on the trellis artifact, and 5 MiB less a mix
  fewer, in 2 MiB pages. 0 on every other load. The driver keeps their pages once the load
  is gone, so a reload adds them back as it adds back the CUDA context
  ([ADR 0106](../../adr/0106-the-27bs-dflash2-verify-round-may-carry-lanes-of-both-shapes-and-a-mixed-round-is-held-to-its-base-rounds-numerical-class.md));
- on a Qwen4-35B-A3B load whose drafter
  [verifies the drafts that pay](speculative-decoding.md#qwen4-35b-a3bs-two-drafters)
  (DFlash2, or the MTP head on its draft vocabulary), the **draft length's
  graphs** (`draft_length_graphs`): a verify graph pair for each window
  narrower than a round's own, at each lane count, in 2 MiB pages, what the
  RTX 5090 measured them to take or a little more: under DFlash2 2.8 MiB a
  window and 0.2 MiB a verified row, 30 MiB at 7 drafts and 8 lanes at the
  default 8 rows and 192 MiB at `--spec-draft-rows 32` (184 measured); under
  the head 3 MiB a window, 6 MiB at 2 drafts, what it measured. 0 on every
  other load;
- on Flash-Next and Qwen4-35B-A3B, the **prompt chunk graphs**
  (`prefill_graphs`): a prompt chunk with no image runs its layers as one
  captured graph, the same kernels on the same arguments without a launch
  between each, so the same tokens sooner. While the card runs
  one chunk of a long prompt, the host readies the next chunk's graph, so the
  card goes from one chunk to the next without waiting for it. The chunk
  readied is the one the scheduler sends next: under the adaptive solo width
  its next width, cut where its job is, so a read whose spans widen still
  finds each span's graph ready. A chunk no graph was readied for (a prompt's
  first, one after another request's) takes a kept graph of its shape,
  updated for it, or, at the load's widest chunk, one made for it, and any
  other chunk of a shape no kept graph has runs kernel by kernel, as before
  (`ignis_prefill_chunks_total` counts the
  chunks run each way, `ignis_prefill_graph_ahead_total` the graphs readied
  ahead, `ignis_prefill_graph_host_seconds_total` the host's time taking them,
  and `ignis_prefill_graph_exec_bytes` their planned memory,
  [Metrics](../reference/metrics.md)). The load keeps at most two graphs,
  the running one, which the next chunk of its shape finds updated for it,
  and one other, planned at 12 MiB each, 24 MiB, where on the RTX 5090
  Qwen4-35B-A3B's two took 10 to 16 MiB at the 2,048-token chunk; the graphs
  alive at once stay within the 24 MiB, so a chunk whose graph would not fit beside the running
  one runs kernel by kernel, and the chunk after it finds its graph ready.
  From 0.12.2 what the graphs take of the 24 MiB is all their kernels times
  `vram.prefill_graph_node_bytes` (`--vram-prefill-graph-node-bytes`, 2,400
  bytes by default) and one margin, `vram.prefill_graph_margin_bytes`
  (`--vram-prefill-graph-margin-bytes`, 9 MiB by default), in whole 2 MiB
  pages, so the
  same load runs the same chunks as graphs at every start; by default two
  graphs fit at 6,553 kernels in all. A graph's kernels grow with its chunk
  and, in steps, with the context. Of Qwen4-35B-A3B's, two at 2,048-token
  chunks fit, and so do two at 4,096 (on the NVFP4 file up to about 450,000
  tokens of context), one at 4,096 beside one at 12,288 early in a prompt, and
  two at 8,192 up to about 139,000 tokens of context on the trellis file and
  65,000 on the NVFP4 file. Two at 12,288 or more do not, nor one at 8,192
  beside a wider one, nor one at 16,384 beside one at 4,096 or, on
  the NVFP4 file or once it ends at 32,768 tokens or later, beside one at 2,048: there
  the first chunk of a new shape runs kernel by kernel. Chunks that wide come
  from the [solo width](../configuration/context-and-speculation.md#qwen4-35b-a3bs-auto)
  where experts are in host memory, as under `rtx-16gb`. Flash-Next's two at
  8,192, its chunk under `rtx5090` and `rtxpro6000`, do not fit either,
  by a count from the code, not a run. 0.12.1
  counts what the card's free memory loses while a graph is made, which other
  programs move, and may run one more chunk of every prompt kernel by kernel
  from one start to the next. A card without the free memory for a second graph
  runs that chunk kernel by kernel.
  The line's two factors are fields: `vram.prefill_graph_slots`
  (`--vram-prefill-graph-slots`, 1 or 2, 2 by default) the graphs kept and
  `vram.prefill_graph_exec_bytes` (`--vram-prefill-graph-exec-bytes`, 12 MiB
  by default) each one's planned bytes, the line their product in whole
  2 MiB pages. A load of Qwen4-35B-A3B that drafts with DFlash2
  has the line too: the chunks its drafter's window keeps nothing of, all but the last ones
  before the prompt's end and before each point its state is kept at for reuse,
  run as graphs, and those last ones kernel by kernel. 0 on the 27B;
- the **drafter**, when one is loaded: DFlash2's weights, its window in every
  lane and retained slot (40 MiB each) and its round, or the 27B's MTP head's
  weights (0.45 GB), one call over the widest round in the decode graph's line,
  one call of a prefill chunk's in the workspace, and about 10 KB a lane and a
  retained slot (under `hq-e8-2b`, the head's share of the residual window
  too). Under the MTP head every KV page holds one more attention layer, so the
  pool's bytes buy about 6% fewer tokens
  ([the 27B's two drafters](speculative-decoding.md#the-27bs-two-drafters));
- the **retained slots** that live on the device (none by default, two for
  the 27B under `rtx-24gb`, with prompt reuse on; the event's `retained_device_slots` counts them
  and `retained_slots_bytes` is their line) and, under
  the compressed KV format, the residual window of every lane and slot;
- the **media embedding** pool for images (0 under `--vision-residency host`,
  which keeps it in pinned host RAM);
- the **CUDA context**, measured on the card when the first load
  creates it ([Every byte planned at load](../why-ignis/every-byte-planned.md#how-it-works));
- the **KV pool**, which takes whatever is left on the 27B, or is reserved first
  on a Flash-Next that streams its experts.

On Flash-Next a few more lines appear: the **expert cache** (what the KV pool
leaves, with a warning below its 12 GiB floor, a fixed part and an LRU
([host RAM](../configuration/host-ram.md#host-ram-for-flash-next)); its split among the K classes
follows the decode traffic inside the line,
[the expert cache's split](../configuration/vram-and-kv-pool.md#the-expert-caches-split)),
the **prefill staging** ring and the residency tables. The ring holds two
layers of the experts outside the fixed part, which never pass through it, so
a larger fixed part leaves the cache the ring's difference. The ring's
bytes serve the expert cache too while no prefill runs, and go back before the
next prefill or image encode: one line, used twice
([the staging ring lent](../configuration/vram-and-kv-pool.md#the-staging-ring-lent-to-the-expert-cache)).
Qwen4-35B-A3B has the same lines. The start's
`ignis.runtime.flash_next_plan` line also names the experts' format,
`expert_format` (`trellis` or `nvfp4`, as the file stores them), and the bytes
they all take in it, `expert_bytes`, beside `expert_cache_bytes`, what of them
the card holds. A set of experts that fits whole
is kept whole in VRAM however small it is: its floor, 3.5 GiB, holds only for a cache that leaves some of them in host RAM. Its
[DFlash2 drafter](speculative-decoding.md#qwen4-35b-a3bs-two-drafters), when you
choose it, adds its weights (about 0.22 GB) to the weights line, its round to
the `drafter_round` line, a verify round and its taps' scratch to theirs, and
its window (10 MiB a lane and device retained slot) to the lanes' state, each
sized from the drafter's own file, and the graphs of its narrower rounds to
`draft_length_graphs`; the start's `ignis.runtime.flash_next_plan`
line names it (`speculation`) with `drafter_weights_bytes`,
`drafter_window_bytes`, `drafter_round_bytes` and `draft_length_graphs_bytes`
(and every load's `prefill_graphs_bytes`).
The KV pool, the remainder there, shrinks by those bytes and no more: about
0.45 GB at the `rtx5090` profile's eight lanes, 3.8% of the pool on a 28 GiB
budget.
The pool policy, resident or offloaded, is chosen by whether every
weight fits on the device ([the KV cache](kv-cache-and-prompt-reuse.md),
[VRAM budget and the KV pool](../configuration/vram-and-kv-pool.md)). Where
every expert and the context the profile or the default gave do not fit
together, `vram.context_priority` decides which gives way
([context or experts](#context-or-experts)); a context you name is planned as
given.
A file whose routed experts are NVFP4 plans them as a trellis
file plans its own: those the card cannot hold stay in host memory, a fixed
part and an LRU in the cache, the ring two layers of the NVFP4 records outside
the fixed part, and they pay their share of the shortfall as the priority
says. Their cache has the family's floor, the trellis file's; below it the
start warns as any expert model's does.
NVFP4 experts need a Blackwell card: on any other the start is refused, naming
the card and its generation.

Because the KV pool is the remainder, it is the line that moves when something
else changes. Raising `--model-max-context`, turning vision on, adding lanes or
a draft head, or a busier desktop all come out of the pool, and the pool's size
in pages and tokens is printed in the same event. `make config` prints the plan
a start will use before it runs.

On the RTX 5090 profile the 27B asks for 1,048,576 tokens, the most its
attention serves (917,504 was the most the plan held on
2026-10-21, when 950,272 was refused by 59 MB:
[finding](../../findings/2026-10-21-prefill-attention-without-prompt-planes.md)),
and it holds them with vision and DFlash2 on where the card has the free
memory it needs at start; with less a start adapts the context, keeping the
largest step whose pool also holds a second request's 65,536 tokens
([the profile's figures](profiles.md#rtx5090)). The 27B holds its exception
tensors in FP8 on the RTX 50 and RTX PRO cards
([`model.exception_weights`](../reference/configuration.md#modelexception_weights)), and its plan
needs 534.3 MB less than with BF16. On
2026-11-18, at 917,504 tokens and with 28,549 MiB free at start, the FP8 load
kept them and a BF16 one adapted to 786,432 ([the finding](../../findings/2026-11-18-the-27bs-fp8-exception-weights-at-their-served-shape-on-the-rtx-5090.md)).
That is the plan working as intended: the context is sized to the card, not
guessed.

### Context or experts

On Qwen4-35B-A3B and Flash-Next the fastest plan holds every routed expert on
the card beside one full sequence: no expert is ever read from host memory.
Where the budget holds both only at a shorter context than the profile or the
default gave, the bytes missing, the shortfall, are paid by the context, by
the experts or by both, as
[`vram.context_priority`](../reference/configuration.md#vramcontext_priority),
0 to 100, says:

- the context pays 100 less the priority, in percent of the shortfall: the
  load lowers it by `model.adapt_context_step` (65,536 tokens), by the fewest
  steps that save that share, never below one step;
- the experts pay the rest: the plan leaves that many of their bytes in host
  memory, and the expert cache streams them from there.

At 0 the context goes down until every expert fits, or to its last step, the
experts paying whatever is still missing; at 100, the setting's default, the
context never moves and the experts pay it all, below the expert cache's floor
too, with a warning
([the KV pool](../configuration/vram-and-kv-pool.md#the-kv-pool)). The `rtx5090` and `rtxpro6000`
profiles give Qwen4-35B-A3B 0, so its experts stay on the card, and
Flash-Next 100, so its context stays as the profile names it
([profiles](profiles.md)).

A context you set (`--model-max-context`) or a KV pool you or the profile
size (`--vram-kv-pool-bytes`) is never lowered: beside either the priority is
ignored, and the start says which in `context_priority_ignored`. `rtx-12gb`
sizes Qwen4-35B-A3B's pool in tokens, so there the priority does nothing. The
start's `ignis.runtime.flash_next_plan` line names the context configured
(`max_context_configured`) and the one kept (`max_context`), the priority
(`context_priority`), the step taken (`adapted`) and the experts' bytes left
in host memory (`experts_offloaded_bytes`); `ignis.model.loaded` names the
context configured, the priority, those bytes and the prefill staging ring the
load reserved (`prefill_staging_bytes`) beside the context the load runs, and
`GET /v1/config` the same as the plan line in its `plan`
([the API](../api/index.md)).

State kept from a load at another context is resumed or refused by name,
never misread: a KV-disk file is read where the rotary table is the same,
which Qwen4-35B-A3B's is at every step, and refused where it moved, as
Flash-Next's does with its context, its prompt then computed again; and a
conversation longer than the context kept is refused as any other over the
limit.

### What the 27B's drafter holds

The same 27B load under its two drafters and with no speculation, read off the
three plans on the RTX 5090 on 2026-11-15, the profile then at 917,504 tokens
(vision on, as every profile turns it on;
[finding](../../findings/2026-11-15-the-27bs-mtp-head-measured-on-the-rtx-5090.md)):

| | NVFP4, `rtx5090`, 8 lanes | 16 GB artifact, `rtx-16gb`, 2 lanes, 13 GiB budget |
|---|---:|---:|
| weights: DFlash2's 1,083 MB against the head's 451 MB | -631.6 MB | -631.6 MB |
| drafter window in the lanes' state (40 MiB a lane) | -335.5 MB | -83.9 MB |
| drafter round | -78.0 MB | -44.7 MB |
| workspace | 0 | -52.4 MB |
| decode graph, the head's residual window | +37.7 MB | +9.4 MB |
| **MTP against DFlash2, outside the KV pool** | **-1.01 GB** | **-0.80 GB** |
| MTP against no speculation, outside the KV pool | +0.71 GB | +0.56 GB |
| KV pool tokens: MTP, DFlash2, none | 1,039,040; 988,544; 1,182,336 | 232,320; 161,664; 307,200 |
| context loaded: MTP, DFlash2, none | 917,504 each | 131,072; 65,536; 262,144 |

The workspace is one arena for the prefill's scratch and the image encoder's:
on the NVFP4 load at 2,048-token chunks the encoder's share sizes it under all
three, and on the 16 GB load at 1,024-token chunks the prefill's does, where
DFlash2's taps add 92 MB to it and the head 40 MB. The head's layer in every
KV page costs the pool 6% of its tokens beside that, and an MTP load keeps a
page a lane back for the holders of shared prefixes. Read under WDDM's own
counter right after load, every one of these loads held less than its plan.

## Why refuse instead of run

A budget that cannot hold the minimum refuses the start. The minimum is the
weights, the workspaces, every lane, every device retained slot, and one
sequence at the maximum context with a KV page per retained slot beside it. The
refusal names the shortfall and the flags that lower it (a smaller
`--model-max-context`, `--model-prefill-chunk`, `--vram-kv-pool-bytes` or
`--vram-headroom-bytes`).

The alternative is to start and fail later, and the failure would be at the
worst time. Before the plan existed, a default start serving four parallel agent
conversations grew the process by 2,734 MiB in 14 minutes, because requests
allocated device memory as they went and each prefix publish allocated its own
228 MiB image. After it, the same kind of run grew the process by 6 MiB in
24.5 minutes, and the printed plan matched the OS's figure to within 16 MiB
(README, measured on a 5090). A refused start costs a message at load; an
allocation that fails or pages at minute forty costs a request.

The same rule applies to host memory. A text model also plans its pinned host
RAM and refuses the load, in GiB, with how far short it fell and the line to
shrink, before anything is pinned
([host RAM](../configuration/host-ram.md)).

## Windows and WDDM

On Windows, the display driver model (WDDM) does not fail an allocation when
the card is full. It pages device allocations out to system RAM instead, which
Task Manager shows as "Shared GPU memory". The process keeps running, and every
step it takes slows, erratically. `cudaMemGetInfo` cannot see it. Other systems
simply fail the allocation.

Two things follow:

- **The headroom is what keeps the model on the card.** The desktop's own GPU
  clients (a browser drawing a page, for example) allocate as they run. In a
  measurement on a 5090 driving a Windows desktop, a 1 GiB headroom let a
  browser push WDDM into paging the model out: Flash-Next decoded at
  4.6 tokens per second and the 27B at about 40. At 1.5 GiB neither model moved,
  which is why the default is 1,536 MiB
  ([finding](../../findings/2026-10-09-vram-headroom-wddm-paging.md)). The
  27B's RTX 5090 profile lowers its own headroom to 1,200 MiB to fit vision and
  its context, a trade that profile measured
  ([profiles](profiles.md)).
- **Oversubscription is refused unless asked for.** A plan that needs more than
  is free is a refusal. `--vram-allow-oversubscription` lets a start proceed
  with an explicit `--vram-budget-bytes` above free memory, with a warning; on
  Windows that means paging, and the slowdown is the price.

A nonzero "Shared GPU memory" is not always paging. The KV-RAM arena
(`--reuse-kv-host-pool-bytes`) is pinned host memory held whole for the life of
the load, and it is the figure Windows reports as shared GPU memory
([context, KV and speculation](../configuration/context-and-speculation.md)).

## Seeing the plan

- The `ignis.runtime.vram_plan` log event, with the pool policy
  (`kv_pool_policy`), `kv_pool_pages` and `kv_pool_tokens`, and
  `kv_holder_pages`: on the 27B's MTP load, the pages of the pool admission
  keeps back for the head's holders, a page a lane and a page a retained slot
  (0 on every other load). Each holder of a shared prefix keeps its own copy
  of the prefix's last page there; the plan holds those pages beside one
  context and a page per retained slot, so requests are admitted against the
  pool less them and the pool is never short of a page they asked for.
- The Playground's Monitor shows the plan beside what is in use
  ([the Playground](../playground/index.md)).
- Prometheus gauges carry the plan lines, the KV pool and KV-RAM; they read zero
  while no model is loaded ([telemetry](../guides/telemetry.md)).
- With the image model loaded the same gauges carry its plan:
  `ignis_vram_reserved_bytes` has its weights as `weights`, the one arena its
  calls share as `workspace` and its condition budget as `condition_budget`
  (0 on a text load), `ignis_kv_pool_pages` reads 0, since it has no KV pool,
  and `ignis_condition_budget_used_bytes` reads what its jobs hold of that
  budget ([Metrics](../reference/metrics.md)).
