---
title: "Every byte planned at load"
description: "The server reserves and prints its whole VRAM plan before the first request, and refuses a start it cannot hold instead of failing at minute forty."
sidebar:
  order: 7
---

The usual way a serving process dies is a late allocation: a long prompt, a
ninth image, a burst of subagents, and some request at minute forty asks for
memory that is no longer there. ignis decides every byte at load. It reserves
the plan, prints it, and allocates nothing afterwards. In a replayed trace of
287 requests the process grew **6 MiB over 24.5 minutes**, where the run
before the plan grew 2,734 MiB in 14 minutes. A start that cannot hold its
minimum is refused, with the shortfall named.

## How it works

The load takes a budget: the device memory free at start minus a headroom
(1,536 MiB by default), or an explicit `vram.budget_bytes`. It carves that
budget in a fixed order into named lines: weights, workspace, lane state,
retained slots, media embedding, the CUDA context, the verify round, the
decode graph, the drafter round, residual and sampling buffers. Whatever is
left becomes the KV pool. Requests then allocate no device memory as they go,
and a retained-state capture that finds no slot is skipped, not served with a
fresh allocation ([ADR 0030](../../adr/0030-device-memory-reserved-at-load.md)).

The CUDA context's line is measured on the card at the start: the
first load reads the free memory just before and after it creates the
context, and the plan charges the difference, what the context takes on this
card and this OS.
A reading that fails falls back to the 452,595,712 bytes measured on
an RTX 5090 under Windows, with a WARN
([troubleshooting](../troubleshooting.md#warn-ignisruntimecuda_context_fallback)).
A later load in the same process, a model switch or the reload after an idle
unload, adds back what the process already holds: the driver's own figure
for the process where it reports one (native Linux), so the reload plans the
pool its cold start planned, and elsewhere (Windows, WSL) the context and what
the 27B's loads are known to leave, so the reload plans on no more than the
memory actually free
([ADR 0092](../../adr/0092-the-cuda-context-is-measured-when-it-is-made-and-a-reload-adds-back-what-the-driver-reports.md)).
The 27B's share is what it leaves on an RTX 50 or RTX PRO card, whose decode
graphs hold no copies, by the decode lanes the load ran: 56 MiB at eight
lanes, about 8 MiB at one, 14 MiB at two (the `rtx-16gb` profile's) and 26 MiB
at four to seven, and about 8 MiB at any lanes with the MTP head (the
`rtx-12gb` profile's drafter). From 0.11.3 a load below eight lanes adds back its own
lanes' share; 0.11.2 added back eight lanes' share at any lanes, up to 50 MB
more than the process held. Where the graphs
still copy (an RTX 30 or RTX 40 card, or `IGNIS_DECODE_GRAPH_COPIES=1`) the
process holds 24 MiB more than that, so a reload there plans about 0.3% fewer
KV pages than its cold start did. A load past 7 drafts leaves more beside it,
its [extended round shape](../concepts/speculative-decoding.md#past-seven-drafts-two-round-shapes)'s
state, 2 to 18 MiB by that shape's lanes, and the share added back holds
that too.

The 27B adapts before it refuses. When the plan cannot hold what its profile
asks for in the memory the start finds free, the load lowers the values one at
a time and plans again: the drafter's head first, then the context in steps,
then the lanes. A value you name yourself never adapts, and `GET /v1/models`
lists every step in `adapted`
([when a profile does not fit](../concepts/profiles.md#when-a-profile-does-not-fit)).
A budget that cannot hold the minimum even then refuses the start: weights,
workspaces, every lane, every device retained slot, one sequence at the
maximum context and a page per retained slot. The refusal names the shortfall
and the flags that lower it. Pinned host memory is planned the same way and refused in GiB before
anything is pinned.

On Windows the plan matters twice. The display driver pages device memory out
to system RAM instead of failing an allocation, so unplanned growth is a silent
slowdown, not an error. At a 1 GiB headroom a browser drawing a page was enough
to page the model out. The default 1.5 GiB leaves it alone.

Version 0.7.3 handed memory back to the pool. The prefill attention no longer
expands prompt planes (up to 1.02 GB), and the 27B's 1.35 GB token embedding
lives in mapped host memory at about 1 us per prompt token. Both are in the plan,
so both show as a larger KV pool.

The budget, line by line, and why a refusal beats a run:
[The VRAM plan](../concepts/vram-plan.md).

![The VRAM plan of a 27B load, as the Monitor draws it](../images/playground/monitor-vram.png)

## The numbers

| Figure | Measured on | Source |
|---|---|---|
| Growth **+2,734 MiB** in 14.1 min (55 requests) without the plan, **+6 MiB** in 24.5 min (287 requests) with it | RTX 5090, hq-e8-2b, DFlash2 with 7 drafts, vision on, 262,144 context, prompt reuse, 8 GiB KV-RAM; a replayed trace plus four parallel agent conversations of 50K-87K tokens | [VRAM budget, flat memory](../../findings/2026-09-18-vram-budget-flat-memory-gate.md) |
| Printed plan 28,558 MiB against 28,574 MiB dedicated in Task Manager after load: 16 MiB apart | same | same |
| 20 retained operations skipped for want of a slot rather than allocated | same | same |
| Prefill attention without prompt planes: 1,020,474,240 bytes less at 524K tokens | RTX 5090 | [Prefill attention without prompt planes](../../findings/2026-10-21-prefill-attention-without-prompt-planes.md) |
| Token embedding in host memory: 1.35 GB of VRAM for about 146K more KV tokens, at -0.15% to -0.7% cold prefill (14K-105K) | RTX 5090 | [Token embedding in host memory](../../findings/2026-10-21-token-embedding-in-host-memory.md) |
| The 5090 profile's 27B context 786,432 up to 917,504 with vision and DFlash2 on: KV pool 944,832 tokens; 950,272 refused by 59 MB, 1,048,576 refused 1.07 GB short | the plan raised until it refused | [Prefill attention without prompt planes](../../findings/2026-10-21-prefill-attention-without-prompt-planes.md) |
| The plan at the 5090 profile's 917,504 tokens needs 28,608,687,108 bytes under the FP8 exception weights and 29,142,942,212 under BF16, so under its 1,200 MiB headroom the context holds unadapted with at least 28,483 MiB free at start against 28,993 MiB; with 28,549 MiB free BF16 adapted to 786,432 | RTX 5090, `rtx5090` profile, no config file, 2026-11-18 | [FP8 exception weights at their served shape](../../findings/2026-11-18-the-27bs-fp8-exception-weights-at-their-served-shape-on-the-rtx-5090.md) |
| The plan at the 5090 profile's 1,048,576 tokens needs 29,885,918,740 bytes under the FP8 exception weights and 30,420,173,844 under BF16; what that and the profile's headroom take free at start, and the context a start keeps with less, are on [Profiles](../concepts/profiles.md#rtx5090) | RTX 5090, `rtx5090` profile, the plan's refusal at a 1 GiB budget, 2026-11-30 | [GitHub #778](https://github.com/gpillon/ignis/issues/778) |
| At a 1 GiB headroom Flash-Next decoded at 4.6 tok/s and the 27B at about 40 tok/s while a browser drew; at 1.5 GiB neither moved | Windows, RTX 5090 | [Headroom and WDDM paging](../../findings/2026-10-09-vram-headroom-wddm-paging.md) |

:::note[Re-measure before you restate]
The 6 MiB run is a 262,144-context, 24.5-minute window, not the current
1,048,576 load. The method carries over (flat commit, a plan equal to the OS
figure), the number does not. The start budget also moves by about 100 MB with
what the desktop holds, so the 5090's context is what fits after the desktop.
:::

## See it, control it

- **The budget**: [`vram.headroom_bytes`](../reference/configuration.md#vramheadroom_bytes),
  [`vram.budget_bytes`](../reference/configuration.md#vrambudget_bytes) and
  [`vram.kv_pool_bytes`](../reference/configuration.md#vramkv_pool_bytes).
- **What the plan must hold**: [`model.max_context`](../reference/configuration.md#modelmax_context),
  [`model.prefill_chunk`](../reference/configuration.md#modelprefill_chunk) and
  [`model.host_margin_bytes`](../reference/configuration.md#modelhost_margin_bytes).
- **Oversubscription**: [`vram.allow_oversubscription`](../reference/configuration.md#vramallow_oversubscription),
  off by default, lets a plan exceed the device at your risk.
- **Log**: `ignis.runtime.vram_plan` prints every line (Flash-Next prints
  `ignis.runtime.flash_next_plan`), `cuda_context_source` whether the context
  was measured or the fallback, and `process_held_bytes` with
  `process_held_source` what a later load added back and where that figure came
  from; `ignis.runtime.vram_oversubscribed` and
  `ignis.runtime.flash_next_host_plan_refused` mark the refusals.
- **Metrics**: `ignis_vram_budget_bytes`, `ignis_vram_reserved_bytes` (by plan
  line) and `ignis_kv_pool_pages` ([metrics](../reference/metrics.md)); they
  read zero while no model is loaded.
- **Playground**: the [Monitor](../playground/monitor.md) draws the plan
  beside live use.

## Limits

- Pinned host memory (the KV-RAM arena, retained slots, Flash-Next's pool) is
  planned separately and shows as Windows "Shared GPU memory". A nonzero shared
  figure is not always paging.
- A refusal is a feature, but it is also a stop: the fix is a smaller context,
  fewer lanes or a smaller pool, named in the message.
- The plan is exact for ignis's own allocations. Other processes on the card
  (a browser, a game) still take what they take, which is what the headroom is
  for.

## Read more

- [The VRAM plan](../concepts/vram-plan.md): the budget, the lines, Windows and WDDM.
- [VRAM and the KV pool](../configuration/vram-and-kv-pool.md): sizing in practice.
- [Host RAM](../configuration/host-ram.md): the pinned side of the plan.
- [Context that follows the card](context-follows-the-card.md): what the plan allows.
