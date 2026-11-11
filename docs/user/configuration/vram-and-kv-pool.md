---
title: "VRAM budget and the KV pool"
description: "How the VRAM plan sizes the KV pool and retained state, and the knobs that move it."
sidebar:
  order: 6
---

Laid out at load and printed as the `ignis.runtime.vram_plan` event
(`ignis.runtime.flash_next_plan` on Flash-Next,
[ADR 0030](../../adr/0030-device-memory-reserved-at-load.md)). A plan that cannot
hold one full context refuses the start.

## The KV pool

The pool is sized by whether every weight is on the device
([ADR 0045](../../adr/0045-the-kv-pool-follows-residency-and-state-goes-down-to-disk.md)),
and the plan event says which branch it took (`kv_pool_policy`, with
`kv_pool_pages` and `kv_pool_tokens`; `make config` prints the same before a
start):

- **Resident** — the 27B always, and Flash-Next on a card that holds every
  expert (around 96 GB): the pool takes the rest of the VRAM budget. On
  Flash-Next that rest includes the 1.57 GB a prefill staging ring would
  take: every expert has its slot, so nothing stages and the plan reserves
  no ring (`prefill_staging_bytes` 0). That is ~5,825 pages, ~373K tokens,
  more than a plan with the ring (arithmetic from the plan, not measured on
  the card).
- **Offloaded** — Flash-Next on a card whose experts stream over PCIe, as on
  a 32 GB 5090: the pool is reserved first, **524,288 tokens** shared by the
  lanes, and the expert cache takes the rest. The pool never holds more than
  every lane's whole context (so one lane keeps a one-context pool and the
  larger cache) and never less than one `--model-max-context` sequence and a page
  per retained slot (so a 524,288-token context starts).

`--vram-kv-pool-bytes` replaces either size. On a resident load it becomes the pool
and the rest of the budget stays unused.

A request reserves its prompt plus its cap when it is admitted: its
`max_tokens`, or `--model-default-max-tokens`. When a request cannot fit, a
lower-ranked sequence (an `agent` one, for an `interactive` request) moves to
KV-RAM or [KV-disk](kv-disk.md) and later resumes exactly where it stopped.
The move goes a window at a time between decode rounds, so the other
requests keep generating while it happens, and the request that needed the
room starts once the move has landed (on Flash-Next, about a second for a
whole-context sequence). Otherwise the request waits until room returns. No request is refused for it,
and with KV-disk on (Flash-Next's default) none loses work for it; without it
(the 27B's default) KV-RAM can still give a moved sequence up for a newer one,
which is then prefilled again, as before. Rank is the class, then the order of
arrival: an `agent` request never moves an `interactive` one, nor an older
`agent` one, and a sequence that moved comes back before anything that ranks
below it.

Below 12 GiB the expert cache refuses the start: decode slows sharply there.
The message names the knobs that lift it: a smaller `--vram-kv-pool-bytes`,
`--model-prefill-chunk` or `--vram-headroom-bytes`, or fewer `--reuse-retained-device`.
`--vram-allow-expert-cache-below-floor` starts anyway, with an
`ignis.runtime.expert_cache_below_floor` warning carrying the cache, the floor
and those knobs. A cache too small for one decode step's experts in every
class is refused whatever the flag says.

## The expert cache's split

Flash-Next's expert cache is eight pools, one per K class (gate/up and down at
K = 2, 2.5, 3 and 4 bits). The load splits the cache among them from the
artifact's calibration traffic. From 0.11.0 the split follows the decode
traffic: text whose routing leans on one class, as a JSON array leans on the
K = 2 experts, would otherwise keep missing there while the other pools sit
idle (0.10.0 keeps the load's split for the whole load). Every
`--vram-expert-rebalance-rounds` decode rounds the cache may move one extent,
about `--vram-expert-rebalance-extent-bytes` of one class's slots: to the
recipient, the class whose missed experts it would have saved the most bytes
of, from the donor, the class it would cost the fewest. The move is made only
when the recipient's missed bytes are at least `--vram-expert-rebalance-ratio`
times the donor's, and at least `--vram-expert-rebalance-min-gain` of the
extent's bytes: against a donor that missed nothing the ratio holds nothing
back, and the floor keeps a few misses from moving an extent. Every class
keeps the slots of the widest decode step. The cache's bytes, the KV pool and
every output token stay as they are; only where an expert's copy sits in VRAM
changes.

A move evicts the donor's least recently used experts and copies the rest of
the extent's experts device to device, before that round's expert copies (at
most one extent's bytes, 64 MiB by default). Served on the RTX 5090 with MTP
(2 drafts) and no floor (`--vram-expert-rebalance-min-gain 0`), a
7,229-token greedy JSON prompt decoded at 138 tok/s against 84 with the load's
split, its expert stall 2.5 ms a token against 6.9 (107 against 68 tok/s
without MTP); a conversation and prose stayed within 4% (114 against 110, 113
against 114), and the greedy text was the same. On the converter's routing
traces, at the `rtx5090` profile's cache, the floor's default of 0.1 moved
42% fewer extents at one lane than no floor, and 0.8% fewer critical-path
expert bytes; at three lanes it moved the same extents
([the study](../../../crates/core/tests/expert_residency_rebalance.rs)).

The load logs `ignis.runtime.flash_next_expert_rebalance` with the settings
(`rebalance: off` when it keeps its split). The `ignis_expert_cache_slots`
gauge's `capacity` follows the moves, `ignis_expert_cache_transfers_total`
counts them, the move's device-to-device copy is in
`ignis_expert_residency_stall_seconds_total{phase="decode"}` with the misses'
copies, and a DEBUG `ignis.residency.rebalanced` line carries the extents
moved and every class's slots after them. `--vram-expert-rebalance off` keeps
the load's split, exactly as 0.10.0 does. A card that holds every expert has
nothing to move and ignores the setting.

## The staging ring lent to the expert cache

Flash-Next's VRAM plan holds a prefill staging ring (`prefill_staging`, two
layers' worth of experts, 1.57 GB on the RTX 5090) that only a prefill chunk
and an image encode use: a decode miss takes a slot of the cache, never the
ring. From 0.11.0 the ring is lent to the expert cache while no prefill runs,
as more slots of the K-class pools: the slots the load's split would add for
that many more bytes. Decode then misses as a cache 1.57 GB larger does. Before
the next prefill chunk or image encode the cache hands the ring back: each
class evicts its least recently used experts until the rest fit its own slots
(those a cache that never borrowed would not hold either) and copies the
others out of the ring, device to device, so the prefill and the encode find
the ring exactly as without lending. The VRAM plan's lines, the KV pool and
every output token stay as they are.

The lend comes `--vram-expert-lend-after-rounds` decode rounds after the last
prefill, by default at the first one. A hand-back re-reads nothing over PCIe
that a cache without lending would not, so lending at once paid on every turn
length replayed: on the converter's routing traces, at the `rtx5090` profile's
cache, turns of a 512-token prompt and N decoded tokens moved 8% fewer
critical-path expert bytes per decoded token at N = 50 and 18-21% from N = 300
at one lane, 17% and 21-22% at three lanes whose prefills interleave, against
keeping the ring for prefills
([the study](../../../crates/core/tests/expert_residency_lend.rs)). Served on
the RTX 5090 at one lane with MTP (2 drafts), a conversation, a 7,229-token
greedy JSON answer and prose decoded at 129.0, 156.4 and 121.7 tok/s against
115.2, 137.7 and 114.0 keeping the ring; the time to first token was unchanged
and the greedy text the same. Several lanes are not yet measured served.
A hand-back costs the copy of up to the whole ring, VRAM to VRAM, before the
prefill it precedes; with several lanes every lane's prefill hands back.

The load logs `ignis.runtime.flash_next_expert_lend` with the setting and the
lent slots per class (`lend: off` when it keeps the ring). While lent, the
`ignis_expert_cache_slots` gauge's `capacity` counts the lent slots, and
`ignis_expert_cache_lent_bytes` names their bytes; the hand-backs, what they
evicted and what they copied are counters of their own
([Metrics](../reference/metrics.md)), and a DEBUG `ignis.residency.lending` line
marks each lend and hand-back. `--vram-expert-lend off` keeps the ring for
prefills, exactly as 0.10.0 does. A card that holds every expert has no ring
and ignores the setting.

| Flag | Env | Default | Meaning |
|---|---|---|---|
| `--vram-headroom-bytes <b>` | `IGNIS_VRAM_HEADROOM_BYTES` | `1536M` | Derives the budget: the device memory free at start minus this. Not with `--vram-budget-bytes`. |
| `--vram-budget-bytes <b>` | `IGNIS_VRAM_BUDGET_BYTES` | derived | The device memory the whole process may hold, weights included. More than is free refuses the start. |
| `--vram-allow-oversubscription` | `IGNIS_VRAM_ALLOW_OVERSUBSCRIPTION` | off | With `--vram-budget-bytes` only: start above free memory (or below the plan's minimum) with a warning instead of a refusal. On Windows that pages. Both models. |
| `--vram-adapt-spare-tokens <tokens>` | `IGNIS_VRAM_ADAPT_SPARE_TOKENS` | `65536` | The 27B only: at more than one decode lane, a context its load adapts is kept only when the KV pool holds it and a spare reservation of this many tokens, room for a second request ([Adaptation](index.md)); `0`, one sequence is enough. At one lane the plan's own floor decides. A Flash-Next start refuses it. |
| `--vram-allow-expert-cache-below-floor` | `IGNIS_VRAM_ALLOW_EXPERT_CACHE_BELOW_FLOOR` | off | Flash-Next only: start with an expert cache below its 12 GiB floor, with a warning ([above](#the-kv-pool)). The 27B, which has no expert cache, refuses it. (`make` knob `ALLOW_EXPERT_CACHE_BELOW_FLOOR=1`.) |
| `--vram-pinned-expert-bytes <b>` | `IGNIS_VRAM_PINNED_EXPERT_BYTES` | `0`; `2G` under the `rtx5090` profile | Flash-Next only: the calibration-hottest experts held in the expert cache for the whole load, outside its LRU, with no copy in RAM, up to these bytes: the RAM the experts take shrinks by as much ([Host RAM for Flash-Next](host-ram.md#host-ram-for-flash-next)). `0` pins none. A pin that cannot leave every class the slots of the widest decode step (under MTP a verify round's lanes x (drafts + 1)) is refused, naming the most it can pin. The 27B refuses it when named, and passes the profile's value over. (`make` knob `PINNED_EXPERT_BYTES`.) |
| `--vram-expert-rebalance <on\|off>` | `IGNIS_VRAM_EXPERT_REBALANCE` | `on` | Flash-Next only, from 0.11.0: the expert cache's K-class pools follow the decode traffic ([above](#the-expert-caches-split)). `off` keeps the split made at load for the whole load. A reload applies a change. The 27B refuses it when named. |
| `--vram-expert-rebalance-rounds <n>` | `IGNIS_VRAM_EXPERT_REBALANCE_ROUNDS` | `16` | Flash-Next only, from 0.11.0: the decode rounds from one rebalancing check to the next, 1 to 1,000,000; a check moves at most one extent. |
| `--vram-expert-rebalance-extent-bytes <b>` | `IGNIS_VRAM_EXPERT_REBALANCE_EXTENT_BYTES` | `64M` | Flash-Next only, from 0.11.0: the most an extent holds, as many whole slots of its class as fit: what one check moves, and how far back a class's evictions count toward the misses one more extent would save. It also cuts the staging ring's lent slots into extents (`--vram-expert-lend`), with rebalancing off as well. `32M` to `256M`. |
| `--vram-expert-rebalance-ratio <x>` | `IGNIS_VRAM_EXPERT_REBALANCE_RATIO` | `3` | Flash-Next only, from 0.11.0: how many times the donor class's missed bytes the recipient class's must reach for an extent to move, 1 to 1,000. |
| `--vram-expert-rebalance-min-gain <x>` | `IGNIS_VRAM_EXPERT_REBALANCE_MIN_GAIN` | `0.1` | Flash-Next only, from 0.11.0: the floor of a move, 0 to 1: the share of the extent's bytes the recipient class's missed experts since the last check must reach for it to move. `0`: one miss against a donor that missed nothing moves an extent. |
| `--vram-expert-lend <on\|off>` | `IGNIS_VRAM_EXPERT_LEND` | `on` | Flash-Next only, from 0.11.0: the prefill staging ring is lent to the expert cache while no prefill runs, and handed back before the next prefill or image encode ([above](#the-staging-ring-lent-to-the-expert-cache)); its lent slots are cut into extents of `--vram-expert-rebalance-extent-bytes`. `off` keeps the ring for prefills. A reload applies a change. The 27B refuses it when named. |
| `--vram-expert-lend-after-rounds <n>` | `IGNIS_VRAM_EXPERT_LEND_AFTER_ROUNDS` | `0` | Flash-Next only, from 0.11.0: the decode rounds with no prefill before the ring is lent, 0 to 1,000,000; `0` lends it at the first round after every prefill. |
| `--reuse-prompt <on\|off>` | `IGNIS_REUSE_PROMPT` | `on` | `off`: no prompt checkpoint is captured or reused, and no prefix is shared unless `--reuse-retained-device` or `--reuse-retained-host` gives slots for it. |
| `--reuse-retained-device <n>` | `IGNIS_REUSE_RETAINED_DEVICE` | `0`; `2` for the 27B under the `rtx-24gb` profile, `0` there with `--reuse-prompt off` | Retained slots in VRAM: reserved in the VRAM plan, copied device to device (~0.3 ms), and handed out before any host slot. A card with VRAM to spare can take `--reuse-retained-device 16 --reuse-retained-host 0`. |
| `--reuse-retained-host <n>` | `IGNIS_REUSE_RETAINED_HOST` | two per decode lane of the 27B (16 at its 8); `0` with `--reuse-prompt off` | Retained slots in one pinned host block reserved at start, ~222 MiB each at the default load (3.5 GiB for 16): no VRAM, so the KV pool gets it; a capture and a claim each cost a PCIe copy (~15–19 ms). Both kinds hold the images of retained checkpoints and shared prefixes. When none is free, retained state gives one up — checkpoints before prefixes, `agent` before `interactive`, then least recently used; when nothing can, the publish or capture is skipped. `--retained-slots` was replaced by these two and now refuses the start. |
| `--reuse-retained-interactive-ttl <secs>` | `IGNIS_REUSE_RETAINED_INTERACTIVE_TTL` | `300` | Idle seconds after which a main-conversation checkpoint in KV-RAM ranks as a subagent's. Needs `--reuse-prompt on`. |
