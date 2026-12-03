---
status: proposed
---

# The expert cache changes shape while serving, inside the load's reservations

A Flash-Next load whose experts stream splits its expert cache among the eight K-class pools from the calibration
traffic, which is not the traffic of the moment: a JSON answer leans on the K = 2 experts and misses there while other
pools hold projections nobody selects. And its **expert staging ring** (the plan's `prefill_staging` line, 1.57 GB on
the RTX 5090), which only a prefill and an image encode use, sits idle through every decode round. So the cache
changes shape while serving, with two levers, both on by default:

- **Rebalancing** (`vram.expert_rebalance`): the split follows the decode traffic. At a check every
  `vram.expert_rebalance_rounds` decode rounds, at most one **extent** (`vram.expert_extent_bytes`) moves from the
  **donor** to the **recipient**, chosen by the bytes of their **ghost hits** and moved only past
  `vram.expert_rebalance_ratio` and `vram.expert_rebalance_min_gain`. A prefill step, an overtake's included, neither
  counts toward a check nor moves an extent.
- **Lending** (`vram.expert_lend`): between prefills the ring is more LRU slots of the pools, the slots the load's
  split would add for the ring's bytes, cut into extents with rebalancing on or off, lent at a decode round once
  `vram.expert_lend_after_rounds` rounds (0: the first) passed since the last prefill. A lent slot never moves between
  classes. The **hand-back** runs before every prefill span, an overtake's included, and every image encode: each
  class evicts its oldest projections until the rest fit its own slots and copies the survivors out of the ring,
  device to device. What stays is what a cache that never lent would hold.

It changes shape only inside what the load reserved:

- **No plan line changes.** The cache's bytes, every line of the VRAM plan (ADR 0030) and the KV pool stay what the
  load made them: a transfer allocates nothing, and the ring's line serves twice, the same bytes.
- **Every output bit stays.** Residency decides where a projection's copy sits, never what an expert computes.
- **Nothing stages or encodes on lent slots.** The device refuses a prefill step and a ring take for a media encode
  while the ring is lent, as the CPU policy model refuses the step. After a failed lend or hand-back the leaf counts
  the ring as lent, whatever the device was left holding, so the next prefill hands back again; a hand-back with
  nothing lent does nothing.
- **ADR 0055's rules hold.** Every class keeps the slots of the widest decode step the load runs, and a pinned
  projection never moves, is never evicted and never takes a lent slot: both levers move LRU slots only.
- **Where they run.** A Flash-Next load whose experts stream, alone. A load whose cache holds every expert (ADR 0054)
  has nothing to move and no ring, and the 27B has no expert cache: both ignore the seven fields with no warning, as
  a setting of a feature that does not run is ignored. Off, the split made at load and the ring kept for prefills
  decide as they always have.

**Zero work for telemetry** (ADR 0017's invariant; the proof ADR 0030 asks of whatever widens what a tick reads).
The residency's mapped host mirror, handed over at load whether metrics are on or off, gains the LRU slots per class,
the extents moved and lending's totals (lent bytes, lends, hand-backs, their evictions and copied bytes). The device
writes the slots and the extents in the rebalance that moves an extent, the slots and lending's totals in a lend and
a hand-back, the counts last each time, and at no other step; telemetry reads them on its interval with no CUDA call
and no wait. What the levers add to a round that moves nothing (counting the round, a copy launched with no job) is
their own cost, the same with metrics off, and is in the measurements below. The hand-back's copy is timed into the
prefill stall, the relocation copy into the decode stall.

**Measured** on the RTX 5090 over PCIe Gen 3 x16, on the research build (GitHub #580), greedy text the same in every
arm:

| Load | Lever off | Lever on |
|---|---|---|
| Rebalancing, 32 GB, two drafts: conversation / JSON / prose | 120.5 / 88.7 / 119.2 tok/s | 120.2 / 133.8 / 111.9 tok/s |
| Rebalancing, 16 GB budget, one lane, no speculation: pooled decode | 53.6 tok/s, 199 MB a token, hit rate 78.9% | 54.8 tok/s, 193 MB a token, hit rate 80.5% |
| Lending, 32 GB, one lane, two drafts: conversation / JSON / prose | 115.2 / 137.7 / 114.0 tok/s | 129.0 / 156.4 / 121.7 tok/s |

The prose prompt runs right after the JSON answer and is 6-8% slower while the pools move back: the cost of traffic
that changes. Every prefill now starts with a hand-back: on one lane, about 1,960 projections evicted and 1.42-1.49 GB
copied on the device, about 5 ms on the time to first token (0.740 s against 0.735). The decode after it starts from
the never-lent cache and climbs back as the lent slots fill: on the replay of the study's proxy traces, the median
run regains its own hit rate from before the prefill in 2 rounds lent against 17 never lent, and its hit rate after
the prefill is never below a never-lent cache's.

## Considered Options

- **A byte-LRU across classes** in place of a pool per class: the other way to close the split's gap, a research
  question left on GitHub #580.
- **An LRU-age rule**: it counted the K = 2 misses the router lookahead prefetches anyway and moved too many slots
  there. A ghost hit counts a demand miss alone, by its bytes.
- **Do not lend while a prompt is in the middle of its prefill.** A long prompt's chunks alternate with other
  lanes' decode rounds, each round lending and each chunk handing back. Not taken until measured: the acceptance
  run's inter-token latency decides `vram.expert_lend_after_rounds`, and a follow-up specifies this rule only if
  neither value meets it.

## Consequences

- `ignis_expert_cache_slots{state="capacity"}` follows the live split and counts lent slots, still LRU slots only;
  `ignis_expert_cache_transfers_total` counts the transfers, `ignis_expert_cache_lent_bytes` and the lend and
  hand-back counters lending; the expert stall holds the relocation and hand-back copies.
