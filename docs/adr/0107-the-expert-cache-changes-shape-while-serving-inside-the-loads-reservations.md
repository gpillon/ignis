---
status: proposed
---

# The expert cache changes shape while serving, inside the load's reservations

A Flash-Next load whose experts stream splits its expert cache among the eight K-class pools from the calibration
traffic, which is not the traffic of the moment: a JSON answer leans on the K = 2 experts and misses there while other
pools hold projections nobody selects. So the split follows the decode traffic,
**rebalancing** (`vram.expert_rebalance`, on by default): at a check every `vram.expert_rebalance_rounds` decode
rounds, at most one **extent** (`vram.expert_extent_bytes`) moves from the **donor** to the **recipient**, chosen by
the bytes of their **ghost hits** and moved only past `vram.expert_rebalance_ratio` and
`vram.expert_rebalance_min_gain`. The cache changes shape only inside what the load reserved:

- **No byte crosses a plan line.** The cache's bytes, every line of the VRAM plan (ADR 0030) and the KV pool stay
  what the load made them: a transfer allocates nothing.
- **Every output bit stays.** Residency decides where a projection's copy sits, never what an expert computes.
- **ADR 0055's rules hold.** Every class keeps the slots of the widest decode step the load runs, and a pinned
  projection never moves and is never evicted: a transfer moves LRU slots only.
- **Decode rounds only.** A prefill step, an overtake's included, neither counts toward a check nor moves an extent.
- **Where it runs.** A Flash-Next load whose experts stream, alone. A load whose cache holds every expert (ADR 0054)
  has nothing to move and the 27B has no expert cache: both ignore the fields with no warning, as a setting of a
  feature that does not run is ignored. Off, the split made at load decides as it always has.

**Zero work for telemetry** (ADR 0017's invariant; the proof ADR 0030 asks of whatever widens what a tick reads).
The residency's mapped host mirror, handed over at load whether metrics are on or off, gains the LRU slots per class
and the extents moved. The device writes them in the rebalance that moves an extent, the slots before the count, and
at no other step; telemetry reads them on its interval with no CUDA call and no wait. What rebalancing adds to a
decode round with no transfer (counting the round, and a relocation copy launched with no job) is the lever's own
cost, the same with metrics off, and is in the measurements below.

**Measured** on the RTX 5090 over PCIe Gen 3 x16, on the research build (GitHub #580), greedy text the same in every
arm:

| Load | Split made at load | Rebalancing |
|---|---|---|
| 32 GB, two drafts: conversation / JSON / prose | 120.5 / 88.7 / 119.2 tok/s | 120.2 / 133.8 / 111.9 tok/s |
| 16 GB budget, one lane, no speculation: pooled decode | 53.6 tok/s, 199 MB a token, hit rate 78.9% | 54.8 tok/s, 193 MB a token, hit rate 80.5% |

The prose prompt runs right after the JSON answer and is 6-8% slower while the pools move back: the cost of traffic
that changes, taken for the JSON answer's 51%.

## Considered Options

- **A byte-LRU across classes** in place of a pool per class: the other way to close the split's gap, a research
  question left on GitHub #580.
- **An LRU-age rule**: it counted the K = 2 misses the router lookahead prefetches anyway and moved too many slots
  there. A ghost hit counts a demand miss alone, by its bytes.

## Consequences

- `ignis_expert_cache_slots{state="capacity"}` follows the live split, still LRU slots only;
  `ignis_expert_cache_transfers_total` counts the transfers; the expert stall holds their relocation copies.
