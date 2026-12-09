---
status: accepted
---

# The expert cache changes shape while serving, inside the load's reservations

A Flash-Next load whose experts stream splits its expert cache among the K-class pools from the calibration
traffic, not the traffic of the moment, and its **expert staging ring**, which only a prefill and an image encode
use, sits idle through every decode round. So the cache changes shape while serving, with two levers, on by default
([the levers measured](../findings/2026-11-11-flash-next-expert-cache-levers-on-the-research-build.md)):

- **Rebalancing** (`vram.expert_rebalance`): the split follows the decode traffic, an **extent** at a time from the
  **donor** to the **recipient**, chosen by their **ghost hits**. A prefill step moves nothing.
- **Lending** (`vram.expert_lend`): between prefills the ring is more LRU slots. The **hand-back** before every
  prefill span and image encode leaves what a cache that never lent would hold.

**The ring holds two layers of the projections outside the fixed part** (GitHub #858): a fixed projection is always
a hit and never stages, and an LRU one counts, since a chunk can evict it. The plan, the load and the device name one
ring; a load whose cache holds every expert has none.

It changes shape only inside what the load reserved:

- **No plan line changes** (ADR 0030): a transfer allocates nothing, and the ring's line serves twice.
- **Every output bit stays.** Residency decides where a projection's copy sits, never what an expert computes.
- **Nothing stages or encodes on lent slots.** The device refuses both while the ring is lent; after a failed lend or
  hand-back the ring counts as lent, so the next prefill hands back again.
- **ADR 0055's rules hold.** Every class keeps the slots of the widest decode step, and both levers move LRU slots
  only: a pinned projection never moves, is never evicted and never takes a lent slot.
- **Where they run.** An expert model's load whose experts stream, alone. A load whose cache holds every expert
  (ADR 0054) and the 27B ignore the levers' fields with no warning, as a setting of a feature that does not run is
  ignored.

**Zero work for telemetry** (ADR 0017's invariant): the device writes the levers' state into the residency's mapped
host mirror in a transfer, a lend and a hand-back alone, and telemetry reads it with no CUDA call.

**The cost, accepted.** Every prefill and image encode starts with a hand-back, its copy in the prefill stall, and
the decode after it climbs back from the never-lent cache; traffic that changes costs the classes it leaves.

## Considered Options

- **Two whole layers of ring beside any fixed part**, as before #858: the fixed part's share of the heaviest layer
  sat unused in the ring, 231 MB of 607 MB on a Qwen4-35B-A3B load with a 4 GiB LRU at a 15 GiB budget.
- **A ring of the projections outside the whole cache**, the LRU's too: a prompt chunk evicts LRU projections, so a
  layer can stage all of its own that are not fixed.
- **A byte-LRU across classes** in place of a pool per class: a research question left on GitHub #580.
- **An LRU-age rule**: it counted the misses the router lookahead prefetches anyway.
- **Not lending in the middle of a prompt's prefill**: lending keeps the decoding lanes' inter-token p99 within 1%
  ([served](../findings/2026-12-04-the-expert-cache-levers-served-on-the-rtx-5090-after-spec-781.md)).
- **Waiting rounds after a prefill before lending**: not separable from lending at once in the measurements.

## Consequences

- `ignis_expert_cache_slots{state="capacity"}` follows the live split and counts lent slots, LRU slots only;
  `ignis_expert_cache_transfers_total`, `ignis_expert_cache_lent_bytes` and the lend and hand-back counters count the
  levers; the expert stall holds the relocation and hand-back copies.
