---
status: accepted
---

# The expert cache changes shape while serving, inside the load's reservations

A Flash-Next load whose experts stream splits its expert cache among the eight K-class pools from the calibration
traffic, which is not the traffic of the moment: a JSON answer leans on one class and misses there while other pools
hold projections nobody selects. And its **expert staging ring** (the plan's `prefill_staging` line), which only a
prefill and an image encode use, sits idle through every decode round. So the cache changes shape while serving, with
two levers, both on by default
([the levers measured](../findings/2026-11-11-flash-next-expert-cache-levers-on-the-research-build.md)):

- **Rebalancing** (`vram.expert_rebalance`): the split follows the decode traffic. At a check every
  `vram.expert_rebalance_rounds` decode rounds, at most one **extent** (`vram.expert_extent_bytes`) moves from the
  **donor** to the **recipient**, chosen by the bytes of their **ghost hits** and moved only past
  `vram.expert_rebalance_ratio` and `vram.expert_rebalance_min_gain`. A prefill step, an overtake's included, neither
  counts toward a check nor moves an extent.
- **Lending** (`vram.expert_lend`): between prefills the ring is more LRU slots of the pools, lent at a decode round
  once `vram.expert_lend_after_rounds` rounds have passed since the last prefill. The **hand-back** gives it back
  before every prefill span, an overtake's included, and every image encode, and leaves what a cache that never lent
  would hold.

**The ring holds two layers of the projections outside the fixed part** (GitHub #858), each half the heaviest such
layer's: a fixed projection is always a hit and never stages, and an LRU one counts, since a chunk can evict it. The
VRAM plan places two whole layers, the most a ring is, before the split is known; the expert cache then takes what the
ring the load's split reserves gives back, and the ring follows the larger fixed part that cache holds, a few passes at
most, so the plan, the load and the device name one ring, and `ignis_residency_create` refuses a smaller half. A split
that fixes nothing (no pinned hot set, or an LRU of the whole cache) keeps two whole layers, and a load whose cache
holds every expert has no ring. Lending lends the ring that is; an image encode takes it as room as before, and its
item bound moves only where the prefill scratch alone does not hold an image.

It changes shape only inside what the load reserved:

- **No plan line changes.** The cache's bytes, every line of the VRAM plan (ADR 0030) and the KV pool stay what the
  load made them: a transfer allocates nothing, and the ring's line serves twice, the same bytes.
- **Every output bit stays.** Residency decides where a projection's copy sits, never what an expert computes.
- **Nothing stages or encodes on lent slots.** The device refuses a prefill step and a ring take for a media encode
  while the ring is lent, as the CPU policy model refuses the step. After a failed lend or hand-back the leaf counts
  the ring as lent, whatever the device was left holding, so the next prefill hands back again; a hand-back with
  nothing lent does nothing.
- **ADR 0055's rules hold.** Every class keeps the slots of the widest decode step the load runs, a pinned projection
  never moves, is never evicted and never takes a lent slot, and a lent slot never moves between classes: both levers
  move LRU slots only.
- **Where they run.** A Flash-Next load whose experts stream, alone. A load whose cache holds every expert (ADR 0054)
  has nothing to move and no ring, and the 27B has no expert cache: both ignore the seven fields with no warning, as
  a setting of a feature that does not run is ignored.

**Zero work for telemetry** (ADR 0017's invariant; the proof ADR 0030 asks of whatever widens what a tick reads).
The device writes the live split, the extents moved and lending's totals into the residency's mapped host mirror,
handed over at load whether metrics are on or off, in a transfer, a lend and a hand-back and at no other step;
telemetry reads them on its interval with no CUDA call and no wait. What the levers add to a round that moves nothing
is their own cost, the same with metrics off.

**The cost, accepted.** Every prefill and every image encode starts with a hand-back, whose copy out of the ring is in
the prefill stall, and the decode after it starts from the never-lent cache and climbs back as the lent slots fill.
Traffic that changes costs the classes it leaves while the split moves back.

## Considered Options

- **Two whole layers of ring beside any fixed part**, as before #858: the fixed part's share of the heaviest layer sat
  in the ring unused at every prefill: 231 MB of 607 MB on Qwen4-35B-A3B's 16 GB load's lines at a 15 GiB budget
  with a 4 GiB LRU, 410 KB of 1.57 GB on Flash-Next's rtx5090 load, whose 2 GiB fixed part is spread thin over 48
  layers. The expert cache now holds those bytes.
- **A ring of the projections outside the whole cache**, the LRU's too: a prompt chunk evicts LRU projections, so a
  layer can stage all of its own that are not fixed.
- **A byte-LRU across classes** in place of a pool per class: the other way to close the split's gap, a research
  question left on GitHub #580.
- **An LRU-age rule**: it counted the misses the router lookahead prefetches anyway and moved too many slots to
  their class. A ghost hit counts a demand miss alone, by its bytes.
- **Not lending while a prompt is in the middle of its prefill.** A long prompt's chunks alternate with other lanes'
  decode rounds, each round lending and each chunk handing back. Not taken: lending keeps the decoding lanes'
  inter-token latency p99 within 1% of not lending
  ([served](../findings/2026-12-04-the-expert-cache-levers-served-on-the-rtx-5090-after-spec-781.md)).
- **Waiting 16 rounds after a prefill before lending.** The measurements do not separate it from lending at the first
  round, in inter-token latency or in decode speed, so `vram.expert_lend_after_rounds` defaults to 0, the first round.

## Consequences

- `ignis_expert_cache_slots{state="capacity"}` follows the live split and counts lent slots, still LRU slots only;
  `ignis_expert_cache_transfers_total` counts the transfers, `ignis_expert_cache_lent_bytes` and the lend and
  hand-back counters lending; the expert stall holds the relocation and hand-back copies.
