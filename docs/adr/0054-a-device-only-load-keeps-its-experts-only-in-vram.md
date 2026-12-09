---
status: accepted
---

# A device-only load keeps its experts only in VRAM

An expert model's cache that holds the whole catalog (Flash-Next's or Qwen4-35B-A3B's, ADR 0045's resident load)
gives every projection its slot, and the load then keeps no host copy of any expert: on Flash-Next the pinned host
pool, about 38 GB in one allocation, served the misses of a few slotless projections only, 0.04-0.05% of selections
measured ([the finding](../findings/2026-10-18-flash-next-experts-device-only.md)), and the owner asked for that RAM
back. The offloaded load, whose cache is below the catalog, keeps a fixed part with no host copy and an LRU whose
experts the expert pool holds (ADR 0055); its split is ignored here.

- **Every projection has its slot.** A cache of at least the catalog's bytes gives each class all its projections;
  the split that models one LRU of the calibration traffic, which holds no never-selected projection and floors
  each class's share, runs only below that.
- **No expert pool.** Every record is read from the artifact, a layer at a time, and admitted straight to its slot,
  a one-layer queue bounding the RAM held. The host plan's expert pool line is zero, and the layer buffers are a
  transient line of their own, held only while the experts load: the plan charges its peak, that phase or the lines
  kept while serving, whichever is more. An offloaded load's fixed part loads the same way.
- **The admission is complete before the first step**: a missing projection fails the load by name. A step that
  would still miss is refused and nothing is prefetched: a miss there is an invariant broken, never a copy from a
  pool that is not there.
- **No step once admitted** (GitHub #856). The slot table is then fixed for the load's life, so a decode round, a
  verify round and a prompt chunk run the router's own selection and the expert op on that table, with no residency
  step and no lookahead: the same bits, less work a layer. The cache counts no hits there; an offloaded load steps
  as before.
- **No prefill staging ring either**: nothing stages, so the VRAM plan places the ring on the offloaded branch only,
  the resident branch's KV pool takes its bytes, and the resident threshold drops by as much. A residency with no
  staging ring is refused beside a host pool.

## Considered Options

- **Free the pool after the warm start.** Less code, but the load still pins the whole pool in one allocation, which
  a 32-34 GiB driver ceiling refuses on a 64 GiB host: no RAM given to a smaller machine, the point.
- **Keep the pool and fix only the split.** The hit rate would reach 1.0 and the pool would serve nothing, pinned
  for no reads.
- **An exclusive pool for the offloaded path too**, RAM holding only what VRAM does not, a victim written back on
  eviction: a cost on the critical path that a first measurement on the RTX 5090's Gen 3 link put at 19-53% of a
  round. The offloaded load gives back its fixed part's RAM instead (ADR 0055).

## Consequences

- A machine with a 96 GB card serves Flash-Next with far less RAM, and the whole n-gram table fits beside it on
  64 GB; decode, TTFT and greedy text are unchanged or better, with no miss left.
- Whether the residency phase of a load is shorter (no second copy, pool to VRAM) or longer (one synchronous copy
  per record from pageable buffers) was not settled. Inferred from the admission bench, a cold load is disk-bound.
