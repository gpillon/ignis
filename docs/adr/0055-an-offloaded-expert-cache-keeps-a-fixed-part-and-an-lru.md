---
status: accepted
---

# An offloaded expert cache keeps a fixed part without a host copy and an LRU

An offloaded expert model's load (Flash-Next, or Qwen4-35B-A3B under a budget short of its experts) splits its VRAM
expert cache in two. The **fixed part**, the **pinned hot set**, is the calibration-hottest whole experts, held in
their slots for the load's life with no copy in host RAM. The **LRU** is the rest: its experts move,
each with its copy in the **expert pool**, the pinned host allocation, which holds every projection outside the fixed
part. Every byte fixed is a byte of RAM back.

One field decides the split, per model and card class: `vram.pinned_expert_bytes`, the fixed part's bytes (whole
experts until they reach it), or `vram.expert_lru_bytes`, the LRU's (it keeps at least those, and the fixed part takes
the rest, hottest whole experts first). Both written by the operator are refused; the operator's beats the profile's
other. Unset, the profile's value; with none, the whole cache is the LRU. The `rtx5090` profile fixes 2 GiB of
Flash-Next's ([measured](../findings/2026-10-18-pinned-hot-set-measured-on-the-5090.md), after the
[study](../findings/2026-10-18-partial-exclusive-expert-pool.md): at most 1.1% of three-lane decode, greedy text
unchanged). Qwen4-35B-A3B's profiles name the LRU's bytes, as its replayed routing chose them
([finding](../findings/2026-12-08-qwen4-35b-a3bs-expert-cache-split-replayed-on-its-recorded-routing.md)).

- **The LRU keeps each class's minimum**: the slots of the widest decode step the load runs (under MTP a verify
  round's rows), which the split gives every class first and which neither the fixed part, nor rebalancing, nor a
  hand-back takes. An LRU asked for less gets it.
- **A pinned hot set's bytes the walk cannot reach while keeping that minimum are refused at plan time**, naming the
  most it can fix and where the bytes were set. The LRU's bytes are never refused.
- **One computation.** The plan, the host plan and the load split from the same call, and the plan line and the
  host plan name the field and the fixed part's, the LRU's and the expert pool's bytes.
- **A fixed key is a hit and nothing else**: never evicted, staged or copied; the device equals the CPU policy model
  step for step.
- **Rebalancing and lending (ADR 0107) act on the LRU only**: a class's lent slots stop at its projections less its
  fixed ones, and a lend waits until the fixed part is admitted.
- **Each model has its floor** (ADR 0045), `expert_cache_floor_bytes` in `residency/plan.rs` unless
  `vram.expert_cache_floor_bytes` names one; Qwen4-35B-A3B's where its writing alone falls to half the speed of
  every expert on the card (GitHub #863); Flash-Next's is not measured. A cache below it starts with a warning
  naming the settings that would free them, or with `vram.allow_expert_cache_below_floor` off is refused.
- **Device-only loads (ADR 0054) ignore the split**: every expert has its slot, none is in RAM.
- **The cache's `capacity` series counts the LRU's slots only**, lent ones included.

## Considered Options

- **A fixed part in the field's own default.** Profiles carry the values, so a load with no profile keeps its plans.
- **Both fields honoured at once**: the cache's rest unused.
- **Fix what the LRU never evicts.** Small (0.4-0.5 GB) and not known at load.
- **A fully exclusive pool**, victims written back: about 18 GB back for 20-70% of a round on a PCIe Gen 3 link.
- **Swaps** between the two parts:
  [replayed](../findings/2026-12-08-qwen4-35b-a3bs-expert-cache-split-replayed-on-its-recorded-routing.md), not
  built (idea #915).

## Consequences

- The expert pool and the process's RAM are smaller by exactly the fixed bytes.
- A load with a fixed part takes about 2 s longer to load its experts and logs what it fixed.
