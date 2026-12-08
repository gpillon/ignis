//! **Expert residency** for Flash-Next (spec flash-next/03, GitHub #301):
//! where each expert projection lives at each moment — all of them in one
//! pinned host pool for the life of the load, a fixed-size cache of them in
//! VRAM replaced by recency, and the ones the next layer will probably need
//! copied ahead by the next layer's router.
//!
//! The CPU side, with no device code:
//! - [`class`]: the unit residency moves (one expert projection) and its
//!   classes, a projection in one expert format (trellis's eight K classes,
//!   NVFP4's two), in eight class slots;
//! - [`policy`]: the replacement policy as a deterministic, trace-driven
//!   model — the contract the GPU implementation is tested against;
//! - [`plan`]: the host plan and residency's VRAM plan lines (ADR 0030),
//!   and [`host_memory`], the host plan's one measured input;
//! - [`load`]: the host expert pool's layout and its filling from the
//!   artifact's expert index;
//! - [`lend`]: the staging ring lent to the class pools between prefills,
//!   what it is cut into and when a load lends and hands back;
//! - [`counters`]: what residency counts, for the server to export;
//! - `device` (feature `cuda`): the leaf's residency object, the device
//!   side below, as an owning handle.
//!
//! # The device side (`kernel/include/ignis_residency.h`)
//!
//! The miss path was measured first (spec acceptance 3,
//! `docs/findings/2026-10-05-expert-miss-path-sm-copy-matches-the-copy-engine.md`):
//! an SM-driven copy from mapped pinned memory reaches 88-112% of the copy
//! engine, so residency is **device-resident** and decode stays one CUDA
//! graph. Every structure below belongs to the loaded Flash-Next model and
//! is freed in its drop path; none is process-wide.
//!
//! - **Host pool:** one `cudaHostAlloc(Mapped | Portable)` of
//!   [`ExpertCatalog::total_bytes`], filled at load layer by layer from the
//!   artifact's expert index (offset per (layer, expert, projection)).
//! - **Device, reserved at load as [`ExpertCachePlan`]'s lines:** the
//!   class pools, one per class slot; the prefill staging ring, two layers of the projections
//!   outside the fixed part (none on a device-only load, which never stages:
//!   [`staging_ring_bytes_for`]); the tables — per projection its
//!   slot-table entry (`crate::moe::MoeSlot`, 16 bytes: device address and
//!   its format's tag, `k2`, a layer's table indexed `expert · 2 + projection`, what spec 02's
//!   expert kernels read) and its slot (or none), per slot its owner key and
//!   stamp, and the clock.
//! - **A non-resident projection's entry is always `MoeSlot::ABSENT`** (a
//!   null record): the table starts that way, an eviction writes it back in
//!   the same resolve that hands the slot to its new owner, and a staged
//!   projection's entry returns to it when the ring releases its layer. The
//!   expert kernels trap on a selected `ABSENT` entry, in every build, so a
//!   stale address is never left to be read as some other projection's
//!   bytes.
//! - **Per layer step, on the compute stream:** a *resolve* kernel takes the
//!   router's selection (and the next router's lookahead) and does exactly
//!   [`ResidencyModel::step`] — hits stamped, victims the first unpinned
//!   slots by `(stamp, key)` with key `layer · 1024 + expert · 2 +
//!   projection` (the canonical order), misses and prefetches written as
//!   copy jobs and into the slot table; a *copy* kernel of about 8-16 blocks
//!   (the finding's best grid) moves the jobs from the mapped pool; the
//!   expert kernel follows. Prefetch jobs run on a second captured stream
//!   beside the expert kernel and join before the next resolve. They are
//!   taken in rank order (every lane's best expert first) and held to a
//!   per-step byte budget, a candidate that would pass it skipped, since
//!   unbudgeted W = 16 asks the link for more than a decode step lasts
//!   (7.2 ms of transfers per 6 ms step at one lane, 29 at three, on the
//!   study's routing). The budget grows with the step's rows: the default
//!   ([`default_prefetch_budget`]) is the line through what served best at
//!   one lane and at three. A prefill step takes no
//!   budget and its own width of each token's ranking
//!   (`prefill_lookahead_width`: the router's top-k on Flash-Next, since
//!   every rank past it is link time a chunk waits on). Launch shapes are
//!   fixed; the job count lives in device memory.
//! - **Tested against this module:** the GPU replay drives resolve and copy
//!   with recorded traces and reads back each step's hits, misses and
//!   evictions, which must equal [`StepOutcome`]'s.
//! - **Counts:** the resolve kernel keeps [`ResidencyCounters`]' counts in a
//!   small device block the telemetry interval reads off the critical path.
//! - **Rebalancing** ([`ResidencyModel::set_rebalance`], the descriptor's
//!   `rebalance`): each class's LRU slots are cut into extents, each with its
//!   device address and its class; a slot's address is its extent's plus its
//!   offset there. The demand resolve of a decode step of layer 0 runs the
//!   round's rebalance before it classifies; moving an extent evicts the
//!   donor's oldest projections, queues the rest of the extent's as
//!   relocation copies into the donor's free slots (a VRAM-to-VRAM copy the
//!   step launches before its demand copy, timed into the decode stall),
//!   shifts the donor's later slots down and appends the extent's new slots
//!   to the recipient's. With it off the pools, the launches and every
//!   outcome are the fixed split's; the tables differ only in how a pinned
//!   key's slot is marked (a bit, not an index past its class's LRU slots)
//!   and in the per-class capacity the device state now holds.
//! - **Lending** ([`ResidencyModel::set_lend`], the descriptor's `lend`):
//!   the staging ring is cut, at load, into extents of lent slots per class
//!   that join no class until `ignis_residency_lend` appends them after their
//!   class's slots; `ignis_residency_hand_back` evicts each class's oldest past
//!   its own slots, copies the survivors out of each lent extent into free own
//!   slots (VRAM to VRAM, an extent at a time) and parks the extents. Both run
//!   between forwards, eagerly, called by the host (the server's leaf on a
//!   [`LendSchedule`]). With nothing lent the descriptor, the tables and every
//!   launch are what they were without lending.

pub mod class;
pub mod counters;
#[cfg(feature = "cuda")]
pub mod device;
pub mod host_memory;
pub mod lend;
pub mod load;
pub mod plan;
pub mod policy;

pub use class::{CatalogMismatch, ClassSet, ExpertCatalog, KBits, KClass, Projection, ProjectionId};
pub use host_memory::available_physical_bytes;
pub use counters::{LendingCounters, ResidencyCounters, ResidencyMirror};
pub use plan::{
    ClassPool, EXPERT_CACHE_FLOOR_BYTES, ExpertCachePlan, ExpertCachePlanError,
    ExpertCacheRequest, ExpertSplit, ExpertTraffic, DEFAULT_HOST_MARGIN_BYTES, FixedPartShort, HOST_PLAN_LINES,
    human_bytes, HostPlan, HostPlanError,
    HostPlanRequest, MEASURED_ONE_ROW_PREFETCH_BUDGET_BYTES, MEASURED_THREE_ROW_PREFETCH_BUDGET_BYTES,
    PinRefused, PinnedExperts, QWEN4_EXPERT_CACHE_FLOOR_BYTES, TrafficMismatch, default_prefetch_budget,
    expert_cache_floor_bytes, fixed_part, holds_every_expert, min_slots_per_class,
    ngram_hot_rows_room, offloaded_nvfp4_refusal, pin_hot_experts, plan_expert_cache, plan_host, prefill_staging_ring_bytes,
    residency_table_bytes, settle_staging_ring, staging_ring_bytes_for, staging_ring_bytes_outside, warm_start_order,
    STAGING_RING_SETTLE_PASSES, VISION_WAYS_OUT,
};
pub use lend::{lend_slots, ExpertLend, LendSchedule, DEFAULT_LEND_AFTER_ROUNDS};
pub use policy::{
    Admission, DEFAULT_PREFETCH_WIDTH, ExpertRebalance, HandBack, LayerStep, Lend, LendCounts, Phase, PolicyConfig,
    PrefetchBudget, Rebalance, ResidencyModel, StepError, StepOutcome, SwapError, Transfer,
};
