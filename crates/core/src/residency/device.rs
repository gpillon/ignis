//! Expert residency's device side (spec flash-next/03): the flat C ABI of
//! `kernel/include/ignis_residency.h`, 1:1, and an owning handle over it.
//!
//! The leaf object holds the pinned host expert pool, the eight class pools,
//! the staging ring and every table; [`DeviceResidency`] frees all of it on
//! drop, so the loaded model owns it and nothing is process-wide. Its steps
//! are the CPU policy model's ([`ResidencyModel::step`](super::ResidencyModel::step)),
//! exactly: the leaf's residency test replays the model's committed outcomes,
//! and `crates/core/tests/expert_residency_gpu.rs` compares the two on random
//! traces.
//!
//! Our own implementation, with no port claim (ADR 0010 / ADR 0043).

#![cfg(feature = "cuda")]

use std::ffi::CStr;
use std::os::raw::c_void;
use std::ptr::NonNull;
use std::sync::Arc;

use super::class::{ClassSet, ExpertCatalog, KClass, Projection, ProjectionId};
use crate::expert_format::{format_of_tag, slot_tag};
use super::counters::{ResidencyCounters, ResidencyMirror, COUNTERS_BYTES};
pub use super::load::NO_HOST_COPY;
use super::policy::{max_lru_slots, Admission, Lend, Phase, PrefetchBudget, Rebalance};
use crate::moe::MoeSlot;

/// `prefetch_budget_one_row_bytes` meaning "no budget".
pub const NO_BUDGET: u64 = u64::MAX;

/// The descriptor's two budget words for a policy model's budget:
/// `prefetch_budget_one_row_bytes` and `prefetch_budget_per_row_bytes`, or
/// [`NO_BUDGET`] and 0 for none.
pub fn budget_words(budget: Option<PrefetchBudget>) -> (u64, u64) {
    budget.map_or((NO_BUDGET, 0), |b| (b.one_row_bytes, b.per_row_bytes))
}
/// The status of a step whose ids name an expert outside the catalog.
pub const STATUS_INVALID: u32 = 0x100;
/// The status of a device-only residency's step that would miss: it has no
/// host pool to copy from, so the step is refused and changes nothing.
pub const STATUS_NO_HOST: u32 = 0x200;
/// Bit 31 of a report entry: the projection went to the staging ring.
pub const STAGING_BIT: u32 = 0x8000_0000;
/// The lists of a step's report, in [`DeviceReport::lists`] order.
pub const LISTS: usize = 6;

/// 1:1 with `struct ignis_residency_desc`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidencyDesc {
    pub layers: u32,
    pub experts: u32,
    pub capacity: [u32; KClass::COUNT],
    pub record_bytes: [u64; KClass::COUNT],
    pub max_tokens: u32,
    pub lookahead_width: u32,
    pub prefill_lookahead_width: u32,
    /// Experts a token selects: the ids a step reads per row.
    pub top_k: u32,
    /// A one-row decode step's prefetch budget, or [`NO_BUDGET`].
    pub prefetch_budget_one_row_bytes: u64,
    /// Added to it for each further row of a decode step's lookahead.
    pub prefetch_budget_per_row_bytes: u64,
    pub staging_half_bytes: u64,
    pub host_pool_bytes: u64,
    pub copy_blocks: u32,
    pub report: u32,
    /// Pinned slots per class past its `capacity` LRU slots: as many keys of
    /// the class whose pool offset is [`NO_HOST_COPY`] (GitHub #329 item 12).
    pub pinned: [u32; KClass::COUNT],
    /// Rebalancing across the class pools; [`RebalanceDesc::OFF`] is the
    /// fixed split.
    pub rebalance: RebalanceDesc,
    /// The staging ring lent to the LRU between forwards; [`LendDesc::OFF`]
    /// lends nothing.
    pub lend: LendDesc,
    /// GitHub #934 (ADR 0113): the solo read's block before the ring -- the
    /// program's buffers at its prefill chunk, never lent, and the loan its
    /// buffers at the solo width add -- and the loan's own lent slots per
    /// class, cut from the loan's start and lent and handed back apart from
    /// the ring's ([`DeviceResidency::lend_solo`], [`DeviceResidency::take_solo`]).
    /// All 0: the ring alone.
    pub solo_narrow_bytes: u64,
    pub solo_lent_bytes: u64,
    pub solo_lent_slots: [u32; KClass::COUNT],
}

/// 1:1 with `struct ignis_residency_lend_desc`: the policy model's [`Lend`] and
/// the bytes its extents are cut to. All 0 lends nothing.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LendDesc {
    pub slots: [u32; KClass::COUNT],
    pub extent_bytes: u64,
}

impl LendDesc {
    /// Nothing lent: no extent, no table, no launch.
    pub const OFF: Self = Self { slots: [0; KClass::COUNT], extent_bytes: 0 };

    /// The descriptor of `lend` (none: [`Self::OFF`]) cut into extents of
    /// `extent_bytes`: the policy model's `set_lend`.
    pub fn new(lend: Option<Lend>, extent_bytes: u64) -> Self {
        match lend {
            Some(l) if !l.is_empty() => Self { slots: l.slots, extent_bytes },
            _ => Self::OFF,
        }
    }
}

/// 1:1 with `struct ignis_residency_lending`: what lending holds and did.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceLending {
    /// The LRU slots each class holds lent now (within its capacity).
    pub lent: [u32; KClass::COUNT],
    pub lends: u64,
    pub hand_backs: u64,
    /// The projections the hand-backs evicted.
    pub hand_back_evicted: u64,
    /// The bytes the hand-backs copied out of the lent memory, VRAM to VRAM.
    pub relocated_bytes: u64,
}

/// 1:1 with `struct ignis_residency_rebalance`: the policy model's
/// [`Rebalance`] and each class's most LRU slots. All 0 is the fixed split.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RebalanceDesc {
    pub period_rounds: u32,
    pub ratio_permille: u32,
    pub extent_bytes: u64,
    pub min_slots: u32,
    /// Per class, its projections less its pinned ones. A class's capacity
    /// may pass it (spare slots it never fills): it then receives no extent.
    pub max_slots: [u32; KClass::COUNT],
    pub min_gain_permille: u32,
}

impl RebalanceDesc {
    /// The fixed split: no extent, no check, no launch.
    pub const OFF: Self = Self { period_rounds: 0, ratio_permille: 0, extent_bytes: 0, min_slots: 0, max_slots: [0; KClass::COUNT], min_gain_permille: 0 };

    /// The descriptor of `settings` (none: [`Self::OFF`]) over `catalog`,
    /// whose classes hold `pinned` pinned slots: the policy model's
    /// `set_rebalance` after its `pin`.
    pub fn new(settings: Option<Rebalance>, catalog: &ExpertCatalog, pinned: [u32; KClass::COUNT]) -> Self {
        let Some(r) = settings else { return Self::OFF };
        Self {
            period_rounds: r.period_rounds,
            ratio_permille: r.ratio_permille,
            extent_bytes: r.extent_bytes,
            min_slots: r.min_slots,
            max_slots: max_lru_slots(catalog, pinned),
            min_gain_permille: r.min_gain_permille,
        }
    }
}

/// 1:1 with `struct ignis_residency_plan`: the device bytes a residency
/// reserves at load, each part rounded up to 256 bytes (ADR 0030).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResidencyPlanBytes {
    pub pools: u64,
    pub staging: u64,
    pub tables: u64,
    pub total: u64,
}

/// 1:1 with `struct ignis_residency_counters`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RawCounters {
    hits: [[u64; 2]; KClass::COUNT],
    misses: [[u64; 2]; KClass::COUNT],
    prefetch_issued: u64,
    prefetch_used: u64,
    bytes_moved: [u64; 2],
    stall_nanos: [u64; 2],
}

/// 1:1 with `struct ignis_residency_report`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RawReport {
    status: u32,
    count: [u32; LISTS],
    reserved: u32,
    bytes_moved: u64,
}

/// 1:1 with `struct ignis_residency_layout`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ResidencyLayout {
    pub pool: [*const c_void; KClass::COUNT],
    pub pool_bytes: [u64; KClass::COUNT],
    pub ring: *const c_void,
    pub ring_bytes: u64,
}

#[repr(C)]
struct RawResidency {
    _private: [u8; 0],
}

mod ffi {
    use super::*;
    use std::os::raw::c_char;

    unsafe extern "C" {
        pub fn ignis_residency_plan_bytes(desc: *const ResidencyDesc, plan: *mut ResidencyPlanBytes) -> i32;
        pub fn ignis_residency_create(
            desc: *const ResidencyDesc,
            k2: *const u8,
            pool_offsets: *const u64,
            out: *mut *mut RawResidency,
        ) -> i32;
        pub fn ignis_residency_free(r: *mut RawResidency);
        pub fn ignis_residency_host_pool(r: *mut RawResidency) -> *mut c_void;
        pub fn ignis_residency_slot_table(r: *mut RawResidency, layer: u32) -> *const MoeSlot;
        pub fn ignis_residency_warm_start(r: *mut RawResidency, keys: *const u32, n: u32, admitted: *mut u32) -> i32;
        pub fn ignis_residency_admit(
            r: *mut RawResidency,
            keys: *const u32,
            n: u32,
            src: *const u8,
            src_offsets: *const u64,
        ) -> i32;
        pub fn ignis_residency_admit_finish(r: *mut RawResidency) -> i32;
        pub fn ignis_residency_step(
            r: *mut RawResidency,
            layer: u32,
            phase: u32,
            ids: *const i32,
            tokens: u32,
            lookahead_logits: *const f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn ignis_residency_step_ranked(
            r: *mut RawResidency,
            layer: u32,
            phase: u32,
            ids: *const i32,
            tokens: u32,
            lookahead: *const i32,
            rows: u32,
            stride: u32,
            stream: *mut c_void,
        ) -> i32;
        pub fn ignis_residency_join(r: *mut RawResidency, stream: *mut c_void) -> i32;
        pub fn ignis_residency_read_counters(r: *mut RawResidency, out: *mut RawCounters) -> i32;
        pub fn ignis_residency_read_occupancy(r: *mut RawResidency, out: *mut u32) -> i32;
        pub fn ignis_residency_read_capacity(r: *mut RawResidency, out: *mut u32, transfers: *mut u64) -> i32;
        pub fn ignis_residency_lend(r: *mut RawResidency, stream: *mut c_void) -> i32;
        pub fn ignis_residency_hand_back(r: *mut RawResidency, stream: *mut c_void) -> i32;
        pub fn ignis_residency_take_ring(r: *mut RawResidency, stream: *mut c_void) -> i32;
        pub fn ignis_residency_solo_block(
            r: *const RawResidency,
            base: *mut *mut c_void,
            narrow_bytes: *mut u64,
            wide_bytes: *mut u64,
        ) -> i32;
        pub fn ignis_residency_take_solo(r: *mut RawResidency, stream: *mut c_void) -> i32;
        pub fn ignis_residency_lend_solo(r: *mut RawResidency, stream: *mut c_void) -> i32;
        pub fn ignis_residency_read_lending(r: *mut RawResidency, out: *mut DeviceLending) -> i32;
        pub fn ignis_residency_set_mirror(r: *mut RawResidency, host: *mut c_void) -> i32;
        pub fn ignis_residency_last_report(
            r: *mut RawResidency,
            layer: u32,
            head: *mut RawReport,
            entries: *mut u32,
            capacity: u32,
        ) -> i32;
        pub fn ignis_residency_get_layout(r: *mut RawResidency, out: *mut ResidencyLayout) -> i32;
        pub fn ignis_residency_last_error() -> *const c_char;
    }
}

/// The leaf's message for the most recent failed residency call on this thread.
pub fn last_error() -> String {
    unsafe { CStr::from_ptr(ffi::ignis_residency_last_error()) }.to_string_lossy().into_owned()
}

fn check(rc: i32) -> Result<(), String> {
    if rc == 0 { Ok(()) } else { Err(last_error()) }
}

/// The plan lines a residency of `desc` reserves: the leaf's own numbers.
pub fn plan_bytes(desc: &ResidencyDesc) -> Result<ResidencyPlanBytes, String> {
    let mut plan = ResidencyPlanBytes::default();
    check(unsafe { ffi::ignis_residency_plan_bytes(desc, &mut plan) })?;
    Ok(plan)
}

/// A projection's key: `(layer * experts + expert) * 2 + projection`, its
/// index in the concatenated slot tables.
pub fn key(experts: u16, id: ProjectionId) -> u32 {
    (u32::from(id.layer) * u32::from(experts) + u32::from(id.expert)) * 2
        + u32::from(id.projection == Projection::Down)
}

/// The projection a key names.
pub fn projection_of(experts: u16, key: u32) -> ProjectionId {
    let projection = if key & 1 == 1 { Projection::Down } else { Projection::GateUp };
    let e = key / 2;
    ProjectionId::new((e / u32::from(experts)) as u16, (e % u32::from(experts)) as u16, projection)
}

/// The slot tags ([`slot_tag`]) and the records' host-pool offsets in key
/// order, from a catalog whose records are packed back to back (the binder's
/// expert pool).
pub fn packed_layout(catalog: &ExpertCatalog) -> (Vec<u8>, Vec<u64>, u64) {
    packed_layout_without(catalog, |_| false)
}

/// [`packed_layout`] with no place in the pool for the projections `pinned`
/// names: their offset is [`NO_HOST_COPY`], the others still back to back.
pub fn packed_layout_without(catalog: &ExpertCatalog, pinned: impl Fn(ProjectionId) -> bool) -> (Vec<u8>, Vec<u64>, u64) {
    let mut k2 = Vec::new();
    let mut offsets = Vec::new();
    let mut at = 0u64;
    for layer in 0..catalog.layers() {
        for expert in 0..catalog.experts() {
            for projection in Projection::ALL {
                let id = ProjectionId::new(layer, expert, projection);
                k2.push(slot_tag(catalog.class_of(id).format));
                if pinned(id) {
                    offsets.push(NO_HOST_COPY);
                } else {
                    offsets.push(at);
                    at += catalog.bytes(id);
                }
            }
        }
    }
    (k2, offsets, at)
}

/// One step's outcome as the leaf reports it (a residency created with
/// `report`), lists in key order like
/// [`StepOutcome`](super::StepOutcome)'s.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DeviceReport {
    pub status: u32,
    pub hits: Vec<ProjectionId>,
    pub prefetch_hits: Vec<ProjectionId>,
    pub misses: Vec<(ProjectionId, Admission)>,
    pub evictions: Vec<ProjectionId>,
    pub prefetches: Vec<(ProjectionId, Admission)>,
    pub prefetch_dropped: Vec<ProjectionId>,
    pub bytes_moved: u64,
}

/// The leaf's residency object, freed on drop.
pub struct DeviceResidency {
    raw: NonNull<RawResidency>,
    desc: ResidencyDesc,
    /// The K map, key order: an admitted record's class, so its length is
    /// checked before the leaf copies it.
    k2: Vec<u8>,
    /// Kept past the free, which unregisters it, so its readers never see
    /// freed memory.
    mirror: Option<Arc<ResidencyMirror>>,
}

// The mirror (`struct ignis_residency_mirror`, `MIRROR_BYTES` in
// `counters.rs`) opens with the counters this reads.
const _: () = assert!(COUNTERS_BYTES == std::mem::size_of::<RawCounters>());

// The descriptor, held to the layout the header's own static_asserts pin
// (`kernel/include/ignis_residency.h`), and lending's state to its struct's.
const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(size_of::<RebalanceDesc>() == 56 && offset_of!(RebalanceDesc, extent_bytes) == 8);
    assert!(offset_of!(RebalanceDesc, max_slots) == 20);
    assert!(size_of::<LendDesc>() == 40 && offset_of!(LendDesc, extent_bytes) == 32);
    assert!(size_of::<ResidencyDesc>() == 336 && offset_of!(ResidencyDesc, lend) == 248);
    assert!(offset_of!(ResidencyDesc, solo_narrow_bytes) == 288 && offset_of!(ResidencyDesc, solo_lent_slots) == 304);
    assert!(offset_of!(ResidencyDesc, prefill_lookahead_width) == 112 && offset_of!(ResidencyDesc, top_k) == 116);
    assert!(offset_of!(ResidencyDesc, prefetch_budget_one_row_bytes) == 120);
    assert!(offset_of!(ResidencyDesc, prefetch_budget_per_row_bytes) == 128);
    assert!(offset_of!(ResidencyDesc, copy_blocks) == 152 && offset_of!(ResidencyDesc, pinned) == 160);
    assert!(offset_of!(ResidencyDesc, rebalance) == 192);
    assert!(size_of::<DeviceLending>() == 64 && offset_of!(DeviceLending, lends) == 32);
};

// The handle is used from one thread at a time; the leaf has no thread
// affinity beyond the CUDA context.
unsafe impl Send for DeviceResidency {}

impl DeviceResidency {
    /// Creates the residency: every pool empty, every slot-table entry
    /// ABSENT, and the pinned host pool allocated for the caller to fill --
    /// or, with `host_pool_bytes` 0, none: a device-only residency, whose
    /// every record the caller admits ([`Self::admit`]) and whose
    /// `pool_offsets` may be empty.
    pub fn new(desc: &ResidencyDesc, k2: &[u8], pool_offsets: &[u64]) -> Result<Self, String> {
        let keys = desc.layers as usize * desc.experts as usize * 2;
        let device_only = desc.host_pool_bytes == 0;
        if k2.len() != keys || (pool_offsets.len() != keys && !(device_only && pool_offsets.is_empty())) {
            return Err(format!("residency: {keys} keys, {} K values and {} offsets", k2.len(), pool_offsets.len()));
        }
        let offsets = if pool_offsets.is_empty() { std::ptr::null() } else { pool_offsets.as_ptr() };
        let mut raw = std::ptr::null_mut();
        check(unsafe { ffi::ignis_residency_create(desc, k2.as_ptr(), offsets, &mut raw) })?;
        Ok(Self {
            raw: NonNull::new(raw).ok_or_else(|| "residency: created nothing".to_owned())?,
            desc: *desc,
            k2: k2.to_vec(),
            mirror: None,
        })
    }

    /// Mirror the counts and the slots in use into `mirror`, for a host
    /// reader to read with no CUDA call; before the first step.
    pub fn mirror(&mut self, mirror: Arc<ResidencyMirror>) -> Result<(), String> {
        if self.mirror.is_some() {
            return Err("residency: already mirrored".to_owned());
        }
        let status = unsafe { ffi::ignis_residency_set_mirror(self.raw.as_ptr(), mirror.as_mut_ptr()) };
        // Kept whatever the outcome: a call that failed may have registered it.
        self.mirror = Some(mirror);
        check(status)
    }

    pub fn desc(&self) -> &ResidencyDesc {
        &self.desc
    }

    /// The classes of its records' expert format (GitHub #846), read off
    /// their slot tags: the leaf holds one format for every key.
    pub fn classes(&self) -> ClassSet {
        self.k2.first().and_then(|&tag| format_of_tag(tag)).map_or(ClassSet::Trellis, ClassSet::of)
    }

    /// The leaf object, for a Flash-Next load to borrow
    /// (`ignis_model_load_options::residency`): the load must be freed
    /// before this residency is (GitHub #302).
    pub fn as_raw(&self) -> *mut std::ffi::c_void {
        self.raw.as_ptr().cast()
    }

    /// The pinned host expert pool, for the loader to fill; `None` on a
    /// device-only residency, which has none.
    pub fn host_pool_mut(&mut self) -> Option<&mut [u8]> {
        let base = unsafe { ffi::ignis_residency_host_pool(self.raw.as_ptr()) } as *mut u8;
        if base.is_null() {
            return None;
        }
        Some(unsafe { std::slice::from_raw_parts_mut(base, self.desc.host_pool_bytes as usize) })
    }

    /// A device-only residency's admission, or the pinned keys' beside a
    /// host pool: each key takes the next free slot of its class (a pinned
    /// key, the next pinned one), its record copied from `src` at the
    /// matching offset. Before the warm start and the first step;
    /// [`Self::admit_finish`] closes it.
    pub fn admit(&mut self, keys: &[u32], src: &[u8], offsets: &[u64]) -> Result<(), String> {
        if keys.len() != offsets.len() {
            return Err(format!("residency: {} keys and {} offsets to admit", keys.len(), offsets.len()));
        }
        for (i, (&key, &at)) in keys.iter().zip(offsets).enumerate() {
            let class = self.class_of_key(key)?;
            let end = at.checked_add(self.desc.record_bytes[class]);
            if end.is_none_or(|end| end > src.len() as u64) {
                return Err(format!("residency: record {i} (key {key}) runs past its {}-byte buffer", src.len()));
            }
        }
        check(unsafe {
            ffi::ignis_residency_admit(self.raw.as_ptr(), keys.as_ptr(), keys.len() as u32, src.as_ptr(), offsets.as_ptr())
        })
    }

    /// Closes the admission: refused unless every projection (device-only)
    /// or every pinned one was admitted, since no step could serve a missing
    /// one.
    pub fn admit_finish(&mut self) -> Result<(), String> {
        check(unsafe { ffi::ignis_residency_admit_finish(self.raw.as_ptr()) })
    }

    /// The class slot of `key`, from the slot tags the residency was made
    /// with.
    fn class_of_key(&self, key: u32) -> Result<usize, String> {
        let keys = self.desc.layers * self.desc.experts * 2;
        if key >= keys {
            return Err(format!("residency: key {key} is outside the {keys}-key catalog"));
        }
        let tag = self.k2[key as usize];
        let format = format_of_tag(tag).ok_or_else(|| format!("residency: key {key} has the slot tag {tag}"))?;
        Ok(KClass::of(Projection::ALL[(key & 1) as usize], format).index())
    }

    /// Layer `layer`'s device slot table, what the expert ops take.
    pub fn slot_table(&self, layer: u32) -> *const MoeSlot {
        unsafe { ffi::ignis_residency_slot_table(self.raw.as_ptr(), layer) }
    }

    /// The optional warm start, hottest first; how many were admitted.
    pub fn warm_start(&mut self, hottest_first: &[ProjectionId]) -> Result<usize, String> {
        let experts = self.desc.experts as u16;
        // A projection outside the catalog is skipped, as the policy skips it; its key
        // would otherwise alias another layer's.
        let keys: Vec<u32> = hottest_first
            .iter()
            .filter(|id| u32::from(id.layer) < self.desc.layers && id.expert < experts)
            .map(|&id| key(experts, id))
            .collect();
        let mut admitted = 0u32;
        check(unsafe {
            ffi::ignis_residency_warm_start(self.raw.as_ptr(), keys.as_ptr(), keys.len() as u32, &mut admitted)
        })?;
        Ok(admitted as usize)
    }

    /// One layer step, the lookahead given as the next router's fp32 logits.
    ///
    /// # Safety
    /// `ids` is a device `[tokens][10]` int32 buffer and `lookahead_logits`
    /// null or a device `[tokens][experts]` fp32 buffer, both live until the
    /// stream has run the step.
    pub unsafe fn step(
        &mut self,
        layer: u32,
        phase: Phase,
        ids: *const i32,
        tokens: u32,
        lookahead_logits: *const f32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        check(unsafe {
            ffi::ignis_residency_step(self.raw.as_ptr(), layer, phase.index() as u32, ids, tokens, lookahead_logits, stream)
        })
    }

    /// One layer step with the lookahead already ranked.
    ///
    /// # Safety
    /// `ids` is a device `[tokens][10]` int32 buffer and `lookahead` null or a
    /// device `[rows][stride]` int32 buffer, both live until the stream has
    /// run the step.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn step_ranked(
        &mut self,
        layer: u32,
        phase: Phase,
        ids: *const i32,
        tokens: u32,
        lookahead: *const i32,
        rows: u32,
        stride: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        check(unsafe {
            ffi::ignis_residency_step_ranked(
                self.raw.as_ptr(),
                layer,
                phase.index() as u32,
                ids,
                tokens,
                lookahead,
                rows,
                stride,
                stream,
            )
        })
    }

    /// Joins the last step's prefetch copies into `stream`.
    pub fn join(&mut self, stream: *mut c_void) -> Result<(), String> {
        check(unsafe { ffi::ignis_residency_join(self.raw.as_ptr(), stream) })
    }

    /// What the device counted; waits for its work.
    pub fn counters(&self) -> Result<ResidencyCounters, String> {
        let mut raw = RawCounters::default();
        check(unsafe { ffi::ignis_residency_read_counters(self.raw.as_ptr(), &mut raw) })?;
        Ok(ResidencyCounters {
            hits: raw.hits,
            misses: raw.misses,
            prefetch_issued: raw.prefetch_issued,
            prefetch_used: raw.prefetch_used,
            bytes_moved: raw.bytes_moved,
            stall_nanos: raw.stall_nanos,
        })
    }

    /// Slots holding a projection, per class in `KClass::index` order (the
    /// policy model's `occupancy`); waits for the device.
    pub fn slots_in_use(&self) -> Result<[u32; KClass::COUNT], String> {
        let mut out = [0u32; KClass::COUNT];
        check(unsafe { ffi::ignis_residency_read_occupancy(self.raw.as_ptr(), out.as_mut_ptr()) })?;
        Ok(out)
    }

    /// LRU slots per class now (the policy model's `capacity`) and the
    /// extents rebalancing moved; waits for the device.
    pub fn capacity(&self) -> Result<([u32; KClass::COUNT], u64), String> {
        let mut out = [0u32; KClass::COUNT];
        let mut transfers = 0u64;
        check(unsafe { ffi::ignis_residency_read_capacity(self.raw.as_ptr(), out.as_mut_ptr(), &mut transfers) })?;
        Ok((out, transfers))
    }

    /// Lend the staging ring to the class pools (the policy model's
    /// [`lend`](super::ResidencyModel::lend)), on `stream`, the one the steps
    /// run on ([`Model::stream`](crate::model_load::Model::stream)); returns
    /// once it ran. Between forwards only; nothing while lent. `&self`: the
    /// leaf calls it under the engine's one lock, as it steps.
    pub fn lend(&self, stream: *mut c_void) -> Result<(), String> {
        check(unsafe { ffi::ignis_residency_lend(self.raw.as_ptr(), stream) })
    }

    /// Hand the ring's lent slots back (the policy model's
    /// [`hand_back`](super::ResidencyModel::hand_back)), on `stream`, as
    /// [`Self::lend`]; returns once it ran, the ring free, the solo read's
    /// loan still lent (GitHub #934). Before every prefill and every encode
    /// that may write the ring, which the device refuses while lent; nothing
    /// while nothing is lent.
    pub fn hand_back(&self, stream: *mut c_void) -> Result<(), String> {
        check(unsafe { ffi::ignis_residency_hand_back(self.raw.as_ptr(), stream) })
    }

    /// Take the staging ring as an encode takes it before writing it
    /// (ADR 0087): the last step's prefetch copies joined into `stream`, as
    /// [`Self::join`]. Refused while lent, joining nothing: the ring is the
    /// class pools' until a [`Self::hand_back`].
    pub fn take_ring(&self, stream: *mut c_void) -> Result<(), String> {
        check(unsafe { ffi::ignis_residency_take_ring(self.raw.as_ptr(), stream) })
    }

    /// GitHub #934: the solo read's block (the descriptor's
    /// `solo_narrow_bytes`): its base, the bytes of the program's buffers at
    /// its prefill chunk, and those with the loan. Refused with no block.
    pub fn solo_block(&self) -> Result<(*mut c_void, u64, u64), String> {
        let (mut base, mut narrow, mut wide) = (std::ptr::null_mut(), 0, 0);
        check(unsafe { ffi::ignis_residency_solo_block(self.raw.as_ptr(), &mut base, &mut narrow, &mut wide) })?;
        Ok((base, narrow, wide))
    }

    /// GitHub #934: take the solo read's loan as a span wider than the
    /// chunk takes it before carving its buffers over it: its lent slots
    /// handed back when lent (the policy model's
    /// [`hand_back_solo`](super::ResidencyModel::hand_back_solo)), then the
    /// last step's copies joined, as [`Self::take_ring`]. Refused with no
    /// block.
    pub fn take_solo(&self, stream: *mut c_void) -> Result<(), String> {
        check(unsafe { ffi::ignis_residency_take_solo(self.raw.as_ptr(), stream) })
    }

    /// GitHub #934: lend the solo read's loan to the class pools again (the
    /// policy model's [`lend_solo`](super::ResidencyModel::lend_solo)), as
    /// [`Self::lend`] lends the ring. Refused with no block.
    pub fn lend_solo(&self, stream: *mut c_void) -> Result<(), String> {
        check(unsafe { ffi::ignis_residency_lend_solo(self.raw.as_ptr(), stream) })
    }

    /// What lending holds and did; waits for the device.
    pub fn lending(&self) -> Result<DeviceLending, String> {
        let mut out = DeviceLending::default();
        check(unsafe { ffi::ignis_residency_read_lending(self.raw.as_ptr(), &mut out) })?;
        Ok(out)
    }

    /// The outcome of the last step of `layer`, every list sorted into key
    /// order; waits for the device.
    pub fn last_report(&self, layer: u32) -> Result<DeviceReport, String> {
        let capacity = 4 * self.desc.experts;
        let mut head = RawReport::default();
        let mut entries = vec![0u32; LISTS * capacity as usize];
        check(unsafe {
            ffi::ignis_residency_last_report(self.raw.as_ptr(), layer, &mut head, entries.as_mut_ptr(), capacity)
        })?;
        let experts = self.desc.experts as u16;
        let list = |l: usize| -> Vec<u32> {
            let start = l * capacity as usize;
            let mut v = entries[start..start + head.count[l] as usize].to_vec();
            v.sort_unstable_by_key(|k| k & !STAGING_BIT);
            v
        };
        let ids = |l: usize| list(l).into_iter().map(|k| projection_of(experts, k)).collect::<Vec<_>>();
        let admitted = |l: usize| {
            list(l)
                .into_iter()
                .map(|k| {
                    let admission = if k & STAGING_BIT != 0 { Admission::Staging } else { Admission::Slot };
                    (projection_of(experts, k & !STAGING_BIT), admission)
                })
                .collect::<Vec<_>>()
        };
        if head.status != 0 {
            return Ok(DeviceReport { status: head.status, ..Default::default() });
        }
        Ok(DeviceReport {
            status: 0,
            hits: ids(0),
            prefetch_hits: ids(1),
            misses: admitted(2),
            evictions: ids(3),
            prefetches: admitted(4),
            prefetch_dropped: ids(5),
            bytes_moved: head.bytes_moved,
        })
    }

    /// Where the pools and the ring sit.
    pub fn layout(&self) -> Result<ResidencyLayout, String> {
        let mut out = ResidencyLayout {
            pool: [std::ptr::null(); KClass::COUNT],
            pool_bytes: [0; KClass::COUNT],
            ring: std::ptr::null(),
            ring_bytes: 0,
        };
        check(unsafe { ffi::ignis_residency_get_layout(self.raw.as_ptr(), &mut out) })?;
        Ok(out)
    }
}

impl Drop for DeviceResidency {
    fn drop(&mut self) {
        unsafe { ffi::ignis_residency_free(self.raw.as_ptr()) }
    }
}
