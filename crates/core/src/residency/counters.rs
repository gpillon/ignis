//! What expert residency counts (spec flash-next/03): hits and misses per
//! class and phase, prefetches issued and used, bytes moved, the time the
//! expert kernels waited on their demand copies, from the first step on. Facts only: the server's
//! exposition names and renders them (ADR 0017), and nothing here knows it
//! exists.

use std::alloc::Layout;
use std::os::raw::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use super::class::KClass;

/// Everything residency counts, from the first step on. `[class][phase]`
/// arrays are indexed by class slot ([`KClass::index`]) and
/// [`Phase::ALL`](super::policy::Phase::ALL).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResidencyCounters {
    /// Selected projections already resident, or staged for their layer.
    pub hits: [[u64; 2]; KClass::COUNT],
    /// Selected projections copied in by their own step.
    pub misses: [[u64; 2]; KClass::COUNT],
    /// Projections copied ahead for the next layer.
    pub prefetch_issued: u64,
    /// Prefetched projections at their first use, whenever it comes.
    pub prefetch_used: u64,
    /// Bytes copied host-to-device, misses and prefetches, by phase.
    pub bytes_moved: [u64; 2],
    /// Time the expert kernels waited on their steps' demand copies, by
    /// phase: each copy from its first block's start to its last block's
    /// end (a step with no miss copies nothing and adds nothing), and,
    /// rebalancing, a decode round's relocation copy timed the same way, and,
    /// lending, a hand-back's copies out of the lent extents, timed so into
    /// the prefill stall: the prefill or the encode it precedes waits for
    /// them. The wait for a previous step's unfinished prefetch is not in it.
    /// The device times it; the CPU policy model has no clock and leaves it
    /// at zero.
    pub stall_nanos: [u64; 2],
}

/// The counts, the slots in use and the LRU slots per class as the device
/// mirrors them into host memory (`struct ignis_residency_mirror`): a page
/// of its own, page-locked and mapped by the residency it is handed to, which
/// writes the totals there at the last layer of every step, each demand copy
/// its phase's stall, a rebalance that moves an extent the LRU slots per class
/// and the extents moved, and a lend and a hand-back the slots in use, the
/// LRU slots per class and lending's totals (a hand-back's copies the prefill
/// stall), and nothing else writes the split or lending's totals (ADR 0107).
/// A reader on any thread reads it
/// with no CUDA call and no wait; it outlives the residency, which only
/// stops writing it, so a reader never holds device resources.
pub struct ResidencyMirror {
    cells: NonNull<MirrorCells>,
}

/// 1:1 with `struct ignis_residency_mirror`, each word an atomic: the device
/// stores every one whole.
#[repr(C)]
struct MirrorCells {
    hits: [[AtomicU64; 2]; KClass::COUNT],
    misses: [[AtomicU64; 2]; KClass::COUNT],
    prefetch_issued: AtomicU64,
    prefetch_used: AtomicU64,
    bytes_moved: [AtomicU64; 2],
    stall_nanos: [AtomicU64; 2],
    in_use: [AtomicU32; KClass::COUNT],
    capacity: [AtomicU32; KClass::COUNT],
    transfers: AtomicU64,
    lent_bytes: AtomicU64,
    lends: AtomicU64,
    hand_backs: AtomicU64,
    hand_back_evicted: AtomicU64,
    relocated_bytes: AtomicU64,
}

/// What lending holds and did, as the device mirrors it: the bytes of the
/// LRU slots lent now, the lends and hand-backs so far, the projections the
/// hand-backs evicted and the bytes they copied out of the lent memory.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LendingCounters {
    pub lent_bytes: u64,
    pub lends: u64,
    pub hand_backs: u64,
    pub hand_back_evicted: u64,
    pub relocated_bytes: u64,
}

/// The size of `struct ignis_residency_counters`, the mirror's first field.
pub const COUNTERS_BYTES: usize = 38 * 8;

/// The size of `struct ignis_residency_mirror`: the counters, the slots in
/// use, the LRU slots per class, the extents moved and lending's five totals.
pub const MIRROR_BYTES: usize = COUNTERS_BYTES + 2 * KClass::COUNT * 4 + 8 + 5 * 8;
const _: () = assert!(std::mem::size_of::<MirrorCells>() == MIRROR_BYTES);

/// One page: what the residency page-locks.
const MIRROR_PAGE: usize = 4096;

// Atomics only, and the page is never freed while a handle exists.
unsafe impl Send for ResidencyMirror {}
unsafe impl Sync for ResidencyMirror {}

impl Default for ResidencyMirror {
    fn default() -> Self {
        Self::new()
    }
}

impl ResidencyMirror {
    /// A zeroed page.
    pub fn new() -> Self {
        let layout = Self::layout();
        // Safety: a non-zero size; all-zero bytes are valid atomics.
        let page = unsafe { std::alloc::alloc_zeroed(layout) };
        let cells = NonNull::new(page.cast::<MirrorCells>()).unwrap_or_else(|| std::alloc::handle_alloc_error(layout));
        Self { cells }
    }

    fn layout() -> Layout {
        Layout::from_size_align(MIRROR_PAGE, MIRROR_PAGE).expect("a page")
    }

    fn cells(&self) -> &MirrorCells {
        // Safety: allocated and zeroed in `new`, freed only in `drop`.
        unsafe { self.cells.as_ref() }
    }

    /// The address the residency registers and writes.
    pub fn as_mut_ptr(&self) -> *mut c_void {
        self.cells.as_ptr().cast()
    }

    /// The counts, series by series: each only grows.
    pub fn counters(&self) -> ResidencyCounters {
        let c = self.cells();
        let load = |cell: &AtomicU64| cell.load(Ordering::Relaxed);
        ResidencyCounters {
            hits: c.hits.each_ref().map(|phases| phases.each_ref().map(load)),
            misses: c.misses.each_ref().map(|phases| phases.each_ref().map(load)),
            prefetch_issued: load(&c.prefetch_issued),
            prefetch_used: load(&c.prefetch_used),
            bytes_moved: c.bytes_moved.each_ref().map(load),
            stall_nanos: c.stall_nanos.each_ref().map(load),
        }
    }

    /// Slots holding a projection, per class in [`KClass::index`] order.
    pub fn slots_in_use(&self) -> [u32; KClass::COUNT] {
        self.cells().in_use.each_ref().map(|cell| cell.load(Ordering::Relaxed))
    }

    /// LRU slots per class, as the residency last wrote them: its capacity
    /// at load until a rebalance moves an extent (zeros until it is mirrored).
    pub fn slots_capacity(&self) -> [u32; KClass::COUNT] {
        self.cells().capacity.each_ref().map(|cell| cell.load(Ordering::Relaxed))
    }

    /// The extents rebalancing has moved between the class pools.
    pub fn transfers(&self) -> u64 {
        self.cells().transfers.load(Ordering::Relaxed)
    }

    /// What lending holds and did.
    pub fn lending(&self) -> LendingCounters {
        let c = self.cells();
        let load = |cell: &AtomicU64| cell.load(Ordering::Relaxed);
        LendingCounters {
            lent_bytes: load(&c.lent_bytes),
            lends: load(&c.lends),
            hand_backs: load(&c.hand_backs),
            hand_back_evicted: load(&c.hand_back_evicted),
            relocated_bytes: load(&c.relocated_bytes),
        }
    }

    /// Write lending's totals as the device does: for a host-side writer
    /// (the tests).
    pub fn store_lending(&self, lending: &LendingCounters) {
        let c = self.cells();
        let store = |cell: &AtomicU64, value: u64| cell.store(value, Ordering::Relaxed);
        store(&c.lent_bytes, lending.lent_bytes);
        store(&c.lends, lending.lends);
        store(&c.hand_backs, lending.hand_backs);
        store(&c.hand_back_evicted, lending.hand_back_evicted);
        store(&c.relocated_bytes, lending.relocated_bytes);
    }

    /// Write the LRU slots per class and the extents moved as the device
    /// does: for a host-side writer (the tests).
    pub fn store_capacity(&self, capacity: &[u32; KClass::COUNT], transfers: u64) {
        let c = self.cells();
        for class in 0..KClass::COUNT {
            c.capacity[class].store(capacity[class], Ordering::Relaxed);
        }
        c.transfers.store(transfers, Ordering::Relaxed);
    }

    /// Write `counters` and `in_use` as the device does: for a host-side
    /// writer (the tests, a CPU residency).
    pub fn store(&self, counters: &ResidencyCounters, in_use: &[u32; KClass::COUNT]) {
        let c = self.cells();
        let store = |cell: &AtomicU64, value: u64| cell.store(value, Ordering::Relaxed);
        for class in 0..KClass::COUNT {
            for phase in 0..2 {
                store(&c.hits[class][phase], counters.hits[class][phase]);
                store(&c.misses[class][phase], counters.misses[class][phase]);
            }
            c.in_use[class].store(in_use[class], Ordering::Relaxed);
        }
        store(&c.prefetch_issued, counters.prefetch_issued);
        store(&c.prefetch_used, counters.prefetch_used);
        for phase in 0..2 {
            store(&c.bytes_moved[phase], counters.bytes_moved[phase]);
        }
        for phase in 0..2 {
            store(&c.stall_nanos[phase], counters.stall_nanos[phase]);
        }
    }
}

impl Drop for ResidencyMirror {
    fn drop(&mut self) {
        // Safety: allocated in `new` with this layout.
        unsafe { std::alloc::dealloc(self.cells.as_ptr().cast(), Self::layout()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mirror_reads_back_what_was_stored_and_starts_at_zero() {
        let mirror = ResidencyMirror::new();
        assert_eq!(mirror.counters(), ResidencyCounters::default());
        assert_eq!(mirror.slots_in_use(), [0; KClass::COUNT]);
        assert_eq!(mirror.as_mut_ptr() as usize % MIRROR_PAGE, 0, "a page of its own");

        let mut counters = ResidencyCounters::default();
        counters.hits[2][0] = 9;
        counters.misses[7][1] = 4;
        counters.prefetch_issued = 3;
        counters.prefetch_used = 2;
        counters.bytes_moved = [10, 20];
        counters.stall_nanos = [1, 30];
        let in_use = [1, 2, 3, 4, 5, 6, 7, 8];
        mirror.store(&counters, &in_use);
        assert_eq!(mirror.counters(), counters);
        assert_eq!(mirror.slots_in_use(), in_use);
        assert_eq!((mirror.slots_capacity(), mirror.transfers()), ([0; KClass::COUNT], 0), "not written yet");

        let capacity = [9, 8, 7, 6, 5, 4, 3, 2];
        mirror.store_capacity(&capacity, 11);
        assert_eq!((mirror.slots_capacity(), mirror.transfers()), (capacity, 11));
        assert_eq!(mirror.slots_in_use(), in_use, "the slots in use stay apart");

        assert_eq!(mirror.lending(), LendingCounters::default(), "nothing lent yet");
        let lending = LendingCounters { lent_bytes: 1 << 30, lends: 3, hand_backs: 2, hand_back_evicted: 900, relocated_bytes: 7 << 20 };
        mirror.store_lending(&lending);
        assert_eq!(mirror.lending(), lending);
        assert_eq!((mirror.slots_capacity(), mirror.transfers()), (capacity, 11), "the rest stays apart");
    }
}
