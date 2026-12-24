//! What a Flash-Next load counts beside the scheduler (GitHub #301, #302):
//! its expert residency, as the device mirrors it into host memory
//! ([`ResidencyMirror`]), the K-class pools' slots, its n-gram table's
//! rows ([`NgramCounts`]), and (GitHub #951) its prompt chunk graphs
//! ([`PrefillGraphCounts`], which the leaf stores after each prompt span). A
//! [`FlashNextCounterSource`] reads them on any thread with no CUDA call and
//! no wait. The leaf builds it at open and does nothing else for it: a step
//! costs the same whoever reads, or whether anyone does.
//!
//! Numbers only: a reader that outlives the model holds none of the model's
//! resources, and reads the last totals the model wrote.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::ngram_table::{NgramCounters, NgramCounts};
use crate::residency::{ClassSet, KClass, LendingCounters, ResidencyCounters, ResidencyMirror};

/// One reading of a Flash-Next load's counters, each series on its own.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FlashNextCounters {
    pub residency: ResidencyCounters,
    /// The classes of the load's experts, which the per-class arrays below
    /// and the residency's are read by.
    pub classes: ClassSet,
    /// The VRAM expert cache's LRU slots per K class: the split made at load,
    /// until rebalancing moves an extent from one class to another or the
    /// staging ring is lent (its slots counted while lent).
    pub slots_capacity: [u32; KClass::COUNT],
    /// Of them, the slots holding a projection.
    pub slots_in_use: [u32; KClass::COUNT],
    /// The extents rebalancing has moved between the class pools.
    pub transfers: u64,
    /// The staging ring lent to the class pools: the bytes lent now, the
    /// lends and hand-backs, and what the hand-backs evicted and copied.
    pub lending: LendingCounters,
    pub ngram: NgramCounters,
    pub prefill_graphs: PrefillGraphCounters,
}

/// GitHub #951: what a load's prompt chunk graphs did since the load
/// (`kernel/src/flash_next/prefill_graph.h`), as the leaf last read them:
/// the chunks whose forward ran as one captured graph and those that ran
/// eagerly, the graphs that failed, the execs instantiated and updated in
/// place, and the host's time capturing, updating and instantiating them
/// before a chunk's launch, which the card spends with nothing in flight;
/// and the chunks launched from an exec readied ahead, the execs readied
/// that the next call did not launch, the host's time readying them beside
/// the card's work, and the device memory the kept execs are planned to take
/// (GitHub #1024: by their node counts, no reading of the card), now and at
/// most.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefillGraphCounters {
    pub graphed: u64,
    pub eager: u64,
    pub failed: u64,
    pub instantiated: u64,
    pub updated: u64,
    pub capture_nanos: u64,
    pub update_nanos: u64,
    pub instantiate_nanos: u64,
    pub ahead: u64,
    pub ahead_missed: u64,
    pub ahead_nanos: u64,
    pub exec_bytes: u64,
    pub peak_exec_bytes: u64,
}

/// Where the leaf stores [`PrefillGraphCounters`] after a prompt span, and a
/// reader reads the last it stored.
#[derive(Debug, Default)]
pub struct PrefillGraphCounts {
    each: [AtomicU64; 13],
}

impl PrefillGraphCounts {
    pub fn store(&self, counters: &PrefillGraphCounters) {
        let c = counters;
        let values = [
            c.graphed,
            c.eager,
            c.failed,
            c.instantiated,
            c.updated,
            c.capture_nanos,
            c.update_nanos,
            c.instantiate_nanos,
            c.ahead,
            c.ahead_missed,
            c.ahead_nanos,
            c.exec_bytes,
            c.peak_exec_bytes,
        ];
        for (series, value) in self.each.iter().zip(values) {
            series.store(value, Ordering::Relaxed);
        }
    }

    pub fn read(&self) -> PrefillGraphCounters {
        let [
            graphed,
            eager,
            failed,
            instantiated,
            updated,
            capture_nanos,
            update_nanos,
            instantiate_nanos,
            ahead,
            ahead_missed,
            ahead_nanos,
            exec_bytes,
            peak_exec_bytes,
        ] = self.each.each_ref().map(|series| series.load(Ordering::Relaxed));
        PrefillGraphCounters {
            graphed,
            eager,
            failed,
            instantiated,
            updated,
            capture_nanos,
            update_nanos,
            instantiate_nanos,
            ahead,
            ahead_missed,
            ahead_nanos,
            exec_bytes,
            peak_exec_bytes,
        }
    }
}

/// Where a reader reads a Flash-Next load's counters.
pub struct FlashNextCounterSource {
    residency: Arc<ResidencyMirror>,
    classes: ClassSet,
    slots_capacity: [u32; KClass::COUNT],
    ngram: Arc<NgramCounts>,
    prefill_graphs: PrefillGraphCounts,
}

impl std::fmt::Debug for FlashNextCounterSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FlashNextCounterSource").field("slots_capacity", &self.slots_capacity).finish_non_exhaustive()
    }
}

impl FlashNextCounterSource {
    /// The mirror residency writes, the classes of the load's experts, the
    /// pools' capacity at load (the host knows it from the plan), and the
    /// n-gram table's counts.
    pub fn new(
        residency: Arc<ResidencyMirror>, classes: ClassSet, slots_capacity: [u32; KClass::COUNT], ngram: Arc<NgramCounts>,
    ) -> Self {
        Self { residency, classes, slots_capacity, ngram, prefill_graphs: PrefillGraphCounts::default() }
    }

    /// GitHub #951: where the leaf stores its prompt chunk graphs' counters.
    pub fn prefill_graphs(&self) -> &PrefillGraphCounts {
        &self.prefill_graphs
    }

    /// What the device and the table last wrote: the capacity at load until
    /// a rebalance moves an extent or a lend adds slots, the mirror's from
    /// then on.
    pub fn read(&self) -> FlashNextCounters {
        let transfers = self.residency.transfers();
        let lending = self.residency.lending();
        let moved = transfers != 0 || lending.lends != 0;
        FlashNextCounters {
            residency: self.residency.counters(),
            classes: self.classes,
            slots_capacity: if moved { self.residency.slots_capacity() } else { self.slots_capacity },
            slots_in_use: self.residency.slots_in_use(),
            transfers,
            lending,
            ngram: self.ngram.read(),
            prefill_graphs: self.prefill_graphs.read(),
        }
    }

    /// The wall time the table's prefill gathers have taken, in nanoseconds
    /// (spec vram-budget/03 AC 25).
    pub fn ngram_prefill_gather_nanos(&self) -> u64 {
        self.ngram.prefill_gather_nanos()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_source_reads_the_mirror_the_capacity_and_the_table_counts() {
        let mirror = Arc::new(ResidencyMirror::new());
        let ngram = Arc::new(NgramCounts::default());
        let capacity = [40, 0, 0, 12, 40, 0, 6, 0];
        let source = FlashNextCounterSource::new(Arc::clone(&mirror), ClassSet::Trellis, capacity, Arc::clone(&ngram));
        assert_eq!(
            source.read(),
            FlashNextCounters { slots_capacity: capacity, ..FlashNextCounters::default() },
            "before any step: the capacity, and zeros"
        );

        let mut residency = ResidencyCounters::default();
        residency.hits[3][0] = 11;
        residency.bytes_moved = [700, 900];
        mirror.store(&residency, &[40, 0, 0, 5, 1, 0, 0, 0]);
        ngram.record(150, 10, 3, 12_288);
        let reading = source.read();
        assert_eq!(reading.residency, residency);
        assert_eq!(reading.slots_in_use, [40, 0, 0, 5, 1, 0, 0, 0]);
        assert_eq!(
            reading.ngram,
            NgramCounters { rows: 160, hot_rows: 150, file_rows: 10, reads: 3, read_bytes: 12_288 }
        );
        assert_eq!((reading.slots_capacity, reading.transfers), (capacity, 0), "the split made at load");

        // A rebalance moved an extent: the device's capacity from then on.
        let moved = [52, 0, 0, 12, 28, 0, 6, 0];
        mirror.store_capacity(&moved, 1);
        let reading = source.read();
        assert_eq!((reading.slots_capacity, reading.transfers), (moved, 1));
    }

    #[test]
    fn a_lend_alone_shows_the_device_s_capacity_and_lending_s_totals() {
        let mirror = Arc::new(ResidencyMirror::new());
        let capacity = [40, 0, 0, 12, 40, 0, 6, 0];
        let source = FlashNextCounterSource::new(Arc::clone(&mirror), ClassSet::Trellis, capacity, Arc::new(NgramCounts::default()));
        // The device lent slots, no extent moved: its capacity, which counts them.
        let lent = [48, 0, 0, 14, 47, 0, 7, 0];
        mirror.store_capacity(&lent, 0);
        assert_eq!(source.read().slots_capacity, capacity, "no lend yet: the split made at load");
        let lending = LendingCounters { lent_bytes: 123 << 20, lends: 1, ..LendingCounters::default() };
        mirror.store_lending(&lending);
        let reading = source.read();
        assert_eq!((reading.slots_capacity, reading.transfers, reading.lending), (lent, 0, lending));
    }

    /// GitHub #951: the prompt chunk graphs' counters the leaf stored, each
    /// series on its own; zeros before the first span.
    #[test]
    fn a_source_reads_the_prompt_chunk_graphs_the_leaf_stored() {
        let source = FlashNextCounterSource::new(
            Arc::new(ResidencyMirror::new()), ClassSet::Trellis, [0; KClass::COUNT], Arc::new(NgramCounts::default()),
        );
        assert_eq!(source.read().prefill_graphs, PrefillGraphCounters::default());
        let stored = PrefillGraphCounters {
            graphed: 31,
            eager: 2,
            failed: 0,
            instantiated: 2,
            updated: 29,
            capture_nanos: 133_000_000,
            update_nanos: 40_000_007,
            instantiate_nanos: 21_000_000,
            ahead: 27,
            ahead_missed: 3,
            ahead_nanos: 350_000_011,
            exec_bytes: 20 << 20,
            peak_exec_bytes: 22 << 20,
        };
        source.prefill_graphs().store(&stored);
        assert_eq!(source.read().prefill_graphs, stored);
    }
}
