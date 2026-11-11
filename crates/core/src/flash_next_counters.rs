//! What a Flash-Next load counts beside the scheduler (GitHub #301, #302):
//! its expert residency, as the device mirrors it into host memory
//! ([`ResidencyMirror`]), the K-class pools' slots, its n-gram table's
//! rows ([`NgramCounts`]), and its decode rounds' host side
//! ([`RoundTimes`]). A [`FlashNextCounterSource`] reads them on any
//! thread with no CUDA call and no wait. The leaf builds it at open and does
//! nothing for it after but time its rounds: a step costs the same whoever
//! reads, or whether anyone does.
//!
//! Numbers only: a reader that outlives the model holds none of the model's
//! resources, and reads the last totals the model wrote.

use std::sync::Arc;

use crate::ngram_table::{NgramCounters, NgramCounts};
use crate::residency::{KClass, LendingCounters, ResidencyCounters, ResidencyMirror};
use crate::round_timing::{RoundTimes, RoundTimesReading};

/// One reading of a Flash-Next load's counters, each series on its own.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FlashNextCounters {
    pub residency: ResidencyCounters,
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
    /// The decode rounds' host phases, plain and verify.
    pub round: RoundTimesReading,
}

/// Where a reader reads a Flash-Next load's counters.
pub struct FlashNextCounterSource {
    residency: Arc<ResidencyMirror>,
    slots_capacity: [u32; KClass::COUNT],
    ngram: Arc<NgramCounts>,
    round: RoundTimes,
}

impl std::fmt::Debug for FlashNextCounterSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FlashNextCounterSource").field("slots_capacity", &self.slots_capacity).finish_non_exhaustive()
    }
}

impl FlashNextCounterSource {
    /// The mirror residency writes, the pools' capacity at load (the host
    /// knows it from the plan), and the n-gram table's counts.
    pub fn new(residency: Arc<ResidencyMirror>, slots_capacity: [u32; KClass::COUNT], ngram: Arc<NgramCounts>) -> Self {
        Self { residency, slots_capacity, ngram, round: RoundTimes::default() }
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
            slots_capacity: if moved { self.residency.slots_capacity() } else { self.slots_capacity },
            slots_in_use: self.residency.slots_in_use(),
            transfers,
            lending,
            ngram: self.ngram.read(),
            round: self.round.read(),
        }
    }

    /// Where the leaf records its decode rounds.
    pub fn round_times(&self) -> &RoundTimes {
        &self.round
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
        let source = FlashNextCounterSource::new(Arc::clone(&mirror), capacity, Arc::clone(&ngram));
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
        let source = FlashNextCounterSource::new(Arc::clone(&mirror), capacity, Arc::new(NgramCounts::default()));
        // The device lent slots, no extent moved: its capacity, which counts them.
        let lent = [48, 0, 0, 14, 47, 0, 7, 0];
        mirror.store_capacity(&lent, 0);
        assert_eq!(source.read().slots_capacity, capacity, "no lend yet: the split made at load");
        let lending = LendingCounters { lent_bytes: 123 << 20, lends: 1, ..LendingCounters::default() };
        mirror.store_lending(&lending);
        let reading = source.read();
        assert_eq!((reading.slots_capacity, reading.transfers, reading.lending), (lent, 0, lending));
    }

    /// The rounds the leaf records through the source, plain and verify, are
    /// in its next reading, each under its own kind.
    #[test]
    fn a_source_reads_the_rounds_the_leaf_records() {
        use crate::round_timing::{DeviceSpan, LeafRoundTimes, LeafVerifyTimes, NgramMarks, RoundKind, RoundMarks, RoundPhase};
        let source = FlashNextCounterSource::new(Arc::new(ResidencyMirror::new()), [0; KClass::COUNT], Arc::new(NgramCounts::default()));
        let now = std::time::Instant::now();
        let marks = RoundMarks { entered: now, called: now, ngram: NgramMarks::at(now), returned: now, finished: now };
        let leaf = LeafRoundTimes { wait_nanos: 7_000_000, replayed: true, ..LeafRoundTimes::default() };
        assert!(source.round_times().record_round(&marks, &leaf, None, 1));
        let verify = LeafVerifyTimes { cut_nanos: 30_000, replayed: true, ..LeafVerifyTimes::default() };
        assert!(source.round_times().record_verify(&marks, &verify, None, 1, 3));
        let round = source.read().round;
        let plain = round.of(RoundKind::Plain);
        assert_eq!(plain.lanes, 1);
        assert_eq!(plain.host[RoundPhase::Wait.index()].sum_nanos, 7_000_000);
        assert_eq!(plain.host[RoundPhase::Between.index()].count(), 0);
        assert_eq!(plain.device[DeviceSpan::Gap.index()].count(), 0);
        let verify = round.of(RoundKind::Verify);
        assert_eq!((verify.lanes, verify.tokens), (1, 3));
        assert_eq!(verify.host[RoundPhase::Cut.index()].sum_nanos, 30_000);
    }
}
