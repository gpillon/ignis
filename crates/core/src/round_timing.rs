//! A Flash-Next decode round's host side, timed: where a decoded token's
//! wall time goes beside the graphs the device runs. The leaf marks a
//! round's instants ([`RoundMarks`]), the round itself times its own
//! segments inside the step call ([`LeafRoundTimes`] for a plain round, the
//! step ABI's `ignis_round_host_times`; [`LeafVerifyTimes`] for a verify
//! round, `ignis_verify_round_times`), and [`RoundTimes`] keeps a histogram
//! per [`RoundKind`] and [`RoundPhase`] that a reader holds past the leaf, as
//! the n-gram table's counts are held ([`crate::flash_next_counters`]).
//! Exported as `ignis_decode_round_host_seconds{round,phase}`, with the
//! device's side beside it (`ignis_decode_round_device_seconds{round,span}`):
//! the graphs' spans, and the device's gaps, read off the stream's timing
//! events.
//!
//! A plain round is one token a lane, one graph; a verify round (spec
//! flash-next/07) is a pass graph, the host's cut of each lane's run, and a
//! commit graph. Only a round that replayed its captured graphs is timed: an
//! eager round (a permitted set, or a width whose capture failed) launches
//! its forward kernel by kernel. Each phase is a few clock reads and two
//! relaxed atomic adds.
//!
//! The n-gram rows are gathered inside the step call, when the leaf asks for
//! them: after the (pass) graph's launch on a load whose graphs hold the
//! n-gram gate (the gather then overlaps the device's first layers, and is
//! taken out of `wait`), before the staging copies otherwise (taken out of
//! `staging`).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Which kind of decode round a timing is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoundKind {
    /// One token a lane, one graph.
    Plain,
    /// A speculative window's: the pass, the host's cut, the commit.
    Verify,
}

impl RoundKind {
    pub const COUNT: usize = 2;
    pub const ALL: [RoundKind; RoundKind::COUNT] = [Self::Plain, Self::Verify];

    /// The `round` label's value.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::Verify => "verify",
        }
    }

    pub fn index(self) -> usize {
        self as usize
    }

    /// The host phases this kind of round runs, in order.
    pub fn phases(self) -> &'static [RoundPhase] {
        const PLAIN: [RoundPhase; 10] = [
            RoundPhase::NgramHash,
            RoundPhase::NgramFileWait,
            RoundPhase::NgramCopy,
            RoundPhase::Prepare,
            RoundPhase::Staging,
            RoundPhase::Launch,
            RoundPhase::Wait,
            RoundPhase::Commit,
            RoundPhase::Finish,
            RoundPhase::Between,
        ];
        match self {
            Self::Plain => &PLAIN,
            Self::Verify => &RoundPhase::ALL,
        }
    }

    /// The device spans this kind of round times.
    pub fn spans(self) -> &'static [DeviceSpan] {
        match self {
            Self::Plain => &[DeviceSpan::Graph, DeviceSpan::Gap],
            Self::Verify => &[DeviceSpan::Pass, DeviceSpan::Cut, DeviceSpan::Commit, DeviceSpan::Gap],
        }
    }
}

/// One host phase of a decode round, in the order a round runs them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoundPhase {
    /// The gather's start to the n-gram reads queued: each lane's tokens
    /// hashed on its context, the rows planned against the hot-row cache,
    /// the misses' reads submitted.
    NgramHash,
    /// The wait for the file reads the hot-row cache did not hold.
    NgramFileWait,
    /// The rows, the cache's and the reads', copied into the round's input.
    NgramCopy,
    /// The leaf's entry to the round's first input copy, the gather aside:
    /// the lanes' tokens and draws (a verify round's columns and drafts),
    /// the step call, the leaf's checks of each lane and its sampling config.
    Prepare,
    /// The inputs gathered into page-locked memory and their host-to-device
    /// copies queued.
    Staging,
    /// The residency join and the graph's launch (a verify round's pass).
    Launch,
    /// The launch's return to the drawn ids on the host, the gather aside:
    /// the graph's run on the device that the host waits for, and the ids'
    /// way back (a copy and the stream's synchronize, or the mapped draw). A
    /// verify round's: to its pass's accept on the host.
    Wait,
    /// A verify round's: the lanes' runs cut at their stop ids, and the
    /// commit's inputs queued.
    Cut,
    /// A verify round's: its commit graph launched.
    CommitLaunch,
    /// A verify round's: the commit's launch to the next round's drafts on
    /// the host.
    CommitWait,
    /// The drawn ids (a verify round's drafts) to the step's return: the stop
    /// cuts, the redirects' penalty moves, the lanes' commits.
    Commit,
    /// The step's return to the leaf's: the n-gram contexts moved, the lanes'
    /// runs built.
    Finish,
    /// The leaf's return to its next round's entry: the engine's loop, the
    /// streaming. Timed only when the round before was a timed round and no
    /// other work of the leaf's (a prefill, a restore, a sequence made) came
    /// between them; counted to the round that follows.
    Between,
}

impl RoundPhase {
    pub const COUNT: usize = 13;
    pub const ALL: [RoundPhase; RoundPhase::COUNT] = [
        Self::NgramHash,
        Self::NgramFileWait,
        Self::NgramCopy,
        Self::Prepare,
        Self::Staging,
        Self::Launch,
        Self::Wait,
        Self::Cut,
        Self::CommitLaunch,
        Self::CommitWait,
        Self::Commit,
        Self::Finish,
        Self::Between,
    ];

    /// The `phase` label's value.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NgramHash => "ngram_hash",
            Self::NgramFileWait => "ngram_file_wait",
            Self::NgramCopy => "ngram_copy",
            Self::Prepare => "prepare",
            Self::Staging => "staging",
            Self::Launch => "launch",
            Self::Wait => "wait",
            Self::Cut => "cut",
            Self::CommitLaunch => "commit_launch",
            Self::CommitWait => "commit_wait",
            Self::Commit => "commit",
            Self::Finish => "finish",
            Self::Between => "between",
        }
    }

    pub fn index(self) -> usize {
        self as usize
    }
}

/// One device span of a decode round, read off timing events on its stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceSpan {
    /// A plain round's graph, from an event just before its launch to one
    /// just after it.
    Graph,
    /// A verify round's pass graph, the same way.
    Pass,
    /// A verify round's device idle between its pass and its commit: from
    /// the event after the pass to the one before the commit, while the host
    /// cut the runs.
    Cut,
    /// A verify round's commit graph.
    Commit,
    /// The device's time from the previous timed round's end event to this
    /// round's start event, timed when [`RoundPhase::Between`] is: the device
    /// idle between two rounds.
    Gap,
}

impl DeviceSpan {
    pub const COUNT: usize = 5;
    pub const ALL: [DeviceSpan; DeviceSpan::COUNT] = [Self::Graph, Self::Pass, Self::Cut, Self::Commit, Self::Gap];

    /// The `span` label's value.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Graph => "graph",
            Self::Pass => "pass",
            Self::Cut => "cut",
            Self::Commit => "commit",
            Self::Gap => "gap",
        }
    }

    pub fn index(self) -> usize {
        self as usize
    }
}

/// The histograms' bucket bounds, in nanoseconds: 5 µs to 100 ms, finer
/// around a round's 5-15 ms.
pub const ROUND_BOUNDS_NANOS: [u64; 15] = [
    5_000, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 2_500_000, 5_000_000, 7_500_000,
    10_000_000, 15_000_000, 25_000_000, 100_000_000,
];

/// One bucket per bound, and `+Inf`'s.
pub const ROUND_BUCKETS: usize = ROUND_BOUNDS_NANOS.len() + 1;

/// One histogram's reading: observations per bucket, not cumulative (the
/// last is `+Inf`'s own), and their sum in nanoseconds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SeriesReading {
    pub buckets: [u64; ROUND_BUCKETS],
    pub sum_nanos: u64,
}

impl SeriesReading {
    /// The observations, every bucket's.
    pub fn count(&self) -> u64 {
        self.buckets.iter().sum()
    }
}

/// One kind of round's timings, each series on its own.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KindReading {
    /// Per [`RoundPhase::ALL`]; a phase the kind does not run stays empty.
    pub host: [SeriesReading; RoundPhase::COUNT],
    /// Per [`DeviceSpan::ALL`]; a span the kind does not time stays empty.
    pub device: [SeriesReading; DeviceSpan::COUNT],
    /// The lanes the timed rounds served.
    pub lanes: u64,
    /// The tokens they committed (a plain round's, one a lane): a phase's
    /// sum over it is that phase's time per token.
    pub tokens: u64,
}

/// One reading of the rounds' timings, per [`RoundKind::ALL`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RoundTimesReading {
    pub kinds: [KindReading; RoundKind::COUNT],
}

impl RoundTimesReading {
    pub fn of(&self, kind: RoundKind) -> &KindReading {
        &self.kinds[kind.index()]
    }

    pub fn of_mut(&mut self, kind: RoundKind) -> &mut KindReading {
        &mut self.kinds[kind.index()]
    }
}

#[derive(Debug, Default)]
struct Series {
    buckets: [AtomicU64; ROUND_BUCKETS],
    sum_nanos: AtomicU64,
}

impl Series {
    fn observe(&self, nanos: u64) {
        let bucket = ROUND_BOUNDS_NANOS.iter().position(|&bound| nanos <= bound).unwrap_or(ROUND_BOUNDS_NANOS.len());
        self.buckets[bucket].fetch_add(1, Ordering::Relaxed);
        self.sum_nanos.fetch_add(nanos, Ordering::Relaxed);
    }

    fn read(&self) -> SeriesReading {
        SeriesReading {
            buckets: self.buckets.each_ref().map(|b| b.load(Ordering::Relaxed)),
            sum_nanos: self.sum_nanos.load(Ordering::Relaxed),
        }
    }
}

/// What a plain round timed of itself inside the step call
/// (`ignis_round_host_times`): its segments in nanoseconds, from the call's
/// entry to its return, and, one round late, the previous timed round's
/// graph on the device and the device's gap from it to this round (each 0
/// untimed).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LeafRoundTimes {
    pub prepare_nanos: u64,
    pub staging_nanos: u64,
    pub launch_nanos: u64,
    pub wait_nanos: u64,
    pub commit_nanos: u64,
    pub device_nanos: u64,
    pub device_gap_nanos: u64,
    /// The round replayed its captured graph; false for an eager round, or
    /// one that wrote nothing.
    pub replayed: bool,
    /// The rows' gather ran after the graph's launch, inside `wait_nanos`;
    /// false: inside `staging_nanos`.
    pub rows_after_launch: bool,
}

impl LeafRoundTimes {
    /// The call's whole time inside the leaf.
    pub fn total_nanos(&self) -> u64 {
        self.prepare_nanos + self.staging_nanos + self.launch_nanos + self.wait_nanos + self.commit_nanos
    }
}

/// What a verify round timed of itself inside the step call
/// (`ignis_verify_round_times`): its segments in nanoseconds, from the
/// call's entry to its return, and, one round late, the previous timed
/// verify round's pass, cut and commit on the device and the device's gap
/// from the previous timed round of either kind to this one (each 0
/// untimed).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LeafVerifyTimes {
    pub prepare_nanos: u64,
    pub staging_nanos: u64,
    pub launch_nanos: u64,
    pub wait_nanos: u64,
    pub cut_nanos: u64,
    pub commit_launch_nanos: u64,
    pub commit_wait_nanos: u64,
    pub commit_nanos: u64,
    pub device_pass_nanos: u64,
    pub device_cut_nanos: u64,
    pub device_commit_nanos: u64,
    pub device_gap_nanos: u64,
    /// The round replayed both its graphs; false for an eager round, or one
    /// that wrote nothing.
    pub replayed: bool,
    /// The rows' gather ran after the pass's launch, inside `wait_nanos`;
    /// false: inside `staging_nanos`.
    pub rows_after_launch: bool,
}

impl LeafVerifyTimes {
    /// The call's whole time inside the leaf.
    pub fn total_nanos(&self) -> u64 {
        self.prepare_nanos
            + self.staging_nanos
            + self.launch_nanos
            + self.wait_nanos
            + self.cut_nanos
            + self.commit_launch_nanos
            + self.commit_wait_nanos
            + self.commit_nanos
    }
}

/// The instants of the n-gram rows' gather, which runs inside the step call
/// when the leaf asks for the rows.
#[derive(Debug, Clone, Copy)]
pub struct NgramMarks {
    pub began: Instant,
    /// The n-gram reads submitted.
    pub submitted: Instant,
    /// The reads arrived.
    pub arrived: Instant,
    /// The rows copied into the round's input.
    pub gathered: Instant,
}

impl NgramMarks {
    /// A gather that took no time, at `at`.
    pub fn at(at: Instant) -> Self {
        Self { began: at, submitted: at, arrived: at, gathered: at }
    }
}

/// The instants the runtime leaf marks in one round.
#[derive(Debug, Clone, Copy)]
pub struct RoundMarks {
    pub entered: Instant,
    /// The step called.
    pub called: Instant,
    /// The rows' gather, inside the call.
    pub ngram: NgramMarks,
    /// The step returned.
    pub returned: Instant,
    /// The leaf about to return.
    pub finished: Instant,
}

fn nanos(from: Instant, to: Instant) -> u64 {
    to.saturating_duration_since(from).as_nanos() as u64
}

/// The phases both kinds share, from the leaf's marks: the gather's three,
/// `prepare` (the leaf's entry to the call, the step call's time outside the
/// round's own segments -- the safe wrapper's marshalling on both sides of
/// the call -- and the round's own `prepare`), `finish` and `between`.
fn shared_phases(
    marks: &RoundMarks,
    call_segments: u64,
    leaf_prepare: u64,
    between: Option<Duration>,
) -> [Option<u64>; RoundPhase::COUNT] {
    let call = nanos(marks.called, marks.returned);
    let marshalling = call.saturating_sub(call_segments);
    let ngram = &marks.ngram;
    let mut phases = [None; RoundPhase::COUNT];
    let mut set = |phase: RoundPhase, value: u64| phases[phase.index()] = Some(value);
    set(RoundPhase::NgramHash, nanos(ngram.began, ngram.submitted));
    set(RoundPhase::NgramFileWait, nanos(ngram.submitted, ngram.arrived));
    set(RoundPhase::NgramCopy, nanos(ngram.arrived, ngram.gathered));
    set(RoundPhase::Prepare, nanos(marks.entered, marks.called) + marshalling + leaf_prepare);
    set(RoundPhase::Finish, nanos(marks.returned, marks.finished));
    if let Some(gap) = between {
        set(RoundPhase::Between, gap.as_nanos() as u64);
    }
    phases
}

/// The gather comes out of the round's own segment it ran in: `wait` when it
/// ran after the launch, else `staging`. Only the clocks' rounding could make
/// it the longer: the segment then leaves 0, not a wrap.
fn without_gather(marks: &RoundMarks, rows_after_launch: bool, staging: u64, wait: u64) -> (u64, u64) {
    let gather = nanos(marks.ngram.began, marks.ngram.gathered);
    match rows_after_launch {
        true => (staging, wait.saturating_sub(gather)),
        false => (staging.saturating_sub(gather), wait),
    }
}

/// One plain round's phases in nanoseconds, from the leaf's marks, the
/// round's own times and the gap since the round before (`between`, `None`
/// when it is not timed); `None` for a round that did not replay its graph.
/// The gather runs inside one of the round's own segments
/// (`rows_after_launch` says which) and is taken out of it. A verify round's
/// own phases stay `None`.
pub fn round_phases(
    marks: &RoundMarks,
    leaf: &LeafRoundTimes,
    between: Option<Duration>,
) -> Option<[Option<u64>; RoundPhase::COUNT]> {
    if !leaf.replayed {
        return None;
    }
    let mut phases = shared_phases(marks, leaf.total_nanos(), leaf.prepare_nanos, between);
    let (staging, wait) = without_gather(marks, leaf.rows_after_launch, leaf.staging_nanos, leaf.wait_nanos);
    let mut set = |phase: RoundPhase, value: u64| phases[phase.index()] = Some(value);
    set(RoundPhase::Staging, staging);
    set(RoundPhase::Launch, leaf.launch_nanos);
    set(RoundPhase::Wait, wait);
    set(RoundPhase::Commit, leaf.commit_nanos);
    Some(phases)
}

/// [`round_phases`] for a verify round: its pass's `launch` and `wait`, then
/// its `cut`, `commit_launch`, `commit_wait` and `commit`; `None` for a
/// round that did not replay its graphs.
pub fn verify_phases(
    marks: &RoundMarks,
    leaf: &LeafVerifyTimes,
    between: Option<Duration>,
) -> Option<[Option<u64>; RoundPhase::COUNT]> {
    if !leaf.replayed {
        return None;
    }
    let mut phases = shared_phases(marks, leaf.total_nanos(), leaf.prepare_nanos, between);
    let (staging, wait) = without_gather(marks, leaf.rows_after_launch, leaf.staging_nanos, leaf.wait_nanos);
    let mut set = |phase: RoundPhase, value: u64| phases[phase.index()] = Some(value);
    set(RoundPhase::Staging, staging);
    set(RoundPhase::Launch, leaf.launch_nanos);
    set(RoundPhase::Wait, wait);
    set(RoundPhase::Cut, leaf.cut_nanos);
    set(RoundPhase::CommitLaunch, leaf.commit_launch_nanos);
    set(RoundPhase::CommitWait, leaf.commit_wait_nanos);
    set(RoundPhase::Commit, leaf.commit_nanos);
    Some(phases)
}

#[derive(Debug, Default)]
struct KindTimes {
    host: [Series; RoundPhase::COUNT],
    device: [Series; DeviceSpan::COUNT],
    lanes: AtomicU64,
    tokens: AtomicU64,
}

impl KindTimes {
    /// One timed round: its phases, its device spans (an untimed one, 0, is
    /// not observed), the gap only beside the host's `between` (with another
    /// call of the leaf's between the two rounds, the stream ran that call's
    /// work in it too), its lanes and tokens.
    fn record(
        &self,
        phases: [Option<u64>; RoundPhase::COUNT],
        spans: &[(DeviceSpan, u64)],
        between: bool,
        lanes: usize,
        tokens: usize,
    ) {
        for (series, value) in self.host.iter().zip(phases) {
            if let Some(nanos) = value {
                series.observe(nanos);
            }
        }
        for &(span, nanos) in spans {
            if nanos > 0 && (span != DeviceSpan::Gap || between) {
                self.device[span.index()].observe(nanos);
            }
        }
        self.lanes.fetch_add(lanes as u64, Ordering::Relaxed);
        self.tokens.fetch_add(tokens as u64, Ordering::Relaxed);
    }

    fn read(&self) -> KindReading {
        KindReading {
            host: self.host.each_ref().map(Series::read),
            device: self.device.each_ref().map(Series::read),
            lanes: self.lanes.load(Ordering::Relaxed),
            tokens: self.tokens.load(Ordering::Relaxed),
        }
    }
}

/// The timed rounds so far, per kind: a histogram per phase, the device's
/// spans, and the lanes and tokens they served. Shared by `Arc`; only
/// growing.
#[derive(Debug, Default)]
pub struct RoundTimes {
    kinds: [KindTimes; RoundKind::COUNT],
}

impl RoundTimes {
    /// One plain round of `lanes` lanes ([`round_phases`]); true when it was
    /// timed (it replayed its graph), so the next round may time the gap
    /// after it.
    pub fn record_round(&self, marks: &RoundMarks, leaf: &LeafRoundTimes, between: Option<Duration>, lanes: usize) -> bool {
        let Some(phases) = round_phases(marks, leaf, between) else {
            return false;
        };
        let spans = [(DeviceSpan::Graph, leaf.device_nanos), (DeviceSpan::Gap, leaf.device_gap_nanos)];
        self.kinds[RoundKind::Plain.index()].record(phases, &spans, between.is_some(), lanes, lanes);
        true
    }

    /// One verify round of `lanes` lanes that committed `tokens`
    /// ([`verify_phases`]); true when it was timed.
    pub fn record_verify(
        &self,
        marks: &RoundMarks,
        leaf: &LeafVerifyTimes,
        between: Option<Duration>,
        lanes: usize,
        tokens: usize,
    ) -> bool {
        let Some(phases) = verify_phases(marks, leaf, between) else {
            return false;
        };
        let spans = [
            (DeviceSpan::Pass, leaf.device_pass_nanos),
            (DeviceSpan::Cut, leaf.device_cut_nanos),
            (DeviceSpan::Commit, leaf.device_commit_nanos),
            (DeviceSpan::Gap, leaf.device_gap_nanos),
        ];
        self.kinds[RoundKind::Verify.index()].record(phases, &spans, between.is_some(), lanes, tokens);
        true
    }

    pub fn read(&self) -> RoundTimesReading {
        RoundTimesReading { kinds: self.kinds.each_ref().map(KindTimes::read) }
    }
}

/// Where the gap between two timed rounds starts: the instant the last one
/// returned, taken by the next round's entry and dropped by any other work
/// of the leaf's, so [`RoundPhase::Between`] is the engine's loop alone.
#[derive(Debug, Default)]
pub struct RoundClock {
    last_return: Mutex<Option<Instant>>,
}

impl RoundClock {
    fn slot(&self) -> std::sync::MutexGuard<'_, Option<Instant>> {
        self.last_return.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A round enters at `now`: the gap since the timed round before it, if
    /// nothing else came between. The mark is taken either way, so a round
    /// that is not timed breaks the chain.
    pub fn enter(&self, now: Instant) -> Option<Duration> {
        self.slot().take().map(|returned| now.saturating_duration_since(returned))
    }

    /// A timed round returns at `now`.
    pub fn returned(&self, now: Instant) {
        *self.slot() = Some(now);
    }

    /// Other work of the leaf's ran: the next round's gap is not timed.
    pub fn interrupt(&self) {
        self.slot().take();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MICRO: Duration = Duration::from_micros(1);

    /// The leaf's marks: entry, the call at 6 µs, a 106 µs gather from 40 µs
    /// inside it, the return 9.14 ms after the call, the leaf's own return.
    fn marks(start: Instant) -> RoundMarks {
        let at = |micros: u64| start + MICRO * micros as u32;
        RoundMarks {
            entered: at(0),
            called: at(6),
            ngram: NgramMarks { began: at(40), submitted: at(44), arrived: at(144), gathered: at(146) },
            returned: at(9_146),
            finished: at(9_151),
        }
    }

    /// The round's own segments, the gather inside its wait (2 µs short of
    /// the call: the marshalling).
    fn leaf() -> LeafRoundTimes {
        LeafRoundTimes {
            prepare_nanos: 3_000,
            staging_nanos: 20_000,
            launch_nanos: 10_000,
            wait_nanos: 9_100_000,
            commit_nanos: 5_000,
            device_nanos: 8_500_000,
            device_gap_nanos: 600_000,
            replayed: true,
            rows_after_launch: true,
        }
    }

    /// A verify round's own segments over the same call: the pass's wait
    /// holds the gather, the cut and the commit follow (2 µs short of the
    /// call: the marshalling).
    fn verify_leaf() -> LeafVerifyTimes {
        LeafVerifyTimes {
            prepare_nanos: 3_000,
            staging_nanos: 20_000,
            launch_nanos: 10_000,
            wait_nanos: 6_000_000,
            cut_nanos: 40_000,
            commit_launch_nanos: 15_000,
            commit_wait_nanos: 3_045_000,
            commit_nanos: 5_000,
            device_pass_nanos: 5_800_000,
            device_cut_nanos: 70_000,
            device_commit_nanos: 3_000_000,
            device_gap_nanos: 600_000,
            replayed: true,
            rows_after_launch: true,
        }
    }

    /// Every phase from the marks and the round's own segments; the gather
    /// comes out of the wait it ran in, and the call's time outside the
    /// segments (here 2 µs) goes to `prepare`, so the phases add up to the
    /// leaf's whole round. A plain round runs none of the verify round's own.
    #[test]
    fn a_rounds_phases_come_from_the_marks_and_its_own_segments() {
        let start = Instant::now();
        let phases = round_phases(&marks(start), &leaf(), Some(MICRO * 700)).expect("a replayed round is timed");
        let at = |phase: RoundPhase| phases[phase.index()];
        assert_eq!(at(RoundPhase::NgramHash), Some(4_000));
        assert_eq!(at(RoundPhase::NgramFileWait), Some(100_000));
        assert_eq!(at(RoundPhase::NgramCopy), Some(2_000));
        assert_eq!(at(RoundPhase::Prepare), Some(6_000 + 2_000 + 3_000));
        assert_eq!(at(RoundPhase::Staging), Some(20_000));
        assert_eq!(at(RoundPhase::Launch), Some(10_000));
        assert_eq!(at(RoundPhase::Wait), Some(9_100_000 - 106_000));
        assert_eq!(at(RoundPhase::Commit), Some(5_000));
        assert_eq!(at(RoundPhase::Finish), Some(5_000));
        assert_eq!(at(RoundPhase::Between), Some(700_000));
        for own in [RoundPhase::Cut, RoundPhase::CommitLaunch, RoundPhase::CommitWait] {
            assert_eq!(at(own), None, "{own:?}");
        }
        let round: u64 = RoundKind::Plain.phases().iter().filter(|p| **p != RoundPhase::Between).map(|p| at(*p).unwrap()).sum();
        assert_eq!(round, 9_151_000, "entry to return, every nanosecond once");
    }

    /// A verify round's phases: the shared ones as a plain round's, the
    /// pass's wait less the gather, and its cut and commit; they add up to
    /// the leaf's whole round too.
    #[test]
    fn a_verify_rounds_phases_come_from_the_marks_and_its_own_segments() {
        let start = Instant::now();
        let phases = verify_phases(&marks(start), &verify_leaf(), Some(MICRO * 700)).expect("a replayed round is timed");
        let at = |phase: RoundPhase| phases[phase.index()];
        assert_eq!(at(RoundPhase::NgramFileWait), Some(100_000));
        assert_eq!(at(RoundPhase::Prepare), Some(6_000 + 2_000 + 3_000));
        assert_eq!(at(RoundPhase::Staging), Some(20_000));
        assert_eq!(at(RoundPhase::Launch), Some(10_000));
        assert_eq!(at(RoundPhase::Wait), Some(6_000_000 - 106_000));
        assert_eq!(at(RoundPhase::Cut), Some(40_000));
        assert_eq!(at(RoundPhase::CommitLaunch), Some(15_000));
        assert_eq!(at(RoundPhase::CommitWait), Some(3_045_000));
        assert_eq!(at(RoundPhase::Commit), Some(5_000));
        assert_eq!(at(RoundPhase::Finish), Some(5_000));
        assert_eq!(at(RoundPhase::Between), Some(700_000));
        let round: u64 = RoundKind::Verify.phases().iter().filter(|p| **p != RoundPhase::Between).map(|p| at(*p).unwrap()).sum();
        assert_eq!(round, 9_151_000, "entry to return, every nanosecond once");
        // A gather before the staging comes out of the staging instead.
        let staged = LeafVerifyTimes {
            staging_nanos: 20_000 + 106_000,
            wait_nanos: 6_000_000 - 106_000,
            rows_after_launch: false,
            ..verify_leaf()
        };
        assert_eq!(verify_phases(&marks(start), &staged, None), verify_phases(&marks(start), &verify_leaf(), None));
        assert_eq!(verify_phases(&marks(start), &LeafVerifyTimes { replayed: false, ..verify_leaf() }, None), None);
    }

    /// A gather before the staging copies (graphs without the n-gram gate)
    /// comes out of `staging` instead, and the phases are the same.
    #[test]
    fn a_gather_before_the_staging_comes_out_of_the_staging() {
        let start = Instant::now();
        let before = LeafRoundTimes {
            staging_nanos: 20_000 + 106_000,
            wait_nanos: 9_100_000 - 106_000,
            rows_after_launch: false,
            ..leaf()
        };
        assert_eq!(round_phases(&marks(start), &before, None), round_phases(&marks(start), &leaf(), None));
        // Only the clocks' rounding could make the gather the longer: it then leaves 0, not a wrap.
        let short = LeafRoundTimes { wait_nanos: 50_000, ..leaf() };
        assert_eq!(round_phases(&marks(start), &short, None).unwrap()[RoundPhase::Wait.index()], Some(0));
    }

    #[test]
    fn an_eager_round_is_not_timed_and_a_first_round_has_no_gap() {
        let start = Instant::now();
        assert_eq!(round_phases(&marks(start), &LeafRoundTimes { replayed: false, ..leaf() }, None), None);
        let phases = round_phases(&marks(start), &leaf(), None).unwrap();
        assert_eq!(phases[RoundPhase::Between.index()], None);
    }

    /// The segments can only exceed the call by the two clocks' rounding:
    /// the marshalling then counts nothing rather than wrapping.
    #[test]
    fn segments_longer_than_the_call_leave_no_marshalling() {
        let start = Instant::now();
        let long = LeafRoundTimes { wait_nanos: 9_200_000, ..leaf() };
        let phases = round_phases(&marks(start), &long, None).unwrap();
        assert_eq!(phases[RoundPhase::Prepare.index()], Some(6_000 + 3_000));
    }

    #[test]
    fn recorded_rounds_fill_each_phases_buckets_sum_and_the_lanes() {
        let times = RoundTimes::default();
        let start = Instant::now();
        assert!(times.record_round(&marks(start), &leaf(), None, 1));
        assert!(times.record_round(&marks(start), &leaf(), Some(MICRO * 700), 3));
        assert!(!times.record_round(&marks(start), &LeafRoundTimes { replayed: false, ..leaf() }, None, 2));
        let reading = times.read();
        let plain = reading.of(RoundKind::Plain);
        assert_eq!(plain.lanes, 4, "the eager round's lanes are not counted");
        assert_eq!(plain.tokens, 4, "a plain round commits one token a lane");
        let hash = plain.host[RoundPhase::NgramHash.index()];
        assert_eq!(hash.count(), 2);
        assert_eq!(hash.sum_nanos, 8_000);
        assert_eq!(hash.buckets[0], 2, "4 µs is in the first bucket, le 5 µs");
        let wait = plain.host[RoundPhase::Wait.index()];
        // 8.994 ms: above 7.5 ms, at most 10 ms.
        let bucket = ROUND_BOUNDS_NANOS.iter().position(|&b| b == 10_000_000).unwrap();
        assert_eq!(wait.buckets[bucket], 2);
        let between = plain.host[RoundPhase::Between.index()];
        assert_eq!((between.count(), between.sum_nanos), (1, 700_000));
        let graph = plain.device[DeviceSpan::Graph.index()];
        assert_eq!((graph.count(), graph.sum_nanos), (2, 17_000_000));
        let gap = plain.device[DeviceSpan::Gap.index()];
        assert_eq!(
            (gap.count(), gap.sum_nanos),
            (1, 600_000),
            "the device's gap only beside the host's: the first round had other work before it"
        );
        assert_eq!(reading.of(RoundKind::Verify), &KindReading::default(), "no verify round yet");
        // Past the last bound: +Inf's own bucket.
        let slow = LeafRoundTimes { device_nanos: 0, device_gap_nanos: 0, wait_nanos: 200_000_000, ..leaf() };
        assert!(times.record_round(&marks(start), &slow, Some(MICRO), 1));
        let reading = times.read();
        let plain = reading.of(RoundKind::Plain);
        assert_eq!(plain.host[RoundPhase::Wait.index()].buckets[ROUND_BUCKETS - 1], 1);
        assert_eq!(plain.device[DeviceSpan::Graph.index()].count(), 2, "an untimed span is not observed");
        assert_eq!(plain.device[DeviceSpan::Gap.index()].count(), 1, "nor an untimed gap");
    }

    /// Verify rounds go to their own kind: their phases, their three spans
    /// and gap, the lanes they served and the tokens they committed; the
    /// plain kind's series stay as they were.
    #[test]
    fn recorded_verify_rounds_fill_their_own_kind() {
        let times = RoundTimes::default();
        let start = Instant::now();
        assert!(times.record_verify(&marks(start), &verify_leaf(), None, 1, 3));
        assert!(times.record_verify(&marks(start), &verify_leaf(), Some(MICRO * 700), 2, 5));
        assert!(!times.record_verify(&marks(start), &LeafVerifyTimes { replayed: false, ..verify_leaf() }, None, 1, 2));
        let reading = times.read();
        let verify = reading.of(RoundKind::Verify);
        assert_eq!((verify.lanes, verify.tokens), (3, 8));
        assert_eq!(verify.host[RoundPhase::Cut.index()].sum_nanos, 80_000);
        assert_eq!(verify.host[RoundPhase::CommitWait.index()].count(), 2);
        assert_eq!(verify.host[RoundPhase::Between.index()].count(), 1);
        for (span, sum) in [(DeviceSpan::Pass, 11_600_000), (DeviceSpan::Cut, 140_000), (DeviceSpan::Commit, 6_000_000)] {
            assert_eq!(verify.device[span.index()].sum_nanos, sum, "{span:?}");
            assert_eq!(verify.device[span.index()].count(), 2, "{span:?}");
        }
        assert_eq!(verify.device[DeviceSpan::Gap.index()].count(), 1, "the gap only beside the host's between");
        assert_eq!(verify.device[DeviceSpan::Graph.index()].count(), 0, "a plain round's span");
        assert_eq!(reading.of(RoundKind::Plain), &KindReading::default());
    }

    #[test]
    fn the_clock_times_a_gap_only_between_two_timed_rounds_with_nothing_else_between() {
        let clock = RoundClock::default();
        let start = Instant::now();
        assert_eq!(clock.enter(start), None, "the first round");
        clock.returned(start + MICRO * 10);
        assert_eq!(clock.enter(start + MICRO * 50), Some(MICRO * 40));
        assert_eq!(clock.enter(start + MICRO * 60), None, "the mark is taken: a round that is not timed breaks the chain");
        clock.returned(start + MICRO * 70);
        clock.interrupt();
        assert_eq!(clock.enter(start + MICRO * 90), None, "a prefill came between");
    }

    #[test]
    fn the_labels_are_distinct_and_in_order() {
        fn distinct(labels: Vec<&str>) -> usize {
            let mut unique = labels;
            unique.sort_unstable();
            unique.dedup();
            unique.len()
        }
        assert_eq!(distinct(RoundPhase::ALL.iter().map(|p| p.as_str()).collect()), RoundPhase::COUNT);
        assert_eq!(distinct(DeviceSpan::ALL.iter().map(|s| s.as_str()).collect()), DeviceSpan::COUNT);
        assert_eq!(distinct(RoundKind::ALL.iter().map(|k| k.as_str()).collect()), RoundKind::COUNT);
        for (index, phase) in RoundPhase::ALL.iter().enumerate() {
            assert_eq!(phase.index(), index);
        }
        for (index, span) in DeviceSpan::ALL.iter().enumerate() {
            assert_eq!(span.index(), index);
        }
        for (index, kind) in RoundKind::ALL.iter().enumerate() {
            assert_eq!(kind.index(), index);
        }
        // Each kind's phases in the round's order, a plain round's among a verify round's.
        for kind in RoundKind::ALL {
            let at: Vec<usize> = kind.phases().iter().map(|p| p.index()).collect();
            assert!(at.windows(2).all(|w| w[0] < w[1]), "{kind:?}");
            assert_eq!(kind.phases().last(), Some(&RoundPhase::Between));
            assert_eq!(kind.spans().last(), Some(&DeviceSpan::Gap));
        }
        assert!(RoundKind::Plain.phases().iter().all(|p| RoundKind::Verify.phases().contains(p)));
    }
}
