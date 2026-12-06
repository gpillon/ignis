//! Flash-Next's n-gram rows on the host (spec flash-next/04, stories 22-23;
//! slice S4 of GitHub #302): the RAM hot-row cache loaded from the artifact's
//! hot list, the NVMe reader, and the gathers the scheduler calls.
//!
//! [`NgramTable`] owns everything a load needs to turn tokens into the bytes
//! the device's `fn_ngram_add` reads (`[tokens][heads][row_bytes]`, flash-next-layout.md
//! 7.1): the checkpoint's hasher ([`crate::ngram::NgramHasher`]), the hot rows
//! in RAM ([`crate::ngram::HotRows`], a byte budget, 1 GiB by default), and a
//! pool of worker threads, each with its own unbuffered handle to the
//! artifact file, executing [`crate::ngram::plan_gather`]'s aligned reads.
//!
//! A gather is two calls so the NVMe latency overlaps other work:
//! [`NgramTable::begin`] hashes the tokens, plans and submits the reads and
//! returns at once; [`PendingRows::finish`] waits for them -- woken once, by
//! the last read to land (GitHub #306) -- and copies every
//! row into the caller's staging buffer — the model instance's pinned buffer,
//! which the step uploads with its inputs. A prompt's rows begin at
//! admission, a decode step's right after the previous token is sampled;
//! both finish before the graph launch, or a decode step's while the graph's
//! first layers run where its graph waits for them (GitHub #820).
//! [`NgramTable::stage`] is the two chained.
//!
//! A gather waits only while the artifact's disk answers (GitHub #820): once
//! [`NgramTableOptions::read_timeout`] has passed with none of the readers'
//! reads back, it fails naming the file on that disk, and the table serves
//! on. The reader in the read that never returned stays in it. The table's
//! drop waits for its readers as a gather does, while the disk answers, and
//! then leaves that one in its read (the review of #810), so an unload never
//! hangs on the disk.
//!
//! A budget that holds the whole table (`--ngram-hot-bytes`, GitHub #306)
//! loads every row with one sequential scan of its file range, whatever the
//! hot list ranks, and no step reads the file again.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ignis_artifact::flash_next::FlashNextPlan;
use ignis_artifact::{AlignedBuffer, ArtifactReader, NumericFormat, Object, Reader, DIRECT_IO_ALIGNMENT};

use crate::compute::NgramGeometry;
use crate::ngram::{
    plan_gather, ranked_capacity, AlignedRead, GatherPlan, HotRows, NgramContext, NgramHashBuffers, NgramHasher,
    ReadPolicy, TableLayout, HOT_ROW_INDEX_BYTES,
};

/// The RAM the hot-row cache may take, its index included (spec 04's
/// default).
pub const DEFAULT_HOT_BYTES: u64 = 1 << 30;
/// Worker threads issuing the table's reads: the queue depth a prefill
/// chunk's tens of thousands of row reads get from the NVMe (GitHub #306).
pub const DEFAULT_READ_THREADS: usize = 16;
/// The longest read a step issues: rows whose sectors touch share one up to
/// this.
pub const DEFAULT_MAX_READ_BYTES: u64 = 64 << 10;
/// How long a gather waits, in seconds, while the artifact's disk returns
/// none of the table's reads, before it fails naming the disk
/// (`ngram.read_timeout`, GitHub #820): far past a healthy disk's stall, as
/// long as the drives' own command timeout, so only a read that never
/// returns ends its round.
pub const DEFAULT_READ_TIMEOUT_SECS: u32 = 30;
/// The longest read the hot-row load issues: the hot rows are dense enough in
/// the table that the load is close to a scan.
const HOT_LOAD_MAX_READ_BYTES: u64 = 4 << 20;
/// The file span one hot-row load plan covers: its reads, all held until
/// the plan is gathered, take at most this much RAM beside the cache.
const HOT_LOAD_SPAN_BYTES: u64 = 64 << 20;

/// What an [`NgramTable`] is opened with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NgramTableOptions {
    /// The hot-row cache's budget in bytes (rows and index).
    pub hot_bytes: u64,
    pub read_threads: usize,
    pub max_read_bytes: u64,
    /// How long a gather waits while the disk returns none of the table's
    /// reads ([`DEFAULT_READ_TIMEOUT_SECS`]): past it the gather fails
    /// naming the disk, and the table serves on.
    pub read_timeout: Duration,
}

impl Default for NgramTableOptions {
    fn default() -> Self {
        Self {
            hot_bytes: DEFAULT_HOT_BYTES,
            read_threads: DEFAULT_READ_THREADS,
            max_read_bytes: DEFAULT_MAX_READ_BYTES,
            read_timeout: Duration::from_secs(u64::from(DEFAULT_READ_TIMEOUT_SECS)),
        }
    }
}

/// The hot-row cache's budget as `--ngram-hot-bytes` names it (GitHub #306).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HotBudget {
    /// That many bytes, rows and index: [`DEFAULT_HOT_BYTES`] unless named.
    Bytes(u64),
    /// What the host plan leaves the line ([`TableFootprint::auto_budget`]).
    Auto,
}

impl Default for HotBudget {
    fn default() -> Self {
        Self::Bytes(DEFAULT_HOT_BYTES)
    }
}

impl std::fmt::Display for HotBudget {
    /// As an operator writes it: `auto`, or the bytes in the largest of
    /// `G`/`M`/`K` that divides them (`512M`, not 536870912).
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self::Bytes(bytes) = *self else {
            return f.write_str("auto");
        };
        match [(30, "G"), (20, "M"), (10, "K")].into_iter().find(|&(shift, _)| bytes != 0 && bytes % (1 << shift) == 0) {
            Some((shift, unit)) => write!(f, "{}{unit}", bytes >> shift),
            None => write!(f, "{bytes}"),
        }
    }
}

impl HotBudget {
    /// The byte budget a table of `footprint` opens with: a named size as it
    /// is, `auto` from `room`, the RAM the host plan leaves the line
    /// ([`crate::residency::ngram_hot_rows_room`]). With no room measured
    /// (`None`: the host's memory is unreadable) `auto` is the default.
    pub fn resolve(self, footprint: &TableFootprint, room: Option<u64>) -> u64 {
        match (self, room) {
            (Self::Bytes(bytes), _) => bytes,
            (Self::Auto, Some(room)) => footprint.auto_budget(room),
            (Self::Auto, None) => DEFAULT_HOT_BYTES,
        }
    }

    /// What a load says when this budget does not do what it reads as:
    /// `auto` with no room measured (it takes the default), or a size named
    /// past the hot list and short of the whole table (the cache holds the
    /// list: no ranking says which other rows to add). `None` otherwise,
    /// the default included.
    pub fn warning(self, footprint: &TableFootprint, room_measured: bool) -> Option<&'static str> {
        match self {
            Self::Auto if !room_measured => {
                Some("the host's available memory is unreadable: --ngram-hot-bytes auto holds the 1 GiB default")
            }
            Self::Bytes(bytes) if self != Self::default() && !footprint.is_whole(bytes) && footprint.line_bytes(bytes) < bytes => Some(
                "--ngram-hot-bytes is past the hot list and short of the whole table: the cache holds the list, \
                 as no ranking says which other rows to add",
            ),
            _ => None,
        }
    }
}

/// What a table's rows cost in RAM, read from the artifact's descriptors
/// before anything is loaded ([`NgramTable::footprint`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TableFootprint {
    pub table_rows: u64,
    pub row_bytes: u64,
    /// The rows the artifact's hot list ranks.
    pub ranked_rows: u64,
}

impl TableFootprint {
    /// The whole table in RAM: its rows, and no index (a row's slot is its
    /// id).
    pub fn whole_table_bytes(&self) -> u64 {
        self.table_rows.saturating_mul(self.row_bytes)
    }

    /// The whole hot list in RAM, rows and index.
    pub fn ranked_bytes(&self) -> u64 {
        self.ranked_rows.saturating_mul(self.row_bytes + HOT_ROW_INDEX_BYTES)
    }

    /// Whether a cache of `budget` holds the whole table.
    pub fn is_whole(&self, budget: u64) -> bool {
        budget >= self.whole_table_bytes()
    }

    /// The RAM a cache opened with `budget` takes, what
    /// [`NgramTable::hot_bytes`] reports: the whole table, or the head of the
    /// hot list the budget holds. A budget past the list but short of the
    /// whole table holds the list: no ranking says which other rows to add.
    pub fn held_bytes(&self, budget: u64) -> u64 {
        if self.is_whole(budget) {
            return self.whole_table_bytes();
        }
        ranked_capacity(budget, self.row_bytes).min(self.ranked_rows) * (self.row_bytes + HOT_ROW_INDEX_BYTES)
    }

    /// The host plan's line for a cache of `budget`: the budget, but never
    /// more than the table can hold at it -- the whole table, or past the
    /// hot list, the list. So the default charges its 1 GiB, as it always
    /// has, and a budget the table cannot use is not refused for RAM it
    /// would never take.
    pub fn line_bytes(&self, budget: u64) -> u64 {
        if self.is_whole(budget) {
            return self.whole_table_bytes();
        }
        budget.min(self.ranked_bytes())
    }

    /// The budget `auto` takes when the host plan leaves the line `room`
    /// bytes, of which it first leaves [`AUTO_LOAD_HEADROOM_BYTES`] to the
    /// load itself: the whole table when it fits; else the whole hot list
    /// when it fits; else the rest rounded down to whole GiB, never below
    /// the 1 GiB default, which the plan then refuses where it would refuse
    /// the default. So a cache never takes more than the default unless the
    /// plan has room for it and its load, and the rows it selects -- the
    /// persistent cache file's identity -- change only when free RAM crosses
    /// one of these steps, not with every start's few megabytes.
    pub fn auto_budget(&self, room: u64) -> u64 {
        let room = room.saturating_sub(AUTO_LOAD_HEADROOM_BYTES);
        if room >= self.whole_table_bytes() {
            return self.whole_table_bytes();
        }
        if room >= self.ranked_bytes() {
            return self.ranked_bytes();
        }
        (room / AUTO_STEP_BYTES * AUTO_STEP_BYTES).max(DEFAULT_HOT_BYTES)
    }
}

/// What an `auto` budget short of the whole hot list is rounded down to.
const AUTO_STEP_BYTES: u64 = 1 << 30;

/// What `auto` leaves of its room for the load, which holds more than the
/// cache while it runs: a whole table's scan, two HOT_LOAD_SPAN_BYTES spans
/// of reads in flight; the hot list's, one span and the 8-byte ids of the
/// rows it loads (125 MB for the real list's 15.6M). Past the load the
/// cache is all that stays, so the plan's line does not carry it.
pub const AUTO_LOAD_HEADROOM_BYTES: u64 = 256 << 20;

/// Rows gathered so far, by source: plain counters the server reads and exposes.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct NgramCounters {
    /// Rows staged: the hot rows and the file's.
    pub rows: u64,
    /// Of them, rows the hot-row cache held.
    pub hot_rows: u64,
    /// Of them, rows read from the file.
    pub file_rows: u64,
    /// Reads issued to the file, and their bytes.
    pub reads: u64,
    pub read_bytes: u64,
}

/// The table's counts, which a reader may hold past the table: every one
/// counted at its source and only growing, so no reader derives one from two.
#[derive(Debug, Default)]
pub struct NgramCounts {
    hot_rows: AtomicU64,
    file_rows: AtomicU64,
    reads: AtomicU64,
    read_bytes: AtomicU64,
    /// Wall time prefill gathers took, in nanoseconds (spec vram-budget/03
    /// AC 25: what KV-disk's writes on the same volume may cost them).
    prefill_gather_nanos: AtomicU64,
}

impl NgramCounts {
    /// One prefill gather's wall time.
    pub fn record_prefill_gather(&self, elapsed: std::time::Duration) {
        self.prefill_gather_nanos.fetch_add(elapsed.as_nanos() as u64, Ordering::Relaxed);
    }

    /// The wall time prefill gathers have taken so far.
    pub fn prefill_gather_nanos(&self) -> u64 {
        self.prefill_gather_nanos.load(Ordering::Relaxed)
    }

    /// One gather's rows by source, and the reads behind them.
    pub fn record(&self, hot_rows: u64, file_rows: u64, reads: u64, read_bytes: u64) {
        self.hot_rows.fetch_add(hot_rows, Ordering::Relaxed);
        self.file_rows.fetch_add(file_rows, Ordering::Relaxed);
        self.reads.fetch_add(reads, Ordering::Relaxed);
        self.read_bytes.fetch_add(read_bytes, Ordering::Relaxed);
    }

    pub fn read(&self) -> NgramCounters {
        let hot_rows = self.hot_rows.load(Ordering::Relaxed);
        let file_rows = self.file_rows.load(Ordering::Relaxed);
        NgramCounters {
            rows: hot_rows + file_rows,
            hot_rows,
            file_rows,
            reads: self.reads.load(Ordering::Relaxed),
            read_bytes: self.read_bytes.load(Ordering::Relaxed),
        }
    }
}

/// One read's outcome: its buffer and the bytes that arrived (fewer than
/// asked only at the end of the file).
type ReadOutcome = Result<(AlignedBuffer, usize), String>;

/// One submission's outcomes, filled by the readers in any order. The last
/// reader to finish wakes the waiter, once: a decode step's gather wakes its
/// thread once, not once per read (GitHub #306, the decode round's host-gap
/// fix 2).
struct Submission {
    state: Mutex<SubmissionState>,
    done: Condvar,
}

struct SubmissionState {
    outcomes: Vec<Option<ReadOutcome>>,
    remaining: usize,
}

/// The waiting side of a submission.
struct Results(Arc<Submission>);

impl Results {
    /// Every read's outcome, in submission order, once all have arrived.
    fn wait(self) -> Vec<ReadOutcome> {
        let mut state = self.0.state.lock().unwrap_or_else(PoisonError::into_inner);
        while state.remaining > 0 {
            state = self.0.done.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
        state.outcomes.drain(..).map(|outcome| outcome.expect("every read reported")).collect()
    }

    /// [`Results::wait`] while the disk answers (GitHub #820): `None` once
    /// `bound` has passed with none of the pool's reads back, counted from
    /// the later of this wait's start and the last read any reader brought
    /// back (`returns`). A disk that keeps answering other reads is slow,
    /// not stalled; one that answers none has a read that never returns.
    fn wait_within(self, bound: Duration, returns: &ReadReturns) -> Option<Vec<ReadOutcome>> {
        let began = Instant::now();
        let mut state = self.0.state.lock().unwrap_or_else(PoisonError::into_inner);
        while state.remaining > 0 {
            let deadline = returns.last().max(began) + bound;
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            state = self.0.done.wait_timeout(state, deadline - now).unwrap_or_else(PoisonError::into_inner).0;
        }
        Some(state.outcomes.drain(..).map(|outcome| outcome.expect("every read reported")).collect())
    }
}

/// When the pool's readers last brought a read back: the disk's sign of
/// life a gather's bound runs from ([`Results::wait_within`]).
struct ReadReturns {
    epoch: Instant,
    /// Nanoseconds from `epoch` to the latest read back.
    latest: AtomicU64,
}

impl ReadReturns {
    fn new() -> Self {
        Self { epoch: Instant::now(), latest: AtomicU64::new(0) }
    }

    fn mark(&self) {
        let now = u64::try_from(self.epoch.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.latest.fetch_max(now, Ordering::AcqRel);
    }

    fn last(&self) -> Instant {
        self.epoch + Duration::from_nanos(self.latest.load(Ordering::Acquire))
    }
}

/// Test-only: a disk that stops answering. While held, each reader waits
/// before its next read until the hold is released.
#[derive(Default)]
struct ReadHold {
    held: AtomicBool,
    state: Mutex<bool>,
    released: Condvar,
}

impl ReadHold {
    /// Before a read: nothing unless held (one load a read).
    fn pass(&self) {
        if !self.held.load(Ordering::Acquire) {
            return;
        }
        let mut held = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        while *held {
            held = self.released.wait(held).unwrap_or_else(PoisonError::into_inner);
        }
    }

    #[cfg(test)]
    fn set(&self, held: bool) {
        *self.state.lock().unwrap_or_else(PoisonError::into_inner) = held;
        self.held.store(held, Ordering::Release);
        if !held {
            self.released.notify_all();
        }
    }
}

/// A read's place in its submission. Dropped undelivered -- its reader
/// stopped, or the pool closed with the job queued -- it reports an error, so
/// the waiter never waits for a read nobody runs.
struct Reply {
    submission: Arc<Submission>,
    index: usize,
    delivered: bool,
}

impl Reply {
    fn deliver(mut self, outcome: ReadOutcome) {
        self.store(outcome);
    }

    fn store(&mut self, outcome: ReadOutcome) {
        self.delivered = true;
        let mut state = self.submission.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.outcomes[self.index] = Some(outcome);
        state.remaining -= 1;
        if state.remaining == 0 {
            self.submission.done.notify_one();
        }
    }
}

impl Drop for Reply {
    fn drop(&mut self) {
        if !self.delivered {
            self.store(Err("the n-gram reader threads have stopped".to_string()));
        }
    }
}

struct Job {
    read: AlignedRead,
    reply: Reply,
}

/// The readers still in their loop: the pool's drop waits on these, not on
/// their threads' joins, so that one in a read that never returns can be left
/// there (the review of #810).
#[derive(Default)]
struct Running {
    count: Mutex<usize>,
    ended: Condvar,
}

impl Running {
    /// A reader's mark, held by its thread and dropped as the thread ends,
    /// by a panic's unwinding too.
    fn enter(self: &Arc<Self>) -> RunningMark {
        *self.count.lock().unwrap_or_else(PoisonError::into_inner) += 1;
        RunningMark(Arc::clone(self))
    }
}

struct RunningMark(Arc<Running>);

impl Drop for RunningMark {
    fn drop(&mut self) {
        let mut count = self.0.count.lock().unwrap_or_else(PoisonError::into_inner);
        *count -= 1;
        if *count == 0 {
            self.0.ended.notify_all();
        }
    }
}

/// Worker threads, each with its own unbuffered handle, running reads.
struct ReadPool {
    jobs: Option<mpsc::Sender<Job>>,
    workers: Vec<JoinHandle<()>>,
    running: Arc<Running>,
    /// How long the drop waits for its readers while the disk answers none
    /// of their reads: the table's `read_timeout`.
    drop_bound: Duration,
    unbuffered: bool,
    /// The file the readers read: what a stalled gather names.
    path: PathBuf,
    returns: Arc<ReadReturns>,
    /// Test-only: what holds the readers (`NgramTable::hold_reads`).
    #[cfg_attr(not(test), allow(dead_code))]
    hold: Arc<ReadHold>,
}

impl ReadPool {
    fn new(path: &Path, threads: usize, drop_bound: Duration) -> Result<Self, String> {
        if threads == 0 {
            return Err("an n-gram reader needs at least one thread".to_string());
        }
        let (jobs, queue) = mpsc::channel::<Job>();
        let queue = Arc::new(Mutex::new(queue));
        let returns = Arc::new(ReadReturns::new());
        let hold = Arc::new(ReadHold::default());
        let running = Arc::new(Running::default());
        let mut workers = Vec::with_capacity(threads);
        let mut unbuffered = true;
        for worker in 0..threads {
            let reader = ArtifactReader::open(path).map_err(|e| e.to_string())?;
            unbuffered &= reader.is_unbuffered();
            let queue = Arc::clone(&queue);
            let (returns, hold) = (Arc::clone(&returns), Arc::clone(&hold));
            let mark = running.enter();
            let handle = std::thread::Builder::new()
                .name(format!("ngram-read-{worker}"))
                .spawn(move || {
                    let _running = mark;
                    loop {
                        let job = match queue.lock() {
                            Ok(queue) => queue.recv(),
                            Err(_) => return,
                        };
                        let Ok(Job { read, reply }) = job else { return };
                        hold.pass();
                        let result = AlignedBuffer::new(read.len as usize)
                            .and_then(|mut buffer| {
                                let got = reader.read_at(read.offset, buffer.as_mut_slice())?;
                                Ok((buffer, got))
                            })
                            .map_err(|e| e.to_string());
                        returns.mark();
                        reply.deliver(result);
                    }
                })
                .map_err(|e| format!("spawn an n-gram reader thread: {e}"))?;
            workers.push(handle);
        }
        Ok(Self { jobs: Some(jobs), workers, running, drop_bound, unbuffered, path: path.to_path_buf(), returns, hold })
    }

    /// The error of a gather whose disk returned none of its reads for
    /// `bound` ([`Results::wait_within`]).
    fn stalled(&self, bound: Duration) -> String {
        format!(
            "no n-gram read from {} came back for {bound:?}: the disk holding it stopped answering \
             (ngram.read_timeout)",
            self.path.display()
        )
    }

    /// Queue `reads`; [`Results::wait`] returns their outcomes in this order.
    fn submit(&self, reads: &[AlignedRead]) -> Result<Results, String> {
        let submission = Arc::new(Submission {
            state: Mutex::new(SubmissionState {
                outcomes: (0..reads.len()).map(|_| None).collect(),
                remaining: reads.len(),
            }),
            done: Condvar::new(),
        });
        let jobs = self.jobs.as_ref().expect("the pool's queue lives as long as the pool");
        for (index, &read) in reads.iter().enumerate() {
            let reply = Reply { submission: Arc::clone(&submission), index, delivered: false };
            jobs.send(Job { read, reply }).map_err(|_| "the n-gram reader threads have stopped".to_string())?;
        }
        Ok(Results(submission))
    }
}

impl Drop for ReadPool {
    fn drop(&mut self) {
        // Closing the queue ends every worker's loop once its read is back.
        self.jobs.take();
        // The review of #810 (GitHub #820): the readers are waited for while
        // the disk answers, as a gather waits (`Results::wait_within`); one
        // still in a read once the bound has passed with none back is left
        // in it, its thread detached, so an unload never hangs on the disk.
        let began = Instant::now();
        let mut running = self.running.count.lock().unwrap_or_else(PoisonError::into_inner);
        while *running > 0 {
            let deadline = self.returns.last().max(began) + self.drop_bound;
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            running = self.running.ended.wait_timeout(running, deadline - now).unwrap_or_else(PoisonError::into_inner).0;
        }
        let left = *running;
        drop(running);
        if left == 0 {
            for worker in self.workers.drain(..) {
                let _ = worker.join();
            }
            return;
        }
        // Dropping a handle detaches its thread.
        self.workers.clear();
        tracing::warn!(
            name: "ignis.ngram.readers_left",
            readers = left,
            path = %self.path.display(),
            "n-gram readers still in a read of the artifact after ngram.read_timeout with no read back: the table is \
             dropped without them"
        );
    }
}

/// The n-gram table of a load (see the module doc). Shared by reference
/// across threads: every method takes `&self`.
pub struct NgramTable {
    hasher: NgramHasher,
    hot: HotRows,
    /// The cached rows' bytes, in slot order.
    hot_data: Vec<u8>,
    layout: TableLayout,
    policy: ReadPolicy,
    pool: ReadPool,
    /// How long a gather waits while the disk answers none of its reads
    /// (`NgramTableOptions::read_timeout`).
    read_timeout: Duration,
    counts: Arc<NgramCounts>,
    /// Prefill gathers under way (spec vram-budget/03).
    prefill_gate: GatherGate,
}

/// The n-gram gathers a prefill has under way (spec vram-budget/03 AC 22):
/// what KV-disk's IO threads wait on before issuing a request of their own,
/// so a spill never slows a prompt's row reads on the volume they share. A
/// request the tier already issued finishes its window. Decode gathers do
/// not count: they are a few rows, and the tier keeps at most one request
/// in flight a direction.
#[derive(Debug, Clone, Default)]
pub struct GatherGate(Arc<AtomicUsize>);

impl GatherGate {
    /// Whether a prefill gather is under way.
    pub fn pending(&self) -> bool {
        self.0.load(Ordering::Acquire) > 0
    }

    /// A gather starts; it ends when the guard drops.
    pub fn enter(&self) -> GatherGuard {
        self.0.fetch_add(1, Ordering::AcqRel);
        GatherGuard(Arc::clone(&self.0))
    }
}

/// One prefill gather under way ([`GatherGate::enter`]).
#[derive(Debug)]
pub struct GatherGuard(Arc<AtomicUsize>);

impl Drop for GatherGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

impl NgramTable {
    /// Open the table at `layout` in the file at `path`, hashing with
    /// `hasher`, and load into RAM the head of `ranked_hot` (row ids, most
    /// frequent first) that fits `options.hot_bytes` -- or every row, when
    /// the budget holds the whole table.
    pub fn open(
        path: &Path,
        layout: TableLayout,
        hasher: NgramHasher,
        ranked_hot: &[u64],
        options: NgramTableOptions,
    ) -> Result<Self, String> {
        let mut table = Self::open_unloaded(path, layout, hasher, ranked_hot, options)?;
        let started = Instant::now();
        table.hot_data = table.load_hot_data()?;
        table.loaded(started);
        Ok(table)
    }
    fn open_unloaded(
        path: &Path,
        layout: TableLayout,
        hasher: NgramHasher,
        ranked_hot: &[u64],
        options: NgramTableOptions,
    ) -> Result<Self, String> {
        if layout.rows < hasher.padded_table_rows() {
            return Err(format!(
                "the table holds {} rows, the hash ranges reach {}",
                layout.rows,
                hasher.padded_table_rows()
            ));
        }
        let policy = ReadPolicy { alignment: DIRECT_IO_ALIGNMENT, max_read_bytes: options.max_read_bytes };
        let footprint =
            TableFootprint { table_rows: layout.rows, row_bytes: layout.row_bytes, ranked_rows: ranked_hot.len() as u64 };
        let hot = if footprint.is_whole(options.hot_bytes) {
            if layout.row_stride != layout.row_bytes {
                return Err(format!(
                    "a whole-table cache scans packed rows: {}-byte rows {} bytes apart",
                    layout.row_bytes, layout.row_stride
                ));
            }
            HotRows::whole(layout.rows, layout.row_bytes)?
        } else {
            HotRows::from_ranked(ranked_hot, options.hot_bytes, layout.row_bytes)?
        };
        let table = Self {
            hasher,
            hot,
            hot_data: Vec::new(),
            layout,
            policy,
            pool: ReadPool::new(path, options.read_threads, options.read_timeout)?,
            read_timeout: options.read_timeout,
            counts: Arc::default(),
            prefill_gate: GatherGate::default(),
        };
        Ok(table)
    }
    /// Open the table of a bound Flash-Next artifact (spec flash-next/01):
    /// its host-streamed range, its hash buffers and its hot list.
    pub fn from_artifact(
        path: &Path,
        reader: &Reader,
        bound: &FlashNextPlan,
        geometry: NgramGeometry,
        options: NgramTableOptions,
    ) -> Result<Self, String> {
        let mut table = Self::prepare_from_artifact(path, reader, bound, geometry, options)?;
        let started = Instant::now();
        table.hot_data = table.load_hot_data()?;
        table.loaded(started);
        Ok(table)
    }
    /// Close the artifact mapping before loading or restoring the hot rows.
    /// A whole table is loaded from the artifact and never persisted: the
    /// artifact is already its copy on disk, and a second one beside the
    /// model would take as much again.
    pub fn from_cached_artifact(
        path: &Path,
        reader: Reader,
        bound: &FlashNextPlan,
        geometry: NgramGeometry,
        options: NgramTableOptions,
        persistence: &crate::ngram_cache::PersistenceOptions,
    ) -> Result<Self, String> {
        let mut table = Self::prepare_from_artifact(path, &reader, bound, geometry, options)?;
        let started = Instant::now();
        if table.hot.is_whole() {
            drop(reader);
            table.hot_data = table.load_hot_data()?;
        } else {
            let key = if persistence.enabled {
                let layout = &table.layout;
                let words = [layout.base_offset, layout.row_stride, layout.row_bytes, layout.rows];
                crate::ngram_cache::identity(path, reader.content_hash(), &words, table.hot.rows())
            } else {
                Err("disabled".into())
            };
            drop(reader);
            let len = table.hot.len().checked_mul(table.row_bytes()).ok_or("hot cache size overflow")?;
            table.hot_data =
                crate::ngram_cache::load_or_build(persistence, path, key, len, || table.load_hot_data())?;
        }
        table.loaded(started);
        Ok(table)
    }
    /// What the table of a bound Flash-Next artifact takes in RAM at each
    /// budget, from its descriptors alone: nothing is read or loaded.
    pub fn footprint(reader: &Reader, bound: &FlashNextPlan, geometry: NgramGeometry) -> Result<TableFootprint, String> {
        let (prefix, layout) = artifact_layout(reader, bound, geometry)?;
        let name = format!("{prefix}.ngram_embedding.hot_rows");
        let ranked_rows = match reader.find(&name) {
            Some(Object::Tensor(t)) if t.format == NumericFormat::I32 && t.shape.len() == 1 => t.shape[0],
            _ => return Err(format!("{name} is not a {} vector", NumericFormat::I32.name())),
        };
        Ok(TableFootprint { table_rows: layout.rows, row_bytes: layout.row_bytes, ranked_rows })
    }
    fn prepare_from_artifact(
        path: &Path,
        reader: &Reader,
        bound: &FlashNextPlan,
        geometry: NgramGeometry,
        options: NgramTableOptions,
    ) -> Result<Self, String> {
        let (prefix, layout) = artifact_layout(reader, bound, geometry)?;

        // The container mapping (spec flash-next/01): the hash buffers are I64,
        // the hot list I32 row ids.
        let words = |name: &str, format: NumericFormat| integer_vector(reader, name, format);
        let buffers = NgramHashBuffers {
            layer_multipliers: words(&format!("{prefix}.layer_multipliers"), NumericFormat::I64)?,
            head_vocab_sizes: words(&format!("{prefix}.ngram_heads_vocab_sizes"), NumericFormat::I64)?,
            head_offsets: words(&format!("{prefix}.ngram_heads_offsets"), NumericFormat::I64)?,
        };
        let ranked = words(&format!("{prefix}.ngram_embedding.hot_rows"), NumericFormat::I32)?
            .into_iter()
            .map(|row| u64::try_from(row).map_err(|_| format!("hot row {row} is negative")))
            .collect::<Result<Vec<u64>, String>>()?;
        let stored = (buffers.head_vocab_sizes.clone(), buffers.head_offsets.clone());
        let hasher = NgramHasher::new(geometry, buffers)?;
        check_table_config(&geometry, &stored, layout.rows, hasher.padded_table_rows())?;
        Self::open_unloaded(path, layout, hasher, &ranked, options)
    }

    pub fn hasher(&self) -> &NgramHasher {
        &self.hasher
    }

    /// A sequence that has hashed no token yet.
    pub fn new_context(&self) -> NgramContext {
        NgramContext::new(&self.hasher)
    }

    /// Rows the hot-row cache holds, and the RAM it takes.
    pub fn hot_rows(&self) -> usize {
        self.hot.len()
    }

    pub fn hot_bytes(&self) -> u64 {
        self.hot.bytes()
    }

    /// Whether the cache holds the whole table, so no gather reads the file:
    /// the state a load's round graphs are captured by (GitHub #820, the
    /// n-gram gate only where rows come from disk).
    pub fn is_whole(&self) -> bool {
        self.hot.is_whole()
    }

    /// Test-only: holds the readers before their next reads, as a disk that
    /// stopped answering does, until called with `false`.
    #[cfg(test)]
    fn hold_reads(&self, held: bool) {
        self.pool.hold.set(held);
    }

    /// Whether the reads bypass the page cache (false only where the file
    /// system refuses unbuffered reads, and on macOS, which has no
    /// `O_DIRECT`: GitHub #496).
    pub fn is_unbuffered(&self) -> bool {
        self.pool.unbuffered
    }

    pub fn row_bytes(&self) -> usize {
        self.layout.row_bytes as usize
    }

    /// The staging bytes one token's rows take: `heads * row_bytes`.
    pub fn token_bytes(&self) -> usize {
        self.hasher.heads() * self.row_bytes()
    }

    /// Hash `tokens` (moving `context` past them) and start fetching their
    /// rows.
    pub fn begin(&self, context: &mut NgramContext, tokens: &[u32]) -> Result<PendingRows<'_>, String> {
        let mut rows = Vec::with_capacity(tokens.len() * self.hasher.heads());
        self.hasher.hash(context, tokens, &mut rows);
        self.begin_rows(&rows)
    }

    /// Hash a step's tokens for several sequences at once, each lane's
    /// context continuing with its tokens, and start fetching their rows in
    /// one plan, lane-major: the order of a call's `Batch` rows (a decode
    /// step: one token per lane).
    pub fn begin_batch(&self, lanes: &mut [(&mut NgramContext, &[u32])]) -> Result<PendingRows<'_>, String> {
        let mut rows = Vec::with_capacity(lanes.iter().map(|(_, t)| t.len()).sum::<usize>() * self.hasher.heads());
        for (context, tokens) in lanes.iter_mut() {
            self.hasher.hash(context, tokens, &mut rows);
        }
        self.begin_rows(&rows)
    }

    /// Start fetching table rows `rows` (any order, repeats allowed).
    pub fn begin_rows(&self, rows: &[u64]) -> Result<PendingRows<'_>, String> {
        let plan = plan_gather(rows, &self.hot, &self.layout, self.policy)?;
        let results = self.pool.submit(&plan.reads)?;
        Ok(PendingRows { table: self, plan, results })
    }

    /// [`NgramTable::begin`] then [`PendingRows::finish`]: a prefill's
    /// gather, under the [`GatherGate`] KV-disk waits on.
    pub fn stage(&self, context: &mut NgramContext, tokens: &[u32], out: &mut [u8]) -> Result<(), String> {
        let _gathering = self.prefill_gate.enter();
        let started = std::time::Instant::now();
        let staged = self.begin(context, tokens).and_then(|rows| rows.finish(out));
        self.counts.record_prefill_gather(started.elapsed());
        staged
    }

    /// The gate a prefill's gather raises (spec vram-budget/03), for the
    /// disk tier to wait on.
    pub fn prefill_gate(&self) -> GatherGate {
        self.prefill_gate.clone()
    }

    /// The rows gathered so far, by source.
    pub fn counters(&self) -> NgramCounters {
        self.counts.read()
    }

    /// The counts themselves, for a reader on another thread.
    pub fn counts(&self) -> Arc<NgramCounts> {
        Arc::clone(&self.counts)
    }

    /// The cache's bytes, read from the file: the whole table, or the hot
    /// rows.
    fn load_hot_data(&self) -> Result<Vec<u8>, String> {
        if self.hot.is_whole() {
            self.load_whole_table()
        } else {
            self.load_hot_rows()
        }
    }

    /// Says what the load put in RAM and how long it took, from `started`:
    /// a whole table is 28.8 GB read at start.
    fn loaded(&self, started: Instant) {
        tracing::info!(
            name: "ignis.ngram.hot_rows",
            hot_rows = self.hot_rows(),
            hot_bytes = self.hot_bytes(),
            whole_table = self.hot.is_whole(),
            duration_ms = started.elapsed().as_millis() as u64,
            "n-gram hot rows in RAM"
        );
    }

    /// Read the whole table into RAM, row `r` at slot `r`: one sequential
    /// scan of its file range in HOT_LOAD_MAX_READ_BYTES reads, the next
    /// HOT_LOAD_SPAN_BYTES of them in flight while the last are copied, so
    /// the reads hold two spans beside the table whatever its size.
    fn load_whole_table(&self) -> Result<Vec<u8>, String> {
        let len = self.hot.bytes();
        let mut bytes = vec![0u8; usize::try_from(len).map_err(|_| "whole-table size overflow")?];
        let start = self.layout.base_offset;
        let file_end = (start + len).div_ceil(DIRECT_IO_ALIGNMENT) * DIRECT_IO_ALIGNMENT;
        let mut offset = start / DIRECT_IO_ALIGNMENT * DIRECT_IO_ALIGNMENT;
        let mut copying: Option<(Vec<AlignedRead>, Results)> = None;
        loop {
            let reading = if offset < file_end {
                let span_end = (offset + HOT_LOAD_SPAN_BYTES).min(file_end);
                let reads: Vec<AlignedRead> = (offset..span_end)
                    .step_by(HOT_LOAD_MAX_READ_BYTES as usize)
                    .map(|at| AlignedRead { offset: at, len: HOT_LOAD_MAX_READ_BYTES.min(span_end - at) })
                    .collect();
                offset = span_end;
                let results = self.pool.submit(&reads)?;
                Some((reads, results))
            } else {
                None
            };
            if let Some((reads, results)) = copying.take() {
                copy_scanned(&reads, results, start, &mut bytes)?;
            }
            match reading {
                Some(span) => copying = Some(span),
                None => return Ok(bytes),
            }
        }
    }

    /// Read the hot rows from the file into their slots, with the coalescing
    /// reads the step path uses but longer, one plan per HOT_LOAD_SPAN_BYTES
    /// of the file: the rows are in ascending order, so a plan's reads lie in
    /// its rows' span and the RAM they hold is bounded by bytes, whatever the
    /// rows' density.
    fn load_hot_rows(&self) -> Result<Vec<u8>, String> {
        let row_bytes = self.row_bytes();
        let mut bytes = vec![0u8; self.hot.len() * row_bytes];
        let empty = HotRows::from_ranked(&[], 0, self.layout.row_bytes)?;
        let policy = ReadPolicy { alignment: DIRECT_IO_ALIGNMENT, max_read_bytes: HOT_LOAD_MAX_READ_BYTES.max(self.policy.max_read_bytes) };
        let rows: Vec<u64> = self.hot.rows().iter().map(|&row| u64::from(row)).collect();
        let mut first = 0;
        while first < rows.len() {
            let span_start = rows[first] * self.layout.row_stride;
            let end = first + rows[first..].partition_point(|&row| row * self.layout.row_stride + self.layout.row_bytes - span_start <= HOT_LOAD_SPAN_BYTES);
            let end = end.max(first + 1);
            let plan = plan_gather(&rows[first..end], &empty, &self.layout, policy)?;
            let results = self.pool.submit(&plan.reads)?;
            collect_and_gather(&plan, results, None, &[], &mut bytes[first * row_bytes..end * row_bytes])?;
            first = end;
        }
        Ok(bytes)
    }
}

/// The n-gram block's object prefix in a bound Flash-Next artifact, and its
/// table's host-streamed range.
fn artifact_layout(
    reader: &Reader,
    bound: &FlashNextPlan,
    geometry: NgramGeometry,
) -> Result<(String, TableLayout), String> {
    let prefix = format!("layers.{}.ple.ple_embedding", geometry.layer);
    let table_name = format!("{prefix}.ngram_embedding.weight");
    let handle = *bound
        .handles
        .get(&table_name)
        .ok_or_else(|| format!("the artifact has no {table_name}"))?;
    let placement = bound
        .plan
        .streamed_objects
        .iter()
        .find(|p| p.handle == handle)
        .ok_or_else(|| format!("{table_name} is not host-streamed in the plan"))?;
    let Some(Object::Tensor(descriptor)) = reader.find(&table_name) else {
        return Err(format!("{table_name} is not a tensor"));
    };
    let (rows, columns) = (descriptor.shape[0], descriptor.shape[1]);
    if columns != geometry.head_dim() {
        return Err(format!(
            "the model's ple_embed_dim is {}, rows of {} over {} heads, and its n-gram table's rows are {columns} wide",
            geometry.embed_dim,
            geometry.head_dim(),
            geometry.heads()
        ));
    }
    let row_bytes = placement.bytes / rows;
    if row_bytes * rows != placement.bytes || columns == 0 {
        return Err(format!("{table_name}: {} bytes for {rows} rows", placement.bytes));
    }
    let layout = TableLayout { base_offset: placement.file_offset, row_stride: row_bytes, row_bytes, rows };
    Ok((prefix, layout))
}

/// Refuse a table the model's config does not describe (GitHub #797), naming
/// the number that differs: the head ranges its stored buffers hold are the
/// primes of `ngram_vocab_size_base`, and it has exactly the rows
/// `make_ngram_vocab_size_divisible_by` pads them to.
fn check_table_config(
    geometry: &NgramGeometry,
    stored: &(Vec<i64>, Vec<i64>),
    rows: u64,
    padded_rows: u64,
) -> Result<(), String> {
    if *stored != NgramHashBuffers::head_ranges(geometry) {
        return Err(format!(
            "the model's ngram_vocab_size_base is {}, whose primes are not the head ranges its n-gram table is stored with",
            geometry.vocab_size_base
        ));
    }
    if rows != padded_rows {
        return Err(format!(
            "the model's make_ngram_vocab_size_divisible_by is {}, a table of {padded_rows} rows, and its n-gram table has {rows}",
            geometry.vocab_divisor
        ));
    }
    Ok(())
}

/// Wait for a scan span's reads and copy what each returned of the table into
/// `out`, the table's bytes from file offset `base`.
fn copy_scanned(
    reads: &[AlignedRead],
    results: Results,
    base: u64,
    out: &mut [u8],
) -> Result<(), String> {
    let end = base + out.len() as u64;
    for (index, outcome) in results.wait().into_iter().enumerate() {
        let (buffer, got) = outcome.map_err(|e| format!("n-gram scan read {index}: {e}"))?;
        let read = reads[index];
        let (from, to) = (read.offset.max(base), (read.offset + read.len).min(end));
        if from >= to {
            continue;
        }
        if read.offset + (got as u64) < to {
            return Err(format!("the file ends at {} inside the table's [{base}, {end})", read.offset + got as u64));
        }
        out[(from - base) as usize..(to - base) as usize]
            .copy_from_slice(&buffer.as_slice()[(from - read.offset) as usize..(to - read.offset) as usize]);
    }
    Ok(())
}

/// An I64 or I32 vector of the artifact, as i64, refused unless the
/// container stores it in exactly that format.
fn integer_vector(reader: &Reader, name: &str, format: NumericFormat) -> Result<Vec<i64>, String> {
    let width = match format {
        NumericFormat::I64 => 8,
        NumericFormat::I32 => 4,
        other => return Err(format!("{} is not an integer format", other.name())),
    };
    match reader.find(name) {
        Some(Object::Tensor(t)) if t.format == format && t.shape.len() == 1 => {}
        _ => return Err(format!("{name} is not a {} vector", format.name())),
    }
    let data = reader.payload(name).map_err(|e| e.to_string())?.data;
    Ok(data
        .chunks_exact(width)
        .map(|w| match width {
            8 => i64::from_le_bytes(w.try_into().unwrap()),
            _ => i64::from(i32::from_le_bytes(w.try_into().unwrap())),
        })
        .collect())
}

/// A gather in flight: its reads are queued or running on the table's
/// threads.
pub struct PendingRows<'a> {
    table: &'a NgramTable,
    plan: GatherPlan,
    results: Results,
}

impl PendingRows<'_> {
    /// Rows the gather fetches.
    pub fn rows(&self) -> usize {
        self.plan.sources.len()
    }

    /// Wait for the reads and copy every row, in request order, into `out`
    /// (`rows() * row_bytes` bytes: the model's pinned staging). A disk that
    /// returns none of the table's reads for the table's `read_timeout`
    /// fails it, naming the file on that disk (GitHub #820).
    pub fn finish(self, out: &mut [u8]) -> Result<(), String> {
        let table = self.table;
        let bound = Some((table.read_timeout, &table.pool));
        collect_and_gather(&self.plan, self.results, bound, &table.hot_data, out)?;
        let hot = self.plan.sources.iter().filter(|s| matches!(s, crate::ngram::RowSource::Hot { .. })).count();
        table.counts.record(
            hot as u64,
            (self.plan.sources.len() - hot) as u64,
            self.plan.reads.len() as u64,
            self.plan.read_bytes(),
        );
        Ok(())
    }
}

/// Wait for every read of `plan` and gather its rows into `out`; with
/// `bound`, only while the pool's disk answers ([`Results::wait_within`]).
fn collect_and_gather(
    plan: &GatherPlan,
    results: Results,
    bound: Option<(Duration, &ReadPool)>,
    hot: &[u8],
    out: &mut [u8],
) -> Result<(), String> {
    // GitHub #811: the rows planned and the reads sent, from RAM; then the
    // wait for the reads, on the disk.
    crate::chain_timing::lap(crate::chain_timing::Part::NgramMemory);
    let outcomes = match bound {
        Some((bound, pool)) => results.wait_within(bound, &pool.returns).ok_or_else(|| pool.stalled(bound))?,
        None => results.wait(),
    };
    let buffers = outcomes
        .into_iter()
        .enumerate()
        .map(|(index, outcome)| outcome.map_err(|e| format!("n-gram read {index}: {e}")))
        .collect::<Result<Vec<_>, String>>()?;
    crate::chain_timing::lap(crate::chain_timing::Part::NgramDisk);
    let reads: Vec<&[u8]> = buffers.iter().map(|(buffer, got)| &buffer.as_slice()[..*got]).collect();
    plan.gather(hot, &reads, out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    const ROW_BYTES: u64 = 90;

    fn row_content(row: u64) -> Vec<u8> {
        (0..ROW_BYTES).map(|i| ((row * 31 + i * 7) % 251) as u8).collect()
    }

    /// A table file of `rows` rows after a `base`-byte header (the artifact's
    /// table starts 4096-aligned; an odd base exercises the planner too).
    struct TableFile {
        path: std::path::PathBuf,
        layout: TableLayout,
    }

    impl TableFile {
        fn write(tag: &str, rows: u64, base: u64) -> Self {
            let path = std::env::temp_dir().join(format!("ignis-ngram-table-{tag}-{}.bin", std::process::id()));
            let mut file = std::fs::File::create(&path).unwrap();
            file.write_all(&vec![0xEE; base as usize]).unwrap();
            for row in 0..rows {
                file.write_all(&row_content(row)).unwrap();
            }
            let layout = TableLayout { base_offset: base, row_stride: ROW_BYTES, row_bytes: ROW_BYTES, rows };
            Self { path, layout }
        }
    }

    impl Drop for TableFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    /// Two heads (n-grams of 2 and 3 tokens, one head each) whose ranges
    /// fill `rows` rows.
    fn hasher(rows: u64) -> NgramHasher {
        let geometry = NgramGeometry {
            ngram_size: 3,
            heads_per_ngram: 1,
            embed_dim: 320,
            conv_kernel: 4,
            layer: 1,
            vocab_size_base: 490,
            vocab_divisor: 1,
            split_parts: 1,
            seed: 0,
            eos_token_id: 7,
        };
        let first = rows / 2;
        NgramHasher::new(
            geometry,
            NgramHashBuffers {
                layer_multipliers: vec![3, 5, 7],
                head_vocab_sizes: vec![first as i64, (rows - first) as i64],
                head_offsets: vec![0, first as i64],
            },
        )
        .unwrap()
    }

    fn expected(rows: &[u64]) -> Vec<u8> {
        rows.iter().flat_map(|&r| row_content(r)).collect()
    }

    fn options(hot_bytes: u64) -> NgramTableOptions {
        NgramTableOptions { hot_bytes, ..NgramTableOptions::default() }
    }

    #[test]
    fn a_default_table_reads_with_sixteen_threads() {
        // GitHub #306: an 8192-token Flash-Next chunk gathers ~46K file reads
        // before the card can start; four readers took ~1.2 s of it with the
        // GPU idle, sixteen take the chunk's TTFT from 3.7 to 2.9 s.
        assert_eq!(NgramTableOptions::default().read_threads, 16);
    }

    #[test]
    fn a_submission_waits_for_every_read_in_its_order_and_reports_one_nobody_ran() {
        // GitHub #306: the waiter wakes once, when the last read lands, and
        // gets the outcomes in submission order whatever order they landed in;
        // a read dropped undelivered (its reader stopped) is an error, not a
        // wait that never ends.
        let submission = Arc::new(Submission {
            state: Mutex::new(SubmissionState { outcomes: (0..3).map(|_| None).collect(), remaining: 3 }),
            done: Condvar::new(),
        });
        let reply = |index| Reply { submission: Arc::clone(&submission), index, delivered: false };
        let (first, second, third) = (reply(0), reply(1), reply(2));
        let late = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(50));
            first.deliver(Ok((AlignedBuffer::new(4096).unwrap(), 7)));
        });
        third.deliver(Ok((AlignedBuffer::new(4096).unwrap(), 9)));
        drop(second);
        let outcomes = Results(submission).wait();
        late.join().unwrap();
        assert_eq!(outcomes.len(), 3);
        assert_eq!(outcomes[0].as_ref().map(|(_, got)| *got), Ok(7));
        assert!(outcomes[1].as_ref().is_err_and(|e| e.contains("stopped")));
        assert_eq!(outcomes[2].as_ref().map(|(_, got)| *got), Ok(9));
    }

    #[test]
    fn rows_come_back_in_request_order_from_cache_and_file() {
        let table_file = TableFile::write("mixed", 5_000, 4096 + 123);
        // Room for the first 100 ranked rows.
        let ranked: Vec<u64> = (0..400).map(|i| (i * 37) % 5_000).collect();
        let table = NgramTable::open(&table_file.path, table_file.layout, hasher(5_000), &ranked, options(100 * 94)).unwrap();
        assert_eq!(table.hot_rows(), 100);
        let rows = [4_999u64, 0, 37, 37, 2_500, 74, 1, 4_998, 3_700];
        let mut out = vec![0u8; rows.len() * ROW_BYTES as usize];
        table.begin_rows(&rows).unwrap().finish(&mut out).unwrap();
        assert_eq!(out, expected(&rows));
        let counters = table.counters();
        assert_eq!(counters.rows, rows.len() as u64);
        assert_eq!(counters.hot_rows, 4, "rows 0, 37 twice and 74 are hot");
        assert_eq!(counters.file_rows, 5, "the other five came from the file");
        assert!(counters.reads >= 1 && counters.read_bytes % 4096 == 0);
        let counts = table.counts();
        drop(table);
        assert_eq!(counts.read(), counters, "a reader's handle outlives the table and reads what it counted");
    }

    #[test]
    fn a_cache_that_holds_every_row_issues_no_read_and_an_empty_one_reads_them_all() {
        let table_file = TableFile::write("budgets", 1_000, 4096);
        let ranked: Vec<u64> = (0..1_000).collect();
        let all = NgramTable::open(&table_file.path, table_file.layout, hasher(1_000), &ranked, options(1 << 20)).unwrap();
        let none = NgramTable::open(&table_file.path, table_file.layout, hasher(1_000), &ranked, options(0)).unwrap();
        assert_eq!((all.hot_rows(), none.hot_rows()), (1_000, 0));
        let rows: Vec<u64> = (0..1_000).rev().step_by(7).collect();
        for table in [&all, &none] {
            let mut out = vec![0u8; rows.len() * ROW_BYTES as usize];
            table.begin_rows(&rows).unwrap().finish(&mut out).unwrap();
            assert_eq!(out, expected(&rows));
        }
        assert_eq!(all.counters().reads, 0);
        assert_eq!(none.counters().hot_rows, 0);
    }

    #[test]
    fn the_auto_headroom_covers_what_a_load_holds_beside_the_cache() {
        // A whole table's scan: two spans of reads in flight.
        assert!(AUTO_LOAD_HEADROOM_BYTES >= 2 * HOT_LOAD_SPAN_BYTES);
        // The hot list's load: one span, and the 8-byte ids of every row it
        // loads, for a list at the converter's 2 GiB cap (flash-next-layout.md 7.3).
        let capped_list_rows = (2u64 << 30) / 90;
        assert!(AUTO_LOAD_HEADROOM_BYTES >= HOT_LOAD_SPAN_BYTES + capped_list_rows * 8);
    }

    #[test]
    fn a_budget_that_holds_the_whole_table_loads_every_row_whatever_the_ranking() {
        // GitHub #306: the hot list ranks two rows; a budget of the whole
        // table (rows, no index) still holds all 5,000, and no gather reads.
        let table_file = TableFile::write("whole", 5_000, 4096 + 123);
        let whole = 5_000 * ROW_BYTES;
        let table = NgramTable::open(&table_file.path, table_file.layout, hasher(5_000), &[3, 17], options(whole)).unwrap();
        assert_eq!((table.hot_rows(), table.hot_bytes()), (5_000, whole));
        // GitHub #820: and says so, for the rounds' n-gram gate.
        assert!(table.is_whole());
        let rows = [4_999u64, 0, 3, 17, 17, 2_500, 1, 4_998, 45, 46];
        let mut out = vec![0u8; rows.len() * ROW_BYTES as usize];
        table.begin_rows(&rows).unwrap().finish(&mut out).unwrap();
        assert_eq!(out, expected(&rows));
        let counters = table.counters();
        assert_eq!((counters.reads, counters.read_bytes, counters.file_rows), (0, 0, 0), "no step reads the file");
        assert_eq!(counters.hot_rows, rows.len() as u64);
        // A byte short of the table, the cache is the ranked list: no
        // ranking says which other rows the rest of the budget should hold.
        let short = NgramTable::open(&table_file.path, table_file.layout, hasher(5_000), &[3, 17], options(whole - 1)).unwrap();
        assert_eq!((short.hot_rows(), short.hot_bytes()), (2, 2 * 94));
        assert!(!short.is_whole());
    }

    #[test]
    fn a_whole_table_scan_over_more_than_one_load_span_reads_every_byte() {
        // ~69 MiB of rows from an unaligned base: two scan spans, the first
        // and last reads cut at the table's ends.
        let rows = 800_000u64;
        let table_file = TableFile::write("whole-span", rows, 4096 + 123);
        let table =
            NgramTable::open(&table_file.path, table_file.layout, hasher(rows), &[], options(rows * ROW_BYTES)).unwrap();
        assert_eq!(table.hot_rows(), rows as usize);
        let all: Vec<u64> = (0..rows).collect();
        assert!(table.hot_data == expected(&all), "the scan put every row at its own slot");
        let sample = [0u64, 1, rows - 1, (64 << 20) / ROW_BYTES, (64 << 20) / ROW_BYTES + 1, 400_000];
        let mut out = vec![0u8; sample.len() * ROW_BYTES as usize];
        table.begin_rows(&sample).unwrap().finish(&mut out).unwrap();
        assert_eq!(out, expected(&sample));
        assert_eq!(table.counters().reads, 0);
    }

    #[test]
    fn a_hot_list_spread_over_more_than_one_load_span_loads_every_row() {
        // 800,000 rows of 90 bytes span ~69 MiB: more than one 64 MiB load
        // plan, with hot rows on both sides of the boundary.
        let table_file = TableFile::write("span", 800_000, 4096);
        let ranked: Vec<u64> = (0..800_000).step_by(997).collect();
        let table = NgramTable::open(&table_file.path, table_file.layout, hasher(800_000), &ranked, options(1 << 20)).unwrap();
        assert_eq!(table.hot_rows(), ranked.len());
        let mut out = vec![0u8; ranked.len() * ROW_BYTES as usize];
        table.begin_rows(&ranked).unwrap().finish(&mut out).unwrap();
        assert_eq!(out, expected(&ranked));
        assert_eq!(table.counters().reads, 0, "every row came from the cache");
    }

    #[test]
    fn the_last_row_reads_through_the_files_short_end() {
        // 1,000 rows end mid-sector: the last read comes back short.
        let table_file = TableFile::write("tail", 1_000, 4096);
        let table = NgramTable::open(&table_file.path, table_file.layout, hasher(1_000), &[], options(0)).unwrap();
        let rows = [999u64, 998];
        let mut out = vec![0u8; 2 * ROW_BYTES as usize];
        table.begin_rows(&rows).unwrap().finish(&mut out).unwrap();
        assert_eq!(out, expected(&rows));
    }

    /// GitHub #820: a read that never returns. With the readers held, as a
    /// disk that stopped answering holds them, a gather of rows from the file
    /// fails once `read_timeout` has passed with no read back, naming the
    /// file whose disk stalled and the setting; a gather of rows in RAM goes
    /// on while the readers are still held; and a stall shorter than the
    /// bound (the default's, so a loaded host cannot make it look longer)
    /// only delays the rows.
    #[test]
    fn a_gather_whose_disk_returns_no_read_within_the_bound_fails_naming_the_disk() {
        let table_file = TableFile::write("stall", 1_000, 4096);
        let bound = std::time::Duration::from_millis(400);
        let ranked: Vec<u64> = (0..100).collect();
        let open = |options: NgramTableOptions| {
            NgramTable::open(&table_file.path, table_file.layout, hasher(1_000), &ranked, options).unwrap()
        };
        let (on_file, in_ram) = ([500u64, 900], [3u64, 42]);
        let mut out = vec![0u8; 2 * ROW_BYTES as usize];

        let table = open(NgramTableOptions { read_timeout: bound, ..options(100 * 94) });
        table.hold_reads(true);
        let started = Instant::now();
        let err = table.begin_rows(&on_file).unwrap().finish(&mut out).expect_err("no read came back");
        let waited = started.elapsed();
        let late = std::time::Duration::from_secs(20);
        assert!(waited >= bound && waited < late, "failed after {waited:?}, the bound is {bound:?}");
        assert!(err.contains(&table_file.path.display().to_string()), "names the file on the disk: {err}");
        assert!(err.contains("disk") && err.contains("ngram.read_timeout"), "{err}");
        table.begin_rows(&in_ram).unwrap().finish(&mut out).unwrap();
        assert_eq!(out, expected(&in_ram), "rows in RAM while the readers are held");
        // The disk answers again.
        table.hold_reads(false);

        let table = open(options(100 * 94));
        table.hold_reads(true);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(bound / 4);
                table.hold_reads(false);
            });
            table.begin_rows(&on_file).unwrap().finish(&mut out).unwrap();
        });
        assert_eq!(out, expected(&on_file), "a stall shorter than the bound delays the rows");
    }

    /// The review of #810 (GitHub #820): an unload does not hang on a reader
    /// in a read that never returns. The table's drop waits for its readers
    /// while the disk answers, as a gather does, and once `read_timeout` has
    /// passed with no read back it leaves the one still in its read.
    #[test]
    fn an_unload_does_not_wait_on_a_reader_in_a_read_that_never_returns() {
        let table_file = TableFile::write("stuck-unload", 1_000, 4096);
        let bound = std::time::Duration::from_millis(300);
        let ranked: Vec<u64> = (0..100).collect();
        let options = NgramTableOptions { read_timeout: bound, ..options(100 * 94) };
        let table = NgramTable::open(&table_file.path, table_file.layout, hasher(1_000), &ranked, options).unwrap();
        let hold = Arc::clone(&table.pool.hold);
        hold.set(true);
        let mut out = vec![0u8; 2 * ROW_BYTES as usize];
        table.begin_rows(&[500, 900]).unwrap().finish(&mut out).expect_err("no read came back");
        let (dropped, unloaded) = mpsc::channel();
        std::thread::spawn(move || {
            drop(table);
            let _ = dropped.send(());
        });
        let outcome = unloaded.recv_timeout(std::time::Duration::from_secs(20));
        // The disk answers again: the reader left in its read ends.
        hold.set(false);
        outcome.expect("an unload waited on a reader in a read that never returns");
    }

    #[test]
    fn gathers_run_from_many_threads_at_once() {
        let table_file = TableFile::write("threads", 20_000, 4096);
        let ranked: Vec<u64> = (0..20_000).step_by(3).collect();
        let table = NgramTable::open(&table_file.path, table_file.layout, hasher(20_000), &ranked, options(500 * 94)).unwrap();
        std::thread::scope(|scope| {
            for t in 0..6u64 {
                let table = &table;
                scope.spawn(move || {
                    for round in 0..50u64 {
                        let rows: Vec<u64> = (0..16).map(|i| (t * 7_919 + round * 104_729 + i * 1_237) % 20_000).collect();
                        let mut out = vec![0u8; rows.len() * ROW_BYTES as usize];
                        table.begin_rows(&rows).unwrap().finish(&mut out).unwrap();
                        assert_eq!(out, expected(&rows));
                    }
                });
            }
        });
        assert_eq!(table.counters().rows, 6 * 50 * 16);
    }

    #[test]
    fn staging_tokens_hashes_them_and_continues_the_sequence() {
        let table_file = TableFile::write("tokens", 1_000, 4096);
        let table = NgramTable::open(&table_file.path, table_file.layout, hasher(1_000), &[3, 400, 800], options(1 << 16)).unwrap();
        let tokens = [11u32, 12, 7, 13, 14];
        // One call for the whole prompt ...
        let mut whole = vec![0u8; tokens.len() * table.token_bytes()];
        table.stage(&mut table.new_context(), &tokens, &mut whole).unwrap();
        // ... is the prompt's first three tokens, then two decode steps.
        let mut context = table.new_context();
        let mut pieces = Vec::new();
        for part in [&tokens[..3], &tokens[3..4], &tokens[4..]] {
            let mut out = vec![0u8; part.len() * table.token_bytes()];
            table.stage(&mut context, part, &mut out).unwrap();
            pieces.extend(out);
        }
        assert_eq!(pieces, whole);
        // And the bytes are the hashed rows'.
        let mut ids = Vec::new();
        table.hasher().hash(&mut table.new_context(), &tokens, &mut ids);
        assert_eq!(whole, expected(&ids));
    }

    #[test]
    fn a_prefill_gather_holds_the_gate_only_while_it_runs() {
        // Spec vram-budget/03 AC 22: KV-disk waits on this before each IO of
        // its own. Nested guards count, and the gate clears with the last.
        let gate = GatherGate::default();
        assert!(!gate.pending());
        let first = gate.enter();
        let second = gate.clone().enter();
        assert!(gate.pending());
        drop(first);
        assert!(gate.pending(), "one gather is still under way");
        drop(second);
        assert!(!gate.pending());
    }

    #[test]
    fn a_decode_step_stages_every_lanes_token_lane_major() {
        let table_file = TableFile::write("lanes", 1_000, 4096);
        let table = NgramTable::open(&table_file.path, table_file.layout, hasher(1_000), &[5, 50], options(1 << 16)).unwrap();
        assert_eq!(table.counts().prefill_gather_nanos(), 0);
        let prompts: [&[u32]; 3] = [&[1, 2, 3], &[9, 7], &[4]];
        let next = [21u32, 22, 23];
        // Each sequence alone: its prompt, then its next token.
        let mut alone = Vec::new();
        for (prompt, &token) in prompts.iter().zip(&next) {
            let mut context = table.new_context();
            let mut out = vec![0u8; prompt.len() * table.token_bytes()];
            table.stage(&mut context, prompt, &mut out).unwrap();
            let mut step = vec![0u8; table.token_bytes()];
            table.stage(&mut context, &[token], &mut step).unwrap();
            alone.push(step);
        }
        // Spec vram-budget/03 AC 25: a staged gather's wall time is counted.
        assert!(table.counts().prefill_gather_nanos() > 0);
        // The three prompts admitted, then one decode step for all lanes.
        let mut contexts: Vec<NgramContext> = (0..3).map(|_| table.new_context()).collect();
        for (context, prompt) in contexts.iter_mut().zip(prompts) {
            let mut out = vec![0u8; prompt.len() * table.token_bytes()];
            table.stage(context, prompt, &mut out).unwrap();
        }
        let mut lanes: Vec<(&mut NgramContext, &[u32])> =
            contexts.iter_mut().zip(&next).map(|(c, t)| (c, std::slice::from_ref(t))).collect();
        let pending = table.begin_batch(&mut lanes).unwrap();
        assert_eq!(pending.rows(), 3 * 2);
        let mut batch = vec![0u8; 3 * table.token_bytes()];
        pending.finish(&mut batch).unwrap();
        assert_eq!(batch, alone.concat());
    }

    #[test]
    fn a_flash_next_artifact_opens_with_its_buffers_and_hot_list() {
        use ignis_artifact::flash_next::{self, fixture, FlashNextGeometry};
        let artifact = fixture::build("ngram-table").unwrap();
        let reader = Reader::open(&artifact.path).unwrap();
        let bound = flash_next::bind(&reader, &FlashNextGeometry::fixture()).unwrap();
        // The fixture's n-gram block: 2 heads of 160, ranges 491 + 499 padded
        // to its 1,000 rows.
        let geometry = NgramGeometry {
            ngram_size: 3,
            heads_per_ngram: 1,
            embed_dim: 320,
            conv_kernel: 4,
            layer: 1,
            vocab_size_base: 490,
            vocab_divisor: 1_000,
            split_parts: 2,
            seed: 0,
            eos_token_id: 248_044,
        };
        // Room for three hot rows: the hot list's first three, 17, 3, 999.
        let table =
            NgramTable::from_artifact(&artifact.path, &reader, &bound, geometry, options(3 * 94)).unwrap();
        assert_eq!(table.hot_rows(), 3);
        assert_eq!(table.token_bytes(), 2 * 90);
        let unmapped = NgramTable::from_cached_artifact(
            &artifact.path,
            Reader::open(&artifact.path).unwrap(),
            &bound,
            geometry,
            options(3 * 94),
            &crate::ngram_cache::PersistenceOptions { enabled: false, location: crate::ngram_cache::CacheLocation::Model },
        )
        .unwrap();
        assert_eq!(unmapped.hot_data, table.hot_data, "early unmapping preserves all cached bytes");
        let cache_path = artifact.path.with_extension("ngram-test-cache");
        let persistence = crate::ngram_cache::PersistenceOptions {
            enabled: true,
            location: crate::ngram_cache::CacheLocation::Directory(cache_path.clone()),
        };
        for budget in [3 * 94, 3 * 94, 2 * 94] {
            let cached = NgramTable::from_cached_artifact(
                &artifact.path,
                Reader::open(&artifact.path).unwrap(),
                &bound,
                geometry,
                options(budget),
                &persistence,
            )
            .unwrap();
            assert_eq!(cached.hot_data, table.hot_data[..cached.hot_rows() * 90]);
            let selected = [0, 3, 17, 491, 499, 999, 17];
            let mut restored = vec![0u8; selected.len() * 90];
            let mut expected = restored.clone();
            cached.begin_rows(&selected).unwrap().finish(&mut restored).unwrap();
            table.begin_rows(&selected).unwrap().finish(&mut expected).unwrap();
            assert_eq!(restored, expected, "restored hot rows and cold gathers agree");
        }
        let saved = std::fs::read_dir(&cache_path)
            .unwrap()
            .filter(|entry| entry.as_ref().unwrap().path().extension().is_some_and(|ext| ext == "bin"))
            .count();
        assert_eq!(saved, 1, "the 2-row budget's cache replaced the 3-row one");
        std::fs::remove_dir_all(cache_path).unwrap();
        let selected = [0, 3, 17, 491, 499, 999, 17];
        let mut cold = vec![0u8; selected.len() * 90];
        let mut early = cold.clone();
        table.begin_rows(&selected).unwrap().finish(&mut cold).unwrap();
        unmapped.begin_rows(&selected).unwrap().finish(&mut early).unwrap();
        assert_eq!(cold, early, "cache hits, direct reads, boundary and duplicate rows agree");
        let tokens = [100u32, 2_000, 248_044, 31, 31, 77_777];
        let mut staged = vec![0u8; tokens.len() * table.token_bytes()];
        table.stage(&mut table.new_context(), &tokens, &mut staged).unwrap();
        let mut ids = Vec::new();
        table.hasher().hash(&mut table.new_context(), &tokens, &mut ids);
        let rows = reader.payload(&flash_next::ngram_table_name(&FlashNextGeometry::fixture())).unwrap().data;
        let want: Vec<u8> = ids.iter().flat_map(|&r| rows[r as usize * 90..r as usize * 90 + 90].to_vec()).collect();
        assert_eq!(staged, want, "each token's rows, in head order, as the artifact stores them");
    }

    /// The fixture artifact's n-gram block: 2 heads of 160 over its 1,000
    /// rows.
    fn fixture_geometry() -> NgramGeometry {
        NgramGeometry {
            ngram_size: 3,
            heads_per_ngram: 1,
            embed_dim: 320,
            conv_kernel: 4,
            layer: 1,
            vocab_size_base: 490,
            vocab_divisor: 1_000,
            split_parts: 2,
            seed: 0,
            eos_token_id: 248_044,
        }
    }

    #[test]
    fn the_footprint_says_what_each_budget_holds_before_the_table_opens() {
        use ignis_artifact::flash_next::{self, fixture, FlashNextGeometry};
        let artifact = fixture::build("ngram-footprint").unwrap();
        let reader = Reader::open(&artifact.path).unwrap();
        let bound = flash_next::bind(&reader, &FlashNextGeometry::fixture()).unwrap();
        let footprint = NgramTable::footprint(&reader, &bound, fixture_geometry()).unwrap();
        assert_eq!(footprint, TableFootprint { table_rows: 1_000, row_bytes: 90, ranked_rows: 6 });
        assert_eq!((footprint.whole_table_bytes(), footprint.ranked_bytes()), (90_000, 6 * 94));
        // What each budget holds, known before the table opens.
        for budget in [0, 93, 94, 3 * 94, 6 * 94, 6 * 94 + 1, 50_000, 89_999, 90_000, 1 << 30] {
            let table = NgramTable::from_artifact(&artifact.path, &reader, &bound, fixture_geometry(), options(budget)).unwrap();
            assert_eq!(table.hot_bytes(), footprint.held_bytes(budget), "budget {budget}");
            assert_eq!(table.hot.is_whole(), footprint.is_whole(budget), "budget {budget}");
        }
    }

    #[test]
    fn a_whole_table_is_loaded_from_the_artifact_and_never_written_beside_it() {
        use ignis_artifact::flash_next::{self, fixture, FlashNextGeometry};
        let artifact = fixture::build("ngram-whole").unwrap();
        let bound = flash_next::bind(&Reader::open(&artifact.path).unwrap(), &FlashNextGeometry::fixture()).unwrap();
        let cache = artifact.path.with_extension("ngram-whole-cache");
        let persistence = crate::ngram_cache::PersistenceOptions {
            enabled: true,
            location: crate::ngram_cache::CacheLocation::Directory(cache.clone()),
        };
        let table = NgramTable::from_cached_artifact(
            &artifact.path,
            Reader::open(&artifact.path).unwrap(),
            &bound,
            fixture_geometry(),
            options(90_000),
            &persistence,
        )
        .unwrap();
        assert_eq!(table.hot_rows(), 1_000, "every row, though the hot list ranks six");
        assert!(!cache.exists(), "no cache file: the artifact is the table's copy on disk");
        let reader = Reader::open(&artifact.path).unwrap();
        let rows = reader.payload(&flash_next::ngram_table_name(&FlashNextGeometry::fixture())).unwrap().data;
        assert!(table.hot_data == rows, "the scan holds the stored table byte for byte");
        let tokens = [100u32, 2_000, 248_044, 31, 31, 77_777];
        let mut staged = vec![0u8; tokens.len() * table.token_bytes()];
        table.stage(&mut table.new_context(), &tokens, &mut staged).unwrap();
        let mut ids = Vec::new();
        table.hasher().hash(&mut table.new_context(), &tokens, &mut ids);
        let want: Vec<u8> = ids.iter().flat_map(|&r| rows[r as usize * 90..r as usize * 90 + 90].to_vec()).collect();
        assert_eq!(staged, want);
        assert_eq!(table.counters().reads, 0, "no step reads the artifact");
    }

    #[test]
    fn the_artifacts_n_gram_vectors_are_read_only_in_their_stored_format() {
        let artifact = ignis_artifact::flash_next::fixture::build("ngram-types").unwrap();
        let reader = Reader::open(&artifact.path).unwrap();
        let prefix = "layers.1.ple.ple_embedding";
        let hot = format!("{prefix}.ngram_embedding.hot_rows");
        let multipliers = format!("{prefix}.layer_multipliers");
        let rows = integer_vector(&reader, &hot, NumericFormat::I32).unwrap();
        assert_eq!(rows, [17, 3, 999, 0, 512, 64]);
        assert_eq!(integer_vector(&reader, &multipliers, NumericFormat::I64).unwrap().len(), 3);
        // The other width would decode garbage: refused instead.
        let err = integer_vector(&reader, &hot, NumericFormat::I64).unwrap_err();
        assert!(err.contains("is not a I64 vector"), "{err}");
        let err = integer_vector(&reader, &multipliers, NumericFormat::I32).unwrap_err();
        assert!(err.contains("is not a I32 vector"), "{err}");
        let err = integer_vector(&reader, &format!("{prefix}.ngram_embedding.weight"), NumericFormat::I32).unwrap_err();
        assert!(err.contains("is not a I32 vector"), "{err}");
    }

    /// GitHub #797: a table that is not the one the model's config describes
    /// is refused naming the number that differs. Each would otherwise read
    /// wrong rows in silence: a prime base and a padding divisor that fit the
    /// table all the same, rows of another width.
    #[test]
    fn a_table_the_models_config_does_not_describe_is_refused_naming_the_number() {
        use ignis_artifact::flash_next::{self, fixture, FlashNextGeometry};
        let artifact = fixture::build("ngram-config").unwrap();
        let reader = Reader::open(&artifact.path).unwrap();
        let bound = flash_next::bind(&reader, &FlashNextGeometry::fixture()).unwrap();
        let model = crate::compute::ModelConfig::flash_next_from(crate::compute::ModelFamily::FlashNext, &FlashNextGeometry::of(&reader).unwrap()).ngram.unwrap();
        assert!(NgramTable::from_artifact(&artifact.path, &reader, &bound, model, options(0)).is_ok(), "its own numbers");
        for (name, other) in [
            ("ngram_vocab_size_base", NgramGeometry { vocab_size_base: 400, ..model }),
            ("make_ngram_vocab_size_divisible_by", NgramGeometry { vocab_divisor: 10, ..model }),
            ("ple_embed_dim", NgramGeometry { embed_dim: 256, ..model }),
        ] {
            let err = NgramTable::from_artifact(&artifact.path, &reader, &bound, other, options(0)).err();
            assert!(err.as_ref().is_some_and(|err| err.contains(name)), "{name}: {err:?}");
        }
    }

    #[test]
    fn a_table_smaller_than_the_hash_ranges_is_refused() {
        let table_file = TableFile::write("small", 500, 4096);
        let err = NgramTable::open(&table_file.path, table_file.layout, hasher(1_000), &[], options(0))
            .err()
            .expect("refused");
        assert!(err.contains("the table holds 500 rows, the hash ranges reach 1000"), "{err}");
    }
}
