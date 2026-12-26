//! The server's engine: a dedicated model thread owning the core
//! [`Scheduler`] exclusively, plus per-request event routing (GitHub #69).
//!
//! Concurrency model (v2, GitHub #69 — replaces the shared-mutex v1):
//! - **The model thread** — a single, dedicated `std::thread`, spawned once
//!   when the [`Engine`] is constructed and living until the model it runs
//!   is replaced ([`Engine::shutdown`], the model switch — spec
//!   model-switch/01) or the process exits, owns the [`Scheduler`] and the
//!   per-request route table
//!   (`streams`) as plain, unshared, thread-owned state. Nothing outside
//!   this thread ever touches either — no `Arc<Mutex<..>>` around them, so
//!   nothing on the async/HTTP side can ever contend a lock with a GPU-bound
//!   `Scheduler::advance()` call.
//! - **The command channel** — [`Engine::submit`] is the one call that
//!   crosses the thread boundary: it sends a command and awaits a one-shot
//!   reply. The model thread drains every queued command *before* each
//!   `advance()`, so command latency is bounded by "at most one decode
//!   step," not by however long the current generation runs. The backend
//!   sends one more, a wake, when a KV-disk transfer moves on between
//!   advances (GitHub #828): the thread advances once on it, idle or not.
//! - **`model_id`** — immutable for the engine's life, captured once at
//!   construction and read lock-free off the `Engine` handle; it never
//!   touches the model thread. A model switch replaces the whole engine,
//!   never its id.
//! - **Telemetry** — the model thread only ever pushes lightweight facts
//!   (a routed event, a submission notice, a per-step tick) onto an
//!   unbounded channel; a separate async task owns the [`Telemetry`] value
//!   and does all the counter math and event emission off the model thread,
//!   then publishes the computed counters into a wait-free [`ArcSwap`]
//!   snapshot, and beside them when a lane is expected to free (an atomic
//!   a `503 engine_full` reads for its `Retry-After`, GitHub #327).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc as std_mpsc;
use std::sync::Arc;
use std::time::Duration;

use arc_swap::ArcSwap;
use ignis_core::{
    FinishReason, Occupancy, RequestClass, RequestId, RequestInput, SchedEvent, Scheduler,
    SubmitError, TokenId, TransferWaker,
};
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};
use tokio::sync::{oneshot, watch};

use crate::media::MediaStats;
use crate::metrics::Metrics;
use ignis_core::chain_timing::{self, Part};
use ignis_core::flash_next_counters::FlashNextCounterSource;
use ignis_core::question_cuts::{KeptPoints, QuestionCuts};
use crate::telemetry::{
    CancelCause, IntervalCounters, IntervalStatsProvider, SystemClock, Telemetry, TelemetryClock,
};

/// A per-request event stream: the `SchedEvent`s the engine routed to one
/// request. The stream closes (the sender is dropped) when the request
/// completes, so [`UnboundedReceiver::recv`] yielding `None` marks
/// end-of-stream.
pub type EventStream = UnboundedReceiver<SchedEvent>;

/// A request's event route (the engine's side of its stream).
pub type EventRoute = UnboundedSender<SchedEvent>;

/// What the model thread asks of a request's first token (#518): whether it
/// completes one of the caller's stop sequences. The handler builds it from
/// the pipeline it reads the answer with, so it answers as the handler will
/// on the same token; a request it stops ends before the lane deal, with no
/// decode round and no drafter proposal.
pub type FirstTokenStop = Box<dyn FnMut(TokenId) -> bool + Send>;

/// A command sent from the async/HTTP side to the model thread: `submit`
/// (design §"the command channel") and `cancel`, the two operations that
/// must reach the scheduler the model thread owns. `model_id` is static,
/// cloneable state on the `Engine` handle, and `is_idle` never left the
/// model thread's own loop.
enum Command {
    Submit {
        input: RequestInput,
        class: RequestClass,
        /// What the request log says about the request beyond its input
        /// (media, GitHub #179; a dropped thinking budget, spec server/08),
        /// carried with the submission so it reaches telemetry before
        /// `Admitted`.
        notes: RequestNotes,
        /// Asked of the request's first token (#518), when it has stop
        /// sequences.
        first_stop: Option<FirstTokenStop>,
        /// The scope it is asked in, which what it keeps is kept for (GitHub
        /// #1030).
        kept_for: Option<ignis_core::kept::KeptFor>,
        reply: oneshot::Sender<Result<(RequestId, EventStream), SubmitError>>,
    },
    /// Whether the scheduler would refuse a request for good, whatever is
    /// in flight (GitHub #282, [`Scheduler::refusal`]).
    Refusal {
        input: RequestInput,
        reply: oneshot::Sender<Option<SubmitError>>,
    },
    /// Abort an in-flight request (its HTTP client disconnected). No
    /// reply channel: the caller is a `Drop` impl with nothing to await.
    Cancel {
        request: RequestId,
    },
    /// A `/v1/decide` fan-out ended (GitHub #270): give up its head. No reply
    /// channel, for the reason `Cancel` has none.
    EndFanOut {
        owner: ignis_core::types::FanOutId,
    },
    /// Stop the model thread now, whoever still holds an [`Engine`] handle
    /// (spec model-switch/01): every request still routed ends with an
    /// error, and the thread returns, dropping the scheduler.
    Shutdown,
    /// The backend's IO thread: a KV-disk transfer moved on with no advance
    /// to move it (GitHub #828, [`transfer_waker`]). The thread advances
    /// once, idle or not.
    Wake,
}

/// What the scheduler hands its backend to wake the model thread (GitHub
/// #828): a [`Command::Wake`], sent through a weak handle on the command
/// channel, so the backend's IO thread never keeps the channel open once
/// every [`Engine`] is gone.
fn transfer_waker(commands: &Arc<std_mpsc::Sender<Command>>) -> TransferWaker {
    let commands = Arc::downgrade(commands);
    Arc::new(move || {
        if let Some(commands) = commands.upgrade() {
            let _ = commands.send(Command::Wake);
        }
    })
}

/// A message on the telemetry consumer's inbox. The model thread only ever
/// sends the first three variants — lightweight facts, never event
/// emission, never counter math (mirroring the call sites [`Telemetry`]
/// has: a submission, a routed event, a per-step tick). `Cancelled` is sent
/// by [`Engine::cancel`] on the async side: the scheduler releases a
/// cancelled request without a `Done`, so this is how the consumer learns it
/// left (GitHub #89). `SetStats` and `SetMetrics` are a different kind of
/// message on the same channel: async-side reconfiguration requests the
/// model thread never sends, used by [`Engine::with_stats`] and
/// [`Engine::install_metrics`] to reach the already-running consumer without
/// ever sharing a lock with the model thread.
enum TelemetryFact {
    Submitted(RequestId, u32, RequestClass, RequestNotes),
    Routed(SchedEvent),
    /// One step happened, and this is what the scheduler held when it ended
    /// (GitHub #216, ADR 0030). The payload is read on the model thread, from
    /// fields the admission machine already keeps, and is the same whatever
    /// the async side is doing with it.
    Tick(Occupancy),
    Cancelled(RequestId, CancelCause),
    /// Sent by [`Engine::stop`]: released like a cancel, reported done.
    Stopped(RequestId, u32),
    SetStats(Arc<dyn IntervalStatsProvider>),
    SetMetrics(Arc<Metrics>),
    /// Where the load's own counters are read (a Flash-Next load's, GitHub
    /// #301, #302), or `None` for a load without them.
    SetCounterSource(Option<Arc<FlashNextCounterSource>>),
}

/// What the request log reports about a request that its [`RequestInput`]
/// does not carry: facts the HTTP handler holds and the scheduler never
/// needs.
#[derive(Debug, Clone, Copy, Default)]
pub struct RequestNotes {
    /// What acquiring the request's media cost (GitHub #179); `None` for a
    /// request without media.
    pub media: Option<MediaStats>,
    /// `reasoning_effort: "max"` dropped a thinking budget that would
    /// otherwise have applied (spec server/08).
    pub thinking_budget_dropped: bool,
    /// The server's own request (GitHub #129, the warm-up): it runs through
    /// the scheduler like any other but is not a client's, so the telemetry
    /// consumer drops every fact about it — no request log line, no counter,
    /// no histogram sample.
    pub internal: bool,
    /// The type a request held to a **grammar** asked for (#593), read off
    /// its input where it is submitted: its line, `done` or `cancelled`,
    /// says it and what the grammar did. `None` for every other request.
    pub structured: Option<ignis_core::structured::StructuredKind>,
}

/// The server-side engine: a cheap, cloneable handle onto the model thread
/// (GitHub #69) that owns the core [`Scheduler`] exclusively for the life of
/// the loaded model — the server's, until a model switch replaces the engine
/// whole (spec model-switch/01).
pub struct Engine {
    /// The loaded model id — immutable for the engine's life (a model switch
    /// builds a new engine), so it is captured once here instead of crossing
    /// the command channel.
    model_id: String,
    /// The scheduler's per-sequence context, captured the same way.
    max_model_len: u32,
    /// How many requests the scheduler holds in flight (GitHub #336): the
    /// load's decode lanes, captured the same way -- what a fan-out sizes
    /// its waves by.
    max_in_flight: usize,
    /// The scheduler's solo width (GitHub #489), captured the same way, for
    /// `GET /v1/models`.
    prefill_chunk_solo: Option<u32>,
    /// The retained slots the scheduler keeps prefixes in, and the tokens of
    /// one KV page (GitHub #1025), captured the same way.
    retained_prefix_slots: u32,
    kv_page_tokens: u32,
    /// The width of the GDN's prefill kernels, and whether the prompt attention
    /// reads a key by the chunk it falls in (GitHub #1032), captured the same
    /// way.
    gdn_prefill_min_tokens: u32,
    prompt_keys_by_chunk: bool,
    /// The content hash of the artifact the backend runs on (GitHub #260),
    /// captured the same way: what the pointing head is keyed on.
    artifact: ignis_core::ArtifactHash,
    /// Shared by every clone, and held weakly by the backend's waker
    /// ([`transfer_waker`]): the channel disconnects once the last clone
    /// is gone.
    commands: Arc<std_mpsc::Sender<Command>>,
    facts: UnboundedSender<TelemetryFact>,
    /// The latest interval counters, published wait-free by the telemetry
    /// consumer after each tick (design §"telemetry: computed off the model
    /// thread, published wait-free").
    counters: Arc<ArcSwap<IntervalCounters>>,
    /// Moves every time a request leaves the scheduler — finished, or
    /// cancelled and then released by the next step — which is when a
    /// submission that found the engine full may be admitted (GitHub #282,
    /// the socket admission queue).
    freed: watch::Receiver<u64>,
    /// When a lane is expected to free (GitHub #327), as the telemetry
    /// consumer last published it: what a `503 engine_full` says to wait.
    lane_free: LaneFree,
}

/// When a lane is expected to free, on the telemetry clock (GitHub #327):
/// published by the telemetry consumer whenever a request comes or goes
/// ([`Telemetry::lane_free_at_ms`], [`Telemetry::lane_held_ms`]), read by a
/// refusal. Off the model thread on both sides: an estimate, never a cost to
/// a step. The two values are stored one after the other, so a refusal may
/// read one of them a publication behind: for an estimate, harmless.
#[derive(Clone)]
struct LaneFree {
    /// Milliseconds on `clock`; 0 for no estimate.
    at_ms: Arc<AtomicU64>,
    /// How long requests have held a lane, in milliseconds: how far past a
    /// refusal a lane is expected once `at_ms` has passed.
    held_ms: Arc<AtomicU64>,
    clock: Arc<dyn TelemetryClock>,
}

/// The longest `Retry-After` an estimate gives before its margin: 59 + 1 is
/// 60, the most the OpenAI SDK honours (past it, it backs off on its own).
const RETRY_AFTER_MAX_SECS: u64 = 59;

/// The longest wait, before the margin, once the oldest request is overdue:
/// the average hold has already proved wrong for it, so a client polls
/// sooner rather than leave a freed lane idle for up to a whole hold.
pub(crate) const RETRY_AFTER_OVERDUE_MAX_SECS: u64 = 15;

/// What an estimate's `Retry-After` adds past its clamp, so the retry lands
/// just after the lane frees rather than just before.
const RETRY_AFTER_MARGIN_SECS: u64 = 1;

impl LaneFree {
    fn new(clock: Arc<dyn TelemetryClock>) -> Self {
        Self { at_ms: Arc::new(AtomicU64::new(0)), held_ms: Arc::new(AtomicU64::new(0)), clock }
    }

    /// The seconds to wait: to the expected time, clamped to
    /// `1..=RETRY_AFTER_MAX_SECS`, or one hold from now once that time has
    /// passed (the oldest request is overdue), clamped to
    /// `1..=RETRY_AFTER_OVERDUE_MAX_SECS`; whole seconds rounded up, plus the
    /// margin. `1`, with no margin, when there is no estimate.
    fn retry_after_secs(&self) -> u64 {
        let at = self.at_ms.load(Ordering::Acquire);
        if at == 0 {
            return 1;
        }
        let now = self.clock.now_ms();
        let (wait, max) = if at > now {
            (at - now, RETRY_AFTER_MAX_SECS)
        } else {
            (self.held_ms.load(Ordering::Acquire), RETRY_AFTER_OVERDUE_MAX_SECS)
        };
        wait.div_ceil(1000).clamp(1, max) + RETRY_AFTER_MARGIN_SECS
    }
}

impl Clone for Engine {
    fn clone(&self) -> Self {
        Self {
            model_id: self.model_id.clone(),
            max_model_len: self.max_model_len,
            max_in_flight: self.max_in_flight,
            prefill_chunk_solo: self.prefill_chunk_solo,
            retained_prefix_slots: self.retained_prefix_slots,
            kv_page_tokens: self.kv_page_tokens,
            gdn_prefill_min_tokens: self.gdn_prefill_min_tokens,
            prompt_keys_by_chunk: self.prompt_keys_by_chunk,
            artifact: self.artifact,
            commands: Arc::clone(&self.commands),
            facts: self.facts.clone(),
            counters: Arc::clone(&self.counters),
            freed: self.freed.clone(),
            lane_free: self.lane_free.clone(),
        }
    }
}

impl Engine {
    /// Wrap a concrete scheduler in a server engine on the wall clock.
    /// Spawns the model thread immediately (server startup, for the
    /// process's whole life).
    pub fn new(scheduler: Box<dyn Scheduler>) -> Self {
        Self::with_clock(scheduler, Arc::new(SystemClock))
    }

    /// Wrap a concrete scheduler in a server engine whose telemetry reads
    /// `clock` for the request events' `duration_ms` / `tok_s` (a fixed
    /// clock keeps tests deterministic — ADR 0006). Spawns the model thread
    /// and the async telemetry consumer immediately.
    pub fn with_clock(scheduler: Box<dyn Scheduler>, clock: Arc<dyn TelemetryClock>) -> Self {
        Self::with_clock_and_driver(scheduler, clock).0
    }

    /// Same as [`Engine::with_clock`], but also returns the model thread's
    /// [`std::thread::JoinHandle`] (GitHub #71). Production keeps it on the
    /// [`crate::ActiveModel`] since the model switch (spec model-switch/01):
    /// a switch has to know the old scheduler is gone before the next load
    /// pins its own KV-RAM arena.
    /// A caller that needs the scheduler's GPU-resident state (weights, KV
    /// cache) fully released before proceeding — a switch, or between GPU
    /// integration tests sharing one process — must stop the model thread
    /// (drop every clone of the returned `Engine` so the command channel
    /// disconnects, or call [`Engine::shutdown`] when clones it cannot reach
    /// are still alive), then join the handle. Joining blocks until the
    /// model thread has actually exited and dropped the `Scheduler` it
    /// owned, so the next caller never races the GPU teardown of the
    /// previous one.
    pub fn with_clock_and_driver(
        mut scheduler: Box<dyn Scheduler>,
        clock: Arc<dyn TelemetryClock>,
    ) -> (Self, std::thread::JoinHandle<()>) {
        let model_id = scheduler.model_id().to_string();
        let max_model_len = scheduler.max_sequence_tokens();
        let max_in_flight = scheduler.max_in_flight();
        let prefill_chunk_solo = scheduler.prefill_chunk_solo();
        let retained_prefix_slots = scheduler.retained_prefix_slots();
        let kv_page_tokens = scheduler.kv_page_tokens();
        let gdn_prefill_min_tokens = scheduler.gdn_prefill_min_tokens();
        let prompt_keys_by_chunk = scheduler.prompt_keys_by_chunk();
        let artifact = scheduler.artifact();
        let (command_tx, command_rx) = std_mpsc::channel();
        let commands = Arc::new(command_tx);
        scheduler.set_transfer_waker(transfer_waker(&commands));
        let (facts_tx, facts_rx) = unbounded_channel();
        let counters = Arc::new(ArcSwap::from_pointee(IntervalCounters::default()));
        let (freed_tx, freed) = watch::channel(0);

        // The model thread: a single, dedicated OS thread that owns the
        // Scheduler + route table exclusively for the server's whole life.
        let facts_tx_for_thread = facts_tx.clone();
        let driver = std::thread::Builder::new()
            .name("ignis-model".into())
            .spawn(move || model_thread_loop(scheduler, command_rx, facts_tx_for_thread, freed_tx))
            .expect("spawning the model thread must not fail");

        // The telemetry consumer: an async task that owns `Telemetry` and
        // does all counter math / event emission off the model thread.
        let lane_free = LaneFree::new(Arc::clone(&clock));
        let telemetry = Telemetry::new(clock);
        tokio::spawn(telemetry_task(telemetry, facts_rx, Arc::clone(&counters), lane_free.clone()));

        (
            Self {
                model_id,
                max_model_len,
                max_in_flight,
                prefill_chunk_solo,
                retained_prefix_slots,
                kv_page_tokens,
                gdn_prefill_min_tokens,
                prompt_keys_by_chunk,
                artifact,
                commands,
                facts: facts_tx,
                counters,
                freed,
                lane_free,
            },
            driver,
        )
    }

    /// Use `provider` as the live counter source for the interval line (the
    /// §5 blocker seam: a real `Scheduler::stats` accessor, once core ships
    /// it, overrides the event-derived estimator).
    pub fn with_stats(self, provider: Arc<dyn IntervalStatsProvider>) -> Self {
        let _ = self.facts.send(TelemetryFact::SetStats(provider));
        self
    }

    /// Have the telemetry consumer keep `metrics` up to date from the facts
    /// it already receives (GitHub #89, ADR 0017). The model thread is not
    /// told: it sends exactly the facts it sent before.
    pub(crate) fn install_metrics(&self, metrics: Arc<Metrics>) {
        let _ = self.facts.send(TelemetryFact::SetMetrics(metrics));
    }

    /// Have the telemetry consumer read the load's own counters from
    /// `source` at every tick (GitHub #301, #302): host memory the device
    /// and the n-gram table write, read with no call into the model thread
    /// or the leaf. `None` takes them out again.
    pub(crate) fn install_counter_source(&self, source: Option<Arc<FlashNextCounterSource>>) {
        let _ = self.facts.send(TelemetryFact::SetCounterSource(source));
    }

    /// The loaded model id (for `GET /v1/models`) — immutable for the
    /// engine's life, read lock-free off this handle (never touches the
    /// model thread).
    pub fn model_id(&self) -> String {
        self.model_id.clone()
    }

    /// The model's context for one request, prompt plus `max_tokens`, in
    /// tokens (for `GET /v1/models`) — immutable like the model id.
    pub fn max_model_len(&self) -> u32 {
        self.max_model_len
    }

    /// How many requests the engine admits at once before it answers
    /// `SubmitError::Full` (GitHub #336): the load's decode lanes --
    /// immutable like the model id.
    pub fn max_in_flight(&self) -> usize {
        self.max_in_flight
    }

    /// The prefill chunk a prompt takes while no lane is decode-ready (GitHub
    /// #489): the load's solo width as resolved, the prefill chunk on a load
    /// with no wider one -- immutable like the model id.
    pub fn prefill_chunk_solo(&self) -> Option<u32> {
        self.prefill_chunk_solo
    }

    /// How many retained slots hold the prefixes this load keeps for later
    /// requests ([`Scheduler::retained_prefix_slots`]): 0 where it keeps none.
    pub fn retained_prefix_slots(&self) -> u32 {
        self.retained_prefix_slots
    }

    /// The tokens of one KV page: a kept prefix covers whole ones.
    pub fn kv_page_tokens(&self) -> u32 {
        self.kv_page_tokens
    }

    /// Where `input`'s prompt may be cut, by the scheduler's own rule: `None`
    /// for one held to no cuts of a question's (GitHub #1032).
    pub fn question_cuts(&self, input: &ignis_core::types::RequestInput) -> Option<QuestionCuts> {
        QuestionCuts::of(input, self.kv_page_tokens, self.gdn_prefill_min_tokens, self.prompt_keys_by_chunk)
    }

    /// The last position at or before `at` where this engine keeps `input`'s
    /// state; 0 for none.
    pub fn kept_floor(&self, input: &ignis_core::types::RequestInput, at: u32) -> u32 {
        self.kept_points(input, |points| points.floor(at))
    }

    /// Where this engine keeps `input`'s system block; 0 for none.
    pub fn retained_block(&self, input: &ignis_core::types::RequestInput) -> u32 {
        self.kept_points(input, |points| points.block())
    }

    /// Ask where this engine keeps `input`'s prompt, by the scheduler's own
    /// rule.
    fn kept_points(&self, input: &ignis_core::types::RequestInput, ask: impl FnOnce(KeptPoints<'_>) -> u32) -> u32 {
        let cuts = self.question_cuts(input);
        ask(KeptPoints { input, page_tokens: self.kv_page_tokens, cuts: cuts.as_ref() })
    }

    /// The content hash of the artifact this engine's backend runs on
    /// (GitHub #260) — immutable like the model id;
    /// [`ignis_core::ArtifactHash::UNKNOWN`] for a backend that opened none.
    pub fn artifact(&self) -> ignis_core::ArtifactHash {
        self.artifact
    }

    /// The latest interval counters, published wait-free by the telemetry
    /// consumer (a snapshot; never blocks on, or is blocked by, the model
    /// thread or the telemetry consumer).
    pub fn interval_counters(&self) -> IntervalCounters {
        *self.counters.load_full()
    }

    /// The `Retry-After` of a `503 engine_full` (GitHub #327), in seconds:
    /// when a lane is expected to free, plus a second, at most 60; `1` with
    /// nothing to go on. A read of what the telemetry consumer published.
    pub fn retry_after_secs(&self) -> u64 {
        self.lane_free.retry_after_secs()
    }

    /// Submit a request and attach its event stream. Sends a command to the
    /// model thread and awaits its one-shot reply — the model thread drains
    /// every queued command before its next `advance()`, so this completes
    /// promptly (at most one decode step of latency) even while the model
    /// thread is busy decoding other requests.
    ///
    /// Returns the request's id and its event stream. The stream delivers
    /// every [`SchedEvent`] the engine emits for that request (tokens,
    /// completions, evictions, restorations) and closes when the request
    /// completes.
    pub async fn submit(
        &self,
        input: RequestInput,
        class: RequestClass,
    ) -> Result<(RequestId, EventStream), SubmitError> {
        self.submit_with_media(input, class, None).await
    }

    /// [`Engine::submit`] for a request whose media were acquired first
    /// (GitHub #179): `media` rides on its `ignis.request.admitted` event.
    pub async fn submit_with_media(
        &self,
        input: RequestInput,
        class: RequestClass,
        media: Option<MediaStats>,
    ) -> Result<(RequestId, EventStream), SubmitError> {
        self.submit_with_notes(input, class, RequestNotes { media, ..RequestNotes::default() })
            .await
    }

    /// [`Engine::submit`] with what the request log says about the request
    /// beyond its input.
    ///
    /// An engine whose model thread has shut down ([`Engine::shutdown`], a
    /// model switch) answers [`SubmitError::Full`]: "not now", the 503 a
    /// client retries — by then the switch's gate, or the next model,
    /// answers it. A request that reached the handler before the switch and
    /// submits after the old model is gone is the one that sees this.
    pub async fn submit_with_notes(
        &self,
        input: RequestInput,
        class: RequestClass,
        notes: RequestNotes,
    ) -> Result<(RequestId, EventStream), SubmitError> {
        self.submit_stopping(input, class, notes, None).await
    }

    /// [`Engine::submit_with_notes`] for a request with stop sequences:
    /// `first_stop` is asked of its first token on the model thread (#518),
    /// and a request whose first token completes one ends there, as if its
    /// budget had.
    pub async fn submit_stopping(
        &self,
        input: RequestInput,
        class: RequestClass,
        notes: RequestNotes,
        first_stop: Option<FirstTokenStop>,
    ) -> Result<(RequestId, EventStream), SubmitError> {
        self.send_submit(input, class, notes, first_stop, None).await
    }

    /// [`Engine::submit_with_media`] for a prompt asked in a scope
    /// (GitHub #1030, ADR 0023): the retained state it leaves or resumes from
    /// is kept while that scope is open.
    pub async fn submit_kept(
        &self,
        input: RequestInput,
        class: RequestClass,
        media: Option<MediaStats>,
        kept_for: ignis_core::kept::KeptFor,
    ) -> Result<(RequestId, EventStream), SubmitError> {
        let notes = RequestNotes { media, ..RequestNotes::default() };
        self.send_submit(input, class, notes, None, Some(kept_for)).await
    }

    async fn send_submit(
        &self,
        input: RequestInput,
        class: RequestClass,
        notes: RequestNotes,
        first_stop: Option<FirstTokenStop>,
        kept_for: Option<ignis_core::kept::KeptFor>,
    ) -> Result<(RequestId, EventStream), SubmitError> {
        let (reply, reply_rx) = oneshot::channel();
        if self.commands.send(Command::Submit { input, class, notes, first_stop, kept_for, reply }).is_err() {
            return Err(SubmitError::Full);
        }
        let mut pending = Unread { engine: self, reply: reply_rx, read: false };
        let result = (&mut pending.reply).await;
        pending.read = true;
        // A dropped reply is a submit the thread never handled: it shut down
        // with the command still queued.
        result.unwrap_or(Err(SubmitError::Full))
    }

    /// Whether the scheduler would refuse `input` for good — unknown model,
    /// past the context, larger than the pool — whatever is in flight
    /// (GitHub #282): what a submission that met [`SubmitError::Full`] asks
    /// before it waits, since the scheduler answers `Full` first. A shut-down
    /// engine refuses nothing for good: its `Full` is the switch's, not the
    /// request's.
    pub async fn refusal(&self, input: RequestInput) -> Option<SubmitError> {
        let (reply, reply_rx) = oneshot::channel();
        if self.commands.send(Command::Refusal { input, reply }).is_err() {
            return None;
        }
        reply_rx.await.unwrap_or(None)
    }

    /// Stop the model thread (spec model-switch/01), however many clones of
    /// this handle are still alive: every request still in flight on it ends
    /// with [`FinishReason::Error`], the scheduler is dropped on the thread,
    /// and from then on this engine refuses every submission with
    /// [`SubmitError::Full`]. Fire-and-forget; join the thread's handle to
    /// wait for it (`crate::ActiveModel::shut_down` does both).
    ///
    /// Needed because a disconnect alone cannot be relied on: a streaming
    /// response's [`crate::api::CancelOnDrop`] keeps a clone for as long as
    /// its client reads, so a straggler past the switch's drain window would
    /// otherwise keep the old model — and its GPU memory — alive forever.
    pub fn shutdown(&self) {
        let _ = self.commands.send(Command::Shutdown);
    }

    /// Ask the model thread to abort an in-flight request. This is
    /// fire-and-forget so an HTTP response body's `Drop` can call it. Its
    /// `cancelled` line says its consumer let it go; see
    /// [`Engine::cancel_because`].
    pub fn cancel(&self, request: RequestId) {
        self.cancel_because(request, CancelCause::Consumer);
    }

    /// [`Engine::cancel`], for `cause` (GitHub #327): what the request's
    /// `ignis.request.cancelled` line says, when the caller knows better than
    /// "its consumer let it go". The first cancel's cause is the one logged.
    pub(crate) fn cancel_because(&self, request: RequestId, cause: CancelCause) {
        let _ = self.commands.send(Command::Cancel { request });
        // The scheduler releases a cancelled request without a `Done`, so the
        // telemetry consumer hears of it from here rather than from the model
        // thread, whose loop stays unchanged (ADR 0017).
        let _ = self.facts.send(TelemetryFact::Cancelled(request, cause));
    }

    /// End `request` at its caller's stop sequence (spec server/09) after
    /// `tokens` generated tokens. The scheduler releases it as it releases a
    /// cancelled request, but for the caller it finished: the request log
    /// and the completed counter report it done with `stop`, not cancelled.
    pub fn stop(&self, request: RequestId, tokens: u32) {
        let _ = self.commands.send(Command::Cancel { request });
        let _ = self.facts.send(TelemetryFact::Stopped(request, tokens));
    }

    /// A receiver that changes every time a request leaves the scheduler,
    /// finished or cancelled — a cancelled one after the step that releases
    /// it, not at the cancel (GitHub #282): what a submission that met
    /// [`SubmitError::Full`] waits on before it tries again. Mark the current
    /// value seen *before* the attempt, so a request that leaves between the
    /// refusal and the wait is not missed.
    pub fn freed(&self) -> watch::Receiver<u64> {
        self.freed.clone()
    }

    /// Tell the model thread fan-out `owner` has ended (GitHub #270), so the
    /// **fan-out head** it kept goes. Fire-and-forget, so a handler's `Drop`
    /// can call it when the client leaves mid-fan-out.
    pub fn end_fan_out(&self, owner: ignis_core::types::FanOutId) {
        let _ = self.commands.send(Command::EndFanOut { owner });
    }
}

/// A submission's reply while its caller waits for it. A caller that is gone
/// before reading it — a client that hung up, a queued socket response
/// cancelled — has made no `CancelOnDrop` yet, since it makes one from the
/// reply: so dropping this cancels what the engine admitted for it. The
/// reply is closed first, so the model thread either answered before (the
/// answer is read here) or cannot answer, and cancels the request itself.
struct Unread<'a> {
    engine: &'a Engine,
    reply: oneshot::Receiver<Result<(RequestId, EventStream), SubmitError>>,
    read: bool,
}

impl Drop for Unread<'_> {
    fn drop(&mut self) {
        if self.read {
            return;
        }
        self.reply.close();
        if let Ok(Ok((request, _))) = self.reply.try_recv() {
            self.engine.cancel(request);
        }
    }
}

/// The model thread's loop (GitHub #69): drains every queued command
/// (non-blocking), performs exactly one `Scheduler::advance()` when
/// anything is in flight or the backend woke it ([`Command::Wake`], GitHub
/// #828), and blocks on the command channel (no busy-spin) when idle.
/// Returns — a clean shutdown — once every [`Engine`] handle has
/// been dropped (the command channel disconnects), or at once on
/// [`Command::Shutdown`] (spec model-switch/01), after ending what is still
/// in flight ([`end_in_flight`]).
fn model_thread_loop(
    mut scheduler: Box<dyn Scheduler>,
    commands: std_mpsc::Receiver<Command>,
    facts: UnboundedSender<TelemetryFact>,
    freed: watch::Sender<u64>,
) {
    let mut streams: HashMap<RequestId, EventRoute> = HashMap::new();
    let mut first_stops: HashMap<RequestId, FirstTokenStop> = HashMap::new();
    // A request was cancelled since the last step. The scheduler releases it
    // no later than its next step, and only then does `freed` move: a
    // submission handled before that step still finds the engine full.
    let mut cancelled = false;
    // The backend woke the thread since the last step: a write to KV-disk
    // that moves on only at an advance, which an idle scheduler has none of.
    let mut woken = false;
    loop {
        // GitHub #811: the model thread's clock (`ignis_core::chain_timing`):
        // what the last step left to do, then the commands.
        chain_timing::lap(Part::Scheduler);
        loop {
            match commands.try_recv() {
                Ok(Command::Shutdown) => return end_in_flight(&mut *scheduler, &mut streams, &facts),
                Ok(Command::Wake) => woken = true,
                Ok(command) => {
                    cancelled |= handle_command(command, &mut *scheduler, &mut streams, &mut first_stops, &facts, &freed)
                }
                Err(std_mpsc::TryRecvError::Empty) => break,
                // Every Engine handle was dropped: clean shutdown (no
                // in-flight request is silently dropped — the process is
                // exiting anyway; nothing left to notify).
                Err(std_mpsc::TryRecvError::Disconnected) => return,
            }
        }
        chain_timing::lap(Part::Requests);
        if !scheduler.is_idle() || woken {
            woken = false;
            // #518: what the step's prefill phase emitted -- a prompt's first
            // token among it -- is routed before its decode round runs, and a
            // first token that completes a stop sequence ends its request
            // before the lane deal.
            let events = scheduler.advance_with(&mut |prefilled| {
                chain_timing::lap(Part::Scheduler);
                let stopped = first_token_stops(&prefilled, &mut first_stops);
                route_events(&prefilled, &mut streams, &facts, &freed);
                chain_timing::lap(Part::Tokens);
                mark_chain(&prefilled, true);
                stopped
            });
            chain_timing::lap(Part::Scheduler);
            // A round's tokens follow the lane deal: a stop among them is the
            // handler's to act on, as it always was.
            let _ = first_token_stops(&events, &mut first_stops);
            route_events(&events, &mut streams, &facts, &freed);
            chain_timing::lap(Part::Tokens);
            mark_chain(&events, false);
            if std::mem::take(&mut cancelled) {
                free(&freed);
            }
            // Read after the step, not before: the step that releases the
            // last request's pages is the last one there is, so a reading
            // taken before it would leave the release unreported until a
            // request that may never come (GitHub #216).
            let _ = facts.send(TelemetryFact::Tick(scheduler.occupancy()));
            continue;
        }
        // Nothing in flight: a cancelled request is already gone.
        if std::mem::take(&mut cancelled) {
            free(&freed);
        }
        // Idle: block on the next command instead of busy-spinning. An
        // unbounded `recv()` (rather than a timed wait) is deliberate: with
        // nothing in flight, there is no periodic work to come back for —
        // the only thing that can end the idle period is a new command, so
        // waking on exactly that costs strictly less than a bounded wait
        // that would poll on a timer for no reason (an idle server costs
        // ~no CPU either way, but this is the tighter of the two).
        chain_timing::lap(Part::Scheduler);
        let command = commands.recv();
        chain_timing::lap(Part::Waiting);
        match command {
            Ok(Command::Shutdown) => return end_in_flight(&mut *scheduler, &mut streams, &facts),
            Ok(Command::Wake) => woken = true,
            Ok(command) => {
                cancelled |= handle_command(command, &mut *scheduler, &mut streams, &mut first_stops, &facts, &freed)
            }
            Err(_) => return,
        }
        chain_timing::lap(Part::Requests);
    }
}

/// GitHub #811: the model thread's clock where `events` hold a request's
/// first token (a prefill's `events`, `first`) or its end, under
/// `IGNIS_ROUND_TIMING=1`; nothing without it.
fn mark_chain(events: &[SchedEvent], first: bool) {
    if !chain_timing::on() {
        return;
    }
    if first && events.iter().any(|event| matches!(event, SchedEvent::Token { .. })) {
        chain_timing::mark("first_token");
    }
    if events.iter().any(|event| matches!(event, SchedEvent::Done { .. })) {
        chain_timing::mark("done");
    }
}

/// End every request still routed when the model thread is told to shut
/// down (spec model-switch/01: a request the switch's drain window could not
/// wait for). Each is released through the scheduler's own cancel — the path
/// a client disconnect takes — so the scheduler that is about to be dropped
/// holds no live sequence; its caller is sent a `Done` with
/// [`FinishReason::Error`] first, which every handler already reports as an
/// engine error (an `engine_error` chunk on a stream) rather than a reply
/// that silently stopped; and telemetry hears it as a cancel, so the request
/// log and the in-flight gauges close their books on it.
fn end_in_flight(
    scheduler: &mut dyn Scheduler,
    streams: &mut HashMap<RequestId, EventRoute>,
    facts: &UnboundedSender<TelemetryFact>,
) {
    for (request, route) in streams.drain() {
        // Before the `Done`: a caller that ends on it cannot cancel first,
        // as its consumer letting it go.
        let _ = facts.send(TelemetryFact::Cancelled(request, CancelCause::Shutdown));
        let _ = route.send(SchedEvent::Done {
            request,
            tokens: 0,
            reason: FinishReason::Error,
            spec: None,
            readout: None,
            attention: None,
            drawn: None,
            thinking: None,
            reasoning_redirected_at: None,
        });
        scheduler.cancel(request);
    }
}

/// Handle one command against the thread-owned scheduler/route table.
/// Returns whether it cancelled a request, which the model thread's loop
/// reports on [`Engine::freed`] once the scheduler has released it.
fn handle_command(
    command: Command,
    scheduler: &mut dyn Scheduler,
    streams: &mut HashMap<RequestId, EventRoute>,
    first_stops: &mut HashMap<RequestId, FirstTokenStop>,
    facts: &UnboundedSender<TelemetryFact>,
    freed: &watch::Sender<u64>,
) -> bool {
    match command {
        Command::Submit { input, class, notes, first_stop, kept_for, reply } => {
            chain_timing::mark("submitted");
            // P3-06: the request log's `prompt_tokens` field is read here,
            // before `input` moves into `submit` — the scheduler's own
            // `Request` is not reachable from the telemetry consumer.
            let prompt_tokens = input.tokens.len() as u32;
            let notes = RequestNotes { structured: input.grammar.as_ref().map(|grammar| grammar.kind()), ..notes };
            let result = scheduler.submit(input, class).map(|id| {
                if let Some(kept_for) = kept_for {
                    scheduler.keep_for(id, kept_for);
                }
                let (route, stream) = unbounded_channel();
                streams.insert(id, route);
                if let Some(first_stop) = first_stop {
                    first_stops.insert(id, first_stop);
                }
                let _ = facts.send(TelemetryFact::Submitted(id, prompt_tokens, class, notes));
                (id, stream)
            });
            // A caller gone before its answer ([`Unread`]) leaves nothing
            // running: what was admitted for it is cancelled here, as its
            // own drop would have.
            if let Err(Ok((request, _))) = reply.send(result) {
                first_stops.remove(&request);
                if scheduler.cancel(request) {
                    streams.remove(&request);
                    let _ = facts.send(TelemetryFact::Cancelled(request, CancelCause::Consumer));
                    return true;
                }
            }
        }
        Command::Refusal { input, reply } => {
            let _ = reply.send(scheduler.refusal(&input));
        }
        Command::Cancel { request } => {
            first_stops.remove(&request);
            if scheduler.cancel(request) {
                streams.remove(&request);
                return true;
            }
        }
        // Routed like a step's events: the retained-slot gauge has to move
        // now, and an idle engine may not step again for a long time.
        Command::EndFanOut { owner } => {
            let events = scheduler.end_fan_out(owner);
            route_events(&events, streams, facts, freed);
        }
        // The loop intercepts them before they get here: one ends the loop,
        // the other steps it.
        Command::Shutdown | Command::Wake => {}
    }
    false
}

/// The requests whose first token among `events` completes a stop sequence
/// ([`FirstTokenStop`], #518). A request's probe goes at its first token or
/// at its end, whichever comes first: it asks of one token only.
fn first_token_stops(events: &[SchedEvent], probes: &mut HashMap<RequestId, FirstTokenStop>) -> Vec<RequestId> {
    let mut stopped = Vec::new();
    if probes.is_empty() {
        return stopped;
    }
    for event in events {
        match event {
            SchedEvent::Token { request, token } => {
                if probes.remove(request).is_some_and(|mut probe| probe(*token)) {
                    stopped.push(*request);
                }
            }
            SchedEvent::Done { request, .. } => {
                probes.remove(request);
            }
            _ => {}
        }
    }
    stopped
}

/// Route one step's emitted events into their registered per-request
/// streams, and push a copy of each onto the telemetry facts channel.
fn route_events(
    events: &[SchedEvent],
    streams: &mut HashMap<RequestId, EventRoute>,
    facts: &UnboundedSender<TelemetryFact>,
    freed: &watch::Sender<u64>,
) {
    for event in events {
        // Every event names the request it belongs to — except `Protected`
        // (an admission *batch* event: protection established for the
        // protected head in this step). It isn't per-request stream
        // content, so it is not routed to a stream, but the rest of the
        // batch (which may follow it) still is.
        if let Some(request) = event_request(event) {
            // The route may be gone (the handler already reaped the
            // stream): a failed send is a no-op, not an error. A miss (#593)
            // is the request log's alone: its handler has nothing to do with
            // one, and a reader batching a round's tokens would stop at it.
            // So is a request's queue for the prefill lane (GitHub #770).
            let log_only = matches!(event, SchedEvent::Miss { .. } | SchedEvent::PrefillQueue { .. });
            if let Some(route) = streams.get(&request).filter(|_| !log_only) {
                let _ = route.send(event.clone());
            }
            if let SchedEvent::Done { .. } = event {
                // Completion: close the stream (the dropped sender ends the
                // receiver — the `Done` itself was just delivered).
                streams.remove(&request);
                free(freed);
            }
        }
        let _ = facts.send(TelemetryFact::Routed(event.clone()));
    }
}

/// Tell whoever waits on [`Engine::freed`] that a request left the scheduler.
/// Never blocks, and a server with nobody waiting pays one counter bump.
fn free(freed: &watch::Sender<u64>) {
    freed.send_modify(|n| *n = n.wrapping_add(1));
}

/// The request an event belongs to, or `None` for `Protected` (an
/// admission-batch marker with no single owning request).
fn event_request(event: &SchedEvent) -> Option<RequestId> {
    match event {
        SchedEvent::Token { request, .. }
        | SchedEvent::Done { request, .. }
        | SchedEvent::Admitted { request, .. }
        | SchedEvent::Evicted { request, .. }
        | SchedEvent::Restored { request, .. }
        | SchedEvent::Requeued { request }
        | SchedEvent::SnapshotDropped { request }
        | SchedEvent::PrefixReused { request, .. }
        | SchedEvent::StateReused { request, .. }
        | SchedEvent::PrefillChunk { request, .. }
        | SchedEvent::RetainedSlotSkipped { request, .. }
        | SchedEvent::DiskSpilled { request, .. }
        | SchedEvent::Miss { request, .. }
        | SchedEvent::PrefillQueue { request, .. } => Some(*request),
        SchedEvent::Protected { .. }
        | SchedEvent::RetainedState { .. }
        | SchedEvent::RetainedSlots { .. }
        | SchedEvent::DiskFailure { .. }
        | SchedEvent::Overtake { .. } => None,
    }
}

/// The async telemetry consumer (GitHub #69): owns `Telemetry` and drains
/// the facts channel, calling the exact same methods the old inline driver
/// called — all event emission and counter math happens here, off the model
/// thread. After each tick, publishes the computed counters into `counters`
/// (the wait-free `ArcSwap` snapshot) — and also after every fact that moves
/// a request in or out of flight (spec model-switch/01): a tick comes only at
/// the end of a step, so a request submitted during a long first prefill
/// step, or cancelled on an idle engine that never steps again, would
/// otherwise be missing from (or stuck in) the counts the switch's drain
/// waits on.
async fn telemetry_task(
    mut telemetry: Telemetry,
    mut facts: UnboundedReceiver<TelemetryFact>,
    counters: Arc<ArcSwap<IntervalCounters>>,
    lane_free: LaneFree,
) {
    // GitHub #129: the requests the server made for itself, until their `Done`.
    let mut internal: std::collections::HashSet<RequestId> = std::collections::HashSet::new();
    while let Some(fact) = facts.recv().await {
        match &fact {
            TelemetryFact::Submitted(id, _, _, notes) if notes.internal => {
                internal.insert(*id);
                continue;
            }
            TelemetryFact::Routed(event) => {
                if let Some(id) = event_request(event).filter(|id| internal.contains(id)) {
                    if matches!(event, SchedEvent::Done { .. }) {
                        internal.remove(&id);
                    }
                    continue;
                }
            }
            TelemetryFact::Cancelled(id, _) | TelemetryFact::Stopped(id, _) if internal.remove(id) => continue,
            _ => {}
        }
        let moves_in_flight = matches!(
            &fact,
            TelemetryFact::Submitted(..)
                | TelemetryFact::Cancelled(..)
                | TelemetryFact::Stopped(..)
                | TelemetryFact::Routed(SchedEvent::Admitted { .. } | SchedEvent::Done { .. })
        );
        match fact {
            TelemetryFact::Submitted(id, prompt_tokens, class, notes) => {
                telemetry.note_submit(id, prompt_tokens, class);
                if let Some(media) = notes.media {
                    telemetry.note_media(id, media);
                }
                if notes.thinking_budget_dropped {
                    telemetry.note_thinking_budget_dropped(id);
                }
                if let Some(kind) = notes.structured {
                    telemetry.note_structured(id, kind);
                }
            }
            TelemetryFact::Routed(event) => match event {
                SchedEvent::Admitted { request, lane, .. } => telemetry.on_admitted(request, lane),
                SchedEvent::Token { request, .. } => telemetry.on_token(request),
                SchedEvent::Evicted {
                    request,
                    snapshot_micros,
                } => telemetry.on_evicted(request, snapshot_micros),
                SchedEvent::Restored {
                    request,
                    restore_micros,
                    ..
                } => telemetry.on_restored(request, restore_micros),
                SchedEvent::Requeued { request } => telemetry.on_requeued(request),
                SchedEvent::SnapshotDropped { request } => telemetry.on_snapshot_dropped(request),
                SchedEvent::DiskSpilled { request, from } => telemetry.on_disk_spilled(request, from),
                SchedEvent::DiskFailure { op } => telemetry.on_disk_failure(op),
                SchedEvent::Done {
                    request,
                    tokens,
                    reason,
                    spec,
                    // GitHub #238: the readout is the decision's answer and
                    // travels to its caller on the response stream, not into
                    // the telemetry counters — a decision generates nothing,
                    // so there is nothing here for `on_done` to count.
                    // GitHub #242: and a run's trace, for the same
                    // reason — its tokens were already counted one by one.
                    readout: _,
                    // GitHub #260: and a head point's scores, for the same
                    // reason as the readout.
                    attention: _,
                    drawn: _,
                    thinking,
                    reasoning_redirected_at,
                } => telemetry.on_done(request, tokens, reason, spec, thinking, reasoning_redirected_at),
                SchedEvent::Miss { request, repair_micros } => telemetry.on_miss(request, repair_micros),
                SchedEvent::PrefillChunk {
                    request,
                    prefilled_tokens,
                    encode_micros,
                    solo,
                    ..
                } => telemetry.on_prefill_chunk(request, prefilled_tokens, encode_micros, solo),
                SchedEvent::PrefillQueue { request, queue } => telemetry.on_prefill_queue(request, queue),
                SchedEvent::Overtake { holder, members, call_micros, balance_micros, failed } => {
                    telemetry.on_overtake(holder, &members, call_micros, balance_micros, failed)
                }
                SchedEvent::PrefixReused {
                    request,
                    tokens,
                    retained,
                    source,
                } => telemetry.on_prefix_reused(request, tokens, retained, source),
                // GitHub #186: `reuse_source`, `reused_prompt_tokens` and
                // `restore_ms` are per-request fields of the request log,
                // not a server-wide counter. A retained prefix reports the
                // same fields through `PrefixReused` (#325).
                SchedEvent::StateReused {
                    request,
                    source,
                    tokens,
                    restore_micros,
                    kind,
                } => telemetry.on_state_reused(request, source, kind, tokens, restore_micros),
                SchedEvent::RetainedState { operation, source, kind } => {
                    telemetry.on_retained_state(operation, source, kind)
                }
                SchedEvent::RetainedSlots { in_use, capacity } => {
                    telemetry.on_retained_slots(in_use, capacity)
                }
                SchedEvent::RetainedSlotSkipped {
                    request,
                    skip,
                    in_use,
                    capacity,
                } => telemetry.on_retained_slot_skipped(request, skip, in_use, capacity),
                _ => {}
            },
            TelemetryFact::Tick(occupancy) => {
                let snapshot = telemetry.emit_interval(occupancy);
                counters.store(Arc::new(snapshot));
            }
            TelemetryFact::Cancelled(request, cause) => telemetry.on_cancelled(request, cause),
            TelemetryFact::Stopped(request, tokens) => telemetry.on_stopped(request, tokens),
            TelemetryFact::SetStats(provider) => telemetry.with_stats(provider),
            TelemetryFact::SetMetrics(metrics) => telemetry.with_metrics(metrics),
            TelemetryFact::SetCounterSource(source) => telemetry.with_counter_source(source),
        }
        if moves_in_flight {
            // Before the counters: whoever sees them moved sees this too.
            lane_free.held_ms.store(telemetry.lane_held_ms().unwrap_or(0), Ordering::Release);
            lane_free.at_ms.store(telemetry.lane_free_at_ms().unwrap_or(0), Ordering::Release);
            counters.store(Arc::new(telemetry.counters()));
        }
    }
}

/// Take every [`SchedEvent::Token`] already waiting on `rx` onto `run`,
/// without waiting for one that is not there yet, and hand back the first
/// event that is not a token (the caller handles it next, so order holds).
///
/// What lets a streaming reader send a round's tokens — or whatever piled up
/// while its client was slow — as one delta instead of one per token, at no
/// added latency: nothing is ever held back for tokens still to come.
/// Telemetry is untouched: it counts every token on its own channel.
pub fn drain_tokens(rx: &mut EventStream, run: &mut Vec<TokenId>) -> Option<SchedEvent> {
    loop {
        match rx.try_recv() {
            Ok(SchedEvent::Token { token, .. }) => run.push(token),
            Ok(other) => return Some(other),
            Err(_) => return None,
        }
    }
}

/// Drive a submitted request's stream to completion: collect the generated
/// tokens until the request's [`SchedEvent::Done`] (or its stream closes),
/// returning them alongside why the request stopped (the OpenAI
/// `finish_reason`, GitHub #61 / P1-25). Bounded by `timeout` — a wedged
/// engine must not hang the client forever; a zero `timeout` is none
/// ([`crate::deadline::after`]).
pub async fn collect_tokens(
    rx: &mut EventStream,
    timeout: Duration,
) -> Result<(Vec<TokenId>, FinishReason), CollectError<Generated>> {
    collect_completion(rx, timeout).await.map(|c| (c.tokens, c.reason))
}

/// The prompt tokens `event` reports its request did not prefill (ADR
/// 0029): it resumed from retained state (a prompt checkpoint), or stood on
/// a shared prefix (retained or a live sibling's). A request claims one or
/// the other, never both, so the larger report is the whole of it — what
/// `usage`'s `cached_tokens` is, on chat and on responses alike.
pub fn reused_prompt_tokens(event: &SchedEvent) -> Option<u32> {
    match event {
        SchedEvent::StateReused { tokens, .. } | SchedEvent::PrefixReused { tokens, .. } => Some(*tokens),
        _ => None,
    }
}

/// A request's whole completion, as [`collect_completion`] gathers it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Completion {
    /// The generated tokens, in order.
    pub tokens: Vec<TokenId>,
    /// Why generation stopped.
    pub reason: FinishReason,
    /// What the request's thinking budget did (spec server/08) — `None`
    /// when none was in effect.
    pub thinking: Option<ignis_core::thinking_budget::BudgetOutcome>,
    /// The prompt tokens the request did not prefill
    /// ([`reused_prompt_tokens`]); 0 when none.
    pub cached_tokens: u32,
}

/// What a request had generated when its deadline passed
/// ([`CollectError::DeadlinePassed`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Generated {
    /// The generated tokens, in order.
    pub tokens: Vec<TokenId>,
    /// The prompt tokens the request did not prefill
    /// ([`reused_prompt_tokens`]); 0 when none.
    pub cached_tokens: u32,
}

/// [`collect_tokens`], keeping what the finish event said beyond the reason:
/// what the request's thinking budget did, which the response reports. Past
/// its deadline, what the request had generated by then comes back with the
/// error (ADR 0058).
pub async fn collect_completion(rx: &mut EventStream, timeout: Duration) -> Result<Completion, CollectError<Generated>> {
    let deadline = crate::deadline::after(timeout);
    let mut tokens = Vec::new();
    let mut cached_tokens = 0;
    loop {
        match tokio::time::timeout_at(deadline, rx.recv()).await {
            Ok(Some(event)) => match event {
                SchedEvent::Token { token, .. } => tokens.push(token),
                SchedEvent::Done { reason, thinking, .. } => {
                    return Ok(Completion { tokens, reason, thinking, cached_tokens })
                }
                // Other events for this request (admissions, evictions,
                // restorations) do not change the generated-token list —
                // keep draining, counting what the prompt reused.
                other => {
                    if let Some(reused) = reused_prompt_tokens(&other) {
                        cached_tokens = cached_tokens.max(reused);
                    }
                }
            },
            // The stream closed without a Done: the engine gave up on the
            // request.
            Ok(None) => return Err(CollectError::EngineGaveUp),
            Err(_) => return Err(CollectError::DeadlinePassed(Generated { tokens, cached_tokens })),
        }
    }
}

/// Drive a submitted **decision** to its answer (GitHub #239): wait for its
/// [`SchedEvent::Done`] and hand back the readout it finished with.
///
/// The mirror of [`collect_tokens`], and deliberately not a special case of
/// it: a decision emits no token, so there is nothing to collect but the
/// readout. A `Done` that carries none is a request the engine could not
/// answer — [`FinishReason::Error`] from the scheduler's own guard — and is
/// reported as the engine giving up rather than as an empty answer.
pub async fn collect_readout(
    rx: &mut EventStream,
    timeout: Duration,
) -> Result<ignis_core::decision::Readout, CollectError> {
    collect_decision(rx, timeout).await?.readout.ok_or(CollectError::EngineGaveUp)
}

/// What a submitted decision finished with, whichever way it was asked to be
/// read, as [`collect_decision`] gathers it.
#[derive(Debug, Clone)]
pub struct Decided {
    /// Its answer tokens' readout (GitHub #239).
    pub readout: Option<ignis_core::decision::Readout>,
    /// Its heads' **attention readout** (GitHub #260). `None` from a decision
    /// that asked for one is one the leaf could not read -- keys the layer's
    /// attention never materialized for it -- which the caller can say
    /// instead of reporting a timeout that did not happen.
    pub attention: Option<ignis_core::pointing::AttentionScores>,
    /// A **constrained decode**'s trace (GitHub #242): one draw per emitted
    /// token, in order. The tokens themselves are in the
    /// `SchedEvent::Token`s before it and are not collected: a run's caller
    /// wants the digits and their confidences, which the trace already pairs.
    pub drawn: Option<Vec<ignis_core::constrained::Draw>>,
    /// The prompt tokens it did not prefill ([`reused_prompt_tokens`]; 0 when
    /// none): what says whether a step claimed the prefix an earlier one kept
    /// (GitHub #1012, #1025).
    pub reused: u32,
}

/// Drive a submitted decision to its [`SchedEvent::Done`] and hand back all
/// it finished with; the caller, who knows what it asked for, says what a
/// missing reading means.
pub async fn collect_decision(rx: &mut EventStream, timeout: Duration) -> Result<Decided, CollectError> {
    let deadline = crate::deadline::after(timeout);
    let mut reused = 0;
    loop {
        match tokio::time::timeout_at(deadline, rx.recv()).await {
            Ok(Some(SchedEvent::Done { readout, attention, drawn, .. })) => {
                return Ok(Decided { readout, attention, drawn, reused });
            }
            // Every other event for this request -- its admission, its
            // prefill chunks, a restore -- says nothing about the answer.
            Ok(Some(other)) => reused = reused.max(reused_prompt_tokens(&other).unwrap_or(0)),
            Ok(None) => return Err(CollectError::EngineGaveUp),
            Err(_) => return Err(CollectError::DeadlinePassed(())),
        }
    }
}

/// Why a collector came back without the request's answer.
#[derive(Debug)]
pub enum CollectError<Cut = ()> {
    /// The engine gave up on the request: its stream closed without a `Done`
    /// — a fault, or a cancel that was not the caller's — or, for a
    /// decision's readout, a head point's rows or a constrained decode's
    /// trace, its `Done` carried none. Never the deadline.
    EngineGaveUp,
    /// The deadline passed first (ADR 0058), with what the request had made
    /// by then: its tokens for a completion ([`Generated`]), nothing for a
    /// request with no partial answer. The caller cancels the request.
    DeadlinePassed(Cut),
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use ignis_core::mock::{GatedCompute, MockCompute};
    use ignis_core::checkpoint::ReuseSource;
    use ignis_core::{ConcreteScheduler, Compute, DecodeParams, EngineMode, SchedulerConfig};

    /// A test engine: the concrete scheduler over a deterministic mock
    /// compute (ADR 0006 — CPU-only).
    fn test_engine() -> (Engine, Arc<MockCompute>) {
        let compute = Arc::new(MockCompute::new());
        let scheduler = ConcreteScheduler::with_config(
            SchedulerConfig {
                model: "test-model".into(),
                ..SchedulerConfig::default()
            },
            compute.clone(),
        );
        (Engine::new(Box::new(scheduler)), compute)
    }

    fn input(model: &str, tokens: Vec<TokenId>, max_tokens: Option<u32>) -> RequestInput {
        RequestInput {
            decision: None,
            constrained: None,
            forced_literal: None,
            grammar: None,
            warm_up: false,
            multimodal: None,
            opener_tokens: None,
            user_turn_tokens: None,
            system_block_tokens: None,
            reuse_boundaries: Vec::new(),
            model: model.into(),
            tokens,
            params: DecodeParams {
                max_tokens,
                ..DecodeParams::default()
            },
        }
    }

    /// Drain a request's stream to its `Done`, returning the tokens
    /// generated along the way plus why it stopped.
    async fn drain_to_done(rx: &mut EventStream) -> (Vec<TokenId>, FinishReason) {
        let mut tokens = Vec::new();
        loop {
            match rx.recv().await.expect("the stream must reach a Done before closing") {
                SchedEvent::Token { token, .. } => tokens.push(token),
                SchedEvent::Done { reason, .. } => return (tokens, reason),
                _ => {}
            }
        }
    }

    #[tokio::test]
    async fn tokens_route_to_the_request_stream() {
        let (engine, compute) = test_engine();
        let (id, mut rx) = engine
            .submit(input("test-model", vec![1, 2, 3], Some(2)), RequestClass::Interactive)
            .await
            .expect("submit");
        let (tokens, reason) = drain_to_done(&mut rx).await;
        // The mock's deterministic stream (seed 0): pin the exact tokens,
        // not just "some tokens" — proves the routed stream carries the
        // engine's real token ids in order.
        assert_eq!(tokens, vec![compute.token_for(id, 0), compute.token_for(id, 1)]);
        assert_eq!(reason, FinishReason::Length);
    }

    #[tokio::test]
    async fn unknown_model_is_rejected_at_submit() {
        let (engine, _) = test_engine();
        let err = engine
            .submit(input("no-such-model", vec![1], Some(1)), RequestClass::Interactive)
            .await
            .expect_err("submit must fail for an unknown model");
        assert!(matches!(err, SubmitError::UnknownModel(_)));
    }

    #[tokio::test]
    async fn the_stream_closes_on_completion() {
        let (engine, _) = test_engine();
        let (_id, mut rx) = engine
            .submit(input("test-model", vec![1], Some(1)), RequestClass::Interactive)
            .await
            .expect("submit");
        let (tokens, _reason) = drain_to_done(&mut rx).await;
        assert_eq!(tokens.len(), 1);
        // The engine removed the route on Done: the stream is fully closed.
        assert!(rx.recv().await.is_none());
    }

    #[tokio::test]
    async fn an_unbounded_request_completes_at_its_reservation_cap() {
        // `max_tokens: None`: the request's sequence is capped at
        // `max_sequence_tokens` (8192), prompt included (GitHub #166), and
        // it completes exactly there (the reservation is a hard cap — pins
        // that un-capped requests still terminate, so their streams never
        // hang).
        let (engine, _) = test_engine();
        let (_id, mut rx) = engine
            .submit(input("test-model", vec![1], None), RequestClass::Interactive)
            .await
            .expect("submit");
        let (tokens, reason) = drain_to_done(&mut rx).await;
        assert_eq!(tokens.len(), 8191, "1 prompt token + 8191 generated = the 8192 limit");
        assert_eq!(reason, FinishReason::Length);
    }

    /// A scheduler that emits a single `[Protected, Token, Done]` batch for
    /// one request on its first `advance()` (then nothing). Used to pin
    /// that a `Protected` (admission-batch) event does *not* drop the
    /// `Token`/`Done` events that follow it in the same step's batch.
    struct ProtectedBatchScheduler {
        // Starts `false`: nothing is in flight until `submit` is called.
        // `is_idle` must report this, not just whether the batch has
        // already been emitted — the model thread's loop calls `is_idle`
        // in a `try_recv`-then-`advance` race against the async side's
        // `submit` command, and a scheduler that reports "not idle" before
        // anything was ever submitted lets `advance` run (and emit, and
        // discard, its one-shot batch) before the request's stream route
        // is even registered, silently dropping the batch and hanging the
        // test's `rx.recv()` forever.
        submitted: bool,
        emitted: bool,
    }

    impl ProtectedBatchScheduler {
        const MODEL: &'static str = "fake-model";
        const ID: RequestId = 42;
    }

    impl Scheduler for ProtectedBatchScheduler {
        fn share_request_ids(&mut self, _: ignis_core::RequestIds) {}
        fn submit(
            &mut self,
            _input: RequestInput,
            _class: RequestClass,
        ) -> Result<RequestId, SubmitError> {
            self.submitted = true;
            Ok(Self::ID)
        }
        fn cancel(&mut self, _request: RequestId) -> bool {
            false
        }
        fn advance(&mut self) -> Vec<SchedEvent> {
            if self.emitted {
                return Vec::new();
            }
            self.emitted = true;
            // The `Protected` event is an admission-batch marker (protection
            // opened for the head) — in the real scheduler it can precede
            // the decode-phase `Token`/`Done` of the *same* step. The
            // router must skip it and still route what follows.
            vec![
                SchedEvent::Protected {
                    epoch: 1,
                    head: Self::ID,
                    donors: Vec::new(),
                },
                SchedEvent::Token {
                    request: Self::ID,
                    token: 7,
                },
                SchedEvent::Done {
                    readout: None,
                    drawn: None,
                    request: Self::ID,
                    tokens: 1,
                    reason: FinishReason::Stop,
                    spec: None,
                    attention: None,
                    thinking: None,
                    reasoning_redirected_at: None,
                },
            ]
        }
        fn is_idle(&self) -> bool {
            !self.submitted || self.emitted
        }
        fn model_id(&self) -> &str {
            Self::MODEL
        }
        fn max_sequence_tokens(&self) -> u32 {
            8192
        }
        fn mode(&self) -> EngineMode {
            EngineMode::Serving
        }
        fn occupancy(&self) -> ignis_core::Occupancy {
            ignis_core::Occupancy::default()
        }
    }

    /// A scheduler that emits a single `[PrefixReused, Token, Done]` batch
    /// for one request on its first `advance()` (then nothing). Pins that a
    /// `PrefixReused` (core-07) event is *routed* to the request's stream
    /// (it carries a `request` id, unlike the `Protected` batch marker) and
    /// does not drop the `Token`/`Done` events that follow it.
    struct PrefixReuseBatchScheduler {
        // See `ProtectedBatchScheduler::submitted`.
        submitted: bool,
        emitted: bool,
    }

    impl Scheduler for PrefixReuseBatchScheduler {
        fn share_request_ids(&mut self, _: ignis_core::RequestIds) {}
        fn submit(
            &mut self,
            _input: RequestInput,
            _class: RequestClass,
        ) -> Result<RequestId, SubmitError> {
            self.submitted = true;
            Ok(ProtectedBatchScheduler::ID)
        }
        fn cancel(&mut self, _request: RequestId) -> bool {
            false
        }
        fn advance(&mut self) -> Vec<SchedEvent> {
            if self.emitted {
                return Vec::new();
            }
            self.emitted = true;
            // The `PrefixReused` event (a sibling's prefill skipped the
            // cached prefix, core-07) carries the request's id, so the
            // router forwards it to the request's stream (it is not a
            // per-request *content* event, but it is per-request — unlike
            // the `Protected` batch marker, which has no request and is
            // skipped). The subsequent `Token`/`Done` must still route.
            vec![
                SchedEvent::PrefixReused {
                    request: ProtectedBatchScheduler::ID,
                    tokens: 32,
                    retained: false,
                    source: ReuseSource::Device,
                },
                SchedEvent::Token {
                    request: ProtectedBatchScheduler::ID,
                    token: 7,
                },
                SchedEvent::Done {
                    readout: None,
                    drawn: None,
                    request: ProtectedBatchScheduler::ID,
                    tokens: 1,
                    reason: FinishReason::Stop,
                    spec: None,
                    attention: None,
                    thinking: None,
                    reasoning_redirected_at: None,
                },
            ]
        }
        fn is_idle(&self) -> bool {
            !self.submitted || self.emitted
        }
        fn model_id(&self) -> &str {
            ProtectedBatchScheduler::MODEL
        }
        fn max_sequence_tokens(&self) -> u32 {
            8192
        }
        fn mode(&self) -> EngineMode {
            EngineMode::Serving
        }
        fn occupancy(&self) -> ignis_core::Occupancy {
            ignis_core::Occupancy::default()
        }
    }

    #[tokio::test]
    async fn a_prefix_reused_event_is_routed_to_the_request_stream() {
        let engine = Engine::new(Box::new(PrefixReuseBatchScheduler {
            submitted: false,
            emitted: false,
        }));
        let (id, mut rx) = engine
            .submit(input("fake-model", vec![1], Some(1)), RequestClass::Interactive)
            .await
            .expect("submit");
        assert_eq!(id, ProtectedBatchScheduler::ID);
        let mut saw_reused = false;
        let mut saw_token = false;
        let mut saw_done = false;
        while let Some(event) = rx.recv().await {
            match event {
                SchedEvent::PrefixReused { request, .. } if request == id => saw_reused = true,
                SchedEvent::Token { .. } => saw_token = true,
                SchedEvent::Done { .. } => saw_done = true,
                _ => {}
            }
        }
        assert!(
            saw_reused,
            "a PrefixReused event must be routed to the request's stream"
        );
        assert!(saw_token, "the batch's Token must be routed after a PrefixReused");
        assert!(saw_done, "the batch's Done must be routed after a PrefixReused");
    }

    #[tokio::test]
    async fn a_protected_event_does_not_drop_the_same_batches_events() {
        let engine = Engine::new(Box::new(ProtectedBatchScheduler {
            submitted: false,
            emitted: false,
        }));
        let (id, mut rx) = engine
            .submit(input("fake-model", vec![1], Some(1)), RequestClass::Interactive)
            .await
            .expect("submit");
        assert_eq!(id, ProtectedBatchScheduler::ID);
        let mut saw_token = false;
        let mut saw_done = false;
        while let Some(event) = rx.recv().await {
            match event {
                SchedEvent::Token { .. } => saw_token = true,
                SchedEvent::Done { .. } => saw_done = true,
                _ => {}
            }
        }
        assert!(saw_token, "the batch's Token must be routed after a Protected");
        assert!(saw_done, "the batch's Done must be routed after a Protected");
    }

    /// A scheduler whose one step hands a `Token` over at the end of its
    /// prefill phase (#518), then holds its "decode round" until the test
    /// lets it go, and ends the request.
    struct HandsOverBeforeItsRound {
        submitted: bool,
        stepped: bool,
        round: std_mpsc::Receiver<()>,
    }

    impl Scheduler for HandsOverBeforeItsRound {
        fn share_request_ids(&mut self, _: ignis_core::RequestIds) {}
        fn submit(&mut self, _input: RequestInput, _class: RequestClass) -> Result<RequestId, SubmitError> {
            self.submitted = true;
            Ok(ProtectedBatchScheduler::ID)
        }
        fn cancel(&mut self, _request: RequestId) -> bool {
            false
        }
        fn advance(&mut self) -> Vec<SchedEvent> {
            unreachable!("the model thread steps through advance_with")
        }
        fn advance_with(&mut self, prefilled: &mut dyn FnMut(Vec<SchedEvent>) -> Vec<RequestId>) -> Vec<SchedEvent> {
            self.stepped = true;
            prefilled(vec![SchedEvent::Token { request: ProtectedBatchScheduler::ID, token: 7 }]);
            let _ = self.round.recv();
            vec![SchedEvent::Done {
                readout: None,
                drawn: None,
                request: ProtectedBatchScheduler::ID,
                tokens: 1,
                reason: FinishReason::Stop,
                spec: None,
                attention: None,
                thinking: None,
                reasoning_redirected_at: None,
            }]
        }
        fn is_idle(&self) -> bool {
            !self.submitted || self.stepped
        }
        fn model_id(&self) -> &str {
            ProtectedBatchScheduler::MODEL
        }
        fn max_sequence_tokens(&self) -> u32 {
            8192
        }
        fn mode(&self) -> EngineMode {
            EngineMode::Serving
        }
        fn occupancy(&self) -> ignis_core::Occupancy {
            ignis_core::Occupancy::default()
        }
    }

    /// #518: what a step's prefill phase hands over reaches the request's
    /// stream while the step is still running its decode round.
    #[tokio::test]
    async fn the_prefill_phase_events_are_routed_before_the_step_ends() {
        let (round, held) = std_mpsc::channel();
        let engine = Engine::new(Box::new(HandsOverBeforeItsRound { submitted: false, stepped: false, round: held }));
        let (_id, mut rx) = engine
            .submit(input("fake-model", vec![1], Some(1)), RequestClass::Interactive)
            .await
            .expect("submit");
        let first = tokio::time::timeout(Duration::from_secs(10), rx.recv())
            .await
            .expect("the token arrives while the round is still held");
        assert!(matches!(first, Some(SchedEvent::Token { token: 7, .. })), "{first:?}");
        round.send(()).unwrap();
        assert!(matches!(rx.recv().await, Some(SchedEvent::Done { .. })));
    }

    /// A scheduler with nothing in flight, ever, that hands the test the
    /// waker the engine gives it and tells it of every step (GitHub #828).
    struct Wakes {
        waker: Arc<std::sync::Mutex<Option<TransferWaker>>>,
        stepped: std_mpsc::Sender<()>,
    }

    impl Wakes {
        fn new() -> (Self, Arc<std::sync::Mutex<Option<TransferWaker>>>, std_mpsc::Receiver<()>) {
            let waker = Arc::new(std::sync::Mutex::new(None));
            let (stepped, steps) = std_mpsc::channel();
            (Self { waker: Arc::clone(&waker), stepped }, waker, steps)
        }
    }

    impl Scheduler for Wakes {
        fn share_request_ids(&mut self, _: ignis_core::RequestIds) {}
        fn submit(&mut self, _input: RequestInput, _class: RequestClass) -> Result<RequestId, SubmitError> {
            Err(SubmitError::Full)
        }
        fn cancel(&mut self, _request: RequestId) -> bool {
            false
        }
        fn advance(&mut self) -> Vec<SchedEvent> {
            let _ = self.stepped.send(());
            Vec::new()
        }
        fn is_idle(&self) -> bool {
            true
        }
        fn set_transfer_waker(&mut self, waker: TransferWaker) {
            *self.waker.lock().unwrap() = Some(waker);
        }
        fn model_id(&self) -> &str {
            "fake-model"
        }
        fn max_sequence_tokens(&self) -> u32 {
            8192
        }
        fn mode(&self) -> EngineMode {
            EngineMode::Idle
        }
        fn occupancy(&self) -> ignis_core::Occupancy {
            ignis_core::Occupancy::default()
        }
    }

    /// GitHub #828: the backend's wake steps an idle model thread once, as a
    /// write to KV-disk that outlived its request needs to land, and nothing
    /// else steps it: no request, no timer.
    #[tokio::test]
    async fn a_wake_steps_the_idle_model_thread_once_and_nothing_else_does() {
        let (scheduler, waker, steps) = Wakes::new();
        let engine = Engine::new(Box::new(scheduler));
        let waker = waker.lock().unwrap().clone().expect("the engine hands its scheduler a waker");
        // Each round trip through the command channel ends with the thread
        // back on it, having stepped if it was going to.
        assert_eq!(engine.refusal(input("fake-model", vec![1], Some(1))).await, None);
        assert!(steps.try_recv().is_err(), "an idle thread does not step on its own");
        waker();
        steps.recv_timeout(Duration::from_secs(10)).expect("the wake stepped it");
        assert_eq!(engine.refusal(input("fake-model", vec![1], Some(1))).await, None);
        assert!(steps.try_recv().is_err(), "once");
    }

    /// GitHub #828: the waker holds the command channel weakly, so a backend
    /// that keeps it keeps no model thread alive once every engine is gone.
    #[tokio::test]
    async fn the_waker_keeps_no_model_thread_alive_once_every_engine_is_gone() {
        let (scheduler, waker, _steps) = Wakes::new();
        let (engine, driver) = Engine::with_clock_and_driver(Box::new(scheduler), Arc::new(SystemClock));
        let waker = waker.lock().unwrap().clone().expect("the engine hands its scheduler a waker");
        drop(engine);
        let (joined_tx, joined) = std_mpsc::channel();
        std::thread::spawn(move || {
            let _ = driver.join();
            let _ = joined_tx.send(());
        });
        joined.recv_timeout(Duration::from_secs(10)).expect("the model thread ended with its last engine");
        waker();
    }

    #[test]
    fn draining_takes_the_waiting_tokens_and_stops_at_the_first_other_event() {
        let (route, mut rx) = unbounded_channel();
        for token in [7, 8, 9] {
            route.send(SchedEvent::Token { request: 1, token }).unwrap();
        }
        route.send(SchedEvent::Requeued { request: 1 }).unwrap();
        route.send(SchedEvent::Token { request: 1, token: 10 }).unwrap();
        let mut run = vec![6];
        let held = drain_tokens(&mut rx, &mut run);
        assert_eq!(run, [6, 7, 8, 9]);
        assert!(matches!(held, Some(SchedEvent::Requeued { .. })), "{held:?}");
        let mut next = Vec::new();
        assert!(drain_tokens(&mut rx, &mut next).is_none(), "nothing waits behind the last token");
        assert_eq!(next, [10]);
    }

    // ── the primary seam: the isolated model thread (GitHub #69) ──────────

    #[tokio::test]
    async fn a_submit_completes_promptly_while_another_request_is_held_mid_decode() {
        let (gated, controller) = GatedCompute::new(Arc::new(MockCompute::new()));
        let scheduler = ConcreteScheduler::with_config(
            SchedulerConfig {
                model: "test-model".into(),
                ..SchedulerConfig::default()
            },
            gated.clone() as Arc<dyn Compute>,
        );
        let engine = Engine::new(Box::new(scheduler));

        // Arm the gate before anything is submitted: the very first
        // decode_step call (for request A, below) blocks until released.
        gated.arm();
        let (id_a, rx_a) = engine
            .submit(
                input("test-model", vec![1, 2, 3], Some(8000)),
                RequestClass::Interactive,
            )
            .await
            .expect("submit A");

        // Blocks until the model thread is confirmed stuck inside A's first
        // decode_step call — it cannot service anything else right now.
        controller.wait_entered();

        // `model_id` never touches the model thread — it answers instantly
        // even while the thread is stuck inside a compute call.
        assert_eq!(engine.model_id(), "test-model");

        // Submit B while A is held. If the old shared-mutex design were
        // still in place, this would have to wait for A's *entire*
        // generation; here it only has to wait for the model thread to
        // finish draining its command queue, which happens the instant A's
        // held step returns.
        let engine_b = engine.clone();
        let submit_b = tokio::spawn(async move {
            engine_b
                .submit(input("test-model", vec![9], Some(1)), RequestClass::Interactive)
                .await
        });
        // Let the spawned task actually enqueue its command before we
        // release the hold (deterministic: one yield, not a sleep).
        tokio::task::yield_now().await;

        controller.release();

        let (id_b, mut rx_b) = submit_b
            .await
            .expect("the submit task must not panic")
            .expect("submit B");
        assert_ne!(id_a, id_b);

        // Both requests still complete normally once the gate stops
        // interfering with anything further.
        let (_tokens_b, _reason_b) = drain_to_done(&mut rx_b).await;
        // Drop A's stream without draining it to completion — the model
        // thread's shutdown must not hang on an abandoned request.
        drop(rx_a);
    }

    /// The socket admission queue's wake-up (GitHub #282). A cancel only
    /// marks its request; the scheduler releases it at its next step, so a
    /// submission handled in between still finds the engine full. Had
    /// `freed` moved at the cancel, a queued request woken by that move and
    /// answered full would wait for a move that had already come — and never
    /// be admitted. It moves after the step that releases the request.
    #[tokio::test]
    async fn freed_moves_after_the_step_that_releases_a_cancelled_request() {
        let (gated, gate) = GatedCompute::new(Arc::new(MockCompute::new()));
        // Two places, and room for two requests that run until cancelled.
        let scheduler = ConcreteScheduler::with_config(
            SchedulerConfig {
                model: "test-model".into(),
                max_in_flight: 2,
                max_sequence_tokens: 2 << 20,
                kv_capacity_pages: (2 << 20) / 16 * 2,
                ..SchedulerConfig::default()
            },
            gated.clone() as Arc<dyn Compute>,
        );
        let engine = Engine::new(Box::new(scheduler));
        let mut freed = engine.freed();
        let long = || input("test-model", vec![1, 2, 3], Some(1_000_000));
        let (a, mut rx_a) = engine.submit(long(), RequestClass::Interactive).await.expect("submit A");
        let (_, mut rx_c) = engine.submit(long(), RequestClass::Interactive).await.expect("submit C");
        // Both decoding: every step from here on calls `decode_step`.
        for rx in [&mut rx_a, &mut rx_c] {
            loop {
                if let SchedEvent::Token { .. } = rx.recv().await.expect("a long request is running") {
                    break;
                }
            }
        }

        // Hold a step, and queue behind it A's cancel, then B's submission:
        // the thread handles both before its next step.
        gated.arm();
        gate.wait_entered();
        engine.cancel(a);
        let submit = |engine: &Engine| {
            let engine = engine.clone();
            tokio::spawn(async move {
                engine.submit(input("test-model", vec![9], Some(1)), RequestClass::Interactive).await
            })
        };
        let first_try = submit(&engine);
        tokio::task::yield_now().await;
        // Hold the next step too: the one that releases A.
        gated.arm();
        gate.release();
        let refused = first_try.await.expect("the submit task must not panic");
        assert!(matches!(refused, Err(SubmitError::Full)), "A still held its place: {refused:?}");
        gate.wait_entered();

        // Whatever `freed` did up to B's answer, B has seen. C's next step is
        // held, so C cannot finish and move `freed` itself.
        freed.borrow_and_update();
        gated.arm();
        gate.release();
        tokio::time::timeout(Duration::from_secs(10), freed.changed())
            .await
            .expect("freed moves once the cancelled request has left the scheduler")
            .expect("the model thread is running");

        // And its move means room: B is admitted now.
        let second_try = submit(&engine);
        tokio::task::yield_now().await;
        gate.wait_entered();
        gate.release();
        second_try.await.expect("the submit task must not panic").expect("B is admitted once freed moved");
    }

    /// A submission whose caller is gone before it reads the reply leaves no
    /// request running — a client that hangs up mid-fan-out (spec decide/04),
    /// or a queued socket response cancelled as it is admitted. Either the
    /// engine admits it after the caller left, and the reply has nowhere to
    /// go; or the reply came back and was never read. No `CancelOnDrop`
    /// exists yet in either case: the caller only makes one from the reply.
    #[tokio::test]
    async fn a_submission_whose_caller_is_gone_leaves_no_request_running() {
        let (gated, gate) = GatedCompute::new(Arc::new(MockCompute::new()));
        // Room for three requests that run until cancelled.
        let inner = ConcreteScheduler::with_config(
            SchedulerConfig {
                model: "test-model".into(),
                max_in_flight: 3,
                max_sequence_tokens: 2 << 20,
                kv_capacity_pages: (2 << 20) / 16 * 3,
                ..SchedulerConfig::default()
            },
            gated.clone() as Arc<dyn Compute>,
        );
        let (admitted_tx, admitted) = std_mpsc::channel();
        let (cancelled_tx, cancelled) = std_mpsc::channel();
        let engine = Engine::new(Box::new(Recording { inner, admitted: admitted_tx, cancelled: cancelled_tx }));
        let long = || input("test-model", vec![1, 2, 3], Some(2_000_000));
        let (a, mut rx_a) = engine.submit(long(), RequestClass::Interactive).await.expect("submit A");
        // A decoding: every step from here on calls `decode_step`.
        loop {
            if let SchedEvent::Token { .. } = rx_a.recv().await.expect("a long request is running") {
                break;
            }
        }

        // Hold a step, and send B's and C's submissions behind it: each
        // future polled once, its command queued, its reply not yet there.
        gated.arm();
        gate.wait_entered();
        let mut b = Box::pin(engine.submit(long(), RequestClass::Interactive));
        let mut c = Box::pin(engine.submit(long(), RequestClass::Interactive));
        std::future::poll_fn(|cx| {
            assert!(b.as_mut().poll(cx).is_pending() && c.as_mut().poll(cx).is_pending());
            std::task::Poll::Ready(())
        })
        .await;
        // B's caller leaves before the engine answers it.
        drop(b);
        gate.release();
        // C's reply comes back — a later command's answer comes after it —
        // and C's caller leaves without reading it.
        assert!(engine.refusal(input("test-model", vec![9], Some(1))).await.is_none());
        drop(c);

        // The engine admitted both, and both are cancelled; A, whose caller
        // is still here, is not.
        let within = Duration::from_secs(10);
        let left: std::collections::BTreeSet<RequestId> =
            (0..3).map(|_| admitted.recv_timeout(within).expect("A, B and C were admitted")).filter(|&id| id != a).collect();
        let mut seen = std::collections::BTreeSet::new();
        while seen != left {
            let id = cancelled
                .recv_timeout(within)
                .unwrap_or_else(|_| panic!("a request whose caller left is still running: cancelled {seen:?} of {left:?}"));
            assert_ne!(id, a, "A's caller is still here");
            seen.insert(id);
        }
    }

    /// The concrete scheduler, reporting every request it admits and every
    /// cancel it is asked for.
    struct Recording {
        inner: ConcreteScheduler,
        admitted: std_mpsc::Sender<RequestId>,
        cancelled: std_mpsc::Sender<RequestId>,
    }

    impl Scheduler for Recording {
        fn share_request_ids(&mut self, ids: ignis_core::RequestIds) {
            self.inner.share_request_ids(ids)
        }
        fn submit(&mut self, input: RequestInput, class: RequestClass) -> Result<RequestId, SubmitError> {
            let id = self.inner.submit(input, class)?;
            let _ = self.admitted.send(id);
            Ok(id)
        }
        fn refusal(&self, input: &RequestInput) -> Option<SubmitError> {
            self.inner.refusal(input)
        }
        fn cancel(&mut self, request: RequestId) -> bool {
            let _ = self.cancelled.send(request);
            self.inner.cancel(request)
        }
        fn advance(&mut self) -> Vec<SchedEvent> {
            self.inner.advance()
        }
        fn is_idle(&self) -> bool {
            self.inner.is_idle()
        }
        fn model_id(&self) -> &str {
            Scheduler::model_id(&self.inner)
        }
        fn max_sequence_tokens(&self) -> u32 {
            Scheduler::max_sequence_tokens(&self.inner)
        }
        fn mode(&self) -> EngineMode {
            Scheduler::mode(&self.inner)
        }
        fn occupancy(&self) -> ignis_core::Occupancy {
            Scheduler::occupancy(&self.inner)
        }
    }

    /// A fact as the model thread sent it, in comparable form.
    fn describe_fact(fact: &TelemetryFact) -> String {
        match fact {
            TelemetryFact::Submitted(id, prompt_tokens, class, notes) => {
                format!("submitted {id} {prompt_tokens} {class:?} {notes:?}")
            }
            // A request's queue wait is wall time, which two runs never
            // share: the comparison keeps whether it was measured.
            TelemetryFact::Routed(SchedEvent::PrefillQueue { request, queue }) => {
                let wait = queue.wait_micros.map(|_| "measured");
                format!("routed PrefillQueue {request} wait {wait:?} overtook {} passed {}", queue.overtook, queue.passed)
            }
            TelemetryFact::Routed(event) => format!("routed {event:?}"),
            // The occupancy rides along, so the flag-off/flag-on comparison
            // is over the widened fact and not merely over its variant.
            TelemetryFact::Tick(occupancy) => format!("tick {occupancy:?}"),
            TelemetryFact::Cancelled(..)
            | TelemetryFact::Stopped(..)
            | TelemetryFact::SetStats(_)
            | TelemetryFact::SetMetrics(_)
            | TelemetryFact::SetCounterSource(_) => {
                unreachable!("only the async side sends these")
            }
        }
    }

    /// GitHub #216: the occupancy on a tick is read *after* the step, so the
    /// step that releases the last request's pages reports the release. No
    /// tick is sent while the scheduler is idle, so there is no later step to
    /// report it on — read before `advance()` instead and the last tick of a
    /// load would carry the pages it was still holding, for as long as the
    /// load stayed idle.
    ///
    /// Against a real `ConcreteScheduler`, with prompt reuse off so the pool
    /// genuinely empties: with it on a checkpoint legitimately keeps a tail
    /// page and zero would be the wrong assertion.
    #[tokio::test]
    async fn the_last_tick_of_a_load_carries_the_release_and_not_the_pages_it_freed() {
        let scheduler = ConcreteScheduler::with_config(
            SchedulerConfig {
                model: "test-model".into(),
                prompt_reuse: false,
                retained_slots: 0,
                ..SchedulerConfig::default()
            },
            Arc::new(MockCompute::new()),
        );
        let (command_tx, command_rx) = std_mpsc::channel();
        let (thread_tx, mut thread_rx) = unbounded_channel();
        let (consumer_tx, consumer_rx) = unbounded_channel();
        let counters = Arc::new(ArcSwap::from_pointee(IntervalCounters::default()));
        let (freed_tx, freed) = watch::channel(0);
        let driver = std::thread::spawn(move || {
            model_thread_loop(Box::new(scheduler), command_rx, thread_tx, freed_tx)
        });
        let lane_free = LaneFree::new(Arc::new(crate::telemetry::FixedClock::new(0)));
        let consumer = tokio::spawn(telemetry_task(
            Telemetry::new(Arc::new(crate::telemetry::FixedClock::new(0))),
            consumer_rx,
            Arc::clone(&counters),
            lane_free.clone(),
        ));
        let engine = Engine {
            model_id: "test-model".into(),
            max_model_len: 8192,
            max_in_flight: ignis_core::N_DECODE_LANES,
            prefill_chunk_solo: None,
            retained_prefix_slots: 0,
            kv_page_tokens: ignis_core::KV_PAGE_TOKENS,
            gdn_prefill_min_tokens: 1,
            prompt_keys_by_chunk: false,
            commands: Arc::new(command_tx),
            facts: consumer_tx.clone(),
            counters,
            artifact: ignis_core::ArtifactHash::UNKNOWN,
            freed,
            lane_free,
        };
        let recorder = tokio::spawn(async move {
            let mut ticks = Vec::new();
            while let Some(fact) = thread_rx.recv().await {
                if let TelemetryFact::Tick(occupancy) = &fact {
                    ticks.push(*occupancy);
                }
                let _ = consumer_tx.send(fact);
            }
            ticks
        });

        let (_id, mut rx) = engine
            .submit(input("test-model", vec![1, 2, 3], Some(4)), RequestClass::Interactive)
            .await
            .expect("submit");
        drain_to_done(&mut rx).await;
        drop(engine);
        driver.join().expect("the model thread exits cleanly");
        let ticks = recorder.await.expect("the recorder finishes");
        consumer.await.expect("the consumer drains");

        let last = *ticks.last().expect("the load ticked");
        assert!(
            ticks.iter().any(|t| t.kv_used_pages > 0),
            "the request held pages while it ran: {ticks:?}"
        );
        assert_eq!(last.kv_used_pages, 0, "the last tick reports the release: {ticks:?}");
        assert_eq!(last.kv_ram_used_bytes, 0, "{ticks:?}");
        assert!(last.kv_pool_pages > 0, "and still names the pool it is empty of");
    }

    /// Runs a fixed workload through a real model thread and telemetry
    /// consumer, with a recorder spliced into the facts channel between the
    /// two, and returns every fact the model thread sent — plus the
    /// exposition of `metrics` once the consumer has drained, if installed.
    async fn model_thread_facts(metrics: Option<Arc<Metrics>>) -> (Vec<String>, Option<String>) {
        model_thread_facts_with_scraper_delay(metrics, Duration::ZERO).await
    }

    /// [`model_thread_facts`] with the scraper thread held `scraper_delay`
    /// before its first render: the loaded-machine schedule where the
    /// workload would otherwise finish first (GitHub #233).
    async fn model_thread_facts_with_scraper_delay(
        metrics: Option<Arc<Metrics>>,
        scraper_delay: Duration,
    ) -> (Vec<String>, Option<String>) {
        let scheduler = ConcreteScheduler::with_config(
            SchedulerConfig {
                model: "test-model".into(),
                ..SchedulerConfig::default()
            },
            Arc::new(MockCompute::new()),
        );
        let (command_tx, command_rx) = std_mpsc::channel();
        let (thread_tx, mut thread_rx) = unbounded_channel();
        let (consumer_tx, consumer_rx) = unbounded_channel();
        let counters = Arc::new(ArcSwap::from_pointee(IntervalCounters::default()));
        let (freed_tx, freed) = watch::channel(0);
        let driver = std::thread::spawn(move || {
            model_thread_loop(Box::new(scheduler), command_rx, thread_tx, freed_tx)
        });
        let clock = Arc::new(crate::telemetry::FixedClock::new(0));
        let lane_free = LaneFree::new(clock.clone());
        let consumer = tokio::spawn(telemetry_task(
            Telemetry::new(clock),
            consumer_rx,
            Arc::clone(&counters),
            lane_free.clone(),
        ));
        let engine = Engine {
            model_id: "test-model".into(),
            max_model_len: 8192,
            max_in_flight: ignis_core::N_DECODE_LANES,
            prefill_chunk_solo: None,
            retained_prefix_slots: 0,
            kv_page_tokens: ignis_core::KV_PAGE_TOKENS,
            gdn_prefill_min_tokens: 1,
            prompt_keys_by_chunk: false,
            commands: Arc::new(command_tx),
            facts: consumer_tx.clone(),
            counters,
            artifact: ignis_core::ArtifactHash::UNKNOWN,
            freed,
            lane_free,
        };
        // With metrics on, a scraper renders the projection for as long as
        // the workload runs (GitHub #90): scraping must not change the facts
        // either.
        let scraping = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let scraped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let scraper = metrics.as_ref().map(|metrics| {
            engine.install_metrics(Arc::clone(metrics));
            let (metrics, scraping, scraped) =
                (Arc::clone(metrics), Arc::clone(&scraping), Arc::clone(&scraped));
            std::thread::spawn(move || {
                std::thread::sleep(scraper_delay);
                let mut scrapes = 0u64;
                while scraping.load(std::sync::atomic::Ordering::Relaxed) {
                    assert!(metrics.render().ends_with('\n'));
                    scrapes += 1;
                    scraped.store(true, std::sync::atomic::Ordering::Release);
                }
                scrapes
            })
        });
        // The first request goes in only once the scraper has rendered, so
        // the workload always runs alongside it: on a fast runner the whole
        // workload can otherwise finish before the thread is first scheduled
        // (the v0.4.0 release run's linux leg saw no scrape at all).
        if scraper.is_some() {
            while !scraped.load(std::sync::atomic::Ordering::Acquire) {
                tokio::task::yield_now().await;
            }
        }
        let recorder = tokio::spawn(async move {
            let mut seen = Vec::new();
            while let Some(fact) = thread_rx.recv().await {
                seen.push(describe_fact(&fact));
                let _ = consumer_tx.send(fact);
            }
            seen
        });

        for max_tokens in [4, 2, 6] {
            let (_id, mut rx) = engine
                .submit(
                    input("test-model", vec![1, 2, 3], Some(max_tokens)),
                    RequestClass::Interactive,
                )
                .await
                .expect("submit");
            drain_to_done(&mut rx).await;
        }
        assert!(engine
            .submit(input("no-such-model", vec![1], Some(1)), RequestClass::Interactive)
            .await
            .is_err());

        // Dropping the handle stops the model thread, which closes the
        // recorder's inbox, which closes the consumer's.
        drop(engine);
        driver.join().expect("the model thread exits cleanly");
        let seen = recorder.await.expect("the recorder finishes");
        consumer.await.expect("the consumer drains");
        scraping.store(false, std::sync::atomic::Ordering::Relaxed);
        if let Some(scraper) = scraper {
            assert!(scraper.join().expect("the scraper never panics") > 0);
        }
        (seen, metrics.map(|metrics| metrics.render()))
    }

    /// GitHub #233: the test's one timing dependence was the scraper thread
    /// being scheduled before the workload ended; when a loaded machine ran
    /// the workload first, `scrapes > 0` failed once in a workspace run. The
    /// workload now waits for the first render, so a scraper that starts late
    /// (reproduced here with a sleep, not stress) still renders alongside it.
    #[tokio::test]
    async fn a_scraper_that_starts_late_still_renders_alongside_the_workload() {
        let (facts, exposition) =
            model_thread_facts_with_scraper_delay(Some(Arc::new(Metrics::new())), Duration::from_millis(200)).await;
        assert!(facts.iter().any(|fact| fact.starts_with("routed Done")), "{facts:?}");
        assert!(exposition.is_some());
    }

    /// GitHub #89 / ADR 0017: enabling metrics changes nothing the model
    /// thread sends — same facts, same order — while the projection still
    /// observes that traffic.
    #[tokio::test]
    async fn metrics_leave_the_model_thread_fact_traffic_unchanged() {
        let (off, _) = model_thread_facts(None).await;
        let (on, exposition) = model_thread_facts(Some(Arc::new(Metrics::new()))).await;

        assert!(off.iter().any(|fact| fact.starts_with("routed Done")), "{off:?}");
        assert_eq!(off, on, "metrics on must not change the model thread's facts");

        let exposition = exposition.expect("metrics were installed");
        for line in [
            "ignis_requests_accepted_total 3",
            "ignis_requests_completed_total 3",
            "ignis_requests_cancelled_total 0",
            "ignis_generated_tokens_total 12",
            // GitHub #190: the retained-state facts reach the projection
            // through this consumer too — three first turns, each missing
            // both tiers the default load carries. GitHub #216, #222: each
            // under its own kind, a checkpoint miss from the checkpoint pool's
            // lookup and a prefix miss from the prefix walk beside it (a
            // three-token prompt publishes no head for the next to claim).
            "ignis_retained_state_misses_total{tier=\"device\",kind=\"checkpoint\"} 3",
            "ignis_retained_state_misses_total{tier=\"kv_ram\",kind=\"checkpoint\"} 3",
            "ignis_retained_state_misses_total{tier=\"device\",kind=\"prefix\"} 3",
            "ignis_retained_state_misses_total{tier=\"kv_ram\",kind=\"prefix\"} 3",
        ] {
            assert!(exposition.contains(&format!("\n{line}\n")), "no `{line}` in:\n{exposition}");
        }
    }

    /// Story 22 (GitHub #69): the model thread shuts down cleanly — no
    /// hung thread — once every `Engine` handle (and so every clone of the
    /// command sender) is dropped. A white-box test against
    /// `model_thread_loop` directly, since nothing on the public `Engine`
    /// surface can observe the thread itself exiting.
    #[test]
    fn the_model_thread_exits_once_every_command_sender_is_dropped() {
        let compute = Arc::new(MockCompute::new());
        let scheduler = ConcreteScheduler::with_config(
            SchedulerConfig {
                model: "test-model".into(),
                ..SchedulerConfig::default()
            },
            compute,
        );
        let (command_tx, command_rx) = std_mpsc::channel();
        let (facts_tx, _facts_rx) = unbounded_channel();
        let (done_tx, done_rx) = std_mpsc::channel();
        std::thread::spawn(move || {
            model_thread_loop(Box::new(scheduler), command_rx, facts_tx, watch::channel(0).0);
            // Reached only once `model_thread_loop` returns.
            let _ = done_tx.send(());
        });

        // Drop the only command sender — the model thread's next command
        // channel check must see it disconnected and return.
        drop(command_tx);

        done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("the model thread must exit once every command sender is dropped");
    }
}
