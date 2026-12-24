//! Prometheus metrics (GitHub #89, ADR 0017): the exposition
//! `ignis-server` serves by default (`--server-metrics false` turns it off) — at `GET /metrics` on its own
//! listener, and at `GET /ui/metrics` on the API listener for the Playground.
//!
//! [`Metrics`] is an aggregate projection of facts the model thread already
//! sends to the asynchronous telemetry consumer (`engine.rs`'s
//! `telemetry_task`). That consumer writes it from those facts; a value no
//! fact carries is written, off the model thread, by whatever already holds
//! it (an HTTP handler, the Responses socket queue, an image or speech job,
//! the loop guard's task), and each `record_*` and `set_*` below says who
//! calls it. The HTTP task that serves a scrape only reads it, and all text
//! encoding happens there, at scrape time. Nothing in the scheduler, the
//! model thread, the runtime or the kernel leaf knows it exists, and with
//! `--server-metrics false` it is never built.
//!
//! ADR 0017 holds the rules common to every family: no work on the inference
//! path, only authoritative values under bounded labels, when a family
//! appears. What one family counts, its labels and its finer rules are here,
//! in its help text and in the doc comments of what records and renders it;
//! the guide's metrics page is generated from them (`user_docs.rs`).
//!
//! Fixed atomics rather than a lock: a scrape can never make the consumer
//! wait, and the consumer can never make a scrape wait. A scrape therefore
//! reads each series on its own, not one consistent cut across all of them —
//! which Prometheus does not assume either.
//!
//! **The memory series** (ADR 0030) are gauges in bytes, pages or slots,
//! never a percentage: a ratio hides which of its two terms moved, and both
//! terms are series here. They have three sources, none of which adds serving
//! work, and nothing polls the leaf or the driver while serving:
//!
//! - **Load-time constants** ([`LoadReservations`]), computed once by the
//!   load that builds the plan: the plan's lines as
//!   `ignis_vram_reserved_bytes{line}` in the plan's own spellings, then
//!   Flash-Next's two and the image model's `condition_budget`; the budget;
//!   the KV pool's pages and page bytes; the capacities of the KV-RAM arena,
//!   of KV-disk and of the retained slots, with the host slots and their
//!   block. The KV pool is no line, so the budget less every line is the pool
//!   plus its page rounding. The slots' capacity is the scheduler's effective
//!   count, not the flags': with prompt reuse off and no slot named it hands
//!   out none, and the flags' value would bound `in_use` by a capacity
//!   nothing can fill. A load that refuses to start exports nothing.
//! - **Projections of facts the model thread sends anyway**, metrics on or
//!   off: `ignis_retained_slots{state="in_use"}` and
//!   `ignis_retained_slot_skips_total{reason}`, in the log's own spellings.
//!   The skip counter is the series that says a load has run out of room to
//!   leave reuse behind. It already tells the two kinds of retained state
//!   apart, a publish that found no slot being a prefix and a capture that
//!   found no slot or no page a checkpoint, which is one reason the
//!   retained-state families name the `kind` that moved beside its `tier`.
//!   `tier="device"` is the slot tier, whichever kind of slot, device or
//!   host, holds the image: the label is not split by slot kind.
//! - **The occupancy the tick carries** ([`ignis_core::Occupancy`]): the KV
//!   pool's pages and the bytes of the KV-RAM arena and of KV-disk in use.
//!   The model thread sends the tick after every step, with the same payload
//!   whether metrics are on or off. Each figure counts everything its pool
//!   holds, not one kind of claimant: the pool's charge is one counter for
//!   the whole load and the host tier's one budget, a retained checkpoint's
//!   tail page is as much a KV page as a running request's, and a second
//!   count of the same memory could disagree with the first. So
//!   `ignis_kv_pool_used_pages` falls to zero after the last request only
//!   when nothing was retained: with reuse on it settles at what the
//!   retained images hold, which `ignis_retained_slots{state="in_use"}`
//!   names.
//!
//! The series carry no `lane` label (ADR 0017 forbids sequence and lane
//! ids), no KV pages per request class (legal cardinality, but new accounting
//! on the admission path, not a free read) and no count of prefix or
//! checkpoint entries (on the device every retained image holds a slot, so
//! the slots in use are that count). The image model's load reports its plan
//! in the same families ([`LoadReservations::image`]): its condition budget
//! is set aside, not allocated, so `ignis_condition_budget_used_bytes` reads
//! what its jobs hold against the `condition_budget` line, and at a full
//! budget reads below the line by the encode's transient K and V, which the
//! line includes and the prefixes' bytes do not.

use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use axum::Router;
use axum::http::header;
use axum::routing::get;
use ignis_core::checkpoint::{RetainedKind, RetainedStateOperation, ReuseSource};
use ignis_core::scheduler::{DiskOp, DiskSource};
use ignis_core::flash_next_counters::{FlashNextCounterSource, FlashNextCounters, PrefillGraphCounters};
use ignis_core::structured::StructuredKind;
use ignis_core::ngram_table::NgramCounters;
use ignis_core::residency::{ClassSet, KClass, LendingCounters, Phase, ResidencyCounters};
use ignis_core::{RetainedSkip, SubmitError};
use crate::toolcall::{CallVerdict, CallViolation};

/// What one load reserved, and the shapes the reservations bound (GitHub
/// #216, ADR 0030). Computed once, during the load that
/// already builds the plan, and never read again — so exporting it adds no
/// serving work of any kind.
///
/// A load that has no plan (the placeholder path, which loads no model) has
/// no reservations either, and every series below stays at its zero.
#[derive(Debug, Clone)]
pub struct LoadReservations {
    /// The plan's lines, as the plan itself holds them — so the exposition
    /// names them with the plan's own spellings rather than a second set
    /// kept in step by hand.
    pub lines: ignis_core::VramLines,
    /// The budget the plan was laid out inside, derived or explicit.
    pub budget_bytes: u64,
    /// The KV pool's page count, as the leaf verified it at load.
    pub kv_pool_pages: u32,
    /// One KV page's bytes.
    pub kv_page_bytes: u64,
    /// A Flash-Next load's two lines beyond [`ignis_core::VramLines`] (GitHub
    /// #306): the expert residency's fixed bytes (its tables, and its staging
    /// ring on an offloaded load: a resident one stages nothing), and the
    /// VRAM expert cache that takes what the plan leaves. 0 on a 27B load.
    pub residency_bytes: u64,
    pub expert_cache_bytes: u64,
    /// The image model's condition budget (GitHub #324, spec image-model/05):
    /// the bytes its plan sets aside for the condition prefixes its jobs
    /// encode, beside its weights (`lines.weights`) and its arena
    /// (`lines.workspace`). 0 on a text load.
    pub condition_budget_bytes: u64,
    /// `--reuse-kv-host-pool-bytes`, pinned whole at start.
    pub kv_ram_arena_bytes: u64,
    /// The retained slots this load hands out — the effective count, which
    /// is 0 with prompt reuse off and neither `--reuse-retained-device` nor
    /// `--reuse-retained-host` named.
    pub retained_slots: u32,
    /// Of those, the host ones (GitHub #281), and their pinned block: host
    /// memory, beside the plan's lines rather than one of them.
    pub retained_host_slots: u32,
    pub retained_host_bytes: u64,
    /// The KV-disk tier's effective budget (spec vram-budget/03), or `None`
    /// on a load without the tier -- which then never renders a disk series,
    /// as a 27B load never renders the expert residency's.
    pub kv_disk_bytes: Option<u64>,
    /// Where a Flash-Next load's counters are read (GitHub #301, #302);
    /// `None` on a 27B load. Not a reservation: it rides here to reach the
    /// telemetry consumer, which reads it at every tick
    /// ([`crate::Server::with_load_reservations`]).
    pub flash_next: Option<Arc<FlashNextCounterSource>>,
    /// The draft positions this load's verify rounds report (GitHub #685,
    /// [`ignis_core::speculation::draft_positions`]), 0 on a load with no
    /// speculation. Not a reservation either: it sizes the per-position
    /// speculative families, which print the most positions any load of
    /// the process reported.
    pub draft_positions: u32,
    /// The drafter this load runs (GitHub #815), `None` on a load with no
    /// speculation: `ignis_speculative_drafter_info` names it.
    pub drafter: Option<ignis_core::SpeculativeBackend>,
    /// GitHub #870: the content hash of the drafter's file where the drafter
    /// is a file of its own (DFlash2 on Flash-Next's program), `None` where
    /// it is not: `ignis_speculative_drafter_info` names it in `file`.
    pub drafter_file: Option<ignis_core::ArtifactHash>,
    /// GitHub #886: the speed options on this load, the switch and each
    /// option its model takes: `ignis_speed_options_switch` and
    /// `ignis_speed_option_info` say them. Of no model on a load that does
    /// not say them, which then exports neither.
    pub speed_options: crate::config::speed_options::SpeedOptions,
}

impl LoadReservations {
    /// What no load reserved: every series at its zero, and no disk tier.
    /// What the gauges read while the idle clock has unloaded the model
    /// (spec model-switch/02, [`Metrics::set_unloaded`]).
    pub(crate) fn none() -> Self {
        Self {
            lines: ignis_core::VramLines::default(),
            budget_bytes: 0,
            kv_pool_pages: 0,
            kv_page_bytes: 0,
            residency_bytes: 0,
            expert_cache_bytes: 0,
            condition_budget_bytes: 0,
            kv_ram_arena_bytes: 0,
            retained_slots: 0,
            retained_host_slots: 0,
            retained_host_bytes: 0,
            kv_disk_bytes: None,
            flash_next: None,
            draft_positions: 0,
            drafter: None,
            drafter_file: None,
            speed_options: crate::config::speed_options::SpeedOptions::default(),
        }
    }

    /// What the image model's load reserved (GitHub #324): its plan's three
    /// lines in the text models' family -- the weights as `weights`, the one
    /// arena its calls share as `workspace`, and the condition budget --
    /// inside the plan's budget. It has no KV pool, and no `cuda_context` or
    /// `residual` line: its plan reads the free memory with its context
    /// already held and charges neither (ADR 0092).
    pub fn image(plan: &ignis_core::image_leaf::ImagePlan) -> Self {
        Self {
            lines: ignis_core::VramLines {
                weights: plan.weights_bytes,
                workspace: plan.arena_bytes,
                ..Default::default()
            },
            budget_bytes: plan.budget_bytes,
            condition_budget_bytes: plan.condition_budget_bytes,
            ..Self::none()
        }
    }
}

/// The exposition's content type: Prometheus text format 0.0.4.
pub const CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

/// `ignis_request_ttft_seconds`' bucket boundaries (ADR 0017), in
/// milliseconds — the telemetry clock's unit.
const TTFT_BOUNDS_MS: [u64; 12] =
    [50, 100, 250, 500, 1_000, 2_500, 5_000, 10_000, 30_000, 60_000, 120_000, 300_000];

/// `ignis_request_duration_seconds`' bucket boundaries (ADR 0017), in
/// milliseconds.
const DURATION_BOUNDS_MS: [u64; 12] =
    [100, 250, 500, 1_000, 2_500, 5_000, 10_000, 30_000, 60_000, 120_000, 300_000, 600_000];

/// Why a submission was rejected: `ignis_requests_rejected_total`'s fixed
/// `reason` set (ADR 0017).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rejection {
    /// The engine could not admit it right now.
    Full,
    /// It named a model the engine does not load.
    UnknownModel,
    /// It can never fit, however empty the engine is.
    Oversized,
}

impl Rejection {
    /// The reason a submit error counts under. A request longer than the
    /// per-sequence context (GitHub #166) is a
    /// request that can never fit, like one larger than the KV pool, so the
    /// reason set stays these three.
    pub fn of(err: &SubmitError) -> Self {
        match err {
            SubmitError::Full => Self::Full,
            SubmitError::UnknownModel(_) => Self::UnknownModel,
            SubmitError::Oversized | SubmitError::ContextExceeded { .. } => Self::Oversized,
        }
    }

    const ALL: [Rejection; 3] = [Self::Full, Self::UnknownModel, Self::Oversized];

    fn label(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::UnknownModel => "unknown_model",
            Self::Oversized => "oversized",
        }
    }
}

/// How an image job ended: `ignis_image_jobs_total`'s fixed `outcome` label
/// (GitHub #324, ADR 0017; `timed_out` since ADR
/// 0058).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageOutcome {
    /// Every image was made.
    Completed,
    /// Its request went away, while it waited or between two calls.
    Cancelled,
    /// The model was stopped (a switch, an unload) before or while it ran.
    Stopped,
    /// The runner refused the request's condition or size.
    Refused,
    /// The runner failed a call, or panicked.
    Failed,
    /// Its deadline passed, between two calls (ADR 0058): one more outcome
    /// of this family, recorded by the job like the other five, and no
    /// family of its own.
    TimedOut,
}

impl ImageOutcome {
    const ALL: [ImageOutcome; 6] = [Self::Completed, Self::Cancelled, Self::Stopped, Self::Refused, Self::Failed, Self::TimedOut];

    /// As the series and the log line spell it.
    pub fn label(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Cancelled => "cancelled",
            Self::Stopped => "stopped",
            Self::Refused => "refused",
            Self::Failed => "failed",
            Self::TimedOut => "timed_out",
        }
    }
}

/// The phases of an image job `ignis_image_job_phase_seconds_total` splits
/// its time by.
const IMAGE_PHASES: [&str; 4] = ["queued", "encoding", "denoising", "decoding"];

/// What a finished image job tells the projection.
#[derive(Debug, Clone, Copy)]
pub struct ImageJobEnd {
    pub outcome: ImageOutcome,
    /// Images made before it ended.
    pub images: u32,
    /// Waiting for its turn, then encoding, denoising and decoding, in
    /// [`IMAGE_PHASES`]' order.
    pub phases: [std::time::Duration; 4],
    /// From its turn to its last image, the PNG encodes and the sends
    /// included: what the duration histogram observes.
    pub ran: std::time::Duration,
}

/// How a transcription ended: `ignis_speech_transcriptions_total`'s fixed
/// `outcome` label (spec speech/02, ADR 0017).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeechOutcome {
    /// The transcript was made and sent.
    Completed,
    /// Its request went away while it waited or ran.
    Cancelled,
    /// The executor failed a call, or its model would not load.
    Failed,
    /// Its deadline passed (ADR 0058).
    TimedOut,
}

impl SpeechOutcome {
    const ALL: [SpeechOutcome; 4] = [Self::Completed, Self::Cancelled, Self::Failed, Self::TimedOut];

    /// As the series and the log line spell it.
    pub fn label(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Cancelled => "cancelled",
            Self::Failed => "failed",
            Self::TimedOut => "timed_out",
        }
    }
}

/// Where a transcription ran: `ignis_speech_transcriptions_total`'s fixed
/// `executor` label.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeechExecutorLabel {
    Cpu,
    GpuLoan,
}

impl SpeechExecutorLabel {
    const ALL: [SpeechExecutorLabel; 2] = [Self::Cpu, Self::GpuLoan];

    /// As the series and the log line spell it.
    pub fn label(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::GpuLoan => "gpu_loan",
        }
    }

    /// The label of an executor's `name()`; anything but the loan is the CPU.
    pub fn of(name: &str) -> Self {
        if name == "gpu_loan" { Self::GpuLoan } else { Self::Cpu }
    }
}

/// What a finished transcription tells the projection.
#[derive(Debug, Clone, Copy)]
pub struct SpeechEnd {
    pub executor: SpeechExecutorLabel,
    pub outcome: SpeechOutcome,
    /// The clip's length, in seconds of audio.
    pub audio_seconds: f64,
    /// From its commit (for a batch request, its last byte received) to its
    /// transcript.
    pub wait: std::time::Duration,
}

/// Which of the two counting routes a call reached:
/// `ignis_tokenize_requests_total`'s fixed `route` label (GitHub #285).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizeRoute {
    /// `POST /v1/tokenize`.
    Tokenize,
    /// `POST /v1/detokenize`.
    Detokenize,
}

impl TokenizeRoute {
    const ALL: [TokenizeRoute; 2] = [Self::Tokenize, Self::Detokenize];

    fn label(self) -> &'static str {
        match self {
            Self::Tokenize => "tokenize",
            Self::Detokenize => "detokenize",
        }
    }
}

/// What the loop guard did about a loop it saw (ADR 0052):
/// `ignis_loop_guard_loops_total`'s fixed `outcome` label (GitHub #330).
/// One per `ignis.loop_guard.*` log line, named after it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopOutcome {
    /// Taken back and nudged: `rewound` with `closed=false`.
    Rewound,
    /// Taken back and closed, its nudges spent: `rewound` with `closed=true`.
    Closed,
    /// Only logged: `log` mode, or a request with images (`detected`).
    Detected,
    /// Held: a rewind would keep too little reasoning (`too_little_kept`).
    TooLittleKept,
    /// Not taken back: `max_tokens` leaves no continuation room (`no_room`).
    NoRoom,
    /// Not taken back: the nudge cannot be encoded (`no_tokenizer`).
    NoTokenizer,
    /// Cancelled, and its continuation refused (`submit_refused`).
    SubmitRefused,
}

impl LoopOutcome {
    const ALL: [LoopOutcome; 7] =
        [Self::Rewound, Self::Closed, Self::Detected, Self::TooLittleKept, Self::NoRoom, Self::NoTokenizer, Self::SubmitRefused];

    fn label(self) -> &'static str {
        match self {
            Self::Rewound => "rewound",
            Self::Closed => "closed",
            Self::Detected => "detected",
            Self::TooLittleKept => "too_little_kept",
            Self::NoRoom => "no_room",
            Self::NoTokenizer => "no_tokenizer",
            Self::SubmitRefused => "submit_refused",
        }
    }
}

/// `ignis_loop_guard_min_ratio`'s bucket boundaries (GitHub #330), in
/// millionths: a request's lowest loop score. Where the signal is: the
/// guard's threshold (0.265 by default) and the measured margin around it,
/// harmful loops at most 0.257 and agentic reasoning at least 0.274
/// (`docs/findings/2026-10-16-a-loop-persists.md`); plain prose scores
/// 0.45-0.49.
const LOOP_GUARD_MIN_RATIO_BOUNDS: [u64; 10] =
    [100_000, 150_000, 200_000, 250_000, 300_000, 350_000, 400_000, 450_000, 500_000, 1_000_000];

/// Which typed primitive a question asked for: `ignis_decisions_total`'s
/// fixed `type` label (GitHub #241, ADR 0034).
///
/// Its own enum rather than `decide::QuestionKind` so the projection keeps
/// owning its label sets — the same separation `Rejection` keeps from
/// `SubmitError`. The wire vocabulary is Jev's and may grow a primitive
/// without the contract growing a label value in the same release.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Primitive {
    Noul,
    Choice,
    Score,
    Scalar,
    Number,
    Point,
    Box,
    Locate,
}

impl Primitive {
    /// Every primitive, in the order their series are rendered.
    pub const ALL: [Primitive; 8] = [
        Self::Noul,
        Self::Choice,
        Self::Score,
        Self::Scalar,
        Self::Number,
        Self::Point,
        Self::Box,
        Self::Locate,
    ];

    /// Whether this primitive's answer has an **answer mass** to observe
    /// (GitHub #242).
    ///
    /// The three readouts do: their answer is a restricted softmax over
    /// declared option tokens, and the mass is how much of the real
    /// distribution those options held — the one silent failure the family
    /// exists to show. The four **constrained decodes** do not: their answer is a run
    /// of sampled tokens, each drawn from a permitted set, and there is no
    /// single position whose distribution the answer stands on. A number
    /// reported as mass 1 would be a lie, and one reported as 0 would put a
    /// false alarm in the bucket a real one lands in.
    pub(crate) fn has_answer_mass(self) -> bool {
        matches!(self, Self::Noul | Self::Choice | Self::Score)
    }

    /// The label value this primitive is exported under — and the word the
    /// request log calls it by, so the two are the same string by
    /// construction rather than by coincidence.
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Noul => "noul",
            Self::Choice => "choice",
            Self::Score => "score",
            Self::Scalar => "scalar",
            Self::Number => "number",
            Self::Point => "point",
            Self::Box => "box",
            Self::Locate => "locate",
        }
    }
}

use ignis_core::locate::{Compression, Kind, Method};

/// Whether a served `locate` found its answer (GitHub #278):
/// `ignis_locates_total`'s `found` label.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocateFound {
    /// `found` at or above its threshold: the answer names a segment.
    True,
    /// `found` below its threshold: "not found".
    False,
    /// A route with no measured `found` rule, which names a segment always.
    Unmeasured,
}

impl LocateFound {
    fn label(self) -> &'static str {
        match self {
            Self::True => "true",
            Self::False => "false",
            Self::Unmeasured => "unmeasured",
        }
    }
}

/// Every `ignis_locates_total` series that can move (GitHub #278, spec 22):
/// the routes the endpoint serves — a fold of prose and a fold under the
/// vote are refused — each with the `found` values it can report on some
/// calibrated file: Qwen4-35B-A3B's logs read whole report one where the
/// 27B's do not, and every file's records read whole report one.
const LOCATE_SERIES: [(Kind, Method, Compression, LocateFound); 13] = {
    use Compression::{None as Whole, TemplateFold as Fold};
    use Kind::{Log, Prose, Records};
    use LocateFound::{False, True, Unmeasured};
    use Method::{Shortlist, Vote};
    [
        (Log, Shortlist, Fold, True),
        (Log, Shortlist, Fold, False),
        (Log, Shortlist, Whole, True),
        (Log, Shortlist, Whole, False),
        (Log, Shortlist, Whole, Unmeasured),
        (Prose, Shortlist, Whole, True),
        (Prose, Shortlist, Whole, False),
        (Records, Shortlist, Whole, True),
        (Records, Shortlist, Whole, False),
        (Records, Shortlist, Fold, Unmeasured),
        (Log, Vote, Whole, Unmeasured),
        (Prose, Vote, Whole, Unmeasured),
        (Records, Vote, Whole, Unmeasured),
    ]
};

/// A **follower step** of a decision (GitHub #1025): a request it asks after
/// an earlier one of its own, over the prompt that one kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FollowerStep {
    /// A `locate`'s heads reading, over the prefix its content-free baseline
    /// kept.
    Reading,
    /// What a shortlist reads its `found` from once its last labelled
    /// `choice` has picked, over that `choice`'s candidates.
    Found,
    /// A reasoned question's read, over the prompt its reasoning was written
    /// after.
    Reasoned,
}

impl FollowerStep {
    fn label(self) -> &'static str {
        match self {
            Self::Reading => "reading",
            Self::Found => "found",
            Self::Reasoned => "reasoned",
        }
    }
}

/// What a [`FollowerStep`] found of the prompt kept for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FollowerPrefix {
    /// It claimed it, and read only what follows.
    Claimed,
    /// It was gone, or never found room, in whole or in part: the step read
    /// its whole prompt, or more of it than what follows.
    Lost,
    /// Nothing is ever kept for it: a load with no retained prefix, or a
    /// prompt under one KV page.
    Unkept,
}

impl FollowerPrefix {
    /// What a step that claimed `reused` tokens found of a prompt kept to
    /// `kept`, 0 where none is ever kept for it: the one rule for a lost
    /// prefix, whether the step is then refused or only counted.
    pub fn of(kept: u32, reused: u32) -> Self {
        match kept {
            0 => Self::Unkept,
            kept if reused < kept => Self::Lost,
            _ => Self::Claimed,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Claimed => "claimed",
            Self::Lost => "lost",
            Self::Unkept => "unkept",
        }
    }
}

/// Every `ignis_decide_follower_steps_total` series.
const FOLLOWER_SERIES: [(FollowerStep, FollowerPrefix); 9] = {
    use FollowerPrefix::{Claimed, Lost, Unkept};
    use FollowerStep::{Found, Reading, Reasoned};
    [
        (Reading, Claimed),
        (Reading, Lost),
        (Reading, Unkept),
        (Found, Claimed),
        (Found, Lost),
        (Found, Unkept),
        (Reasoned, Claimed),
        (Reasoned, Lost),
        (Reasoned, Unkept),
    ]
};

/// `ignis_decision_answer_mass`' bucket boundaries (ADR 0017, GitHub
/// #241), in millionths.
///
/// Not a latency scale reused for a ratio. The measured baseline is a median
/// of 0.996 and above from 8 to 256 options
/// (`docs/findings/2026-09-19-typed-option-logit-readout.md`), so every
/// healthy observation would land in one bucket under any evenly spaced
/// scale and the panel would show a flat line whatever happened. The
/// resolution is where the signal is — between 0.99 and 1 — and the two
/// coarse buckets below exist to make a collapse unmissable rather than to
/// resolve it.
const ANSWER_MASS_BOUNDS: [u64; 10] =
    [500_000, 900_000, 950_000, 980_000, 990_000, 995_000, 998_000, 999_000, 999_500, 1_000_000];

/// A fixed-bucket histogram over observations in `[0, 1]`, counted in
/// millionths.
///
/// Millionths rather than `f64` for the same reason the latency histograms
/// count milliseconds: a sum of integers is exact and a sum of floats is
/// whatever the order of arrival made it, and two scrapes of the same
/// observations must agree.
#[derive(Debug)]
struct Ratio {
    bounds: &'static [u64; 10],
    /// Observations per bucket, not cumulative; the last is `+Inf`'s own.
    buckets: [AtomicU64; 11],
    sum_millionths: AtomicU64,
}

impl Ratio {
    fn new(bounds: &'static [u64; 10]) -> Self {
        Self { bounds, buckets: Default::default(), sum_millionths: AtomicU64::new(0) }
    }

    /// Observe `value`, a probability.
    ///
    /// Anything that is **not** a probability — negative, above one, or not
    /// a number — is counted in `+Inf` and nowhere else. It is not clamped:
    /// the last bound is `1`, so `le="1"` equalling `_count` is the
    /// exposition's own statement that every reading was in range, and
    /// clamping would make that statement true by construction and
    /// therefore worth nothing. `_count - le="1"` is the number of
    /// readings that were not probabilities.
    ///
    /// It is not dropped either, because a readout producing a NaN is a
    /// failure of exactly the kind this histogram exists to show, and a
    /// clamp to zero would file it under "the options collapsed" — a
    /// different diagnosis with a different cause.
    ///
    /// `_sum` takes the value when it is one a sum can hold, so a mass of
    /// 1.5 inflates the mean the way it should; a NaN or a negative
    /// contributes nothing to it, and the bucket count is where they are
    /// visible.
    fn observe(&self, value: f64) {
        let millionths = match value.is_finite() && value >= 0.0 {
            true => (value * 1e6).round() as u64,
            false => 0,
        };
        let in_range = value.is_finite() && (0.0..=1.0).contains(&value);
        let bucket = match in_range {
            true => self
                .bounds
                .iter()
                .position(|&bound| millionths <= bound)
                .unwrap_or(self.bounds.len()),
            false => self.bounds.len(),
        };
        self.buckets[bucket].fetch_add(1, Ordering::Relaxed);
        self.sum_millionths.fetch_add(millionths, Ordering::Relaxed);
    }

    fn render(&self, out: &mut String, name: &str, help: &str) {
        render_buckets(out, name, help, self.bounds, &self.buckets, &self.sum_millionths, MILLIONTHS);
    }
}

/// The scale an observation is counted in: thousandths of a second for the
/// latency histograms, millionths for a ratio.
const THOUSANDTHS: u64 = 1_000;
const MILLIONTHS: u64 = 1_000_000;

/// Cumulative `_bucket` lines, then `_sum` and `_count`, for a histogram
/// whose observations are integers of `1 / scale`.
///
/// One function for both shapes because the exposition format is the
/// format whatever the unit is — the two histogram types differ in their
/// bucket count, their scale and what they accept, and not in a single
/// character of what they print. The count is the `+Inf` bucket as read
/// here, so `_count` and the last bucket always agree.
fn render_buckets(
    out: &mut String,
    name: &str,
    help: &str,
    bounds: &[u64],
    buckets: &[AtomicU64],
    sum: &AtomicU64,
    scale: u64,
) {
    declare(out, name, "histogram", help);
    let mut cumulative = 0;
    for (bucket, count) in buckets.iter().enumerate() {
        cumulative += count.load(Ordering::Relaxed);
        let le = match bounds.get(bucket) {
            Some(&bound) => decimal(bound, scale),
            None => "+Inf".to_owned(),
        };
        let _ = writeln!(out, "{name}_bucket{{le=\"{le}\"}} {cumulative}");
    }
    let _ = writeln!(out, "{name}_sum {}", decimal(sum.load(Ordering::Relaxed), scale));
    let _ = writeln!(out, "{name}_count {cumulative}");
}

/// `value` units of `1 / scale`, as a decimal without trailing zeros.
fn decimal(value: u64, scale: u64) -> String {
    let (whole, frac) = (value / scale, value % scale);
    if frac == 0 {
        return whole.to_string();
    }
    let digits = scale.ilog10() as usize;
    let frac = format!("{frac:0digits$}");
    format!("{whole}.{}", frac.trim_end_matches('0'))
}

/// `ignis_structured_repair_seconds`' bucket boundaries (ADRs 0017 and 0089,
/// #593), in microseconds: a repair samples one position again from the
/// round's own scores, tens of microseconds to a few milliseconds, which the
/// latency scales above (from 50 ms) would put in one bucket.
const REPAIR_BOUNDS_US: [u64; 10] = [50, 100, 250, 500, 1_000, 2_500, 5_000, 10_000, 50_000, 250_000];

/// A fixed-bucket histogram over microsecond observations.
#[derive(Debug)]
struct MicrosHistogram {
    bounds: &'static [u64; 10],
    /// Observations per bucket, not cumulative; the last is `+Inf`'s own.
    buckets: [AtomicU64; 11],
    sum_us: AtomicU64,
}

impl MicrosHistogram {
    fn new(bounds: &'static [u64; 10]) -> Self {
        Self { bounds, buckets: Default::default(), sum_us: AtomicU64::new(0) }
    }

    fn observe(&self, us: u64) {
        let bucket = self.bounds.iter().position(|&bound| us <= bound).unwrap_or(self.bounds.len());
        self.buckets[bucket].fetch_add(1, Ordering::Relaxed);
        self.sum_us.fetch_add(us, Ordering::Relaxed);
    }

    fn render(&self, out: &mut String, name: &str, help: &str) {
        render_buckets(out, name, help, self.bounds, &self.buckets, &self.sum_us, MILLIONTHS);
    }
}

/// The two types `response_format` can ask for, and the tool calls a
/// request with a held tool holds (#611), in the order of the `type`
/// label's series (#593).
const STRUCTURED_KINDS: [StructuredKind; 3] = [StructuredKind::JsonObject, StructuredKind::JsonSchema, StructuredKind::Tool];

/// `ignis_tool_calls_total`'s `outcome` label (GitHub #608), in the order of
/// its series: [`CallVerdict`]'s three.
const TOOL_CALL_OUTCOMES: [&str; 3] = ["valid", "invalid", "dropped"];

/// A fixed-bucket histogram over millisecond observations.
#[derive(Debug)]
struct Histogram {
    bounds_ms: &'static [u64; 12],
    /// Observations per bucket, not cumulative; the last is `+Inf`'s own.
    buckets: [AtomicU64; 13],
    sum_ms: AtomicU64,
}

impl Histogram {
    fn new(bounds_ms: &'static [u64; 12]) -> Self {
        Self { bounds_ms, buckets: Default::default(), sum_ms: AtomicU64::new(0) }
    }

    fn observe(&self, ms: u64) {
        let bucket = self.bounds_ms.iter().position(|&bound| ms <= bound).unwrap_or(self.bounds_ms.len());
        self.buckets[bucket].fetch_add(1, Ordering::Relaxed);
        self.sum_ms.fetch_add(ms, Ordering::Relaxed);
    }

    fn render(&self, out: &mut String, name: &str, help: &str) {
        render_buckets(out, name, help, self.bounds_ms, &self.buckets, &self.sum_ms, THOUSANDTHS);
    }
}

/// The aggregate the telemetry consumer maintains while metrics are on —
/// except the rejections, which the HTTP handler records after the submit
/// call returns its error (ADR 0017).
#[derive(Debug)]
pub struct Metrics {
    waiting: AtomicU64,
    running: AtomicU64,
    accepted: AtomicU64,
    completed: AtomicU64,
    cancelled: AtomicU64,
    rejected: [AtomicU64; 3],
    generated_tokens: AtomicU64,
    decoded_tokens: AtomicU64,
    kv_evictions: AtomicU64,
    kv_ram_evictions: AtomicU64,
    prefix_reused_tokens: AtomicU64,
    /// Per [`ReuseSource::index`], for each of the families below (#190).
    retained_reused_tokens: RetainedFamily,
    retained_state_hits: RetainedFamily,
    retained_state_misses: RetainedFamily,
    retained_state_spills: RetainedFamily,
    retained_state_discards: RetainedFamily,
    retained_state_restores: RetainedFamily,
    /// Per [`RetainedSkip::index`] (GitHub #216).
    retained_slot_skips: [AtomicU64; RetainedSkip::ALL.len()],
    /// The retained slots held right now, and the count this load hands out.
    retained_slots_in_use: AtomicU64,
    retained_slots_capacity: AtomicU64,
    /// Of the retained slots, the host ones and their pinned block (GitHub
    /// #281): written once at load.
    retained_host_slots: AtomicU64,
    retained_host_bytes: AtomicU64,
    /// The load's reservations (GitHub #216): the plan's lines in
    /// `VramLines::entries()` order, then the shapes they bound. Written once
    /// at load, and zero on a load that built no plan.
    vram_reserved: [AtomicU64; VRAM_LINE_COUNT],
    /// Flash-Next's `residency` and `expert_cache` lines (GitHub #306), in
    /// [`FLASH_NEXT_VRAM_LINES`] order: exported beside the plan's own.
    flash_next_vram_reserved: [AtomicU64; 2],
    /// The image model's `condition_budget` line, and the bytes of the
    /// condition prefixes its jobs hold now (GitHub #324).
    condition_budget_bytes: AtomicU64,
    condition_budget_used_bytes: AtomicU64,
    vram_budget_bytes: AtomicU64,
    kv_pool_pages: AtomicU64,
    kv_page_bytes: AtomicU64,
    kv_ram_arena_capacity_bytes: AtomicU64,
    /// What the scheduler has occupied, republished on every tick.
    kv_pool_used_pages: AtomicU64,
    kv_ram_arena_used_bytes: AtomicU64,
    /// KV-disk (spec vram-budget/03): 1 while the load has the tier, its
    /// budget and what it holds, its live spills per [`DiskSource`] and its
    /// failures per [`DiskOp`] (in their declaration order).
    kv_disk_loaded: AtomicU64,
    kv_disk_capacity_bytes: AtomicU64,
    kv_disk_used_bytes: AtomicU64,
    kv_disk_spills: [AtomicU64; 2],
    kv_disk_failures: [AtomicU64; 2],
    ttft: Histogram,
    duration: Histogram,
    /// Per [`Primitive::ALL`] (GitHub #241). Absent from the exposition
    /// until one of them moves — see [`Metrics::render`].
    decisions: [AtomicU64; Primitive::ALL.len()],
    answer_mass: Ratio,
    /// Requests whose reasoning block the thinking budget closed (spec
    /// server/08). Absent from the exposition until the first one, like the
    /// decision family.
    thinking_forced_closes: AtomicU64,
    /// Structured output (#593), per [`STRUCTURED_KINDS`]: the completed
    /// requests held to a grammar, the sampled tokens it rejected and the
    /// repairs that answered them. Absent until the first such request ends,
    /// then whole, with the repair-time histogram.
    structured_requests: [AtomicU64; STRUCTURED_KINDS.len()],
    structured_misses: [AtomicU64; STRUCTURED_KINDS.len()],
    structured_repairs: [AtomicU64; STRUCTURED_KINDS.len()],
    structured_repair_time: MicrosHistogram,
    /// Tool calls (GitHub #608, ADR 0094): every call block a response's
    /// parser closed, per [`TOOL_CALL_OUTCOMES`]; the invalid ones per
    /// [`CallViolation::ALL`], once under each kind they have; and the strict
    /// tools whose parameters lie outside OpenAI's strict subset. Absent until
    /// one of them moves, then whole. With them (GitHub #610), the string
    /// values of calls to tools not held from which the first-occurrence
    /// cuts dropped text after a tag that the confirmed close would keep;
    /// and (GitHub #641) the calls holding a parameter that an object the
    /// operator's switch at `held` would close does not declare.
    tool_calls: [AtomicU64; TOOL_CALL_OUTCOMES.len()],
    tool_call_violations: [AtomicU64; CallViolation::ALL.len()],
    tool_strict_outside_subset: AtomicU64,
    tool_call_values_split: AtomicU64,
    tool_call_undeclared_parameters: AtomicU64,
    /// The loop guard (GitHub #330): the requests it watched and those that
    /// looped, its loops per [`LoopOutcome::ALL`], the tokens its rewinds
    /// took back, and each watched request's lowest score. Absent from the
    /// exposition until a watched request ended or a loop was seen, then
    /// whole.
    loop_guard_watched: AtomicU64,
    loop_guard_looped: AtomicU64,
    loop_guard_loops: [AtomicU64; LoopOutcome::ALL.len()],
    loop_guard_rewound_tokens: AtomicU64,
    loop_guard_min_ratio: Ratio,
    /// Speculative decoding (P5-06's request counters, GitHub #307): verify
    /// rounds, drafts verified and drafts committed, and per draft position
    /// how many rounds proposed it and committed it.
    spec_rounds: AtomicU64,
    /// GitHub #689: of `spec_rounds`, those at the extended round shape.
    spec_extended_rounds: AtomicU64,
    /// GitHub #690: of `spec_rounds`, those of two lanes or more some but not
    /// all of whose lanes asked the extended shape.
    spec_split_rounds: AtomicU64,
    /// GitHub #719: of `spec_rounds`, those of a mixed round.
    spec_mixed_rounds: AtomicU64,
    spec_drafted: AtomicU64,
    spec_accepted: AtomicU64,
    spec_drafted_at: [AtomicU64; ignis_core::types::DRAFT_POSITIONS],
    spec_accepted_at: [AtomicU64; ignis_core::types::DRAFT_POSITIONS],
    /// The positions those two families print (GitHub #685): the most draft
    /// positions any load of the process reported, never fewer than
    /// [`ignis_core::speculation::MIN_DRAFT_POSITIONS`], and never lowered,
    /// so an unload or a narrower next load takes no series away.
    spec_positions: AtomicU64,
    /// The loaded model's drafter (GitHub #815), its
    /// [`ignis_core::SpeculativeBackend::abi_code`]; 0 with none.
    spec_drafter: AtomicU64,
    /// GitHub #870: the first eight bytes of that drafter's file hash (the
    /// identity's own spelling), 0 where it has no file of its own.
    spec_drafter_file: AtomicU64,
    /// GitHub #886: the speed options on the loaded model, as its load said
    /// them, written once a load and read at each scrape: the switch (0
    /// before a load said it, 1 off, 2 on), and per
    /// [`crate::config::speed_options::MEMBERS`] slot the option's state
    /// ([`speed_option_state`], 0 where the model does not take it) and the
    /// bytes of the value it runs ([`speed_option_value`]).
    speed_switch: AtomicU64,
    speed_option_states: [AtomicU64; crate::config::speed_options::MEMBERS.len()],
    speed_option_values: [AtomicU64; crate::config::speed_options::MEMBERS.len()],
    /// Per [`TokenizeRoute::ALL`] (GitHub #285). Absent from the exposition
    /// until one of them moves. Counts calls, not requests of the lifecycle
    /// above: a counting route never enters the scheduler.
    tokenize_calls: [AtomicU64; TokenizeRoute::ALL.len()],
    /// Per [`LOCATE_SERIES`] (GitHub #278). Absent from the exposition until
    /// the first `locate`, like the decision family.
    locates: [AtomicU64; LOCATE_SERIES.len()],
    follower_steps: [AtomicU64; FOLLOWER_SERIES.len()],
    /// Image jobs (GitHub #324): by [`ImageOutcome::ALL`], the images made,
    /// each phase's milliseconds, the duration of the completed ones, and
    /// the queue as the jobs last set it. Absent from the exposition until
    /// `image_seen` -- a text server never renders them.
    image_jobs: [AtomicU64; ImageOutcome::ALL.len()],
    image_images: AtomicU64,
    image_phase_ms: [AtomicU64; IMAGE_PHASES.len()],
    image_duration: Histogram,
    image_waiting: AtomicU64,
    image_running: AtomicU64,
    image_seen: AtomicU64,
    /// Transcriptions (spec speech/02): by executor and outcome, the audio
    /// seconds in thousandths, the wait from commit to transcript, and the
    /// two gauges the speech worker last set. Absent from the exposition
    /// until `speech_seen`, like the image families.
    speech_total: [AtomicU64; SpeechExecutorLabel::ALL.len() * SpeechOutcome::ALL.len()],
    speech_audio_ms: AtomicU64,
    speech_wait: Histogram,
    speech_sessions: AtomicU64,
    speech_queue: AtomicU64,
    speech_seen: AtomicU64,
    /// Open Responses API WebSockets, and their requests waiting in the
    /// server-wide admission queue (GitHub #282).
    responses_sockets: AtomicU64,
    responses_queued: AtomicU64,
    /// A Flash-Next load's expert residency and n-gram counters (GitHub
    /// #301, #302), as the telemetry consumer last read them, and 1 in
    /// `flash_next_loaded` while the load has them. Never set on a 27B load,
    /// whose exposition then ends where it always did.
    flash_next: FlashNextSeries,
    flash_next_loaded: AtomicU64,
}

/// [`FlashNextCounters`] as fixed atomics, each series stored and read on
/// its own.
#[derive(Debug, Default)]
struct FlashNextSeries {
    /// The load's [`ClassSet`]: 0 trellis, 1 NVFP4.
    classes: AtomicU64,
    hits: [[AtomicU64; 2]; KClass::COUNT],
    misses: [[AtomicU64; 2]; KClass::COUNT],
    prefetch_issued: AtomicU64,
    prefetch_used: AtomicU64,
    bytes_moved: [AtomicU64; 2],
    stall_nanos: [AtomicU64; 2],
    slots_capacity: [AtomicU64; KClass::COUNT],
    slots_in_use: [AtomicU64; KClass::COUNT],
    transfers: AtomicU64,
    lent_bytes: AtomicU64,
    lends: AtomicU64,
    hand_backs: AtomicU64,
    hand_back_evicted: AtomicU64,
    relocated_bytes: AtomicU64,
    ngram_hot_rows: AtomicU64,
    ngram_file_rows: AtomicU64,
    ngram_reads: AtomicU64,
    ngram_read_bytes: AtomicU64,
    /// GitHub #951: [`PrefillGraphCounters`], in its fields' order.
    prefill_graphs: [AtomicU64; 13],
}

impl FlashNextSeries {
    fn store(&self, reading: &FlashNextCounters) {
        let store = |series: &AtomicU64, value: u64| series.store(value, Ordering::Relaxed);
        let r = &reading.residency;
        store(&self.classes, u64::from(reading.classes == ClassSet::Nvfp4));
        for class in 0..KClass::COUNT {
            for phase in 0..2 {
                store(&self.hits[class][phase], r.hits[class][phase]);
                store(&self.misses[class][phase], r.misses[class][phase]);
            }
            store(&self.slots_capacity[class], u64::from(reading.slots_capacity[class]));
            store(&self.slots_in_use[class], u64::from(reading.slots_in_use[class]));
        }
        store(&self.prefetch_issued, r.prefetch_issued);
        store(&self.prefetch_used, r.prefetch_used);
        for phase in 0..2 {
            store(&self.bytes_moved[phase], r.bytes_moved[phase]);
            store(&self.stall_nanos[phase], r.stall_nanos[phase]);
        }
        store(&self.transfers, reading.transfers);
        let l = &reading.lending;
        store(&self.lent_bytes, l.lent_bytes);
        store(&self.lends, l.lends);
        store(&self.hand_backs, l.hand_backs);
        store(&self.hand_back_evicted, l.hand_back_evicted);
        store(&self.relocated_bytes, l.relocated_bytes);
        let n = &reading.ngram;
        store(&self.ngram_hot_rows, n.hot_rows);
        store(&self.ngram_file_rows, n.file_rows);
        store(&self.ngram_reads, n.reads);
        store(&self.ngram_read_bytes, n.read_bytes);
        let g = &reading.prefill_graphs;
        let graphs = [
            g.graphed,
            g.eager,
            g.failed,
            g.instantiated,
            g.updated,
            g.capture_nanos,
            g.update_nanos,
            g.instantiate_nanos,
            g.ahead,
            g.ahead_missed,
            g.ahead_nanos,
            g.exec_bytes,
            g.peak_exec_bytes,
        ];
        for (series, value) in self.prefill_graphs.iter().zip(graphs) {
            store(series, value);
        }
    }

    fn load(&self) -> FlashNextCounters {
        let load = |series: &AtomicU64| series.load(Ordering::Relaxed);
        let hot_rows = load(&self.ngram_hot_rows);
        let file_rows = load(&self.ngram_file_rows);
        FlashNextCounters {
            classes: if load(&self.classes) == 1 { ClassSet::Nvfp4 } else { ClassSet::Trellis },
            residency: ResidencyCounters {
                hits: self.hits.each_ref().map(|phases| phases.each_ref().map(load)),
                misses: self.misses.each_ref().map(|phases| phases.each_ref().map(load)),
                prefetch_issued: load(&self.prefetch_issued),
                prefetch_used: load(&self.prefetch_used),
                bytes_moved: self.bytes_moved.each_ref().map(load),
                stall_nanos: self.stall_nanos.each_ref().map(load),
            },
            slots_capacity: self.slots_capacity.each_ref().map(|c| load(c) as u32),
            slots_in_use: self.slots_in_use.each_ref().map(|c| load(c) as u32),
            transfers: load(&self.transfers),
            lending: LendingCounters {
                lent_bytes: load(&self.lent_bytes),
                lends: load(&self.lends),
                hand_backs: load(&self.hand_backs),
                hand_back_evicted: load(&self.hand_back_evicted),
                relocated_bytes: load(&self.relocated_bytes),
            },
            ngram: NgramCounters {
                rows: hot_rows + file_rows,
                hot_rows,
                file_rows,
                reads: load(&self.ngram_reads),
                read_bytes: load(&self.ngram_read_bytes),
            },
            prefill_graphs: {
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
                ] = self.prefill_graphs.each_ref().map(load);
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
            },
        }
    }
}

/// One retained-state family: a count per residency tier and per kind of
/// retained state (GitHub #216) — `[tier][kind]`, so a prompt checkpoint and
/// a shared prefix are never summed into one figure.
type RetainedFamily = [[AtomicU64; RetainedKind::ALL.len()]; ReuseSource::ALL.len()];

/// How many lines a VRAM plan has, taken from the plan's own shape rather
/// than written out again here.
const VRAM_LINE_COUNT: usize = ignis_core::VramLines::LINES;

/// The two lines a Flash-Next plan has beyond [`ignis_core::VramLines`]
/// (GitHub #306): the residency's fixed bytes, then the expert cache. Always
/// exported, 0 on the 27B.
const FLASH_NEXT_VRAM_LINES: [&str; 2] = ["residency", "expert_cache"];

impl Default for Metrics {
    fn default() -> Self {
        Self::new()
    }
}

impl Metrics {
    /// An all-zero projection.
    pub fn new() -> Self {
        Self {
            waiting: AtomicU64::new(0),
            running: AtomicU64::new(0),
            accepted: AtomicU64::new(0),
            completed: AtomicU64::new(0),
            cancelled: AtomicU64::new(0),
            rejected: Default::default(),
            generated_tokens: AtomicU64::new(0),
            decoded_tokens: AtomicU64::new(0),
            kv_evictions: AtomicU64::new(0),
            kv_ram_evictions: AtomicU64::new(0),
            prefix_reused_tokens: AtomicU64::new(0),
            retained_reused_tokens: Default::default(),
            retained_state_hits: Default::default(),
            retained_state_misses: Default::default(),
            retained_state_spills: Default::default(),
            retained_state_discards: Default::default(),
            retained_state_restores: Default::default(),
            retained_slot_skips: Default::default(),
            retained_slots_in_use: AtomicU64::new(0),
            retained_slots_capacity: AtomicU64::new(0),
            retained_host_slots: AtomicU64::new(0),
            retained_host_bytes: AtomicU64::new(0),
            vram_reserved: Default::default(),
            flash_next_vram_reserved: Default::default(),
            condition_budget_bytes: AtomicU64::new(0),
            condition_budget_used_bytes: AtomicU64::new(0),
            vram_budget_bytes: AtomicU64::new(0),
            kv_pool_pages: AtomicU64::new(0),
            kv_page_bytes: AtomicU64::new(0),
            kv_ram_arena_capacity_bytes: AtomicU64::new(0),
            kv_pool_used_pages: AtomicU64::new(0),
            kv_ram_arena_used_bytes: AtomicU64::new(0),
            kv_disk_loaded: AtomicU64::new(0),
            kv_disk_capacity_bytes: AtomicU64::new(0),
            kv_disk_used_bytes: AtomicU64::new(0),
            kv_disk_spills: Default::default(),
            kv_disk_failures: Default::default(),
            ttft: Histogram::new(&TTFT_BOUNDS_MS),
            duration: Histogram::new(&DURATION_BOUNDS_MS),
            decisions: Default::default(),
            answer_mass: Ratio::new(&ANSWER_MASS_BOUNDS),
            thinking_forced_closes: AtomicU64::new(0),
            structured_requests: Default::default(),
            structured_misses: Default::default(),
            structured_repairs: Default::default(),
            structured_repair_time: MicrosHistogram::new(&REPAIR_BOUNDS_US),
            tool_calls: Default::default(),
            tool_call_violations: Default::default(),
            tool_strict_outside_subset: AtomicU64::new(0),
            tool_call_values_split: AtomicU64::new(0),
            tool_call_undeclared_parameters: AtomicU64::new(0),
            loop_guard_watched: AtomicU64::new(0),
            loop_guard_looped: AtomicU64::new(0),
            loop_guard_loops: Default::default(),
            loop_guard_rewound_tokens: AtomicU64::new(0),
            loop_guard_min_ratio: Ratio::new(&LOOP_GUARD_MIN_RATIO_BOUNDS),
            spec_rounds: AtomicU64::new(0),
            spec_extended_rounds: AtomicU64::new(0),
            spec_split_rounds: AtomicU64::new(0),
            spec_mixed_rounds: AtomicU64::new(0),
            spec_drafted: AtomicU64::new(0),
            spec_accepted: AtomicU64::new(0),
            spec_drafted_at: std::array::from_fn(|_| AtomicU64::new(0)),
            spec_accepted_at: std::array::from_fn(|_| AtomicU64::new(0)),
            spec_positions: AtomicU64::new(u64::from(ignis_core::speculation::MIN_DRAFT_POSITIONS)),
            spec_drafter: AtomicU64::new(0),
            spec_drafter_file: AtomicU64::new(0),
            speed_switch: AtomicU64::new(0),
            speed_option_states: Default::default(),
            speed_option_values: Default::default(),
            tokenize_calls: Default::default(),
            locates: Default::default(),
            follower_steps: Default::default(),
            image_jobs: Default::default(),
            image_images: AtomicU64::new(0),
            image_phase_ms: Default::default(),
            image_duration: Histogram::new(&DURATION_BOUNDS_MS),
            image_waiting: AtomicU64::new(0),
            image_running: AtomicU64::new(0),
            image_seen: AtomicU64::new(0),
            speech_total: Default::default(),
            speech_audio_ms: AtomicU64::new(0),
            speech_wait: Histogram::new(&DURATION_BOUNDS_MS),
            speech_sessions: AtomicU64::new(0),
            speech_queue: AtomicU64::new(0),
            speech_seen: AtomicU64::new(0),
            responses_sockets: AtomicU64::new(0),
            responses_queued: AtomicU64::new(0),
            flash_next: FlashNextSeries::default(),
            flash_next_loaded: AtomicU64::new(0),
        }
    }

    /// A Flash-Next load's counters as the telemetry consumer read them
    /// (GitHub #301, #302), rendered after every other family; `None` for a
    /// load that has none, which takes the families out again.
    pub(crate) fn set_flash_next(&self, reading: Option<&FlashNextCounters>) {
        if let Some(reading) = reading {
            self.flash_next.store(reading);
        }
        self.flash_next_loaded.store(u64::from(reading.is_some()), Ordering::Relaxed);
    }

    /// A `locate` was answered (GitHub #278, spec 22): by the kind it
    /// resolved to, its method, its compression, and whether it found an
    /// answer. Counted beside `ignis_decisions_total{type="locate"}`, which
    /// still counts it once as a decision. A combination the endpoint never
    /// serves is not counted — it has no series.
    ///
    /// Once per question, and for nothing else of it: a shortlist's labelled
    /// `choice`s and its yes/no are steps of its one `locate`, not decisions,
    /// so they move neither `ignis_decisions_total{type="choice"}` nor the
    /// answer-mass histogram, and its content-free baseline prefill is not a
    /// decision and is not counted. A `locate` is read off attention, not an
    /// answer position, so like a `point` or a `box` it observes no answer
    /// mass (GitHub #275).
    pub fn record_locate(&self, kind: Kind, method: Method, compression: Compression, found: LocateFound) {
        let at = LOCATE_SERIES
            .iter()
            .position(|&series| series == (kind, method, compression, found));
        debug_assert!(at.is_some(), "{kind:?} {method:?} {compression:?} {found:?} is a route the endpoint serves");
        if let Some(at) = at {
            self.locates[at].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// A decision's follower step was read (GitHub #1025): over the prompt
    /// kept for it, or whole.
    pub fn record_follower_step(&self, step: FollowerStep, prefix: FollowerPrefix) {
        let at = FOLLOWER_SERIES.iter().position(|&series| series == (step, prefix)).expect("every pair has its series");
        self.follower_steps[at].fetch_add(1, Ordering::Relaxed);
    }

    /// How many follower steps `step` found `prefix`, since the server
    /// started.
    pub fn follower_steps(&self, step: FollowerStep, prefix: FollowerPrefix) -> u64 {
        let at = FOLLOWER_SERIES.iter().position(|&series| series == (step, prefix)).expect("every pair has its series");
        self.follower_steps[at].load(Ordering::Relaxed)
    }

    /// One question of a decision was answered (GitHub #241, ADR 0034):
    /// count it under its primitive and observe the **answer mass** its
    /// readout carried.
    ///
    /// Recorded by the HTTP handler, like [`Metrics::record_rejected`] and
    /// for the same reason: there is no fact for it on the model thread's
    /// stream and inventing one would put a decision's arithmetic on the
    /// inference path to observe something the handler already holds.
    ///
    /// Called once per *question*, not once per request: twenty questions
    /// over one `state` are twenty decisions, and the mass of each is a
    /// separate reading of the same failure.
    ///
    /// `answer_mass` is `None` for a **constrained decode** (GitHub #242): a `number`,
    /// `point` or `box` is counted like any other decision and observes no
    /// mass, because it has none to observe
    /// ([`Primitive::has_answer_mass`]). The histogram is therefore
    /// deliberately **readout-only**, and its `_count` sits below the
    /// counter's sum by exactly the number of constrained decodes served — stated
    /// here rather than left for a reader to infer from a graph that does
    /// not add up. A `scalar` is a generated answer too (GitHub #255) and a
    /// `locate` is read off attention (GitHub #275): neither observes a mass.
    pub fn record_decision(&self, primitive: Primitive, answer_mass: Option<f64>) {
        // Two atomics, so a scrape can land between them. The mass goes
        // first on purpose: the histogram may then be one ahead of the
        // counter for a moment, which reads as "a decision whose count has
        // not arrived yet", where the other order reads as "a decision with
        // no mass" — the shape of the failure this whole family exists to
        // show.
        debug_assert_eq!(
            answer_mass.is_some(),
            primitive.has_answer_mass(),
            "a primitive observes a mass exactly when it has one to observe"
        );
        if let Some(answer_mass) = answer_mass {
            self.answer_mass.observe(answer_mass);
        }
        // `ALL` lists the primitives in declaration order, so a primitive's
        // discriminant is its slot.
        self.decisions[primitive as usize].fetch_add(1, Ordering::Relaxed);
    }

    /// A request that ran verify rounds ended: its speculative counters
    /// (GitHub #307), the request log's `spec.*` summed across requests.
    pub(crate) fn record_speculation(&self, spec: &ignis_core::types::SpecCounters) {
        self.spec_rounds.fetch_add(u64::from(spec.rounds), Ordering::Relaxed);
        self.spec_extended_rounds.fetch_add(u64::from(spec.extended_rounds), Ordering::Relaxed);
        self.spec_split_rounds.fetch_add(u64::from(spec.split_rounds), Ordering::Relaxed);
        self.spec_mixed_rounds.fetch_add(u64::from(spec.mixed_rounds), Ordering::Relaxed);
        self.spec_drafted.fetch_add(u64::from(spec.drafted), Ordering::Relaxed);
        self.spec_accepted.fetch_add(u64::from(spec.accepted), Ordering::Relaxed);
        for (series, &n) in self.spec_drafted_at.iter().zip(&spec.drafted_at) {
            series.fetch_add(u64::from(n), Ordering::Relaxed);
        }
        for (series, &n) in self.spec_accepted_at.iter().zip(&spec.accepted_at) {
            series.fetch_add(u64::from(n), Ordering::Relaxed);
        }
    }

    /// A completed request's thinking budget forced the model's close (spec
    /// server/08). The telemetry consumer projects it from the finish event
    /// the scheduler already emits, so the model thread does no new work for
    /// it. A loop guard's close is prefilled, not forced, so it is never one
    /// of these.
    pub(crate) fn record_thinking_forced_close(&self) {
        self.thinking_forced_closes.fetch_add(1, Ordering::Relaxed);
    }

    /// A completed request held to a grammar (#593, ADR 0089): counted by its type,
    /// with the sampled tokens the grammar rejected and the time of each repair.
    /// The scheduler times a repair where it happens and reports each miss
    /// with its repair time as a fact of its own; the telemetry consumer
    /// sums them per request and calls this as the request completes, so a
    /// request that did not complete moves none of the family.
    pub(crate) fn record_structured(&self, summary: &crate::telemetry::StructuredSummary) {
        let slot = STRUCTURED_KINDS.iter().position(|&kind| kind == summary.kind).unwrap_or(0);
        for &us in &summary.repair_micros {
            self.structured_repair_time.observe(u64::from(us));
        }
        self.structured_misses[slot].fetch_add(u64::from(summary.misses), Ordering::Relaxed);
        self.structured_repairs[slot].fetch_add(u64::from(summary.repairs()), Ordering::Relaxed);
        // The request counts last: a scrape between the writes never reads a
        // miss of a request not yet counted as one.
        self.structured_requests[slot].fetch_add(1, Ordering::Relaxed);
    }

    /// A call block a response's parser closed, as the call check found it
    /// (GitHub #608). Recorded by the response's scanner, on the HTTP side,
    /// as the block closes: the model thread never sees calls.
    pub(crate) fn record_tool_call(&self, verdict: &CallVerdict) {
        let outcome = match verdict {
            CallVerdict::Valid => 0,
            CallVerdict::Invalid(kinds) => {
                for &kind in kinds {
                    // `ALL` lists the kinds in declaration order.
                    self.tool_call_violations[kind as usize].fetch_add(1, Ordering::Relaxed);
                }
                1
            }
            CallVerdict::Dropped => 2,
        };
        // The call counts last: a scrape between the writes never reads a
        // violation of a call not yet counted invalid.
        self.tool_calls[outcome].fetch_add(1, Ordering::Relaxed);
    }

    /// A request sent `tools` strict tools whose parameters lie outside
    /// OpenAI's strict subset (GitHub #608), counted as it arrives; a model
    /// that holds tool calls then refuses it with a 400 (#611).
    pub(crate) fn record_strict_tools_outside_subset(&self, tools: u64) {
        self.tool_strict_outside_subset.fetch_add(tools, Ordering::Relaxed);
    }

    /// A call to a tool that is not held, just counted by
    /// [`Metrics::record_tool_call`], had `values` string values from which
    /// the first-occurrence cuts dropped text after a tag inside them, text
    /// the confirmed close would have kept in the value (GitHub #610, ADR
    /// 0094): a lower bound, which weighs extending the rule to every tool.
    pub(crate) fn record_tool_call_values_split(&self, values: u64) {
        self.tool_call_values_split.fetch_add(values, Ordering::Relaxed);
    }

    /// A call just counted by [`Metrics::record_tool_call`], valid or not,
    /// held a parameter that an object the operator's switch at `held` would
    /// close does not declare (GitHub #641, ADR 0094). A family of its own,
    /// not a kind of `ignis_tool_call_violations_total`: that one counts
    /// invalid calls, and these may be valid. Never counted on a model that
    /// holds no tool, for a key an object admits by name, or in a tool that
    /// `held` leaves free.
    pub(crate) fn record_tool_call_undeclared_parameters(&self) {
        self.tool_call_undeclared_parameters.fetch_add(1, Ordering::Relaxed);
    }

    /// A request the loop guard watched ended (GitHub #330). Recorded by the
    /// guard, off the model thread, like everything below.
    pub(crate) fn record_loop_guard_watched(&self) {
        self.loop_guard_watched.fetch_add(1, Ordering::Relaxed);
    }

    /// That request had looped.
    pub(crate) fn record_loop_guard_looped(&self) {
        self.loop_guard_looped.fetch_add(1, Ordering::Relaxed);
    }

    /// The guard saw a loop and did `outcome` about it.
    pub(crate) fn record_loop_guard_loop(&self, outcome: LoopOutcome) {
        // `ALL` lists the outcomes in declaration order.
        self.loop_guard_loops[outcome as usize].fetch_add(1, Ordering::Relaxed);
    }

    /// A rewind took `tokens` generated tokens back.
    pub(crate) fn record_loop_guard_rewound_tokens(&self, tokens: u32) {
        self.loop_guard_rewound_tokens.fetch_add(u64::from(tokens), Ordering::Relaxed);
    }

    /// A watched request ended, the lowest of its scores `ratio`.
    pub(crate) fn observe_loop_guard_min_ratio(&self, ratio: f64) {
        self.loop_guard_min_ratio.observe(ratio);
    }

    /// A call reached `/v1/tokenize` or `/v1/detokenize` (GitHub #285),
    /// counted whatever it answered: the series says the route is used, and
    /// a client polling it is what an operator looks for. Recorded by the
    /// handler, like [`Metrics::record_rejected`], since the call has no fact
    /// on the model thread's stream — it never reaches it.
    pub(crate) fn record_tokenize(&self, route: TokenizeRoute) {
        // `ALL` lists the routes in declaration order.
        self.tokenize_calls[route as usize].fetch_add(1, Ordering::Relaxed);
    }

    /// An image job ended (GitHub #324). Recorded by the job itself: the
    /// image model has no engine, so no fact of it reaches the telemetry
    /// consumer.
    pub fn record_image_job(&self, ended: &ImageJobEnd) {
        self.image_seen.store(1, Ordering::Relaxed);
        self.image_jobs[ended.outcome as usize].fetch_add(1, Ordering::Relaxed);
        self.image_images.fetch_add(u64::from(ended.images), Ordering::Relaxed);
        for (series, phase) in self.image_phase_ms.iter().zip(ended.phases) {
            series.fetch_add(phase.as_millis() as u64, Ordering::Relaxed);
        }
        if ended.outcome == ImageOutcome::Completed {
            // From its turn to its last image: the wait is its own phase.
            self.image_duration.observe(ended.ran.as_millis() as u64);
        }
    }

    /// The image queue as it stands: jobs waiting for their turn, and the
    /// one running (GitHub #324). Set by the queue itself, under its lock, at
    /// each admission, turn and departure, so the last change to land is the
    /// last one shown.
    pub fn set_image_queue(&self, waiting: u32, running: u32) {
        self.image_seen.store(1, Ordering::Relaxed);
        self.image_waiting.store(u64::from(waiting), Ordering::Relaxed);
        self.image_running.store(u64::from(running), Ordering::Relaxed);
    }

    /// A transcription ended (spec speech/02). Recorded by the speech
    /// worker's request, like an image job: the speech model has no engine,
    /// so no fact of it reaches the telemetry consumer.
    pub fn record_speech(&self, ended: &SpeechEnd) {
        self.speech_seen.store(1, Ordering::Relaxed);
        let series = ended.executor as usize * SpeechOutcome::ALL.len() + ended.outcome as usize;
        self.speech_total[series].fetch_add(1, Ordering::Relaxed);
        if ended.outcome == SpeechOutcome::Completed {
            self.speech_audio_ms.fetch_add((ended.audio_seconds * 1000.0).round() as u64, Ordering::Relaxed);
            self.speech_wait.observe(ended.wait.as_millis() as u64);
        }
    }

    /// The speech model's open Realtime sessions and its waiting batch
    /// requests, as the worker last set them.
    pub fn set_speech_gauges(&self, sessions: u32, queue: u32) {
        self.speech_seen.store(1, Ordering::Relaxed);
        self.speech_sessions.store(u64::from(sessions), Ordering::Relaxed);
        self.speech_queue.store(u64::from(queue), Ordering::Relaxed);
    }

    /// The bytes of the condition prefixes the image model holds now
    /// (GitHub #324): set by the job as it encodes its prefix and releases
    /// it, with the runner held, not projected from a telemetry fact; every
    /// load's reservations reset it. Read against the `condition_budget`
    /// line, as `ignis_kv_pool_used_pages` is against `ignis_kv_pool_pages`.
    /// Unlike the image job families it renders from the first scrape, 0 on
    /// a text load, since a memory gauge's zero is a reading: which is why
    /// its name stays outside the `ignis_image_` families, absent until a
    /// job.
    pub fn set_condition_budget_used(&self, bytes: u64) {
        self.condition_budget_used_bytes.store(bytes, Ordering::Relaxed);
    }

    /// A submission was rejected, for `reason`.
    pub fn record_rejected(&self, reason: Rejection) {
        // `ALL` lists the reasons in declaration order, so a reason's
        // discriminant is its slot.
        self.rejected[reason as usize].fetch_add(1, Ordering::Relaxed);
    }

    /// A request was evicted to the host KV-RAM tier.
    pub(crate) fn record_eviction(&self) {
        self.kv_evictions.fetch_add(1, Ordering::Relaxed);
    }

    /// A live snapshot was dropped out of the KV-RAM tier to make room for
    /// another (GitHub #224) — the tier's own eviction, the mirror of
    /// [`Metrics::record_eviction`]'s departure from the device.
    pub(crate) fn record_kv_ram_eviction(&self) {
        self.kv_ram_evictions.fetch_add(1, Ordering::Relaxed);
    }

    /// A live snapshot was written to KV-disk from `from` (spec
    /// vram-budget/03): straight from the device, or demoted from KV-RAM.
    /// A live move is counted where it lands (ADR 0045): one into KV-RAM is
    /// `ignis_kv_cache_evictions_total`, which stays device to KV-RAM only,
    /// and one straight to disk is this family's `from="device"`. A demotion
    /// from KV-RAM to disk is `from="kv_ram"` and no
    /// `ignis_kv_ram_evictions_total`, which stays a snapshot dropped and
    /// lost: with the tier on, only the last resort, when every tier
    /// refuses, counts there.
    pub(crate) fn record_kv_disk_spill(&self, from: DiskSource) {
        let at = match from {
            DiskSource::Device => 0,
            DiskSource::KvRam => 1,
        };
        self.kv_disk_spills[at].fetch_add(1, Ordering::Relaxed);
    }

    /// A KV-disk transfer failed (spec vram-budget/03).
    pub(crate) fn record_kv_disk_failure(&self, op: DiskOp) {
        let at = match op {
            DiskOp::Write => 0,
            DiskOp::Read => 1,
        };
        self.kv_disk_failures[at].fetch_add(1, Ordering::Relaxed);
    }

    /// A request's prefill skipped `tokens` through a sibling's prefix.
    pub(crate) fn record_prefix_reused(&self, tokens: u32) {
        self.prefix_reused_tokens.fetch_add(u64::from(tokens), Ordering::Relaxed);
    }

    /// A request's prefill skipped `tokens` through retained state in
    /// `source` — a retained prefix, or a prompt checkpoint (GitHub #190,
    /// #216).
    pub(crate) fn record_retained_reused(&self, source: ReuseSource, kind: RetainedKind, tokens: u32) {
        self.retained_reused_tokens[source.index()][kind.index()]
            .fetch_add(u64::from(tokens), Ordering::Relaxed);
    }

    /// One retained-state lifecycle operation, in its residency tier and on
    /// the kind of state it moved (GitHub #190, #216). The telemetry consumer
    /// is the only writer.
    pub(crate) fn record_retained_state(
        &self,
        operation: RetainedStateOperation,
        source: ReuseSource,
        kind: RetainedKind,
    ) {
        let series = match operation {
            RetainedStateOperation::Hit => &self.retained_state_hits,
            RetainedStateOperation::Miss => &self.retained_state_misses,
            RetainedStateOperation::Spill => &self.retained_state_spills,
            RetainedStateOperation::Discard => &self.retained_state_discards,
            RetainedStateOperation::Restore => &self.retained_state_restores,
        };
        series[source.index()][kind.index()].fetch_add(1, Ordering::Relaxed);
    }

    /// A publish or a capture found no retained slot, or no tail page
    /// (GitHub #216): the signal that a load has run out of room to leave
    /// reuse behind and is running on without it.
    pub(crate) fn record_retained_slot_skip(&self, skip: RetainedSkip) {
        self.retained_slot_skips[skip.index()].fetch_add(1, Ordering::Relaxed);
    }

    /// The retained slots a prefix or checkpoint image holds right now.
    pub(crate) fn set_retained_slots_in_use(&self, in_use: u32) {
        self.retained_slots_in_use.store(u64::from(in_use), Ordering::Relaxed);
    }

    /// What the scheduler had occupied when the last step ended (GitHub
    /// #216): the main pool's pages, and the KV-RAM arena's bytes. Both are
    /// republished on every tick, including the tick of the step that
    /// released the last request — which is the last tick there is, so a
    /// projection that skipped it would read a stale figure for as long as
    /// the load stayed idle.
    pub(crate) fn set_occupancy(&self, occupancy: ignis_core::Occupancy) {
        self.kv_pool_used_pages.store(u64::from(occupancy.kv_used_pages), Ordering::Relaxed);
        self.kv_ram_arena_used_bytes.store(occupancy.kv_ram_used_bytes, Ordering::Relaxed);
        self.kv_disk_used_bytes.store(occupancy.kv_disk_used_bytes, Ordering::Relaxed);
    }

    /// What this load reserved (GitHub #216, ADR 0030): written once, by the
    /// load that built the plan, before the first request is served.
    pub(crate) fn set_load_reservations(&self, reserved: LoadReservations) {
        for (slot, (_, bytes)) in self.vram_reserved.iter().zip(reserved.lines.entries()) {
            slot.store(bytes, Ordering::Relaxed);
        }
        self.flash_next_vram_reserved[0].store(reserved.residency_bytes, Ordering::Relaxed);
        self.flash_next_vram_reserved[1].store(reserved.expert_cache_bytes, Ordering::Relaxed);
        // No load holds a condition prefix yet: a text load has none, and an
        // image load's jobs set theirs from here (GitHub #324).
        self.condition_budget_bytes.store(reserved.condition_budget_bytes, Ordering::Relaxed);
        self.condition_budget_used_bytes.store(0, Ordering::Relaxed);
        self.vram_budget_bytes.store(reserved.budget_bytes, Ordering::Relaxed);
        self.kv_pool_pages.store(u64::from(reserved.kv_pool_pages), Ordering::Relaxed);
        self.kv_page_bytes.store(reserved.kv_page_bytes, Ordering::Relaxed);
        self.kv_ram_arena_capacity_bytes.store(reserved.kv_ram_arena_bytes, Ordering::Relaxed);
        self.retained_slots_capacity.store(u64::from(reserved.retained_slots), Ordering::Relaxed);
        self.retained_host_slots.store(u64::from(reserved.retained_host_slots), Ordering::Relaxed);
        self.retained_host_bytes.store(reserved.retained_host_bytes, Ordering::Relaxed);
        self.kv_disk_loaded.store(u64::from(reserved.kv_disk_bytes.is_some()), Ordering::Relaxed);
        self.kv_disk_capacity_bytes.store(reserved.kv_disk_bytes.unwrap_or(0), Ordering::Relaxed);
        self.spec_positions.fetch_max(u64::from(reserved.draft_positions), Ordering::Relaxed);
        self.spec_drafter.store(reserved.drafter.map_or(0, |d| d.abi_code() as u64), Ordering::Relaxed);
        self.spec_drafter_file.store(
            reserved.drafter_file.map_or(0, |h| u64::from_be_bytes(h.as_bytes()[..8].try_into().expect("eight bytes"))),
            Ordering::Relaxed,
        );
        let speed = &reserved.speed_options;
        self.speed_switch.store(speed.family.map_or(0, |_| 1 + u64::from(speed.switch)), Ordering::Relaxed);
        for (slot, member) in crate::config::speed_options::MEMBERS.iter().enumerate() {
            let option = speed.options.iter().find(|option| option.key == format!("{}.{}", member.group, member.name));
            self.speed_option_states[slot].store(option.map_or(0, speed_option_state), Ordering::Relaxed);
            self.speed_option_values[slot].store(option.map_or(0, |option| speed_option_value(&option.value)), Ordering::Relaxed);
        }
    }

    /// Nothing is loaded (spec model-switch/02: the idle clock unloaded the
    /// model, and the card is free): what the last load reserved, what was
    /// occupied of it and its own counters read as no load at all, until the
    /// next load's reservations replace them. Written after the teardown has
    /// joined the model thread of an engine that sat idle for
    /// `model.idle_unload` seconds, so no tick of its is left to write over
    /// it.
    pub(crate) fn set_unloaded(&self) {
        self.set_load_reservations(LoadReservations::none());
        self.set_occupancy(ignis_core::Occupancy::default());
        self.set_retained_slots_in_use(0);
        self.set_scheduler_requests(0, 0);
        self.set_flash_next(None);
    }

    /// A request's first token came `ms` after its submission. For both
    /// latency histograms the submission is the scheduler's acceptance as the
    /// telemetry consumer observes it, the anchor of the
    /// `ignis.request.ttft` and `done` log events: measuring from HTTP
    /// ingress would take a fact the consumer does not already receive.
    pub(crate) fn observe_ttft_ms(&self, ms: u64) {
        self.ttft.observe(ms);
    }

    /// A request completed `ms` after its submission. A request cancelled
    /// after its first token has a TTFT observation and no duration one.
    pub(crate) fn observe_duration_ms(&self, ms: u64) {
        self.duration.observe(ms);
    }

    /// A submission was accepted by the scheduler. This and the cancels
    /// count engine requests: a loop-guard rewind is two, so its cancel
    /// counts once in `ignis_requests_cancelled_total` and its continuation
    /// once here (GitHub #330).
    pub(crate) fn record_accepted(&self) {
        self.accepted.fetch_add(1, Ordering::Relaxed);
    }

    /// A request completed, having generated `tokens`.
    pub(crate) fn record_completed(&self, tokens: u32) {
        self.completed.fetch_add(1, Ordering::Relaxed);
        self.generated_tokens.fetch_add(u64::from(tokens), Ordering::Relaxed);
    }

    /// A request in flight was dealt one generated token (GitHub #165): the
    /// live counterpart of the tokens `record_completed` adds only at the end.
    pub(crate) fn record_decoded_token(&self) {
        self.decoded_tokens.fetch_add(1, Ordering::Relaxed);
    }

    /// An accepted request was cancelled before it completed (its client
    /// went away).
    pub(crate) fn record_cancelled(&self) {
        self.cancelled.fetch_add(1, Ordering::Relaxed);
    }

    /// The Responses WebSockets open now (GitHub #282).
    pub(crate) fn set_responses_sockets(&self, open: u64) {
        self.responses_sockets.store(open, Ordering::Relaxed);
    }

    /// The socket requests waiting in the admission queue now (GitHub #282).
    /// A socket request the engine finds full is queued, not rejected, so it
    /// does not move `ignis_requests_rejected_total`; one refused for good
    /// (unknown model, context, size) does, as on HTTP.
    pub(crate) fn set_responses_queued(&self, queued: u64) {
        self.responses_queued.store(queued, Ordering::Relaxed);
    }

    /// The scheduler's current request counts by observable state.
    pub(crate) fn set_scheduler_requests(&self, waiting: u32, running: u32) {
        self.waiting.store(u64::from(waiting), Ordering::Relaxed);
        self.running.store(u64::from(running), Ordering::Relaxed);
    }

    /// The Prometheus text exposition of the latest projection.
    pub fn render(&self) -> String {
        let read = |series: &AtomicU64| series.load(Ordering::Relaxed);
        let mut out = String::with_capacity(1024);
        declare(&mut out, "ignis_build_info", "gauge", "Constant build identity with value 1.");
        let _ = writeln!(
            out,
            "ignis_build_info{{version=\"{}\"}} 1",
            escape_label_value(env!("CARGO_PKG_VERSION"))
        );
        declare(
            &mut out,
            "ignis_scheduler_requests",
            "gauge",
            "Current requests by observable scheduler state.",
        );
        let _ = writeln!(out, "ignis_scheduler_requests{{state=\"waiting\"}} {}", read(&self.waiting));
        let _ = writeln!(out, "ignis_scheduler_requests{{state=\"running\"}} {}", read(&self.running));
        let counters = [
            ("ignis_requests_accepted_total", "Accepted submissions.", &self.accepted),
            ("ignis_requests_completed_total", "Completed requests.", &self.completed),
            (
                "ignis_requests_cancelled_total",
                "Accepted requests cancelled before completion.",
                &self.cancelled,
            ),
            (
                "ignis_generated_tokens_total",
                "Generated tokens on completed requests.",
                &self.generated_tokens,
            ),
            (
                "ignis_decoded_tokens_total",
                "Tokens generated so far, counted as each one is emitted.",
                &self.decoded_tokens,
            ),
            ("ignis_kv_cache_evictions_total", "Cumulative host-tier evictions.", &self.kv_evictions),
            // The other end of the same tier (#224): what KV-RAM itself
            // gave up. A live snapshot dropped here is the costliest
            // departure in the system — the request re-prefills from zero —
            // so it is its own series and never folded into the row above,
            // which counts arrivals at the tier.
            (
                "ignis_kv_ram_evictions_total",
                "Live host-tier snapshots dropped from KV-RAM to make room; the request re-prefills from the start.",
                &self.kv_ram_evictions,
            ),
            // Sibling-prefix reuse only. A
            // retained prefix is claimed through the same path (#188), and
            // `SchedEvent::PrefixReused::retained` is what keeps its tokens
            // out of here and in `ignis_retained_reused_tokens_total` (#190).
            // Reading this series as all prefix reuse, sibling and retained
            // together, was proposed and declined: the counter stayed narrow
            // and the routing changed instead.
            (
                "ignis_prefix_reused_tokens_total",
                "Cumulative tokens skipped through sibling-prefix reuse.",
                &self.prefix_reused_tokens,
            ),
        ];
        for (name, help, series) in counters {
            declare(&mut out, name, "counter", help);
            let _ = writeln!(out, "{name} {}", read(series));
        }
        for (name, help, series) in [
            (
                "ignis_retained_reused_tokens_total",
                "Cumulative tokens skipped through retained state, by residency tier.",
                &self.retained_reused_tokens,
            ),
            (
                "ignis_retained_state_hits_total",
                "Retained state a request resumed from, by residency tier.",
                &self.retained_state_hits,
            ),
            // Each `kind` is its own lookup's (GitHub #216, #222): the
            // checkpoint pool's, and the prefix walk's beside it, which
            // misses a tier no *retained* prefix matched in (a live sibling's
            // head is no hit, so it stops no miss) and looks only on the
            // device and in KV-RAM, so `tier="disk",kind="prefix"` stays at
            // zero. Each kind misses only where it can be hit on the load: no
            // checkpoint miss with `--reuse-prompt off`, no prefix miss
            // without a retained slot.
            (
                "ignis_retained_state_misses_total",
                "Prefill runs whose first chunk landed with no retained checkpoint, or no retained prefix, matching in the tier (a re-queued request counts again).",
                &self.retained_state_misses,
            ),
            (
                "ignis_retained_state_spills_total",
                "Retained checkpoints and prefixes spilled into the tier.",
                &self.retained_state_spills,
            ),
            (
                "ignis_retained_state_discards_total",
                "Retained checkpoints and prefixes discarded from the tier.",
                &self.retained_state_discards,
            ),
            (
                "ignis_retained_state_restores_total",
                "Retained state restored from the tier: a prompt checkpoint when the first chunk that resumes from it runs (a read given up, or whose request ends before that chunk, counts none), a retained prefix when it is back on the device.",
                &self.retained_state_restores,
            ),
        ] {
            declare(&mut out, name, "counter", help);
            // Spec vram-budget/03: the disk's rows only on a load that has
            // the tier, as its own families below.
            let disk = read(&self.kv_disk_loaded) != 0;
            for (source, tier) in ReuseSource::ALL.iter().zip(series) {
                if *source == ReuseSource::Disk && !disk {
                    continue;
                }
                for (kind, slot) in RetainedKind::ALL.iter().zip(tier) {
                    let _ = writeln!(
                        out,
                        "{name}{{tier=\"{}\",kind=\"{}\"}} {}",
                        source.as_str(),
                        kind.as_str(),
                        read(slot)
                    );
                }
            }
        }
        declare(
            &mut out,
            "ignis_retained_slot_skips_total",
            "counter",
            "Publishes and captures that found no retained slot or no tail page.",
        );
        for (skip, series) in RetainedSkip::ALL.iter().zip(&self.retained_slot_skips) {
            let _ = writeln!(
                out,
                "ignis_retained_slot_skips_total{{reason=\"{}\"}} {}",
                skip.as_str(),
                read(series)
            );
        }
        // What the load reserved, and what is occupied of it (GitHub #216,
        // ADR 0030). Bytes, pages and slots — never a
        // percentage, which would hide which of its two terms moved.
        declare(
            &mut out,
            "ignis_vram_reserved_bytes",
            "gauge",
            "Device bytes this load reserved, by the plan line that reserved them.",
        );
        let names = ignis_core::VramLines::default().entries();
        for ((line, _), series) in names.iter().zip(&self.vram_reserved) {
            let _ = writeln!(out, "ignis_vram_reserved_bytes{{line=\"{line}\"}} {}", read(series));
        }
        for (line, series) in FLASH_NEXT_VRAM_LINES.iter().zip(&self.flash_next_vram_reserved) {
            let _ = writeln!(out, "ignis_vram_reserved_bytes{{line=\"{line}\"}} {}", read(series));
        }
        // The image model's condition budget (GitHub #324): always exported,
        // 0 on a text load, as Flash-Next's two are on the 27B.
        let _ = writeln!(
            out,
            "ignis_vram_reserved_bytes{{line=\"condition_budget\"}} {}",
            read(&self.condition_budget_bytes)
        );
        let plain_gauges = [
            (
                "ignis_vram_budget_bytes",
                "The device budget the plan was laid out inside.",
                &self.vram_budget_bytes,
            ),
            ("ignis_kv_pool_pages", "Pages the KV pool holds.", &self.kv_pool_pages),
            ("ignis_kv_page_bytes", "One KV page's bytes.", &self.kv_page_bytes),
            (
                "ignis_kv_pool_used_pages",
                "KV pool pages reserved by running requests and retained state.",
                &self.kv_pool_used_pages,
            ),
            // The image model's counterpart (GitHub #324), read against the
            // `condition_budget` line: 0 on a text load, as the pages are on
            // an image load.
            (
                "ignis_condition_budget_used_bytes",
                "Bytes of the condition prefixes the image model's jobs hold now.",
                &self.condition_budget_used_bytes,
            ),
            (
                "ignis_retained_host_slots",
                "Of the retained slots, those whose images live in the pinned host block.",
                &self.retained_host_slots,
            ),
            (
                "ignis_retained_host_bytes",
                "The pinned host block holding the host retained slots' images.",
                &self.retained_host_bytes,
            ),
            (
                "ignis_responses_sockets",
                "Open Responses API WebSocket connections.",
                &self.responses_sockets,
            ),
            (
                "ignis_responses_queued_requests",
                "Responses WebSocket requests waiting in the server-wide admission queue.",
                &self.responses_queued,
            ),
        ];
        for (name, help, series) in plain_gauges {
            declare(&mut out, name, "gauge", help);
            let _ = writeln!(out, "{name} {}", read(series));
        }
        // Two states of one family: what bounds it, and what is in it. The
        // arena is bytes and says `used`; the slots are counted and say
        // `in_use` (ADR 0030's memory series, each in its own spelling).
        for (name, help, used_state, capacity, used) in [
            (
                "ignis_kv_ram_arena_bytes",
                "The pinned host KV-RAM arena: what it holds, and what is used of it.",
                "used",
                &self.kv_ram_arena_capacity_bytes,
                &self.kv_ram_arena_used_bytes,
            ),
            (
                "ignis_retained_slots",
                "Retained slots this load hands out, and how many hold an image.",
                "in_use",
                &self.retained_slots_capacity,
                &self.retained_slots_in_use,
            ),
        ] {
            declare(&mut out, name, "gauge", help);
            let _ = writeln!(out, "{name}{{state=\"capacity\"}} {}", read(capacity));
            let _ = writeln!(out, "{name}{{state=\"{used_state}\"}} {}", read(used));
        }
        // KV-disk (spec vram-budget/03, ADR 0045): every series from the
        // first scrape, zeros included, on a load with the tier -- and none
        // on a load without it.
        if read(&self.kv_disk_loaded) != 0 {
            declare(
                &mut out,
                "ignis_kv_disk_bytes",
                "gauge",
                "The KV-disk tier: its effective budget, and the bytes its files hold.",
            );
            let _ = writeln!(out, "ignis_kv_disk_bytes{{state=\"capacity\"}} {}", read(&self.kv_disk_capacity_bytes));
            let _ = writeln!(out, "ignis_kv_disk_bytes{{state=\"used\"}} {}", read(&self.kv_disk_used_bytes));
            declare(
                &mut out,
                "ignis_kv_disk_spills_total",
                "counter",
                "Live snapshots written to KV-disk, by the tier they came from.",
            );
            for (from, series) in [DiskSource::Device, DiskSource::KvRam].iter().zip(&self.kv_disk_spills) {
                let _ = writeln!(out, "ignis_kv_disk_spills_total{{from=\"{}\"}} {}", from.as_str(), read(series));
            }
            declare(
                &mut out,
                "ignis_kv_disk_failures_total",
                "counter",
                "KV-disk writes refused or failed (nothing lost), and files that failed their check on the way back.",
            );
            for (op, series) in [DiskOp::Write, DiskOp::Read].iter().zip(&self.kv_disk_failures) {
                let _ = writeln!(out, "ignis_kv_disk_failures_total{{op=\"{}\"}} {}", op.as_str(), read(series));
            }
        }
        declare(
            &mut out,
            "ignis_requests_rejected_total",
            "counter",
            "Rejected submissions by fixed reason.",
        );
        for (reason, series) in Rejection::ALL.iter().zip(&self.rejected) {
            let _ = writeln!(out, "ignis_requests_rejected_total{{reason=\"{}\"}} {}", reason.label(), read(series));
        }
        self.ttft.render(&mut out, "ignis_request_ttft_seconds", "Submission-to-first-token latency.");
        self.duration.render(&mut out, "ignis_request_duration_seconds", "Submission-to-completion latency.");
        // The decision family, **only once there has been a decision**
        // (GitHub #241). ADR 0017 exports a family from the first scrape,
        // zeros included, unless most servers never use its route or its
        // feature; this was the first such family, absent until its first
        // event: it follows the ADR's other rule instead, that only
        // authoritative values are exported, because a load that serves no
        // decisions is the normal one, and three permanently-zero series
        // plus an eleven-bucket
        // histogram on every scrape of every server would be clutter that
        // says nothing. A `rate()` over a series that appears mid-window is
        // handled by Prometheus the same way a new target is.
        if self.decisions.iter().map(read).sum::<u64>() > 0 {
            declare(
                &mut out,
                "ignis_decisions_total",
                "counter",
                "Questions answered by a readout, by typed primitive.",
            );
            for (primitive, series) in Primitive::ALL.iter().zip(&self.decisions) {
                let _ = writeln!(
                    out,
                    "ignis_decisions_total{{type=\"{}\"}} {}",
                    primitive.label(),
                    read(series)
                );
            }
            self.answer_mass.render(
                &mut out,
                "ignis_decision_answer_mass",
                "Share of the next-token distribution held by the answers a decision offered: its declared options, and the undetermined option where it carries one.",
            );
        }
        // GitHub #278: absent until the first `locate`, for the decision
        // family's reason.
        if self.locates.iter().map(read).sum::<u64>() > 0 {
            declare(
                &mut out,
                "ignis_locates_total",
                "counter",
                "Locate questions answered, by resolved kind, method, compression and whether they found an answer.",
            );
            for ((kind, method, compression, found), series) in LOCATE_SERIES.iter().zip(&self.locates) {
                let _ = writeln!(
                    out,
                    "ignis_locates_total{{kind=\"{}\",method=\"{}\",compression=\"{}\",found=\"{}\"}} {}",
                    kind.label(),
                    method.label(),
                    compression.label(),
                    found.label(),
                    read(series)
                );
            }
        }
        // GitHub #1025: absent until the first follower step, for the
        // decision family's reason.
        if self.follower_steps.iter().map(read).sum::<u64>() > 0 {
            declare(
                &mut out,
                "ignis_decide_follower_steps_total",
                "counter",
                "Requests a decision asked after an earlier one of its own, by step (a locate's heads reading, what its found is read from, a reasoned question's read) and by whether the prompt kept for it was claimed, was lost (the step read its whole prompt) or is never kept.",
            );
            for ((step, prefix), series) in FOLLOWER_SERIES.iter().zip(&self.follower_steps) {
                let _ = writeln!(
                    out,
                    "ignis_decide_follower_steps_total{{step=\"{}\",prefix=\"{}\"}} {}",
                    step.label(),
                    prefix.label(),
                    read(series)
                );
            }
        }
        // Spec server/08: absent until the thinking budget has forced a
        // close, for the decision family's reason — a load whose traffic
        // never reaches its budget is a normal one, and says nothing by
        // exporting a zero.
        let forced = read(&self.thinking_forced_closes);
        if forced > 0 {
            declare(
                &mut out,
                "ignis_thinking_forced_closes_total",
                "counter",
                "Completed requests whose reasoning block the thinking budget closed.",
            );
            let _ = writeln!(out, "ignis_thinking_forced_closes_total {forced}");
        }
        // #593: structured output, absent until a request held to a grammar
        // ended, for the decision family's reason, then every series of it.
        if self.structured_requests.iter().map(read).sum::<u64>() > 0 {
            for (name, help, series) in [
                (
                    "ignis_structured_requests_total",
                    "Completed requests held to a grammar, by the response_format type, or tool for a held tool's calls.",
                    &self.structured_requests,
                ),
                (
                    "ignis_structured_misses_total",
                    "Sampled tokens of a structured answer or a held tool call the grammar rejected, by type.",
                    &self.structured_misses,
                ),
                (
                    "ignis_structured_repairs_total",
                    "Rejected tokens sampled again under the grammar, by type.",
                    &self.structured_repairs,
                ),
            ] {
                declare(&mut out, name, "counter", help);
                for (kind, series) in STRUCTURED_KINDS.iter().zip(series) {
                    let _ = writeln!(out, "{name}{{type=\"{}\"}} {}", kind.name(), read(series));
                }
            }
            self.structured_repair_time.render(
                &mut out,
                "ignis_structured_repair_seconds",
                "Time to repair one rejected token of a structured answer or a held tool call.",
            );
        }
        // GitHub #608: tool calls, absent until a call block was read or a
        // strict tool found outside the strict subset, for the decision
        // family's reason, then every series of it.
        let strict_outside = read(&self.tool_strict_outside_subset);
        if self.tool_calls.iter().map(read).sum::<u64>() + strict_outside > 0 {
            declare(
                &mut out,
                "ignis_tool_calls_total",
                "counter",
                "Tool call blocks read from the model's output, checked against the tool's parameters: valid, invalid (a violation, or a tool the request did not declare), or dropped (a closed block that did not parse).",
            );
            for (outcome, series) in TOOL_CALL_OUTCOMES.iter().zip(&self.tool_calls) {
                let _ = writeln!(out, "ignis_tool_calls_total{{outcome=\"{outcome}\"}} {}", read(series));
            }
            declare(
                &mut out,
                "ignis_tool_call_violations_total",
                "counter",
                "Invalid tool calls by kind of violation, a call once under each kind it has.",
            );
            for (kind, series) in CallViolation::ALL.iter().zip(&self.tool_call_violations) {
                let _ = writeln!(out, "ignis_tool_call_violations_total{{kind=\"{}\"}} {}", kind.label(), read(series));
            }
            declare(
                &mut out,
                "ignis_tool_strict_outside_subset_total",
                "counter",
                "Strict tools (strict: true) whose parameters lie outside OpenAI's strict subset, once per request that sends one, counted as it arrives; the 27B then refuses the request with a 400.",
            );
            let _ = writeln!(out, "ignis_tool_strict_outside_subset_total {strict_outside}");
            declare(
                &mut out,
                "ignis_tool_call_values_split_total",
                "counter",
                "String values of calls to tools that are not held, from which the parser dropped text after a tag inside them that a held tool's rule, the confirmed close, would have kept in the value.",
            );
            let _ = writeln!(out, "ignis_tool_call_values_split_total {}", read(&self.tool_call_values_split));
            declare(
                &mut out,
                "ignis_tool_call_undeclared_parameters_total",
                "counter",
                "Tool calls holding a parameter that an object with no additionalProperties does not declare, in a tool the switch model.tool_arguments at held would hold, once per call, valid or not: what held would change, as JSON Schema admits such a parameter.",
            );
            let _ = writeln!(out, "ignis_tool_call_undeclared_parameters_total {}", read(&self.tool_call_undeclared_parameters));
        }
        // GitHub #330: the loop guard, absent until a request it watched
        // ended or it saw a loop (a load that runs it `off` exports nothing
        // of it), then the whole family: its zeros are what a quiet guard
        // reads as.
        let watched = read(&self.loop_guard_watched);
        if watched + self.loop_guard_loops.iter().map(read).sum::<u64>() > 0 {
            declare(&mut out, "ignis_loop_guard_watched_requests_total", "counter", "Requests the loop guard watched.");
            let _ = writeln!(out, "ignis_loop_guard_watched_requests_total {watched}");
            declare(
                &mut out,
                "ignis_loop_guard_looped_requests_total",
                "counter",
                "Watched requests with at least one loop.",
            );
            let _ = writeln!(out, "ignis_loop_guard_looped_requests_total {}", read(&self.loop_guard_looped));
            declare(
                &mut out,
                "ignis_loop_guard_loops_total",
                "counter",
                "Loops the guard saw, by what it did about them.",
            );
            for (outcome, series) in LoopOutcome::ALL.iter().zip(&self.loop_guard_loops) {
                let _ = writeln!(out, "ignis_loop_guard_loops_total{{outcome=\"{}\"}} {}", outcome.label(), read(series));
            }
            declare(
                &mut out,
                "ignis_loop_guard_rewound_tokens_total",
                "counter",
                "Generated tokens the guard's rewinds took back.",
            );
            let _ = writeln!(out, "ignis_loop_guard_rewound_tokens_total {}", read(&self.loop_guard_rewound_tokens));
            self.loop_guard_min_ratio.render(
                &mut out,
                "ignis_loop_guard_min_ratio",
                "Lowest loop score each watched request reached.",
            );
        }
        // GitHub #307: speculative decoding, absent until a request that ran
        // verify rounds ends (a load without speculation exports nothing of
        // it). Acceptance is accepted / drafted; per position, a draft at
        // position p counts in `drafted` when a round proposed it and in
        // `accepted` when the round committed it too. GitHub #685: as many
        // positions as the loads reported.
        // GitHub #815: which drafter the loaded model runs, from its load,
        // on a load that drafts: the counters below sum every load's.
        let drafter = read(&self.spec_drafter);
        if let Some(backend) = [ignis_core::SpeculativeBackend::Dflash2, ignis_core::SpeculativeBackend::Mtp]
            .into_iter()
            .find(|backend| backend.abi_code() as u64 == drafter)
        {
            let name = "ignis_speculative_drafter_info";
            declare(&mut out, name, "gauge", "The drafter the loaded model runs, by name (dflash2 or mtp), with value 1; on Qwen4-35B-A3B's DFlash2 a `file` label also names the first 8 bytes of the drafter file's content hash, the hash its saved conversations are stamped with.");
            // GitHub #870: a drafter that is a file of its own names the file, as the load log does.
            match read(&self.spec_drafter_file) {
                0 => {
                    let _ = writeln!(out, "{name}{{drafter=\"{}\"}} 1", backend.as_str());
                }
                file => {
                    let _ = writeln!(out, "{name}{{drafter=\"{}\",file=\"{file:016x}\"}} 1", backend.as_str());
                }
            }
        }
        // GitHub #886: the speed options on the loaded model, from its load:
        // the switch, and each option the model takes with the value it runs,
        // whether that is the option's faster one, and where it came from.
        let switch = read(&self.speed_switch);
        if switch > 0 {
            let name = "ignis_speed_options_switch";
            declare(&mut out, name, "gauge", "The speed options' switch the loaded model was configured with (`speed.options`): 1 on, 0 off.");
            let _ = writeln!(out, "{name} {}", switch - 1);
        }
        let options: Vec<(usize, u64)> =
            self.speed_option_states.iter().map(read).enumerate().filter(|&(_, state)| state > 0).collect();
        if !options.is_empty() {
            let name = "ignis_speed_option_info";
            declare(&mut out, name, "gauge", "Each speed option the loaded model takes, with value 1: `option` its field, `value` the value it runs, `state` on where that is the option's faster value, and `source` where it came from (`speed_options` for the switch, `default`, `profile`, `file`, `env`, `flag`, `patch`).");
            for (slot, state) in options {
                let member = &crate::config::speed_options::MEMBERS[slot];
                let value = read(&self.speed_option_values[slot]).to_le_bytes();
                let value = String::from_utf8_lossy(&value[..value.iter().position(|&b| b == 0).unwrap_or(8)]).into_owned();
                let source = crate::config::source::Source::ALL.get((state >> 8) as usize).map_or("default", |source| source.as_str());
                let _ = writeln!(
                    out,
                    "{name}{{option=\"{}.{}\",value=\"{}\",state=\"{}\",source=\"{}\"}} 1",
                    member.group,
                    member.name,
                    escape_label_value(&value),
                    if state & 2 != 0 { "on" } else { "off" },
                    source
                );
            }
        }
        let rounds = read(&self.spec_rounds);
        if rounds > 0 {
            let positions = read(&self.spec_positions) as usize;
            for (name, help, series) in [
                ("ignis_speculative_rounds_total", "Verify rounds run.", &self.spec_rounds),
                ("ignis_speculative_drafted_tokens_total", "Draft tokens verified.", &self.spec_drafted),
                ("ignis_speculative_accepted_tokens_total", "Draft tokens committed.", &self.spec_accepted),
            ] {
                declare(&mut out, name, "counter", help);
                let _ = writeln!(out, "{name} {}", read(series));
            }
            // GitHub #689: the rounds by round shape. The base shape is a load
            // of one shape's only one (an MTP or a Flash-Next load, DFlash2 at
            // 7 drafts or fewer), whose extended series stays at 0. GitHub
            // #719: each lane of a mixed round counts once as mixed, at neither
            // shape, as each lane's rounds count at the others; the series stays
            // at 0 where no load runs one. So the three series sum to
            // `ignis_speculative_rounds_total` and a share of them is a share
            // of lane-rounds (ADR 0106): counting a mixed round's lanes at
            // their own shapes would show no round as mixed. The per-position
            // families keep counting each lane's own drafts, an extended
            // lane's up to its window and a base lane's up to its own.
            let name = "ignis_speculative_shape_rounds_total";
            declare(
                &mut out,
                name,
                "counter",
                "Verify rounds run, counted on each lane's rounds, by round shape: base, extended or mixed (a lane of a round of both shapes).",
            );
            let extended = read(&self.spec_extended_rounds);
            let mixed = read(&self.spec_mixed_rounds);
            let _ = writeln!(out, "{name}{{shape=\"base\"}} {}", rounds.saturating_sub(extended).saturating_sub(mixed));
            let _ = writeln!(out, "{name}{{shape=\"extended\"}} {extended}");
            let _ = writeln!(out, "{name}{{shape=\"mixed\"}} {mixed}");
            // GitHub #690: and the rounds of two lanes or more whose lanes did
            // not all ask the same shape, at whichever shape they ran: 0 on a
            // load of one shape, where no lane asks.
            let name = "ignis_speculative_shape_split_rounds_total";
            declare(
                &mut out,
                name,
                "counter",
                "Verify rounds of two lanes or more some but not all of whose lanes asked the extended round shape.",
            );
            let _ = writeln!(out, "{name} {}", read(&self.spec_split_rounds));
            for (name, help, family) in [
                (
                    "ignis_speculative_position_drafted_total",
                    "Verify rounds that proposed a draft at the position.",
                    &self.spec_drafted_at,
                ),
                (
                    "ignis_speculative_position_accepted_total",
                    "Verify rounds that committed the draft at the position.",
                    &self.spec_accepted_at,
                ),
            ] {
                declare(&mut out, name, "counter", help);
                for (j, series) in family.iter().take(positions).enumerate() {
                    let _ = writeln!(out, "{name}{{position=\"{}\"}} {}", j + 1, read(series));
                }
            }
        }
        // GitHub #285: absent until the first call, for the decision
        // family's reason.
        if self.tokenize_calls.iter().map(read).sum::<u64>() > 0 {
            declare(
                &mut out,
                "ignis_tokenize_requests_total",
                "counter",
                "Calls to the counting routes, which never enter the scheduler, by route.",
            );
            for (route, series) in TokenizeRoute::ALL.iter().zip(&self.tokenize_calls) {
                let _ = writeln!(out, "ignis_tokenize_requests_total{{route=\"{}\"}} {}", route.label(), read(series));
            }
        }
        // GitHub #324: absent until an image job was admitted or ended, as
        // the counting routes' counter is.
        if read(&self.image_seen) > 0 {
            declare(&mut out, "ignis_image_jobs_total", "counter", "Image jobs ended, by outcome.");
            for outcome in ImageOutcome::ALL {
                let _ = writeln!(out, "ignis_image_jobs_total{{outcome=\"{}\"}} {}", outcome.label(), read(&self.image_jobs[outcome as usize]));
            }
            declare(&mut out, "ignis_image_images_total", "counter", "Images the image jobs made.");
            let _ = writeln!(out, "ignis_image_images_total {}", read(&self.image_images));
            self.image_duration.render(&mut out, "ignis_image_job_duration_seconds", "Image job duration from its turn to its last image, completed jobs only.");
            declare(
                &mut out,
                "ignis_image_job_phase_seconds_total",
                "counter",
                "Seconds the image jobs spent in each phase: waiting for their turn, encoding the condition, denoising, decoding.",
            );
            for (phase, series) in IMAGE_PHASES.iter().zip(&self.image_phase_ms) {
                let _ = writeln!(out, "ignis_image_job_phase_seconds_total{{phase=\"{phase}\"}} {}", decimal(read(series), THOUSANDTHS));
            }
            declare(&mut out, "ignis_image_queue_jobs", "gauge", "Image jobs waiting for their turn and running (at most one).");
            let _ = writeln!(out, "ignis_image_queue_jobs{{state=\"waiting\"}} {}", read(&self.image_waiting));
            let _ = writeln!(out, "ignis_image_queue_jobs{{state=\"running\"}} {}", read(&self.image_running));
        }
        // Spec speech/02: absent until the speech model was asked for a
        // transcription or set its gauges, as the image families are.
        if read(&self.speech_seen) > 0 {
            declare(&mut out, "ignis_speech_transcriptions_total", "counter", "Transcriptions ended, by executor and outcome.");
            for executor in SpeechExecutorLabel::ALL {
                for outcome in SpeechOutcome::ALL {
                    let series = executor as usize * SpeechOutcome::ALL.len() + outcome as usize;
                    let _ = writeln!(
                        out,
                        "ignis_speech_transcriptions_total{{executor=\"{}\",outcome=\"{}\"}} {}",
                        executor.label(),
                        outcome.label(),
                        read(&self.speech_total[series])
                    );
                }
            }
            declare(&mut out, "ignis_speech_audio_seconds_total", "counter", "Seconds of audio the completed transcriptions covered.");
            let _ = writeln!(out, "ignis_speech_audio_seconds_total {}", decimal(read(&self.speech_audio_ms), THOUSANDTHS));
            self.speech_wait.render(&mut out, "ignis_speech_commit_wait_seconds", "Wait from a transcription's commit (a batch request's last byte received) to its transcript, completed ones only.");
            declare(&mut out, "ignis_speech_sessions_open", "gauge", "Realtime transcription sessions open.");
            let _ = writeln!(out, "ignis_speech_sessions_open {}", read(&self.speech_sessions));
            declare(&mut out, "ignis_speech_queue_length", "gauge", "Batch transcriptions waiting behind the one running.");
            let _ = writeln!(out, "ignis_speech_queue_length {}", read(&self.speech_queue));
        }
        // GitHub #301, #302: last, so a 27B load's exposition is the same
        // bytes it was before Flash-Next.
        if read(&self.flash_next_loaded) == 1 {
            let reading = self.flash_next.load();
            render_expert_residency(
                &mut out, reading.classes, &reading.residency, &reading.slots_capacity, &reading.slots_in_use, reading.transfers,
            );
            render_expert_lending(&mut out, &reading.lending);
            render_ngram(&mut out, &reading.ngram);
            render_prefill_graphs(&mut out, &reading.prefill_graphs);
        }
        out
    }
}

/// Flash-Next's expert residency (spec flash-next/03, GitHub #301): the
/// families a Flash-Next load exports from the facts residency keeps
/// ([`ResidencyCounters`]) and its class pools' slot capacity and
/// occupancy (indexed by class slot, [`KClass::index`]). Fixed cardinality --
/// `class` takes the spellings of the load's `classes` (a projection and its
/// expert format: trellis's eight K classes, NVFP4's two), `phase`
/// `decode|prefill`, `state` `capacity|in_use` -- with zeros exported. Counters and gauges in their
/// own units, no ratio: a decode hit rate is `hits` over `hits + misses` of
/// `phase="decode"`. A 27B load has no expert cache and never renders these;
/// [`Metrics::render`] renders them for a Flash-Next load, from what the
/// telemetry consumer read. The kernels' wait is the device's own timing of
/// its demand copies and, rebalancing, of a decode round's relocation copy
/// (`stall_nanos`), rendered exactly in seconds; `transfers` counts the
/// extents rebalancing moved between the class pools (0 with it off).
pub fn render_expert_residency(
    out: &mut String,
    classes: ClassSet,
    counters: &ResidencyCounters,
    capacity: &[u32; KClass::COUNT],
    occupancy: &[u32; KClass::COUNT],
    transfers: u64,
) {
    for (name, help, series) in [
        (
            "ignis_expert_cache_hits_total",
            "Selected expert projections already resident in the VRAM expert cache, or staged for their layer, by K class and phase. A load whose cache holds every expert counts none: its slot tables are fixed and no residency step runs.",
            &counters.hits,
        ),
        (
            "ignis_expert_cache_misses_total",
            "Selected expert projections copied in from the pinned host pool by their own step, by K class and phase.",
            &counters.misses,
        ),
    ] {
        declare(out, name, "counter", help);
        for &class in classes.classes() {
            for phase in Phase::ALL {
                let _ = writeln!(
                    out,
                    "{name}{{class=\"{}\",phase=\"{}\"}} {}",
                    class.as_str(),
                    phase.as_str(),
                    series[class.index()][phase.index()]
                );
            }
        }
    }
    for (name, help, value) in [
        (
            "ignis_expert_prefetches_issued_total",
            "Expert projections copied ahead for the next layer by the router lookahead.",
            counters.prefetch_issued,
        ),
        (
            "ignis_expert_prefetches_used_total",
            "Prefetched expert projections at their first use, whenever it comes.",
            counters.prefetch_used,
        ),
    ] {
        declare(out, name, "counter", help);
        let _ = writeln!(out, "{name} {value}");
    }
    declare(
        out,
        "ignis_expert_bytes_moved_total",
        "counter",
        "Bytes of expert projections copied host-to-device, misses and prefetches, by phase.",
    );
    for phase in Phase::ALL {
        let _ = writeln!(
            out,
            "ignis_expert_bytes_moved_total{{phase=\"{}\"}} {}",
            phase.as_str(),
            counters.bytes_moved[phase.index()]
        );
    }
    declare(
        out,
        "ignis_expert_residency_stall_seconds_total",
        "counter",
        "Device time the expert kernels waited on their step's demand copies (the misses), while rebalancing on a decode round's relocation copy (the experts an extent held when it moved), and while lending on a hand-back's copy of the experts in the lent staging ring, in the prefill phase, before the prefill or image encode it precedes; by phase. A step with none of them adds nothing.",
    );
    for phase in Phase::ALL {
        let _ = writeln!(
            out,
            "ignis_expert_residency_stall_seconds_total{{phase=\"{}\"}} {}",
            phase.as_str(),
            decimal(counters.stall_nanos[phase.index()], 1_000_000_000)
        );
    }
    declare(
        out,
        "ignis_expert_cache_slots",
        "gauge",
        "VRAM expert cache LRU slots per K class: capacity (the split made at load, which rebalancing moves between classes as the traffic does, the staging ring's lent slots among them while lent), and in use. A pinned hot set's slots are not among them (the load's ignis.runtime.flash_next_pinned_experts event names them).",
    );
    for &class in classes.classes() {
        for (state, slots) in [("capacity", capacity), ("in_use", occupancy)] {
            let _ = writeln!(
                out,
                "ignis_expert_cache_slots{{class=\"{}\",state=\"{state}\"}} {}",
                class.as_str(),
                slots[class.index()]
            );
        }
    }
    declare(
        out,
        "ignis_expert_cache_transfers_total",
        "counter",
        "Extents of the VRAM expert cache rebalancing moved from one K class's pool (the donor) to another's (the recipient), at most one a check; 0 while the cache keeps the split made at load.",
    );
    let _ = writeln!(out, "ignis_expert_cache_transfers_total {transfers}");
}

/// Flash-Next's prefill staging ring lent to the expert cache between
/// prefills (`vram.expert_lend`): the bytes lent now, the lends and
/// hand-backs, and what the hand-backs evicted and copied. Zeros on a load
/// that lends nothing; a 27B load never renders these.
pub fn render_expert_lending(out: &mut String, lending: &LendingCounters) {
    declare(
        out,
        "ignis_expert_cache_lent_bytes",
        "gauge",
        "Bytes of the VRAM expert cache's LRU slots lent from the prefill staging ring now, inside ignis_expert_cache_slots{state=\"capacity\"}: 0 while a prefill or an image encode holds the ring.",
    );
    let _ = writeln!(out, "ignis_expert_cache_lent_bytes {}", lending.lent_bytes);
    for (name, help, value) in [
        ("ignis_expert_cache_lends_total", "Times the prefill staging ring was lent to the VRAM expert cache.", lending.lends),
        (
            "ignis_expert_cache_hand_backs_total",
            "Times the VRAM expert cache handed the lent staging ring back, before a prefill or an image encode.",
            lending.hand_backs,
        ),
        (
            "ignis_expert_cache_hand_back_evictions_total",
            "Expert projections the hand-backs evicted: each K class's coldest beyond its own slots.",
            lending.hand_back_evicted,
        ),
        (
            "ignis_expert_cache_hand_back_relocated_bytes_total",
            "Bytes of expert projections the hand-backs copied out of the staging ring into their classes' own slots, VRAM to VRAM.",
            lending.relocated_bytes,
        ),
    ] {
        declare(out, name, "counter", help);
        let _ = writeln!(out, "{name} {value}");
    }
}

/// Flash-Next's n-gram rows (spec flash-next/04, GitHub #302): the rows its
/// steps staged, by where they came from -- the RAM hot-row cache, or the
/// artifact file -- and the reads issued to the file with their bytes. Fixed
/// cardinality, zeros exported; a hot-row hit rate is `source="hot"` over the
/// sum. A 27B load has no n-gram table and never renders these.
pub fn render_ngram(out: &mut String, counters: &NgramCounters) {
    declare(
        out,
        "ignis_ngram_rows_total",
        "counter",
        "N-gram embedding rows staged for prefill spans and decode rounds, by source: the RAM hot-row cache or the artifact file.",
    );
    for (source, rows) in [("hot", counters.hot_rows), ("file", counters.file_rows)] {
        let _ = writeln!(out, "ignis_ngram_rows_total{{source=\"{source}\"}} {rows}");
    }
    for (name, help, value) in [
        (
            "ignis_ngram_reads_total",
            "Reads issued to the artifact file for n-gram rows the hot-row cache did not hold.",
            counters.reads,
        ),
        (
            "ignis_ngram_read_bytes_total",
            "Bytes of the n-gram reads issued to the artifact file.",
            counters.read_bytes,
        ),
    ] {
        declare(out, name, "counter", help);
        let _ = writeln!(out, "{name} {value}");
    }
}

/// A Flash-Next load's prompt chunk graphs (GitHub #878, #951;
/// `kernel/src/flash_next/prefill_graph.h`): the chunks by how their forward
/// ran, the graphs that failed, the execs instantiated and updated, the
/// host's time taking them, before each launch and ahead of it, the execs
/// readied ahead by outcome, and the execs' memory. Fixed cardinality, zeros
/// exported; a 27B load never renders these.
pub fn render_prefill_graphs(out: &mut String, graphs: &PrefillGraphCounters) {
    declare(
        out,
        "ignis_prefill_chunks_total",
        "counter",
        "Prompt chunks of a Flash-Next load's prefill, by how their forward ran: as one captured graph, or launched kernel by kernel (a chunk of a shape no kept exec has, with an image or a rope shift, one a DFlash2 drafter's window keeps rows of, or once a graph failed).",
    );
    for (way, chunks) in [("graphed", graphs.graphed), ("eager", graphs.eager)] {
        let _ = writeln!(out, "ignis_prefill_chunks_total{{way=\"{way}\"}} {chunks}");
    }
    declare(
        out,
        "ignis_prefill_graph_failures_total",
        "counter",
        "Prompt chunks whose graph failed: each ran eagerly, and the load's later chunks run eagerly too (ignis.runtime.prefill_graphs_off).",
    );
    let _ = writeln!(out, "ignis_prefill_graph_failures_total {}", graphs.failed);
    declare(
        out,
        "ignis_prefill_graph_execs_total",
        "counter",
        "Prompt chunk graph execs instantiated from a chunk's capture, or updated in place from it (an exec kept per shape).",
    );
    for (how, execs) in [("instantiated", graphs.instantiated), ("updated", graphs.updated)] {
        let _ = writeln!(out, "ignis_prefill_graph_execs_total{{how=\"{how}\"}} {execs}");
    }
    declare(
        out,
        "ignis_prefill_graph_host_seconds_total",
        "counter",
        "Host time taking a prompt chunk's graph, by part: before its launch, with nothing of the chunk on the card meanwhile, capturing its forward, updating its shape's exec in place, instantiating one; and ahead, readying the next chunk's exec (capture, update or instantiation, upload) while the card runs the chunk before it.",
    );
    for (part, nanos) in [
        ("capture", graphs.capture_nanos),
        ("update", graphs.update_nanos),
        ("instantiate", graphs.instantiate_nanos),
        ("ahead", graphs.ahead_nanos),
    ] {
        let _ = writeln!(out, "ignis_prefill_graph_host_seconds_total{{part=\"{part}\"}} {}", decimal(nanos, 1_000_000_000));
    }
    declare(
        out,
        "ignis_prefill_graph_ahead_total",
        "counter",
        "Prompt chunk graph execs readied ahead, while the card ran the chunk before theirs, by outcome: launched by the next chunk with no capture of its own, or missed (another call came first).",
    );
    for (outcome, execs) in [("launched", graphs.ahead), ("missed", graphs.ahead_missed)] {
        let _ = writeln!(out, "ignis_prefill_graph_ahead_total{{outcome=\"{outcome}\"}} {execs}");
    }
    declare(
        out,
        "ignis_prefill_graph_exec_bytes",
        "gauge",
        "Device memory of the prompt chunk graph execs: what the kept ones are planned to take, their nodes at vram.prefill_graph_node_bytes each and vram.prefill_graph_margin_bytes once, now and at the most since the load, held within the VRAM plan's prefill_graphs line unless one alone passes it.",
    );
    for (at, bytes) in [("now", graphs.exec_bytes), ("peak", graphs.peak_exec_bytes)] {
        let _ = writeln!(out, "ignis_prefill_graph_exec_bytes{{at=\"{at}\"}} {bytes}");
    }
}

/// A metric's `HELP` and `TYPE` lines.
fn declare(out: &mut String, name: &str, kind: &str, help: &str) {
    let _ = writeln!(out, "# HELP {name} {help}");
    let _ = writeln!(out, "# TYPE {name} {kind}");
}

/// A label value escaped for the text format: backslash, double quote and
/// line feed.
/// A speed option's state as one atomic holds it (GitHub #886): bit 0 the
/// model takes it, bit 1 its value is the option's faster one, and from bit 8
/// its source's place in [`crate::config::source::Source::ALL`].
fn speed_option_state(option: &crate::config::speed_options::OptionState) -> u64 {
    let source = crate::config::source::Source::ALL.iter().position(|source| source.as_str() == option.source).unwrap_or(0);
    1 | u64::from(option.on) << 1 | (source as u64) << 8
}

/// A speed option's value as one atomic holds it: its bytes, at most eight
/// (an option's values are short names: `fp8`, `bf16`, `true`, `false`).
fn speed_option_value(value: &str) -> u64 {
    debug_assert!(value.len() <= 8, "a speed option's value fits eight bytes: {value}");
    let mut bytes = [0u8; 8];
    let len = value.len().min(8);
    bytes[..len].copy_from_slice(&value.as_bytes()[..len]);
    u64::from_le_bytes(bytes)
}

fn escape_label_value(value: &str) -> String {
    value.replace('\\', r"\\").replace('"', "\\\"").replace('\n', r"\n")
}

/// `GET path` over `metrics`: `/metrics` for the metrics listener,
/// `/ui/metrics` for the Playground's copy on the API listener.
pub fn router<S>(path: &str, metrics: Arc<Metrics>) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    Router::new().route(
        path,
        get(move || async move { ([(header::CONTENT_TYPE, CONTENT_TYPE)], metrics.render()) }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sample lines of `text`: `(name, labels, value)`, comments skipped.
    fn samples(text: &str) -> Vec<(String, String, String)> {
        text.lines()
            .filter(|line| !line.starts_with('#') && !line.is_empty())
            .map(|line| {
                let (series, value) = line.rsplit_once(' ').expect("`series value`");
                let (name, labels) = match series.split_once('{') {
                    Some((name, labels)) => (name, labels.trim_end_matches('}')),
                    None => (series, ""),
                };
                (name.to_owned(), labels.to_owned(), value.to_owned())
            })
            .collect()
    }

    fn value(text: &str, name: &str, labels: &str) -> String {
        samples(text)
            .into_iter()
            .find(|(n, l, _)| n == name && l == labels)
            .unwrap_or_else(|| panic!("no `{name}{{{labels}}}` in:\n{text}"))
            .2
    }

    #[test]
    fn every_metric_is_declared_once_with_help_and_type_before_its_samples() {
        declared_once(&Metrics::new().render(), &[]);
        // And the decision family, which only exists once a decision has
        // been served (GitHub #241) — its declarations have to be as
        // well-formed as the ones that are always there.
        let served = Metrics::new();
        served.record_decision(Primitive::Choice, Some(0.998));
        declared_once(
            &served.render(),
            &[("ignis_decisions_total", "counter"), ("ignis_decision_answer_mass", "histogram")],
        );
        // And the locate family (GitHub #278), on the same terms.
        let located = Metrics::new();
        located.record_locate(Kind::Prose, Method::Shortlist, Compression::None, LocateFound::False);
        declared_once(&located.render(), &[("ignis_locates_total", "counter")]);
        // And the follower steps (GitHub #1025), on the same terms.
        let followed = Metrics::new();
        followed.record_follower_step(FollowerStep::Found, FollowerPrefix::Claimed);
        declared_once(&followed.render(), &[("ignis_decide_follower_steps_total", "counter")]);
        // And the forced-close counter (spec server/08), on the same terms.
        let forced = Metrics::new();
        forced.record_thinking_forced_close();
        declared_once(&forced.render(), &[("ignis_thinking_forced_closes_total", "counter")]);
        // And the loop guard's family (GitHub #330), once it watched a request.
        let guarded = Metrics::new();
        guarded.record_loop_guard_watched();
        declared_once(
            &guarded.render(),
            &[
                ("ignis_loop_guard_watched_requests_total", "counter"),
                ("ignis_loop_guard_looped_requests_total", "counter"),
                ("ignis_loop_guard_loops_total", "counter"),
                ("ignis_loop_guard_rewound_tokens_total", "counter"),
                ("ignis_loop_guard_min_ratio", "histogram"),
            ],
        );
        // And the counting routes' counter (GitHub #285).
        let counted = Metrics::new();
        counted.record_tokenize(TokenizeRoute::Tokenize);
        declared_once(&counted.render(), &[("ignis_tokenize_requests_total", "counter")]);
        // And the image families (GitHub #324).
        let imaged = Metrics::new();
        imaged.set_image_queue(0, 0);
        declared_once(
            &imaged.render(),
            &[
                ("ignis_image_jobs_total", "counter"),
                ("ignis_image_images_total", "counter"),
                ("ignis_image_job_duration_seconds", "histogram"),
                ("ignis_image_job_phase_seconds_total", "counter"),
                ("ignis_image_queue_jobs", "gauge"),
            ],
        );
    }

    /// GitHub #324: the image families are absent from a text server, then
    /// a job moves its outcome, its images, its phases and (completed) its
    /// duration, and the queue gauge reads what was last set.
    #[test]
    fn the_image_families_are_absent_until_a_job_and_count_its_outcome_images_and_phases() {
        use std::time::Duration;
        let metrics = Metrics::new();
        assert!(!metrics.render().contains("ignis_image_"));
        let ms = Duration::from_millis;
        metrics.record_image_job(&ImageJobEnd { outcome: ImageOutcome::Completed, images: 2, phases: [ms(500), ms(100), ms(2_000), ms(400)], ran: ms(2_700) });
        metrics.record_image_job(&ImageJobEnd { outcome: ImageOutcome::Cancelled, images: 1, phases: [ms(0), ms(100), ms(1_000), ms(0)], ran: ms(1_200) });
        metrics.set_image_queue(3, 1);
        let text = metrics.render();
        assert_eq!(value(&text, "ignis_image_jobs_total", "outcome=\"completed\""), "1", "{text}");
        assert_eq!(value(&text, "ignis_image_jobs_total", "outcome=\"cancelled\""), "1", "{text}");
        assert_eq!(value(&text, "ignis_image_jobs_total", "outcome=\"failed\""), "0", "{text}");
        assert_eq!(value(&text, "ignis_image_images_total", ""), "3", "{text}");
        assert_eq!(value(&text, "ignis_image_job_phase_seconds_total", "phase=\"queued\""), "0.5", "{text}");
        assert_eq!(value(&text, "ignis_image_job_phase_seconds_total", "phase=\"denoising\""), "3", "{text}");
        assert_eq!(value(&text, "ignis_image_job_duration_seconds_count", ""), "1", "only the completed job: {text}");
        assert_eq!(value(&text, "ignis_image_job_duration_seconds_sum", ""), "2.7", "{text}");
        assert_eq!(value(&text, "ignis_image_queue_jobs", "state=\"waiting\""), "3", "{text}");
        assert_eq!(value(&text, "ignis_image_queue_jobs", "state=\"running\""), "1", "{text}");
    }

    /// GitHub #285: absent until a counting route is called, then both routes
    /// have a series and a call moves exactly its own.
    #[test]
    fn the_tokenize_counter_is_absent_until_a_call_and_counts_by_route() {
        let metrics = Metrics::new();
        assert!(!metrics.render().contains("ignis_tokenize_requests_total"));
        metrics.record_tokenize(TokenizeRoute::Tokenize);
        metrics.record_tokenize(TokenizeRoute::Tokenize);
        let text = metrics.render();
        assert_eq!(value(&text, "ignis_tokenize_requests_total", "route=\"tokenize\""), "2", "{text}");
        assert_eq!(value(&text, "ignis_tokenize_requests_total", "route=\"detokenize\""), "0", "{text}");
    }

    /// GitHub #278: `ignis_locates_total` is absent until the first `locate`,
    /// then every route the endpoint serves has its series, and a locate
    /// moves exactly its own.
    #[test]
    fn the_locate_counter_is_absent_until_a_locate_and_counts_by_route() {
        let metrics = Metrics::new();
        assert!(!metrics.render().contains("ignis_locates_total"));
        metrics.record_locate(Kind::Log, Method::Shortlist, Compression::TemplateFold, LocateFound::True);
        metrics.record_locate(Kind::Log, Method::Shortlist, Compression::TemplateFold, LocateFound::True);
        metrics.record_locate(Kind::Records, Method::Vote, Compression::None, LocateFound::Unmeasured);
        let text = metrics.render();
        let series: Vec<&str> = text.lines().filter(|line| line.starts_with("ignis_locates_total{")).collect();
        assert_eq!(series.len(), LOCATE_SERIES.len(), "{text}");
        assert!(text.contains(
            "ignis_locates_total{kind=\"log\",method=\"shortlist\",compression=\"template_fold\",found=\"true\"} 2"
        ));
        assert!(text.contains("ignis_locates_total{kind=\"records\",method=\"vote\",compression=\"none\",found=\"unmeasured\"} 1"));
        assert!(text.contains("ignis_locates_total{kind=\"prose\",method=\"shortlist\",compression=\"none\",found=\"false\"} 0"));
    }

    /// `ignis_locates_total` has the series the calibrated files can move and
    /// no other: each route's by whether it reads `found`, and the head
    /// vote's, over a text read whole.
    #[test]
    fn the_locate_series_are_the_ones_the_calibrated_files_can_move() {
        let mut moved = Vec::new();
        for artifact in ignis_core::locate::calibrated_artifacts() {
            let file = ignis_core::locate::calibration(artifact).unwrap();
            for (kind, compression, route) in file.routes.served() {
                let found: &[LocateFound] = if route.finds() { &[LocateFound::True, LocateFound::False] } else { &[LocateFound::Unmeasured] };
                moved.extend(found.iter().map(|&found| (kind, Method::Shortlist, compression, found)));
                if file.vote && compression == Compression::None {
                    moved.push((kind, Method::Vote, compression, LocateFound::Unmeasured));
                }
            }
        }
        for series in LOCATE_SERIES {
            assert!(moved.contains(&series), "{series:?} can never move");
        }
        for series in moved {
            assert!(LOCATE_SERIES.contains(&series), "{series:?} has no series");
        }
    }

    /// GitHub #307: the speculative family is absent until a request that
    /// ran verify rounds ends, then sums the requests' counters.
    #[test]
    fn the_speculative_counters_sum_the_requests_verify_rounds() {
        let metrics = Metrics::new();
        assert!(!metrics.render().contains("ignis_speculative_rounds_total"));
        let spec = ignis_core::types::SpecCounters::round(3, 2) + ignis_core::types::SpecCounters::round(3, 0);
        metrics.record_speculation(&spec);
        metrics.record_speculation(&ignis_core::types::SpecCounters::round(1, 1));
        let text = metrics.render();
        declared_once(
            &text,
            &[
                ("ignis_speculative_rounds_total", "counter"),
                ("ignis_speculative_drafted_tokens_total", "counter"),
                ("ignis_speculative_accepted_tokens_total", "counter"),
                ("ignis_speculative_position_drafted_total", "counter"),
                ("ignis_speculative_position_accepted_total", "counter"),
            ],
        );
        assert_eq!(value(&text, "ignis_speculative_rounds_total", ""), "3");
        assert_eq!(value(&text, "ignis_speculative_drafted_tokens_total", ""), "7");
        assert_eq!(value(&text, "ignis_speculative_accepted_tokens_total", ""), "3");
        assert_eq!(value(&text, "ignis_speculative_position_drafted_total", "position=\"1\""), "3");
        assert_eq!(value(&text, "ignis_speculative_position_accepted_total", "position=\"1\""), "2");
        assert_eq!(value(&text, "ignis_speculative_position_accepted_total", "position=\"2\""), "1");
        assert_eq!(value(&text, "ignis_speculative_position_drafted_total", "position=\"3\""), "2");
        // GitHub #689: every round at the base shape here.
        declared_once(&text, &[("ignis_speculative_shape_rounds_total", "counter")]);
        assert_eq!(value(&text, "ignis_speculative_shape_rounds_total", "shape=\"base\""), "3");
        assert_eq!(value(&text, "ignis_speculative_shape_rounds_total", "shape=\"extended\""), "0");
    }

    /// GitHub #815: which drafter the loaded model runs, the 27B's or
    /// Qwen4-35B-A3B's, either of each: a gauge of 1 under its name from the
    /// load, beside the counters of its accepted drafts, and absent on a load
    /// that drafts with none and once the model is unloaded.
    #[test]
    fn the_drafter_the_load_runs_is_named_from_the_load_on() {
        use ignis_core::SpeculativeBackend;
        let metrics = Metrics::new();
        assert!(!metrics.render().contains("ignis_speculative_drafter_info"));
        for (drafter, name) in [(SpeculativeBackend::Dflash2, "dflash2"), (SpeculativeBackend::Mtp, "mtp")] {
            metrics.set_load_reservations(LoadReservations { drafter: Some(drafter), ..LoadReservations::none() });
            let text = metrics.render();
            declared_once(&text, &[("ignis_speculative_drafter_info", "gauge")]);
            assert_eq!(value(&text, "ignis_speculative_drafter_info", &format!("drafter=\"{name}\"")), "1");
            assert_eq!(text.lines().filter(|line| line.starts_with("ignis_speculative_drafter_info{")).count(), 1, "{text}");
        }
        // GitHub #870: a drafter that is a file of its own names the file by the hash its identity holds.
        let file = ignis_core::ArtifactHash::from_bytes([0xAB; 32]);
        metrics.set_load_reservations(LoadReservations {
            drafter: Some(SpeculativeBackend::Dflash2),
            drafter_file: Some(file),
            ..LoadReservations::none()
        });
        let text = metrics.render();
        assert_eq!(value(&text, "ignis_speculative_drafter_info", &format!("drafter=\"dflash2\",file=\"{file}\"")), "1");
        metrics.set_load_reservations(LoadReservations::none());
        assert!(!metrics.render().contains("ignis_speculative_drafter_info"), "a load that drafts with none");
        metrics.set_load_reservations(LoadReservations { drafter: Some(SpeculativeBackend::Dflash2), ..LoadReservations::none() });
        metrics.set_unloaded();
        assert!(!metrics.render().contains("ignis_speculative_drafter_info"), "nothing loaded");
    }

    /// GitHub #886: the speed options on the loaded model, from its load:
    /// the switch on every text model's load, and each option the model
    /// takes with its value, its state and its source; neither before a load
    /// said them nor once the model is unloaded.
    #[test]
    fn the_speed_options_are_said_from_the_load_on() {
        use crate::config::speed_options::SpeedOptions;
        use ignis_core::compute::ModelFamily;
        let metrics = Metrics::new();
        let said = |text: &str| text.contains("ignis_speed_options_switch") || text.contains("ignis_speed_option_info");
        assert!(!said(&metrics.render()));
        let qwen4 = SpeedOptions::switched_on(ModelFamily::Qwen4_35bA3b);
        metrics.set_load_reservations(LoadReservations { speed_options: qwen4, ..LoadReservations::none() });
        let text = metrics.render();
        declared_once(&text, &[("ignis_speed_options_switch", "gauge"), ("ignis_speed_option_info", "gauge")]);
        assert!(text.contains("\nignis_speed_options_switch 1\n"), "{text}");
        let series = "option=\"model.prefill_dense_activations\",value=\"fp8\",state=\"on\",source=\"speed_options\"";
        assert_eq!(value(&text, "ignis_speed_option_info", series), "1");
        let the_27b = SpeedOptions { family: Some(ModelFamily::Qwen38_27b), switch: false, options: Vec::new() };
        metrics.set_load_reservations(LoadReservations { speed_options: the_27b, ..LoadReservations::none() });
        let text = metrics.render();
        assert!(text.contains("\nignis_speed_options_switch 0\n") && !text.contains("ignis_speed_option_info"), "a model that takes none: {text}");
        metrics.set_unloaded();
        assert!(!said(&metrics.render()), "nothing loaded");
    }

    /// GitHub #689: a load of two round shapes counts its rounds per shape,
    /// and drafted and accepted tokens per position up to its window: two
    /// requests, one of an extended round that took 12 of 15 drafts and a
    /// base round that took all 7, one of a base round that took 2.
    #[test]
    fn a_two_shape_loads_rounds_count_by_shape_and_its_drafts_by_position_to_its_window() {
        use ignis_core::types::SpecCounters;
        use ignis_core::{Speculation, SpeculativeBackend};
        let metrics = Metrics::new();
        let draft_positions = Speculation::new(SpeculativeBackend::Dflash2, 15).unwrap().draft_positions();
        metrics.set_load_reservations(LoadReservations { draft_positions, ..LoadReservations::none() });
        metrics.record_speculation(&(SpecCounters::round(15, 12).at_shape(true) + SpecCounters::round(7, 7).at_shape(false)));
        metrics.record_speculation(&SpecCounters::round(7, 2).at_shape(false));
        let text = metrics.render();
        assert_eq!(value(&text, "ignis_speculative_rounds_total", ""), "3");
        assert_eq!(value(&text, "ignis_speculative_shape_rounds_total", "shape=\"base\""), "2");
        assert_eq!(value(&text, "ignis_speculative_shape_rounds_total", "shape=\"extended\""), "1");
        let at = |family: &str, position: u32| value(&text, family, &format!("position=\"{position}\""));
        let drafted = "ignis_speculative_position_drafted_total";
        let accepted = "ignis_speculative_position_accepted_total";
        for (position, want_drafted, want_accepted) in [(1, "3", "3"), (3, "3", "2"), (7, "3", "2"), (8, "1", "1"), (12, "1", "1"), (13, "1", "0"), (15, "1", "0")] {
            assert_eq!((at(drafted, position), at(accepted, position)), (want_drafted.to_owned(), want_accepted.to_owned()), "position {position}");
        }
        assert_eq!(text.lines().filter(|line| line.starts_with("ignis_speculative_position_drafted_total{")).count(), 15);
        // GitHub #690: none of those rounds split its lanes' asks.
        declared_once(&text, &[("ignis_speculative_shape_split_rounds_total", "counter")]);
        assert_eq!(value(&text, "ignis_speculative_shape_split_rounds_total", ""), "0");
    }

    /// GitHub #719 (spec #711): a mixed round counts as `shape="mixed"`, not
    /// as base and extended, beside the uniform rounds counted as before; its
    /// lanes' drafted and accepted counts per position stay each lane's own,
    /// the extended lane's to its window and the base lane's to its.
    #[test]
    fn a_mixed_rounds_lanes_count_as_mixed_and_their_drafts_by_position_each_at_its_own_shape() {
        use ignis_core::types::SpecCounters;
        use ignis_core::{Speculation, SpeculativeBackend};
        let metrics = Metrics::new();
        let draft_positions = Speculation::new(SpeculativeBackend::Dflash2, 15).unwrap().draft_positions();
        metrics.set_load_reservations(LoadReservations { draft_positions, ..LoadReservations::none() });
        // One request: an extended round, a base round, and a mixed round of
        // its extended lane (15 drafts, 12 taken) beside a base lane (7, 7).
        metrics.record_speculation(
            &(SpecCounters::round(15, 15).at_shape(true)
                + SpecCounters::round(7, 7).at_shape(false)
                + SpecCounters::round(15, 12).in_mixed_round(true)
                + SpecCounters::round(7, 7).in_mixed_round(true)),
        );
        let text = metrics.render();
        declared_once(&text, &[("ignis_speculative_shape_rounds_total", "counter")]);
        assert_eq!(value(&text, "ignis_speculative_rounds_total", ""), "4");
        let shape = |name: &str| value(&text, "ignis_speculative_shape_rounds_total", &format!("shape=\"{name}\""));
        assert_eq!((shape("base"), shape("extended"), shape("mixed")), ("1".to_owned(), "1".to_owned(), "2".to_owned()));
        let at = |family: &str, position: u32| value(&text, family, &format!("position=\"{position}\""));
        let drafted = "ignis_speculative_position_drafted_total";
        let accepted = "ignis_speculative_position_accepted_total";
        for (position, want_drafted, want_accepted) in [(1, "4", "4"), (7, "4", "4"), (8, "2", "2"), (12, "2", "2"), (13, "2", "1"), (15, "2", "1")] {
            assert_eq!((at(drafted, position), at(accepted, position)), (want_drafted.to_owned(), want_accepted.to_owned()), "position {position}");
        }
    }

    /// GitHub #690: the rounds of two lanes or more whose lanes did not all
    /// ask the extended shape count apart, whichever shape they ran at, beside
    /// the rounds by shape: a two-lane pair's three rounds, two of them with
    /// one lane asking (one run extended, one at the base shape), one with
    /// both, counted on each lane's request as every round is; a lone lane
    /// that asked never splits.
    #[test]
    fn a_two_shape_loads_split_rounds_count_where_its_lanes_asked_apart() {
        use ignis_core::types::{splits_shape_asks, SpecCounters};
        for (lanes, asking, split) in [(1, 0, false), (1, 1, false), (2, 0, false), (2, 1, true), (2, 2, false), (4, 3, true), (4, 4, false)] {
            assert_eq!(splits_shape_asks(lanes, asking), split, "{asking} of {lanes} lanes asking");
        }
        let metrics = Metrics::new();
        let round = |extended: bool, asking: u32| {
            SpecCounters::round(15, 9).at_shape(extended).in_split_round(splits_shape_asks(2, asking))
        };
        let lane = round(true, 1) + round(false, 1) + round(true, 2);
        metrics.record_speculation(&lane);
        metrics.record_speculation(&lane);
        metrics.record_speculation(&SpecCounters::round(15, 15).at_shape(true).in_split_round(splits_shape_asks(1, 1)));
        let text = metrics.render();
        declared_once(&text, &[("ignis_speculative_shape_split_rounds_total", "counter")]);
        assert_eq!(value(&text, "ignis_speculative_rounds_total", ""), "7");
        assert_eq!(value(&text, "ignis_speculative_shape_rounds_total", "shape=\"extended\""), "5");
        assert_eq!(value(&text, "ignis_speculative_shape_split_rounds_total", ""), "4");
    }

    /// GitHub #685: the per-position families print the draft positions the
    /// loads report, each sized by its own window. A DFlash2 load, the 27B's
    /// MTP load and a Flash-Next load each print the seven positions every
    /// load printed while one cap bounded every drafter, whatever their
    /// window; an unload takes none away, and a projection no load described
    /// prints the same seven.
    #[test]
    fn the_position_families_print_the_draft_positions_each_load_reports() {
        use ignis_core::{Speculation, SpeculativeBackend, speculation::FlashNextSpeculation};
        let printed = |metrics: &Metrics| {
            let text = metrics.render();
            ["ignis_speculative_position_drafted_total{", "ignis_speculative_position_accepted_total{"]
                .map(|family| text.lines().filter(|line| line.starts_with(family)).count())
        };
        let loads = [
            ("dflash2 at 7", Speculation::new(SpeculativeBackend::Dflash2, 7).unwrap().draft_positions()),
            ("dflash2 at 3", Speculation::new(SpeculativeBackend::Dflash2, 3).unwrap().draft_positions()),
            ("the 27B's mtp at 7", Speculation::new(SpeculativeBackend::Mtp, 7).unwrap().draft_positions()),
            ("flash-next's mtp at 2", FlashNextSpeculation::new(SpeculativeBackend::Mtp, 2, 0).unwrap().draft_positions()),
        ];
        for (load, draft_positions) in loads {
            let metrics = Metrics::new();
            metrics.set_load_reservations(LoadReservations { draft_positions, ..LoadReservations::none() });
            metrics.record_speculation(&ignis_core::types::SpecCounters::round(2, 1));
            assert_eq!(printed(&metrics), [7, 7], "{load}");
            metrics.set_unloaded();
            assert_eq!(printed(&metrics), [7, 7], "{load}, unloaded");
        }
        let undescribed = Metrics::new();
        undescribed.record_speculation(&ignis_core::types::SpecCounters::round(2, 1));
        assert_eq!(printed(&undescribed), [7, 7], "no load described");
    }

    /// A load's reservations with nothing in them but KV-disk's budget.
    fn with_disk(kv_disk_bytes: Option<u64>) -> LoadReservations {
        LoadReservations {
            lines: ignis_core::VramLines::default(),
            budget_bytes: 0,
            kv_pool_pages: 0,
            kv_page_bytes: 0,
            residency_bytes: 0,
            expert_cache_bytes: 0,
            condition_budget_bytes: 0,
            kv_ram_arena_bytes: 0,
            retained_slots: 0,
            retained_host_slots: 0,
            retained_host_bytes: 0,
            kv_disk_bytes,
            flash_next: None,
            draft_positions: 0,
            drafter: None,
            drafter_file: None,
            speed_options: Default::default(),
        }
    }

    /// Spec vram-budget/03 AC 38: on a load with KV-disk, its three families
    /// and the retained families' `tier="disk"` rows render from the first
    /// scrape, zeros included; on a load without it, none of them ever does.
    #[test]
    fn the_disk_tier_renders_from_the_first_scrape_only_on_a_load_that_has_it() {
        let without = Metrics::new();
        without.set_load_reservations(with_disk(None));
        let text = without.render();
        assert!(!text.contains("ignis_kv_disk_"), "{text}");
        assert!(!text.contains("tier=\"disk\""), "{text}");

        let with = Metrics::new();
        with.set_load_reservations(with_disk(Some(16 << 30)));
        let text = with.render();
        declared_once(
            &text,
            &[
                ("ignis_kv_disk_bytes", "gauge"),
                ("ignis_kv_disk_spills_total", "counter"),
                ("ignis_kv_disk_failures_total", "counter"),
            ],
        );
        assert_eq!(value(&text, "ignis_kv_disk_bytes", "state=\"capacity\""), "17179869184");
        assert_eq!(value(&text, "ignis_kv_disk_bytes", "state=\"used\""), "0");
        for from in ["device", "kv_ram"] {
            assert_eq!(value(&text, "ignis_kv_disk_spills_total", &format!("from=\"{from}\"")), "0");
        }
        for op in ["write", "read"] {
            assert_eq!(value(&text, "ignis_kv_disk_failures_total", &format!("op=\"{op}\"")), "0");
        }
        for name in [
            "ignis_retained_reused_tokens_total",
            "ignis_retained_state_hits_total",
            "ignis_retained_state_misses_total",
            "ignis_retained_state_spills_total",
            "ignis_retained_state_discards_total",
            "ignis_retained_state_restores_total",
        ] {
            for kind in ["checkpoint", "prefix"] {
                assert_eq!(value(&text, name, &format!("tier=\"disk\",kind=\"{kind}\"")), "0", "{name}");
            }
        }

        with.record_retained_state(RetainedStateOperation::Spill, ReuseSource::Disk, RetainedKind::Checkpoint);
        with.record_retained_reused(ReuseSource::Disk, RetainedKind::Checkpoint, 9000);
        with.set_occupancy(ignis_core::Occupancy {
            kv_used_pages: 0,
            kv_pool_pages: 0,
            kv_ram_used_bytes: 0,
            kv_disk_used_bytes: 5 << 30,
        });
        let text = with.render();
        assert_eq!(value(&text, "ignis_retained_state_spills_total", "tier=\"disk\",kind=\"checkpoint\""), "1");
        assert_eq!(value(&text, "ignis_retained_reused_tokens_total", "tier=\"disk\",kind=\"checkpoint\""), "9000");
        assert_eq!(value(&text, "ignis_kv_disk_bytes", "state=\"used\""), "5368709120");
    }

    #[test]
    fn structured_output_is_absent_until_a_request_held_to_a_grammar_ends() {
        use crate::telemetry::StructuredSummary;
        let metrics = Metrics::new();
        assert!(!metrics.render().contains("ignis_structured_"));
        metrics.record_structured(&StructuredSummary {
            kind: StructuredKind::JsonObject,
            misses: 3,
            repair_micros: vec![40, 300, 2_000],
        });
        let text = metrics.render();
        declared_once(
            &text,
            &[
                ("ignis_structured_requests_total", "counter"),
                ("ignis_structured_misses_total", "counter"),
                ("ignis_structured_repairs_total", "counter"),
                ("ignis_structured_repair_seconds", "histogram"),
            ],
        );
        assert_eq!(value(&text, "ignis_structured_requests_total", "type=\"json_object\""), "1");
        assert_eq!(value(&text, "ignis_structured_requests_total", "type=\"json_schema\""), "0");
        assert_eq!(value(&text, "ignis_structured_misses_total", "type=\"json_object\""), "3");
        assert_eq!(value(&text, "ignis_structured_repairs_total", "type=\"json_object\""), "3");
        assert_eq!(value(&text, "ignis_structured_repair_seconds_count", ""), "3");
        assert_eq!(value(&text, "ignis_structured_repair_seconds_sum", ""), "0.00234");
        assert_eq!(value(&text, "ignis_structured_repair_seconds_bucket", "le=\"0.00005\""), "1");
        assert_eq!(value(&text, "ignis_structured_repair_seconds_bucket", "le=\"0.0005\""), "2");
    }

    #[test]
    fn the_tool_call_family_is_absent_until_a_call_or_a_strict_tool_moves_it() {
        let metrics = Metrics::new();
        assert!(!metrics.render().contains("ignis_tool_"));
        metrics.record_tool_call(&CallVerdict::Invalid(vec![CallViolation::Missing, CallViolation::UndeclaredTool]));
        metrics.record_tool_call(&CallVerdict::Dropped);
        let text = metrics.render();
        declared_once(
            &text,
            &[
                ("ignis_tool_calls_total", "counter"),
                ("ignis_tool_call_violations_total", "counter"),
                ("ignis_tool_strict_outside_subset_total", "counter"),
                ("ignis_tool_call_values_split_total", "counter"),
                ("ignis_tool_call_undeclared_parameters_total", "counter"),
            ],
        );
        assert_eq!(value(&text, "ignis_tool_calls_total", "outcome=\"valid\""), "0");
        assert_eq!(value(&text, "ignis_tool_calls_total", "outcome=\"invalid\""), "1");
        assert_eq!(value(&text, "ignis_tool_calls_total", "outcome=\"dropped\""), "1");
        assert_eq!(value(&text, "ignis_tool_call_violations_total", "kind=\"missing\""), "1");
        assert_eq!(value(&text, "ignis_tool_call_violations_total", "kind=\"undeclared_tool\""), "1");
        assert_eq!(value(&text, "ignis_tool_call_violations_total", "kind=\"constraint\""), "0");
        assert_eq!(value(&text, "ignis_tool_strict_outside_subset_total", ""), "0");
        assert_eq!(value(&text, "ignis_tool_call_values_split_total", ""), "0");
        metrics.record_tool_call(&CallVerdict::Valid);
        metrics.record_tool_call_values_split(2);
        assert_eq!(value(&metrics.render(), "ignis_tool_call_values_split_total", ""), "2");
        assert_eq!(value(&metrics.render(), "ignis_tool_call_undeclared_parameters_total", ""), "0");
        metrics.record_tool_call_undeclared_parameters();
        assert_eq!(value(&metrics.render(), "ignis_tool_call_undeclared_parameters_total", ""), "1");
        // A strict tool outside the subset alone brings the whole family in.
        let strict = Metrics::new();
        strict.record_strict_tools_outside_subset(2);
        let text = strict.render();
        assert_eq!(value(&text, "ignis_tool_strict_outside_subset_total", ""), "2");
        assert_eq!(value(&text, "ignis_tool_calls_total", "outcome=\"valid\""), "0");
    }

    #[test]
    fn the_forced_close_counter_is_absent_until_a_close_is_forced() {
        let metrics = Metrics::new();
        assert!(!metrics.render().contains("ignis_thinking_forced_closes_total"));
        metrics.record_thinking_forced_close();
        metrics.record_thinking_forced_close();
        assert_eq!(value(&metrics.render(), "ignis_thinking_forced_closes_total", ""), "2");
    }

    /// GitHub #330: nothing of the loop guard until it watched a request,
    /// then the whole family, zeros included: "no loop in N watched turns"
    /// is the reading a quiet guard gives.
    #[test]
    fn the_loop_guard_family_is_absent_until_a_request_is_watched_then_whole() {
        let metrics = Metrics::new();
        assert!(!metrics.render().contains("ignis_loop_guard_"));
        metrics.record_loop_guard_watched();
        let text = metrics.render();
        assert_eq!(value(&text, "ignis_loop_guard_watched_requests_total", ""), "1", "{text}");
        assert_eq!(value(&text, "ignis_loop_guard_looped_requests_total", ""), "0", "{text}");
        assert_eq!(value(&text, "ignis_loop_guard_rewound_tokens_total", ""), "0", "{text}");
        assert_eq!(value(&text, "ignis_loop_guard_min_ratio_count", ""), "0", "{text}");
        for outcome in LoopOutcome::ALL {
            assert_eq!(value(&text, "ignis_loop_guard_loops_total", &format!("outcome=\"{}\"", outcome.label())), "0", "{text}");
        }
        let labels: Vec<_> = LoopOutcome::ALL.iter().map(|outcome| outcome.label()).collect();
        assert_eq!(labels, ["rewound", "closed", "detected", "too_little_kept", "no_room", "no_tokenizer", "submit_refused"]);
        // A loop in the first watched request, before it ended: the family
        // is there, its request not counted yet.
        let looping = Metrics::new();
        looping.record_loop_guard_loop(LoopOutcome::Rewound);
        let text = looping.render();
        assert_eq!(value(&text, "ignis_loop_guard_loops_total", "outcome=\"rewound\""), "1", "{text}");
        assert_eq!(value(&text, "ignis_loop_guard_watched_requests_total", ""), "0", "{text}");
    }

    /// GitHub #330: each loop by its outcome, a request that looped once
    /// however often it looped, the tokens rewinds took back, and a
    /// request's lowest score in the margin histogram.
    #[test]
    fn the_loop_guard_counts_loops_by_outcome_looped_requests_tokens_and_margins() {
        let metrics = Metrics::new();
        metrics.record_loop_guard_watched();
        metrics.record_loop_guard_watched();
        metrics.record_loop_guard_looped();
        metrics.record_loop_guard_loop(LoopOutcome::Rewound);
        metrics.record_loop_guard_loop(LoopOutcome::Rewound);
        metrics.record_loop_guard_loop(LoopOutcome::Closed);
        metrics.record_loop_guard_loop(LoopOutcome::TooLittleKept);
        metrics.record_loop_guard_rewound_tokens(400);
        metrics.record_loop_guard_rewound_tokens(125);
        metrics.observe_loop_guard_min_ratio(0.182);
        metrics.observe_loop_guard_min_ratio(0.47);
        let text = metrics.render();
        assert_eq!(value(&text, "ignis_loop_guard_watched_requests_total", ""), "2", "{text}");
        assert_eq!(value(&text, "ignis_loop_guard_looped_requests_total", ""), "1", "{text}");
        assert_eq!(value(&text, "ignis_loop_guard_loops_total", "outcome=\"rewound\""), "2", "{text}");
        assert_eq!(value(&text, "ignis_loop_guard_loops_total", "outcome=\"closed\""), "1", "{text}");
        assert_eq!(value(&text, "ignis_loop_guard_loops_total", "outcome=\"too_little_kept\""), "1", "{text}");
        assert_eq!(value(&text, "ignis_loop_guard_loops_total", "outcome=\"detected\""), "0", "{text}");
        assert_eq!(value(&text, "ignis_loop_guard_rewound_tokens_total", ""), "525", "{text}");
        assert_eq!(value(&text, "ignis_loop_guard_min_ratio_bucket", "le=\"0.15\""), "0", "{text}");
        assert_eq!(value(&text, "ignis_loop_guard_min_ratio_bucket", "le=\"0.2\""), "1", "{text}");
        assert_eq!(value(&text, "ignis_loop_guard_min_ratio_bucket", "le=\"0.45\""), "1", "{text}");
        assert_eq!(value(&text, "ignis_loop_guard_min_ratio_bucket", "le=\"0.5\""), "2", "{text}");
        assert_eq!(value(&text, "ignis_loop_guard_min_ratio_count", ""), "2", "{text}");
        assert_eq!(value(&text, "ignis_loop_guard_min_ratio_sum", ""), "0.652", "{text}");
    }

    /// Every metric in the base contract, plus `also`, declared once with
    /// `HELP` and `TYPE` before its first sample.
    fn declared_once(text: &str, also: &[(&str, &str)]) {
        let expected = [
            ("ignis_build_info", "gauge"),
            ("ignis_scheduler_requests", "gauge"),
            ("ignis_requests_accepted_total", "counter"),
            ("ignis_requests_completed_total", "counter"),
            ("ignis_requests_cancelled_total", "counter"),
            ("ignis_generated_tokens_total", "counter"),
            ("ignis_decoded_tokens_total", "counter"),
            ("ignis_kv_cache_evictions_total", "counter"),
            ("ignis_kv_ram_evictions_total", "counter"),
            ("ignis_prefix_reused_tokens_total", "counter"),
            ("ignis_retained_reused_tokens_total", "counter"),
            ("ignis_retained_state_hits_total", "counter"),
            ("ignis_retained_state_misses_total", "counter"),
            ("ignis_retained_state_spills_total", "counter"),
            ("ignis_retained_state_discards_total", "counter"),
            ("ignis_retained_state_restores_total", "counter"),
            ("ignis_retained_slot_skips_total", "counter"),
            ("ignis_vram_reserved_bytes", "gauge"),
            ("ignis_vram_budget_bytes", "gauge"),
            ("ignis_kv_pool_pages", "gauge"),
            ("ignis_kv_page_bytes", "gauge"),
            ("ignis_kv_pool_used_pages", "gauge"),
            ("ignis_condition_budget_used_bytes", "gauge"),
            ("ignis_kv_ram_arena_bytes", "gauge"),
            ("ignis_retained_slots", "gauge"),
            ("ignis_retained_host_slots", "gauge"),
            ("ignis_retained_host_bytes", "gauge"),
            ("ignis_responses_sockets", "gauge"),
            ("ignis_responses_queued_requests", "gauge"),
            ("ignis_requests_rejected_total", "counter"),
            ("ignis_request_ttft_seconds", "histogram"),
            ("ignis_request_duration_seconds", "histogram"),
        ];
        let lines: Vec<&str> = text.lines().collect();
        for (name, kind) in expected.iter().chain(also).copied() {
            let help = lines
                .iter()
                .position(|l| l.starts_with(&format!("# HELP {name} ")))
                .unwrap_or_else(|| panic!("no HELP for {name}:\n{text}"));
            assert_eq!(lines[help + 1], format!("# TYPE {name} {kind}"), "{text}");
            let first_sample = lines
                .iter()
                .position(|l| {
                    l.starts_with(&format!("{name} "))
                        || l.starts_with(&format!("{name}{{"))
                        || (kind == "histogram" && l.starts_with(&format!("{name}_bucket{{")))
                })
                .unwrap_or_else(|| panic!("no sample for {name}:\n{text}"));
            assert!(first_sample > help + 1, "{name}'s samples follow its TYPE:\n{text}");
            assert_eq!(
                lines.iter().filter(|l| l.starts_with(&format!("# TYPE {name} "))).count(),
                1,
                "{text}"
            );
        }
        assert!(text.ends_with('\n'), "the exposition ends with a line feed");
    }

    #[test]
    fn a_fresh_projection_reports_build_identity_and_zeros() {
        let text = Metrics::new().render();
        let version = format!("version=\"{}\"", env!("CARGO_PKG_VERSION"));
        assert_eq!(value(&text, "ignis_build_info", &version), "1");
        assert_eq!(value(&text, "ignis_scheduler_requests", "state=\"waiting\""), "0");
        assert_eq!(value(&text, "ignis_scheduler_requests", "state=\"running\""), "0");
        for name in [
            "ignis_requests_accepted_total",
            "ignis_requests_completed_total",
            "ignis_requests_cancelled_total",
            "ignis_generated_tokens_total",
            "ignis_decoded_tokens_total",
            "ignis_kv_cache_evictions_total",
            "ignis_kv_ram_evictions_total",
            "ignis_prefix_reused_tokens_total",
        ] {
            assert_eq!(value(&text, name, ""), "0", "{name}");
        }
        for reason in ["full", "unknown_model", "oversized"] {
            assert_eq!(value(&text, "ignis_requests_rejected_total", &format!("reason=\"{reason}\"")), "0");
        }
    }

    #[test]
    fn a_submit_error_counts_under_its_fixed_reason() {
        assert_eq!(Rejection::of(&SubmitError::Full), Rejection::Full);
        assert_eq!(Rejection::of(&SubmitError::UnknownModel("x".into())), Rejection::UnknownModel);
        assert_eq!(Rejection::of(&SubmitError::Oversized), Rejection::Oversized);
        assert_eq!(
            Rejection::of(&SubmitError::ContextExceeded { requested: 9000, limit: 8192 }),
            Rejection::Oversized
        );
    }

    #[test]
    fn a_scaled_integer_is_rendered_without_trailing_zeros() {
        // Milliseconds as seconds, the latency histograms' unit.
        assert_eq!(decimal(0, THOUSANDTHS), "0");
        assert_eq!(decimal(50, THOUSANDTHS), "0.05");
        assert_eq!(decimal(2_500, THOUSANDTHS), "2.5");
        assert_eq!(decimal(600_000, THOUSANDTHS), "600");
        assert_eq!(decimal(1_001, THOUSANDTHS), "1.001");
        // And millionths as a ratio, which needs the width to come from the
        // scale rather than from a literal: `{frac:03}` would render
        // 998,002 millionths as "0.998002" by luck and 2 as "0.2".
        assert_eq!(decimal(1_000_000, MILLIONTHS), "1");
        assert_eq!(decimal(998_002, MILLIONTHS), "0.998002");
        assert_eq!(decimal(999_500, MILLIONTHS), "0.9995");
        assert_eq!(decimal(2, MILLIONTHS), "0.000002");
        assert_eq!(decimal(3_992_008, MILLIONTHS), "3.992008");
    }

    #[test]
    fn recorded_facts_move_their_series() {
        let metrics = Metrics::new();
        metrics.record_accepted();
        metrics.record_accepted();
        metrics.record_completed(7);
        metrics.record_completed(5);
        metrics.record_cancelled();
        metrics.record_decoded_token();
        metrics.record_decoded_token();
        metrics.set_scheduler_requests(3, 4);
        metrics.set_scheduler_requests(1, 2);

        let text = metrics.render();
        assert_eq!(value(&text, "ignis_requests_accepted_total", ""), "2");
        assert_eq!(value(&text, "ignis_requests_completed_total", ""), "2");
        assert_eq!(value(&text, "ignis_requests_cancelled_total", ""), "1");
        assert_eq!(value(&text, "ignis_generated_tokens_total", ""), "12");
        // Decoded tokens are their own series, not derived from completions.
        assert_eq!(value(&text, "ignis_decoded_tokens_total", ""), "2");
        // Gauges are the latest state, not a sum.
        assert_eq!(value(&text, "ignis_scheduler_requests", "state=\"waiting\""), "1");
        assert_eq!(value(&text, "ignis_scheduler_requests", "state=\"running\""), "2");
    }

    #[test]
    fn the_operational_counters_move_with_their_facts() {
        let metrics = Metrics::new();
        metrics.record_eviction();
        metrics.record_eviction();
        metrics.record_kv_ram_eviction();
        metrics.record_prefix_reused(32);
        metrics.record_prefix_reused(64);
        metrics.record_rejected(Rejection::Full);
        metrics.record_rejected(Rejection::Oversized);
        metrics.record_rejected(Rejection::Oversized);

        let text = metrics.render();
        assert_eq!(value(&text, "ignis_kv_cache_evictions_total", ""), "2");
        // The two tiers' evictions never bleed into each other: two
        // snapshots arrived at KV-RAM, one live snapshot left it (#224).
        assert_eq!(value(&text, "ignis_kv_ram_evictions_total", ""), "1");
        assert_eq!(value(&text, "ignis_prefix_reused_tokens_total", ""), "96");
        assert_eq!(value(&text, "ignis_requests_rejected_total", "reason=\"full\""), "1");
        assert_eq!(value(&text, "ignis_requests_rejected_total", "reason=\"unknown_model\""), "0");
        assert_eq!(value(&text, "ignis_requests_rejected_total", "reason=\"oversized\""), "2");
    }

    #[test]
    fn retained_state_operations_are_counted_per_residency_tier_and_kind() {
        let metrics = Metrics::new();
        let checkpoint = RetainedKind::Checkpoint;
        metrics.record_retained_state(RetainedStateOperation::Hit, ReuseSource::Device, checkpoint);
        metrics.record_retained_state(RetainedStateOperation::Miss, ReuseSource::Device, checkpoint);
        metrics.record_retained_state(RetainedStateOperation::Spill, ReuseSource::KvRam, checkpoint);
        metrics.record_retained_state(RetainedStateOperation::Discard, ReuseSource::KvRam, checkpoint);
        metrics.record_retained_state(RetainedStateOperation::Restore, ReuseSource::KvRam, checkpoint);

        let text = metrics.render();
        for (name, tier) in [
            ("ignis_retained_state_hits_total", "device"),
            ("ignis_retained_state_misses_total", "device"),
            ("ignis_retained_state_spills_total", "kv_ram"),
            ("ignis_retained_state_discards_total", "kv_ram"),
            ("ignis_retained_state_restores_total", "kv_ram"),
        ] {
            assert_eq!(
                value(&text, name, &format!("tier=\"{tier}\",kind=\"checkpoint\"")),
                "1",
                "{name}"
            );
            // The other kind is its own series and did not move with it —
            // the whole point of the split (GitHub #216).
            assert_eq!(
                value(&text, name, &format!("tier=\"{tier}\",kind=\"prefix\"")),
                "0",
                "{name}"
            );
        }
        assert_eq!(
            value(&text, "ignis_retained_state_hits_total", "tier=\"kv_ram\",kind=\"checkpoint\""),
            "0"
        );
    }

    #[test]
    fn a_prefix_and_a_checkpoint_in_the_same_tier_are_never_summed_into_one_series() {
        let metrics = Metrics::new();
        metrics.record_retained_state(
            RetainedStateOperation::Spill,
            ReuseSource::KvRam,
            RetainedKind::Checkpoint,
        );
        for _ in 0..3 {
            metrics.record_retained_state(
                RetainedStateOperation::Spill,
                ReuseSource::KvRam,
                RetainedKind::Prefix,
            );
        }
        metrics.record_retained_reused(ReuseSource::Device, RetainedKind::Prefix, 64);
        metrics.record_retained_reused(ReuseSource::KvRam, RetainedKind::Checkpoint, 1536);

        let text = metrics.render();
        let spills = |kind: &str| {
            value(&text, "ignis_retained_state_spills_total", &format!("tier=\"kv_ram\",kind=\"{kind}\""))
        };
        assert_eq!(spills("checkpoint"), "1");
        assert_eq!(spills("prefix"), "3", "four spills, and the load shed prefixes");
        assert_eq!(
            value(&text, "ignis_retained_reused_tokens_total", "tier=\"device\",kind=\"prefix\""),
            "64"
        );
        assert_eq!(
            value(&text, "ignis_retained_reused_tokens_total", "tier=\"kv_ram\",kind=\"checkpoint\""),
            "1536"
        );
        // Sibling-prefix reuse keeps its own meaning and takes no kind.
        assert_eq!(value(&text, "ignis_prefix_reused_tokens_total", ""), "0");
    }

    #[test]
    fn the_reservations_are_exported_with_the_plan_own_line_spellings() {
        let metrics = Metrics::new();
        // A fresh projection reserves nothing and holds nothing.
        let empty = metrics.render();
        for (line, _) in ignis_core::VramLines::default().entries() {
            assert_eq!(value(&empty, "ignis_vram_reserved_bytes", &format!("line=\"{line}\"")), "0");
        }
        assert_eq!(value(&empty, "ignis_kv_pool_pages", ""), "0");

        let mut lines = ignis_core::VramLines::default();
        lines.weights = 21_000_000_000;
        lines.cuda_context = 600_000_000;
        lines.retained_slots = 1_000_000_000;
        metrics.set_load_reservations(LoadReservations {
            lines,
            budget_bytes: 30_000_000_000,
            kv_pool_pages: 5_000,
            kv_page_bytes: 1_048_576,
            residency_bytes: 2_000_000_000,
            expert_cache_bytes: 15_000_000_000,
            condition_budget_bytes: 0,
            kv_ram_arena_bytes: 8 << 30,
            retained_slots: 9,
            retained_host_slots: 7,
            retained_host_bytes: 7 * 232_532_224,
            kv_disk_bytes: None,
            flash_next: None,
            draft_positions: 0,
            drafter: None,
            drafter_file: None,
            speed_options: Default::default(),
        });

        let text = metrics.render();
        // The thirteen lines are the plan's, in the plan's order and spelling,
        // then Flash-Next's two (GitHub #306) and the image model's condition
        // budget (GitHub #324).
        let exported: Vec<String> = samples(&text)
            .into_iter()
            .filter(|(name, _, _)| name == "ignis_vram_reserved_bytes")
            .map(|(_, labels, _)| labels)
            .collect();
        let expected: Vec<String> = ignis_core::VramLines::default()
            .entries()
            .iter()
            .map(|(line, _)| format!("line=\"{line}\""))
            .chain(["line=\"residency\"".to_owned(), "line=\"expert_cache\"".to_owned(), "line=\"condition_budget\"".to_owned()])
            .collect();
        assert_eq!(exported, expected, "{text}");
        assert_eq!(value(&text, "ignis_vram_reserved_bytes", "line=\"residency\""), "2000000000");
        assert_eq!(value(&text, "ignis_vram_reserved_bytes", "line=\"expert_cache\""), "15000000000");
        assert_eq!(value(&empty, "ignis_vram_reserved_bytes", "line=\"expert_cache\""), "0");
        assert_eq!(value(&text, "ignis_vram_reserved_bytes", "line=\"weights\""), "21000000000");
        assert_eq!(value(&text, "ignis_vram_reserved_bytes", "line=\"retained_slots\""), "1000000000");
        assert_eq!(value(&text, "ignis_vram_budget_bytes", ""), "30000000000");
        assert_eq!(value(&text, "ignis_kv_pool_pages", ""), "5000");
        assert_eq!(value(&text, "ignis_kv_page_bytes", ""), "1048576");
        assert_eq!(value(&text, "ignis_kv_ram_arena_bytes", "state=\"capacity\""), "8589934592");
        assert_eq!(value(&text, "ignis_retained_slots", "state=\"capacity\""), "9");
        // GitHub #281: of the nine, the host ones and their pinned block --
        // host memory, beside the VRAM lines rather than one of them.
        assert_eq!(value(&text, "ignis_retained_host_slots", ""), "7");
        assert_eq!(value(&text, "ignis_retained_host_bytes", ""), "1627725568");
        // Nothing is occupied until a step reports occupancy.
        assert_eq!(value(&text, "ignis_kv_pool_used_pages", ""), "0");
        assert_eq!(value(&text, "ignis_kv_ram_arena_bytes", "state=\"used\""), "0");
        assert_eq!(value(&text, "ignis_retained_slots", "state=\"in_use\""), "0");
    }

    /// GitHub #324: the image model's load reserves into the text models'
    /// family -- its weights as `weights`, its arena as `workspace`, its
    /// condition budget as `condition_budget` -- inside its budget, with no
    /// KV pool and no CUDA context or residual line (its plan charges
    /// neither); the condition prefixes held read against the budget's line,
    /// and a text load's reservations, or none, take every image figure back
    /// to zero.
    #[test]
    fn an_image_load_reserves_its_plan_lines_and_its_prefixes_read_against_the_condition_budget() {
        let plan = ignis_core::image_leaf::ImagePlan {
            mode: ignis_core::VramMode::Derived { headroom_bytes: 4 << 30 },
            free_at_start_bytes: 33_400_000_000,
            budget_bytes: 29_100_000_000,
            weights_bytes: 15_460_000_000,
            arena_bytes: 1_320_000_000,
            condition_budget_tokens: 45_184,
            condition_budget_bytes: 12_300_000_000,
        };
        let metrics = Metrics::new();
        assert_eq!(value(&metrics.render(), "ignis_condition_budget_used_bytes", ""), "0", "a fresh projection holds none");
        metrics.set_load_reservations(LoadReservations::image(&plan));
        let text = metrics.render();
        for (line, bytes) in [
            ("weights", "15460000000"),
            ("workspace", "1320000000"),
            ("condition_budget", "12300000000"),
            ("cuda_context", "0"),
            ("residual", "0"),
            ("expert_cache", "0"),
        ] {
            assert_eq!(value(&text, "ignis_vram_reserved_bytes", &format!("line=\"{line}\"")), bytes, "{line}");
        }
        assert_eq!(value(&text, "ignis_vram_budget_bytes", ""), "29100000000");
        assert_eq!(value(&text, "ignis_kv_pool_pages", ""), "0");
        assert_eq!(value(&text, "ignis_condition_budget_used_bytes", ""), "0", "no prefix is held at load");

        metrics.set_condition_budget_used(1_120_000_000);
        assert_eq!(value(&metrics.render(), "ignis_condition_budget_used_bytes", ""), "1120000000");
        metrics.set_condition_budget_used(0);
        assert_eq!(value(&metrics.render(), "ignis_condition_budget_used_bytes", ""), "0", "released");

        // Back on a text model: its lines replace the image's, whatever a
        // prefix held when the image model went.
        metrics.set_condition_budget_used(1_120_000_000);
        let mut lines = ignis_core::VramLines::default();
        lines.weights = 21_000_000_000;
        metrics.set_load_reservations(LoadReservations { lines, budget_bytes: 30_000_000_000, kv_pool_pages: 5_000, ..LoadReservations::none() });
        let text = metrics.render();
        assert_eq!(value(&text, "ignis_vram_reserved_bytes", "line=\"weights\""), "21000000000");
        assert_eq!(value(&text, "ignis_vram_reserved_bytes", "line=\"workspace\""), "0");
        assert_eq!(value(&text, "ignis_vram_reserved_bytes", "line=\"condition_budget\""), "0");
        assert_eq!(value(&text, "ignis_condition_budget_used_bytes", ""), "0");

        // Unloaded from an image load, the same.
        metrics.set_load_reservations(LoadReservations::image(&plan));
        metrics.set_condition_budget_used(1_120_000_000);
        metrics.set_unloaded();
        let text = metrics.render();
        for line in ["weights", "workspace", "condition_budget"] {
            assert_eq!(value(&text, "ignis_vram_reserved_bytes", &format!("line=\"{line}\"")), "0", "{line}");
        }
        assert_eq!(value(&text, "ignis_vram_budget_bytes", ""), "0");
        assert_eq!(value(&text, "ignis_condition_budget_used_bytes", ""), "0");
    }

    #[test]
    fn occupancy_and_slot_skips_follow_the_facts_and_come_back_to_zero() {
        let metrics = Metrics::new();
        metrics.set_occupancy(ignis_core::Occupancy {
            kv_used_pages: 412,
            kv_pool_pages: 1_000,
            kv_ram_used_bytes: 3 << 30,
                kv_disk_used_bytes: 0,
});
        metrics.set_retained_slots_in_use(4);
        metrics.record_retained_slot_skip(RetainedSkip::PublishNoSlot);
        metrics.record_retained_slot_skip(RetainedSkip::CaptureNoPage);
        metrics.record_retained_slot_skip(RetainedSkip::CaptureNoPage);

        let text = metrics.render();
        assert_eq!(value(&text, "ignis_kv_pool_used_pages", ""), "412");
        assert_eq!(value(&text, "ignis_kv_ram_arena_bytes", "state=\"used\""), "3221225472");
        assert_eq!(value(&text, "ignis_retained_slots", "state=\"in_use\""), "4");
        for (reason, count) in [
            ("publish_skipped_no_slot", "1"),
            ("capture_skipped_no_slot", "0"),
            ("capture_skipped_no_page", "2"),
        ] {
            assert_eq!(
                value(&text, "ignis_retained_slot_skips_total", &format!("reason=\"{reason}\"")),
                count
            );
        }

        // The last step of a load releases everything, and reports it: these
        // are gauges of the latest reading, not high-water marks.
        metrics.set_occupancy(ignis_core::Occupancy { kv_pool_pages: 1_000, ..Default::default() });
        metrics.set_retained_slots_in_use(0);
        let text = metrics.render();
        assert_eq!(value(&text, "ignis_kv_pool_used_pages", ""), "0");
        assert_eq!(value(&text, "ignis_kv_ram_arena_bytes", "state=\"used\""), "0");
        assert_eq!(value(&text, "ignis_retained_slots", "state=\"in_use\""), "0");
        // A counter does not come back: the skips already happened.
        assert_eq!(
            value(&text, "ignis_retained_slot_skips_total", "reason=\"capture_skipped_no_page\""),
            "2"
        );
    }

    #[test]
    fn no_exported_series_is_a_percentage() {
        // ADR 0030: every memory series is bytes, pages or slots, so a
        // reader always has both terms and never a ratio that hides which
        // of them moved.
        //
        // Both shapes of exposition, because the decision family is absent
        // from a fresh one (GitHub #241) and it is the one series here that
        // *is* a ratio — answer mass has no second term, which is the ADR's
        // own distinction and worth having under a test.
        let served = Metrics::new();
        served.record_decision(Primitive::Score, Some(0.996));
        for text in [Metrics::new().render(), served.render()] {
            for line in text.lines().filter(|l| l.starts_with("# HELP ignis_")) {
                let name = line.split_whitespace().nth(2).expect("# HELP <name> <help>");
                assert!(
                    !name.contains("_pct") && !name.contains("percent") && !name.contains("_ratio"),
                    "{name} is a percentage"
                );
            }
        }
    }

    #[test]
    fn the_decision_family_is_absent_until_a_decision_is_served() {
        // Spec 05's acceptance 3: no zero-valued clutter for a server that
        // never sees a decision, which is most of them.
        let metrics = Metrics::new();
        let text = metrics.render();
        assert!(!text.contains("ignis_decisions_total"), "{text}");
        assert!(!text.contains("ignis_decision_answer_mass"), "{text}");

        metrics.record_decision(Primitive::Noul, Some(0.9983));
        let text = metrics.render();
        assert_eq!(value(&text, "ignis_decisions_total", "type=\"noul\""), "1");
        // The other two primitives appear at zero *now*, because the family
        // exists: a label value that vanishes when its count is zero is a
        // series that breaks `sum by (type)` the moment traffic shifts.
        assert_eq!(value(&text, "ignis_decisions_total", "type=\"choice\""), "0");
        assert_eq!(value(&text, "ignis_decisions_total", "type=\"score\""), "0");
        assert_eq!(value(&text, "ignis_decision_answer_mass_count", ""), "1");
    }

    #[test]
    fn a_decision_counts_under_its_own_primitive_and_leaves_the_token_counters_alone() {
        // Spec 05's acceptance 1 and 2, at the projection: a readout
        // generates nothing, so the series that count tokens must not move
        // for one. Asserted together, because `ignis_decoded_tokens_total 0`
        // beside no decisions at all would prove nothing.
        let metrics = Metrics::new();
        metrics.record_decision(Primitive::Choice, Some(0.997));
        metrics.record_decision(Primitive::Choice, Some(0.999));
        metrics.record_decision(Primitive::Score, Some(0.9));

        let text = metrics.render();
        assert_eq!(value(&text, "ignis_decisions_total", "type=\"choice\""), "2");
        assert_eq!(value(&text, "ignis_decisions_total", "type=\"score\""), "1");
        assert_eq!(value(&text, "ignis_decisions_total", "type=\"noul\""), "0");
        assert_eq!(value(&text, "ignis_decision_answer_mass_count", ""), "3");
        assert_eq!(value(&text, "ignis_decoded_tokens_total", ""), "0");
        assert_eq!(value(&text, "ignis_generated_tokens_total", ""), "0");
    }

    /// GitHub #242: a constrained decode is counted and observes no mass, so the
    /// histogram's `_count` is deliberately below the counter's sum.
    ///
    /// The owner's call, and an asymmetry a reader would otherwise have to
    /// infer from a graph that does not add up — `Metrics::record_decision`
    /// says it in words and this says it in numbers.
    #[test]
    fn a_program_is_counted_and_observes_no_answer_mass() {
        let metrics = Metrics::new();
        metrics.record_decision(Primitive::Noul, Some(0.998));
        metrics.record_decision(Primitive::Point, None);
        metrics.record_decision(Primitive::Number, None);
        metrics.record_decision(Primitive::Box, None);

        let text = metrics.render();
        for (primitive, expected) in [("noul", "1"), ("number", "1"), ("point", "1"), ("box", "1")]
        {
            assert_eq!(
                value(&text, "ignis_decisions_total", &format!("type=\"{primitive}\"")),
                expected,
                "every primitive is counted, whatever answered it"
            );
        }
        assert_eq!(
            value(&text, "ignis_decision_answer_mass_count", ""),
            "1",
            "and only the readout observed a mass: a run's answer is a run of sampled tokens, with no single position's distribution to be a share of"
        );
        assert_eq!(
            value(&text, "ignis_decision_answer_mass_sum", ""),
            "0.998",
            "a constrained decode contributing 0 would put a false alarm in the bucket a real collapse lands in"
        );
    }

    #[test]
    fn a_mass_observation_lands_in_every_bucket_at_or_above_it() {
        let metrics = Metrics::new();
        // 0.998 sits *on* a boundary (`le` is inclusive), 0.9 on the second,
        // and a collapse below the coarsest bound lands only above 0.5.
        metrics.record_decision(Primitive::Noul, Some(0.9));
        metrics.record_decision(Primitive::Noul, Some(0.998));
        metrics.record_decision(Primitive::Noul, Some(0.03));

        let text = metrics.render();
        let at = |le: &str| {
            value(&text, "ignis_decision_answer_mass_bucket", &format!("le=\"{le}\""))
        };
        assert_eq!(at("0.5"), "1", "the collapsed one, and only it");
        assert_eq!(at("0.9"), "2");
        assert_eq!(at("0.995"), "2");
        assert_eq!(at("0.998"), "3", "a boundary is inclusive");
        assert_eq!(at("1"), "3");
        assert_eq!(at("+Inf"), "3");
        assert_eq!(value(&text, "ignis_decision_answer_mass_count", ""), "3");
        assert_eq!(value(&text, "ignis_decision_answer_mass_sum", ""), "1.928");
    }

    #[test]
    fn a_mass_outside_the_unit_interval_is_visible_rather_than_clamped() {
        // `le="1"` equalling `_count` is the exposition's own statement
        // that every reading was a probability, and it is only worth
        // exporting if it can be false. Clamping would make it true by
        // construction; so would filing a NaN under 0, which would also
        // report a collapse that did not happen.
        let metrics = Metrics::new();
        metrics.record_decision(Primitive::Choice, Some(0.998));
        metrics.record_decision(Primitive::Choice, Some(1.5));
        metrics.record_decision(Primitive::Choice, Some(-0.2));
        metrics.record_decision(Primitive::Choice, Some(f64::NAN));

        let text = metrics.render();
        let at = |le: &str| {
            value(&text, "ignis_decision_answer_mass_bucket", &format!("le=\"{le}\""))
        };
        assert_eq!(at("0.5"), "0", "nothing collapsed, whatever went wrong");
        assert_eq!(at("1"), "1", "one reading was a probability");
        assert_eq!(at("+Inf"), "4", "and three were not");
        assert_eq!(value(&text, "ignis_decision_answer_mass_count", ""), "4");
        // 0.998 + 1.5; the NaN and the negative are not numbers a sum can
        // carry, and the bucket count is where they show.
        assert_eq!(value(&text, "ignis_decision_answer_mass_sum", ""), "2.498");
        assert_eq!(value(&text, "ignis_decisions_total", "type=\"choice\""), "4");
    }

    #[test]
    fn confidence_is_never_exported() {
        // Spec 05 states it as a rule rather than an omission: confidence is
        // per-caller and per-domain, and a histogram over callers who each
        // mean something different by it means nothing. Pinned, so the
        // omission cannot be undone by somebody adding "the other number
        // the endpoint already has".
        let metrics = Metrics::new();
        metrics.record_decision(Primitive::Score, Some(0.9));
        let text = metrics.render();
        assert!(!text.contains("confidence"), "{text}");
    }

    /// ADR 0017's fixed boundaries, in seconds, `+Inf` implied.
    const TTFT_BOUNDS: [&str; 12] =
        ["0.05", "0.1", "0.25", "0.5", "1", "2.5", "5", "10", "30", "60", "120", "300"];
    const DURATION_BOUNDS: [&str; 12] =
        ["0.1", "0.25", "0.5", "1", "2.5", "5", "10", "30", "60", "120", "300", "600"];

    /// The `le` values of `name`'s buckets, in exposition order.
    fn bucket_bounds(text: &str, name: &str) -> Vec<String> {
        samples(text)
            .into_iter()
            .filter(|(n, _, _)| *n == format!("{name}_bucket"))
            .map(|(_, labels, _)| {
                labels.strip_prefix("le=\"").and_then(|l| l.strip_suffix('"')).expect("only `le`").to_owned()
            })
            .collect()
    }

    /// The amended contract's mass boundaries, `+Inf` implied.
    const MASS_BOUNDS: [&str; 10] =
        ["0.5", "0.9", "0.95", "0.98", "0.99", "0.995", "0.998", "0.999", "0.9995", "1"];

    /// The loop guard's margin boundaries (GitHub #330), `+Inf` implied.
    const MIN_RATIO_BOUNDS: [&str; 10] = ["0.1", "0.15", "0.2", "0.25", "0.3", "0.35", "0.4", "0.45", "0.5", "1"];

    #[test]
    fn the_histograms_use_exactly_the_adr_s_buckets_and_positive_infinity() {
        let text = Metrics::new().render();
        for (name, bounds) in [
            ("ignis_request_ttft_seconds", TTFT_BOUNDS),
            ("ignis_request_duration_seconds", DURATION_BOUNDS),
        ] {
            let mut expected: Vec<String> = bounds.iter().map(|b| (*b).to_owned()).collect();
            expected.push("+Inf".to_owned());
            assert_eq!(bucket_bounds(&text, name), expected, "{text}");
            assert_eq!(value(&text, &format!("{name}_sum"), ""), "0");
            assert_eq!(value(&text, &format!("{name}_count"), ""), "0");
        }
        // The mass histogram exists only after a decision, so it is read off
        // a projection that has seen one.
        let metrics = Metrics::new();
        metrics.record_decision(Primitive::Noul, Some(1.0));
        let text = metrics.render();
        let mut expected: Vec<String> = MASS_BOUNDS.iter().map(|b| (*b).to_owned()).collect();
        expected.push("+Inf".to_owned());
        assert_eq!(bucket_bounds(&text, "ignis_decision_answer_mass"), expected, "{text}");
        // The loop guard's margin (GitHub #330), once a request was watched.
        let metrics = Metrics::new();
        metrics.record_loop_guard_watched();
        let text = metrics.render();
        let mut expected: Vec<String> = MIN_RATIO_BOUNDS.iter().map(|b| (*b).to_owned()).collect();
        expected.push("+Inf".to_owned());
        assert_eq!(bucket_bounds(&text, "ignis_loop_guard_min_ratio"), expected, "{text}");
    }

    #[test]
    fn an_observation_lands_in_every_bucket_at_or_above_it() {
        let metrics = Metrics::new();
        // 50 ms sits on the first TTFT boundary (`le` is inclusive); 250 ms
        // on the third; 400 s is past the last one, so only `+Inf` has it.
        metrics.observe_ttft_ms(50);
        metrics.observe_ttft_ms(250);
        metrics.observe_ttft_ms(400_000);
        metrics.observe_duration_ms(700);

        let text = metrics.render();
        let ttft = |le: &str| value(&text, "ignis_request_ttft_seconds_bucket", &format!("le=\"{le}\""));
        assert_eq!(ttft("0.05"), "1");
        assert_eq!(ttft("0.1"), "1");
        assert_eq!(ttft("0.25"), "2");
        assert_eq!(ttft("300"), "2");
        assert_eq!(ttft("+Inf"), "3");
        assert_eq!(value(&text, "ignis_request_ttft_seconds_count", ""), "3");
        assert_eq!(value(&text, "ignis_request_ttft_seconds_sum", ""), "400.3");

        let duration = |le: &str| value(&text, "ignis_request_duration_seconds_bucket", &format!("le=\"{le}\""));
        assert_eq!(duration("0.5"), "0");
        assert_eq!(duration("1"), "1");
        assert_eq!(duration("+Inf"), "1");
        assert_eq!(value(&text, "ignis_request_duration_seconds_sum", ""), "0.7");
    }

    #[test]
    fn a_label_value_is_escaped_per_the_text_format() {
        assert_eq!(escape_label_value(r#"a"b\c"#), r#"a\"b\\c"#);
        assert_eq!(escape_label_value("a\nb"), r"a\nb");
    }

    #[test]
    fn expert_residency_renders_fixed_families_from_its_counts() {
        use ignis_core::residency::{KBits, Projection};
        let mut counters = ResidencyCounters::default();
        let down_k2 = KClass::new(Projection::Down, KBits::K2);
        counters.hits[down_k2.index()][Phase::Decode.index()] = 7;
        counters.misses[down_k2.index()][Phase::Prefill.index()] = 3;
        counters.prefetch_issued = 5;
        counters.prefetch_used = 4;
        counters.bytes_moved = [1_000, 2_000];
        counters.stall_nanos = [1_500_000, 2_000_000_007];
        let mut capacity = [0u32; KClass::COUNT];
        capacity[down_k2.index()] = 40;
        let mut occupancy = [0u32; KClass::COUNT];
        occupancy[down_k2.index()] = 12;
        let mut text = String::new();
        render_expert_residency(&mut text, ClassSet::Trellis, &counters, &capacity, &occupancy, 17);

        // Help and type once per family; 8 x 2 hits, 8 x 2 misses, 2
        // prefetch, 2 bytes, 2 stall, 8 x 2 slots, 1 transfers, zeros
        // included.
        for (name, kind) in [
            ("ignis_expert_cache_hits_total", "counter"),
            ("ignis_expert_cache_misses_total", "counter"),
            ("ignis_expert_prefetches_issued_total", "counter"),
            ("ignis_expert_prefetches_used_total", "counter"),
            ("ignis_expert_bytes_moved_total", "counter"),
            ("ignis_expert_residency_stall_seconds_total", "counter"),
            ("ignis_expert_cache_slots", "gauge"),
            ("ignis_expert_cache_transfers_total", "counter"),
        ] {
            assert_eq!(text.matches(&format!("# TYPE {name} {kind}\n")).count(), 1, "{name}");
            assert_eq!(text.matches(&format!("# HELP {name} ")).count(), 1, "{name}");
        }
        assert_eq!(samples(&text).len(), 55);
        // Rebalancing: the extents moved, and the relocation copy in the stall.
        assert_eq!(value(&text, "ignis_expert_cache_transfers_total", ""), "17");
        let help = text.lines().find(|l| l.starts_with("# HELP ignis_expert_residency_stall_seconds_total ")).expect("help");
        assert!(help.contains("relocation copy"), "{help}");
        // GitHub #784: and a hand-back's copy out of the lent staging ring, in the prefill phase.
        assert!(help.contains("hand-back's copy") && help.contains("prefill phase"), "{help}");
        // Nanoseconds as exact seconds.
        let stall = |phase: &str| value(&text, "ignis_expert_residency_stall_seconds_total", &format!("phase=\"{phase}\""));
        assert_eq!(stall("decode"), "0.0015");
        assert_eq!(stall("prefill"), "2.000000007");
        let hits = |labels: &str| value(&text, "ignis_expert_cache_hits_total", labels);
        assert_eq!(hits("class=\"down_k2\",phase=\"decode\""), "7");
        assert_eq!(hits("class=\"gate_up_k2_5\",phase=\"prefill\""), "0");
        assert_eq!(
            value(&text, "ignis_expert_cache_misses_total", "class=\"down_k2\",phase=\"prefill\""),
            "3"
        );
        assert_eq!(value(&text, "ignis_expert_prefetches_issued_total", ""), "5");
        assert_eq!(value(&text, "ignis_expert_prefetches_used_total", ""), "4");
        assert_eq!(value(&text, "ignis_expert_bytes_moved_total", "phase=\"prefill\""), "2000");
        assert_eq!(
            value(&text, "ignis_expert_cache_slots", "class=\"down_k2\",state=\"capacity\""),
            "40"
        );
        assert_eq!(
            value(&text, "ignis_expert_cache_slots", "class=\"down_k2\",state=\"in_use\""),
            "12"
        );
        // GitHub #329 item 12: the capacity is the LRU's; a pinned hot set's
        // slots are past it, named by the load's event, not by a series.
        let help = text.lines().find(|l| l.starts_with("# HELP ignis_expert_cache_slots ")).expect("help");
        assert!(help.contains("LRU slots") && help.contains("ignis.runtime.flash_next_pinned_experts"), "{help}");
        // The capacity is the split now, which rebalancing moves: no family of its own.
        assert!(help.contains("rebalancing moves"), "{help}");
    }

    /// GitHub #846: an NVFP4 load's classes are its two, named by projection
    /// and format, at their projection's first slot; no trellis class shows.
    #[test]
    fn an_nvfp4_load_s_expert_residency_names_its_two_classes() {
        use ignis_artifact::flash_next::ExpertFormat;
        use ignis_core::residency::Projection;
        let down = KClass::of(Projection::Down, ExpertFormat::Nvfp4);
        let mut counters = ResidencyCounters::default();
        counters.hits[down.index()][Phase::Decode.index()] = 9;
        let mut capacity = [0u32; KClass::COUNT];
        capacity[KClass::of(Projection::GateUp, ExpertFormat::Nvfp4).index()] = 2048;
        capacity[down.index()] = 2048;
        let mut text = String::new();
        render_expert_residency(&mut text, ClassSet::Nvfp4, &counters, &capacity, &capacity, 0);
        // 2 x 2 hits, 2 x 2 misses, 2 prefetch, 2 bytes, 2 stall, 2 x 2 slots, 1 transfers.
        assert_eq!(samples(&text).len(), 19);
        assert_eq!(value(&text, "ignis_expert_cache_hits_total", "class=\"down_nvfp4\",phase=\"decode\""), "9");
        assert_eq!(value(&text, "ignis_expert_cache_slots", "class=\"gate_up_nvfp4\",state=\"capacity\""), "2048");
        assert!(!text.contains("_k2"), "{text}");
    }

    #[test]
    fn a_load_without_flash_next_counters_renders_none_of_their_families() {
        let text = Metrics::new().render();
        assert!(!text.contains("ignis_expert_"), "{text}");
        assert!(!text.contains("ignis_ngram_"), "{text}");
        assert!(!text.contains("ignis_prefill_"), "{text}");
    }

    /// A Flash-Next reading, with figures in every family.
    fn flash_next_reading() -> FlashNextCounters {
        use ignis_core::residency::{KBits, Projection};
        let gate_up_k4 = KClass::new(Projection::GateUp, KBits::K4).index();
        let mut reading = FlashNextCounters::default();
        reading.residency.hits[gate_up_k4][Phase::Decode.index()] = 21;
        reading.residency.misses[gate_up_k4][Phase::Decode.index()] = 4;
        reading.residency.bytes_moved = [3_000, 0];
        reading.residency.stall_nanos = [9, 0];
        reading.slots_capacity[gate_up_k4] = 64;
        reading.slots_in_use[gate_up_k4] = 33;
        reading.transfers = 5;
        reading.lending =
            LendingCounters { lent_bytes: 1_574_649_856, lends: 12, hand_backs: 11, hand_back_evicted: 20_100, relocated_bytes: 15_000_000_000 };
        reading.ngram = NgramCounters { rows: 320, hot_rows: 300, file_rows: 20, reads: 7, read_bytes: 28_672 };
        reading.prefill_graphs = PrefillGraphCounters {
            graphed: 31,
            eager: 2,
            failed: 1,
            instantiated: 2,
            updated: 29,
            capture_nanos: 133_000_000,
            update_nanos: 40_000_007,
            instantiate_nanos: 21_500_000,
            ahead: 26,
            ahead_missed: 3,
            ahead_nanos: 312_000_000,
            exec_bytes: 20 << 20,
            peak_exec_bytes: 22 << 20,
        };
        reading
    }

    #[test]
    fn a_flash_next_load_appends_its_counters_after_the_whole_27b_exposition() {
        let metrics = Metrics::new();
        metrics.record_accepted();
        let without = metrics.render();
        metrics.set_flash_next(Some(&flash_next_reading()));
        let with = metrics.render();

        // Byte-identical up to the end of what a 27B load renders.
        let suffix = with.strip_prefix(without.as_str()).expect("the 27B exposition is a prefix");
        assert!(suffix.starts_with("# HELP ignis_expert_cache_hits_total "), "{suffix}");
        declared_once(
            &with,
            &[
                ("ignis_expert_cache_hits_total", "counter"),
                ("ignis_expert_cache_misses_total", "counter"),
                ("ignis_expert_prefetches_issued_total", "counter"),
                ("ignis_expert_prefetches_used_total", "counter"),
                ("ignis_expert_bytes_moved_total", "counter"),
                ("ignis_expert_residency_stall_seconds_total", "counter"),
                ("ignis_expert_cache_slots", "gauge"),
                ("ignis_expert_cache_transfers_total", "counter"),
                ("ignis_expert_cache_lent_bytes", "gauge"),
                ("ignis_expert_cache_lends_total", "counter"),
                ("ignis_expert_cache_hand_backs_total", "counter"),
                ("ignis_expert_cache_hand_back_evictions_total", "counter"),
                ("ignis_expert_cache_hand_back_relocated_bytes_total", "counter"),
                ("ignis_ngram_rows_total", "counter"),
                ("ignis_ngram_reads_total", "counter"),
                ("ignis_ngram_read_bytes_total", "counter"),
                ("ignis_prefill_chunks_total", "counter"),
                ("ignis_prefill_graph_failures_total", "counter"),
                ("ignis_prefill_graph_execs_total", "counter"),
                ("ignis_prefill_graph_host_seconds_total", "counter"),
                ("ignis_prefill_graph_ahead_total", "counter"),
                ("ignis_prefill_graph_exec_bytes", "gauge"),
            ],
        );
        // The extents moved, through the projection's own atomic.
        assert_eq!(value(&with, "ignis_expert_cache_transfers_total", ""), "5");
        let hits = value(&with, "ignis_expert_cache_hits_total", "class=\"gate_up_k4\",phase=\"decode\"");
        assert_eq!(hits, "21");
        assert_eq!(value(&with, "ignis_expert_cache_lent_bytes", ""), "1574649856");
        assert_eq!(value(&with, "ignis_expert_cache_lends_total", ""), "12");
        assert_eq!(value(&with, "ignis_expert_cache_hand_backs_total", ""), "11");
        assert_eq!(value(&with, "ignis_expert_cache_hand_back_evictions_total", ""), "20100");
        assert_eq!(value(&with, "ignis_expert_cache_hand_back_relocated_bytes_total", ""), "15000000000");
        assert_eq!(
            value(&with, "ignis_expert_cache_misses_total", "class=\"gate_up_k4\",phase=\"decode\""),
            "4"
        );
        assert_eq!(value(&with, "ignis_expert_bytes_moved_total", "phase=\"decode\""), "3000");
        assert_eq!(
            value(&with, "ignis_expert_cache_slots", "class=\"gate_up_k4\",state=\"capacity\""),
            "64"
        );
        assert_eq!(
            value(&with, "ignis_expert_cache_slots", "class=\"gate_up_k4\",state=\"in_use\""),
            "33"
        );
        assert_eq!(value(&with, "ignis_ngram_rows_total", "source=\"hot\""), "300");
        assert_eq!(value(&with, "ignis_ngram_rows_total", "source=\"file\""), "20");
        assert_eq!(value(&with, "ignis_ngram_reads_total", ""), "7");
        assert_eq!(value(&with, "ignis_ngram_read_bytes_total", ""), "28672");
        assert_eq!(
            value(&with, "ignis_expert_residency_stall_seconds_total", "phase=\"decode\""),
            "0.000000009"
        );
        // GitHub #951: the prompt chunk graphs, nanoseconds as exact seconds.
        assert_eq!(value(&with, "ignis_prefill_chunks_total", "way=\"graphed\""), "31");
        assert_eq!(value(&with, "ignis_prefill_chunks_total", "way=\"eager\""), "2");
        assert_eq!(value(&with, "ignis_prefill_graph_failures_total", ""), "1");
        assert_eq!(value(&with, "ignis_prefill_graph_execs_total", "how=\"instantiated\""), "2");
        assert_eq!(value(&with, "ignis_prefill_graph_execs_total", "how=\"updated\""), "29");
        let host = |part: &str| value(&with, "ignis_prefill_graph_host_seconds_total", &format!("part=\"{part}\""));
        assert_eq!((host("capture"), host("update"), host("instantiate")), ("0.133".into(), "0.040000007".into(), "0.0215".into()));
        // The chunks' execs readied ahead, the time readying them, and the execs' memory.
        assert_eq!(value(&with, "ignis_prefill_graph_ahead_total", "outcome=\"launched\""), "26");
        assert_eq!(value(&with, "ignis_prefill_graph_ahead_total", "outcome=\"missed\""), "3");
        assert_eq!(host("ahead"), "0.312");
        assert_eq!(value(&with, "ignis_prefill_graph_exec_bytes", "at=\"now\""), "20971520");
        assert_eq!(value(&with, "ignis_prefill_graph_exec_bytes", "at=\"peak\""), "23068672");
        // 55 residency series, 5 of lending, 4 n-gram ones and 13 of the graphs, nothing else added.
        assert_eq!(samples(&with).len(), samples(&without).len() + 77);
    }

    #[test]
    fn a_load_that_has_no_counters_any_more_renders_the_27b_exposition_again() {
        let metrics = Metrics::new();
        let without = metrics.render();
        metrics.set_flash_next(Some(&flash_next_reading()));
        assert_ne!(metrics.render(), without);
        // A reload onto a model without them: no dead model's families.
        metrics.set_flash_next(None);
        assert_eq!(metrics.render(), without);
        // And a new Flash-Next load replaces every figure.
        metrics.set_flash_next(Some(&FlashNextCounters::default()));
        let text = metrics.render();
        assert_eq!(value(&text, "ignis_expert_cache_hits_total", "class=\"gate_up_k4\",phase=\"decode\""), "0");
        assert_eq!(value(&text, "ignis_ngram_reads_total", ""), "0");
        assert_eq!(value(&text, "ignis_prefill_chunks_total", "way=\"graphed\""), "0");
    }
}
