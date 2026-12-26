//! The concrete scheduler — `core-04` (N=8 decode lanes + batched
//! prefill) + `core-05` (the full admission state machine, ADR 0004).
//!
//! The v1 scheduler (`records-2026-11-27:docs/archive/ignis-v1.md` §2) driving the [`Compute`]
//! seam (production: the kernel leaf via FFI, tests: [`crate::mock::MockCompute`])
//! in three phases per advance:
//!
//! 1. **Chunked, interleaved prefill** (P3-01, ADR 0018) — at most one
//!    `prefill_step` call per `advance()`, spanning at most
//!    `serving_chunk_tokens` tokens per request, so a long prompt costs the
//!    decode lanes one chunk of latency instead of the whole span (a 32K
//!    prompt no longer inserts a multi-second gap into every other lane's
//!    token stream). While no lane is decode-ready the chunk is the wider
//!    `solo_chunk_tokens` instead (GitHub #489), chosen anew every advance;
//!    under `solo_read` (GitHub #946) a read's first span is the prefill
//!    chunk, or a proven width on a KV format whose first span may be wide,
//!    and each span as wide as its own timed spans or the load's predict
//!    within a wait bound, a load's first one the widest there, untimed
//!    (GitHub #969, `crate::solo_read`).
//!    A lane is decode-ready from the end of its request's prefill until the
//!    request ends, holding a lane or waiting for one; a suspended one is
//!    not, and restored onto a lane it is again.
//!    Several **queued** requests may still share that one
//!    call — up to `max_prefill_batch` of them, `PrefillJob`s batched
//!    together — but only while each finishes within its own single chunk;
//!    the moment one of them would need more than one chunk, the batch stops
//!    there. **Exactly one request may hold multi-tick (device-resident)
//!    prefill progress at a time**: once a request's chunk leaves it
//!    incomplete, it alone is served on every following `advance()` (`the
//!    rest queue`, `run_admission`'s candidates are unaffected — a request
//!    that already finished prefilling in an earlier tick is still dealt a
//!    lane normally) until it finishes — save for an **overtake** (GitHub
//!    #769, `concrete/overtake.rs`): at its chunk boundary, with `overtake_share`
//!    above 0, a waiting request whose whole uncached tail fits one chunk
//!    may take the call instead, beside others up to one chunk in all (GitHub
//!    #772), finishing its prefill in it, or in the calls
//!    its own publish and capture cuts need, back to back (GitHub #771), and
//!    the holder resumes at its offset on the next. `RequestState::Prefilling` is
//!    therefore **durable**: [`Request::prefill_progress`] carries how far a
//!    request has gotten, and [`Request::prefill_complete`] is what
//!    `run_admission` gates a lane deal on — a half-prefilled request is
//!    never dealt a lane (never decoded). Each completed chunk — the last
//!    one included — is recorded as a GDN resumable boundary
//!    ([`crate::gdn::GdnState::checkpoint`]); a chunk call that errors
//!    leaves the request's progress untouched, so the retry resends the
//!    same (not-yet-applied) span. **Sibling prefix reuse** (core-07,
//!    device-backed since P4-10 / GitHub #126) runs here too: before a
//!    *fresh* request's first chunk, it claims the longest cached prefix of
//!    its prompt (skipping the redundant prefill — its first job carries
//!    only the tail, and the backend allocates its sequence *against* the
//!    leaf's prefix, sharing the pages in place and cloning the mutable
//!    state device-to-device). A request with no claim publishes the whole
//!    KV pages of its own prompt — and its prefill is **cut at that
//!    boundary**, because the state a claimant clones is the state at the
//!    prefix's end, so a chunk that overshot it would have moved that state
//!    on. A prompt that is not a whole number of pages therefore pays one
//!    extra chunk, and every sibling skips its whole head. The shared
//!    entry's pages are charged to the pool once (the charge split), and the
//!    admission machine runs against the pool minus the cache's pins
//!    (consistent accounting — the cache never over-allocates).
//!    **The decode share** (`decode_share`, GitHub #306) paces a prompt's
//!    chunks: after a chunk that took `t`, the same prompt's next chunk
//!    waits until the decoding lanes have had `t * s / (1 - s)` of wall
//!    time. Nothing is held while no lane is decoding, after a prompt's last
//!    chunk (the next one is a newcomer's, which is not made to wait for
//!    lanes that already had their turn) or after a chunk at the solo width
//!    (no lane was decoding while it ran). An overtaking call holds the
//!    next call, its overtake's own or the holder's chunk, as one of the
//!    holder's own does. **Cancel is
//!    abort, not suspend**:
//!    the in-flight chunk finishes, then the sequence is aborted and its KV
//!    pages, GDN slot and conv taps are released. **The phase ends with a
//!    hand-off** (GitHub #518, [`crate::scheduler::Scheduler::advance_with`]):
//!    what it emitted (a prompt's chunks, a decision's answer, the prompt's
//!    first token, which the prefill drew) reaches the engine before the lane
//!    deal and the decode round, so a first token waits for the prefill
//!    alone; the engine answers with the requests it ends on that token,
//!    which end with `stop` before phase 2 and take no lane, and the first
//!    round takes the token as its anchor without emitting it again.
//! 2. **The admission state machine** (core-05) — lane assignment is
//!    driven by the full fairness machinery (`admission.rs`, ported from
//!    the reference stack per ADR 0004): *protection* (a blocked head
//!    freezes the active set and selects the earliest-completion donor
//!    prefix, whose lanes are not evicted), *backfill class* (a
//!    candidate admitted on a donor's future is `Persistent` — it fits
//!    the head's future capacity — or `Temporal` — its own service work
//!    fits the frontier distance and the temporal credit), *temporal
//!    credit* (decays with each temporal backfill admission), and
//!    *frontier distance* (the projected distance to the last still-
//!    active frozen donor). With no protection active the machine
//!    degrades to the class-priority + FIFO deal.
//! 3. **Batched decode** — one compute call spanning every running lane;
//!    a request that reaches its KV reservation (remaining work hits
//!    zero) completes in that step — the pool can never grow past the
//!    reservations (no OOM under the N=8 load, core-01).
//!
//! 4. **KV-RAM host tier** (core-06, real state since P4-07 GitHub #125) —
//!    the overflow path: when a request is blocked by the active set (all
//!    lanes / pages in use), the scheduler evicts a retained lane (driven
//!    by [`crate::admission::choose_retained_lane_victim`]) by snapshotting
//!    it to pinned host memory and releasing its KV pages, GDN slot and
//!    conv taps ([`crate::scheduler::Compute::evict`]), recording the
//!    snapshot in the host-RAM tier ([`crate::host::HostTier`]), bounded by
//!    a **byte budget** (not a page or lane count — a snapshot's fixed GDN
//!    floor is paid regardless of prompt length). The evicted request is
//!    suspended (not done) and **restored** — the blob written back through
//!    [`crate::scheduler::Compute::restore`], resuming generation without
//!    re-prefilling — when a lane frees. The tier's two-tier eviction
//!    (probation → protected) keeps evictions bounded; a snapshot whose
//!    GDN position is mid-prefill is rejected (core-02's boundary).
//!    A shortage of pages or resident slots at materialization (ADR 0045,
//!    the fixed branch: an admission is the only trigger) moves only what
//!    ranks below the requester ([`crate::admission::choose_page_shortage_victim`]),
//!    and moved sequences come back in rank order, ahead of any newcomer
//!    they outrank; a restore never moves anything. The path across the
//!    modules, KV-disk included, is `docs/design/kv-tiers-and-live-moves.md`.
//!
//! Lane capacity: the scheduler holds the load's decode lanes resident --
//! at most [`N_DECODE_LANES`] (8); the 27B's 8 unless named and Flash-Next's
//! 3, as its `resident_slot_capacity` and `max_in_flight` (GitHub #336) --
//! and a KV page capacity (`kv_capacity_pages`, auto-sized from
//! the pool in production; the machine's resource dimension). In-flight
//! admission is capped at `max_in_flight`; beyond N=8 the KV-RAM host
//! tier (core-06) provides overflow — a blocked head is admitted by
//! evicting a retained lane to the host tier, and a request whose KV
//! reservation exceeds the whole pool is rejected with
//! [`SubmitError::Oversized`]. One whose sequence (prompt + `max_tokens`)
//! is longer than `max_sequence_tokens` is rejected with
//! [`SubmitError::ContextExceeded`] (GitHub #166): the leaf never reserves
//! more than its `max_context` for one sequence, however empty the pool.
//! A prefill that the backend keeps failing ends its request with
//! [`FinishReason::Error`] after [`MAX_PREFILL_ATTEMPTS`] tries — at once
//! when the failed job cannot build its sequence again
//! ([`PrefillJob::builds_its_sequence`], GitHub #296). Every request a failed
//! prefill or decode round ends leaves one `ignis.request.engine_error` line
//! (GitHub #598).
//!
//! **Request-lifecycle spans (GitHub #81, ADR 0012)** — the full hierarchy
//! is documented once in `docs/design/tracing-spans.md`; this crate's own
//! piece is four `tracing` spans, each tagged `request_id = <RequestId>`
//! (the field `ignis_logging::trace_context` reads to derive `trace_id`,
//! never a separately generated id):
//!
//! - `ignis.admission` — [`Self::try_admit`], the lane-deal decision.
//! - `ignis.prefill` — the per-request accounting for one
//!   `Compute::prefill_step` call (the chunked-prefill call boundary,
//!   opened after the call returns, in the loop that already exists to
//!   record each job's progress — never around the call itself, which may
//!   batch several *different* requests' jobs together and so has no
//!   single `request_id` of its own).
//! - `ignis.decode.round` — the per-request accounting for one
//!   `Compute::decode_step` call (one span per request *per round*, opened
//!   in the existing per-lane outcome loop — same reasoning as prefill:
//!   the call itself may be a batch across lanes). This is the unit a
//!   decode CUDA graph is captured over; nothing finer is ever
//!   instrumented here (never per-token, never per-verified-token once MTP
//!   verify lands — see the design doc for that attach point).
//! - `ignis.completion` — [`Self::mark_done`].
//!
//! All four are opened and dropped on the model thread (GitHub #69), never
//! entered from — and never a tracing-parent of — the HTTP-ingress root
//! span `ignis-server` opens per request (a different OS thread); the two
//! sides are correlated by sharing the same `request_id`/`trace_id`, not by
//! `tracing`'s own parent-child span graph. See the design doc for why.

use std::sync::Arc;
use std::time::{Duration, Instant};

mod counted_room;
mod overtake;
mod prefill_entry;

use counted_room::CountedRoom;
use overtake::Overtakes;
use prefill_entry::EntryRules;

use crate::checkpoint::{
    CheckpointCapture, CheckpointEntry, CheckpointPool, KV_RAM_RESTORE_FLOOR_TOKENS,
    RetainedKind, RetainedStateOperation, ReuseSource, TierList, TierSet, TiersByKind,
};
use crate::admission::{
    ActiveAdmissionSnapshot, AdmissionProtection, AdmissionResources, PageShortageCandidate, ProtectionPhase,
    Rank, ResidentCandidate, RetainedLaneCandidate, admission_resources_fit, page_shortage_victims,
    choose_resident_candidate_victim, choose_retained_lane_victim, make_admission_protection,
    persistent_backfill_is_safe, protected_head_safe_without_temporal, protection_frontier_distance,
};
use crate::disk::{DiskTier, disk_file_bytes};
use crate::host::{
    DEFAULT_RETAINED_INTERACTIVE_TTL, HostEntry, HostTier, KvRamVictim, ResumePhase, RetainedBlob,
    RetainedKvRamEntry, Tier,
};
use crate::identity::{MatchKey, MediaKey, PromptContent, PromptKeys};
use crate::prefix::{PrefixCache, PrefixId, Retention, SpilledPrefixId};
use crate::question_cuts::QuestionCuts;
use crate::request::{CaptureLink, Request};
use crate::kept::{Keepers, KeptFor};
use crate::retained_slot::{RetainedHolder, RetainedSkip, RetainedSlotLedger};
use crate::scheduler::{
    CheckpointClaim, Compute, DecodeJob, DecodeOutcome, DiskBlob, DiskBlobMeta, DiskEvent, DiskOp, DiskOutcome,
    DiskSource, DiskTarget, KvRamEvent, KvRamMove, KvRamOutcome, Occupancy, PrefillJob, PrefillOutcome, RepairJob,
    RetainedAt, Scheduler, SharedPrefixClaim, PendingToken, TransferWaker,
};
use crate::structured::Verdict;
use crate::types::{
    BackfillClass, BoundaryLifetime, ComputeError, DecisionRead, DecodeParams, EngineMode,
    FanOutId, FinishReason, LaneId, N_DECODE_LANES, RequestClass, RequestId, RequestIds, RequestInput,
    RequestState, SchedEvent, SubmitError, TokenId,
};

/// Knobs for the concrete scheduler (v1 defaults; the KV-RAM host tier
/// will raise `max_in_flight` beyond N=8 in core-06).
pub struct SchedulerConfig {
    /// The loaded model id (what `Scheduler::model_id` reports; submissions
    /// naming another model are rejected).
    pub model: String,
    /// In-flight cap (Admitted + Prefilling + Running). Defaults to
    /// [`N_DECODE_LANES`]; host-tier overflow (core-06) raises it.
    pub max_in_flight: usize,
    /// Max requests grouped into one prefill batch per step. Defaults to
    /// [`N_DECODE_LANES`] (group everything eligible in one GPU batch).
    pub max_prefill_batch: usize,
    /// The KV block size in tokens (one KV page holds this many tokens):
    /// sets the per-request reservation granularity (core-05).
    pub kv_page_tokens: u32,
    /// The per-sequence token limit, prompt included — the leaf's
    /// `max_context` in production (GitHub #166). A request submitted
    /// without `max_tokens`, and with no `default_max_tokens`, may generate
    /// `this - prompt` tokens, reserves `ceil(this / kv_page_tokens)` pages
    /// and is completed when it reaches the limit (core-05: the reservation
    /// cannot grow mid-generation). A
    /// request whose prompt + `max_tokens` exceeds it is refused with
    /// [`SubmitError::ContextExceeded`].
    pub max_sequence_tokens: u32,
    /// The **default `max_tokens`** (ADR 0045, GitHub #309; the operator's
    /// `--model-default-max-tokens`): what a request that names no cap may
    /// generate, its reasoning included, clamped to what its prompt leaves of
    /// `max_sequence_tokens`. `submit` writes it into the request's
    /// `params.max_tokens`, so it is enforced exactly as an explicit cap is.
    /// It also sizes the request's reservation. A decision, a constrained
    /// decode and a prefill-only request keep their own budget. `0` is none:
    /// such a request may generate to the end of the context. This
    /// `Default` is 0, so a CPU test sees the old rule unless it asks; the
    /// server's default is 38,912 (`config::DEFAULT_MAX_TOKENS`).
    pub default_max_tokens: u32,
    /// The fewest rows a prefill chunk runs on the model's prompt route
    /// (GitHub #1032): the leaf's own number
    /// (`ignis_core::gdn_layer::prompt_route_tokens`, one switch the kernel and
    /// the scheduler read). A narrower chunk runs other kernels, in other bits,
    /// so a question's prompt is cut under it nowhere what is kept decides
    /// ([`crate::question_cuts::QuestionCuts`]). 1, this `Default`, for a
    /// backend that reads every width alike: no cut of a question moves.
    pub prompt_route_tokens: u32,
    /// The KV pool capacity in pages (core-05: the admission machine's
    /// resource dimension; production auto-sizes this from the pool,
    /// tests pass small values to drive contention).
    pub kv_capacity_pages: u32,
    /// The leaf's device-resident sequence-slot capacity (P4-07, GitHub
    /// #125; `ignis_seq_pool_spec::slot_count` on the leaf side): a
    /// **separate** resource dimension from decode lanes — a request
    /// occupies a resident slot from its first prefill chunk (`Prefilling`,
    /// before it ever holds a decode lane) until it completes, is
    /// cancelled, or is evicted. Defaults to [`N_DECODE_LANES`], matching
    /// the leaf's own default `slot_count`.
    pub resident_slot_capacity: u32,
    /// The KV-RAM host tier capacity in bytes (core-06, P4-07 GitHub #125:
    /// the host-RAM budget for evicted (suspended) request snapshots — a
    /// byte budget, not a page or lane count, since a snapshot's fixed GDN
    /// floor is paid regardless of prompt length; production exposes this
    /// as an operator flag, tests pass small values to drive contention).
    pub host_capacity_bytes: u64,
    /// The serving prefill chunk width, in tokens (P3-01, ADR 0018): the
    /// scheduler sends at most this many tokens of a request's remaining
    /// prompt per `advance()`, so a long prefill costs the decode lanes one
    /// chunk of latency instead of the whole span. Must be `<=` the width
    /// the program scratch was reserved for at model load (P2-01 / #83) —
    /// resolve against that bound with [`resolve_serving_chunk_tokens`]
    /// before constructing this config. It is the width while at least one
    /// lane is decode-ready; [`SchedulerConfig::solo_chunk_tokens`] is the
    /// one while none is.
    pub serving_chunk_tokens: u32,
    /// The **solo width** (GitHub #489, ADR 0018): the prefill
    /// chunk while no lane is decode-ready, so nobody waits for it. A lane is
    /// decode-ready from the end of its request's prefill until the request
    /// ends, holding a lane or waiting for one; a suspended one is not. The
    /// scheduler picks between the two widths at every chunk boundary. At
    /// least `serving_chunk_tokens`, and within the width the load reserved
    /// its prefill scratch for, which is the wider of the two. `None`: every
    /// chunk is `serving_chunk_tokens` wide.
    pub solo_chunk_tokens: Option<u32>,
    /// How a solo read's spans are cut (GitHub #946,
    /// [`crate::solo_read::SoloRead`]), on a load whose spans wider than
    /// the prefill chunk keep the served cut's bits only after a first span
    /// at the chunk and from a grid (Qwen4-35B-A3B): a read's first span at
    /// the chunk, or at a width proven from the prompt's first token, its
    /// wide ones from the grid, under `auto` each as wide as the timed spans
    /// predict within a wait bound, the load's first wide one untimed (GitHub
    /// #969).
    /// `None`: every solo chunk is `solo_chunk_tokens` wide.
    pub solo_read: Option<crate::solo_read::SoloRead>,
    /// The **decode share** (GitHub #306): the part of the model's time the
    /// decoding lanes keep while a prompt prefills. After a chunk that took
    /// `t`, the next chunk waits until they have decoded for
    /// `t * share / (1 - share)`, unless no lane is decoding, when it runs at
    /// once. 0 is ADR 0018's one decode round per chunk; it must be below 1.
    pub decode_share: f64,
    /// The **overtake share** (spec #767, GitHub #769): the part of the
    /// prefill lane holder's prefill time that **overtakes** may take. At a
    /// chunk boundary of the holder, a waiting request whose whole uncached
    /// tail fits one chunk may run it in the next prefill call instead, while
    /// the wall time overtakes have spent against the holder is below the
    /// holder's own prefill time so far times `share / (1 - share)`. 0 is
    /// none, scheduling exactly as without it; it must be below 1.
    pub overtake_share: f64,
    /// How many overtakes may pass a waiting request that could have
    /// overtaken too, having arrived before them (GitHub #769), before it
    /// goes first in the next one. At least 1.
    pub overtake_max_passes: u32,
    /// Cross-request state reuse (GitHub #186, ADR 0029; the operator's
    /// `--reuse-prompt`). On by default. Off means exactly nothing happens:
    /// no request captures a prompt checkpoint and none claims one, so a cold
    /// bench measures a cold engine and a correctness oracle prefills every
    /// prompt it is given.
    pub prompt_reuse: bool,
    /// Whether the generation opener's page **rides the capture** (ADR 0029,
    /// GitHub #306, #508,
    /// #649; the server decides it at load, by the model's family, the card's
    /// GPU generation and a measurement switch). On, a request that can
    /// capture a prompt checkpoint publishes nothing at its opener's page
    /// floor: the capture hands those pages over as a **pages-only link**, and
    /// the prefill is cut once, at the opener -- Flash-Next and the 27B on
    /// every card. Off, they are a chained prefix with an image, published at
    /// a cut of their own (#187) -- only the 27B on Blackwell, or with no card
    /// read, under `IGNIS_SECOND_TAIL_CUT=1`: that cut measured 45-55 ms per
    /// request on the RTX 5090.
    pub opener_page_rides_capture: bool,
    /// GitHub #622 (ADR 0095): how many positions behind its frontier a
    /// sequence of the leaf's pool still writes -- 1 on a 27B load built for
    /// its MTP head, 0 on every other. There the page holding a frontier's
    /// last position is every holder's own copy, so a capture may lend the
    /// copy of its prefix's last page with the pages this ledger moves: a page
    /// this ledger charges to that prefix, and which the load's
    /// `ignis_core::seq::holder_page_reserve` keeps back from admission. A
    /// capture that lent more than this past what the ledger moves is released.
    pub kv_holder_lag: u32,
    /// The load's **retained slots** (GitHub #215, #281, ADR 0030; the
    /// operator's `--reuse-retained-device` and `--reuse-retained-host` together): how
    /// many images of mutable state retained state may hold, prompt
    /// checkpoints and shared prefixes alike -- the pool's device slots
    /// first, then its host slots, in production. Every publish and every
    /// capture takes one; when none is free, retained state gives one up, and
    /// when nothing can, the publish or capture is skipped. With
    /// `prompt_reuse` off only live siblings' heads take one (the server
    /// resolves that to 0 unless the operator names a count). Tests pass small
    /// values to drive exhaustion.
    pub retained_slots: u32,
    /// How long a retained Interactive checkpoint in KV-RAM keeps its class's
    /// priority after its conversation last used it (GitHub #190; the
    /// operator's `--reuse-retained-interactive-ttl`). Past it the entry ranks as
    /// an Agent's would, so conversations nobody is coming back to cannot
    /// hold KV-RAM against every subagent.
    pub retained_interactive_ttl: Duration,
    /// The loaded model's way to close a reasoning block, which a request's
    /// thinking budget forces once spent (2026-09-24,
    /// [`crate::thinking_budget`]). `None` makes every budget inert.
    pub thinking_close: Option<Arc<crate::thinking_budget::ThinkingClose>>,
    /// The KV-disk tier's byte budget (spec vram-budget/03, ADR 0045): the
    /// load's effective one, `min(--kv-disk-bytes, volume free - margin)`.
    /// 0 is no tier, and then the scheduler takes exactly the paths it took
    /// before the tier existed.
    pub kv_disk_capacity_bytes: u64,
    /// The prompt tokens a retained match on KV-disk must reuse beyond the
    /// best match above it: the restore floor the load names, its family's
    /// unless the operator does.
    pub kv_disk_restore_floor_tokens: u32,
}

/// The wall clock the scheduler reads (GitHub #190): `Instant::now` in
/// production, a hand-driven one in the tests that need idle time to pass.
/// Nothing else in scheduling reads it — ticks order, this only measures how
/// long retained state has sat unused.
pub type Clock = Arc<dyn Fn() -> Instant + Send + Sync>;

/// The serving prefill chunk width's default, in tokens (ADR 0018): the
/// measured 1,024-token chunk from the G2 gate run (`records-2026-11-27:docs/archive/ROADMAP.md`).
/// P3-01 is CPU-only (driven through the `Compute` seam with `MockCompute`),
/// so this is the value CPU tests and this config's [`Default`] use; wiring
/// a real `--features cuda` load's actual reserved width through
/// [`resolve_serving_chunk_tokens`] is `crates/runtime`'s job, not this
/// crate's.
pub const DEFAULT_SERVING_CHUNK_TOKENS: u32 = 1024;

/// Consecutive failed `prefill_step` calls a request survives (GitHub
/// #166): a single fault is retried on the next advance (core-04), but one
/// that keeps repeating is not transient, and retrying it every advance
/// spins the model thread. The attempt that reaches this ends the request
/// with [`FinishReason::Error`].
pub const MAX_PREFILL_ATTEMPTS: u32 = 3;

/// The overtake share `ignis-server` runs with when nothing sets one, in
/// percent (spec #767, GitHub #777): the value measured on the RTX 5090
/// (docs/findings/2026-12-02-the-overtake-share-measured-on-the-rtx-5090.md),
/// the server's `model.overtake_share`. The scheduler's own default stays 0.
pub const DEFAULT_OVERTAKE_SHARE_PERCENT: u32 = 25;

/// How many overtakes may pass a waiting request by default before it goes
/// first in the next one (spec #767, GitHub #769): the scheduler's default
/// and the server's `model.overtake_max_passes`.
pub const DEFAULT_OVERTAKE_MAX_PASSES: u32 = 2;

/// What a prefill job claimed, as the line a failed request leaves names it
/// (GitHub #598): a shared prefix, a prompt checkpoint and where it lives, or
/// nothing.
fn claim_named(job: &PrefillJob) -> String {
    match (&job.checkpoint, &job.shared_prefix) {
        (Some(claim), _) => format!(
            "prompt checkpoint of request {}, {} tokens, from {}",
            claim.publisher,
            claim.tokens,
            claim.source.as_str()
        ),
        (None, Some(claim)) => format!("shared prefix of request {}, {} tokens", claim.publisher, claim.tokens),
        (None, None) => "none".into(),
    }
}

/// The media identity of `input`'s prompt, for the content match key
/// (GitHub #189, #193).
///
/// Empty — and allocation-free — for a text-only request. The key's media
/// slot is decided by *what* is mixed in, and taking exactly the processor's
/// per-item content digest and grid out of the items is that decision: two
/// encodes of one image name the same item, the same bytes resized to another
/// grid do not.
fn media_keys(input: &RequestInput) -> Vec<MediaKey> {
    match &input.multimodal {
        None => Vec::new(),
        Some(multimodal) => multimodal.media.iter().map(MediaKey::from).collect(),
    }
}

/// The prompt tokens `r`'s next prefill chunk carries: its remaining span up
/// to `serving_chunk` tokens, cut where a second media item would begin
/// (GitHub #178: one media item per chunk).
///
/// And cut short, when it would leave a last chunk narrower than the
/// request's [`RequestInput::prefill_tail`], so that the last chunk keeps
/// that many (GitHub #260): an attention readout is read where the layer's
/// prompt route materialized its keys, and a chunk of eight tokens or fewer
/// takes a route that materializes none. A tail that cannot be kept — a
/// remainder already narrower than it — is left as it is, and the leaf fails
/// that question loudly.
///
/// A question's chunk ends where its [`QuestionCuts`] say (GitHub #1032),
/// which hold a media item to a chunk and more of a tail than that one.
fn chunk_take(r: &Request, serving_chunk: u32) -> u32 {
    chunk_take_from(r, r.prefill_progress, serving_chunk)
}

/// [`chunk_take`] for `r`'s chunk starting at `start` rather than at its
/// progress: what a claim not yet taken would leave it (GitHub #769).
fn chunk_take_from(r: &Request, start: u32, serving_chunk: u32) -> u32 {
    let remaining = r.input.tokens.len() as u32 - start;
    if let Some(cuts) = &r.cuts {
        return cuts.chunk_end(start, serving_chunk) - start;
    }
    let take = remaining.min(serving_chunk);
    let take = match &r.input.multimodal {
        Some(multimodal) => multimodal.cap_chunk(start, take),
        None => take,
    };
    let tail = r.input.prefill_tail() as u32;
    let left = remaining - take;
    if left > 0 && left < tail && remaining > tail {
        remaining - tail
    } else {
        take
    }
}

/// What holding a pending token to its grammar did (GitHub #587).
enum Held {
    /// The draw passed: it waits as it was drawn.
    Kept,
    /// A miss, repaired: this token waits in the draw's place.
    Repaired(TokenId),
    /// The request ends: a stop where the answer is complete, or a miss the
    /// engine could not repair.
    Ended(FinishReason),
}

/// The `</think>` the leaf redirects an EOS to for `r`'s next draw (GitHub
/// #315, ADR 0048): while a request that starts inside its reasoning block
/// has not been seen closing it, on a scheduler with a close configured.
/// `None` under `ignore_eos`, which hands the leaf no stop id to redirect.
fn reasoning_close(config: &SchedulerConfig, r: &Request) -> Option<TokenId> {
    let close = config.thinking_close.as_deref()?;
    let params = r.input.params;
    (params.starts_in_reasoning && !params.ignore_eos && r.thinking.closed_at().is_none()).then(|| close.think_end())
}

/// `take` tokens from `start`, cut so the chunk ends on `point` when it would
/// run past it; a `point` at or behind `start` (0 included) cuts nothing.
fn cut_at(start: u32, take: u32, point: u32) -> u32 {
    if point > start { take.min(point - start) } else { take }
}

/// Whether a chunk of `take` tokens from `start` reaches `point` — the chunk
/// a publish or a capture at `point` happens on (0 is no point).
fn lands_on(start: u32, take: u32, point: u32) -> bool {
    point > start && point - start <= take
}

/// The drafter floor of a prefill job ending at `end` (GitHub #506): the
/// earliest of `points` at or past `end`, minus the drafter window, or 0 when
/// the window reaches back past the prompt's start. A point inside the job is
/// none of its business: an image is taken only where a job ends, so one there
/// was not cut at. `points` holds the prompt's end, which no job passes.
fn drafter_floor(points: impl IntoIterator<Item = u32>, end: u32) -> u32 {
    let window = crate::speculation::DFLASH2_WINDOW_TOKENS as u32;
    points.into_iter().filter(|&at| at >= end).min().unwrap_or(end).saturating_sub(window)
}

/// The capture point `at` a chunk of `take` tokens from `start` may take: `at`
/// itself, or 0 when `held` says the checkpoint pool already holds that
/// content (GitHub #189). `held` walks the prompt's match chain, so it is
/// asked only when the chunk lands on `at` — a point further along (or behind)
/// is left as it is and judged on the chunk that reaches it (GitHub #197).
fn capture_unless_held(start: u32, take: u32, at: u32, held: impl FnOnce() -> bool) -> u32 {
    if lands_on(start, take, at) && held() { 0 } else { at }
}

/// The tokens `input` may generate (GitHub #166): its `max_tokens`, or —
/// absent that — the server's default cap (ADR 0045), or with none whatever
/// the per-sequence limit leaves after the prompt. The default never asks for
/// more than that either: a long prompt gets what is left, never a refusal.
///
/// Zero for a **decision** (GitHub #238): it generates nothing, so its
/// whole-sequence reservation is its prompt. That is one `if` rather than a
/// second reservation path because every caller of this — `submit`'s context
/// check and [`sequence_tokens`] both — wants the same answer, and a
/// decision admitted on prompt + `max_tokens` would be refused for a budget
/// it was never going to spend.
///
/// The schedule's length for a **constrained decode** (GitHub #242), for the mirror of
/// that reason: it emits at most one token per step and `max_tokens` is
/// meaningless to it, so a constrained decode admitted on some other number would
/// either reserve pages it cannot use or be cut off mid-number.
///
/// It is the budget and, for a schedule with no terminator, also what ends
/// the run — `remaining_work` reaching 0 is the schedule being spent — which
/// is why the two are one number and not two. A schedule that names a
/// terminator (GitHub #255) may stop before it; this still reserves the
/// whole length, because the reservation is made at submit and which round
/// closes the shape is not known then.
fn generation_budget(config: &SchedulerConfig, input: &RequestInput) -> u32 {
    if input.ends_at_prefill() {
        return 0;
    }
    if let Some(schedule) = &input.constrained {
        return u32::try_from(schedule.len()).unwrap_or(u32::MAX);
    }
    input
        .params
        .max_tokens
        .or_else(|| default_cap(config, input))
        .unwrap_or_else(|| context_left(config, input))
}

/// What `input`'s prompt leaves of the per-sequence limit.
fn context_left(config: &SchedulerConfig, input: &RequestInput) -> u32 {
    config
        .max_sequence_tokens
        .saturating_sub(u32::try_from(input.tokens.len()).unwrap_or(u32::MAX))
}

/// The server's default cap `input` runs under (ADR 0045), clamped to what
/// its prompt leaves of the context: `None` when the server has none, or
/// when the request names its own, generates nothing or follows a schedule.
/// The one place that decides it -- [`generation_budget`] reads it, and
/// `submit` writes it where an explicit `max_tokens` would be.
fn default_cap(config: &SchedulerConfig, input: &RequestInput) -> Option<u32> {
    let applies = input.params.max_tokens.is_none()
        && config.default_max_tokens > 0
        && !input.ends_at_prefill()
        && !input.is_constrained();
    applies.then(|| config.default_max_tokens.min(context_left(config, input)))
}

/// The whole-sequence reservation handed to the leaf: prompt + generation
/// budget. `submit` refuses anything over `max_sequence_tokens`, so for an
/// admitted request this always fits.
fn sequence_tokens(config: &SchedulerConfig, input: &RequestInput) -> u32 {
    (input.tokens.len() as u64 + u64::from(generation_budget(config, input))).min(u32::MAX as u64)
        as u32
}

/// Resolve a serving-time chunk width against the width the program scratch
/// was reserved for at model load (P2-01 / #83, ADR 0018): narrowing at
/// serving time is free (the scratch was reserved for at least this many
/// tokens), widening is refused — the scratch was never reserved to serve a
/// wider chunk, and silently widening would run past it.
pub fn resolve_serving_chunk_tokens(requested: u32, load_width: u32) -> Result<u32, String> {
    if requested > load_width {
        return Err(format!(
            "serving chunk width {requested} exceeds the {load_width}-token width reserved at model load"
        ));
    }
    Ok(requested)
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            model: String::new(),
            max_in_flight: N_DECODE_LANES,
            max_prefill_batch: N_DECODE_LANES,
            kv_page_tokens: 16,
            prompt_route_tokens: 1,
            max_sequence_tokens: 8192,
            default_max_tokens: 0,
            // Eight full sequences fit by default: the resource dimension
            // of the admission machine is dormant unless the capacity is
            // tightened (or the pool is auto-sized smaller in production).
            kv_capacity_pages: (N_DECODE_LANES * (8192 / 16)) as u32,
            resident_slot_capacity: N_DECODE_LANES as u32,
            // A generous default headroom for CPU tests (`MockCompute`'s
            // `Compute::evict` reports a nominal 1-byte snapshot per
            // request, GitHub #125) — production wires the operator's own
            // byte flag rather than this default.
            host_capacity_bytes: (N_DECODE_LANES * (8192 / 16)) as u64,
            serving_chunk_tokens: DEFAULT_SERVING_CHUNK_TOKENS,
            // A test that narrows the chunk to drive several of them is not
            // widened behind its back.
            solo_chunk_tokens: None,
            solo_read: None,
            decode_share: 0.0,
            overtake_share: 0.0,
            overtake_max_passes: DEFAULT_OVERTAKE_MAX_PASSES,
            // GitHub #186: on by default (ADR 0029), with a slot per lane -- a
            // fixed test default, not the server's (`--reuse-retained-device` and
            // `--reuse-retained-host`, GitHub #281). A test that wants exhaustion
            // asks for it by setting fewer here.
            prompt_reuse: true,
            opener_page_rides_capture: false,
            kv_holder_lag: 0,
            retained_slots: N_DECODE_LANES as u32,
            retained_interactive_ttl: DEFAULT_RETAINED_INTERACTIVE_TTL,
            thinking_close: None,
            kv_disk_capacity_bytes: 0,
            kv_disk_restore_floor_tokens: KV_DISK_RESTORE_FLOOR_TOKENS,
        }
    }
}

/// KV-disk's restore floor where no family names one (spec vram-budget/03):
/// the 27B's, the larger of the two, since a load whose prefill speed is
/// unknown should take the cautious one.
pub const KV_DISK_RESTORE_FLOOR_TOKENS: u32 = 16_384;

/// How long the disk tier takes no new write after one failed (spec
/// vram-budget/03): a volume that just errored is not asked again on every
/// step while the request that wanted the room waits.
pub const KV_DISK_WRITE_BACKOFF: Duration = Duration::from_secs(1);

/// How long no live sequence moves off the device after a windowed move into
/// KV-RAM failed (GitHub #309): the victim decodes meanwhile, rather than
/// starting the same failing copy again in the advance it failed in.
pub const KV_RAM_MOVE_BACKOFF: Duration = Duration::from_secs(1);

/// How KV-RAM keeps room standing for the checkpoint the device pushes to it
/// next (GitHub #828, ADR 0045), through the write to KV-disk that push would
/// start, started ahead. A load keeps the default; the other two are for
/// tests ([`ConcreteScheduler::with_room_standing`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RoomStanding {
    /// None kept: the push makes its room itself, as before #828.
    Off,
    /// The write ahead only when the disk takes its blob without deleting a
    /// file: on a ledger full of older files, none.
    WithoutDeleting,
    /// The write ahead also when the disk deletes files ranking below its
    /// blob for it, the files the push's own write would delete. The default:
    /// a full ledger is a long session's steady state, and there it keeps the
    /// room standing (`kv_disk_bench_replay.rs`).
    #[default]
    Displacing,
}

/// What KV-RAM's room standing plans from (GitHub #828): the device's next
/// push, and what KV-RAM and the disk hold, the counted room among the disk's
/// bytes (GitHub #920), so a write it turned away is planned again once it is
/// let go.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RoomPlan {
    next: crate::checkpoint::CheckpointId,
    kv_ram: (u64, usize, usize),
    disk: (u64, usize, usize),
}

/// The departure of KV-RAM's next victim that a write for retained state
/// gives way to, making a move into KV-RAM its room (GitHub #766, #922).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GivesWay {
    /// The bytes of the blob whose file the departure writes, a file that
    /// belongs to the move, or `None` for retained state given up.
    file: Option<u64>,
    /// The retained state departing (GitHub #918), `None` for a live
    /// snapshot's demotion.
    departing: Option<RetainedBlob>,
}

/// Whether a victim moved, and how (spec vram-budget/03).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Moved {
    /// It left the device in this call (into KV-RAM, synchronously).
    Now,
    /// A move is under way (to the disk, or KV-RAM making room by sending
    /// something there): the room comes on a later advance, and the request
    /// that needed it waits for it.
    Started,
    /// Nothing could move.
    Nothing,
}

/// Whether KV-RAM can take a live snapshot (spec vram-budget/03).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KvRamRoom {
    /// It can, now.
    Made,
    /// Not yet: something is on its way from KV-RAM to the disk.
    Coming,
    /// It cannot.
    None,
}

/// Whether a blob KV-RAM gives up went to the disk (spec vram-budget/03).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Demotion {
    /// Its file is being written; KV-RAM keeps it until the file commits.
    Started,
    /// The disk is writing another file.
    Busy,
    /// The disk cannot take it.
    Refused,
}

/// A spill to KV-disk under way, the scheduler's half (spec vram-budget/03):
/// what the backend's report of it ending settles.
#[derive(Debug, Clone, Copy)]
enum Spill {
    /// A live sequence leaving the device straight for the disk. It keeps its
    /// pages, its resident slot and its lane until the file commits.
    Device {
        request: RequestId,
        resume_phase: ResumePhase,
        lane: Option<LaneId>,
        restore_pages: u32,
    },
    /// A live snapshot leaving KV-RAM, which keeps it until the file commits.
    KvRam { request: RequestId },
    /// A retained blob leaving KV-RAM, to make room there for `room_for`;
    /// its `bytes` there are what its commit gives back (GitHub #766).
    Retained { blob: RetainedBlob, room_for: RoomFor, bytes: u64 },
}

/// What a retained blob KV-RAM sends to the disk makes room for there
/// (GitHub #765, ADR 0045).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RoomFor {
    /// A live victim moving off the device.
    Live,
    /// Other retained state.
    Retained,
}

impl Spill {
    /// Whether this write makes a live move's room (GitHub #765, ADR 0045):
    /// every spill but a retained blob's sent to make room for retained
    /// state, which holds back no live move and gives way to one that needs
    /// the disk.
    fn makes_live_room(&self) -> bool {
        !matches!(self, Spill::Retained { room_for: RoomFor::Retained, .. })
    }
}

/// Whether a live move, or the room an admission needs, can be made in this
/// advance, read without side effects (GitHub #765, #766, ADR 0045).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CanMove {
    Yes,
    No,
    /// Only a volume at its margin stops it: the disk's ledger takes the live
    /// file of these bytes, and the volume does not. Read without side
    /// effects, the refusal is the caller's to tell
    /// ([`ConcreteScheduler::refuse_disk_write`]), once per entry into the
    /// refusing state (spec vram-budget/03 AC 14).
    VolumeRefuses(u64),
}

impl CanMove {
    /// `self` or `other`, for a move that can start by either of two files:
    /// it can when either can, and the volume stops it when it stops one
    /// and the ledger the other.
    fn or(self, other: Self) -> Self {
        match (self, other) {
            (CanMove::Yes, _) | (_, CanMove::Yes) => CanMove::Yes,
            (CanMove::VolumeRefuses(bytes), _) | (_, CanMove::VolumeRefuses(bytes)) => CanMove::VolumeRefuses(bytes),
            (CanMove::No, CanMove::No) => CanMove::No,
        }
    }
}

/// The residency tier a moved live sequence waits in to come back (ADR
/// 0045).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Below {
    KvRam,
    Disk,
}

/// A live sequence off the device, waiting to come back (ADR 0045).
#[derive(Debug, Clone, Copy)]
struct MovedSequence {
    rank: Rank,
    below: Below,
    /// The reservation it comes back into.
    pages: u32,
    /// Whether it can come back now: not while it is on its way from KV-RAM
    /// to the disk.
    ready: bool,
}

/// What a pass of the first-victim path may give up for room (GitHub #445).
#[derive(Debug, Clone, Copy)]
enum GiveUp {
    /// Retained state kept for no open scope (GitHub #1030), and nothing
    /// else: the room is for retained state itself.
    UnkeptState,
    /// Retained state, and nothing else.
    RetainedState,
    /// Retained state, then the claims of the requests waiting below an
    /// entry of this rank (ADR 0045).
    ClaimsBelow(Rank),
}

/// Retained state chosen to go, for a retained slot or for pages.
enum RetainedVictim {
    Checkpoint(Box<CheckpointEntry>),
    Prefix(PrefixId),
}

/// The room held on the device for entries that have not come in yet (ADR
/// 0045's entry rule): their reservations and a resident slot each.
#[derive(Debug, Clone, Copy, Default)]
struct EntryRoom {
    pages: u32,
    slots: u32,
}

/// A live sequence on its way into KV-RAM a window at a time (GitHub #309):
/// it keeps its pages, its resident slot and its lane, and is in no round,
/// until the last window lands; its blob's bytes are KV-RAM's from the start.
#[derive(Debug, Clone, Copy)]
struct RamOut {
    request: RequestId,
    resume_phase: ResumePhase,
    lane: Option<LaneId>,
    restore_pages: u32,
    bytes: u64,
}

/// A live sequence on its way back from KV-RAM a window at a time (GitHub
/// #309): charged on the device and, if it resumes on one, its lane held;
/// not yet schedulable.
#[derive(Debug, Clone, Copy)]
struct RamIn {
    request: RequestId,
    lane: Option<LaneId>,
}

/// A restore from KV-disk under way (spec vram-budget/03): charged on the
/// device, not yet schedulable.
#[derive(Debug, Clone, Copy)]
enum Restore {
    /// A live sequence coming back, its lane already held.
    Live { request: RequestId, lane: Option<LaneId> },
    /// A checkpoint coming back into its claimant's own sequence.
    Checkpoint { request: RequestId, checkpoint: crate::checkpoint::CheckpointId },
}

/// The concrete N=8 resident-lane scheduler (v1). See the module docs
/// for the per-advance phase structure.
pub struct ConcreteScheduler {
    config: SchedulerConfig,
    compute: Arc<dyn Compute>,
    /// Where its request ids come from: its own count, or the one a
    /// server's loads share ([`Scheduler::share_request_ids`]).
    request_ids: RequestIds,
    /// The ids it issued, from its first to one past its latest: empty
    /// before its first. A shared count started elsewhere, so an id below
    /// them is another load's, not one this scheduler reaped.
    issued: std::ops::Range<RequestId>,
    requests: Vec<Request>,
    free_lanes: Vec<LaneId>,
    /// The last hard compute error (kernel fault) hit by an advance, if
    /// any.
    last_error: Option<ComputeError>,
    // ── core-05: the admission state machine ─────────────────────────────
    /// The pool capacity the machine admits against: `[N_DECODE_LANES]`
    /// lanes, `kv_capacity_pages` main-pool pages (the speculative
    /// backend pool is 0 until DFlash2 / MTP, v1.2 / v1.3).
    capacity: AdmissionResources,
    /// Main-pool pages reserved by device-resident requests (over-
    /// reservation: charged in full at first materialization — P4-07,
    /// GitHub #125 moved this off the decode-lane deal, since the leaf
    /// reserves the pages the moment it materializes a sequence, at the
    /// first prefill chunk, not when a decode lane is later assigned —
    /// released when the sequence is released (completion, cancellation,
    /// or eviction).
    kv_used_pages: u32,
    /// Device-resident sequence slots in use (P4-07, GitHub #125): every
    /// request currently materialized on the leaf (`Request::resident`),
    /// `Prefilling` or `Running` alike. Charged/released in lockstep with
    /// `kv_used_pages` — see [`Self::materialize`] / [`Self::unmaterialize`].
    resident_slots_used: u32,
    /// The active protection (core-05): `None` while no head is blocked
    /// (or once the protected head has been dealt).
    protection: Option<AdmissionProtection>,
    /// The next protection epoch (protections start at epoch 1).
    protection_epoch: u64,
    // ── core-06: the KV-RAM host tier ──────────────────────────────────
    /// The host-RAM KV tier (core-06): holds evicted (suspended) request
    /// snapshots in two tiers (probation → protected); evictions are
    /// bounded by `host_capacity_bytes`.
    host: HostTier,
    /// The scheduling tick (a per-advance counter; the LRU `use_tick` for
    /// retained-lane victim selection).
    tick: u64,
    // ── core-07: the sibling prefix cache ──────────────────────────────
    /// The sibling prefix cache (core-07): shared KV prefixes of prompt
    /// heads (whole pages, refcounted); concurrent requests sharing a
    /// prefix skip the redundant prefill.
    prefix: PrefixCache,
    // ── GitHub #186: cross-request state reuse (ADR 0029) ───────────────
    /// The ledger of retained **prompt checkpoints**: the state of finished
    /// requests at their generation opener, which a later request whose prompt
    /// extends one resumes from instead of re-prefilling.
    checkpoints: CheckpointPool,
    /// The retained slots and who holds each (GitHub #215, ADR 0030): the one
    /// bound on the images retained state keeps on the device.
    retained: RetainedSlotLedger,
    /// The slot count last reported in a [`SchedEvent::RetainedSlots`] (none
    /// held before the first).
    reported_slots: u32,
    /// The device checkpoints whose partial tail page is a KV page of the
    /// pool (GitHub #215), by publisher: charged to `kv_used_pages` at
    /// capture, given back with the image.
    tail_pages: Vec<RequestId>,
    /// Wall time, for retained state's idle age (GitHub #190) and the
    /// decode share's hold (GitHub #306).
    clock: Clock,
    /// Until when the decode share holds the next prefill chunk (GitHub #306).
    prefill_held_until: Option<Instant>,
    /// The overtake share's account against the prefill lane's holder, and
    /// the overtake under way (GitHub #769).
    overtakes: Overtakes,
    /// GitHub #951: the latest time a lone prefill call of each width took,
    /// which a solo read's next-span hint takes for the span in flight.
    width_times: crate::solo_read::WidthTimes,
    // ── KV-disk, Tier 2 (spec vram-budget/03, ADR 0045) ─────────────────
    /// The disk tier's ledger, or `None` on a load without it.
    disk: Option<DiskTier>,
    /// The one spill and the one restore the tier keeps in flight (ADR
    /// 0045: one request per direction), by the blob each moves.
    spilling: Option<(DiskBlob, Spill)>,
    restoring: Option<(DiskBlob, Restore)>,
    /// Writes for retained state withdrawn for a live move (GitHub #828),
    /// whose blob stays out of KV-RAM's ranking until the backend reports its
    /// span back.
    withdrawn: Vec<(DiskBlob, RetainedBlob)>,
    /// The live move into KV-RAM and the one out of it under way, a window
    /// at a time (GitHub #309): at most one each way, and none into the
    /// device beside a restore from the disk.
    kv_ram_out: Option<RamOut>,
    kv_ram_in: Option<RamIn>,
    /// Until when the tier takes no new write, after one failed.
    disk_writes_paused_until: Option<Instant>,
    /// Until when no live sequence moves off the device, after a windowed
    /// move into KV-RAM failed.
    moves_out_paused_until: Option<Instant>,
    /// Whether the tier is turning writes away; a refusal is logged and
    /// counted once per entry into this state, not once per attempt.
    disk_refusing: bool,
    /// The counted room (GitHub #920, ADR 0045): the disk room an admission
    /// whose count passed in this advance counted for its live moves, by
    /// that entry, in file bytes, each file's room in the ledger and on the
    /// volume, and (GitHub #921) the KV-RAM bytes of a move it found room
    /// for in KV-RAM as it stands, or as the write for retained state giving
    /// way to it makes it (GitHub #922). Writes and pushes of retained state
    /// and other entries' counts read it as taken ([`Self::hold_counted_room`]),
    /// a push but for the bytes a departure makes (GitHub #918,
    /// [`Self::counted_kv_ram_beside_departure`]); it is let go at the top of
    /// the next advance, its KV-RAM bytes once the move takes them.
    counted_room: Vec<(RequestId, CountedRoom)>,
    /// The model thread's wall time in the last advance's transfer passes
    /// (GitHub #309): what pumping the moves cost it, apart from the link.
    transfer_pass_micros: u64,
    /// The device checkpoint KV-RAM last kept room standing for and its
    /// blob's bytes (GitHub #828), so the leaf is asked its size once.
    standing_for: Option<(crate::checkpoint::CheckpointId, u64)>,
    room_standing: RoomStanding,
    /// What room standing last planned from when it started no write, or
    /// its write failed (GitHub #828): it plans again only once that
    /// changes, so a volume that refuses or fails is not asked every advance.
    room_settled: Option<RoomPlan>,
}

impl ConcreteScheduler {
    /// A scheduler with the v1 defaults: `max_in_flight` and
    /// `max_prefill_batch` both [`N_DECODE_LANES`], default KV knobs.
    pub fn new(model: &str, compute: Arc<dyn Compute>) -> Self {
        Self::with_config(
            SchedulerConfig {
                model: model.into(),
                ..SchedulerConfig::default()
            },
            compute,
        )
    }

    /// A scheduler with explicit knobs (tests; the host tier will set
    /// `max_in_flight > N_DECODE_LANES` in core-06).
    pub fn with_config(config: SchedulerConfig, compute: Arc<dyn Compute>) -> Self {
        assert!(config.max_in_flight > 0, "in-flight cap must be non-zero");
        assert!(
            config.max_prefill_batch > 0,
            "prefill batch size must be non-zero"
        );
        assert!(config.kv_page_tokens > 0, "KV pages must hold tokens");
        assert!(
            config.max_sequence_tokens > 0,
            "the sequence reservation cap must be non-zero"
        );
        assert!(
            config.kv_capacity_pages > 0,
            "the KV pool must hold at least one page"
        );
        assert!(
            config.resident_slot_capacity > 0,
            "the leaf must hold at least one resident sequence slot"
        );
        assert!(
            config.serving_chunk_tokens > 0,
            "the serving prefill chunk width must be non-zero"
        );
        assert!(
            config.solo_chunk_tokens.is_none_or(|solo| solo >= config.serving_chunk_tokens),
            "the solo width ({:?}) must be at least the prefill chunk ({})",
            config.solo_chunk_tokens,
            config.serving_chunk_tokens
        );
        // GitHub #946: a solo read's grid, and its adaptive widths each above
        // the prefill chunk and within the solo width.
        if let Some(read) = &config.solo_read {
            assert!(read.grid > 0, "a solo read's grid must be non-zero");
            let (chunk, solo) = (config.serving_chunk_tokens, config.solo_chunk_tokens.unwrap_or(0));
            assert!(
                read.first.windows(2).all(|pair| pair[0] < pair[1]) && read.first.iter().all(|&width| width > chunk && width <= solo),
                "a solo read's first-span widths ({:?}) must ascend above the prefill chunk ({chunk}) to at most the solo width ({solo})",
                read.first
            );
            if let Some(adapt) = &read.adapt {
                let (chunk, solo) = (config.serving_chunk_tokens, config.solo_chunk_tokens.unwrap_or(0));
                assert!(
                    !adapt.widths.is_empty()
                        && adapt.widths.windows(2).all(|pair| pair[0] < pair[1])
                        && adapt.widths.iter().all(|&width| width > chunk && width <= solo),
                    "the adaptive solo widths ({:?}) must ascend above the prefill chunk ({chunk}) to at most the solo width ({solo})",
                    adapt.widths
                );
                assert!(!adapt.wait.is_zero(), "the solo read's wait bound must be non-zero");
            }
        }
        assert!(
            (0.0..1.0).contains(&config.decode_share),
            "the decode share must be in [0, 1), got {}",
            config.decode_share
        );
        assert!(
            (0.0..1.0).contains(&config.overtake_share),
            "the overtake share must be in [0, 1), got {}",
            config.overtake_share
        );
        assert!(config.overtake_max_passes > 0, "a waiting request must be passable at least once");
        Self {
            capacity: AdmissionResources {
                lanes: N_DECODE_LANES as u32,
                kv_pages: config.kv_capacity_pages,
                backend_pages: 0,
                resident_slots: config.resident_slot_capacity,
            },
            kv_used_pages: 0,
            resident_slots_used: 0,
            protection: None,
            protection_epoch: 1,
            host: {
                let mut host = HostTier::new(config.host_capacity_bytes);
                host.set_retained_interactive_ttl(config.retained_interactive_ttl);
                host
            },
            tick: 0,
            prefix: PrefixCache::new(config.kv_page_tokens),
            // GitHub #189: the pool holds what this backend's state was
            // produced under, so an entry it could not write into a sequence
            // is never offered to one.
            // GitHub #215: no slot means no publish and no capture is ever
            // asked for, without a second flag check at each site. With prompt
            // reuse off the slots given are for live siblings' heads alone.
            retained: RetainedSlotLedger::new(config.retained_slots),
            reported_slots: 0,
            tail_pages: Vec::new(),
            checkpoints: CheckpointPool::with_tiers(compute.blob_identity(), Self::tier_list(&config)),
            disk: (config.kv_disk_capacity_bytes > 0)
                .then(|| DiskTier::new(config.kv_disk_capacity_bytes, config.retained_interactive_ttl)),
            spilling: None,
            restoring: None,
            withdrawn: Vec::new(),
            kv_ram_out: None,
            kv_ram_in: None,
            disk_writes_paused_until: None,
            moves_out_paused_until: None,
            disk_refusing: false,
            counted_room: Vec::new(),
            transfer_pass_micros: 0,
            standing_for: None,
            room_standing: RoomStanding::default(),
            room_settled: None,
            config,
            compute,
            request_ids: RequestIds::default(),
            issued: 0..0,
            requests: Vec::new(),
            free_lanes: (0..N_DECODE_LANES).collect(),
            last_error: None,
            clock: Arc::new(Instant::now),
            prefill_held_until: None,
            overtakes: Overtakes::default(),
            width_times: crate::solo_read::WidthTimes::default(),
        }
    }

    /// The residency tiers retained state lives across: the device, then
    /// KV-RAM when it has room, then KV-disk when the load has the tier (spec
    /// vram-budget/03), each below the first with its restore floor. None
    /// below the device with prompt reuse off.
    fn tier_list(config: &SchedulerConfig) -> TierList {
        if !config.prompt_reuse {
            return TierList::device_only();
        }
        let mut tiers = vec![crate::checkpoint::ResidencyTier {
            source: ReuseSource::Device,
            restore_floor_tokens: 0,
        }];
        if config.host_capacity_bytes > 0 {
            tiers.push(crate::checkpoint::ResidencyTier {
                source: ReuseSource::KvRam,
                restore_floor_tokens: KV_RAM_RESTORE_FLOOR_TOKENS,
            });
        }
        if config.kv_disk_capacity_bytes > 0 {
            tiers.push(crate::checkpoint::ResidencyTier {
                source: ReuseSource::Disk,
                restore_floor_tokens: config.kv_disk_restore_floor_tokens.max(1),
            });
        }
        TierList::new(tiers)
    }

    /// The KV-disk tier's ledger (spec vram-budget/03), or `None` on a load
    /// without it (telemetry / tests).
    pub fn disk_tier(&self) -> Option<&DiskTier> {
        self.disk.as_ref()
    }

    /// Whether a KV-disk transfer is under way (tests).
    pub fn disk_busy(&self) -> bool {
        self.spilling.is_some() || self.restoring.is_some()
    }

    /// Whether any move is under way: a KV-disk transfer, or a live move
    /// through KV-RAM a window at a time (GitHub #309).
    pub fn transfer_busy(&self) -> bool {
        self.disk_busy() || self.kv_ram_out.is_some() || self.kv_ram_in.is_some()
    }

    /// The model thread's wall time in the last advance's transfer passes --
    /// polling the copies and IO under way, issuing the next windows,
    /// settling what ended (GitHub #309, test and measurement observability).
    pub fn transfer_pass_micros(&self) -> u64 {
        self.transfer_pass_micros
    }

    /// Whether a move off the device is under way: one at a time, and the
    /// room it makes is coming (spec vram-budget/03). A write to the disk
    /// counts only when it makes a live move's room (GitHub #765,
    /// [`Spill::makes_live_room`]).
    fn moving_out(&self) -> bool {
        self.spilling.is_some_and(|(_, spill)| spill.makes_live_room()) || self.kv_ram_out.is_some()
    }

    /// Whether a move onto the device is under way, from KV-RAM or from the
    /// disk: one at a time, so that two of them never share the link beside
    /// the expert stream (GitHub #309).
    fn moving_in(&self) -> bool {
        self.restoring.is_some() || self.kv_ram_in.is_some()
    }

    /// Read wall time from `clock` instead of `Instant::now` (tests that need
    /// retained state to sit idle for minutes without waiting for them, or
    /// chunks and rounds that take time).
    pub fn with_clock(mut self, clock: Clock) -> Self {
        self.clock = clock;
        self
    }

    /// Keep KV-RAM's room standing as `room` says (GitHub #828): a test seam,
    /// for the bench replay's control and for what a write ahead may delete.
    pub fn with_room_standing(mut self, room: RoomStanding) -> Self {
        self.room_standing = room;
        self
    }

    fn now(&self) -> Instant {
        (self.clock)()
    }

    /// GitHub #306: hold the next prefill chunk for the decode share of the
    /// time the one that started at `began` took -- unless it was every
    /// request's last, when the next chunk is a newcomer's and the hold ends.
    /// Nor after a chunk at the solo width (GitHub #489): no lane was decoding
    /// while it ran, so none is owed a share of its time. A lane dealt at its
    /// end, or restored, takes its share of the narrow chunks that follow; the
    /// prompt is not held a share of the wider one.
    fn hold_prefill(&mut self, began: Instant, last_chunk: bool, solo: bool) {
        let share = self.config.decode_share;
        if last_chunk || solo {
            self.prefill_held_until = None;
        } else if share > 0.0 {
            let now = self.now();
            let took = now.saturating_duration_since(began);
            self.prefill_held_until = Some(now + took.mul_f64(share / (1.0 - share)));
        }
    }

    /// Whether the decode share holds prefill this advance: its time has not
    /// run out and some lane is decoding to use it.
    fn prefill_held(&self) -> bool {
        self.prefill_held_until.is_some_and(|until| self.now() < until)
            && self
                .requests
                .iter()
                .any(|r| r.state == RequestState::Running && r.remaining_work > 0)
    }

    /// The prefill chunk width of this advance (GitHub #489, ADR
    /// 0018): the solo width while no lane is decode-ready, the prefill
    /// chunk while one is. Decided once per advance, before the batch is
    /// built, so the cut and the jobs agree even when admission evicts a
    /// lane in between. Under [`SchedulerConfig::solo_read`] (GitHub #946)
    /// the solo width is the most a lone read's span takes.
    fn chunk_width(&self) -> u32 {
        let narrow = self.config.serving_chunk_tokens;
        match self.config.solo_chunk_tokens {
            Some(solo) if solo > narrow && !self.requests.iter().any(Request::decode_ready) => solo,
            _ => narrow,
        }
    }

    /// GitHub #951: the tokens of request `i`'s next job if the scheduler
    /// sends it alone on a tick like this one (no lane decode-ready, the solo
    /// width `solo_width`), as it would cut it now: under a solo read's rules
    /// the width [`crate::solo_read::SoloRead::next_width`] gives with the
    /// span in flight (`job`) timed as
    /// [`crate::solo_read::SoloRead::in_flight`] guesses, else the solo
    /// width; then the prompt's tail rule, and the next publish point and
    /// generation opener where retained slots can take their images. 0 when
    /// `job` ends the prompt or nothing predicts the width.
    fn next_span(&self, i: usize, job: &PrefillJob, solo_width: u32) -> u32 {
        let r = &self.requests[i];
        let narrow = self.config.serving_chunk_tokens;
        let (start, width, total) = (job.start_position, job.tokens.len() as u32, r.input.tokens.len() as u32);
        let next = start + width;
        if next >= total {
            return 0;
        }
        let next_width = match &self.config.solo_read {
            Some(read) => {
                let Some(took) = read.in_flight(narrow, width, &r.span_times, &self.width_times) else {
                    return 0;
                };
                read.next_width(narrow, solo_width, start, width, total - start, &r.span_times, &self.width_times, took)
            }
            None => solo_width,
        };
        let take = chunk_take_from(r, next, next_width);
        if self.config.retained_slots == 0 {
            return take;
        }
        let page = self.config.kv_page_tokens;
        let take = cut_at(next, take, r.publish_point_past(page, next));
        let opener = if self.config.prompt_reuse && !r.input.is_question() { r.checkpoint_point(page) } else { 0 };
        cut_at(next, take, opener)
    }

    /// The KV-RAM tier, for observation.
    pub fn host(&self) -> &HostTier {
        &self.host
    }

    /// The requests still being served, in id order — what separates a
    /// sibling's prefix from a retained one (GitHub #190): the publisher of a
    /// retained prefix is not among them. One pass over the requests, so a
    /// look reads it once and then asks it of every publisher it meets (#222).
    fn live_requests(&self) -> Vec<RequestId> {
        let mut live: Vec<RequestId> = self
            .requests
            .iter()
            .filter(|r| r.state != RequestState::Done)
            .map(|r| r.id)
            .collect();
        live.sort_unstable();
        live
    }

    /// Requests currently in flight (Admitted + Prefilling + Running).
    fn in_flight(&self) -> usize {
        self.requests
            .iter()
            .filter(|r| r.state != RequestState::Done)
            .count()
    }

    /// The active protection (core-05), for telemetry / observability:
    /// `None` while no head is blocked (or once the protected head has
    /// been dealt).
    pub fn protection(&self) -> Option<&AdmissionProtection> {
        self.protection.as_ref()
    }

    /// The main-pool pages currently reserved by running requests
    /// (core-05; telemetry: the `kv_used` dimension).
    pub fn kv_used_pages(&self) -> u32 {
        self.kv_used_pages
    }

    /// The KV-RAM host tier (core-06): the bounded host-RAM budget for
    /// evicted (suspended) request snapshots (telemetry / tests).
    pub fn host_tier(&self) -> &HostTier {
        &self.host
    }

    /// The cumulative `sibling_prefix_reused_tok` counter (core-07, design
    /// §5): every prompt token a sibling skipped through a cached prefix.
    /// The telemetry writer (`server-02`) exposes this (and the per-request
    /// [`SchedEvent::PrefixReused`] events).
    pub fn sibling_prefix_reused_tok(&self) -> u64 {
        self.prefix.reused_tok()
    }

    /// The KV pages the sibling prefix cache pins in the pool (core-07):
    /// the shared prefixes' pages, charged to the pool exactly once (for
    /// every claimant) — a `1 main + N subagents` load pins one shared
    /// prefix, not `N` copies. Exposed for the pool-accounting invariant
    /// (tests) and telemetry.
    pub fn prefix_pinned_pages(&self) -> u32 {
        self.prefix.pinned_pages()
    }

    /// The shared sibling prefix `request` reuses (core-07), if any: the
    /// cached entry's id + the leading prompt tokens it skips.
    ///
    /// Observation only. What actually reaches the leaf is
    /// [`PrefillJob::shared_prefix`](crate::scheduler::PrefillJob), carried
    /// on the request's first job (P4-10, GitHub #126) — the backend cannot
    /// ask the scheduler for it, because it needs it at the moment it builds
    /// the sequence.
    pub fn shared_prefix_of(&self, request: RequestId) -> Option<(u64, u32)> {
        self.requests
            .iter()
            .find(|r| r.id == request)
            .and_then(|r| r.prefix_entry.map(|e| (e, r.shared_prefix_tokens)))
    }

    /// The main-pool pages available to the admission state machine
    /// (core-07): the configured capacity minus the pages the sibling
    /// prefix cache pins (core-07: the cache's pages are in the pool, so
    /// the machine's feasibility arithmetic runs against the remainder —
    /// consistent with [`Self::fits`]'s full accounting, which counts the
    /// cache's charge in `kv_used_pages`). A cache that pins too many
    /// pages cannot starve the machine: an entry drops as soon as its last
    /// claimant is gone (the cache never pins pages no live request needs).
    /// The KV-RAM device pool of retained prompt checkpoints (GitHub #186):
    /// what is retained, what it costs, what it has saved (telemetry / tests).
    pub fn checkpoint_pool(&self) -> &CheckpointPool {
        &self.checkpoints
    }

    /// The retained slots this scheduler hands out (GitHub #215): 0 with
    /// prompt reuse off.
    pub fn retained_slot_count(&self) -> u32 {
        self.retained.capacity()
    }

    /// The retained slots a prefix or checkpoint image holds right now.
    pub fn retained_slots_in_use(&self) -> u32 {
        self.retained.in_use()
    }

    /// The resident slots charged right now (P4-07, GitHub #125): one per
    /// sequence the device holds or a restore is building (tests).
    pub fn resident_slots_in_use(&self) -> u32 {
        self.resident_slots_used
    }

    /// The KV pages device checkpoints hold of their own (GitHub #215): one
    /// per checkpoint whose opener ends inside a page, charged in
    /// [`Self::kv_used_pages`].
    pub fn retained_tail_pages(&self) -> u32 {
        self.tail_pages.len() as u32
    }

    fn available_capacity(&self) -> AdmissionResources {
        AdmissionResources {
            lanes: self.capacity.lanes,
            kv_pages: self.capacity.kv_pages.saturating_sub(
                // GitHub #215: each device checkpoint's own tail page too.
                (self.prefix.pinned_pages() + self.tail_pages.len() as u32)
                    // GitHub #186: pages held *only* by retained checkpoints
                    // are not occupied as far as this arithmetic is
                    // concerned. They come back the instant a live request
                    // needs them (`Self::reclaim_retained`), so counting them
                    // here would let retained state open a protection — that
                    // is, make a live request *wait* for a bet that has
                    // already been given up. ADR 0029: retained state never
                    // delays or refuses an admission.
                    //
                    // Only the pages that would *actually* come back, though.
                    // A prefix a live claimant is also standing on is
                    // genuinely occupied, and promising it here would be the
                    // mirror of the mistake `reclaim_retained` used to make.
                    .saturating_sub(self.reclaimable_retained_pages()),
            ),
            backend_pages: self.capacity.backend_pages,
            resident_slots: self.capacity.resident_slots,
        }
    }

    /// The shared prefixes whose pages would come back if every retained
    /// entry standing on them were discarded: the ones no *live* request
    /// holds.
    ///
    /// A prefix's pages return at refcount zero, and its holders are live
    /// requests, retained checkpoints, and — since GitHub #188 — the
    /// prefix's own retention when it is a **retained prefix**. So "nothing
    /// live is standing on it" is exactly "its refcount is the number of
    /// retained holders on it" — which is why the two ledgers are compared
    /// rather than either being read alone.
    ///
    /// Both kinds are listed together because a prefix can be both: a request
    /// whose system block and generation opener land in the same KV page
    /// publishes one head and leaves a checkpoint standing on it. Giving up
    /// either alone would free nothing there, and only listing them together
    /// lets [`Self::reclaim_retained`] give up both.
    fn reclaimable_prefixes(&self) -> Vec<PrefixId> {
        let mut out = self.checkpoints.retained_prefixes();
        for p in self.prefix.reclaimable_retained() {
            if !out.contains(&p) {
                out.push(p);
            }
        }
        out.retain(|&p| self.prefix.refcount_of(p) == self.retained_holders_of(p));
        out
    }

    /// Everything holding `prefix` that is retained state rather than a live
    /// request: the checkpoints standing on it, plus its own retention when it
    /// is a retained prefix (GitHub #186, #188).
    fn retained_holders_of(&self, prefix: PrefixId) -> u32 {
        self.checkpoints.retained_holders(prefix) + u32::from(self.prefix.is_retained(prefix))
    }

    /// KV pages the first-victim path could actually give back right now:
    /// the reclaimable prefixes' own pages, and the tail page of every device
    /// checkpoint that can be given up (GitHub #215) — whatever stands on the
    /// prefix under it, since that page is the checkpoint's alone.
    fn reclaimable_retained_pages(&self) -> u32 {
        self.tail_pages_that_go(&self.claimed_device_checkpoints())
            + self
                .reclaimable_prefixes()
                .into_iter()
                .map(|p| self.prefix.pages_of(p))
                .sum::<u32>()
    }

    /// Whether giving the checkpoint `e` up gives its tail page back (GitHub
    /// #215): a device checkpoint whose opener ends inside a page of its own,
    /// which no claim `kept` is about to be built from. The one test behind
    /// what the first-victim path counts and what it gives up, so the two
    /// agree.
    fn tail_page_goes(&self, e: &CheckpointEntry, kept: &[crate::checkpoint::CheckpointId]) -> bool {
        e.tier == ReuseSource::Device && !kept.contains(&e.id) && self.tail_pages.contains(&e.publisher)
    }

    /// The tail pages that come back once every device checkpoint no claim
    /// `kept` is about to be built from is given up ([`Self::tail_page_goes`]).
    fn tail_pages_that_go(&self, kept: &[crate::checkpoint::CheckpointId]) -> u32 {
        self.checkpoints.entries().iter().filter(|e| self.tail_page_goes(e, kept)).count() as u32
    }

    /// The device checkpoints an admitted request has claimed and not yet been
    /// built from (GitHub #215): its first chunk copies the image out of the
    /// checkpoint's retained slot, so neither the slot nor the tail page may go
    /// before then.
    fn claimed_device_checkpoints(&self) -> Vec<crate::checkpoint::CheckpointId> {
        self.claimed_device_checkpoints_but(&[])
    }

    /// [`Self::claimed_device_checkpoints`], leaving out the claims of the
    /// waiting requests `yielding` (GitHub #445): a checkpoint only they hold
    /// is retained state again once they let go.
    fn claimed_device_checkpoints_but(&self, yielding: &[usize]) -> Vec<crate::checkpoint::CheckpointId> {
        self.requests
            .iter()
            .enumerate()
            .filter(|&(i, r)| r.state == RequestState::Admitted && !yielding.contains(&i))
            .filter(|(_, r)| r.reuse_source == Some(ReuseSource::Device))
            .filter_map(|(_, r)| r.checkpoint_entry)
            .collect()
    }

    /// The requests waiting for their admission that hold a device claim and
    /// rank below `rank`, lowest-ranked first (GitHub #445, ADR 0045).
    /// Each holds a reference on the shared prefix it
    /// claimed, a sibling's or retained state's, and with it any device
    /// checkpoint it chose for its first chunk. A claim on KV-RAM holds
    /// nothing on the device, nor one on the disk whose restore has not
    /// started; one whose restore holds room is
    /// [`Self::disk_claims_below`]'s, and one already on the device is live.
    fn waiting_claims_below(&self, rank: Rank) -> Vec<usize> {
        self.claimants_below(rank, |r| r.waits_to_enter() && r.prefix_entry.is_some())
    }

    /// The requests waiting for their admission whose claim on a KV-disk
    /// checkpoint holds room on the device, ranked below `rank`,
    /// lowest-ranked first (GitHub #789, ADR 0045): its restore is under
    /// way, or has landed in its own sequence and its first chunk has not
    /// run. Each was charged its whole bound and a resident slot when its
    /// restore started, and gives both back for a need ranked above it, after
    /// the claims of [`Self::waiting_claims_below`].
    fn disk_claims_below(&self, rank: Rank) -> Vec<usize> {
        self.claimants_below(rank, |r| {
            r.state == RequestState::Admitted && r.resident && !r.cancelled && r.reuse_source == Some(ReuseSource::Disk)
        })
    }

    /// The requests ranked below `rank` whose claim `holds` picks,
    /// lowest-ranked first: the order their claims go in for a need ranked
    /// `rank` (GitHub #445, #789).
    fn claimants_below(&self, rank: Rank, holds: impl Fn(&Request) -> bool) -> Vec<usize> {
        let mut claims: Vec<usize> = self
            .requests
            .iter()
            .enumerate()
            .filter(|(_, r)| holds(r) && rank.outranks(&Self::rank_of(r)))
            .map(|(i, _)| i)
            .collect();
        claims.sort_by(|&a, &b| Rank::entry_order(&Self::rank_of(&self.requests[b]), &Self::rank_of(&self.requests[a])));
        claims
    }

    /// What the KV-disk checkpoint claims below `rank` give back once they
    /// all yield (GitHub #789): each its whole bound and a resident slot.
    fn room_disk_claims_give_back(&self, rank: Rank) -> AdmissionResources {
        let claims = self.disk_claims_below(rank);
        AdmissionResources {
            kv_pages: claims.iter().map(|&i| self.requests[i].resources.kv_pages).sum(),
            resident_slots: claims.len() as u32,
            ..AdmissionResources::default()
        }
    }

    /// The holders of `prefix` that let go for a need the waiting `claims`
    /// yield to (GitHub #445): its retained holders
    /// ([`Self::retained_holders_of`]), and those of the claims standing on
    /// it.
    fn holders_let_go(&self, prefix: PrefixId, claims: &[usize]) -> u32 {
        let claimed = claims
            .iter()
            .filter(|&&i| self.requests[i].prefix_entry == Some(prefix))
            .count() as u32;
        self.retained_holders_of(prefix) + claimed
    }

    /// The KV pages that come back for a need ranked `rank` once retained
    /// state is given up and the waiting claims below it go with it (GitHub
    /// #445): every link of the device's chains nothing else holds, and the
    /// tail page of every device checkpoint no claimant at or above `rank` is
    /// about to be built from.
    fn pages_given_up_for(&self, rank: Rank) -> u32 {
        self.pages_given_up_beside(rank, &[])
    }

    /// [`Self::pages_given_up_for`] with the live sequences `moved` off the
    /// device too (GitHub #764): each lets go of the link it stands on, and a
    /// link they all leave to retained state and the claims below `rank` goes
    /// with them. Their own reservations are not counted here.
    fn pages_given_up_beside(&self, rank: Rank, moved: &[&Request]) -> u32 {
        self.pages_let_go(&self.waiting_claims_below(rank), moved)
    }

    /// The KV pages that come back once the retained state kept for no open
    /// scope is given up (GitHub #765, #1030): no claim yields and
    /// nothing moves, as for a spilled prefix's return
    /// ([`Self::return_prefix`]).
    fn pages_unkept_state_gives_up(&self) -> u32 {
        let mut staying = self.claimed_device_checkpoints();
        staying.extend(self.checkpoints.entries().iter().filter(|e| e.kept_for.any()).map(|e| e.id));
        let links = self.prefix.links_let_go(|p| self.retained_holders_of(p) - self.kept_holders_of(p));
        self.tail_pages_that_go(&staying) + links.into_iter().map(|p| self.prefix.pages_of(p)).sum::<u32>()
    }

    /// The holders [`Self::retained_holders_of`] counts on `prefix` that are
    /// kept for an open scope (GitHub #1030).
    fn kept_holders_of(&self, prefix: PrefixId) -> u32 {
        let checkpoints = self
            .checkpoints
            .entries()
            .iter()
            .filter(|e| e.tier == ReuseSource::Device && e.prefix == prefix && e.kept_for.any())
            .count() as u32;
        checkpoints + u32::from(self.prefix.is_kept(prefix))
    }

    /// The KV pages that come back once retained state, the waiting `claims`
    /// and the live sequences `moved` have all let go: every link of the
    /// device's chains nothing else holds then, and the tail page of every
    /// device checkpoint no other claimant is about to be built from.
    fn pages_let_go(&self, claims: &[usize], moved: &[&Request]) -> u32 {
        let tails = self.tail_pages_that_go(&self.claimed_device_checkpoints_but(claims));
        let links = self.prefix.links_let_go(|p| {
            self.holders_let_go(p, claims) + moved.iter().filter(|r| r.prefix_entry == Some(p)).count() as u32
        });
        tails + links.into_iter().map(|p| self.prefix.pages_of(p)).sum::<u32>()
    }

    /// The next waiting claim below `rank` to give up, once retained state has
    /// given up all it can (GitHub #445): the lowest-ranked whose going alone
    /// gives pages back. When none does alone, claims standing together on a
    /// link go together: the lowest-ranked of those that give pages back with
    /// every claim below `rank` goes first, and the next pass finds its
    /// partner alone on the link. A claim that frees nothing either way stays:
    /// one on a live sibling's prefix, or on a block that a checkpoint another
    /// claim keeps chains over.
    fn waiting_claim_to_give_up(&self, rank: Rank) -> Option<usize> {
        let claims = self.waiting_claims_below(rank);
        claims
            .iter()
            .copied()
            .find(|&i| self.claim_gives_back(i, &[i]))
            .or_else(|| claims.iter().copied().find(|&i| self.claim_gives_back(i, &claims)))
    }

    /// Whether the waiting claim `i` gives pages back when the claims
    /// `yielding`, `i` among them, let go beside retained state (GitHub
    /// #445): the link it holds goes, or the tail page of the checkpoint it
    /// chose does.
    fn claim_gives_back(&self, i: usize, yielding: &[usize]) -> bool {
        let r = &self.requests[i];
        r.prefix_entry
            .is_some_and(|p| self.prefix.links_let_go(|link| self.holders_let_go(link, yielding)).contains(&p))
            || r.checkpoint_entry
                .and_then(|id| self.checkpoints.entries().iter().find(|e| e.id == id))
                .is_some_and(|e| self.tail_page_goes(e, &self.claimed_device_checkpoints_but(yielding)))
    }

    /// Give up the claim the waiting request `idx` holds (GitHub #445): its
    /// reference on the prefix it claimed goes, as a cancel's would, and the
    /// device checkpoint it chose is retained state again. The request is back
    /// to claiming nothing, with its whole bound to reserve, and looks again
    /// for state to resume from when it next comes up. A device claim has told
    /// the backend nothing yet. It does not enter in the pass that took its
    /// claim, whose cut was made for the shorter span
    /// ([`Self::claim_and_admit`] stops there).
    fn release_waiting_claim(&mut self, idx: usize) {
        let entry = self.requests[idx].prefix_entry;
        self.release_prefix_claim(entry);
        self.requests[idx].give_up_claim();
    }

    /// The KV-disk checkpoint claim of the waiting request `idx` gives its
    /// room back (GitHub #789, ADR 0045): a restore under way is abandoned at
    /// the backend, and a sequence it built leaves the device, as a cancel's
    /// would; the retained file stays on the disk, and its claim lets go of
    /// it. The request is back to claiming nothing, with its whole bound to
    /// reserve, and looks again for state to resume from when it next comes
    /// up: the same file if it is still there, else whatever its look finds.
    /// It does not enter in the pass that took its room
    /// ([`Self::claim_and_admit`] stops there), and nothing of the restore is
    /// reported: a claim reports its reuse with the chunk that lands on it.
    fn yield_disk_claim(&mut self, idx: usize) {
        let request = self.requests[idx].id;
        self.abandon_disk_transfer(idx);
        self.compute.release(request);
        self.release_disk_claim(idx, false);
        self.unmaterialize(idx);
        self.requests[idx].give_up_claim();
    }

    /// The KV pages a checkpoint at `tokens` holds of its own: the page its
    /// opener ends inside, or none for an opener on a page boundary (GitHub
    /// #215).
    fn tail_pages_at(&self, tokens: u32) -> u32 {
        u32::from(tokens % self.config.kv_page_tokens != 0)
    }

    /// Drop the backend's handle on the shared prefix `publisher` published at
    /// `tokens`, and give back the retained slot its image held (GitHub #215):
    /// the one place a prefix image stops being reachable.
    fn release_prefix_handle(&mut self, publisher: RequestId, tokens: u32) {
        self.compute.release_prefix(publisher, tokens);
        self.retained
            .give_back(RetainedHolder::Prefix { publisher, tokens });
    }

    /// Drop the backend's handle on `publisher`'s checkpoint, wherever it
    /// lives, and give back what its device image held — a retained slot and
    /// its tail page — if it still held them (GitHub #215).
    fn release_checkpoint_handle(&mut self, publisher: RequestId) {
        self.compute.release_checkpoint(publisher);
        self.forget_checkpoint_image(publisher);
    }

    /// Give back what `publisher`'s device checkpoint image held, once the
    /// backend no longer has it: its retained slot and its tail page. A no-op
    /// for one that held neither.
    fn forget_checkpoint_image(&mut self, publisher: RequestId) {
        self.retained
            .give_back(RetainedHolder::Checkpoint { publisher });
        if let Some(pos) = self.tail_pages.iter().position(|&p| p == publisher) {
            self.tail_pages.swap_remove(pos);
            self.kv_used_pages = self.kv_used_pages.saturating_sub(1);
        }
    }

    /// A retained slot for `holder`, which request `idx` needs, giving
    /// retained state up for one when none is free (GitHub #215, ADR 0030), or
    /// `None` when nothing can.
    fn take_retained_slot(
        &mut self,
        holder: RetainedHolder,
        idx: usize,
        events: &mut Vec<SchedEvent>,
    ) -> Option<u32> {
        loop {
            if let Some(slot) = self.retained.take(holder) {
                return Some(slot);
            }
            if self.retained.capacity() == 0 || !self.give_up_retained_for_slot(idx, events) {
                return None;
            }
        }
    }

    /// Give up the lowest-ranked retained state that holds a slot, in ADR
    /// 0023's order: prompt checkpoints before retained prefixes, `Agent`
    /// before `Interactive`, least recently used — spilling to KV-RAM exactly
    /// as the page path does. Returns whether anything was given up.
    ///
    /// Two things are never given up, and both because their slot is still
    /// needed:
    ///
    /// - a checkpoint a request has claimed and not yet been built from — its
    ///   image is copied when that request's first chunk runs;
    /// - a prefix anything live stands on, or the chain under one. A retained
    ///   prefix is a candidate only while its retention is its sole holder, so
    ///   a claimant, a checkpoint or a chained link above it all keep it.
    ///
    /// Unlike the page path, a checkpoint on a prefix a live request holds is
    /// a candidate: its own slot comes back whatever the prefix does.
    ///
    /// GitHub #1030: nor is what is kept for an open scope, whatever its
    /// class, but for what a prompt of that scope keeps next: once nothing
    /// else can go, it gives up its own, in the same order.
    fn give_up_retained_for_slot(&mut self, idx: usize, events: &mut Vec<SchedEvent>) -> bool {
        self.slot_victim(idx).is_some_and(|victim| self.give_up(victim, events))
    }

    /// What [`Self::give_up_retained_for_slot`] gives up for request `idx`.
    fn slot_victim(&self, idx: usize) -> Option<RetainedVictim> {
        let checkpoint = |e: CheckpointEntry| RetainedVictim::Checkpoint(Box::new(e));
        let claimed = self.claimed_device_checkpoints();
        self.checkpoints
            .retained_slot_victim(&claimed)
            .map(checkpoint)
            .or_else(|| self.prefix.retained_slot_victim().map(RetainedVictim::Prefix))
            .or_else(|| {
                let own = self.requests[idx].kept_for.as_ref()?;
                self.checkpoints
                    .own_slot_victim(&claimed, own)
                    .map(checkpoint)
                    .or_else(|| self.prefix.own_slot_victim(own).map(RetainedVictim::Prefix))
            })
    }

    /// Give up `victim`: to KV-RAM first, while its pages are still there
    /// (GitHub #190), else for good. `false` for a prefix no longer retained.
    fn give_up(&mut self, victim: RetainedVictim, events: &mut Vec<SchedEvent>) -> bool {
        match victim {
            RetainedVictim::Checkpoint(victim) => {
                if !self.spill_checkpoint(&victim, events) {
                    let victim = self
                        .checkpoints
                        .discard(victim.id)
                        .expect("the chosen device victim is still retained");
                    self.discard_checkpoint(victim, events);
                }
            }
            RetainedVictim::Prefix(prefix) => {
                self.spill_prefix(prefix, events);
                if !self.prefix.unretain(prefix) {
                    return false;
                }
                self.release_prefix_claim(Some(prefix));
            }
        }
        true
    }

    /// Keep the retained state request `idx`'s prompt begins with, which it
    /// left or found there, for the scope it is asked in, if any (GitHub
    /// #1030, ADR 0023). Asked at the capture of its checkpoint, which nothing
    /// else holds from then on, and at the end of its prompt; what it claims
    /// is kept at the claim ([`Self::take_claim`]). A prefix it publishes
    /// needs no mark before the prompt's end: the request stands on it.
    fn keep_for_its_scope(&mut self, idx: usize) {
        let r = &self.requests[idx];
        if r.kept_for.is_none() {
            return;
        }
        let media = media_keys(&r.input);
        let lengths = self.checkpoints.match_lengths().chain(self.prefix.match_lengths());
        let keys = PromptContent::new(&r.input.tokens, &media).keys_for(lengths);
        self.keep_matches(idx, &keys);
    }

    /// Keep every piece of retained state `keys`, request `idx`'s prompt, begins
    /// with for the scope it is asked in, if any, in each tier that holds it.
    fn keep_matches(&mut self, idx: usize, keys: &PromptKeys) {
        let Some(kept_for) = self.requests[idx].kept_for.clone() else {
            return;
        };
        let checkpoints = self.checkpoints.keep_for(keys, &kept_for).into_iter().map(RetainedBlob::Checkpoint);
        let prefixes = self.prefix.keep_for(keys, &kept_for).into_iter().map(RetainedBlob::Prefix);
        for blob in checkpoints.chain(prefixes) {
            self.host.keep_for(blob, &kept_for);
            if let Some(disk) = self.disk.as_mut() {
                disk.held_mut().keep_for(blob, &kept_for);
            }
        }
    }

    /// What retained state asks its room in KV-RAM as: its own class and last
    /// use, or, kept for an open scope, an `Interactive` one's in use now
    /// (GitHub #1030), so what earlier conversations left there does not turn
    /// it away.
    fn rank_for_room(&self, class: RequestClass, used_at: Instant, kept_for: &Keepers) -> (RequestClass, Instant) {
        if kept_for.any() { (RequestClass::Interactive, self.now()) } else { (class, used_at) }
    }

    /// Tell `request` its publish or capture was not taken (GitHub #215), with
    /// the slots held right then. With prompt reuse off and no slots nothing
    /// was asked for — its heads go unpublished by design — so nothing is said.
    fn skip_retained(&self, request: RequestId, skip: RetainedSkip, events: &mut Vec<SchedEvent>) {
        if self.config.prompt_reuse || self.retained.capacity() > 0 {
            events.push(SchedEvent::RetainedSlotSkipped {
                request,
                skip,
                in_use: self.retained.in_use(),
                capacity: self.retained.capacity(),
            });
        }
    }

    /// Report how many retained slots are held, when that changed since the
    /// last report (GitHub #215).
    fn report_retained_slots(&mut self, events: &mut Vec<SchedEvent>) {
        let in_use = self.retained.in_use();
        if self.reported_slots != in_use {
            self.reported_slots = in_use;
            events.push(SchedEvent::RetainedSlots {
                in_use,
                capacity: self.retained.capacity(),
            });
        }
    }

    /// Discard a retained checkpoint, wherever it lives: release the
    /// backend's handle on it, and let go of what it was holding — the shared
    /// pages under a device image (and the retained slot and tail page the
    /// image held, GitHub #215), or the KV-RAM budget a blob was charged to.
    ///
    /// A KV-RAM blob a request has chosen but not yet restored from outlives
    /// the discard: the entry is already out of the pool, so nothing new can
    /// choose it, and its bytes go when that restore lands or is abandoned
    /// ([`Self::release_kv_ram_claim`]).
    ///
    /// A device image a waiting request has chosen does not: that request
    /// gives its claim up first ([`Self::release_waiting_claim`]) and looks
    /// again when it next comes up (GitHub #598). Its first chunk would have
    /// been built from the image, and the backend no longer holds it. A
    /// sibling's capture superseding the entry its twin waits on is how that
    /// happens (GitHub #187); the other paths never choose a claimed image.
    fn discard_checkpoint(&mut self, entry: CheckpointEntry, events: &mut Vec<SchedEvent>) {
        events.push(SchedEvent::RetainedState {
            operation: RetainedStateOperation::Discard,
            source: entry.tier,
            kind: RetainedKind::Checkpoint,
        });
        match entry.tier {
            ReuseSource::Device => {
                let waiting: Vec<usize> = (0..self.requests.len())
                    .filter(|&i| {
                        let r = &self.requests[i];
                        r.waits_to_enter()
                            && r.reuse_source == Some(ReuseSource::Device)
                            && r.checkpoint_entry == Some(entry.id)
                    })
                    .collect();
                for idx in waiting {
                    self.release_waiting_claim(idx);
                }
                self.release_checkpoint_handle(entry.publisher);
                self.release_prefix_claim(Some(entry.prefix));
            }
            ReuseSource::KvRam => {
                if let Some(blob) = self.host.discard_retained(RetainedBlob::Checkpoint(entry.id)) {
                    self.compute.release_checkpoint(blob.publisher);
                }
            }
            // Spec vram-budget/03: its file goes, or -- claimed by a request
            // whose restore has not landed -- goes when that claim lets go.
            ReuseSource::Disk => {
                let freed = self
                    .disk
                    .as_mut()
                    .and_then(|disk| disk.held_mut().discard_retained(RetainedBlob::Checkpoint(entry.id)));
                if let Some(blob) = freed {
                    self.compute.disk_discard(DiskBlob::Checkpoint(blob.publisher));
                }
            }
        }
    }

    /// Let go of `idx`'s claim on a KV-RAM blob, if it holds one. `restored`
    /// says whether the restore landed, which is what promotes the entry.
    fn release_kv_ram_claim(&mut self, idx: usize, restored: bool) {
        let Some(checkpoint) = self.requests[idx].kv_ram_claim.take() else {
            return;
        };
        let restored_at = restored.then(|| self.now());
        if let Some(blob) = self
            .host
            .release_retained_claim(RetainedBlob::Checkpoint(checkpoint), restored_at)
        {
            self.compute.release_checkpoint(blob.publisher);
        }
    }

    /// Make room in KV-RAM for a retained blob of `bytes`, captured by
    /// `owner` and last used at `used_at` (GitHub #190, #213). `true` when
    /// the tier can both hold it and place it.
    ///
    /// Two questions, one order ([`HostTier::retained_room_order`]). The
    /// budget's is "which entries make `bytes` free"; the arena's is "is
    /// there a span long enough", which free bytes scattered between live
    /// blobs do not answer. So the victim order keeps running past the bytes,
    /// one entry at a time, until the backend says the blob fits
    /// ([`Self::kv_ram_room_stands`]), and stops at the first entry ranking
    /// at or above this one. A bet never displaces something the tier values
    /// more, however badly it is fragmented, and a spill that cannot be
    /// placed simply does not happen.
    ///
    /// Asked before any copy, so a refusal costs no device work. Whatever it
    /// gave up on the way stays given up, exactly as a refused spill's
    /// planned victims always did.
    ///
    /// GitHub #921 (ADR 0045): the room is made only beside the KV-RAM bytes
    /// of the counted room ([`Self::hold_counted_room`]), so a blob the
    /// first-victim pass gives up takes none of the room a live move's count
    /// found in KV-RAM, and a push those bytes leave no room for gives
    /// nothing up and does not happen. GitHub #918: a push the free bytes
    /// take, giving nothing up, needs beside it only the bytes of a move the
    /// write for retained state gives way to that the departure making its
    /// room does not make, where it ranks above the retained state departing
    /// ([`Self::counted_kv_ram_beside_departure`]).
    fn make_kv_ram_room_for_retained(
        &mut self,
        bytes: u64,
        owner: RequestClass,
        used_at: Instant,
        events: &mut Vec<SchedEvent>,
    ) -> bool {
        if self.kv_ram_room_stands(bytes, self.counted_kv_ram_beside_departure(owner, used_at)) {
            return true;
        }
        let now = self.now();
        let counted = self.counted_room_beside(None).kv_ram;
        let Some(order) = self.host.retained_room_order(bytes.saturating_add(counted), owner, used_at, now) else {
            return false;
        };
        for victim in order {
            if self.kv_ram_room_stands(bytes, counted) {
                return true;
            }
            // Spec vram-budget/03: with KV-disk the victim leaves for the
            // disk instead of for nowhere. Its bytes are KV-RAM's until its
            // file commits, so the newcomer has no room now: it is the bet
            // given up, which retained state may always be (ADR 0029), and
            // the next spill finds the room. A disk busy with another
            // transfer keeps the victim for a later demotion the same way;
            // only one the disk refuses goes for nowhere, or one whose write
            // would take the counted room (GitHub #920): a live move the
            // admission counted on goes before it.
            if self.demote_retained(victim, RoomFor::Retained, true, events) != Demotion::Refused {
                return false;
            }
            let Some(entry) = self.host.discard_retained(victim) else {
                return false;
            };
            self.forget_kv_ram_blob(entry, events);
        }
        self.kv_ram_room_stands(bytes, counted)
    }

    /// Whether KV-RAM can take a retained blob of `bytes` now: the bytes free
    /// in its budget beside `counted` bytes of the counted room (GitHub
    /// #921), and a span long enough in its arena. The counted room holds
    /// bytes, not a span: the blob may still be placed in the span the move
    /// counted on.
    fn kv_ram_room_stands(&self, bytes: u64, counted: u64) -> bool {
        self.host.free_bytes() >= bytes.saturating_add(counted) && self.compute.host_blob_fits(bytes)
    }

    /// The entry the push of a retained blob of `bytes`, captured by `owner`
    /// and last used at `used_at`, would write to the disk first, if its
    /// room in KV-RAM needs a write (GitHub #828): the push's own order
    /// ([`Self::make_kv_ram_room_for_retained`]), passing over a retained
    /// prefix, which never goes to the disk and which the push gives up
    /// when it comes. `None` when the room stands, cannot be made, or waits
    /// only on a span the prefixes passed over may make, which the arena
    /// answers only once they are gone.
    fn first_room_write(&self, bytes: u64, owner: RequestClass, used_at: Instant) -> Option<RetainedBlob> {
        let order = self.host.retained_room_order(bytes, owner, used_at, self.now())?;
        let mut free = self.host.free_bytes();
        let mut passed = false;
        for victim in order {
            if free >= bytes && (passed || self.compute.host_blob_fits(bytes)) {
                return None;
            }
            match victim {
                RetainedBlob::Checkpoint(_) => return Some(victim),
                RetainedBlob::Prefix(_) => {
                    free = free.saturating_add(self.host.retained(victim).map_or(0, |e| e.bytes));
                    passed = true;
                }
            }
        }
        None
    }

    /// KV-RAM keeps room standing for the checkpoint the device would push
    /// to it next (GitHub #828, ADR 0045): the room that push would make
    /// through the disk, made ahead through the same write. The push then
    /// takes its room at once, with no write on its path, where it would be
    /// the bet given up while the write's file commits
    /// ([`Self::make_kv_ram_room_for_retained`]).
    ///
    /// Asked at the end of every advance once the device has no retained
    /// slot free, so the next publish or capture that lands pushes, and what
    /// it pushes is [`CheckpointPool::retained_slot_victim`]'s pick. One write
    /// at a time: the first entry that push would send to the disk
    /// ([`Self::first_room_write`]), which deletes the files ranking below
    /// its blob that the push's own write would delete ([`RoomStanding`]).
    /// KV-RAM gives nothing up ahead of need: a write refused, busy, given
    /// way or failed leaves its blob there, and what the push gives up it
    /// gives up when it comes, as it always did. A plan
    /// that started no write, or whose write failed, is made again only once
    /// what it planned from changes ([`RoomPlan`]), so a volume that refuses
    /// or fails is not asked every advance.
    fn keep_room_standing(&mut self, events: &mut Vec<SchedEvent>) {
        if self.room_standing == RoomStanding::Off
            || self.disk.is_none()
            || self.spilling.is_some()
            || self.retained.capacity() == 0
            || self.retained.in_use() < self.retained.capacity()
            || self.checkpoints.tiers().below(ReuseSource::Device) != Some(ReuseSource::KvRam)
            || self.disk_writes_paused()
        {
            return;
        }
        let claimed = self.claimed_device_checkpoints();
        let Some(next) = self.checkpoints.retained_slot_victim(&claimed) else {
            return;
        };
        let plan = self.room_plan(next.id);
        if self.room_settled == Some(plan) {
            return;
        }
        let started = self.start_room_write(next, events);
        self.room_settled = (!started).then_some(plan);
    }

    /// What room standing plans from for the device's next push `next`.
    fn room_plan(&self, next: crate::checkpoint::CheckpointId) -> RoomPlan {
        let disk = self.disk.as_ref().map_or((0, 0, 0), |disk| {
            let used = disk.used_bytes() + self.counted_room_beside(None).disk;
            (used, disk.held().retained_count(), disk.held().entry_count())
        });
        RoomPlan {
            next,
            kv_ram: (self.host.used_bytes(), self.host.retained_count(), self.host.entry_count()),
            disk,
        }
    }

    /// Start the write ahead the push of `next` would start (GitHub #828), if
    /// its room needs one and the disk takes the blob, deleting no file for
    /// it but under [`RoomStanding::Displacing`]. Whether a write started.
    fn start_room_write(&mut self, next: CheckpointEntry, events: &mut Vec<SchedEvent>) -> bool {
        let bytes = match self.standing_for {
            Some((id, bytes)) if id == next.id => bytes,
            _ => {
                let Ok(bytes) = self.compute.checkpoint_snapshot_size(next.publisher) else {
                    return false;
                };
                self.standing_for = Some((next.id, bytes));
                bytes
            }
        };
        let Some(victim) = self.first_room_write(bytes, next.class, next.used_at) else {
            return false;
        };
        let deletes = self.room_standing == RoomStanding::Displacing;
        self.demote_retained(victim, RoomFor::Retained, deletes, events) == Demotion::Started
    }

    /// A KV-RAM entry already out of the tier's budget: drop what names it,
    /// free its blob, and report the discard.
    fn forget_kv_ram_blob(&mut self, entry: RetainedKvRamEntry, events: &mut Vec<SchedEvent>) {
        let kind = entry.blob.kind();
        match entry.blob {
            RetainedBlob::Checkpoint(id) => {
                self.checkpoints.discard(id);
                self.compute.release_checkpoint(entry.publisher);
            }
            RetainedBlob::Prefix(id) => {
                if let Some(spilled) = self.prefix.forget_spilled(id) {
                    self.compute
                        .discard_spilled_prefix(spilled.publisher, spilled.length_tokens);
                }
            }
        }
        events.push(SchedEvent::RetainedState {
            operation: RetainedStateOperation::Discard,
            source: ReuseSource::KvRam,
            kind,
        });
    }

    /// The residency tiers a retained prefix lives in (GitHub #222): the
    /// device, then KV-RAM when it is the tier below it, where
    /// [`Self::spill_prefix`] sends one the device gives up. Never the disk:
    /// nothing demotes a prefix there and no restore brings one back, so a
    /// prefix miss on the disk would be a series that can never hit. The
    /// device alone with prompt reuse off, whose tier list stops there.
    fn prefix_tiers(&self) -> TierSet {
        let mut tiers = TierSet::default();
        tiers.insert(ReuseSource::Device);
        if self.checkpoints.tiers().below(ReuseSource::Device) == Some(ReuseSource::KvRam) {
            tiers.insert(ReuseSource::KvRam);
        }
        tiers
    }

    /// The tiers each kind of retained state can be hit in on this load, and
    /// so the only ones a look misses it in (GitHub #222): a miss counts a
    /// request that found nothing where something could have been. Both
    /// kinds' gates are here, applied the same way.
    ///
    /// - A **checkpoint** is captured only with prompt reuse on. Off, no
    ///   lookup can hit, and its misses would count only the switch.
    /// - A **prefix** is published only into a retained slot (GitHub #215),
    ///   prompt reuse on or off. Off, a live sibling's head that outlives its
    ///   publisher under a claimant is still a hit when claimed (#325). With
    ///   no slot nothing is ever published.
    fn hit_tiers(&self) -> TiersByKind {
        let open = |gate: bool, tiers: TierSet| if gate { tiers } else { TierSet::default() };
        TiersByKind::new(
            open(self.config.prompt_reuse, self.checkpoints.tiers().sources()),
            open(self.retained.capacity() > 0, self.prefix_tiers()),
        )
    }

    /// The retained prefix `entry`, which the first-victim path is giving up,
    /// goes to KV-RAM if the budget takes it (GitHub #190) — before the caller
    /// releases it, while its pages are still on the device to copy. A prefix
    /// that already has a blob there (it was brought back from one) copies
    /// nothing: the blob just ranks by the prefix's latest use.
    fn spill_prefix(&mut self, entry: PrefixId, events: &mut Vec<SchedEvent>) {
        let Some((publisher, tokens, retention, kept_for)) = self
            .prefix
            .entry(entry)
            .and_then(|e| e.retained.map(|r| (e.publisher, e.length_tokens, r, e.kept_for.clone())))
        else {
            return;
        };
        // GitHub #270: a fan-out's head is a bet on that fan-out's own
        // questions, so a copy in KV-RAM would outlive every request that
        // could use it.
        if retention.lifetime != BoundaryLifetime::Retained {
            events.push(SchedEvent::RetainedState {
                operation: RetainedStateOperation::Discard,
                source: ReuseSource::Device,
                kind: RetainedKind::Prefix,
            });
            return;
        }
        if let Some(copy) = self.prefix.spilled_copy_of(entry) {
            self.host
                .refresh_retained(RetainedBlob::Prefix(copy), retention.used_at);
            return;
        }
        let spilled = self.prefix_tiers().contains(ReuseSource::KvRam)
            && self.write_prefix_blob(entry, publisher, tokens, retention, kept_for, events);
        if !spilled {
            events.push(SchedEvent::RetainedState {
                operation: RetainedStateOperation::Discard,
                source: ReuseSource::Device,
                kind: RetainedKind::Prefix,
            });
        }
    }

    fn write_prefix_blob(
        &mut self,
        entry: PrefixId,
        publisher: RequestId,
        tokens: u32,
        retention: Retention,
        kept_for: Keepers,
        events: &mut Vec<SchedEvent>,
    ) -> bool {
        let Ok(bytes) = self.compute.prefix_snapshot_size(publisher, tokens) else {
            return false;
        };
        let (class, used_at) = self.rank_for_room(retention.class, retention.used_at, &kept_for);
        if !self.make_kv_ram_room_for_retained(bytes, class, used_at, events) {
            return false;
        }
        let Ok(bytes) = self.compute.spill_prefix(publisher, tokens) else {
            return false;
        };
        let Some(id) = self.prefix.record_spill(entry) else {
            self.compute.discard_spilled_prefix(publisher, tokens);
            return false;
        };
        let mut blob =
            RetainedKvRamEntry::new(RetainedBlob::Prefix(id), publisher, retention.class, bytes, retention.used_at);
        blob.kept_for = kept_for;
        if self.host.capture_retained(blob).is_err() {
            self.prefix.forget_spilled(id);
            self.compute.discard_spilled_prefix(publisher, tokens);
            return false;
        }
        events.push(SchedEvent::RetainedState {
            operation: RetainedStateOperation::Spill,
            source: ReuseSource::KvRam,
            kind: RetainedKind::Prefix,
        });
        true
    }

    /// Request `i`'s prompt keyed at every length retained state and shared
    /// prefixes hold (GitHub #193): the one forward pass a claimant's lookups
    /// share, rather than one per pool.
    ///
    /// Its tokens and media — minus the last token for a multimodal request.
    /// A claim reaching the prompt's very end leaves nothing to prefill, and
    /// for a multimodal request the prefill is the only thing that hands the
    /// leaf its `rope_delta`: a claimant is cloned from a publisher's mutable
    /// state and pages, or from a checkpoint's image, and none of them carries
    /// it (`step.cu` sets `seq->rope_delta` from the span options). Without one
    /// tail token its every decode round would rotate at `position + 0`. A
    /// checkpoint is held to it too: its own capture leaves a tail, but a
    /// *claimant's* prompt can end exactly at another request's opener.
    fn reuse_keys(&mut self, i: usize) -> PromptKeys {
        let mut lengths: Vec<u32> = self.checkpoints.match_lengths().chain(self.prefix.match_lengths()).collect();
        let request = &mut self.requests[i];
        let input = &request.input;
        // GitHub #1032: nor does a question match state kept where resuming
        // would move its bits, whoever kept it.
        if let Some(cuts) = &request.cuts {
            lengths.retain(|&at| cuts.resumes_at(input, at));
        }
        let media = media_keys(input);
        let prompt = PromptContent::new(&input.tokens, &media);
        // GitHub #238: trimming the *walk* rather than the claim is what
        // makes a decision's reuse limit airtight — no checkpoint, prefix or
        // spilled entry can match past a length the keys were never computed
        // for, so no claim-taking path has to know about decisions at all.
        // `reuse_reach` is where both reasons for stopping a token short
        // now live.
        let reach = input.reuse_reach() as u32;
        // GitHub #200: the walk is remembered per request, so a request that
        // asks again next tick walks only past what it has already keyed.
        prompt.head(reach).keys_for_cached(lengths, &mut request.reuse_key_cache)
    }

    /// Bring spilled prefix `id` back onto the device as a retained prefix
    /// (GitHub #190, owner decision): one restore across the bus, after which
    /// the request that matched it — and every later member of its burst —
    /// claims it in place like any sibling. The blob stays in KV-RAM.
    ///
    /// Its pages are taken back from retained state first, like any live
    /// request's, and so is a retained slot for its image (GitHub #215); it
    /// never evicts live work, and it needs a free resident slot for the
    /// moment the restore stands a sequence up. Returns whether the prefix is
    /// on the device now.
    ///
    /// GitHub #765 (ADR 0045): retained state goes for it only once free
    /// pages and the retained state kept for no open scope could hold it
    /// together, read before anything goes. A return that could not happen gives nothing up, on
    /// every advance its request looks again.
    ///
    /// GitHub #1030: a return is retained state too, so what is kept for an
    /// open scope goes for it only as it does for any retained slot request
    /// `idx`, which matched it, asks, and never for its pages. It comes back
    /// kept for whom its blob is, whoever `idx` is asked for.
    fn return_prefix(&mut self, idx: usize, id: SpilledPrefixId, events: &mut Vec<SchedEvent>) -> bool {
        let Some(spilled) = self.prefix.spilled(id).cloned() else {
            return false;
        };
        if self.resident_slots_used >= self.capacity.resident_slots {
            return false;
        }
        let pages = spilled.length_tokens / self.config.kv_page_tokens;
        if self.kv_used_pages + pages > self.capacity.kv_pages + self.pages_unkept_state_gives_up() {
            return false;
        }
        if self.retained.in_use() == self.retained.capacity() && self.slot_victim(idx).is_none() {
            return false;
        }
        let blob = RetainedBlob::Prefix(id);
        // Held while retained state makes room, so the room is never made out
        // of this blob.
        if !self.host.claim_retained(blob) {
            return false;
        }
        let kept_for = self.host.keepers(blob);
        let holder = RetainedHolder::Prefix {
            publisher: spilled.publisher,
            tokens: spilled.length_tokens,
        };
        // Pages first: a slot is taken — and retained state given up for
        // one — only once the prefix is known to fit.
        let fits = self
            .reclaim_retained_until(|s| s.kv_used_pages + pages <= s.capacity.kv_pages, GiveUp::UnkeptState, events)
            && self.take_retained_slot(holder, idx, events).is_some_and(|slot| {
                self.compute
                    .restore_prefix(spilled.publisher, spilled.length_tokens, slot)
                    .is_ok()
            });
        let now = self.now();
        if let Some(entry) = self.host.release_retained_claim(blob, fits.then_some(now)) {
            self.forget_kv_ram_blob(entry, events);
        }
        if !fits {
            self.retained.give_back(holder);
            return false;
        }
        let Some((entry, own_pages)) = self.prefix.register_returned(&spilled, kept_for) else {
            self.release_prefix_handle(spilled.publisher, spilled.length_tokens);
            return false;
        };
        // No live request warmed these pages, so nothing else charges them:
        // the entry does, as it does a publisher's once the publisher is gone.
        self.kv_used_pages += own_pages;
        let retention = Retention {
            at: self.tick,
            class: spilled.class,
            used_at: now,
            // Only a retained prefix spills; a fan-out's head never does.
            lifetime: BoundaryLifetime::Retained,
        };
        self.prefix.retain_published(entry, retention);
        // `register` counted a registrant; nobody is one.
        self.prefix.release(entry);
        self.prefix.record_return(id, entry);
        // The hit is the claim's, reported by the chunk that lands it (GitHub
        // #445): one return, one hit, once it is what a request resumed from.
        events.push(SchedEvent::RetainedState {
            operation: RetainedStateOperation::Restore,
            source: ReuseSource::KvRam,
            kind: RetainedKind::Prefix,
        });
        true
    }

    /// Move a device checkpoint the first-victim path is giving up into KV-RAM
    /// (GitHub #190), or report that it cannot go there and has to be
    /// discarded.
    ///
    /// Room is made before a byte moves, and only out of retained entries
    /// ranking below this one ([`Self::make_kv_ram_room_for_retained`]) — in
    /// the tier's byte budget and in the arena the blob has to be placed in.
    /// When those entries are not enough for either, the spill does not
    /// happen.
    ///
    /// A spill can still cost another entry for nothing: the room may be
    /// made and then the leaf fail, or the entries the newcomer outranks may
    /// free the bytes and still leave no span long enough. Both leave what
    /// was given up given up, and neither leaves this one half-spilled.
    fn spill_checkpoint(&mut self, entry: &CheckpointEntry, events: &mut Vec<SchedEvent>) -> bool {
        if self.checkpoints.tiers().below(ReuseSource::Device) != Some(ReuseSource::KvRam) {
            return false;
        }
        let Ok(bytes) = self.compute.checkpoint_snapshot_size(entry.publisher) else {
            return false;
        };
        let (class, used_at) = self.rank_for_room(entry.class, entry.used_at, &entry.kept_for);
        if !self.make_kv_ram_room_for_retained(bytes, class, used_at, events) {
            return false;
        }
        let Ok(bytes) = self.compute.spill_checkpoint(entry.publisher) else {
            return false;
        };
        // The backend released the device image with the spill: its retained
        // slot and its tail page come back now, whatever happens below. On a
        // failure below the caller's discard forgets them again, which is a
        // no-op — nothing is held twice.
        self.forget_checkpoint_image(entry.publisher);
        let mut blob = RetainedKvRamEntry::new(
            RetainedBlob::Checkpoint(entry.id),
            entry.publisher,
            entry.class,
            bytes,
            entry.used_at,
        );
        blob.kept_for = entry.kept_for.clone();
        if self.host.capture_retained(blob).is_err()
            || self
                .checkpoints
                .move_to_tier(entry.id, ReuseSource::KvRam)
                .is_err()
        {
            // The leaf wrote a blob of a size other than the one it priced.
            // Its device image is already gone, so the caller's discard is
            // what releases the blob as well.
            return false;
        }
        self.release_prefix_claim(Some(entry.prefix));
        events.push(SchedEvent::RetainedState {
            operation: RetainedStateOperation::Spill,
            source: ReuseSource::KvRam,
            kind: RetainedKind::Checkpoint,
        });
        true
    }

    /// Whether a member of `batch` before the `n`th sits at the same point `at`
    /// over the same content as it does: P4-10's one publisher per head
    /// (GitHub #126, #193) and one capture per content (GitHub #306). A
    /// prompt is keyed only when the points collide, which is rare, rather
    /// than for every request on every tick its point is nonzero.
    fn taken_earlier(&self, batch: &[usize], points: &[u32], n: usize, at: u32) -> bool {
        let head_key = |i: usize| {
            let media = media_keys(&self.requests[i].input);
            PromptContent::new(&self.requests[i].input.tokens, &media).key_at(at)
        };
        let mut earlier = (0..n).filter(|&m| points[m] == at).peekable();
        earlier.peek().is_some() && {
            let head = head_key(batch[n]);
            earlier.any(|m| head_key(batch[m]) == head)
        }
    }

    /// The whole pages request `idx`'s capture at `opener` hands to a
    /// pages-only link as this scheduler counts them (GitHub #306): those
    /// between what it shares and the opener's page floor, on a
    /// [`Request::link_at_capture`] request; 0 on any other.
    fn link_pages(&self, idx: usize, opener: u32) -> u32 {
        let r = &self.requests[idx];
        match r.link_at_capture.lends() {
            true => (opener / self.config.kv_page_tokens).saturating_sub(r.shared_pages),
            false => 0,
        }
    }

    /// Record the **pages-only link** request `idx`'s capture at `opener`
    /// handed over, if it handed one over (ADR 0029,
    /// GitHub #306), and answer whether the checkpoint has something to stand
    /// on.
    ///
    /// The leaf lends exactly when the opener's whole pages reach past what
    /// the sequence shares (`seq_checkpoint.cu`), so this asks the same of the
    /// request rather than being told; the leaf's link takes the pages when
    /// the sequence is released, and the charge moves here at once -- the same
    /// pages either way. The one place the two may count it
    /// differently is after an earlier publish this cache declined: the leaf's
    /// link then stands on that prefix and this one covers its pages too, and
    /// the pages still come back together, when the link drops. Like an
    /// imaged publish's registration
    /// it only moves the charge: the link owns those pages from here, and the
    /// request's own reservation shrinks by them. `false` would be a link this
    /// cache cannot record, which the request standing on its parent makes
    /// unreachable; the caller then drops the checkpoint the leaf built over
    /// it, and the link goes with its lender.
    ///
    /// `leaf_lent` is the leaf's own count of the pages it lent. A loan larger
    /// than the charge this moves -- a leaf lending for a request that moves
    /// nothing, or standing on less than the request does -- is pages the leaf
    /// holds past the request and the ledger frees with it, so admission would
    /// over-commit. That is `false` too: the checkpoint goes, and with its
    /// lender the link and every page it holds.
    fn register_link(&mut self, idx: usize, opener: u32, leaf_lent: u32) -> bool {
        let page_tokens = self.config.kv_page_tokens;
        let moved = self.link_pages(idx, opener);
        let r = &self.requests[idx];
        // GitHub #622: under the MTP head the leaf's loan may hold the
        // sequence's own copy of its prefix's last page besides, which this
        // ledger charges to that prefix.
        if leaf_lent > moved + self.config.kv_holder_lag {
            // hotpath-lint-allow: failure-only path (a capture whose loan the ledger cannot carry is released), reviewed exception (GitHub #306).
            tracing::error!(
                name: "ignis.checkpoint.loan_mismatch",
                request_id = r.id,
                opener,
                leaf_lent,
                moved,
                "the leaf lent more pages at the capture than the scheduler moves to its link; the checkpoint is released"
            );
            return false;
        }
        if moved == 0 {
            return true;
        }
        let media = media_keys(&r.input);
        let head = PromptContent::new(&r.input.tokens, &media).head(opener / page_tokens * page_tokens);
        match self.prefix.register_link(r.id, head, r.prefix_entry) {
            Some((entry, pages)) => {
                let r = &mut self.requests[idx];
                r.prefix_entry = Some(entry);
                r.shared_pages += pages;
                r.resources.kv_pages = r.resources.kv_pages.saturating_sub(pages);
                true
            }
            None => {
                debug_assert!(false, "a link over the entry its request stands on always registers");
                false
            }
        }
    }

    /// Record the prompt checkpoint the backend just captured for request
    /// `idx` at `at` tokens (GitHub #186, ADR 0029).
    ///
    /// The entry takes a holder's reference on the shared prefix under the
    /// opener, which is what lets the pages outlive the request that warmed
    /// them without ever being charged to the pool twice. Retention starts
    /// here, at the capture, rather than at the request's end: a checkpoint
    /// is immutable history plus an immutable image, so a claimant may stand
    /// on it while its publisher is still decoding — and a request cancelled
    /// after this point keeps its checkpoint without a single extra rule
    /// (spec §Cancellation).
    fn retain_checkpoint(&mut self, idx: usize, at: u32, events: &mut Vec<SchedEvent>) {
        let (publisher, prefix, key, gdn, claimed, turn_opening, class) = {
            let r = &self.requests[idx];
            let Some(prefix) = r.prefix_entry else {
                // The leaf published a prefix and captured against it, and
                // *this* cache then declined to register the head — another
                // request in the same batch took it. Nothing here can name
                // the image, so it is released rather than left to outlive
                // every ledger that knows it exists.
                let publisher = r.id;
                self.release_checkpoint_handle(publisher);
                return;
            };
            let media = media_keys(&r.input);
            (
                r.id,
                prefix,
                PromptContent::new(&r.input.tokens, &media).key_at(at),
                r.gdn.clone(),
                r.checkpoint_entry,
                r.opens_a_turn(),
                r.class,
            )
        };
        let capture = CheckpointCapture {
            publisher,
            key,
            tokens: at,
            prefix,
            // GitHub #187: the whole head below the opener, the prefix's chain
            // included — what a claimant of this entry shares, which is not
            // the same as what any one link would give back.
            pages: self.prefix.total_pages_of(prefix),
            gdn,
            identity: self.checkpoints.identity(),
            tier: ReuseSource::Device,
            claimed,
            turn_opening,
            class,
            captured_at: self.now(),
        };
        match self.checkpoints.retain(capture, self.tick) {
            Ok(retained) => {
                self.requests[idx].checkpoint_captured = true;
                self.prefix.retain(prefix);
                // GitHub #215: the page the opener ends inside is a KV page
                // of the pool now, held for as long as the device image is.
                if self.tail_pages_at(at) > 0 {
                    self.tail_pages.push(publisher);
                    self.kv_used_pages += 1;
                }
                // GitHub #187 — the conversation's superseded checkpoints,
                // released here and now rather than left to the LRU. Their
                // images and their holds on the pages below them are this
                // scheduler's to give back: the pool moved the ledger, and
                // nothing else in the engine knows the device still has them.
                for entry in retained.superseded {
                    self.discard_checkpoint(entry, events);
                }
                self.keep_for_its_scope(idx);
            }
            // Unreachable on this path — the capture carries the pool's own
            // identity and the device tier, because this load's backend is
            // what produced it — but were it refused, the image the backend
            // took is real and nothing could reach it, so it is released
            // rather than left to outlive every ledger that knows it exists.
            Err(_) => self.release_checkpoint_handle(publisher),
        }
    }

    /// Take retained pages back until `idx` can materialize, or until nothing
    /// is retained (GitHub #186, ADRs 0029 and 0023).
    ///
    /// This is the **first victim** rule for pages: a bet is given up before
    /// any certain work is disturbed for them, so a retained entry can never
    /// cause a live request to be refused, evicted or made to wait. It holds
    /// no resident slot, so an entry short of one does not come here first:
    /// [`Self::make_room`] frees the slot (GitHub #789, #790, ADR 0045).
    /// Returns whether `idx` fits now. The admission asks
    /// [`Self::room_can_be_made`] first (GitHub #764): an entry that would
    /// wait anyway gives nothing up.
    fn reclaim_retained(&mut self, idx: usize, events: &mut Vec<SchedEvent>) -> bool {
        self.reclaim_retained_until(|s| s.fits_for_materialization(&s.requests[idx]), GiveUp::RetainedState, events)
    }

    /// [`Self::reclaim_retained`] until `fits` holds (GitHub #190: a prefix
    /// coming back from KV-RAM needs pages without being a request).
    ///
    /// GitHub #445 (ADR 0045): with
    /// [`GiveUp::ClaimsBelow`] an entry's rank, and once retained state alone
    /// has given up all it can, the waiting claims below it go, lowest-ranked
    /// first: a bet its request has not cashed yet is still a bet. GitHub
    /// #789: then the claims whose restore from KV-disk holds room
    /// ([`Self::disk_claims_below`]). The caller names the rank only once its
    /// count says they make the room ([`Self::bets_make_room`]; a moved
    /// sequence coming back counts no KV-disk claim), so a claim never goes
    /// for nothing.
    fn reclaim_retained_until(
        &mut self,
        fits: impl Fn(&Self) -> bool,
        give_up: GiveUp,
        events: &mut Vec<SchedEvent>,
    ) -> bool {
        loop {
            if fits(self) {
                return true;
            }
            // Only entries whose pages would genuinely come back are given
            // up. In the steady state this feature exists for, turn N's
            // prefix is held by its retained entry *and* by the live turn
            // N+1 standing on it — discarding the entry there frees not one
            // page, and a loop that did not know that would give up every
            // checkpoint in the pool and still not fit. When nothing
            // qualifies the answer is "retained state cannot help", and the
            // caller goes to the eviction machinery with the pool intact.
            //
            // GitHub #215: except a checkpoint's own tail page. That page is
            // the checkpoint's alone, so giving the checkpoint up returns it
            // even while a live request stands on the prefix below — unless a
            // request is about to be built from that checkpoint.
            //
            // GitHub #1030: what is kept for an open scope goes last, once no
            // other retained state gives a page back, and still before a live
            // request is moved or made to wait.
            let reclaimable = self.reclaimable_prefixes();
            let claimed = self.claimed_device_checkpoints();
            let gives_pages = |e: &CheckpointEntry| reclaimable.contains(&e.prefix) || self.tail_page_goes(e, &claimed);
            let unkept_gives_pages = |e: &CheckpointEntry| {
                !e.kept_for.any()
                    && (self.tail_page_goes(e, &claimed)
                        || reclaimable.contains(&e.prefix) && self.kept_holders_of(e.prefix) == 0)
            };
            // GitHub #188: then the retained prefixes. Checkpoints go first,
            // and not by accident. A checkpoint is the narrow bet — one
            // conversation's next turn — while a retained prefix is the wide
            // one: every future request that opens with that system and tools
            // block, whether or not it belongs to any conversation seen so
            // far. Between two bets, the narrower one is given up first. It
            // also frees strictly more, since a checkpoint's prefix reaches
            // past the block its conversation opened with; and where a prefix
            // carries both, this ordering is what makes the loop able to give
            // up the checkpoints standing on it *and then* the retention,
            // which is the only sequence that returns those pages at all.
            let checkpoint = |e: CheckpointEntry| RetainedVictim::Checkpoint(Box::new(e));
            let prefix = self.prefix.lru_retained();
            let unkept_victim = self
                .checkpoints
                .victim_where(ReuseSource::Device, unkept_gives_pages)
                .map(checkpoint)
                .or_else(|| prefix.filter(|&p| !self.prefix.is_kept(p)).map(RetainedVictim::Prefix));
            let victim = match give_up {
                GiveUp::UnkeptState => unkept_victim,
                GiveUp::RetainedState | GiveUp::ClaimsBelow(_) => unkept_victim
                    .or_else(|| self.checkpoints.victim_where(ReuseSource::Device, gives_pages).map(checkpoint))
                    .or_else(|| prefix.map(RetainedVictim::Prefix)),
            };
            let Some(victim) = victim else {
                let GiveUp::ClaimsBelow(rank) = give_up else {
                    return false;
                };
                if let Some(idx) = self.waiting_claim_to_give_up(rank) {
                    self.release_waiting_claim(idx);
                    continue;
                }
                // GitHub #789: then a claim whose restore from KV-disk holds
                // room, the lowest-ranked first; each gives its whole bound
                // back.
                if let Some(&idx) = self.disk_claims_below(rank).first() {
                    self.yield_disk_claim(idx);
                    continue;
                }
                return false;
            };
            if !self.give_up(victim, events) {
                return false;
            }
        }
    }

    /// Release one reference to the shared prefix `entry` (core-07), if
    /// the claimant still holds it: when the last claimant releases, the
    /// entry drops and its pages return to the pool (the charge that was
    /// taken once at registration is now returned). `None` while other
    /// claimants still pin the entry (nothing to release yet).
    fn release_prefix_claim(&mut self, entry: Option<PrefixId>) {
        let Some(entry) = entry else {
            return;
        };
        // GitHub #187: a chained entry holds its parent's reference, so one
        // release can drop a whole run of the chain — every link that drops
        // returns its own pages and its own backend handle.
        for dropped in self.prefix.release(entry) {
            self.kv_used_pages = self.kv_used_pages.saturating_sub(dropped.pages);
            // P4-10 (GitHub #126): the entry is gone from this cache, so the
            // backend's own handle on the leaf's prefix goes too. The leaf's
            // pages come back when its last *sequence* holder is released,
            // which is why this is a handle drop and not a free — but its
            // image's retained slot comes back now (GitHub #215): nothing can
            // claim the prefix without the handle. A pages-only link (GitHub
            // #306) never had a handle or a slot.
            if !dropped.pages_only {
                self.release_prefix_handle(dropped.publisher, dropped.tokens);
            }
        }
    }

    /// The last hard compute error the most recent advance reported, if
    /// any.
    ///
    /// A failed step is not swallowed: a failed prefill is retryable (until
    /// its bounded attempt limit), while a decode failure emits `Done(Error)`
    /// and releases every affected lane. A successful later advance clears
    /// this field; callers poll it to surface the fault.
    pub fn last_error(&self) -> Option<&ComputeError> {
        self.last_error.as_ref()
    }

    // ── core-05: the admission state machine ─────────────────────────────

    /// `r`'s resource need as far as the *lane-deal* machinery is
    /// concerned: `kv_pages` and `resident_slots` zeroed out (P4-07, GitHub
    /// #125). A `Prefilling`-complete request headed into this machinery
    /// is, by construction, already device-resident — its whole KV/slot
    /// reservation was charged once, at first materialization, and stays
    /// charged (in `self.kv_used_pages` / `self.resident_slots_used`)
    /// until it completes or is evicted; that invariant is what guarantees
    /// those two dimensions never overflow capacity in the first place; see
    /// [`Self::fits_for_materialization`]. Passing `r.resources` unchanged
    /// into `admission.rs`'s protection/backfill arithmetic — which
    /// recomputes its own totals from scratch over the active set rather
    /// than reading the scheduler's running counters — would double-count
    /// that already-settled charge and could reject (or, worse, silently
    /// misjudge) a lane deal on dimensions that were never actually at
    /// stake in it. Only the lane itself (and the still-dormant
    /// speculative-backend reservation) is ever new here.
    fn deal_only(r: &Request) -> AdmissionResources {
        AdmissionResources {
            lanes: r.resources.lanes,
            kv_pages: 0,
            backend_pages: r.resources.backend_pages,
            resident_slots: 0,
        }
    }

    /// Whether `r` can be dealt a decode lane right now (see
    /// [`Self::deal_only`] for why only the lane is new here).
    fn fits(&self, r: &Request) -> bool {
        admission_resources_fit(&self.charged().add(&Self::deal_only(r)), &self.capacity)
    }

    /// Whether `r` (still `Admitted`, not yet device-resident) can
    /// materialize a leaf sequence right now: enough resident-slot and
    /// main-pool headroom for its *whole* reservation (P4-07, GitHub #125).
    /// This is the check the prefill-dispatch phase makes *before* sending
    /// a fresh candidate's first chunk — the leaf reserves `r`'s KV pages
    /// and a resident slot at that exact moment, so admission has to agree
    /// beforehand or the two sides' views of capacity drift (a real
    /// materialization failure would otherwise surface as a raw leaf
    /// allocation error instead of an admission refusal the tier can act
    /// on).
    fn fits_for_materialization(&self, r: &Request) -> bool {
        self.fits_for_materialization_of(r.resources.kv_pages)
    }

    /// [`Self::fits_for_materialization`] for a reservation of `kv_pages`: a
    /// request's once its claim, not yet taken, shrinks it (GitHub #769).
    fn fits_for_materialization_of(&self, kv_pages: u32) -> bool {
        self.sequences_fit(kv_pages, 1)
    }

    /// [`Self::fits_for_materialization_of`] for `sequences` new sequences
    /// reserving `kv_pages` in all: the members of one overtake together
    /// (GitHub #772).
    fn sequences_fit(&self, kv_pages: u32, sequences: u32) -> bool {
        let materialized = AdmissionResources {
            lanes: 0,
            kv_pages: self.kv_used_pages,
            backend_pages: 0,
            resident_slots: self.resident_slots_used,
        };
        let additional = AdmissionResources {
            lanes: 0,
            kv_pages,
            backend_pages: 0,
            resident_slots: sequences,
        };
        admission_resources_fit(&materialized.add(&additional), &self.capacity)
    }

    /// Charge `r`'s resident-slot and KV-page reservation (P4-07, GitHub
    /// #125): called exactly once per leaf materialization — a fresh
    /// request's first successful chunk, or a continuing request's first
    /// successful chunk *after* a prior chunk's failure released it (see
    /// [`Self::unmaterialize`]) — mirroring `RuntimeCompute` holding a live
    /// `LiveSequence` for it. A no-op if `r` is already materialized (never
    /// double-charged).
    fn materialize(&mut self, idx: usize) {
        if self.requests[idx].resident {
            return;
        }
        self.requests[idx].resident = true;
        self.resident_slots_used += 1;
        self.kv_used_pages += self.requests[idx].resources.kv_pages;
    }

    /// Release `r`'s resident-slot and KV-page charge (the inverse of
    /// [`Self::materialize`]): completion, cancellation, eviction, or a
    /// failed prefill batch unwinding every sequence it touched
    /// (`RuntimeCompute::prefill_step`'s own documented behavior — a
    /// failure releases every job's sequence, continuing ones included, not
    /// only freshly-allocated ones). A no-op if `r` was never materialized.
    fn unmaterialize(&mut self, idx: usize) {
        if !self.requests[idx].resident {
            return;
        }
        self.requests[idx].resident = false;
        // GitHub #769: a holder of the prefill lane that leaves the device
        // ends the overtakes against it.
        self.overtakes.left_device(self.requests[idx].id);
        self.resident_slots_used = self.resident_slots_used.saturating_sub(1);
        self.kv_used_pages = self
            .kv_used_pages
            .saturating_sub(self.requests[idx].resources.kv_pages);
    }

    /// Deal a lane to `idx` (a `Prefilling`, prefill-complete request).
    /// Charges only the lane (P4-07, GitHub #125: `idx`'s KV pages and
    /// resident slot were already charged at first materialization —
    /// dealing a lane adds no new device state, only decode-round
    /// eligibility). Returns `false` (deals nothing) when no lane is free.
    fn try_admit(
        &mut self,
        idx: usize,
        backfill: BackfillClass,
        events: &mut Vec<SchedEvent>,
    ) -> bool {
        // `free_lanes` is kept sorted descending: pop the smallest free
        // lane for a deterministic deal order.
        let lane = match self.free_lanes.pop() {
            Some(l) => l,
            None => return false,
        };
        let request_id = self.requests[idx].id;
        // GitHub #81 / ADR 0012: the admission-decision span — entry/exit
        // of the state machine's lane deal for this one request, tagged
        // with its own `request_id` (the field `trace_id` is derived
        // from).
        let _span = tracing::info_span!("ignis.admission", request_id).entered();
        if !self.requests[idx].assign_lane(lane) {
            // Not in `Prefilling` (a bug: the machine only deals
            // `Prefilling` requests) — give the lane back, deal nothing.
            self.free_lanes.push(lane);
            return false;
        }
        let backfill_epoch = if backfill == BackfillClass::None {
            0
        } else {
            self.protection.as_ref().map(|p| p.epoch_id).unwrap_or(0)
        };
        self.requests[idx].backfill_class = backfill;
        self.requests[idx].backfill_epoch = backfill_epoch;
        events.push(SchedEvent::Admitted {
            request: request_id,
            lane,
            backfill,
        });
        true
    }

    /// The active set for the protection arithmetic (reference:
    /// `active_admission_set`): every running request with its resources,
    /// remaining service work, and the protection epoch / class it was
    /// admitted under.
    fn active_admission_set(&self) -> Vec<ActiveAdmissionSnapshot> {
        self.requests
            .iter()
            .filter(|r| r.state == RequestState::Running && r.remaining_work > 0)
            .map(|r| ActiveAdmissionSnapshot {
                request_id: r.id,
                // P4-07, GitHub #125: see `Self::deal_only` — a `Running`
                // request's kv_pages/resident_slots are already-settled
                // charges, not something this "what if" recomputation
                // should weigh again.
                resources: Self::deal_only(r),
                remaining_work_quanta: r.remaining_work,
                backfill_epoch: r.backfill_epoch,
                backfill_class: r.backfill_class,
            })
            .collect()
    }

    /// Phase 2 (core-05): the admission state machine drives the lane
    /// deal. The queue is the **completed** `Prefilling` set (P3-01, ADR
    /// 0018: `Prefilling` is durable and may carry only partial progress —
    /// a request that has not sent its whole prompt yet is not a
    /// candidate; a sequence that has not finished prefilling can never be
    /// decoded) in (class priority, FIFO by id) order; the head is dealt
    /// when it fits, and — when the head is blocked by the active set —
    /// the machine opens / maintains the protection and classifies
    /// backfills (persistent / temporal) on the lanes the donors will
    /// free.
    fn run_admission(&mut self, events: &mut Vec<SchedEvent>) {
        let mut queue: Vec<usize> = self
            .requests
            .iter()
            .enumerate()
            .filter(|&(_, r)| r.state == RequestState::Prefilling && r.prefill_complete() && !r.moving)
            .map(|(i, _)| i)
            .collect();
        queue.sort_by_key(|&i| (self.requests[i].class, self.requests[i].id));
        if queue.is_empty() {
            return;
        }
        let head = queue[0];
        let active = self.active_admission_set();

        if self.fits(&self.requests[head]) {
            // The head fits: a plain deal (class priority + FIFO).
            self.try_admit(head, BackfillClass::None, events);
            // `clear_protection_if_head`: when the protected head itself is
            // the dealt queue-head, its protection is cleared (the next
            // blocked head opens a fresh epoch). If a higher-priority
            // request overtakes and the protected head is dealt in the
            // trailing loop instead, the stale protection self-heals via
            // `mark_done` when that request completes.
            let protected_head = self.protection.as_ref().map(|p| p.head_request_id);
            if protected_head == Some(self.requests[head].id) {
                self.protection = None;
            }
            // The remaining free lanes go to the queue in order: no
            // overtaking — a candidate that does not fit stays queued
            // (the next advance re-runs the machine; a still-blocked
            // head opens a fresh protection and the backfill path).
            for &c in &queue[1..] {
                if self.fits(&self.requests[c]) {
                    self.try_admit(c, BackfillClass::None, events);
                } else {
                    break;
                }
            }
        } else {
            // The head is blocked by the active set: the protection
            // regime (protection / backfill class / temporal credit /
            // frontier distance — `admission.rs`, ADR 0004).
            if self.protection.is_none() {
                let available = self.available_capacity();
                let protection = match make_admission_protection(
                    self.protection_epoch,
                    self.requests[head].id,
                    Self::deal_only(&self.requests[head]),
                    &active,
                    &available,
                ) {
                    Ok(p) => p,
                    Err(e) => {
                        // A broken invariant here is a caller bug (an
                        // inconsistent active-set snapshot). Debug builds
                        // trap on it; release builds skip this step's
                        // backfill path — the step is retried on the next
                        // advance and no invalid state is written, so the
                        // machine stays consistent.
                        debug_assert!(false, "invalid protection frontier: {e}");
                        return;
                    }
                };
                events.push(SchedEvent::Protected {
                    epoch: protection.epoch_id,
                    head: self.requests[head].id,
                    donors: protection.donor_ids.clone(),
                });
                self.protection_epoch += 1;
                self.protection = Some(protection);
            }
            // Drain phase: once the head fits without the current-epoch
            // temporal borrowers, no new backfills are admitted — the
            // machine waits for the remaining donors / backfills, then
            // deals the head (the next advance's head-fits branch).
            let available = self.available_capacity();
            if protected_head_safe_without_temporal(
                self.protection.as_ref().unwrap(),
                &active,
                &available,
            ) {
                self.protection.as_mut().unwrap().phase = ProtectionPhase::Drain;
            }
            // core-06: try to free a lane by evicting a retained lane to
            // the host tier (the overflow path). When a victim is evicted
            // and the head now fits, deal the head normally (clearing the
            // protection) and skip the backfill classification for this
            // step.
            if self.try_evict_for_head(head, events) {
                self.try_admit(head, BackfillClass::None, events);
                self.protection = None; // the head is dealt: clear it
                return;
            }
            if self.protection.as_ref().unwrap().phase == ProtectionPhase::Open {
                let frontier =
                    protection_frontier_distance(self.protection.as_ref().unwrap(), &active);
                for &c in &queue[1..] {
                    if !self.fits(&self.requests[c]) {
                        continue;
                    }
                    let p = self.protection.as_ref().unwrap();
                    if persistent_backfill_is_safe(
                        p,
                        &active,
                        &Self::deal_only(&self.requests[c]),
                        &self.available_capacity(),
                    ) {
                        self.try_admit(c, BackfillClass::Persistent, events);
                    } else if self.requests[c].remaining_work <= frontier
                        && self.requests[c].remaining_work <= p.temporal_credit
                    {
                        // Credit decay: a temporal backfill spends its
                        // own service work out of the frozen credit.
                        self.protection.as_mut().unwrap().temporal_credit -=
                            self.requests[c].remaining_work;
                        self.try_admit(c, BackfillClass::Temporal, events);
                    }
                }
            }
        }
    }

    /// Release request `idx`'s resources regardless of its lifecycle state
    /// (its lane, if any, its KV reservation, and its shared-prefix claim)
    /// and abort it ([`Request::abort`]). Returns its id and its generated
    /// token count (for the caller's own event, if it emits one). Shared by
    /// [`Self::mark_done`] (a normal completion) and [`Self::cancel`]'s
    /// sweep (P3-01, ADR 0018: cancel is abort, not suspend — no
    /// suspend/resume primitive exists, so cancelling releases exactly what
    /// completing would).
    fn release_request(&mut self, idx: usize) -> (RequestId, u32) {
        let (lane, request_id, tokens, prefix_entry) = {
            let r = &self.requests[idx];
            (r.lane, r.id, r.tokens, r.prefix_entry)
        };
        self.requests[idx].abort();
        // Spec vram-budget/03: a transfer the request was in ends with it --
        // abandoned at the backend, its file deleted, the disk ledger's
        // charge lifted -- before the backend releases the sequence. So does
        // a windowed move through KV-RAM (GitHub #309).
        self.abandon_disk_transfer(idx);
        self.abandon_kv_ram_move(idx);
        self.compute.release(request_id);
        // A request cancelled while evicted takes its snapshot out of the
        // host tier and frees its pinned blob: left there, the next restore
        // pass would find a snapshot with no request behind it.
        if self.host.discard_request(request_id).is_some() {
            self.compute.discard_snapshot(request_id);
        }
        // So does one whose snapshot is on the disk.
        if let Some(disk) = self.disk.as_mut()
            && disk.held_mut().discard_request(request_id).is_some()
        {
            self.compute.disk_discard(DiskBlob::Live(request_id));
        }
        self.release_kv_ram_claim(idx, false);
        self.release_disk_claim(idx, false);
        if let Some(lane) = lane {
            self.free_lanes.push(lane);
        }
        // P4-07, GitHub #125: the resident-slot + KV-page charge is gated
        // on `resident`, not on holding a lane — a request cancelled while
        // still `Prefilling` (materialized, no lane yet) still held real
        // device state to release; one cancelled while still `Admitted`
        // (never materialized) released nothing and charges nothing back.
        self.unmaterialize(idx);
        // core-07: release the request's shared-prefix claim (its
        // completion frees its reference to the shared pages; the entry
        // drops — and its pages return to the pool — when the last
        // claimant releases).
        self.release_prefix_claim(prefix_entry);
        // A protection exists to let its head in: if the protected head
        // itself completes or is cancelled (rather than being dealt), its
        // protection is stale — the next blocked head opens a fresh epoch.
        let protected_head = self.protection.as_ref().map(|p| p.head_request_id);
        if protected_head == Some(request_id) {
            self.protection = None;
        }
        (request_id, tokens)
    }

    /// Hold request `i`'s pending token to its **grammar** (GitHub #587, ADR
    /// 0089): right after the call that drew it, before the next call
    /// consumes it -- or overwrites the scores it kept. A draw that passes is
    /// the grammar's from then on; a **miss** is **repaired**, the position
    /// drawn again from those scores restricted to the grammar's permitted
    /// set, and the repaired token waits in its place.
    ///
    /// The one place a miss and a repair happen, which is where each is
    /// reported, with the repair's time ([`SchedEvent::Miss`], #593).
    fn hold_to_grammar(&mut self, i: usize, draw: PendingToken, events: &mut Vec<SchedEvent>) -> Held {
        let r = &mut self.requests[i];
        let Some(state) = r.grammar.as_mut() else {
            return Held::Kept;
        };
        match state.check(draw) {
            // GitHub #592: a tool call's opener before the answer started;
            // the turn is the call's, and nothing after it is checked.
            Verdict::Passed | Verdict::Released => return Held::Kept,
            Verdict::Finished => return Held::Ended(FinishReason::Stop),
            Verdict::Miss => {}
        }
        let request = r.id;
        let params = r.input.params;
        // #593: the clock is read here only, where a repair happens.
        let began = self.now();
        let repaired = self.requests[i]
            .grammar
            .as_mut()
            .expect("checked above")
            .permitted()
            .and_then(|permitted| {
                let job = RepairJob { request, params, permitted };
                self.compute.repair(&job).map_err(|error| error.to_string())
            })
            .and_then(|token| {
                let state = self.requests[i].grammar.as_mut().expect("checked above");
                state.repaired(token).map(|stop| (token, stop))
            });
        let repair_micros = repaired.is_ok().then(|| {
            let micros = self.now().saturating_duration_since(began).as_micros();
            micros.min(u32::MAX as u128) as u32
        });
        events.push(SchedEvent::Miss { request, repair_micros });
        match repaired {
            Ok((_, true)) => Held::Ended(FinishReason::Stop),
            Ok((token, false)) => Held::Repaired(token),
            Err(error) => {
                // hotpath-lint-allow: failure-only path (a miss the engine could not repair ends its request), reviewed exception (GitHub #587).
                tracing::error!(
                    name: "ignis.structured.repair_failed",
                    request_id = request,
                    %error,
                    "a miss in a structured answer could not be repaired"
                );
                Held::Ended(FinishReason::Error)
            }
        }
    }

    /// GitHub #587: the prompt's last job drew request `i`'s first token,
    /// held to its grammar when its answer starts there. Returns the run the
    /// request emits: the draw, the token that repaired it, or the request's
    /// end. A forced literal's first token (GitHub #615), drawn from its set,
    /// is fed to the grammar, never checked.
    fn hold_first_token(&mut self, i: usize, run: DecodeOutcome, events: &mut Vec<SchedEvent>) -> DecodeOutcome {
        let r = &mut self.requests[i];
        let Some(state) = r.grammar.as_mut().filter(|state| state.holds()) else {
            return run;
        };
        let forced = r.input.forced_literal.as_deref().and_then(crate::forced_literal::ForcedLiteral::prefill_step);
        if let (Some(set), [token], None) = (forced, run.tokens.as_slice(), run.finish) {
            if set.contains(token) {
                state.forced(*token);
                return run;
            }
        }
        let draw = match (run.tokens.as_slice(), run.finish) {
            ([token], None) => PendingToken::Token(*token),
            ([], Some(FinishReason::Stop)) => PendingToken::Stop,
            // Nothing else is a draw: hold nothing back from the ending.
            _ => return run,
        };
        match self.hold_to_grammar(i, draw, events) {
            Held::Kept => run,
            Held::Repaired(token) => DecodeOutcome::token(token),
            Held::Ended(reason) => DecodeOutcome::finished(reason),
        }
    }

    /// GitHub #587: after a round, request `i`'s pending token held to its
    /// grammar, once the answer has started (the round's own run may be what
    /// started it). A draw a permitted set forced is the server's text, not
    /// the model's, and is never checked: the thinking budget's is left
    /// alone, and a forced literal's token (`literal`, GitHub #615) is fed to
    /// the grammar, which follows the call the literal opens. Ends the
    /// request when the draw or its repair is a stop where the answer is
    /// complete, and when a lane whose draw must be checked reports none.
    ///
    /// GitHub #590: after a verify round the drafts the commit kept were
    /// checked before it ([`crate::structured::GrammarState::check_run`]); the
    /// pending token is the draft the host cut at, or the run's own successor,
    /// held here as a plain round's is -- so a miss inside a run is counted
    /// and repaired in [`ConcreteScheduler::hold_to_grammar`] like any other.
    fn hold_round_token(
        &mut self,
        i: usize,
        run: &DecodeOutcome,
        forced: bool,
        literal: Option<TokenId>,
        events: &mut Vec<SchedEvent>,
    ) {
        let r = &mut self.requests[i];
        let request = r.id;
        let done = r.state == RequestState::Done;
        let Some(state) = r.grammar.as_mut() else {
            return;
        };
        state.commit(&run.tokens);
        if done || !state.holds() {
            return;
        }
        if let Some(token) = literal.filter(|_| run.finish.is_none()) {
            state.forced(token);
            return;
        }
        if forced {
            return;
        }
        let held = match run.pending {
            Some(draw) => self.hold_to_grammar(i, draw, events),
            None => {
                // hotpath-lint-allow: failure-only path (a backend that did not report a draw it was asked for), reviewed exception (GitHub #587).
                tracing::error!(
                    name: "ignis.structured.no_pending_token",
                    request_id = request,
                    "a round left a structured answer's draw unreported, so it cannot be checked"
                );
                Held::Ended(FinishReason::Error)
            }
        };
        if let Held::Ended(reason) = held {
            self.mark_done(i, events, reason);
        }
    }

    /// Why a request whose generation budget is spent stopped.
    ///
    /// [`FinishReason::Length`] for every ordinary request: it had more to
    /// say and the reservation cap cut it off, which is what `length` means
    /// on the OpenAI surface. [`FinishReason::Stop`] for a **constrained decode**
    /// (GitHub #242), because its budget *is* its schedule — a number that
    /// has read its last digit is finished, not truncated, and reporting
    /// `length` for it would tell a caller their answer may be incomplete
    /// every single time.
    fn budget_spent_reason(&self, idx: usize) -> FinishReason {
        match self.requests[idx].input.is_constrained() {
            true => FinishReason::Stop,
            false => FinishReason::Length,
        }
    }

    /// Commit `run` for request `i` (P5-06, GitHub #154): one `Token` event
    /// per token, in order, each through the constrained trace, the thinking
    /// budget, the forced literal and the service work; then the schedule's
    /// terminator, the run's finish or the spent budget ends the request. A
    /// decode round's run comes here, and so does the token a prompt's last
    /// prefill job emits (#518). `moved`: the device advanced with the run,
    /// so where it ends is a GDN boundary.
    fn commit_run(&mut self, i: usize, run: &DecodeOutcome, moved: bool, events: &mut Vec<SchedEvent>) {
        let request_id = self.requests[i].id;
        let DecodeOutcome {
            tokens,
            probabilities,
            finish,
            spec,
            reasoning_redirected,
            // GitHub #587: read after the run, by `hold_round_token`.
            pending: _,
        } = run;
        if let Some(spec) = spec {
            let r = &mut self.requests[i];
            r.spec = Some(r.spec.unwrap_or_default() + *spec);
        }
        // P5-06 (GitHub #154): the round committed a run,
        // emitted one event per token, in order.
        let mut run_truncated_by_budget = false;
        // GitHub #255: a schedule may name a token that ends
        // its run. Checked here, where the tokens the round
        // committed are read, because that is the only place
        // that sees *which* token was drawn — the budget
        // below sees only how many.
        let mut terminated = false;
        for (n, &token) in tokens.iter().enumerate() {
            // GitHub #242: the probability this token held
            // inside its own step's set, which only the
            // backend could pair with it (the round that
            // drew it is not the round that returned it).
            // Absent on every unconstrained lane.
            // GitHub #1001: and the first draw carries the share
            // its step's "no value" held.
            if let Some(&probability) = probabilities.get(n) {
                let r = &mut self.requests[i];
                let measured = match r.drawn.is_empty() {
                    true => r.measured.take(),
                    false => None,
                };
                r.drawn.push(crate::constrained::Draw { token, probability, measured });
            }
            if let Some(close) = self.config.thinking_close.as_deref() {
                let index = self.requests[i].tokens;
                self.requests[i].thinking.commit(close, index, token);
            }
            let r = &mut self.requests[i];
            if let Some(literal) = r.input.forced_literal.as_deref() {
                r.forced_state.commit(literal, r.tokens, token);
            }
            self.requests[i].tokens += 1;
            // Service-work decay (core-05): one quantum per
            // generated token.
            self.requests[i].remaining_work =
                self.requests[i].remaining_work.saturating_sub(1);
            events.push(SchedEvent::Token { request: request_id, token });
            // The terminator is emitted like any other token
            // — it was generated, and `output_tokens` that
            // hid it would under-report the round this run
            // actually cost — and then the run is over.
            if self.requests[i]
                .input
                .constrained
                .as_ref()
                .is_some_and(|schedule| schedule.ends_on(token))
            {
                terminated = true;
                break;
            }
            // The reservation cap: nothing past the final
            // reserved token is emitted, whatever the
            // backend committed.
            if self.requests[i].remaining_work == 0 {
                run_truncated_by_budget = n + 1 < tokens.len();
                break;
            }
        }
        // GitHub #315: the token this round drew for the next
        // is a redirected `</think>`, at the index the next
        // round emits first.
        if *reasoning_redirected {
            let r = &mut self.requests[i];
            r.reasoning_redirected_at = Some(r.tokens);
        }
        if moved {
            // core-06: record a GDN checkpoint at the new
            // position (the host tier may snapshot the
            // request at this boundary — the GDN state is
            // resumable there). Once per round, at the end
            // of the run: the positions inside it are not
            // boundaries the device state ever stood on. The
            // position is absolute over the whole sequence
            // (prompt + generated), not just the decode-token
            // count: P3-01's chunked prefill now checkpoints
            // at real prompt positions too
            // (`GdnState::checkpoint` only accepts a position
            // `>=` the current one), so a decode checkpoint
            // that restarted counting from 0 would be
            // silently dropped the instant it fell behind the
            // prompt length.
            let new_pos = self.requests[i].input.tokens.len()
                + self.requests[i].tokens as usize;
            self.requests[i].checkpoint(new_pos);
        }
        match finish {
            // The run closed its own shape: the schedule may
            // have steps left and none of them will be
            // asked for.
            _ if terminated => {
                self.mark_done(i, events, FinishReason::Stop)
            }
            // Finished (EOS or the backend's own `max_tokens`
            // enforcement) after the whole run: Done, lane
            // released.
            Some(reason) if !run_truncated_by_budget => {
                self.mark_done(i, events, *reason)
            }
            // The request completes on its final reserved
            // token.
            _ if self.requests[i].remaining_work == 0 => {
                let reason = self.budget_spent_reason(i);
                self.mark_done(i, events, reason)
            }
            _ => {}
        }
    }

    /// Complete request `idx` (its lane and KV reservation are released).
    /// `reason` is why it stopped — carried into the emitted
    /// [`SchedEvent::Done`] for the server's `finish_reason` (GitHub #61).
    fn mark_done(&mut self, idx: usize, events: &mut Vec<SchedEvent>, reason: FinishReason) {
        // GitHub #81 / ADR 0012: the completion span — the last stage in
        // this request's lifecycle, tagged with its own `request_id`
        // (read up front: `release_request` below also returns it, but by
        // then the request has already been released).
        let _span =
            tracing::info_span!("ignis.completion", request_id = self.requests[idx].id).entered();
        let spec = self.requests[idx].spec;
        // GitHub #238: a decision's whole answer, moved out rather than
        // cloned — the released request stays in `self.requests` until the
        // next advance reaps it (GitHub #269), and an answer left behind on
        // it would be a second copy of the only thing this event exists to
        // carry.
        let readout = self.requests[idx].readout.take();
        // GitHub #260: an attention readout's scores, moved out likewise.
        let attention = self.requests[idx].attention.take();
        // GitHub #242: a run's answer, moved out for the same reason —
        // and `None` rather than an empty vector for a request that never
        // had one, so a reader can tell "this was not a constrained decode" from "this
        // program emitted nothing".
        let drawn = match self.requests[idx].input.is_constrained() {
            true => Some(std::mem::take(&mut self.requests[idx].drawn)),
            false => None,
        };
        // Spec server/08: reported only where the round loop could have
        // forced it — a close sequence to force, a budget, and not a
        // constrained decode, whose own schedule owns every draw.
        let thinking = {
            let r = &self.requests[idx];
            self.config
                .thinking_close
                .as_ref()
                .filter(|_| !r.input.is_constrained())
                .and(r.input.params.thinking_budget)
                .map(|budget| crate::thinking_budget::BudgetOutcome {
                    budget,
                    forced_at: r.thinking.forced_at(),
                    closed_at: r.thinking.closed_at(),
                })
        };
        // GitHub #315: a redirect whose `</think>` the request never got to
        // emit -- it finished first -- is not reported.
        let reasoning_redirected_at = {
            let r = &self.requests[idx];
            r.reasoning_redirected_at.filter(|&at| at < r.tokens)
        };
        let (request_id, tokens) = self.release_request(idx);
        events.push(SchedEvent::Done {
            request: request_id,
            tokens,
            reason,
            spec,
            readout,
            attention,
            drawn,
            thinking,
            reasoning_redirected_at,
        });
    }

    /// Cancel `request` (P3-01, ADR 0018): abort, not suspend. Marks the
    /// request; the *next* `advance()` releases it — before running any of
    /// this tick's phases — releasing its lane, KV pages, GDN slot and
    /// shared-prefix claim, and it is never dealt
    /// another chunk or decode round. Because every compute call is
    /// synchronous, whatever chunk was already in flight when this is
    /// called has, by construction, already returned: there is nothing to
    /// interrupt, so "finishes the in-flight chunk, then aborts" holds
    /// without any extra bookkeeping. No `SchedEvent` is emitted (a
    /// cancelled request has no listener left to tell). Returns `false`
    /// when `request` is unknown or already `Done`.
    pub fn cancel(&mut self, request: RequestId) -> bool {
        match self
            .requests
            .iter()
            .position(|r| r.id == request && r.state != RequestState::Done)
        {
            Some(idx) => {
                self.requests[idx].cancelled = true;
                true
            }
            None => false,
        }
    }

    /// Fan-out `owner` has ended (GitHub #270): give up every head it keeps.
    ///
    /// Each head's retention goes, and with it the head's retained slot and
    /// its own pages as soon as nothing live stands on it — a follower still
    /// finishing keeps it until it does, as any claimant keeps any prefix. It
    /// goes nowhere else: a head is a bet on the questions of one fan-out,
    /// and nobody sends that state again, so spilling it to KV-RAM would copy
    /// it for no one.
    ///
    /// A question still waiting to publish one of `owner`'s heads — the
    /// client left while the first question was queued — publishes none.
    ///
    /// Returns the retained-slot report when the count moved: nothing else may
    /// step the scheduler after this, and a gauge left where the fan-out put
    /// it would read as a leak.
    pub fn end_fan_out(&mut self, owner: FanOutId) -> Vec<SchedEvent> {
        for r in &mut self.requests {
            r.input
                .reuse_boundaries
                .retain(|b| b.lifetime != BoundaryLifetime::FanOut(owner));
        }
        for head in self.prefix.fan_out_heads(owner) {
            if self.prefix.unretain(head) {
                self.release_prefix_claim(Some(head));
            }
        }
        let mut events = Vec::new();
        self.report_retained_slots(&mut events);
        events
    }

    /// The request's lifecycle state (test / telemetry observability).
    /// `None` when `request` is unknown. An issued id no longer held was
    /// reaped (GitHub #269), and only a finished request is.
    pub fn request_state(&self, request: RequestId) -> Option<RequestState> {
        match self.requests.iter().find(|r| r.id == request) {
            Some(r) => Some(r.state),
            None if self.issued.contains(&request) => Some(RequestState::Done),
            None => None,
        }
    }

    /// Whether `request` is mid-transfer to or from KV-disk (spec
    /// vram-budget/03): in no batch and no round until the transfer ends.
    pub fn in_transfer(&self, request: RequestId) -> bool {
        self.requests.iter().any(|r| r.id == request && r.moving)
    }

    /// The request's prefill progress (P3-01, ADR 0018): prompt tokens
    /// already sent to the compute backend. Durable — this can hold a
    /// partial value across many `advance()` calls while the request sits
    /// in `Prefilling`. `None` when `request` is unknown.
    pub fn prefill_progress(&self, request: RequestId) -> Option<u32> {
        self.requests
            .iter()
            .find(|r| r.id == request)
            .map(|r| r.prefill_progress)
    }

    /// The request's GDN recurrent-state position (core-02, P3-01): a
    /// single absolute counter over the whole sequence (prompt tokens then
    /// generated tokens) — chunk boundaries during prefill and per-token
    /// boundaries during decode both checkpoint into the same counter, so
    /// it never runs backwards. `None` when `request` is unknown.
    pub fn gdn_position(&self, request: RequestId) -> Option<usize> {
        self.requests
            .iter()
            .find(|r| r.id == request)
            .map(|r| r.gdn.position())
    }

    // ── core-06: the KV-RAM host tier ───────────────────────────────────

    /// The retained-lane candidates for victim selection (core-06): every
    /// running request's lane, excluding the protection's donors (donors
    /// are never evicted while the protection is open), reserved lanes (a
    /// lane whose shared prefix is claimed by an earlier-queued interactive
    /// request — core-07). A request holding a shared prefix is a candidate
    /// like any other since GitHub #190: its snapshot materializes the shared
    /// pages, so it resumes as a sequence that owns its whole history.
    fn retained_lane_candidates(&self) -> Vec<RetainedLaneCandidate> {
        let donors: std::collections::HashSet<RequestId> = self
            .protection
            .as_ref()
            .map(|p| p.donor_ids.iter().copied().collect())
            .unwrap_or_default();
        self.requests
            .iter()
            .filter(|r| r.state == RequestState::Running && !r.moving)
            .filter(|r| !donors.contains(&r.id))
            .map(|r| RetainedLaneCandidate {
                lane: r.lane.expect("a running request holds a lane"),
                owner: r.class,
                use_tick: self.tick,
                reserved_for_earlier_interactive: self.reserved_for_earlier_interactive(r),
            })
            .collect()
    }

    /// The lowest-value resident, lane-less `Prefilling` request eligible
    /// for eviction (P4-07, GitHub #125; class-aware priority per ADR
    /// 0023, GitHub #127): device-resident (holds real KV pages, a GDN
    /// slot and conv taps) but holding no decode lane at all — whether it
    /// is the sole half-prefilled request still chunking, or a
    /// fully-prefilled one still queued for a lane deal. Excludes `exclude` (a
    /// request index this call must never pick — the blocked head itself,
    /// when called from [`Self::try_evict_for_head`]: without this, a
    /// `Prefilling`-complete head queued for a lane matches this method's
    /// own filter and would be "evicted" to make room for itself).
    ///
    /// Ordering ([`choose_resident_candidate_victim`]): request class
    /// (Agent before Interactive), then oldest-submitted (request id) as
    /// the LRU proxy — a lane-less candidate has already had eligibility
    /// and protection settled by this method's own filtering, so class and
    /// LRU are all that remain (the GPU-residency half of ADR 0023's
    /// ordering [`RetainedLaneCandidate`] shares). `None` when no eligible
    /// candidate exists.
    fn prefilling_eviction_candidate(&self, exclude: Option<usize>) -> Option<usize> {
        let candidates: Vec<ResidentCandidate> = self
            .requests
            .iter()
            .enumerate()
            .filter(|(i, r)| {
                Some(*i) != exclude
                    && r.state == RequestState::Prefilling
                    && r.resident
                    && !r.moving
            })
            .map(|(_, r)| ResidentCandidate { request_id: r.id, owner: r.class })
            .collect();
        let victim_id = choose_resident_candidate_victim(&candidates)?;
        self.requests.iter().position(|r| r.id == victim_id)
    }

    /// Whether `r`'s lane is reserved for an earlier-queued interactive
    /// request (core-07 wiring, ADR 0004): `r` holds a shared prefix
    /// (its prompt head is a cached sibling prefix) that an *earlier-
    /// queued* (smaller request id — submitted first) *interactive*
    /// request still claims while it waits (Admitted / Prefilling, not
    /// yet on a lane). Evicting `r`'s lane to the host tier would move
    /// the warm shared prefix out of the pool while the earlier
    /// interactive request still needs it — so the lane is not an
    /// eviction victim (reference policy, ported per ADR 0004).
    fn reserved_for_earlier_interactive(&self, r: &Request) -> bool {
        let Some(entry) = r.prefix_entry else {
            return false; // no shared prefix: nothing reserved
        };
        self.requests.iter().any(|c| {
            c.prefix_entry == Some(entry)
                && c.class == RequestClass::Interactive
                && c.id < r.id
                && (c.state == RequestState::Admitted || c.state == RequestState::Prefilling)
        })
    }

    /// Re-queue a discarded (evicted) request for re-prefill (core-06): its
    /// host-tier snapshot was discarded (the tier was full), so the request
    /// goes back to `Admitted` (re-prefills from the start — its warmed KV
    /// is gone) and its service-work counters are reset.
    fn requeue_request(&mut self, idx: usize, events: &mut Vec<SchedEvent>) {
        // GitHub #190: a KV-RAM blob it never restored from is not its to hold
        // across a fresh prefill.
        self.release_kv_ram_claim(idx, false);
        self.release_disk_claim(idx, false);
        let r = &mut self.requests[idx];
        // core-07: capture the shared-prefix claim (the `requeue()` below
        // resets it; a re-queued request re-prefills from the start and
        // may re-claim a live entry on its fresh prefill).
        let prefix_entry = r.prefix_entry;
        r.requeue(); // Evicted → Admitted, lane released (there is none).
        r.tokens = 0;
        // GitHub #242: and the trace it built, since the re-prefill draws
        // step 0 again — a constrained decode that kept it would answer with twice its
        // own digits.
        r.drawn.clear();
        let effective_max = generation_budget(&self.config, &r.input);
        r.remaining_work = effective_max as u64;
        r.backfill_class = BackfillClass::None;
        r.backfill_epoch = 0;
        // core-07: restore the full (unshrunk) reservation — the re-queued
        // request re-prefills its *entire* prompt (not just its tail), so
        // its pool charge must cover `prompt + max` pages again (the claim
        // loop shrinks it to the tail if a live entry is re-claimed).
        let full_pages = u64::from(sequence_tokens(&self.config, &r.input))
            .div_ceil(self.config.kv_page_tokens as u64) as u32;
        r.resources.kv_pages = full_pages;
        events.push(SchedEvent::Requeued { request: r.id });
        // core-07: release the shared-prefix claim (its pages return to
        // the pool when the last claimant releases).
        self.release_prefix_claim(prefix_entry);
    }

    /// Make room in the host tier for `bytes` (core-06, GitHub #125):
    /// discard the lowest-value entries (probation LRU) while the tier is
    /// over budget, re-queueing each discarded request (its snapshot was
    /// lost — it re-prefills from the start) and freeing its pinned buffer
    /// at the leaf (`Compute::discard_snapshot`). Returns `true` when the
    /// tier can hold `bytes` (there is room, or it was made).
    ///
    /// Room is a *hole*, not a count of free bytes (GitHub #213, ADR 0030):
    /// KV-RAM is one pinned arena, so free bytes scattered between live
    /// blobs are bytes a blob still cannot be placed in.
    /// [`Compute::host_blob_fits`] is what knows the difference, and the same
    /// victim order runs for a fragmented arena as for a full budget — down
    /// to an empty tier, whose `false` is how the evict does not happen.
    ///
    /// Spec vram-budget/03: on a load with KV-disk nothing live leaves KV-RAM
    /// for nowhere. A victim is moved to the disk instead -- live always,
    /// retained when it outranks the disk's lowest file, else discarded as
    /// before -- and since its bytes are KV-RAM's until its file commits,
    /// the room is [`KvRamRoom::Coming`], not made. When nothing can move,
    /// the answer is [`KvRamRoom::None`] and nothing was discarded.
    ///
    /// GitHub #310: a blob larger than the whole tier is refused on either
    /// load before anything is given up -- no victim order can make room
    /// for it, and without a disk each live victim was a request re-queued
    /// for nothing.
    fn make_host_room_for_bytes(&mut self, bytes: u64, events: &mut Vec<SchedEvent>) -> KvRamRoom {
        if bytes > self.host.capacity_bytes() {
            return KvRamRoom::None;
        }
        if self.disk.is_some() {
            return self.make_host_room_moving(bytes, events);
        }
        while !self.kv_ram_has_room(bytes) {
            let now = self.now();
            match self.host.evict_for_live(now) {
                Some(KvRamVictim::Retained(discarded)) => {
                    self.forget_kv_ram_blob(discarded, events);
                }
                Some(KvRamVictim::Live(discarded)) => {
                    self.compute.discard_snapshot(discarded.request);
                    // GitHub #224: the tier's own eviction, emitted before
                    // the requeue it causes — the snapshot left KV-RAM
                    // whether or not the request is still around to be put
                    // back on the queue.
                    events.push(SchedEvent::SnapshotDropped {
                        request: discarded.request,
                    });
                    if let Some(idx) = self.requests.iter().position(|r| r.id == discarded.request) {
                        self.requeue_request(idx, events);
                    }
                }
                None => return KvRamRoom::None, // the tier is empty (nothing to evict)
            }
        }
        KvRamRoom::Made
    }

    /// Whether KV-RAM can hold and place a blob of `bytes` now: budget and a
    /// span long enough (GitHub #213).
    fn kv_ram_has_room(&self, bytes: u64) -> bool {
        self.host.used_bytes() + bytes <= self.host.capacity_bytes() && self.compute.host_blob_fits(bytes)
    }

    /// [`Self::make_host_room_for_bytes`] on a load with KV-disk.
    ///
    /// GitHub #765 (ADR 0045): a blob on its way to the disk to make room for
    /// retained state holds this room back like any write where its commit
    /// makes the room: its commit gives the bytes back, so the victim waits
    /// for it ([`KvRamRoom::Coming`]). GitHub #766, #922: where it does not,
    /// it gives way to the next victim's departure that does
    /// ([`Self::retained_write_gives_way`]).
    fn make_host_room_moving(&mut self, bytes: u64, events: &mut Vec<SchedEvent>) -> KvRamRoom {
        loop {
            if self.kv_ram_has_room(bytes) {
                return KvRamRoom::Made;
            }
            if self.retained_write_gives_way(bytes, 0).is_some() {
                self.give_way_to_live_move();
            }
            let now = self.now();
            match self.host.peek_for_live(now) {
                None if self.host.is_moving() => return KvRamRoom::Coming,
                None => return KvRamRoom::None,
                Some(KvRamVictim::Retained(entry)) => match self.demote_retained(entry.blob, RoomFor::Live, true, events) {
                    Demotion::Started | Demotion::Busy => return KvRamRoom::Coming,
                    Demotion::Refused => {
                        if let Some(entry) = self.host.discard_retained(entry.blob) {
                            self.forget_kv_ram_blob(entry, events);
                        }
                    }
                },
                Some(KvRamVictim::Live(entry)) => match self.demote_live(entry.request, events) {
                    Demotion::Started | Demotion::Busy => return KvRamRoom::Coming,
                    Demotion::Refused => return KvRamRoom::None,
                },
            }
        }
    }

    /// Snapshot `v_idx` to the host tier and release its GPU-resident state
    /// (P4-07, GitHub #125): query the real snapshot size, make room for it
    /// in the host tier's byte budget, snapshot to pinned host memory and
    /// release the sequence (`Compute::evict`), record the tier entry (its
    /// resume phase / lane taken from `resume_phase` / `lane`), transition
    /// the request (`Request::evict` for `Running`, `Request::evict_prefilling`
    /// for `Prefilling`), free `lane` if any, and release the resident-slot
    /// + KV-page charge (`Self::unmaterialize`). Returns `true` on success,
    /// `false` on any refusal (an invalid GDN boundary — unreachable by
    /// construction for either caller — a host-tier byte budget that
    /// cannot be freed, or a leaf-level failure) — the caller leaves the
    /// candidate exactly as it was.
    ///
    /// Spec vram-budget/03: on a load with KV-disk the victim goes to KV-RAM
    /// when it can make room, waits while KV-RAM sends something to the disk
    /// for it, or goes straight to the disk when KV-RAM cannot take it at all
    /// -- [`Moved::Started`] for either of the last two. GitHub #309: the
    /// move into KV-RAM itself is [`Compute::kv_ram_move_out`], and a backend
    /// that moves it a window at a time makes it [`Moved::Started`] too: the
    /// victim leaves the device when [`Self::kv_ram_pass`] sees it land.
    fn snapshot_and_evict(
        &mut self,
        v_idx: usize,
        resume_phase: ResumePhase,
        lane: Option<LaneId>,
        events: &mut Vec<SchedEvent>,
    ) -> Moved {
        let (v_id, v_pages, v_gdn, v_prefix) = {
            let v = &self.requests[v_idx];
            (v.id, v.resources.kv_pages, v.gdn.clone(), v.prefix_entry)
        };
        // GitHub #190: a request holding a shared prefix is snapshotted with
        // the prefix's pages materialized into its blob, so it comes back as a
        // sequence owning every page of its history — and needs a reservation
        // for all of them, not the tail its claim shrank it to.
        let restore_pages = if v_prefix.is_some() {
            sequence_tokens(&self.config, &self.requests[v_idx].input)
                .div_ceil(self.config.kv_page_tokens)
        } else {
            v_pages
        };
        // core-02: only a chunk-boundary-consistent sequence may be
        // snapshotted. A `Running` candidate is always past its last
        // completed decode round, and a `Prefilling` eviction candidate is
        // only ever selected once `resident` (i.e. its first chunk already
        // landed and checkpointed) — so this is unreachable by
        // construction rather than by timing, the same invariant the
        // leaf's own `NOT_AT_BOUNDARY` refusal exists for.
        if !v_gdn.is_valid_snapshot_point(v_gdn.position()) {
            return Moved::Nothing;
        }
        // Query the real snapshot size *before* moving or releasing
        // anything (`Compute::snapshot_size` is a cheap, non-destructive
        // query) so the host tier's byte budget can be checked (and made
        // room for) before the victim's GPU sequence is touched — a tier
        // that cannot make room leaves the victim exactly as it was rather
        // than releasing its GPU state for nothing.
        let bytes = match self.compute.snapshot_size(v_id) {
            Ok(bytes) => bytes,
            Err(_) => return Moved::Nothing, // refused (unreachable per the boundary note above)
        };
        // GitHub #309: a copy off the device just failed. Nothing moves for a
        // moment -- nor gives anything up to make room for a move.
        if self.moves_out_paused() {
            return Moved::Nothing;
        }
        // Make room in the host tier (re-queueing any discarded snapshot).
        match self.make_host_room_for_bytes(bytes, events) {
            KvRamRoom::Made => {}
            KvRamRoom::Coming => return Moved::Started,
            KvRamRoom::None => {
                return self.spill_to_disk(v_idx, resume_phase, lane, restore_pages, bytes, events);
            }
        }
        // Snapshot to pinned host memory and release the GPU sequence (its
        // KV pages, GDN slot and conv taps) — nothing else runs between the
        // size query above and this call on this single-threaded scheduler,
        // so the move cannot fail where `snapshot_size` just succeeded.
        let started = Instant::now();
        let Ok((bytes, how)) = self.compute.kv_ram_move_out(v_id) else {
            return Moved::Nothing;
        };
        let out = RamOut {
            request: v_id,
            resume_phase,
            lane,
            restore_pages,
            bytes,
        };
        if how == KvRamMove::Started {
            // GitHub #309: the blob leaves a window at a time between steps.
            // Its bytes are KV-RAM's now; the victim keeps its pages, slot
            // and lane, in no round, until the last window lands.
            debug_assert!(self.kv_ram_out.is_none(), "one move out of the device at a time");
            self.host.begin_landing(v_id, bytes);
            self.requests[v_idx].moving = true;
            self.kv_ram_out = Some(out);
            return Moved::Started;
        }
        let snapshot_micros = started.elapsed().as_micros() as u64;
        self.capture_moved_out(v_idx, out, snapshot_micros, events);
        Moved::Now
    }

    /// The scheduler's half of live sequence `v_idx` landing in KV-RAM
    /// (GitHub #125; #309 for one that landed a window at a time): its tier
    /// entry, its leaving the device, and the `Evicted` fact,
    /// `snapshot_micros` after the move started.
    fn capture_moved_out(&mut self, v_idx: usize, out: RamOut, snapshot_micros: u64, events: &mut Vec<SchedEvent>) {
        let RamOut {
            request: v_id,
            resume_phase,
            lane,
            restore_pages,
            bytes,
        } = out;
        let (v_class, v_tokens, v_progress, v_work, v_gdn) = {
            let v = &self.requests[v_idx];
            (v.class, v.tokens, v.prefill_progress, v.remaining_work, v.gdn.clone())
        };
        let entry = HostEntry {
            request: v_id,
            resume_phase,
            lane,
            owner: v_class,
            pages: restore_pages,
            bytes,
            tokens: v_tokens,
            prefill_progress: v_progress,
            remaining_work: v_work,
            gdn: v_gdn,
            tier: Tier::Probation,
            use_tick: self.tick,
        };
        // Record the entry (`make_host_room_for_bytes` already guaranteed
        // room for `bytes`, so this cannot fail on capacity; the GDN
        // boundary was already checked above).
        self.host
            .capture(entry)
            .expect("room was made for `bytes` and the boundary was already checked");
        self.leave_device(v_idx, resume_phase, lane, restore_pages);
        events.push(SchedEvent::Evicted {
            request: v_id,
            snapshot_micros,
        });
    }

    /// The scheduler's half of a victim leaving the device, wherever it went
    /// (GitHub #125; spec vram-budget/03): its lifecycle, its lane, its
    /// charges and its prefix claim.
    fn leave_device(&mut self, v_idx: usize, resume_phase: ResumePhase, lane: Option<LaneId>, restore_pages: u32) {
        let (v_id, v_progress, v_prefix) = {
            let v = &self.requests[v_idx];
            (v.id, v.prefill_progress, v.prefix_entry)
        };
        match resume_phase {
            ResumePhase::Running => {
                self.requests[v_idx].evict();
            }
            ResumePhase::Prefilling => {
                self.requests[v_idx].evict_prefilling();
            }
        }
        if let Some(lane) = lane {
            self.free_lanes.push(lane);
        }
        // P4-07, GitHub #125: releases the resident-slot + KV-page charge —
        // the leaf just released exactly that state above.
        self.unmaterialize(v_idx);
        // GitHub #190: the leaf dropped the sequence's hold on its prefix with
        // the sequence; this is the ledger's half. What comes back is a
        // standalone sequence, so it holds no claim and owns every page up to
        // where it stopped — no publish point below that is reachable again.
        if v_prefix.is_some() {
            self.release_prefix_claim(v_prefix);
            let r = &mut self.requests[v_idx];
            r.prefix_entry = None;
            r.prefix_publisher = None;
            r.shared_prefix_tokens = 0;
            r.shared_pages = 0;
            r.resources.kv_pages = restore_pages;
            r.standalone_tokens = v_progress;
        }
        // A `Prefilling`-phase eviction (GitHub #125) can target the
        // *protected head itself* — a request that was blocked purely on
        // lanes, with no eligible `Running` victim, falls through to
        // `Self::prefilling_eviction_candidate`, which never selects the
        // head being evaluated (`try_evict_for_head`'s own `exclude`), but
        // *can* select a *different* half-prefilled request that happens
        // to be the head of some other, still-open protection (e.g. a
        // separate fresh candidate's own materialization gate evicting it).
        // Mirrors `Self::release_request`'s own stale-protection clear:
        // without this, the next blocked head would incorrectly reuse a
        // protection frozen around a request that is no longer even
        // queued.
        if self.protection.as_ref().map(|p| p.head_request_id) == Some(v_id) {
            self.protection = None;
        }
    }

    /// Evict the single lowest-value eligible victim (core-06, GitHub
    /// #125): a retained decode lane first (ADR 0004's ported policy,
    /// [`choose_retained_lane_victim`]), a resident lane-less half-prefilled
    /// request otherwise ([`Self::prefilling_eviction_candidate`]).
    /// `head` is the request index this call must never pick as its own
    /// victim (the blocked head being evaluated for its own admission — see
    /// [`Self::try_evict_for_head`]). Returns `true` when
    /// a victim was evicted, `false` when none remains eligible.
    ///
    /// The head's lane deal is this order's only caller (ADR 0045): a
    /// shortage of pages takes [`page_shortage_victims`]'s instead.
    ///
    /// Spec vram-budget/03: [`Moved::Started`] when the victim's move takes
    /// more than this call -- the caller waits for it rather than choosing
    /// another.
    fn evict_one_victim(&mut self, head: usize, events: &mut Vec<SchedEvent>) -> Moved {
        // `head` is always `Prefilling` (queued for a lane), so it can never
        // be a `Running`-lane candidate in the first place — nothing to guard
        // here specifically; `Self::prefilling_eviction_candidate` is where
        // excluding it actually matters.
        let candidates = self.retained_lane_candidates();
        if let Some(victim_lane) = choose_retained_lane_victim(&candidates) {
            let Some(v_idx) = self
                .requests
                .iter()
                .position(|r| r.lane == Some(victim_lane))
            else {
                return Moved::Nothing;
            };
            return self.snapshot_and_evict(v_idx, ResumePhase::Running, Some(victim_lane), events);
        }
        if let Some(v_idx) = self.prefilling_eviction_candidate(Some(head)) {
            return self.snapshot_and_evict(v_idx, ResumePhase::Prefilling, None, events);
        }
        Moved::Nothing
    }

    /// A request's **rank** (ADR 0045): its class, then its submission order.
    fn rank_of(r: &Request) -> Rank {
        Rank {
            class: r.class,
            request_id: r.id,
        }
    }

    /// Every live, device-resident sequence but `requester`, as a shortage of
    /// pages weighs it (ADR 0045, spec vram-budget/03 AC 32): the lane holders
    /// and the lane-less resident ones, with what keeps each from being a
    /// victim.
    fn page_shortage_candidates(&self, requester: usize) -> Vec<PageShortageCandidate> {
        let donors: &[RequestId] = self.protection.as_ref().map_or(&[], |p| &p.donor_ids);
        self.requests
            .iter()
            .enumerate()
            .filter(|&(i, r)| {
                i != requester
                    && (r.state == RequestState::Running || (r.state == RequestState::Prefilling && r.resident))
            })
            .map(|(_, r)| {
                let decoding = r.state == RequestState::Running;
                PageShortageCandidate {
                    rank: Self::rank_of(r),
                    decoding,
                    in_transfer: r.moving,
                    donor: donors.contains(&r.id),
                    reserved_for_earlier_interactive: decoding && self.reserved_for_earlier_interactive(r),
                }
            })
            .collect()
    }

    /// Move live sequence `victim` down a tier (ADR 0045): a lane holder
    /// resumes on a lane, a lane-less one resumes prefilling from its
    /// progress.
    fn move_down(&mut self, victim: RequestId, events: &mut Vec<SchedEvent>) -> Moved {
        let Some(v_idx) = self.requests.iter().position(|r| r.id == victim) else {
            return Moved::Nothing;
        };
        match self.requests[v_idx].lane {
            Some(lane) => self.snapshot_and_evict(v_idx, ResumePhase::Running, Some(lane), events),
            None => self.snapshot_and_evict(v_idx, ResumePhase::Prefilling, None, events),
        }
    }

    /// Make room for `needed` additional resources on top of what is
    /// currently charged, for the admission of `requester` (P4-07, GitHub
    /// #125; ADR 0045): moves the first of [`page_shortage_victims`],
    /// repeatedly, until `needed` fits alongside current usage -- and only
    /// while those victims, all of them moved, would make the whole room.
    /// Otherwise nothing moves and the requester waits: what moved would
    /// only come back into the room it left. This is the materialization
    /// gate's path, and on the fixed branch the only one a shortage of pages
    /// takes: a restore never comes here, and neither does the head's lane
    /// deal ([`Self::try_evict_for_head`]), which keeps its own order.
    ///
    /// GitHub #444 (ADR 0045): a victim frees its own
    /// reservation and the pages of its prefix chain that only retained state
    /// holds beside it: those it published or lent, and those it claimed from
    /// a finished request. GitHub #765: the victims are counted together
    /// ([`Self::moves_cover`]), so a link several of them stand on counts once
    /// they have all gone, and only as far as each can move in this advance
    /// ([`Self::victims_that_can_move`]). A move a
    /// window at a time, as on both leaves, lands in a later advance, whose
    /// admission gives that retained state up in its own first-victim pass; a
    /// move that completes here, on a synchronous backend such as the mock, is
    /// followed by that pass at once, so the need is met in the advance that
    /// moved.
    ///
    /// GitHub #445 (ADR 0045): the claims of the
    /// requests waiting below the requester go before anything moves, after
    /// retained state, once the two make the whole room. Nothing moves for
    /// room a bet holds. GitHub #789: so do, after them, the claims whose
    /// restore from KV-disk holds room, each its whole bound and a resident
    /// slot, and before them for a resident slot short
    /// ([`Self::yield_disk_claims_for_slots`]). GitHub #790: where the bets
    /// do not make the room and a resident slot is short, which only a move
    /// then frees, the gate gives nothing up before it comes here: the move
    /// goes first, and retained state after it only for the pages still
    /// short.
    fn make_room(&mut self, requester: usize, needed: &AdmissionResources, events: &mut Vec<SchedEvent>) -> bool {
        let need_fits = |s: &Self| s.charged().add(needed).fits(&s.capacity);
        let rank = Self::rank_of(&self.requests[requester]);
        loop {
            if need_fits(self) {
                return true;
            }
            if self.bets_make_room(rank, needed) {
                self.yield_disk_claims_for_slots(rank, needed);
                if self.reclaim_retained_until(need_fits, GiveUp::ClaimsBelow(rank), events) {
                    return true;
                }
            }
            // Spec vram-budget/03: one move at a time. While one is under
            // way the room it makes is coming, and choosing a second victim
            // would move work nobody needs moved yet.
            if self.moving_out() {
                return false;
            }
            // GitHub #765: the victims are counted together, as the
            // admission's cover test counts them, so a link only a set of
            // them frees counts once they have all gone.
            let victims = self.victims_that_can_move(requester);
            let first = victims.first().map(|r| r.id).filter(|_| self.moves_cover(requester, needed, &victims));
            let Some(victim) = first else {
                return false;
            };
            let moved = self.move_down(victim, events);
            // GitHub #921: a move into KV-RAM took the bytes the count held
            // there, which are KV-RAM's own from now on.
            if self.moved_into_kv_ram(victim) {
                self.let_go_counted_kv_ram(requester);
            }
            if moved != Moved::Now {
                return false;
            }
            // GitHub #444: what held the victim's chain beside it is retained
            // state now, given up first as ever (ADR 0029).
            self.reclaim_retained_until(need_fits, GiveUp::RetainedState, events);
        }
    }

    /// Whether the bets make the room for `needed`, an admission ranked
    /// `rank`, nothing moved (GitHub #445, #789, ADR 0045): retained state
    /// and the claims waiting below `rank` together, the claims whose restore
    /// from KV-disk holds room among them. Only then does a claim go, so it
    /// never goes for nothing.
    fn bets_make_room(&self, rank: Rank, needed: &AdmissionResources) -> bool {
        let given_up = AdmissionResources {
            kv_pages: self.pages_given_up_for(rank),
            ..AdmissionResources::default()
        }
        .add(&self.room_disk_claims_give_back(rank));
        self.charged().add(needed).sub(&given_up).is_none_or(|after| after.fits(&self.capacity))
    }

    /// Whether the room for `needed`, `requester`'s admission, can be made in
    /// this advance (GitHub #764, ADR 0045), read before anything is given
    /// up: everything that comes back once retained state, the claims waiting
    /// below the requester and, while no move is under way, every live
    /// sequence [`Self::make_room`] may move have all gone. Every way the
    /// requester enters in this advance needs that room: the first-victim pass
    /// alone, the claims below beside it, or a first move, which `make_room`
    /// makes only when the victims it sees then would cover the need. So when
    /// it falls short the requester could not enter in this advance, and
    /// giving retained state up would buy nothing, every advance it waits.
    /// GitHub #765: it is `make_room`'s own count, over the victims that can
    /// move ([`Self::victims_that_can_move`]). Where it holds and no move
    /// starts after all (a copy or a file that fails to start), retained
    /// state given up for pages has gone for nothing, in that advance; an
    /// entry short of a resident slot gives none up before its move (GitHub
    /// #790). GitHub #766: the count reads the disk's volume too, so a move
    /// the volume turns away at its margin gives nothing up. Where that
    /// refusal is what stops a move the disk's ledger alone would have let
    /// make the room, the answer is [`CanMove::VolumeRefuses`], for the
    /// admission to tell as the write would have. GitHub #920: where it
    /// holds, the answer carries the disk room its moves count, in file
    /// bytes: the files of the victims up to the first whose move, with those
    /// before it, covers the need, none where the bets alone do. The
    /// admission holds it as the counted room ([`Self::hold_counted_room`]).
    /// GitHub #921: with the KV-RAM bytes of the first of those victims,
    /// where KV-RAM takes it as it stands or as the write for retained state
    /// giving way to it makes its room.
    fn room_can_be_made(&self, requester: usize, needed: &AdmissionResources) -> (CanMove, CountedRoom) {
        let (moving, refused) = self.victims_moving(requester);
        let victims: Vec<&Request> = moving.iter().map(|&(victim, _)| victim).collect();
        let can_start = refused.map_or(victims.len(), |(at, _)| at);
        if self.moves_cover(requester, needed, &victims[..can_start]) {
            let counted = match moving[..can_start].iter().any(|&(_, room)| room != CountedRoom::default()) {
                false => CountedRoom::default(),
                true => {
                    let needs = (0..can_start)
                        .find(|&n| self.moves_cover(requester, needed, &victims[..n]))
                        .unwrap_or(can_start);
                    moving[..needs].iter().fold(CountedRoom::default(), |sum, &(_, room)| sum.add(room))
                }
            };
            return (CanMove::Yes, counted);
        }
        let none = CountedRoom::default();
        match refused {
            Some((_, bytes)) if self.moves_cover(requester, needed, &victims) => (CanMove::VolumeRefuses(bytes), none),
            _ => (CanMove::No, none),
        }
    }

    /// Whether the room for `needed`, `requester`'s admission, is there once
    /// retained state, the claims waiting below the requester and the live
    /// sequences `moved` have all gone (GitHub #764, #765, ADR 0045): each
    /// victim frees its reservation and a resident slot, and with them come
    /// back the links of the device's chains that only they, retained state
    /// and those claims hold, a link several victims stand on together
    /// included ([`Self::pages_given_up_beside`]). The chains are read only
    /// when the reservations alone fall short. GitHub #789: the claims whose
    /// restore from KV-disk holds room give theirs back too, a whole bound and
    /// a resident slot each ([`Self::room_disk_claims_give_back`]).
    fn moves_cover(&self, requester: usize, needed: &AdmissionResources, moved: &[&Request]) -> bool {
        let covers = |freed: &AdmissionResources| {
            self.charged()
                .add(needed)
                .sub(freed)
                .is_none_or(|after| after.fits(&self.capacity))
        };
        let rank = Self::rank_of(&self.requests[requester]);
        let held = AdmissionResources {
            kv_pages: moved.iter().map(|r| r.resources.kv_pages).sum::<u32>(),
            resident_slots: moved.len() as u32,
            ..AdmissionResources::default()
        }
        .add(&self.room_disk_claims_give_back(rank));
        covers(&held)
            || covers(&held.add(&AdmissionResources {
                kv_pages: self.pages_given_up_beside(rank, moved),
                ..AdmissionResources::default()
            }))
    }

    /// The live sequences [`Self::make_room`] may move for `requester`, in
    /// the order it moves them, as far as each move could start in this
    /// advance (GitHub #765, ADR 0045). None while a move is under way (spec
    /// vram-budget/03: one at a time) or moves are paused after a failed copy
    /// (GitHub #309). The list stops at the first victim whose move could not
    /// start ([`Self::move_could_start`]), since `make_room` moves nothing
    /// past a move that does not happen. Read without side effects, so it
    /// leaves out only a move that could not start in this advance: one it
    /// lets through may still fail to.
    fn victims_that_can_move(&self, requester: usize) -> Vec<&Request> {
        let (mut victims, refused) = self.victims_moving(requester);
        if let Some((at, _)) = refused {
            victims.truncate(at);
        }
        victims.into_iter().map(|(victim, _)| victim).collect()
    }

    /// [`Self::victims_that_can_move`], and where a volume at its margin
    /// first turned a victim's move away (GitHub #766): its place in the
    /// list and the bytes of the file it refused. The list goes on past it
    /// as the disk's ledger alone would read the moves, so the victims before
    /// that place are the ones that can move. GitHub #920: each victim with
    /// the room its move counts, the file bytes on the disk, 0 for none. The
    /// count holds each file in turn, so the disk is read beside the files of
    /// the victims before, and beside the counted room of every other entry,
    /// an entry's own being its moves' room. GitHub #921: and the KV-RAM
    /// bytes of the next victim's move, the one move whose KV-RAM room the
    /// count reads, where KV-RAM takes it as it stands, or as the write for
    /// retained state giving way to it makes its room (GitHub #922): a blob
    /// the first-victim pass gives up would otherwise take the free bytes the
    /// give-way's answer counted on.
    fn victims_moving(&self, requester: usize) -> (Vec<(&Request, CountedRoom)>, Option<(usize, u64)>) {
        if self.moving_out() || self.moves_out_paused() {
            return (Vec::new(), None);
        }
        let rank = Self::rank_of(&self.requests[requester]);
        let mut beside = self.counted_room_beside(Some(self.requests[requester].id)).disk;
        let mut victims: Vec<(&Request, CountedRoom)> = Vec::new();
        let mut refused = None;
        for id in page_shortage_victims(rank, &self.page_shortage_candidates(requester)) {
            let Some(victim) = self.requests.iter().find(|r| r.id == id) else {
                continue;
            };
            let Ok(bytes) = self.compute.snapshot_size(id) else {
                break;
            };
            let next = victims.is_empty();
            let (can, on_disk) = self.move_could_start(bytes, next, beside);
            let on_disk = match can {
                CanMove::Yes => on_disk,
                CanMove::VolumeRefuses(file) => {
                    refused.get_or_insert((victims.len(), file));
                    Some(file)
                }
                CanMove::No => break,
            };
            // GitHub #918: where the write gives way, the retained state whose
            // departure makes the room.
            let (kv_ram, departing) = match next {
                false => (0, None),
                true if self.kv_ram_has_room(bytes) => (bytes, None),
                true => self.retained_write_gives_way(bytes, beside).map_or((0, None), |gives| (bytes, gives.departing)),
            };
            let room = CountedRoom { disk: on_disk.map_or(0, disk_file_bytes), kv_ram, departing };
            beside += room.disk;
            victims.push((victim, room));
        }
        (victims, refused)
    }

    /// Whether moves off the device are paused after a copy off it failed
    /// (GitHub #309).
    fn moves_out_paused(&self) -> bool {
        self.moves_out_paused_until.is_some_and(|until| self.now() < until)
    }

    /// Whether moving a live blob of `bytes` off the device could start in
    /// this advance, read without side effects as [`Self::snapshot_and_evict`]
    /// would find it (GitHub #765): KV-RAM takes it, or the disk does
    /// ([`Self::disk_takes_live`]); a blob larger than all of KV-RAM goes to
    /// the disk or nowhere (GitHub #310). For the `next` victim to move KV-RAM
    /// is read as it stands. With no room in it and nothing to give up for
    /// one the blob goes to the disk, unless something on its way out of
    /// KV-RAM is making the room, which the move then waits for
    /// ([`KvRamRoom::Coming`]); and while a write for retained state is under
    /// way a move into KV-RAM short of room waits for it, since a demotion for
    /// it would wait behind that write, unless the write gives way to it
    /// (GitHub #766, #922, [`Self::retained_write_gives_way`]). On a load with
    /// KV-disk a live snapshot KV-RAM would give up for it goes to the disk,
    /// or, when the disk refuses it, the blob does. A victim after it is
    /// read against a KV-RAM the moves before it change, so only a blob
    /// larger than KV-RAM counts against it. GitHub #766: the disk is read as
    /// the write would read it, its ledger and its volume
    /// ([`Self::disk_takes_live`]). GitHub #920: beside `beside` file bytes
    /// counted for other files; with the answer, the bytes of the blob whose
    /// file a move that can start counts on the disk, if it counts one.
    fn move_could_start(&self, bytes: u64, next: bool, beside: u64) -> (CanMove, Option<u64>) {
        let on_disk = |blob: u64| {
            let can = self.disk_takes_live(blob, beside);
            (can, (can == CanMove::Yes).then_some(blob))
        };
        if bytes > self.host.capacity_bytes() {
            return on_disk(bytes);
        }
        if !next || self.kv_ram_has_room(bytes) {
            return (CanMove::Yes, None);
        }
        if self.write_for_retained_state().is_some() {
            return match self.retained_write_gives_way(bytes, beside) {
                Some(gives) => (CanMove::Yes, gives.file),
                None => (CanMove::No, None),
            };
        }
        match self.host.peek_for_live(self.now()) {
            Some(KvRamVictim::Live(entry)) if self.disk.is_some() => match on_disk(entry.bytes) {
                (CanMove::Yes, snapshot) => (CanMove::Yes, snapshot),
                (snapshot, _) => match on_disk(bytes) {
                    (CanMove::Yes, blob) => (CanMove::Yes, blob),
                    (blob, _) => (snapshot.or(blob), None),
                },
            },
            Some(_) => (CanMove::Yes, None),
            None if self.host.is_moving() => (CanMove::No, None),
            None => on_disk(bytes),
        }
    }

    /// Whether the write for retained state under way gives way to a live
    /// blob of `bytes` moving into KV-RAM, read without side effects (GitHub
    /// #766, ADR 0045): a write holds back a live move only when it makes
    /// that move's room. It gives way when its commit would not make the room
    /// and the departure of KV-RAM's next victim would, with the write's blob
    /// staying: a live snapshot's demotion, where the disk takes that
    /// snapshot then, its ledger with the write's charge lifted, and its
    /// volume ([`Self::disk_takes_live`]); or, GitHub #922, retained state's,
    /// whose file goes to the disk where the disk takes it then
    /// ([`Self::disk_takes_retained`]) and which is given up where not, as
    /// any retained victim is. The blob stays in KV-RAM
    /// ([`Self::give_way_to_live_move`]), so the room never waits for its
    /// span to come back. A move whose room the commit makes waits for it,
    /// and so does one whose room needs the commit and the departure both:
    /// giving way there buys a departure that does not make the room, and the
    /// blob would have to go after it. Where it gives way, returns the
    /// departure it gives way to. GitHub #920: the disk is read beside
    /// `beside` file bytes counted for other files.
    fn retained_write_gives_way(&self, bytes: u64, beside: u64) -> Option<GivesWay> {
        let Some((_, Spill::Retained { room_for: RoomFor::Retained, bytes: leaving, .. })) = self.spilling else {
            return None;
        };
        let (used, capacity) = (self.host.used_bytes(), self.host.capacity_bytes());
        let room_without = |gone: u64| used.saturating_sub(gone) + bytes <= capacity;
        if room_without(leaving) {
            return None;
        }
        match self.host.peek_for_live(self.now()) {
            Some(KvRamVictim::Live(entry)) => {
                (room_without(entry.bytes) && self.disk_takes_live(entry.bytes, beside) == CanMove::Yes)
                    .then_some(GivesWay { file: Some(entry.bytes), departing: None })
            }
            Some(KvRamVictim::Retained(entry)) => room_without(entry.bytes).then(|| GivesWay {
                file: self.disk_takes_retained(&entry, beside).then_some(entry.bytes),
                departing: Some(entry.blob),
            }),
            None => None,
        }
    }

    /// Whether the disk takes KV-RAM's retained `entry` for a live move's
    /// room once the write for retained state under way has given way to
    /// that move, read without side effects as [`Self::demote_retained`]
    /// would read it then (GitHub #922): a checkpoint, on a tier taking
    /// writes, ranking above files enough to make its room in the ledger with
    /// that write's charge lifted, and on the volume, both beside `beside`
    /// file bytes counted for other files.
    fn disk_takes_retained(&self, entry: &RetainedKvRamEntry, beside: u64) -> bool {
        let Some(disk) = self.disk.as_ref() else {
            return false;
        };
        let RetainedBlob::Checkpoint(id) = entry.blob else {
            return false;
        };
        if self.checkpoints.tiers().rank(ReuseSource::Disk).is_none()
            || self.disk_writes_paused()
            || !self.checkpoints.entries().iter().any(|e| e.id == id)
        {
            return false;
        }
        let (file, now) = (disk_file_bytes(entry.bytes).saturating_add(beside), self.now());
        let planned = match self.write_for_retained_state() {
            Some(leaving) => disk.plan_retained_room_without(file, leaving, entry.owner, entry.used_at, now),
            None => disk.plan_retained_room(file, entry.owner, entry.used_at, now),
        };
        planned.is_some_and(|victims| self.disk_fits_beside(entry.bytes, beside, self.disk_freed_by(&victims)))
    }

    /// The blob KV-RAM is writing to the disk to make room there for other
    /// retained state, if a write under way is one (GitHub #765,
    /// [`RoomFor::Retained`]).
    fn write_for_retained_state(&self) -> Option<DiskBlob> {
        self.spilling.filter(|(_, spill)| !spill.makes_live_room()).map(|(blob, _)| blob)
    }

    /// Whether the disk takes a live blob of `bytes` in this advance, read
    /// without side effects (GitHub #765, #766): a tier taking writes, with
    /// room in its ledger once the retained files a live blob may displace
    /// have gone and a write for retained state has given way to it, and on
    /// its volume above the margin, beside every file being written now and
    /// with the displaced files' bytes back ([`Compute::disk_fits`]). What
    /// the admission's count reads of a move that has to go to the disk, and
    /// what [`Self::spill_to_disk`] and [`Self::retained_write_gives_way`]
    /// read before a write for retained state gives way. A volume's refusal
    /// is [`CanMove::VolumeRefuses`], for the caller to tell. GitHub #920:
    /// beside `beside` file bytes counted for other files, taken in the
    /// ledger and on the volume alike: another entry's counted room, and in
    /// an admission's count the files of the victims before this one.
    fn disk_takes_live(&self, bytes: u64, beside: u64) -> CanMove {
        let Some(disk) = self.disk.as_ref() else {
            return CanMove::No;
        };
        if self.disk_writes_paused() {
            return CanMove::No;
        }
        let (file, now) = (disk_file_bytes(bytes).saturating_add(beside), self.now());
        let planned = match self.write_for_retained_state() {
            Some(leaving) => disk.plan_live_room_without(file, leaving, now),
            None => disk.plan_live_room(file, now),
        };
        match planned {
            None => CanMove::No,
            Some(victims) if self.disk_fits_beside(bytes, beside, self.disk_freed_by(&victims)) => CanMove::Yes,
            Some(_) => CanMove::VolumeRefuses(bytes),
        }
    }

    /// What is charged now, against [`Self::capacity`]: the lanes dealt, the
    /// pages reserved and pinned, the resident slots taken.
    fn charged(&self) -> AdmissionResources {
        AdmissionResources {
            lanes: N_DECODE_LANES as u32 - self.free_lanes.len() as u32,
            kv_pages: self.kv_used_pages,
            backend_pages: 0,
            resident_slots: self.resident_slots_used,
        }
    }

    /// The resident slots `needed` is short of beside what is charged: how
    /// many sequences have to leave the device before it fits (GitHub #789).
    fn slots_short(&self, needed: &AdmissionResources) -> u32 {
        self.charged().add(needed).slots_over(&self.capacity)
    }

    /// Try to admit a blocked head by evicting retained state until it fits
    /// (core-06, GitHub #125): the head is always already device-resident
    /// (a `Prefilling`, prefill-complete request), so it needs only a
    /// decode lane — [`Self::fits`] reflects that. Returns `true` once the
    /// head fits (the caller deals it), `false` when no evictable victim
    /// remains (the head is held — the backfill / donor wait path).
    fn try_evict_for_head(&mut self, head_idx: usize, events: &mut Vec<SchedEvent>) -> bool {
        loop {
            if self.fits(&self.requests[head_idx]) {
                return true;
            }
            // `head_idx` is itself `Prefilling` (queued for a lane) and so
            // matches `prefilling_eviction_candidate`'s own filter —
            // excluded here so the head is never evicted to make room for
            // itself.
            // No evictable victim (all reserved / none), or one on its way
            // (spec vram-budget/03): the head waits.
            if self.moving_out() || self.evict_one_victim(head_idx, events) != Moved::Now {
                return false;
            }
            // Loop: re-check whether the head now fits.
        }
    }

    /// Restore evicted (suspended) requests (core-06, GitHub #125): a
    /// restored request resumes from where it was evicted (no re-prefill),
    /// taking priority over a fresh prefill. A [`ResumePhase::Running`]
    /// entry needs a free decode lane; a [`ResumePhase::Prefilling`]
    /// (half-prefilled) entry needs none — it resumes chunking from
    /// [`crate::host::HostEntry::prefill_progress`] and re-earns a lane the
    /// normal way once its prefill completes. Either way, restoring
    /// re-materializes the request's resident-slot + KV-page charge
    /// (`Self::materialize`) before anything else, mirroring exactly what
    /// eviction released. A physical restore failure (a corrupt/foreign
    /// blob, or a leaf-level error) discards the snapshot and re-prefills
    /// the request instead — the same fallback the tier's own byte-budget
    /// discard uses.
    ///
    /// ADR 0045's entry rule (fixed branch): moved sequences come back in
    /// rank order, from KV-RAM and from the disk alike, each when its whole
    /// reservation fits beside the room held for every entry that outranks
    /// it and still waits -- a moved sequence, or an admitted newcomer not yet
    /// on the device ([`Self::waiting_above`]). So a newcomer that moved
    /// sequences for its room keeps it while it waits for the last move, and
    /// a lower-ranked sequence takes only the room beyond. A restore never
    /// moves anything: it takes free room, with retained state given up for
    /// it when that is what makes the room. A live disk blob has no restore
    /// floor -- it comes back whenever there is room.
    fn restore_pass(&mut self, events: &mut Vec<SchedEvent>) {
        for moved in self.moved_in_rank_order() {
            // On its way from KV-RAM to the disk: it comes back once its file
            // commits, and its room is held for it until then.
            if !moved.ready {
                continue;
            }
            let above = self.waiting_above(moved.rank);
            match moved.below {
                Below::KvRam => self.restore_from_kv_ram(moved.rank, above, events),
                Below::Disk => self.restore_from_disk(moved.rank, above, events),
            }
        }
    }

    /// The moved live sequences, in KV-RAM and on the disk, highest-ranked
    /// first (ADR 0045). One on its way back from the disk is not listed: it
    /// is charged on the device already.
    fn moved_in_rank_order(&self) -> Vec<MovedSequence> {
        let moved = |e: &HostEntry, below: Below, ready: bool| MovedSequence {
            rank: Rank {
                class: e.owner,
                request_id: e.request,
            },
            below,
            pages: e.pages,
            ready,
        };
        let mut all: Vec<MovedSequence> = self
            .host
            .live_entries()
            .map(|(e, to_disk)| moved(e, Below::KvRam, !to_disk))
            .collect();
        if let Some(disk) = self.disk.as_ref() {
            all.extend(
                disk.held()
                    .live_entries()
                    .filter(|&(_, restoring)| !restoring)
                    .map(|(e, _)| moved(e, Below::Disk, true)),
            );
        }
        all.sort_by(|a, b| Rank::entry_order(&a.rank, &b.rank));
        all
    }

    /// Whether a moved live sequence outranks `idx`, which then waits for it
    /// to come back (ADR 0045: entries are taken in rank order).
    fn outranked_by_a_moved_sequence(&self, idx: usize) -> bool {
        let rank = Self::rank_of(&self.requests[idx]);
        self.moved_in_rank_order().iter().any(|m| m.rank.outranks(&rank))
    }

    /// The room held for the entries that outrank `rank` and still wait (ADR
    /// 0045: entries are taken in rank order): every moved live sequence and
    /// every admitted newcomer not yet on the device above it, a reservation
    /// and a resident slot each.
    fn waiting_above(&self, rank: Rank) -> EntryRoom {
        let moved = self
            .moved_in_rank_order()
            .into_iter()
            .filter(|m| m.rank.outranks(&rank))
            .map(|m| m.pages);
        let newcomers = self
            .requests
            .iter()
            .filter(|r| r.waits_to_enter() && Self::rank_of(r).outranks(&rank))
            .map(|r| r.resources.kv_pages);
        moved.chain(newcomers).fold(EntryRoom::default(), |room, pages| EntryRoom {
            pages: room.pages + pages,
            slots: room.slots + 1,
        })
    }

    /// Whether a moved sequence's whole reservation of `pages`, and a
    /// resident slot, fit the device now beside the room held for the
    /// entries `above` it (ADR 0045's entry rule, fixed branch). Retained
    /// pages count as reclaimable: they are given up when that is what makes
    /// the room, and not otherwise. Nothing live moves.
    ///
    /// GitHub #445 (ADR 0045): so do the claims of the
    /// requests waiting below the sequence, `rank`, after retained state.
    fn make_entry_room(&mut self, pages: u32, above: EntryRoom, rank: Rank, events: &mut Vec<SchedEvent>) -> bool {
        if self.resident_slots_used + above.slots + 1 > self.capacity.resident_slots {
            return false;
        }
        let pages = pages + above.pages;
        let fits = move |s: &Self| s.kv_used_pages + pages <= s.capacity.kv_pages;
        if fits(self) {
            return true;
        }
        if self.kv_used_pages + pages > self.capacity.kv_pages + self.pages_given_up_for(rank) {
            return false;
        }
        self.reclaim_retained_until(fits, GiveUp::ClaimsBelow(rank), events)
    }

    /// Yield a claim below `rank` whose restore from KV-disk holds room for
    /// each resident slot `needed` is short of, the lowest-ranked first
    /// (GitHub #789): they alone of the bets give a slot back, so a need short
    /// of one takes theirs before retained state or a device claim goes for
    /// pages it does not need.
    fn yield_disk_claims_for_slots(&mut self, rank: Rank, needed: &AdmissionResources) {
        let short = self.slots_short(needed);
        for idx in self.disk_claims_below(rank).into_iter().take(short as usize) {
            self.yield_disk_claim(idx);
        }
    }

    /// Bring `request`'s live snapshot back from KV-RAM when it can enter
    /// beside the room held `above` it: in the call, or a window at a time
    /// (GitHub #309), charged now -- pages, resident slot, its lane -- and
    /// schedulable when it lands. One move onto the device at a time. A blob
    /// that fails to restore is dropped and its request re-prefills.
    fn restore_from_kv_ram(&mut self, rank: Rank, above: EntryRoom, events: &mut Vec<SchedEvent>) {
        if self.moving_in() {
            return;
        }
        let Some(victim) = self.host.entry(rank.request_id).cloned() else {
            return;
        };
        if victim.resume_phase == ResumePhase::Running && self.free_lanes.is_empty() {
            return; // no lane: leave it (retry next advance)
        }
        // The restored request's resident slot + pages must fit the GPU pool
        // either way.
        if !self.make_entry_room(victim.pages, above, rank, events) {
            return; // no room: leave it (retry next advance)
        }
        let idx = self
            .requests
            .iter()
            .position(|r| r.id == victim.request)
            .expect("a KV-RAM snapshot always maps to a request");
        let context_tokens = sequence_tokens(&self.config, &self.requests[idx].input);
        let started = Instant::now();
        match self.compute.kv_ram_move_in(victim.request, context_tokens) {
            Ok(KvRamMove::Done) => {
                let restore_micros = started.elapsed().as_micros() as u64;
                // P4-07, GitHub #125: re-charges resident_slots + kv_pages —
                // the leaf just re-materialized exactly that state above.
                self.materialize(idx);
                let lane = match victim.resume_phase {
                    ResumePhase::Running => Some(self.free_lanes.pop().expect("checked non-empty above")),
                    ResumePhase::Prefilling => None,
                };
                self.resume_moved_in(idx, lane, restore_micros, events);
            }
            Ok(KvRamMove::Started) => {
                // GitHub #309: charged now, its lane held; out of every
                // ranking in KV-RAM until its last window lands.
                self.materialize(idx);
                let lane = match victim.resume_phase {
                    ResumePhase::Running => Some(self.free_lanes.pop().expect("checked non-empty above")),
                    ResumePhase::Prefilling => None,
                };
                self.host.begin_restore(victim.request);
                self.requests[idx].moving = true;
                self.kv_ram_in = Some(RamIn {
                    request: victim.request,
                    lane,
                });
            }
            Err(_) => self.lose_kv_ram_snapshot(idx, events),
        }
    }

    /// The scheduler's half of a live sequence back on the device from
    /// KV-RAM, charged already (GitHub #125; #309 for one that came back a
    /// window at a time): its tier entry goes, promoted, and it resumes on
    /// `lane` -- which a sequence moved off one holds -- or prefilling from
    /// where it stopped.
    fn resume_moved_in(&mut self, idx: usize, lane: Option<LaneId>, restore_micros: u64, events: &mut Vec<SchedEvent>) {
        let request = self.requests[idx].id;
        let entry = self.host.restore(request).expect("the victim is a tier entry");
        match (entry.resume_phase, lane) {
            (ResumePhase::Running, Some(lane)) => {
                self.requests[idx].restore_lane(lane);
            }
            (ResumePhase::Prefilling, None) => {
                // Resume chunking from the snapshotted boundary, not from
                // zero.
                self.requests[idx].prefill_progress = entry.prefill_progress;
                self.requests[idx].restore_prefilling();
            }
            (phase, lane) => unreachable!("a {phase:?} sequence back with lane {lane:?}"),
        }
        events.push(SchedEvent::Restored {
            request,
            lane,
            restore_micros,
        });
    }

    /// A KV-RAM snapshot that could not be restored: drop it (never promoted
    /// — it did not actually resume) and free whatever the leaf still held
    /// for it, then re-prefill from scratch.
    fn lose_kv_ram_snapshot(&mut self, idx: usize, events: &mut Vec<SchedEvent>) {
        let request = self.requests[idx].id;
        self.host.discard_request(request);
        self.compute.discard_snapshot(request);
        self.requeue_request(idx, events);
    }

    /// Settle the windowed KV-RAM moves that ended since the last advance
    /// (GitHub #309).
    fn kv_ram_pass(&mut self, events: &mut Vec<SchedEvent>) {
        if self.kv_ram_out.is_none() && self.kv_ram_in.is_none() {
            return;
        }
        for KvRamEvent { request, outcome } in self.compute.kv_ram_advance() {
            if let Some(out) = self.kv_ram_out.filter(|m| m.request == request) {
                self.kv_ram_out = None;
                self.host.end_landing(request);
                let Some(idx) = self.requests.iter().position(|r| r.id == request) else {
                    continue;
                };
                self.requests[idx].moving = false;
                match outcome {
                    KvRamOutcome::Landed { micros } => self.capture_moved_out(idx, out, micros, events),
                    // The victim is where it was, on the device, and decodes
                    // while nothing moves; the request that wanted the room
                    // asks again after that.
                    KvRamOutcome::Failed => self.moves_out_paused_until = Some(self.now() + KV_RAM_MOVE_BACKOFF),
                }
            } else if let Some(ram_in) = self.kv_ram_in.filter(|m| m.request == request) {
                self.kv_ram_in = None;
                self.host.end_restore(request);
                let Some(idx) = self.requests.iter().position(|r| r.id == request) else {
                    continue;
                };
                self.requests[idx].moving = false;
                match outcome {
                    KvRamOutcome::Landed { micros } => self.resume_moved_in(idx, ram_in.lane, micros, events),
                    KvRamOutcome::Failed => {
                        if let Some(lane) = ram_in.lane {
                            self.free_lanes.push(lane);
                        }
                        self.unmaterialize(idx);
                        self.lose_kv_ram_snapshot(idx, events);
                    }
                }
            }
            // Anything else is a move this scheduler already abandoned.
        }
    }

    /// The scheduler's half of a windowed KV-RAM move `idx` is in, when the
    /// request goes (GitHub #309): abandoned at the backend once its copy in
    /// flight has landed, the ledgers as they were before the move. The
    /// caller releases the request's charges, its sequence and its snapshot
    /// as for any other.
    fn abandon_kv_ram_move(&mut self, idx: usize) {
        let request = self.requests[idx].id;
        if self.kv_ram_out.is_some_and(|m| m.request == request) {
            self.compute.kv_ram_abandon(request);
            self.host.end_landing(request);
            self.kv_ram_out = None;
            self.requests[idx].moving = false;
        }
        if let Some(ram_in) = self.kv_ram_in.filter(|m| m.request == request) {
            self.compute.kv_ram_abandon(request);
            self.host.end_restore(request);
            if let Some(lane) = ram_in.lane {
                self.free_lanes.push(lane);
            }
            self.kv_ram_in = None;
            self.requests[idx].moving = false;
        }
    }
}

// ── KV-disk, Tier 2 (spec vram-budget/03, ADR 0045) ─────────────────────
//
// The tier is two transfers at most -- one spill, one restore (ADR 0045: one
// request per direction) -- each started by the chain above and advanced a
// window at a time by `disk_pass`, which settles what ended at the top of the
// next advance. Everything in between is a request marked `moving`: in no
// batch, no round, nobody's victim, its charges where they were.

impl ConcreteScheduler {
    /// `m`, if a request can claim it now: a KV-RAM blob on its way to the
    /// disk is out of reach until its file commits (spec vram-budget/03).
    fn claimable(&self, m: Option<crate::checkpoint::CheckpointMatch>) -> Option<crate::checkpoint::CheckpointMatch> {
        m.filter(|m| match m.source {
            ReuseSource::Device => true,
            ReuseSource::KvRam => self.host.retained(RetainedBlob::Checkpoint(m.id)).is_some(),
            ReuseSource::Disk => self
                .disk
                .as_ref()
                .is_some_and(|disk| disk.held().retained(RetainedBlob::Checkpoint(m.id)).is_some()),
        })
    }

    /// Whether the tier takes no new write right now, after one failed.
    fn disk_writes_paused(&self) -> bool {
        self.disk_writes_paused_until.is_some_and(|until| self.now() < until)
    }

    /// The volume turned a write away: its margin, or a store refusing.
    /// Counted and logged once per entry into the refusing state, not once
    /// per attempt -- a request waiting for room asks on every advance.
    fn refuse_disk_write(&mut self, bytes: u64, events: &mut Vec<SchedEvent>) {
        if self.disk_refusing {
            return;
        }
        self.disk_refusing = true;
        events.push(SchedEvent::DiskFailure { op: DiskOp::Write });
        // hotpath-lint-allow: once per entry into the refusing state, never per step (spec vram-budget/03 AC 14).
        tracing::warn!(
            name: "ignis.kv_disk.write_refused",
            bytes,
            "KV-disk refused a write: the volume would cross its margin, or the store is refusing"
        );
    }

    /// Room on the disk for a live blob of `bytes`: retained files given up
    /// for it, the volume asked. `false` (nothing given up) when the ledger
    /// cannot make the room out of retained files, or the volume refuses.
    /// A live write reads none of the counted room (GitHub #920,
    /// [`Self::hold_counted_room`]).
    fn make_disk_room_for_live(&mut self, bytes: u64, events: &mut Vec<SchedEvent>) -> bool {
        let now = self.now();
        let Some(victims) = self
            .disk
            .as_ref()
            .and_then(|disk| disk.plan_live_room(disk_file_bytes(bytes), now))
        else {
            return false;
        };
        if !self.compute.disk_fits(bytes, self.disk_freed_by(&victims)) {
            self.refuse_disk_write(bytes, events);
            return false;
        }
        for blob in victims {
            self.forget_disk_blob(blob, events);
        }
        true
    }

    /// The file bytes the volume gets back when `victims` are deleted for a
    /// write (ADR 0045, ADR 0029): what the ledger holds of them now. A file a
    /// request still holds a claim on is not deleted by [`Self::forget_disk_blob`],
    /// and one not in the ledger is no file to delete: neither counts.
    fn disk_freed_by(&self, victims: &[RetainedBlob]) -> u64 {
        let Some(disk) = self.disk.as_ref() else {
            return 0;
        };
        victims
            .iter()
            .filter_map(|&blob| disk.held().retained(blob))
            .filter(|entry| entry.claimants() == 0)
            .map(|entry| entry.bytes)
            .sum()
    }

    /// Start a spill and record it: the ledger charges its file from now.
    fn start_spill(
        &mut self,
        blob: DiskBlob,
        from: DiskSource,
        meta: DiskBlobMeta,
        spill: Spill,
    ) -> bool {
        let Ok(blob_bytes) = self.compute.disk_spill(blob, from, meta) else {
            return false;
        };
        if let Some(disk) = self.disk.as_mut() {
            disk.begin_landing(blob, disk_file_bytes(blob_bytes));
        }
        self.disk_refusing = false;
        self.spilling = Some((blob, spill));
        true
    }

    /// Send device victim `v_idx` straight to the disk: KV-RAM cannot take
    /// it (no arena, a blob larger than it, nothing in it that can move).
    /// The victim keeps its pages, slot and lane until the file commits.
    fn spill_to_disk(
        &mut self,
        v_idx: usize,
        resume_phase: ResumePhase,
        lane: Option<LaneId>,
        restore_pages: u32,
        bytes: u64,
        events: &mut Vec<SchedEvent>,
    ) -> Moved {
        if self.disk.is_none() || self.disk_writes_paused() {
            return Moved::Nothing;
        }
        if self.spilling.is_some_and(|(_, spill)| spill.makes_live_room()) {
            return Moved::Started;
        }
        // GitHub #765: a write for retained state gives way to this one, once
        // the disk is known to take this one then, its ledger and its volume
        // beside every file being written now; otherwise nothing moves, the
        // write carries on, and a volume that turns this one away says so.
        if self.write_for_retained_state().is_some() {
            match self.disk_takes_live(bytes, 0) {
                CanMove::Yes => {
                    self.give_way_to_live_move();
                }
                CanMove::VolumeRefuses(_) => {
                    self.refuse_disk_write(bytes, events);
                    return Moved::Nothing;
                }
                CanMove::No => return Moved::Nothing,
            }
        }
        if !self.make_disk_room_for_live(bytes, events) {
            return Moved::Nothing;
        }
        let (request, tokens) = {
            let v = &self.requests[v_idx];
            (v.id, v.gdn.position() as u32)
        };
        let meta = DiskBlobMeta {
            key: MatchKey::empty(),
            tokens,
        };
        let spill = Spill::Device {
            request,
            resume_phase,
            lane,
            restore_pages,
        };
        if !self.start_spill(DiskBlob::Live(request), DiskSource::Device, meta, spill) {
            return Moved::Nothing;
        }
        self.requests[v_idx].moving = true;
        Moved::Started
    }

    /// Move KV-RAM's live snapshot of `request` to the disk, to make room in
    /// KV-RAM for a device victim. Never discarded: when the disk cannot take
    /// it, it stays.
    fn demote_live(&mut self, request: RequestId, events: &mut Vec<SchedEvent>) -> Demotion {
        if self.disk_writes_paused() {
            return Demotion::Refused;
        }
        if self.spilling.is_some() {
            return Demotion::Busy;
        }
        let Some((bytes, tokens)) = self.host.entry(request).map(|e| (e.bytes, e.gdn.position() as u32)) else {
            return Demotion::Refused;
        };
        if !self.make_disk_room_for_live(bytes, events) {
            return Demotion::Refused;
        }
        let meta = DiskBlobMeta {
            key: MatchKey::empty(),
            tokens,
        };
        if !self.start_spill(DiskBlob::Live(request), DiskSource::KvRam, meta, Spill::KvRam { request }) {
            return Demotion::Refused;
        }
        self.host.begin_move_live(request);
        if let Some(idx) = self.requests.iter().position(|r| r.id == request) {
            self.requests[idx].moving = true;
        }
        Demotion::Started
    }

    /// Move KV-RAM's retained `blob` to the disk, when it outranks the
    /// disk's lowest file: `Refused` otherwise, and the caller discards it as
    /// it always did. A prefix is not moved: nothing would bring it back
    /// (spec vram-budget/03 builds the return of checkpoints). Without
    /// `deletes`, also `Refused` when the disk would delete a file for it (a
    /// write ahead, GitHub #828).
    ///
    /// GitHub #920 (ADR 0045): a write for other retained state
    /// ([`RoomFor::Retained`]) reads the counted room as taken, in the ledger
    /// and on the volume, and is `Refused` where it would take it: the caller
    /// gives the blob up, or keeps it for a write ahead. Only the counted
    /// room turning it away is no refusal of the volume's, and is not told.
    /// One making a live move's room in KV-RAM ([`RoomFor::Live`]) is that
    /// move's, and reads none of it.
    fn demote_retained(
        &mut self,
        blob: RetainedBlob,
        room_for: RoomFor,
        deletes: bool,
        events: &mut Vec<SchedEvent>,
    ) -> Demotion {
        if self.disk.is_none()
            || self.checkpoints.tiers().rank(ReuseSource::Disk).is_none()
            || self.disk_writes_paused()
        {
            return Demotion::Refused;
        }
        if self.spilling.is_some() {
            return Demotion::Busy;
        }
        let RetainedBlob::Checkpoint(id) = blob else {
            return Demotion::Refused;
        };
        let Some(entry) = self.host.retained(blob).cloned() else {
            return Demotion::Refused;
        };
        let Some((key, tokens)) = self
            .checkpoints
            .entries()
            .iter()
            .find(|e| e.id == id)
            .map(|e| (e.key, e.tokens))
        else {
            return Demotion::Refused;
        };
        let counted = match room_for {
            RoomFor::Retained => self.counted_room_beside(None).disk,
            RoomFor::Live => 0,
        };
        let now = self.now();
        let file = disk_file_bytes(entry.bytes).saturating_add(counted);
        let Some(victims) = self.disk.as_ref().and_then(|disk| {
            disk.plan_retained_room(file, entry.owner, entry.used_at, now)
        }) else {
            return Demotion::Refused;
        };
        if !(deletes || victims.is_empty()) {
            return Demotion::Refused;
        }
        let freed = self.disk_freed_by(&victims);
        if !self.disk_fits_beside(entry.bytes, counted, freed) {
            if counted == 0 || !self.compute.disk_fits(entry.bytes, freed) {
                self.refuse_disk_write(entry.bytes, events);
            }
            return Demotion::Refused;
        }
        for victim in victims {
            self.forget_disk_blob(victim, events);
        }
        let meta = DiskBlobMeta { key, tokens };
        let spill = Spill::Retained { blob, room_for, bytes: entry.bytes };
        if !self.start_spill(DiskBlob::Checkpoint(entry.publisher), DiskSource::KvRam, meta, spill) {
            return Demotion::Refused;
        }
        self.host.begin_move_retained(blob);
        Demotion::Started
    }

    /// A retained blob KV-RAM is writing to the disk to make room for other
    /// retained state gives way to a live move that needs the disk (GitHub
    /// #765, ADR 0045), or to the departure that makes a move into KV-RAM its
    /// room (GitHub #766, #922): the write is withdrawn, its windows not yet
    /// written dropped, and the disk's ledger takes its charge back now. The blob
    /// stays in KV-RAM (GitHub #828): nothing needed its room yet. It ranks
    /// again once the backend reports its span back ([`Self::disk_event`]).
    /// Returns whether a write gave way.
    fn give_way_to_live_move(&mut self) -> bool {
        let Some((disk_blob, Spill::Retained { blob, room_for: RoomFor::Retained, .. })) = self.spilling else {
            return false;
        };
        self.spilling = None;
        self.compute.disk_withdraw(disk_blob);
        if let Some(disk) = self.disk.as_mut() {
            disk.end_landing(disk_blob);
        }
        self.withdrawn.push((disk_blob, blob));
        true
    }

    /// Delete the retained disk file `blob` to make room, and what names it.
    fn forget_disk_blob(&mut self, blob: RetainedBlob, events: &mut Vec<SchedEvent>) {
        let Some(entry) = self.disk.as_mut().and_then(|disk| disk.held_mut().discard_retained(blob)) else {
            return;
        };
        self.forget_disk_entry(entry, events);
    }

    /// A retained disk entry already out of the ledger: drop what names it,
    /// delete its file, report the discard.
    fn forget_disk_entry(&mut self, entry: RetainedKvRamEntry, events: &mut Vec<SchedEvent>) {
        let kind = entry.blob.kind();
        match entry.blob {
            RetainedBlob::Checkpoint(id) => {
                self.checkpoints.discard(id);
                self.compute.disk_discard(DiskBlob::Checkpoint(entry.publisher));
            }
            RetainedBlob::Prefix(id) => {
                if let Some(spilled) = self.prefix.forget_spilled(id) {
                    self.compute
                        .disk_discard(DiskBlob::Prefix(spilled.publisher, spilled.length_tokens));
                }
            }
        }
        events.push(SchedEvent::RetainedState {
            operation: RetainedStateOperation::Discard,
            source: ReuseSource::Disk,
            kind,
        });
    }

    /// Let go of `idx`'s claim on a disk checkpoint, if it holds one;
    /// `restored` says whether the restore landed, which promotes the file.
    fn release_disk_claim(&mut self, idx: usize, restored: bool) {
        let Some(checkpoint) = self.requests[idx].disk_claim.take() else {
            return;
        };
        let restored_at = restored.then(|| self.now());
        let freed = self.disk.as_mut().and_then(|disk| {
            disk.held_mut()
                .release_retained_claim(RetainedBlob::Checkpoint(checkpoint), restored_at)
        });
        if let Some(blob) = freed {
            self.compute.disk_discard(DiskBlob::Checkpoint(blob.publisher));
        }
    }

    /// Bring `request`'s live blob back from the disk, when the room is there
    /// beside what is held `above` it (spec vram-budget/03 AC 19: a live blob
    /// has no floor). It is charged now -- pages, resident slot, its lane --
    /// and schedulable when it lands. One restore at a time: while another is
    /// in flight it waits. A file that cannot be read loses its request's
    /// state.
    fn restore_from_disk(&mut self, rank: Rank, above: EntryRoom, events: &mut Vec<SchedEvent>) {
        if self.moving_in() {
            return;
        }
        let Some(victim) = self.disk.as_ref().and_then(|disk| disk.held().entry(rank.request_id).cloned()) else {
            return;
        };
        if victim.resume_phase == ResumePhase::Running && self.free_lanes.is_empty() {
            return;
        }
        if !self.make_entry_room(victim.pages, above, rank, events) {
            return;
        }
        let Some(idx) = self.requests.iter().position(|r| r.id == victim.request) else {
            return;
        };
        let context_tokens = sequence_tokens(&self.config, &self.requests[idx].input);
        let into = DiskTarget::Sequence {
            request: victim.request,
            context_tokens,
        };
        if self.compute.disk_restore(DiskBlob::Live(victim.request), into).is_err() {
            self.lose_live_disk_blob(idx, events);
            return;
        }
        let lane = match victim.resume_phase {
            ResumePhase::Running => self.free_lanes.pop(),
            ResumePhase::Prefilling => None,
        };
        self.materialize(idx);
        self.requests[idx].moving = true;
        if let Some(disk) = self.disk.as_mut() {
            disk.held_mut().begin_move_live(victim.request);
        }
        self.restoring = Some((DiskBlob::Live(victim.request), Restore::Live { request: victim.request, lane }));
    }

    /// Bring claimant `idx`'s disk checkpoint back into its own sequence,
    /// charged now (the gate in `advance` made the room).
    fn restore_checkpoint_from_disk(&mut self, idx: usize, events: &mut Vec<SchedEvent>) {
        if self.moving_in() {
            return;
        }
        let (request, publisher, checkpoint) = {
            let r = &self.requests[idx];
            match (r.checkpoint_publisher, r.disk_claim) {
                (Some(publisher), Some(checkpoint)) => (r.id, publisher, checkpoint),
                _ => return,
            }
        };
        let into = DiskTarget::Sequence {
            request,
            context_tokens: sequence_tokens(&self.config, &self.requests[idx].input),
        };
        if self.compute.disk_restore(DiskBlob::Checkpoint(publisher), into).is_err() {
            self.lose_disk_checkpoint(idx, checkpoint, events);
            return;
        }
        self.materialize(idx);
        self.requests[idx].moving = true;
        self.restoring = Some((DiskBlob::Checkpoint(publisher), Restore::Checkpoint { request, checkpoint }));
    }

    /// The scheduler's half of a transfer `idx` is in, when the request goes
    /// (spec vram-budget/03 AC 21): abandoned at the backend, its file
    /// deleted, the ledgers as they were before the transfer. The caller
    /// releases the request's charges as for any other.
    fn abandon_disk_transfer(&mut self, idx: usize) {
        let request = self.requests[idx].id;
        if let Some((blob, spill)) = self.spilling {
            let mine = match spill {
                Spill::Device { request: r, lane, .. } => {
                    // Its lane is still the request's own; the release
                    // gives it back.
                    let _ = lane;
                    r == request
                }
                Spill::KvRam { request: r } => r == request,
                Spill::Retained { .. } => false,
            };
            if mine {
                self.compute.disk_discard(blob);
                if let Some(disk) = self.disk.as_mut() {
                    disk.end_landing(blob);
                }
                self.host.end_move_live(request);
                self.spilling = None;
            }
        }
        if let Some((blob, restore)) = self.restoring {
            match restore {
                Restore::Live { request: r, lane } if r == request => {
                    self.compute.disk_discard(blob);
                    if let Some(disk) = self.disk.as_mut() {
                        disk.held_mut().end_move_live(request);
                    }
                    if let Some(lane) = lane {
                        self.free_lanes.push(lane);
                    }
                    self.restoring = None;
                }
                Restore::Checkpoint { request: r, .. } if r == request => {
                    // The file is a retained one, and stays: the claim lets
                    // go of it below, with the request.
                    self.compute.disk_abandon_restore(request);
                    self.restoring = None;
                }
                _ => {}
            }
        }
        self.requests[idx].moving = false;
    }

    /// A live blob whose file cannot be read back (a torn, corrupt or foreign
    /// file, or a refused read): never restored. Its request re-prefills, with
    /// an ERROR (spec vram-budget/03 AC 15).
    fn lose_live_disk_blob(&mut self, idx: usize, events: &mut Vec<SchedEvent>) {
        let request = self.requests[idx].id;
        if let Some(disk) = self.disk.as_mut() {
            disk.held_mut().end_move_live(request);
            disk.held_mut().discard_request(request);
        }
        self.compute.disk_discard(DiskBlob::Live(request));
        events.push(SchedEvent::DiskFailure { op: DiskOp::Read });
        // hotpath-lint-allow: failure-only path (a disk file that failed its check), reviewed exception (spec vram-budget/03 AC 15).
        tracing::error!(
            name: "ignis.kv_disk.read_refused",
            request_id = request,
            "a live KV-disk blob failed its check and is not restored; the request prefills again"
        );
        self.requeue_request(idx, events);
    }

    /// A disk checkpoint whose file cannot be read back: discarded, and its
    /// claimant starts over -- it looks again on the next advance, and
    /// prefills what nothing else holds (spec vram-budget/03 AC 15).
    fn lose_disk_checkpoint(&mut self, idx: usize, checkpoint: crate::checkpoint::CheckpointId, events: &mut Vec<SchedEvent>) {
        self.release_disk_claim(idx, false);
        if let Some(entry) = self.checkpoints.discard(checkpoint) {
            self.discard_checkpoint(entry, events);
        }
        events.push(SchedEvent::DiskFailure { op: DiskOp::Read });
        // hotpath-lint-allow: failure-only path (a disk file that failed its check), reviewed exception (spec vram-budget/03 AC 15).
        tracing::error!(
            name: "ignis.kv_disk.read_refused",
            request_id = self.requests[idx].id,
            checkpoint,
            "a retained KV-disk checkpoint failed its check and is discarded"
        );
        self.unmaterialize(idx);
        let full_pages = u64::from(sequence_tokens(&self.config, &self.requests[idx].input))
            .div_ceil(self.config.kv_page_tokens as u64) as u32;
        let r = &mut self.requests[idx];
        r.moving = false;
        r.checkpoint_publisher = None;
        r.checkpoint_entry = None;
        r.checkpoint_tokens = 0;
        r.reuse_source = None;
        r.standalone_tokens = 0;
        r.prefill_progress = 0;
        r.gdn = crate::gdn::GdnState::new();
        r.resources.kv_pages = full_pages;
    }

    /// Settle what the disk tier's transfers did since the last advance.
    fn disk_pass(&mut self, events: &mut Vec<SchedEvent>) {
        if self.disk.is_none() {
            return;
        }
        for event in self.compute.disk_advance() {
            self.disk_event(event, events);
        }
    }

    fn disk_event(&mut self, event: DiskEvent, events: &mut Vec<SchedEvent>) {
        if let Some((blob, spill)) = self.spilling
            && blob == event.blob
        {
            self.spilling = None;
            if let Some(disk) = self.disk.as_mut() {
                disk.end_landing(blob);
            }
            match event.outcome {
                DiskOutcome::Spilled { bytes } => self.spilled(spill, bytes, events),
                _ => self.spill_failed(spill, events),
            }
            return;
        }
        if let Some((blob, restore)) = self.restoring
            && blob == event.blob
        {
            self.restoring = None;
            match event.outcome {
                DiskOutcome::Restored { micros } => self.restored(restore, micros, events),
                _ => self.restore_failed(restore, events),
            }
            return;
        }
        // A withdrawn write's blob has its span back: it ranks again. One
        // discarded meanwhile (its lineage superseded it) let go of a span the
        // backend did not hold then, so it goes now.
        if let Some(at) = self.withdrawn.iter().position(|&(blob, _)| blob == event.blob) {
            debug_assert!(
                matches!(event.outcome, DiskOutcome::Failed { .. }),
                "a withdrawn spill is reported as one that failed (`Compute::disk_withdraw`)"
            );
            let (disk_blob, blob) = self.withdrawn.swap_remove(at);
            self.host.end_move_retained(blob);
            if self.host.retained(blob).is_none()
                && let DiskBlob::Checkpoint(publisher) = disk_blob
            {
                self.compute.release_checkpoint(publisher);
            }
        }
        // Anything else is a transfer this scheduler already abandoned.
    }

    /// A spill's file committed: its source gives its bytes up, and the
    /// ledger holds the file.
    fn spilled(&mut self, spill: Spill, bytes: u64, events: &mut Vec<SchedEvent>) {
        let tick = self.tick;
        match spill {
            Spill::Device {
                request,
                resume_phase,
                lane,
                restore_pages,
            } => {
                let Some(idx) = self.requests.iter().position(|r| r.id == request) else {
                    return;
                };
                let entry = {
                    let r = &self.requests[idx];
                    HostEntry {
                        request,
                        resume_phase,
                        lane,
                        owner: r.class,
                        pages: restore_pages,
                        bytes,
                        tokens: r.tokens,
                        prefill_progress: r.prefill_progress,
                        remaining_work: r.remaining_work,
                        gdn: r.gdn.clone(),
                        tier: Tier::Probation,
                        use_tick: tick,
                    }
                };
                if let Some(disk) = self.disk.as_mut() {
                    disk.commit_live(entry)
                        .expect("the spill's room was made when it started, and its charge just lifted");
                }
                self.requests[idx].moving = false;
                self.leave_device(idx, resume_phase, lane, restore_pages);
                events.push(SchedEvent::DiskSpilled {
                    request,
                    from: DiskSource::Device,
                });
            }
            Spill::KvRam { request } => {
                self.host.end_move_live(request);
                let Some(mut entry) = self.host.discard_request(request) else {
                    return;
                };
                entry.bytes = bytes;
                if let Some(disk) = self.disk.as_mut() {
                    disk.commit_live(entry)
                        .expect("the spill's room was made when it started, and its charge just lifted");
                }
                if let Some(idx) = self.requests.iter().position(|r| r.id == request) {
                    self.requests[idx].moving = false;
                }
                events.push(SchedEvent::DiskSpilled {
                    request,
                    from: DiskSource::KvRam,
                });
            }
            Spill::Retained { blob, .. } => {
                self.host.end_move_retained(blob);
                let Some(mut entry) = self.host.discard_retained(blob) else {
                    return;
                };
                entry.bytes = bytes;
                if let RetainedBlob::Checkpoint(id) = blob {
                    let _ = self.checkpoints.move_to_tier(id, ReuseSource::Disk);
                }
                if let Some(disk) = self.disk.as_mut() {
                    disk.commit_retained(entry)
                        .expect("the spill's room was made when it started, and its charge just lifted");
                }
                events.push(SchedEvent::RetainedState {
                    operation: RetainedStateOperation::Spill,
                    source: ReuseSource::Disk,
                    kind: blob.kind(),
                });
            }
        }
    }

    /// A spill failed: nothing was lost, the blob is where it was, and the
    /// tier takes no new write for a moment (spec vram-budget/03 AC 20).
    fn spill_failed(&mut self, spill: Spill, events: &mut Vec<SchedEvent>) {
        match spill {
            Spill::Device { request, .. } => {
                if let Some(idx) = self.requests.iter().position(|r| r.id == request) {
                    self.requests[idx].moving = false;
                }
            }
            Spill::KvRam { request } => {
                self.host.end_move_live(request);
                if let Some(idx) = self.requests.iter().position(|r| r.id == request) {
                    self.requests[idx].moving = false;
                }
            }
            Spill::Retained { blob, .. } => {
                self.host.end_move_retained(blob);
                // Room standing plans again only once what it planned from
                // changes (GitHub #828): what this write leaves is that.
                self.room_settled = self.standing_for.map(|(next, _)| self.room_plan(next));
            }
        }
        self.disk_writes_paused_until = Some(self.now() + KV_DISK_WRITE_BACKOFF);
        events.push(SchedEvent::DiskFailure { op: DiskOp::Write });
        // hotpath-lint-allow: failure-only path (a disk write that failed), reviewed exception (spec vram-budget/03 AC 14).
        tracing::warn!(
            name: "ignis.kv_disk.write_failed",
            "a KV-disk write failed; the blob stays where it was"
        );
    }

    /// A restore landed: the request is schedulable again.
    fn restored(&mut self, restore: Restore, micros: u64, events: &mut Vec<SchedEvent>) {
        match restore {
            Restore::Live { request, lane } => {
                let Some(idx) = self.requests.iter().position(|r| r.id == request) else {
                    return;
                };
                let entry = self.disk.as_mut().and_then(|disk| {
                    disk.held_mut().end_move_live(request);
                    disk.held_mut().restore(request)
                });
                self.requests[idx].moving = false;
                match lane {
                    Some(lane) => {
                        self.requests[idx].restore_lane(lane);
                    }
                    None => {
                        if let Some(entry) = entry {
                            self.requests[idx].prefill_progress = entry.prefill_progress;
                        }
                        self.requests[idx].restore_prefilling();
                    }
                }
                events.push(SchedEvent::Restored {
                    request,
                    lane,
                    restore_micros: micros,
                });
            }
            Restore::Checkpoint { request, .. } => {
                let Some(idx) = self.requests.iter().position(|r| r.id == request) else {
                    return;
                };
                self.release_disk_claim(idx, true);
                let r = &mut self.requests[idx];
                r.moving = false;
                // The sequence stands at the opener already: its first job
                // carries no claim, only its tail.
                r.checkpoint_publisher = None;
                // GitHub #789: reported with the chunk that lands on it, the
                // hit with the reuse (#445), since until then the claim may
                // give its room back to an entry ranked above it.
                r.disk_restore_micros = Some(micros);
            }
        }
    }

    /// A restore failed its check: never restored.
    fn restore_failed(&mut self, restore: Restore, events: &mut Vec<SchedEvent>) {
        match restore {
            Restore::Live { request, lane } => {
                let Some(idx) = self.requests.iter().position(|r| r.id == request) else {
                    return;
                };
                if let Some(lane) = lane {
                    self.free_lanes.push(lane);
                }
                self.unmaterialize(idx);
                self.requests[idx].moving = false;
                self.lose_live_disk_blob(idx, events);
            }
            Restore::Checkpoint { request, checkpoint } => {
                let Some(idx) = self.requests.iter().position(|r| r.id == request) else {
                    return;
                };
                self.lose_disk_checkpoint(idx, checkpoint, events);
            }
        }
    }
}

impl ConcreteScheduler {
    /// The KV pages `input` reserves, or why it can never be admitted: past
    /// the context, or larger than the pool even alone.
    fn reservation(&self, input: &RequestInput) -> Result<u32, SubmitError> {
        // GitHub #166: the leaf reserves at most `max_sequence_tokens` (its
        // `max_context`) for one sequence, whatever the pool holds. A prompt
        // that already fills the limit, or a prompt + `max_tokens` that
        // overruns it, can never be allocated — refused here rather than
        // failing at the leaf on every advance.
        let prompt_tokens = input.tokens.len() as u64;
        let reserved_tokens = prompt_tokens + u64::from(generation_budget(&self.config, input));
        let limit = self.config.max_sequence_tokens;
        if prompt_tokens >= u64::from(limit) || reserved_tokens > u64::from(limit) {
            return Err(SubmitError::ContextExceeded {
                requested: reserved_tokens,
                limit,
            });
        }
        // core-05: compute the request's KV reservation (prompt + the
        // effective token budget, in pages) and reject requests that can
        // never fit — even alone (they would block the queue forever).
        let kv_pages = reserved_tokens.div_ceil(self.config.kv_page_tokens as u64) as u32;
        let resources = AdmissionResources {
            lanes: 1,
            kv_pages,
            backend_pages: 0,
            resident_slots: 1,
        };
        if !admission_resources_fit(&resources, &self.capacity) {
            return Err(SubmitError::Oversized);
        }
        Ok(kv_pages)
    }
}

impl Scheduler for ConcreteScheduler {
    fn keep_for(&mut self, request: RequestId, kept_for: KeptFor) {
        if let Some(r) = self.requests.iter_mut().find(|r| r.id == request) {
            r.kept_for = Some(kept_for);
        }
    }

    fn share_request_ids(&mut self, ids: RequestIds) {
        self.request_ids = ids;
    }

    fn refusal(&self, input: &RequestInput) -> Option<SubmitError> {
        if input.model != self.config.model {
            return Some(SubmitError::UnknownModel(input.model.clone()));
        }
        // A constrained decode's budget is its schedule (see `submit`);
        // `generation_budget` already reads it that way.
        self.reservation(input).err()
    }

    fn submit(
        &mut self,
        mut input: RequestInput,
        class: RequestClass,
    ) -> Result<RequestId, SubmitError> {
        if input.model != self.config.model {
            return Err(SubmitError::UnknownModel(input.model));
        }
        // GitHub #242: a **constrained decode**'s budget is its schedule, and nothing
        // else may cut it short. Dropped here, once, rather than checked at
        // each of the places `max_tokens` is read: the backend enforces it
        // too (`RuntimeCompute::decode_step` finishes a lane whose
        // `generated` has reached it *before* the leaf runs, and cannot tell
        // a run's last round from an ordinary one), so a request that
        // carried one would return a number with fewer digits than the
        // caller asked for — which is not a shorter answer but a wrong one.
        if input.is_constrained() {
            input.params.max_tokens = None;
        }
        // ADR 0045: a request that names no cap runs under the server's
        // default, written where an explicit one would be, so the scheduler's
        // hard cap and the backend's own check read one number. Only when the
        // default applies: with none (0) the request is left exactly as sent.
        if let Some(cap) = default_cap(&self.config, &input) {
            input.params.max_tokens = Some(cap);
        }
        if self.in_flight() >= self.config.max_in_flight {
            return Err(SubmitError::Full);
        }
        let effective_max = generation_budget(&self.config, &input);
        // Spec server/08: a thinking budget always leaves the answer room
        // inside what the request may generate. Clamped once here, where
        // that number is known, so every round — and the finish event that
        // reports the budget — reads the one the request actually runs under.
        input.params.thinking_budget =
            crate::thinking_budget::effective(input.params.thinking_budget, effective_max);
        let resources = AdmissionResources {
            lanes: 1,
            kv_pages: self.reservation(&input)?,
            backend_pages: 0,
            resident_slots: 1,
        };
        let id = self.request_ids.next();
        if self.issued.is_empty() {
            self.issued.start = id;
        }
        self.issued.end = id + 1;
        // P4-10 (GitHub #126): the shareable head of this prompt, decided
        // now rather than after its prefill. A prefix is published at the
        // chunk boundary that lands on it, so the chunk decomposition has to
        // know where that is before it cuts the first chunk.
        // GitHub #238: a decision's shareable head is cut from its *publish
        // reach* — one token less, so the page floor lands a page below a
        // page-multiple prompt rather than on it. Publishing at the prompt's
        // own length would create an entry no decision could ever claim.
        let head = self.prefix.shareable_head_tokens(input.publish_reach());
        // GitHub #186 (ADR 0029): with cross-request reuse on, the
        // head is floored to the **opener's** page rather than the
        // prompt's. That is what puts the generation opener inside
        // the request's own first KV page — the page a later claimant
        // *copies*, since it is still being written — while every
        // page before it is a whole page the claimant *shares*.
        // Without this the two boundaries drift apart whenever the
        // last two or three prompt tokens happen to cross a page, and
        // no checkpoint could be taken on those prompts at all.
        // It never raises the head, so a concurrent sibling loses at
        // most one page of shared prefix.
        //
        // GitHub #188 (ADR 0029): and floored again to the **system
        // block's** page when the frontend reported one of at least a
        // page. That is the retained-prefix boundary, and it is the
        // only head a *burst* can ever share — no subagent's prompt
        // extends its sibling's, so a prefix cut any further in
        // matches nobody but its own conversation. A prompt whose
        // block is under one page, or that has none, keeps #186's
        // opener page and its prompt checkpoint with it.
        //
        // One head is published, not two: the leaf allows one prefix
        // per sequence (`seq_prefix.cu:129`, "already claims a shared
        // prefix"), and a checkpoint demands its whole pages *be* that
        // prefix (`seq_checkpoint.cu:125`). So the extra chunk split
        // the spec asks for is **moved**, not added.
        //
        // The two boundaries share that head when they fall in the
        // same page — a short first turn leaves a retained prefix
        // *and* a checkpoint — and compete for it when they do not,
        // which is every prompt carrying tools.
        //
        // The competition is temporary, and GitHub #187 ends it by
        // **chaining** the publish rather than by weakening the
        // capture. The capture's demand that the whole pages below the
        // opener be a prefix's stays, and must: a checkpoint holds
        // exactly one copied tail page, so with the opener pages above
        // the block the copied page would not be the opener's at all
        // and the pages between would have no holder — which is the
        // defect #186 fixed in `565d634`. (GitHub #306 satisfies it a
        // second way on Flash-Next: the capture lends those pages to a
        // pages-only link itself, `Request::link_at_capture`.) What #187
        // removes instead is
        // `seq_prefix.cu:129`'s `seq->prefix != nullptr`, so a
        // sequence standing on the block publishes a *second* prefix
        // over the head it warmed itself, taking over the reference it
        // held. The intermediate pages get their holder from that
        // chained link, and `below == shared_pages` becomes true
        // rather than relaxed.
        let opener_page = |at: u32| (at / self.config.kv_page_tokens) * self.config.kv_page_tokens;
        let publish_tokens = match input.opener_tokens.filter(|_| self.config.prompt_reuse) {
            Some(opener) => head.min(opener_page(opener)),
            None => head,
        };
        // GitHub #193: a multimodal request publishes at that head too — its
        // prefixes are keyed by their images as well as their token ids, so a
        // sibling sending another picture never matches past it. What it must
        // never do is end *inside* an image: the head walks back to the page
        // holding the item's first placeholder. When that page is below the
        // opener's, its whole pages are no longer the prefix
        // (`Request::checkpoint_point`), and the capture lends them instead
        // (below).
        //
        // GitHub #1032: and a question's, where that moves none of its bits:
        // the prompt route's width before its end, so its last chunk is read
        // as the whole prompt is.
        let cuts = QuestionCuts::of(&input, self.config.kv_page_tokens, self.config.prompt_route_tokens);
        let publish_tokens = input.kept_floor(publish_tokens, self.config.kv_page_tokens, cuts.as_ref());
        let mut request = Request::new(id, class, input, resources, effective_max as u64);
        request.cuts = cuts;
        // GitHub #187 × #188: the two boundaries **compose** rather than
        // exclude each other. #188 floored this to the system block, because
        // the leaf allowed one prefix per sequence and the block is the only
        // head a burst can share — which cost every request its prompt
        // checkpoint, since qwen-code sends tools and the block is therefore
        // never short. A sequence now holds a prefix *chain*, so the request
        // publishes at the block and then chains the opener's page over it
        // (`Request::publish_point` walks both in prompt order). This stays
        // the opener's page floor, and the block joins it there.
        request.publish_tokens = publish_tokens;
        request.submitted_at = Some(self.now());
        // ADR 0029 (GitHub #306): where the opener's
        // page rides the capture, a request that can capture publishes nothing
        // at its floor -- that prefix's image would serve only a prompt parting
        // from this one in the last page before its opener, and the cut it
        // needs costs Flash-Next a whole expert stream. Its capture hands the
        // pages over instead (`Request::checkpoint_point`). A question captures
        // nothing (below), so it keeps the floor as its siblings' head.
        //
        // GitHub #249 (ADR 0029, coordinator decision 2026-10-31): on any
        // load, a request whose image spans its opener's page floor -- the
        // common case whenever a short question follows the picture -- lends
        // those pages at the capture too. No imaged prefix may end at that
        // floor, so without the loan no checkpoint is captured and the repeat
        // and the next turn re-prefill the whole picture. It keeps the head its
        // floor walked back to and gains one cut, at its opener; a request
        // whose floor lies outside every image publishes its imaged prefix
        // there as before, so the 27B's other cuts do not move.
        let can_capture = self.config.prompt_reuse
            && !request.input.is_question()
            && request
                .input
                .opener_tokens
                .is_some_and(|opener| opener > 0 && (opener as usize) < request.input.tokens.len());
        request.link_at_capture = match can_capture {
            false => CaptureLink::None,
            true if self.config.opener_page_rides_capture => CaptureLink::OpenerPageRides,
            true if request.input.image_spans_opener_floor(self.config.kv_page_tokens) => CaptureLink::ImageSpansFloor,
            true => CaptureLink::None,
        };
        if request.link_at_capture == CaptureLink::OpenerPageRides {
            request.publish_tokens = 0;
        }

        // And `--reuse-prompt off` publishes at neither boundary. #188 kept
        // that by gating the block where it floored the publish point; with
        // the flooring gone the gate lives here, on the request's own copy of
        // the structural offsets — the same thing the opener filter above
        // does, so that off really is the engine that existed before.
        if !self.config.prompt_reuse {
            request.input.system_block_tokens = None;
            request.input.reuse_boundaries.clear();
        }
        self.requests.push(request);
        Ok(id)
    }

    fn cancel(&mut self, request: RequestId) -> bool {
        ConcreteScheduler::cancel(self, request)
    }

    fn end_fan_out(&mut self, owner: FanOutId) -> Vec<SchedEvent> {
        ConcreteScheduler::end_fan_out(self, owner)
    }

    fn advance(&mut self) -> Vec<SchedEvent> {
        let mut early = Vec::new();
        let rest = self.advance_with(&mut |events| {
            early.extend(events);
            Vec::new()
        });
        early.extend(rest);
        early
    }

    fn advance_with(&mut self, prefilled: &mut dyn FnMut(Vec<SchedEvent>) -> Vec<RequestId>) -> Vec<SchedEvent> {
        let mut events: Vec<SchedEvent> = Vec::new();
        self.last_error = None;
        // core-06: advance the scheduling tick (the LRU `use_tick` for
        // retained-lane victim selection).
        self.tick += 1;
        // GitHub #920: the counted room lasts the advance it was counted in.
        self.counted_room.clear();

        // GitHub #269: requests the previous advance finished leave here,
        // `input` and all — an image request's patch payload included. Kept
        // until now so a caller can still read what that advance finished.
        self.requests.retain(|r| r.state != RequestState::Done);

        // P3-01 / ADR 0018 — cancel is abort, not suspend: release every
        // request marked by `cancel()` since the last `advance()`, before
        // this tick's phases run. Every compute call is synchronous, so
        // whatever chunk was in flight when `cancel()` was called has
        // already returned by now — there is nothing to interrupt, and no
        // suspend/resume primitive is needed.
        let to_cancel: Vec<usize> = self
            .requests
            .iter()
            .enumerate()
            .filter(|&(_, r)| r.cancelled && r.state != RequestState::Done)
            .map(|(i, _)| i)
            .collect();
        for idx in to_cancel {
            self.release_request(idx);
        }

        // Spec vram-budget/03: KV-disk moves its transfers on (a window per
        // advance, but a write from KV-RAM, GitHub #828) and settles what
        // ended -- before anything below decides what fits. So do the
        // windowed moves through KV-RAM (GitHub #309).
        let pumped = Instant::now();
        self.disk_pass(&mut events);
        self.kv_ram_pass(&mut events);
        self.transfer_pass_micros = pumped.elapsed().as_micros() as u64;

        // Phase 1 — chunked, interleaved prefill (P3-01, ADR 0018): at
        // most one `prefill_step` call this tick. Exactly one request may
        // hold multi-tick (device-resident) prefill progress at a time —
        // find it first; if one exists, it alone is served this tick (the
        // rest queue). Otherwise the batch is built fresh from the
        // `Admitted` queue, same as before chunking existed.
        // GitHub #306: no chunk at all while the decode share holds it.
        // GitHub #489: this tick's width, the solo width while no lane is
        // decode-ready, decided before anything below can move a lane.
        // GitHub #946: under a solo read's rules a request enters, fresh or
        // overtaking, at the prefill chunk, and a call that carries one
        // request's job alone is cut as that read's next span
        // (`SoloRead::span_width`) once the batch is known.
        let solo_width = self.chunk_width();
        let narrow = self.config.serving_chunk_tokens;
        let solo_read = solo_width > narrow && self.config.solo_read.is_some();
        let width = if solo_read { narrow } else { solo_width };
        let held = self.prefill_held();
        // GitHub #771: an overtake under way runs its members' remainders
        // first, back to back, once the decode share's hold is out; its
        // members may be older than the holder, so they are named rather
        // than found as the holder is below.
        let remainder = if held { None } else { self.overtake_remainder(&mut events) };
        let active = if held { None } else { self.prefill_lane_holder() };
        let batch: Vec<usize> = match (remainder, active) {
            (Some(members), _) => members,
            // GitHub #769: at the holder's chunk boundary an overtake may run
            // instead, its call carrying its members alone. GitHub #946: its
            // members, up to the solo width in all, read their first span at
            // the chunk and their remainders back to back as spans of their
            // own reads (`overtake_remainder`).
            (None, Some(idx)) => self.overtake_at(idx, solo_width, &mut events).unwrap_or_else(|| vec![idx]),
            (None, None) => {
                let mut b: Vec<usize> = self
                    .requests
                    .iter()
                    .enumerate()
                    .filter(|&(_, r)| !held && r.state == RequestState::Admitted && !r.moving)
                    .map(|(i, _)| i)
                    .collect();
                b.sort_by_key(|&i| (self.requests[i].class, self.requests[i].id));
                b.truncate(self.config.max_prefill_batch);
                // GitHub #768: the steps any set of waiting requests enters
                // by, here the queue's head.
                self.claim_and_admit(b, width, EntryRules::FRESH_BATCH, &mut events)
            }
        };
        // GitHub #946: a lone job's span is its read's: the prefill chunk
        // or a first-span width first, then as wide as the read's timed
        // spans and the load's allow. A call shared by several jobs each
        // from its prompt's first token (an overtake's members, a fresh
        // batch's) takes a width proven from the first token on hq-e8-2b,
        // each job a first span of its own read (`SoloRead::
        // shared_first_width`); any other shared call, each at the chunk.
        let width = match (self.config.solo_read.as_ref().filter(|_| solo_read), batch.as_slice()) {
            (Some(read), &[i]) => {
                let r = &self.requests[i];
                let left = r.input.tokens.len() as u32 - r.prefill_progress;
                read.span_width(narrow, solo_width, r.prefill_progress, left, &r.span_times, &self.width_times)
            }
            (Some(read), jobs) if jobs.len() > 1 && jobs.iter().all(|&i| self.requests[i].prefill_progress == 0) => {
                let remaining: Vec<u32> = jobs.iter().map(|&i| self.requests[i].input.tokens.len() as u32).collect();
                read.shared_first_width(narrow, solo_width, &remaining, &self.width_times)
            }
            _ => width,
        };
        let solo = width > narrow;
        // P4-10 (GitHub #126) — one publisher per prompt head per batch.
        //
        // Two requests with the same prompt arriving before either has
        // prefilled both see an empty cache, so neither can claim and both
        // would publish. Only one of them could then register — and the
        // loser's prefix would be a device image nothing ever claims,
        // holding its pages for as long as its sequence lives. So the first
        // candidate in the batch takes the head; the rest prefill it
        // themselves this tick (there is nothing warm to claim yet) and a
        // later sibling claims the one entry that did register.
        //
        // GitHub #193: "the same head" is the same *content* — token ids and
        // the images inside them. Two siblings sending same-size pictures
        // have identical ids, and each is the only publisher of its own head.
        // The key is walked only for a request whose point collides with an
        // earlier one's, which is rare, rather than for every request on
        // every tick its point is nonzero.
        // GitHub #771: an overtaker publishes and captures as any request
        // does, its cuts splitting its prefill into calls back to back.
        let overtaking = self.overtakes.running().is_some();
        let mut publish_points: Vec<u32> = {
            let mut points: Vec<u32> = Vec::with_capacity(batch.len());
            for (n, &i) in batch.iter().enumerate() {
                let at = self.requests[i].publish_point(self.config.kv_page_tokens);
                let taken = at > 0 && self.taken_earlier(&batch, &points, n, at);
                points.push(if taken { 0 } else { at });
            }
            points
        };
        // GitHub #186 — where each request's prefill is cut for its own
        // prompt checkpoint, and 0 for one that takes none.
        //
        // A capture is a **bet**: it is never taken over state something
        // identical is already retained at, and it is offered only when a
        // retained slot can hold it (below). Declining costs the request
        // nothing at all — the cut simply is not made, and the chunk runs its
        // full width.
        let mut capture_points: Vec<u32> = {
            batch
                .iter()
                .enumerate()
                .map(|(n, &i)| {
                    // `--reuse-prompt off` captures nothing, whatever slots the
                    // load gives live siblings (GitHub #215).
                    if !self.config.prompt_reuse {
                        return 0;
                    }
                    let r = &self.requests[i];
                    // GitHub #238: a decision captures no prompt checkpoint,
                    // nor does a constrained decode (GitHub #1032): a question
                    // of either kind is cut nowhere its answer would change.
                    //
                    // A checkpoint is retained *after* the capturing request
                    // is gone, so it is a bet on a later request that
                    // extends this prompt. Nothing extends a decision: it is
                    // the whole request, answered at its own last position,
                    // and the only thing that could claim its opener is
                    // another copy of itself. The conservative call is to
                    // spend no retained slot on that bet.
                    //
                    // **This may be leaving reuse on the table**, and it is
                    // stated here rather than left to arithmetic because the
                    // arithmetic is not what refuses it. An earlier version
                    // of this comment claimed a decision's prompt ends at
                    // its generation opener, so a capture there would cover
                    // everything and be claimable by nobody. That is false
                    // for the 27B's template, which appends a closed think
                    // block after the opener
                    // (`crates/server/tests/server_cpu/decide_prompt_tail.rs`): the
                    // opener sits four tokens inside the prompt, well within
                    // `reuse_reach`, so an exact repeat *could* claim it and
                    // prefill only the tail. GitHub #240 owns measuring
                    // whether that is worth a retained slot; until it does,
                    // this refuses rather than guesses. GitHub #1032 is a
                    // second reason: that tail, a chunk under the prompt
                    // route's width, is read in other bits than the prompt
                    // whole.
                    if r.input.is_question() {
                        return 0;
                    }
                    let at = match r.checkpoint_point(self.config.kv_page_tokens) {
                        // A **page-aligned** opener falls exactly on the
                        // publish point, and this is the chunk that creates
                        // the prefix — so `checkpoint_point` cannot see one
                        // yet and would refuse a capture that is in fact
                        // perfectly placed. One prompt in sixty-four lands
                        // here; the capture rides the publish chunk instead,
                        // and the backend publishes then captures in the one
                        // call.
                        0 => {
                            let publish_at = publish_points[n];
                            // GitHub #187: a *claimant* publishing a chained
                            // head lands here too, so this no longer asks the
                            // request to hold no prefix. `publish_at` already
                            // answers that question — `Request::publish_point`
                            // returns 0 for a request not publishing at all.
                            let rides_the_publish = publish_at > 0
                                && r.input.opener_tokens == Some(publish_at)
                                && !r.checkpoint_captured;
                            if rides_the_publish { publish_at } else { 0 }
                        }
                        at => at,
                    };
                    if at == 0 {
                        return 0;
                    }
                    // GitHub #189: what makes two capture points the same is
                    // their content, so the duplicate check is over the key —
                    // and the key is what the entry will carry anyway.
                    //
                    // GitHub #197: asked only on the chunk that lands on `at`.
                    // The `take` tested is the **pre-cut** one: the cut below
                    // is computed *from* this answer, so testing the cut
                    // width would make the guard true by construction.
                    capture_unless_held(r.prefill_progress, chunk_take(r, width), at, || {
                        let media = media_keys(&r.input);
                        let head = PromptContent::new(&r.input.tokens, &media).key_at(at);
                        self.checkpoints.holds(head)
                    })
                })
                .collect()
        };
        // GitHub #306 — one capture per content per batch. Where the opener's
        // page rides the capture there is no publish at the floor for P4-10's
        // one-publisher rule (above) to keep a second identical prompt from
        // capturing too, so the same rule is applied to the captures: the
        // first takes it, the rest prefill uncut.
        for n in 0..batch.len() {
            let at = capture_points[n];
            if at > 0
                && self.requests[batch[n]].link_at_capture.lends()
                && self.taken_earlier(&batch, &capture_points, n, at)
            {
                capture_points[n] = 0;
            }
        }
        // GitHub #215 (ADR 0030) — a publish or a capture that lands on this
        // chunk takes a retained slot before the backend is asked for it, so
        // serving never allocates device memory for retained state. When no
        // slot is free, retained state gives one up; when nothing can, the
        // point is dropped: the request runs, its chunk is not cut there, and
        // it leaves no reuse behind. A capture's tail page is a KV page of the
        // pool, so the pool has to have one spare too.
        //
        // Only the landing chunk asks. A point further along costs nothing
        // until the chunk that reaches it, so an earlier tick never holds a
        // slot for it.
        let mut places: Vec<(Option<RetainedAt>, Option<RetainedAt>)> = vec![(None, None); batch.len()];
        let mut tail_pages_asked = 0;
        for (n, &i) in batch.iter().enumerate() {
            let (request, start, take) = {
                let r = &self.requests[i];
                (r.id, r.prefill_progress, chunk_take(r, width))
            };
            let publish_at = publish_points[n];
            if lands_on(start, take, publish_at) {
                let holder = RetainedHolder::Prefix {
                    publisher: request,
                    tokens: publish_at,
                };
                match self.take_retained_slot(holder, i, &mut events) {
                    Some(slot) => places[n].0 = Some(RetainedAt { tokens: publish_at, slot }),
                    None => {
                        publish_points[n] = 0;
                        // A capture riding this publish stands on the prefix
                        // it would have made.
                        if capture_points[n] == publish_at {
                            capture_points[n] = 0;
                        }
                        self.skip_retained(request, RetainedSkip::PublishNoSlot, &mut events);
                    }
                }
            }
            let capture_at = capture_points[n];
            if lands_on(start, cut_at(start, take, publish_points[n]), capture_at) {
                let tail = self.tail_pages_at(capture_at);
                let skip = if self.kv_used_pages + tail_pages_asked + tail > self.capacity.kv_pages {
                    Some(RetainedSkip::CaptureNoPage)
                } else {
                    match self.take_retained_slot(RetainedHolder::Checkpoint { publisher: request }, i, &mut events) {
                        Some(slot) => {
                            places[n].1 = Some(RetainedAt { tokens: capture_at, slot });
                            tail_pages_asked += tail;
                            None
                        }
                        None => Some(RetainedSkip::CaptureNoSlot),
                    }
                };
                if let Some(skip) = skip {
                    capture_points[n] = 0;
                    self.skip_retained(request, skip, &mut events);
                }
            }
        }
        // Each job carries at most `width` tokens starting
        // at the request's own prefill progress (0 for a fresh request
        // with no shared prefix, `shared_prefix_tokens` for a claimant,
        // or wherever an earlier chunk left off for a continuing request).
        let jobs: Vec<PrefillJob> = batch
            .iter()
            .enumerate()
            .map(|(n, &i)| {
                let r = &self.requests[i];
                let start = r.prefill_progress;
                let remaining = r.input.tokens.len() as u32 - start;
                // P4-10 (GitHub #126): a request that will publish a prefix
                // is cut at its publish point, even mid-prompt. The leaf
                // hands a claimant the mutable state at the prefix's *end*,
                // and a chunk that overshot it would have moved that state
                // on — so the point is a scheduling decision, not a detail of
                // the publish call.
                //
                // GitHub #186: and cut again at the generation opener, for
                // the same reason — the state a claimant of the checkpoint
                // receives is the state *there*. The opener is at most a page
                // past the publish point, so this second cut costs one short
                // chunk (typically a few dozen tokens) and only on the tick
                // that actually takes the checkpoint.
                let take = cut_at(
                    start,
                    cut_at(start, chunk_take(r, width), publish_points[n]),
                    capture_points[n],
                );
                let (publish_prefix, capture_checkpoint) = places[n];
                debug_assert!(
                    publish_prefix.is_none_or(|p| start + take == p.tokens)
                        && capture_checkpoint.is_none_or(|c| start + take == c.tokens),
                    "a retained slot is taken only for the chunk that lands on its point"
                );
                let tokens = r.input.tokens[start as usize..(start + take) as usize].to_vec();
                // A stochastic prefill samples and updates the sequence's
                // penalty-count row. Only the final chunk's successor is
                // ever emitted; intermediate successors are discarded by
                // the next prompt chunk and therefore must stay greedy (the
                // greedy leaf branch has no sampling-state side effect).
                // GitHub #519, #520: most intermediate jobs draw nothing at
                // all now (`next_prompt_token` below); the ones that still do
                // -- a job whose image a prefix or a checkpoint retains --
                // draw greedily as before.
                // GitHub #1001: the last chunk draws a constrained decode's
                // first step, and measures its "no value" beside it.
                let params = if take == remaining {
                    DecodeParams { measured: r.input.prefill_measured(), ..r.input.params }
                } else {
                    DecodeParams {
                        max_tokens: r.input.params.max_tokens,
                        ..DecodeParams::default()
                    }
                };
                PrefillJob {
                    request: r.id,
                    tokens,
                    context_tokens: sequence_tokens(&self.config, &r.input),
                    start_position: start,
                    params,
                    // Carried on the request's *first* job only — the one
                    // that starts where the prefix ends. That is the job the
                    // backend builds the sequence on, against the leaf's
                    // prefix; every later chunk finds it already built.
                    shared_prefix: r.prefix_publisher.filter(|_| start == r.shared_prefix_tokens).map(
                        |publisher| SharedPrefixClaim {
                            publisher,
                            tokens: r.shared_prefix_tokens,
                        },
                    ),
                    // Exactly "the chunk that lands on the publish point, for a
                    // request that has one and a slot to put it in".
                    publish_prefix,
                    // GitHub #186. Carried on the request's *first* job, the
                    // one that starts where the checkpoint ends — the job the
                    // backend builds the sequence on.
                    checkpoint: r
                        .checkpoint_publisher
                        .filter(|_| start == r.checkpoint_tokens)
                        .map(|publisher| CheckpointClaim {
                            publisher,
                            tokens: r.checkpoint_tokens,
                            source: r.reuse_source.unwrap_or(ReuseSource::Device),
                        }),
                    // Exactly "the chunk that lands on the opener, for a
                    // request that takes a checkpoint".
                    capture_checkpoint,
                    multimodal: r.input.multimodal.clone(),
                    // GitHub #237's seam, asked for by GitHub #238's request
                    // kind. Only on the chunk that ends at the prompt's last
                    // position: that is the position whose next-token
                    // distribution holds the decision, and the chunk is
                    // never empty because `reuse_reach` left it a token.
                    readout: r
                        .input
                        .decision
                        .as_ref()
                        .and_then(DecisionRead::answers)
                        .cloned()
                        .filter(|_| start + take >= r.input.tokens.len() as u32),
                    // GitHub #242: and the run's first step, on the same
                    // chunk and for a related reason — this prefill draws the
                    // request's first token (#518), so step 0's set
                    // belongs here and nowhere else. `reuse_reach` is what
                    // guarantees the chunk is not empty. A forced literal
                    // that starts at the generation (GitHub #286) puts its
                    // first token here for the same reason.
                    permitted: r
                        .input
                        .prefill_permitted()
                        .filter(|_| start + take >= r.input.tokens.len() as u32),
                    // GitHub #260: the attention readout, on the same chunk
                    // and for the same reason as the readout — its query is
                    // the prompt's last position. `prefill_tail` is what
                    // keeps that chunk wide enough for the leaf to read.
                    attention: r
                        .input
                        .attention()
                        .filter(|_| start + take >= r.input.tokens.len() as u32)
                        .cloned(),
                    // GitHub #315: the prompt's last chunk draws the
                    // request's first token (#518), and the block is open there.
                    reasoning_close: reasoning_close(&self.config, r)
                        .filter(|_| start + take >= r.input.tokens.len() as u32),
                    // GitHub #506: the earliest image a drafter window reads
                    // past this job, from the points the request itself may
                    // cut at -- a decision, or `--reuse-prompt off`, captures
                    // no checkpoint (the capture points above).
                    drafter_floor: drafter_floor(
                        r.drafter_read_points(
                            self.config.kv_page_tokens,
                            self.config.prompt_reuse && !r.input.is_question(),
                        ),
                        start + take,
                    ),
                    // GitHub #519: the prompt's token after this span; none on
                    // the job that ends the prompt, the one whose draw is kept.
                    // It is also the job whose outcome carries the token the
                    // request emits first (#518).
                    next_prompt_token: r.input.tokens.get((start + take) as usize).copied(),
                    // GitHub #287: the draw `hold_first_token` checks, on the
                    // job that draws it: its scores are kept for a repair,
                    // where it can miss (#611).
                    checked: r.grammar.as_ref().is_some_and(|state| state.holds())
                        && r.input.checks_prefill_draw()
                        && start + take >= r.input.tokens.len() as u32,
                }
            })
            .collect();
        // #518: each request whose prompt's last job landed, and what that
        // job emits.
        let mut first_tokens: Vec<(usize, DecodeOutcome)> = Vec::new();
        if !jobs.is_empty() {
            let began = self.now();
            for &i in &batch {
                self.prefill_call_starts(i, began, overtaking, &mut events);
            }
            // GitHub #951: a lone job's next span, which the backend may
            // ready while the card runs this one.
            let next_spans: Vec<u32> = match (batch.as_slice(), jobs.as_slice()) {
                (&[i], [job]) if solo_width > narrow => vec![self.next_span(i, job, solo_width)],
                _ => Vec::new(),
            };
            let result = self.compute.prefill_step_next(&jobs, &next_spans);
            let took = self.now().saturating_duration_since(began);
            // GitHub #769: an overtaking call takes the holder's turn, and the
            // decode share holds the holder's next chunk after it as after one
            // of the holder's own: the decoding lanes keep their share of the
            // model's time, overtakes included. Its members' last chunks are
            // no prompt's last: the holder's prompt goes on.
            let last_chunk = !overtaking
                && batch.iter().zip(&jobs).all(|(&i, job)| {
                    job.start_position as usize + job.tokens.len() >= self.requests[i].input.tokens.len()
                });
            self.hold_prefill(began, last_chunk, solo);
            // Counted to the overtake share whether it landed or not.
            self.overtake_spent(took);
            match result {
                Ok(outcomes) => {
                    // GitHub #969: whether a wide call, a shared one among
                    // them, passed the bound for its tokens' own work.
                    let aside = outcomes.iter().map(|o| o.encode_micros + o.restore_micros).sum();
                    let widest = jobs.iter().map(|job| job.tokens.len() as u32).max().unwrap_or(0);
                    self.width_times.record_call(narrow, widest, jobs.len() > 1, took.saturating_sub(Duration::from_micros(aside)));
                    // One outcome per job, in order (GitHub #192). A backend
                    // that returns fewer would have its chunks misattributed
                    // by the zip below rather than caught.
                    debug_assert_eq!(outcomes.len(), jobs.len(), "one prefill outcome per job");
                    for ((&i, job), outcome) in batch.iter().zip(&jobs).zip(
                        outcomes.iter().cloned().chain(std::iter::repeat(PrefillOutcome::default())),
                    ) {
                        // GitHub #81 / ADR 0012: the prefill span — one per
                        // request per `prefill_step` call (the chunked-
                        // prefill call boundary), opened here rather than
                        // around the call above, since one call may batch
                        // several different requests' jobs together and so
                        // has no single `request_id` of its own.
                        let request_id = self.requests[i].id;
                        let _span = tracing::info_span!(
                            "ignis.prefill",
                            request_id,
                            chunk_tokens = job.tokens.len() as u64,
                            start_position = job.start_position,
                        )
                        .entered();
                        // P4-07, GitHub #125: charges resident_slots +
                        // kv_pages exactly once per materialization — a
                        // no-op if `i` is already resident (every chunk
                        // after its first, or a restored-to-Prefilling
                        // request continuing from its snapshot boundary).
                        self.materialize(i);
                        let r = &mut self.requests[i];
                        r.prefill_failures = 0;
                        r.prefill_first_error = None;
                        if r.state == RequestState::Admitted {
                            r.advance(RequestState::Prefilling);
                        }
                        r.prefill_progress += job.tokens.len() as u32;
                        // GitHub #946: a call that carried this request's job
                        // alone is a span of its read, timed; plain where it
                        // encoded no image and restored nothing.
                        if jobs.len() == 1 {
                            let plain = outcome.encode_micros == 0 && outcome.restore_micros == 0;
                            r.span_times.record(job.tokens.len() as u32, took);
                            self.width_times.record(narrow, job.tokens.len() as u32, job.start_position, took, plain);
                        }
                        // GitHub #238: a decision's answer, off the one
                        // chunk that asked for it. Held on the request
                        // rather than emitted here, because a decision
                        // finishes at the end of this phase and its readout
                        // rides that finish event — there is nothing else
                        // for it to ride.
                        if outcome.readout.is_some() {
                            r.readout = outcome.readout.clone();
                        }
                        if outcome.attention.is_some() {
                            r.attention = outcome.attention.clone();
                        }
                        // GitHub #315: the request's first token (#518)
                        // is a redirected `</think>`.
                        if outcome.reasoning_redirected {
                            r.reasoning_redirected_at = Some(r.tokens);
                        }
                        // P3-01 / ADR 0018: every completed chunk boundary
                        // is a GDN resumable boundary, whether or not it
                        // is this request's last chunk.
                        let new_position = r.prefill_progress as usize;
                        r.checkpoint(new_position);
                        // P3-06: the request log's per-phase fields (prefill
                        // chunks consumed, prefilled tokens) are counted
                        // from this event, not read back off `Request` —
                        // the request struct itself carries no history, only
                        // its current cumulative progress.
                        events.push(SchedEvent::PrefillChunk {
                            request: request_id,
                            chunk_tokens: job.tokens.len() as u32,
                            prefilled_tokens: r.prefill_progress,
                            encode_micros: outcome.encode_micros,
                            solo,
                        });
                        // core-07 — registration, driven by the job that
                        // actually published (P4-10, GitHub #126). The leaf
                        // publishes at the chunk boundary the job named,
                        // because what a claimant clones is the mutable
                        // state at the prefix's *end*; registering at the
                        // end of the prompt instead would cache pages whose
                        // state the registrant had already run past.
                        //
                        // Reading `job.publish_prefix` rather than
                        // re-deriving the condition is what keeps the two
                        // sides of one act from disagreeing — and it is why
                        // the `None` arm below can be sure a leaf prefix
                        // exists to let go of.
                        //
                        // The entry's pages are *not* separately charged
                        // here (P4-07, GitHub #125 changed this): the
                        // publisher's materialization already charged its
                        // *whole* reservation, entry pages included, before
                        // this ever ran (`Self::materialize`, above). This
                        // is bookkeeping only — the charge split, so the
                        // publisher's later release subtracts just its
                        // residual, and the entry's own release
                        // (`Self::release_prefix_claim`) subtracts the
                        // rest when its last claimant is gone.
                        if let Some(published) = job.publish_prefix.map(|p| p.tokens) {
                            let publisher = self.requests[i].id;
                            // Registered over exactly the head the *leaf*
                            // published, not over the whole prompt. The two
                            // were the same number until GitHub #186 floored
                            // the publish point to the generation opener's
                            // page rather than the prompt's; registering the
                            // prompt's head now would cache an entry claiming
                            // more warm history than the leaf's prefix
                            // actually holds, and a claimant would skip
                            // prefill for tokens nothing warmed.
                            // GitHub #193: with the images inside it, so a
                            // sibling sending another picture never matches.
                            let media = media_keys(&self.requests[i].input);
                            let head = PromptContent::new(&self.requests[i].input.tokens, &media)
                                .head(published);
                            // GitHub #187: a request that resumed from
                            // retained state publishes a **chained** entry —
                            // the pages it warmed past what it claimed, over
                            // the claim it was already holding. Its own
                            // reference on the parent becomes the child's, so
                            // `prefix_entry` moves rather than doubling up.
                            let parent = self.requests[i].prefix_entry;
                            let registered = self.prefix.register(
                                publisher,
                                head,
                                &self.requests[i].gdn,
                                parent,
                            );
                            match registered {
                                Some((entry, pages)) => {
                                    let r = &mut self.requests[i];
                                    r.prefix_entry = Some(entry);
                                    r.prefix_publisher = Some(publisher);
                                    // GitHub #186: from here the publisher's
                                    // own first KV page is the one past the
                                    // whole head, so its generation opener —
                                    // which the publish point was floored to
                                    // — falls inside a page it alone writes.
                                    // That is what makes a checkpoint
                                    // capturable at all
                                    // (`Request::checkpoint_point`), and
                                    // GitHub #187 is exactly this line
                                    // reaching a claimant: `pages` counts the
                                    // chain, `shared_pages` grows past what
                                    // the request resumed from, and the
                                    // capture that was refused becomes legal.
                                    //
                                    // `pages` is the entry's *own* pages,
                                    // which is exactly the charge split this
                                    // publish moves: whatever the request was
                                    // already standing on it had already
                                    // handed over when it claimed it.
                                    r.shared_pages += pages;
                                    r.resources.kv_pages =
                                        r.resources.kv_pages.saturating_sub(pages);
                                    // GitHub #188 (ADR 0029): a prefix
                                    // published at a **reuse boundary** is
                                    // **retained** — it does not drop when its
                                    // last live claimant goes, so the next
                                    // subagent of the burst claims it although
                                    // its sibling finished. Asked of the
                                    // request rather than re-derived, so the
                                    // head that was published and the head
                                    // that is retained cannot disagree.
                                    //
                                    // GitHub #270: the system block is one
                                    // such boundary among several, and a
                                    // fan-out's head is kept only until its
                                    // fan-out ends. What must never be
                                    // retained is the generation opener's
                                    // page, which is no boundary at all: it is
                                    // the request's own conversation and no
                                    // sibling shares it.
                                    let lifetime = self.requests[i]
                                        .boundary_lifetime(published, self.config.kv_page_tokens);
                                    if let Some(lifetime) = lifetime.filter(|_| self.config.prompt_reuse) {
                                        let retention = Retention {
                                            at: self.tick,
                                            class: self.requests[i].class,
                                            used_at: self.now(),
                                            lifetime,
                                        };
                                        let took = self.prefix.retain_published(entry, retention);
                                        // `retain_published` refuses an entry
                                        // that is gone or already retained,
                                        // and `entry` is neither: `register`
                                        // minted it a line ago, and a fresh
                                        // id carries no retention. Asserted
                                        // rather than dropped, because a
                                        // silent `false` here is a prefix
                                        // that quietly stopped outliving its
                                        // publisher — which no test of a
                                        // *later* request could tell from an
                                        // ordinary miss.
                                        debug_assert!(
                                            took,
                                            "a freshly registered prefix is always retainable"
                                        );
                                    }
                                }
                                // The leaf published and this cache declined
                                // — the head is already registered by
                                // someone else, or the GDN position is not a
                                // reusable boundary. Nothing will ever claim
                                // that prefix, and no entry exists to release
                                // it later, so the backend's handle is
                                // dropped now. Its pages stay out of the pool
                                // only until the publishing sequence itself
                                // is released, which is the same lifetime
                                // they would have had unshared — its retained
                                // slot comes back now.
                                None => self.release_prefix_handle(publisher, published),
                            }
                        }
                        // GitHub #186 — the prompt checkpoint, driven by the
                        // job that actually captured one, for the same reason
                        // the publish above is: reading the job rather than
                        // re-deriving the condition is what keeps the two
                        // sides of one act from disagreeing. `false` here is
                        // a backend that declined the bet; nothing is
                        // recorded, the slot goes back (GitHub #215), and the
                        // request is none the wiser.
                        if let Some(capture) = job.capture_checkpoint {
                            if outcome.checkpoint_captured {
                                // GitHub #306: a loan lasts as long as the
                                // sequence, whatever becomes of the checkpoint.
                                let lent = self.link_pages(i, capture.tokens).max(outcome.checkpoint_lent_pages);
                                self.requests[i].lender = lent > 0;
                                // The pages-only link first, when
                                // the capture handed one over -- it is what the
                                // checkpoint stands on.
                                if self.register_link(i, capture.tokens, outcome.checkpoint_lent_pages) {
                                    self.retain_checkpoint(i, capture.tokens, &mut events);
                                } else {
                                    self.release_checkpoint_handle(request_id);
                                }
                            } else {
                                self.retained.give_back(RetainedHolder::Checkpoint {
                                    publisher: request_id,
                                });
                            }
                        }
                        // The reuse this request's prefill actually landed
                        // (GitHub #186): reported here rather than where the
                        // claim was decided, so a claim whose batch failed is
                        // reported when its retry succeeds and never twice,
                        // and so the restore's measured cost can ride along.
                        // GitHub #445: and a claim given up while its request
                        // waited for room, never landed, is reported never:
                        // its reuse, its tokens and its hit are what the
                        // request resumed from, the prefix it stands on as
                        // much as a checkpoint.
                        if job.shared_prefix.is_some() {
                            if let Some(reuse) = self.requests[i].prefix_reuse.take() {
                                events.push(SchedEvent::PrefixReused {
                                    request: request_id,
                                    tokens: reuse.tokens,
                                    retained: reuse.retained,
                                    source: reuse.source,
                                });
                                // GitHub #325: a retained prefix is a hit in
                                // the tier it was found in; a live sibling's
                                // is not retained state.
                                if reuse.retained {
                                    events.push(SchedEvent::RetainedState {
                                        operation: RetainedStateOperation::Hit,
                                        source: reuse.source,
                                        kind: RetainedKind::Prefix,
                                    });
                                }
                            }
                        }
                        // GitHub #789: so is a checkpoint restored from
                        // KV-disk, whose job carries no claim, its sequence
                        // standing at the opener already, at what its restore
                        // cost.
                        let restored = self.requests[i]
                            .disk_restore_micros
                            .take()
                            .map(|micros| (ReuseSource::Disk, self.requests[i].checkpoint_tokens, micros));
                        let claimed = job.checkpoint.map(|claim| (claim.source, claim.tokens, outcome.restore_micros));
                        if let Some((source, tokens, restore_micros)) = claimed.or(restored) {
                            events.push(SchedEvent::StateReused {
                                request: request_id,
                                source,
                                tokens,
                                restore_micros,
                                // The claim on a prefill job is a prompt
                                // checkpoint's; a shared prefix a request
                                // stands on is reported as `PrefixReused`.
                                kind: RetainedKind::Checkpoint,
                            });
                            for operation in [RetainedStateOperation::Hit, RetainedStateOperation::Restore] {
                                events.push(SchedEvent::RetainedState {
                                    operation,
                                    source,
                                    kind: RetainedKind::Checkpoint,
                                });
                            }
                        }
                        if job.checkpoint.is_some() {
                            self.release_kv_ram_claim(i, true);
                        }
                        if self.requests[i].prefill_progress as usize == self.requests[i].input.tokens.len() {
                            self.keep_for_its_scope(i);
                        }
                        // Each lookup's misses under its own kind (GitHub
                        // #216, #222): the checkpoint pool's, then the prefix
                        // walk's. Taken, so only the first chunk reports them.
                        for (kind, source) in std::mem::take(&mut self.requests[i].pending_misses).iter() {
                            events.push(SchedEvent::RetainedState {
                                operation: RetainedStateOperation::Miss,
                                source,
                                kind,
                            });
                        }
                        // #518: the prompt's last job drew the token the
                        // request emits first. A decision or a warm-up ends
                        // at its prefill and emits none.
                        if job.next_prompt_token.is_none() && !self.requests[i].input.ends_at_prefill() {
                            // GitHub #1001: the share its "no value" held,
                            // for the trace's first draw.
                            self.requests[i].measured = outcome.measured;
                            match outcome.emitted {
                                Some(run) => first_tokens.push((i, run)),
                                // GitHub #587: a draw its grammar must check
                                // that the backend did not report would
                                // leave with the first round unchecked.
                                None if self.requests[i].input.checks_prefill_draw() => {
                                    // GitHub #598: said, as a round's is.
                                    // hotpath-lint-allow: failure-only path (a backend that did not report a draw it was asked for), reviewed exception (GitHub #598).
                                    tracing::error!(
                                        name: "ignis.structured.no_pending_token",
                                        request_id,
                                        "a prefill left a structured answer's draw unreported, so it cannot be checked"
                                    );
                                    first_tokens.push((i, DecodeOutcome::finished(FinishReason::Error)));
                                }
                                None => {}
                            }
                        }
                    }
                    // GitHub #769: the share's account, and the end of an
                    // overtake.
                    self.prefill_call_landed(took, &batch, &mut events);
                }
                Err(e) => {
                    // GitHub #769: a failed overtaking call is a failed prefill
                    // of its members, who wait again; the holder, in no job of
                    // it, is as it was. It ends the overtake, whose event says it
                    // failed (GitHub #770).
                    self.end_overtake(true, &mut events);
                    // A failed chunk leaves progress untouched: the batch
                    // keeps its scheduler state (`Admitted`, or `Prefilling`
                    // with its prior progress), and a request whose job can
                    // rebuild its sequence is retried on the next advance
                    // with the *same* span; the fault is surfaced through
                    // `last_error`.
                    //
                    // P4-07, GitHub #125: `RuntimeCompute::prefill_step`'s
                    // own documented failure behavior releases *every* job's
                    // sequence on any error in the batch, continuing ones
                    // included, not only freshly-allocated ones — so every
                    // request in this batch un-charges its resident-slot +
                    // KV-page reservation here (a no-op for one that was
                    // never materialized, e.g. a fresh candidate whose very
                    // first `allocate_sequence` is what failed). The next
                    // successful chunk re-materializes and re-charges it
                    // (`Self::materialize`, above).
                    for &i in &batch {
                        self.unmaterialize(i);
                        let r = &mut self.requests[i];
                        r.prefill_failures += 1;
                        r.prefill_first_error.get_or_insert_with(|| e.clone());
                    }
                    // GitHub #215: the backend unwound the batch's publishes
                    // and took no capture, so every slot this batch was given
                    // comes back; the retry takes them again.
                    for job in &jobs {
                        if let Some(publish) = job.publish_prefix {
                            self.retained.give_back(RetainedHolder::Prefix {
                                publisher: job.request,
                                tokens: publish.tokens,
                            });
                        }
                        if job.capture_checkpoint.is_some() {
                            self.retained.give_back(RetainedHolder::Checkpoint {
                                publisher: job.request,
                            });
                        }
                    }
                    // GitHub #166: a failure that repeats is not transient.
                    // Retried every advance, it spun the model thread and
                    // logged the leaf's error ~100k times a second. After
                    // `MAX_PREFILL_ATTEMPTS` in a row the request ends with
                    // `FinishReason::Error`. Every request in the failed
                    // batch is charged the attempt: the backend's error does
                    // not say which job failed.
                    //
                    // GitHub #296: and a request whose job cannot build its
                    // sequence again ends at once
                    // ([`PrefillJob::builds_its_sequence`]): every retry
                    // would be refused, and hide the fault that actually
                    // happened behind that refusal.
                    //
                    // GitHub #598: each request ended here leaves one line,
                    // since its client is sent to the server log. It names
                    // the batch, because the failed job may be another's.
                    let failed_batch =
                        batch.iter().map(|&i| self.requests[i].id.to_string()).collect::<Vec<_>>().join(",");
                    for (n, &i) in batch.iter().enumerate() {
                        if !jobs[n].builds_its_sequence()
                            || self.requests[i].prefill_failures >= MAX_PREFILL_ATTEMPTS
                        {
                            let r = &self.requests[i];
                            let first = r.prefill_first_error.as_ref().filter(|first| **first != e);
                            // hotpath-lint-allow: failure-only path (a request whose prefill failed ends here), reviewed exception (GitHub #598).
                            tracing::error!(
                                name: "ignis.request.engine_error",
                                request_id = r.id,
                                stage = "prefill",
                                error = %e,
                                first_error = first.map(tracing::field::display),
                                attempts = r.prefill_failures,
                                start_position = jobs[n].start_position,
                                claim = %claim_named(&jobs[n]),
                                batch = %failed_batch,
                                "the engine ended a request: its prefill failed"
                            );
                            self.mark_done(i, &mut events, FinishReason::Error);
                        }
                    }
                    self.last_error = Some(e);
                    self.report_retained_slots(&mut events);
                    return events;
                }
            }
        }

        // #518 — a prompt's pending token leaves here, at the end of the
        // prefill phase that drew it, through the pipeline a round's run
        // takes: the schedule's terminator, the budget, the EOS. A request it
        // does not end keeps the token as its next round's anchor, which that
        // round commits without emitting it again. The device stands where
        // the prefill left it, so no GDN boundary moves.
        let mut drew_first: Vec<RequestId> = Vec::new();
        for (i, run) in first_tokens {
            // GitHub #587: an answer held to a grammar from its first token
            // has that token checked, and repaired on a miss, before it
            // leaves.
            let run = self.hold_first_token(i, run, &mut events);
            let left = !run.tokens.is_empty();
            self.commit_run(i, &run, false, &mut events);
            if let Some(state) = self.requests[i].grammar.as_mut() {
                state.commit(&run.tokens);
            }
            let r = &mut self.requests[i];
            if left && r.state != RequestState::Done {
                r.anchor_emitted = true;
                r.forced_state.anchor_seen();
                drew_first.push(r.id);
            }
        }

        // GitHub #238, ADR 0034 — a **decision** ends where its prefill
        // ends. It is finished here, between the prefill phase and the lane
        // deal, which is the only place that means what it says: one step
        // later it would be a candidate in `run_admission`'s queue, and
        // being a candidate is the thing it must never be. It never enters
        // `Running`, never holds a decode lane, emits no token, and carries
        // its readout out on the finish event.
        //
        // The placement is load-bearing for ADR 0004, not only for tidiness.
        // A decision's `remaining_work` is 0 — it has no tokens to generate
        // — so it would satisfy `run_admission`'s temporal-backfill test
        // (`remaining_work <= frontier && <= temporal_credit`) trivially and
        // spend no credit doing it, taking a protected lane away from the
        // conversation the protection was opened for. Emptying it from the
        // candidate set here is what makes that unreachable.
        //
        // `FinishReason::Stop` because the decision is *answered* — nothing
        // was cut short. Its `tokens` is 0, honestly: it generated nothing.
        //
        // GitHub #282: a **warm-up** ends here too, for the same reasons, and
        // always with `Stop` — its whole purpose, the state its prefill left
        // behind, was published by the chunks that landed it.
        let decided: Vec<usize> = self
            .requests
            .iter()
            .enumerate()
            .filter(|&(_, r)| {
                r.state == RequestState::Prefilling
                    && r.prefill_complete()
                    && r.input.ends_at_prefill()
                    && !r.moving
            })
            .map(|(i, _)| i)
            .collect();
        for idx in decided {
            if self.requests[idx].input.warm_up {
                self.mark_done(idx, &mut events, FinishReason::Stop);
                continue;
            }
            // A decision that finished its prefill with no readout should be
            // impossible: its last chunk always carries at least one token
            // (`RequestInput::reuse_reach`) and always asks for one, and a
            // backend that cannot answer fails the job outright
            // (`scheduler::READOUT_WITHOUT_TOKENS`). If it happens anyway,
            // the one thing this must not do is report `Stop` with an empty
            // answer — that is a decision answered by nothing, dressed as a
            // decision answered. It ends with `Error`, which is what a
            // request that could not be served ends with everywhere else.
            //
            // GitHub #260: a head point is answered by its attention
            // readout, and *that* one can be missing without anything being
            // wrong upstream — a leaf that could not read the keys the
            // layer's attention read returns none, and the question fails
            // here rather than being pointed from some other copy of them.
            let request = &self.requests[idx];
            let answered = match &request.input.decision {
                Some(DecisionRead::Attention(_)) => request.attention.is_some(),
                _ => request.readout.is_some(),
            };
            let reason = match answered {
                true => FinishReason::Stop,
                false => {
                    // hotpath-lint-allow: failure-only path (a decision that cannot be answered ends here), reviewed exception (GitHub #238).
                    tracing::error!(
                        name: "ignis.decision.no_readout",
                        request_id = self.requests[idx].id,
                        prompt_tokens = self.requests[idx].input.tokens.len(),
                        "a decision completed its prefill without reading out"
                    );
                    FinishReason::Error
                }
            };
            self.mark_done(idx, &mut events, reason);
        }

        // #518: the prefill phase ends here, and what it emitted is final --
        // a prompt's chunks, a decision's answer -- so it leaves now, before
        // the lane deal and the decode round, rather than with them. A request
        // its caller ends on that first token (a stop sequence the token
        // completed) ends here, as one its budget ended: no lane, no round.
        if !events.is_empty() {
            for stopped in prefilled(std::mem::take(&mut events)) {
                if !drew_first.contains(&stopped) {
                    continue;
                }
                if let Some(i) = self.requests.iter().position(|r| r.id == stopped && r.state != RequestState::Done) {
                    self.mark_done(i, &mut events, FinishReason::Stop);
                }
            }
        }

        // Phase 2 — the admission state machine drives the lane deal
        // (core-05; see `run_admission`). Restored (suspended) requests
        // take a free lane before a fresh prefill (core-06: a sibling
        // request restores instead of re-prefilling), so the restore pass
        // runs first.
        self.restore_pass(&mut events);
        self.run_admission(&mut events);

        // Phase 3 — batched decode: one compute call spanning every
        // running lane (lane-ascending order for a deterministic
        // stream). A request that has used up its reservation (its
        // remaining work hit zero) completes in this step: the KV
        // reservation is a hard cap (no OOM under the N=8 load,
        // core-01), so the request stops at the cap even when the
        // backend would keep generating.
        let mut running: Vec<usize> = self
            .requests
            .iter()
            .enumerate()
            .filter_map(|(i, r)| (r.state == RequestState::Running && !r.moving).then_some(i))
            .collect();
        running.sort_by_key(|&i| self.requests[i].lane);
        for &i in &running {
            if self.requests[i].remaining_work == 0 {
                // The reservation cap was reached (core-05): complete
                // now, releasing the lane and the reservation.
                let reason = self.budget_spent_reason(i);
                self.mark_done(i, &mut events, reason);
            }
        }
        let to_decode: Vec<usize> = running
            .into_iter()
            .filter(|&i| self.requests[i].remaining_work > 0)
            .collect();
        if !to_decode.is_empty() {
            // The thinking budget's forced close (2026-09-24): a set only
            // for a request past its budget with its block still open. A
            // constrained decode's own schedule wins; the server never
            // sets both. A forced literal (GitHub #286) is asked every round
            // it exists, the budget's rounds included: it waits for the
            // budget's close and needs to know whether the last draw was
            // forced.
            //
            // GitHub #615: beside a grammar the literal's token is the
            // grammar's too, fed to it after the round (`literal`); one the
            // grammar does not take where the content stands is not forced,
            // and the literal yields to the grammar from there.
            let mut literal: Vec<Option<TokenId>> = vec![None; to_decode.len()];
            let forced: Vec<Option<crate::constrained::PermittedSet>> = to_decode
                .iter()
                .zip(literal.iter_mut())
                .map(|(&i, literal_draw)| {
                    let r = &mut self.requests[i];
                    if r.input.constrained.is_some() {
                        return None;
                    }
                    // What both count as emitted is what precedes the
                    // round's anchor, the token before its draw (#518).
                    let anchor = r.anchor_index();
                    let budget = self
                        .config
                        .thinking_close
                        .as_deref()
                        .and_then(|close| r.thinking.permitted(r.input.params.thinking_budget, close, anchor));
                    let Some(forced_literal) = r.input.forced_literal.as_deref() else { return budget };
                    let from_literal = budget.is_none();
                    let set = r.forced_state.permitted(forced_literal, anchor, budget);
                    let token = set.as_ref().filter(|_| from_literal).map(|set| set[0]);
                    let Some((token, state)) = token.zip(r.grammar.as_mut()) else { return set };
                    if !state.admits(token) {
                        r.forced_state.release();
                        return None;
                    }
                    *literal_draw = Some(token);
                    set
                })
                .collect();
            let jobs: Vec<DecodeJob> = to_decode
                .iter()
                .zip(forced)
                .map(|(&i, forced)| DecodeJob {
                    request: self.requests[i].id,
                    lane: self.requests[i].lane.expect("running requests hold a lane"),
                    params: self.requests[i].input.params,
                    remaining_tokens: self.requests[i].remaining_work.min(u32::MAX as u64) as u32,
                    // GitHub #242: the set for the draw this round makes,
                    // which is the step *after* its anchor's — the prefill
                    // drew step 0, so a round whose anchor is output index
                    // `n` draws step `n + 1` here.
                    permitted: self.requests[i]
                        .input
                        .constrained
                        .as_ref()
                        .and_then(|schedule| schedule.step(self.requests[i].anchor_index() as usize + 1))
                        .or(forced),
                    // GitHub #996: and the round emits that draw, so the run
                    // ends on the round that draws its last step, and none
                    // asks for a step past the end, whose draw nobody reads.
                    emits_draw: self.requests[i]
                        .input
                        .constrained
                        .as_ref()
                        .is_some_and(|schedule| self.requests[i].anchor_index() as usize + 1 < schedule.len()),
                    // GitHub #315: for the draw this round makes, too.
                    reasoning_close: reasoning_close(&self.config, &self.requests[i]),
                    anchor_emitted: self.requests[i].anchor_emitted,
                    // GitHub #587: a request held to a grammar has each draw
                    // checked before the next round consumes it, the
                    // reasoning's included -- until its turn opens a tool
                    // call (#592), which releases it.
                    checked: self.requests[i].grammar.as_ref().is_some_and(|state| !state.released()),
                })
                .collect();
            // GitHub #590: a round with a lane held to a grammar keeps
            // speculation, and the host cuts that lane's verified run at its
            // first draft the grammar does not pass. A round with none is the
            // call it always was.
            let decoded = match jobs.iter().any(|job| job.checked) {
                false => self.compute.decode_step(&jobs),
                true => {
                    let requests = &mut self.requests;
                    let mut cut = |job: usize, run: &[PendingToken]| -> usize {
                        match requests[to_decode[job]].grammar.as_mut() {
                            Some(state) => state.check_run(run),
                            None => run.len(),
                        }
                    };
                    self.compute.decode_step_cut(&jobs, &mut cut)
                }
            };
            match decoded {
                Ok(results) => {
                    for (n, ((&i, res), job)) in to_decode.iter().zip(&results).zip(&jobs).enumerate() {
                        // GitHub #81 / ADR 0012: the decode-round span —
                        // one per request per `decode_step` call (the unit
                        // a decode CUDA graph is captured over), opened
                        // here rather than around the call above, since one
                        // call spans every running lane and so has no
                        // single `request_id` of its own. `round = self.tick`
                        // is this `advance()` call's own tick counter — a
                        // stable, monotonic round number. Never subdivided
                        // further: a future MTP verify step attaches its
                        // own child span here, still one per request per
                        // round, never per verified token.
                        let request_id = self.requests[i].id;
                        let _span = tracing::info_span!(
                            "ignis.decode.round",
                            request_id,
                            round = self.tick,
                        )
                        .entered();
                        // #518: a round whose anchor left with the prefill
                        // emits only the drafts it accepted past it, so it
                        // may emit nothing; the device moved all the same.
                        let anchor_emitted = std::mem::take(&mut self.requests[i].anchor_emitted);
                        debug_assert!(
                            !res.tokens.is_empty() || res.finish.is_some() || anchor_emitted,
                            "a decode outcome commits a token or finishes the request"
                        );
                        self.commit_run(i, res, !res.tokens.is_empty() || anchor_emitted, &mut events);
                        // GitHub #996: a draw that left with its round is the
                        // next round's anchor, which that round does not emit
                        // again.
                        if job.emits_draw && self.requests[i].state != RequestState::Done {
                            self.requests[i].anchor_emitted = true;
                        }
                        // GitHub #587: and the draw it left waiting, held to
                        // the request's grammar before the next round.
                        if job.checked {
                            self.hold_round_token(i, res, job.permitted.is_some(), literal[n], &mut events);
                        }
                    }
                }
                Err(e) => {
                    // A decode or verify failure has no safe retry: every
                    // request in this leaf batch still holds a live lane,
                    // so retrying it on the next tick would spin the model
                    // thread and keep that lane unavailable forever.
                    // GitHub #598: one line for each, as for a prefill.
                    for &i in &to_decode {
                        // hotpath-lint-allow: failure-only path (a decode round that failed ends its requests), reviewed exception (GitHub #598).
                        tracing::error!(
                            name: "ignis.request.engine_error",
                            request_id = self.requests[i].id,
                            stage = "decode",
                            error = %e,
                            lanes = to_decode.len(),
                            "the engine ended a request: its decode round failed"
                        );
                        self.mark_done(i, &mut events, FinishReason::Error);
                    }
                    self.last_error = Some(e);
                }
            }
        }

        // Phase 4 — restore (core-06): lanes freed by this step's
        // completions (and the eviction above) go to suspended (host-
        // tier) requests before a fresh prefill — a sibling request
        // restores instead of re-prefilling.
        self.restore_pass(&mut events);

        self.keep_room_standing(&mut events);
        self.report_retained_slots(&mut events);
        events
    }

    fn is_idle(&self) -> bool {
        self.in_flight() == 0
    }

    fn set_transfer_waker(&mut self, waker: TransferWaker) {
        self.compute.set_transfer_waker(waker);
    }

    fn model_id(&self) -> &str {
        &self.config.model
    }

    fn max_sequence_tokens(&self) -> u32 {
        self.config.max_sequence_tokens
    }

    /// The cap admission holds (GitHub #336): the load's lanes.
    fn max_in_flight(&self) -> usize {
        self.config.max_in_flight
    }

    fn retained_prefix_slots(&self) -> u32 {
        if self.config.prompt_reuse { self.config.retained_slots } else { 0 }
    }

    fn kv_page_tokens(&self) -> u32 {
        self.config.kv_page_tokens
    }

    fn prompt_route_tokens(&self) -> u32 {
        self.config.prompt_route_tokens
    }

    fn prefill_chunk_solo(&self) -> Option<u32> {
        Some(self.config.solo_chunk_tokens.unwrap_or(self.config.serving_chunk_tokens))
    }

    fn mode(&self) -> EngineMode {
        if self.in_flight() > 0 {
            EngineMode::Serving
        } else {
            EngineMode::Idle
        }
    }

    /// Three field reads (GitHub #216). `kv_used_pages` is the counter the
    /// admission machine keeps as it reserves and releases, so the step that
    /// releases the last request's pages is also the step that reports the
    /// release — there is no later step to report it on.
    fn occupancy(&self) -> Occupancy {
        Occupancy {
            kv_used_pages: self.kv_used_pages,
            kv_pool_pages: self.capacity.kv_pages,
            kv_ram_used_bytes: self.host.used_bytes(),
            kv_disk_used_bytes: self.disk.as_ref().map_or(0, DiskTier::used_bytes),
        }
    }

    /// The backend's own answer (GitHub #260): the artifact its leaf opened.
    fn artifact(&self) -> crate::identity::ArtifactHash {
        self.compute.blob_identity().artifact
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gdn::GdnState;
    use crate::host::{HostEntry, ResumePhase, RetainedKvRamEntry, Tier};
    use crate::mock::MockCompute;

    /// GitHub #197: the duplicate check walks the prompt only on the chunk
    /// that lands on the capture point, judged on the chunk's pre-cut width.
    #[test]
    fn the_capture_duplicate_check_runs_only_on_the_landing_chunk() {
        let asked = std::cell::Cell::new(0);
        let held = |answer: bool| {
            let asked = &asked;
            move || {
                asked.set(asked.get() + 1);
                answer
            }
        };
        // Not reached yet (100 > 0 + 64), already behind (50 <= 64): not asked,
        // and the point is left as it is.
        assert_eq!(capture_unless_held(0, 64, 100, held(true)), 100);
        assert_eq!(capture_unless_held(64, 64, 50, held(true)), 50);
        assert_eq!(asked.get(), 0);
        // Reached: asked once, and a held checkpoint drops the point.
        assert_eq!(capture_unless_held(64, 64, 128, held(true)), 0);
        assert_eq!(capture_unless_held(64, 64, 128, held(false)), 128);
        assert_eq!(asked.get(), 2);
    }

    /// A live snapshot of `bytes`, captured by `owner` at tick `tick`. The
    /// fields the host tier's own order reads are the only ones that matter
    /// here; the rest is a well-formed resting request.
    fn entry(request: RequestId, bytes: u64, owner: RequestClass, tick: u64) -> HostEntry {
        let mut gdn = GdnState::new();
        gdn.checkpoint(0);
        HostEntry {
            request,
            resume_phase: ResumePhase::Running,
            lane: Some(0),
            owner,
            pages: 1,
            bytes,
            tokens: 0,
            prefill_progress: 0,
            remaining_work: 8,
            gdn,
            tier: Tier::Probation,
            use_tick: tick,
        }
    }

    /// A tier and an arena of four bytes each, holding three one-byte
    /// snapshots placed in order — so the arena is
    /// `[r1][r2][r3][free]` and the ledger reads 3 of 4 used.
    ///
    /// `r2`, in the middle, is the Agent: the tier discards by class first
    /// (ADR 0023), so it is the first victim, and giving it up leaves the
    /// free bytes in two one-byte holes rather than one span of two.
    fn three_blobs() -> (ConcreteScheduler, Arc<MockCompute>) {
        let compute = Arc::new(MockCompute::with_host_arena(4));
        let mut sched = ConcreteScheduler::with_config(
            SchedulerConfig {
                host_capacity_bytes: 4,
                ..SchedulerConfig::default()
            },
            compute.clone(),
        );
        for (request, owner) in [
            (1, RequestClass::Interactive),
            (2, RequestClass::Agent),
            (3, RequestClass::Interactive),
        ] {
            compute.evict(request).expect("the arena has room for a byte");
            sched
                .host
                .capture(entry(request, 1, owner, request))
                .expect("the tier has room for a byte");
        }
        assert_eq!(sched.host.used_bytes(), 3);
        assert_eq!(compute.host_arena_used(), 3);
        (sched, compute)
    }

    #[test]
    fn making_room_keeps_going_until_a_hole_fits_not_until_the_bytes_do() {
        let (mut sched, compute) = three_blobs();
        let mut events = Vec::new();

        assert!(
            sched.make_host_room_for_bytes(2, &mut events) == KvRamRoom::Made,
            "two of the four bytes can be freed"
        );

        // The Agent in the middle goes first and takes the ledger to 2 of 4,
        // which is where a byte budget alone would stop -- and the arena
        // would still have nowhere to put a two-byte blob. Room means a hole.
        assert!(
            compute.host_blob_fits(2),
            "the loop stopped on free bytes, not on a free span"
        );
        assert_eq!(
            sched.host.used_bytes(),
            1,
            "and stopped at the first hole that fits, not by emptying the tier"
        );
        assert_eq!(
            sched.host.used_bytes(),
            compute.host_arena_used(),
            "the ledger and the arena agree after every step"
        );
    }

    /// GitHub #224 — every live snapshot the tier gives up raises its own
    /// `SnapshotDropped`, one per victim. `Requeued` is absent here because
    /// these blobs have no request behind them in this fixture, which is the
    /// point: the tier evicted whether or not anyone was left to re-queue,
    /// so the two facts cannot be the same fact.
    #[test]
    fn every_live_snapshot_the_tier_gives_up_raises_its_own_drop() {
        let (mut sched, _compute) = three_blobs();
        let mut events = Vec::new();

        assert!(sched.make_host_room_for_bytes(2, &mut events) == KvRamRoom::Made);

        let dropped: Vec<RequestId> = events
            .iter()
            .filter_map(|e| match e {
                SchedEvent::SnapshotDropped { request } => Some(*request),
                _ => None,
            })
            .collect();
        assert_eq!(
            dropped.len(),
            2,
            "the two blobs the tier gave up each raised a drop: {events:?}"
        );
        assert_eq!(sched.host.entry_count(), 1, "and only those two left");
    }

    /// The refusal path that is still reachable gives up *everything* and
    /// still says no -- and still reports every departure, so a tier that
    /// emptied itself for nothing is visible rather than silent (GitHub #224).
    /// Since GitHub #310 that is a blob the tier could hold but the arena
    /// cannot place even with every entry it may give up gone: here a
    /// snapshot on its way back to the device (#309), in no ranking, holds
    /// the arena's second byte.
    #[test]
    fn a_refused_blob_still_reports_what_the_tier_gave_up_trying() {
        let compute = Arc::new(MockCompute::with_host_arena(4));
        let mut sched = ConcreteScheduler::with_config(
            SchedulerConfig {
                host_capacity_bytes: 4,
                ..SchedulerConfig::default()
            },
            compute.clone(),
        );
        // The arena reads [r1][r9][r2][r3], r9 moving back in.
        for request in [1, 9, 2, 3] {
            compute.evict(request).unwrap();
            sched.host.capture(entry(request, 1, RequestClass::Interactive, request)).unwrap();
        }
        sched.host.begin_restore(9);
        let mut events = Vec::new();

        assert!(
            sched.make_host_room_for_bytes(3, &mut events) == KvRamRoom::None,
            "three bytes fit the tier's four, and no hole beside the snapshot moving in holds them"
        );

        let drops = events
            .iter()
            .filter(|e| matches!(e, SchedEvent::SnapshotDropped { .. }))
            .count();
        assert_eq!(drops, 3, "all three blobs left the tier: {events:?}");
        assert_eq!(compute.host_arena_used(), 1, "only the snapshot moving in is left in the arena");
    }

    /// GitHub #310 -- this test used to pin the opposite: a blob larger than
    /// the whole tier emptied it, re-queueing every live snapshot it held,
    /// and was refused anyway. No victim order makes a five-byte hole in a
    /// four-byte tier, so the blob is refused before anything is given up.
    #[test]
    fn a_blob_larger_than_the_whole_tier_is_refused_before_anything_is_given_up() {
        let (mut sched, compute) = three_blobs();
        let mut events = Vec::new();

        assert!(
            sched.make_host_room_for_bytes(5, &mut events) == KvRamRoom::None,
            "nothing the tier can give up makes a five-byte hole in a four-byte arena"
        );
        assert!(events.is_empty(), "nothing dropped, nothing re-queued: {events:?}");
        assert_eq!(sched.host.entry_count(), 3, "every live snapshot is still there");
        assert_eq!(sched.host.used_bytes(), 3);
        assert_eq!(compute.host_arena_used(), 3, "and still in the arena");
    }

    /// Three spilled checkpoints of a byte each, placed in order in a
    /// four-byte arena, with the middle one the Agent — the first the tier
    /// gives up, and the one whose byte leaves the free bytes in two holes
    /// rather than one span.
    fn three_retained_blobs() -> (ConcreteScheduler, Arc<MockCompute>) {
        let compute = Arc::new(MockCompute::with_host_arena(4));
        let mut sched = ConcreteScheduler::with_config(
            SchedulerConfig {
                host_capacity_bytes: 4,
                ..SchedulerConfig::default()
            },
            compute.clone(),
        );
        let used_at = sched.now();
        for (publisher, owner) in [
            (1, RequestClass::Interactive),
            (2, RequestClass::Agent),
            (3, RequestClass::Interactive),
        ] {
            compute
                .spill_checkpoint(publisher)
                .expect("the arena has room for a byte");
            sched
                .host
                .capture_retained(RetainedKvRamEntry::new(
                    RetainedBlob::Checkpoint(publisher),
                    publisher,
                    owner,
                    1,
                    used_at,
                ))
                .expect("the tier has room for a byte");
        }
        assert_eq!(sched.host.used_bytes(), 3);
        assert_eq!(compute.host_arena_used(), 3);
        (sched, compute)
    }

    #[test]
    fn a_retained_spill_keeps_taking_victims_until_one_of_the_holes_fits() {
        let (mut sched, compute) = three_retained_blobs();
        let used_at = sched.now();
        let mut events = Vec::new();

        assert!(
            sched.make_kv_ram_room_for_retained(2, RequestClass::Interactive, used_at, &mut events),
            "two of the four bytes belong to entries this newcomer outranks"
        );

        // The byte plan needs one byte and takes the Agent in the middle,
        // which leaves two free bytes in two holes. Stopping there is what
        // the budget alone would do, and the blob would have nowhere to go.
        assert!(compute.host_blob_fits(2), "the spill has a span to be placed in");
        assert_eq!(sched.host.used_bytes(), 1, "and it took one more, not everything");
        assert_eq!(sched.host.used_bytes(), compute.host_arena_used());
    }

    #[test]
    fn a_retained_spill_no_entry_below_it_can_place_does_not_happen() {
        let (mut sched, compute) = three_retained_blobs();
        let used_at = sched.now();
        let mut events = Vec::new();

        // An Agent's bet: the two Interactive entries rank above it, so the
        // only byte it may take is the other Agent's — which leaves two
        // one-byte holes and nowhere to put two bytes.
        assert!(
            !sched.make_kv_ram_room_for_retained(2, RequestClass::Agent, used_at, &mut events),
            "a bet does not displace what the tier values more, however fragmented"
        );
        assert_eq!(
            sched.host.retained_count(),
            2,
            "the two it may not take are still there"
        );
        assert_eq!(sched.host.used_bytes(), compute.host_arena_used());
    }

    /// A 27B request of `prompt` tokens from `start`, its opener at `opener`,
    /// decoding at most `max` tokens (GitHub #920, #921, #922's tests).
    fn turn_input(start: u32, prompt: u32, opener: Option<u32>, max: u32) -> RequestInput {
        RequestInput {
            decision: None,
            model: "qwen3.8-27b".into(),
            tokens: (start..start + prompt).collect(),
            params: DecodeParams { max_tokens: Some(max), ..DecodeParams::default() },
            multimodal: None,
            opener_tokens: opener,
            user_turn_tokens: None,
            system_block_tokens: None,
            reuse_boundaries: Vec::new(),
            constrained: None,
            forced_literal: None,
            grammar: None,
            warm_up: false,
        }
    }

    /// The 27B's scheduler config with KV-RAM of `kv_ram` bytes, a KV-disk
    /// budget of `disk` bytes, prompt reuse and two device retained slots
    /// (GitHub #920, #921, #922's tests).
    fn kv_tiers_config(kv_ram: u64, disk: u64) -> SchedulerConfig {
        SchedulerConfig {
            model: "qwen3.8-27b".into(),
            max_in_flight: 8,
            max_sequence_tokens: 1024,
            kv_capacity_pages: 256,
            kv_page_tokens: 16,
            host_capacity_bytes: kv_ram,
            kv_disk_capacity_bytes: disk,
            kv_disk_restore_floor_tokens: 1,
            prompt_reuse: true,
            retained_slots: 2,
            ..SchedulerConfig::default()
        }
    }

    /// GitHub #920: the counted room lasts the advance it was counted in. A
    /// volume with room for one file holds the file an admission counted, so
    /// KV-RAM's write ahead does not start into it, and is no refusal; at the
    /// end of the next advance, the room let go, it starts.
    #[test]
    fn a_write_for_retained_state_the_counted_room_turned_away_starts_in_the_next_advance() {
        let compute = Arc::new(MockCompute::new().with_disk(crate::mock::FakeDisk::with_room(disk_file_bytes(1))));
        let mut sched = ConcreteScheduler::with_config(kv_tiers_config(2, 8 * disk_file_bytes(1)), compute.clone())
            .with_room_standing(RoomStanding::Off);
        // Turns 0 and 1 fill the device's retained slots, and turn 2's capture
        // pushes turn 1's checkpoint into KV-RAM beside turn 0's: the device's
        // next push needs turn 0's blob written to the disk.
        for k in 0..3 {
            sched.submit(turn_input(1000 * (k + 1), 70, Some(66), 8), RequestClass::Agent).unwrap();
            while !sched.is_idle() {
                sched.advance();
            }
        }
        assert_eq!(sched.host.retained_count(), 2, "KV-RAM is full");
        sched.room_standing = RoomStanding::Displacing;
        sched.counted_room.push((9, CountedRoom { disk: disk_file_bytes(1), kv_ram: 0, departing: None }));
        let mut events = Vec::new();
        sched.keep_room_standing(&mut events);
        assert!(compute.disk_spills().is_empty(), "the write ahead does not start into the counted room");
        assert!(
            !events.iter().any(|e| matches!(e, SchedEvent::DiskFailure { .. })),
            "and no refusal is told"
        );

        let next = sched.advance();
        assert_eq!(
            compute.disk_spills(),
            vec![(DiskBlob::Checkpoint(0), DiskSource::KvRam)],
            "it starts in the next advance"
        );
        assert!(!next.iter().any(|e| matches!(e, SchedEvent::DiskFailure { .. })));
    }

    /// GitHub #922's load: KV-RAM of `kv_ram` bytes, its arena as large, holds
    /// turn 0's checkpoint, 66 tokens, and turn 1's, 130, priced by
    /// `sections`, and is writing turn 0's blob to a volume of `volume` bytes
    /// to keep room standing for turn 2's, a write of 1,000 advances.
    fn kv_ram_writing_turn_0(
        sections: crate::mock::MockSections,
        kv_ram: u64,
        volume: u64,
    ) -> (ConcreteScheduler, Arc<MockCompute>) {
        let disk = crate::mock::FakeDisk { room_bytes: volume, window_bytes: u64::MAX, advances_per_window: 1000 };
        let compute = Arc::new(MockCompute::with_sections(sections).with_disk(disk).with_arena(kv_ram));
        let mut sched = ConcreteScheduler::with_config(kv_tiers_config(kv_ram, 1 << 20), compute.clone())
            .with_room_standing(RoomStanding::Off);
        for (start, prompt) in [(1000, 70), (2000, 134), (3000, 70)] {
            sched.submit(turn_input(start, prompt, Some(prompt - 4), 8), RequestClass::Agent).unwrap();
            while !sched.is_idle() {
                sched.advance();
            }
        }
        sched.room_standing = RoomStanding::Displacing;
        sched.keep_room_standing(&mut Vec::new());
        assert_eq!(
            compute.disk_spills(),
            vec![(DiskBlob::Checkpoint(0), DiskSource::KvRam)],
            "KV-RAM is writing turn 0's blob"
        );
        (sched, compute)
    }

    /// GitHub #922: the admission's count reads a write for retained state as
    /// the move into KV-RAM does. KV-RAM, 230 bytes, holds turn 0's
    /// checkpoint and turn 1's, the larger, and is writing turn 0's blob to
    /// the disk to keep room standing for turn 2's. A move whose room needs
    /// that commit and turn 1's departure both is not counted, and the write
    /// carries on for it. One whose room turn 1's departure alone makes is
    /// counted with turn 1's file, which belongs to the move, and the write
    /// gives way to that file, turn 0's blob staying in KV-RAM.
    #[test]
    fn the_count_passes_a_move_into_kv_ram_exactly_where_the_write_for_retained_state_gives_way_and_counts_the_file_it_gives_way_to() {
        let sections = crate::mock::MockSections { image_bytes: 1, bytes_per_token: 1 };
        let (mut sched, compute) = kv_ram_writing_turn_0(sections, 230, 1 << 30);
        let in_kv_ram = |sched: &ConcreteScheduler, publisher: RequestId| {
            let entry = sched.checkpoints.entries().iter().find(|e| e.publisher == publisher && e.tier == ReuseSource::KvRam);
            entry.map(|e| sections.blob_bytes(e.tokens))
        };
        let held = (in_kv_ram(&sched, 0), in_kv_ram(&sched, 1), sched.host.used_bytes());
        assert_eq!(held, (Some(67), Some(131), 198), "turns 0 and 1's checkpoints are what KV-RAM holds");
        let mut events = Vec::new();

        // 171 bytes: turn 0's commit leaves 131 + 171 and turn 1's departure
        // 67 + 171, both over 230.
        assert_eq!(sched.move_could_start(171, true, 0), (CanMove::No, None), "the count passes no move needing both");
        assert_eq!(sched.make_host_room_for_bytes(171, &mut events), KvRamRoom::Coming, "the move waits");
        assert!(compute.disk_withdrawals().is_empty(), "for the write, which carries on");

        // 110 bytes: turn 0's commit leaves 131 + 110, over 230, and turn 1's
        // departure 67 + 110, under it.
        assert_eq!(
            sched.move_could_start(110, true, 0),
            (CanMove::Yes, Some(131)),
            "the count passes the move that turn 1's departure alone makes room for, and counts turn 1's file"
        );
        assert_eq!(sched.make_host_room_for_bytes(110, &mut events), KvRamRoom::Coming, "the move waits");
        assert_eq!(compute.disk_withdrawals(), vec![DiskBlob::Checkpoint(0)], "for turn 1's file alone: the write gave way");
        assert_eq!(
            compute.disk_spills()[1..],
            [(DiskBlob::Checkpoint(1), DiskSource::KvRam)],
            "to turn 1's file"
        );
        assert_eq!(in_kv_ram(&sched, 0), Some(67), "and turn 0's blob stays in KV-RAM");
    }

    /// GitHub #922: where the disk does not take the retained state a write
    /// for retained state gives way to, that state is given up, as a
    /// retained victim the disk turns away always is, and the count passes
    /// the move counting no file. At 64 bytes a token the volume holds turn
    /// 0's file and never turn 1's larger one: the move's room is made at
    /// once, turn 0's blob staying in KV-RAM.
    #[test]
    fn the_count_passes_a_move_whose_write_for_retained_state_gives_way_to_retained_state_the_disk_turns_away_counting_no_file() {
        let sections = crate::mock::MockSections { image_bytes: 1, bytes_per_token: 64 };
        let (x, y) = (sections.blob_bytes(66), sections.blob_bytes(130));
        assert!(disk_file_bytes(y) > disk_file_bytes(x), "turn 1's file is larger than turn 0's");
        let (mut sched, compute) = kv_ram_writing_turn_0(sections, 230 * 64, disk_file_bytes(x));
        assert_eq!(sched.host.used_bytes(), x + y, "turns 0 and 1's checkpoints are what KV-RAM holds");
        // 110 tokens' bytes: turn 0's commit leaves 130 + 110 tokens' over
        // 230 tokens' KV-RAM, and turn 1's departure 66 + 110, under it.
        let bytes = 110 * 64;
        assert_eq!(sched.move_could_start(bytes, true, 0), (CanMove::Yes, None), "the count passes the move, counting no file");
        let mut events = Vec::new();
        assert_eq!(sched.make_host_room_for_bytes(bytes, &mut events), KvRamRoom::Made, "and its room is made now");
        assert_eq!(compute.disk_withdrawals(), vec![DiskBlob::Checkpoint(0)], "the write gave way");
        assert_eq!(compute.disk_spills().len(), 1, "and nothing else was written");
        let tier = |publisher: RequestId| sched.checkpoints.entries().iter().find(|e| e.publisher == publisher).map(|e| e.tier);
        assert_eq!(tier(1), None, "turn 1's checkpoint was given up");
        assert_eq!(tier(0), Some(ReuseSource::KvRam), "and turn 0's blob stays in KV-RAM");
    }

    /// GitHub #921's count on GitHub #922's load, KV-RAM of 230 bytes writing
    /// turn 0's blob beside turn 1's: A, an Agent request decoding until its
    /// snapshot is at least 110 bytes, whose room in KV-RAM turn 0's commit
    /// would not make and turn 1's departure would, and I, an Interactive
    /// request whose room only A's move makes. Returns I's place, A's
    /// snapshot bytes and the need I's count reads.
    fn a_moving_for_i() -> (ConcreteScheduler, Arc<MockCompute>, usize, u64, AdmissionResources) {
        let sections = crate::mock::MockSections { image_bytes: 1, bytes_per_token: 1 };
        let (mut sched, compute) = kv_ram_writing_turn_0(sections, 230, 1 << 30);
        let a = sched.submit(turn_input(5000, 4, None, 200), RequestClass::Agent).unwrap();
        while compute.snapshot_size(a).unwrap() < 110 {
            sched.advance();
        }
        let bytes = compute.snapshot_size(a).unwrap();
        assert!(131 + bytes > 230 && 67 + bytes <= 230, "turn 0's commit would not make A's room, turn 1's departure would: {bytes} B");
        let i = sched.submit(turn_input(6000, 4, None, 8), RequestClass::Interactive).unwrap();
        let at = |id: RequestId| sched.requests.iter().position(|r| r.id == id).unwrap();
        // The pages free and A's: only A's move makes the room.
        let needed = AdmissionResources {
            kv_pages: sched.capacity.kv_pages - sched.charged().kv_pages + sched.requests[at(a)].resources.kv_pages,
            resident_slots: 1,
            ..AdmissionResources::default()
        };
        let i = at(i);
        (sched, compute, i, bytes, needed)
    }

    /// GitHub #921: the count holds the KV-RAM bytes of a move into KV-RAM
    /// that the write for retained state gives way to (GitHub #922), as it
    /// holds those of one KV-RAM has room for as it stands, beside the file
    /// of the retained state whose departure makes that room. KV-RAM, 230
    /// bytes, holds turns 0's and 1's checkpoints, 67 and 131, and is writing
    /// turn 0's blob; A's snapshot fits once turn 1 has gone. Those bytes are
    /// more than KV-RAM has free, and a push of retained state ranking below
    /// turn 1, so KV-RAM's next victim once in, whose departure would not
    /// make A's room (GitHub #918), is given up, giving nothing up for them
    /// (ADR 0045).
    #[test]
    fn the_count_holds_the_kv_ram_bytes_of_a_move_the_write_for_retained_state_gives_way_to() {
        let (mut sched, compute, i, bytes, needed) = a_moving_for_i();
        let turn_1 = sched.checkpoints.entries().iter().find(|e| e.publisher == 1).map(|e| RetainedBlob::Checkpoint(e.id));
        let counted = CountedRoom { disk: disk_file_bytes(131), kv_ram: bytes, departing: turn_1 };
        assert_eq!(
            sched.room_can_be_made(i, &needed),
            (CanMove::Yes, counted),
            "A's move is counted with turn 1's file, and A's bytes in KV-RAM that turn 1's departure makes"
        );
        sched.hold_counted_room(i, counted);
        let mut events = Vec::new();
        let older = sched.host.retained(turn_1.unwrap()).unwrap().used_at - Duration::from_millis(1);
        assert!(
            !sched.make_kv_ram_room_for_retained(5, RequestClass::Agent, older, &mut events),
            "a push of 5 bytes, ranking below turn 1, is given up beside A's"
        );
        let in_kv_ram = |sched: &ConcreteScheduler, publisher: RequestId| {
            sched.checkpoints.entries().iter().any(|e| e.publisher == publisher && e.tier == ReuseSource::KvRam)
        };
        assert!(in_kv_ram(&sched, 0) && in_kv_ram(&sched, 1), "with turns 0 and 1 still in KV-RAM");
        assert!(compute.disk_withdrawals().is_empty(), "turn 0's write carrying on");
        assert_eq!(compute.disk_spills().len(), 1, "and nothing else written");
    }

    /// GitHub #918: a move the write for retained state gives way to needs of
    /// KV-RAM's free bytes only what the departure of the retained state
    /// KV-RAM gives up next does not make. On the count test's load, a push
    /// of 5 bytes ranking above turn 1 takes 5 of the 32 bytes free, giving
    /// nothing up, and leaves turn 1 KV-RAM's next victim, whose departure
    /// still makes A's room beside it.
    #[test]
    fn a_push_ranking_above_the_retained_state_whose_departure_makes_a_move_s_room_is_placed_in_the_free_bytes_beside_it() {
        let (mut sched, compute, i, bytes, needed) = a_moving_for_i();
        let (can, counted) = sched.room_can_be_made(i, &needed);
        assert_eq!(can, CanMove::Yes, "A's move is counted");
        sched.hold_counted_room(i, counted);
        assert!(198 + 5 - 131 + bytes <= 230, "turn 1's departure makes A's room beside 5 more bytes: {bytes} B");
        let mut events = Vec::new();
        let now = sched.now();
        assert!(
            sched.make_kv_ram_room_for_retained(5, RequestClass::Interactive, now, &mut events),
            "a push of 5 bytes ranking above turn 1 has its room in the bytes free"
        );
        let in_kv_ram = |sched: &ConcreteScheduler, publisher: RequestId| {
            sched.checkpoints.entries().iter().any(|e| e.publisher == publisher && e.tier == ReuseSource::KvRam)
        };
        assert!(in_kv_ram(&sched, 0) && in_kv_ram(&sched, 1), "with turns 0 and 1 still in KV-RAM");
        assert!(compute.disk_withdrawals().is_empty(), "turn 0's write carrying on");
        assert_eq!(compute.disk_spills().len(), 1, "and nothing else written");
        let pushed = RetainedKvRamEntry::new(RetainedBlob::Prefix(99), 99, RequestClass::Interactive, 5, now);
        sched.host.capture_retained(pushed).unwrap();
        assert_eq!(
            sched.move_could_start(bytes, true, 0),
            (CanMove::Yes, Some(131)),
            "once the push is in, turn 1's departure still makes A's room, its file counted"
        );
    }
}
