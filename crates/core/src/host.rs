//! The KV-RAM host tier — `core-06`.
//!
//! The host-RAM KV cache tier (`GLOSSARY.md`: "KV-RAM"): snapshots GPU lanes
//! so sibling requests **restore** instead of re-prefilling, with a
//! **two-tier eviction** (probation → protected). This is the CPU-side state
//! model the concrete scheduler drives: the actual H2D / D2H copies live in
//! the kernel leaf (the GPU-coupled part behind the
//! [`crate::scheduler::Compute`] seam, ADR 0006), so the whole tier — and the
//! scheduler's evict / restore policy on top of it — is CPU-testable without
//! a GPU.
//!
//! The directions a snapshot travels:
//! - **GPU → host (capture / evict-to-tier)** — the scheduler snapshots a
//!   running lane into the tier to free its lane + pages (the overflow path:
//!   admitting beyond N=8 resident lanes).
//! - **host → GPU (restore)** — a suspended (evicted) request is brought
//!   back onto a lane; it resumes from where it was evicted (no re-prefill).
//! - **host → discard (tier eviction)** — when the tier itself fills, it
//!   evicts its lowest-value entries to make room; a discarded snapshot's
//!   warmed KV is lost (the request re-prefills later).
//!
//! **Discard ordering (ADR 0023, GitHub #127):** request class first (Agent
//! before Interactive — [`crate::types::RequestClass::eviction_rank`], the
//! same ranking GPU residency uses), then probation before protected, then
//! least-recently-used. This is deliberately the *opposite* primary key
//! from the GPU ([`crate::admission`]'s eligibility-and-protection-first
//! ordering): nothing on the host tier is actively being served, so class —
//! whose work costs most to lose — is the only thing left to lead with. An
//! `Interactive` snapshot in probation outlives an `Agent` snapshot in
//! protected.
//!
//! The tier also holds retained state, the prompt checkpoints and retained
//! prefixes the device gave up (GitHub #190), and one key leads the three
//! above: retained entries go before evicted live sequences, whatever their
//! class or tier ([`KvRamVictim`]). A spill of retained state displaces only
//! retained entries that rank strictly below it, never a live snapshot
//! ([`HostTier::plan_retained_room`]), and an `Interactive` retained entry
//! idle past the TTL ranks as an `Agent`'s probation entry
//! ([`DEFAULT_RETAINED_INTERACTIVE_TTL`]).
//!
//! Two-tier eviction (probation → protected) is still the *second* key: a
//! freshly captured snapshot starts in **probation** (discarded before any
//! same-class protected entry, like a fresh page on an LRU "inactive"
//! list). A snapshot that has been **restored** at least once has proven
//! its value and is placed in the **protected** tier (discarded only after
//! every same-class probation entry, like an "active" page).
//!
//! The tier honors the GDN boundary (core-02): a snapshot is only valid at a
//! recorded checkpoint / frontier boundary, so [`HostTier::capture`] rejects
//! a mid-prefill (non-boundary) GDN position.
//!
//! **The tier is bounded by a byte budget, not a page or lane count**
//! (P4-07, GitHub #125, spec `04-reference-feature-floor.md`): a snapshot's
//! floor is the GDN slot + conv taps + penalty row (a fixed ~145 MiB,
//! regardless of prompt length) while its KV plane scales with pages, so a
//! page count alone misprices a short sequence against a full-context one.
//! [`HostEntry::bytes`] is what [`Compute::evict`](crate::scheduler::Compute::evict)
//! actually wrote to pinned host memory; this module never allocates or
//! moves those bytes itself — it only accounts for them, keeping the tier
//! CPU-testable without a GPU (see the module-level note above on the
//! `Compute` seam).
//!
//! **The byte budget is not the whole admission test** (GitHub #213, ADR
//! 0030). Those bytes live in one pinned arena, so a blob also needs a free
//! *span* long enough — which free bytes scattered between live blobs are
//! not. That question belongs to whoever holds the bytes, so the scheduler
//! asks it through
//! [`Compute::host_blob_fits`](crate::scheduler::Compute::host_blob_fits)
//! and not here. This ledger stays the tier's *policy* — what may be held,
//! and what goes first when something must. It hands out the victims in
//! order ([`HostTier::retained_room_order`]) and the scheduler asks the
//! backend whether giving each up made a span; where any blob sits is never
//! this module's to know.

use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

use crate::gdn::GdnState;
use crate::checkpoint::CheckpointId;

/// What a retained KV-RAM entry holds (GitHub #190): a prompt checkpoint, or
/// a retained prefix the device gave up. One tier, one budget and one order
/// for both — they are the same kind of bet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RetainedBlob {
    Checkpoint(CheckpointId),
    /// A spilled retained prefix, named by [`crate::prefix::PrefixCache`]'s
    /// KV-RAM ledger.
    Prefix(crate::prefix::SpilledPrefixId),
}

impl RetainedBlob {
    /// Which kind of retained state this blob is (GitHub #216) — the fact a
    /// lifecycle report names, read off the blob the reporting site already
    /// holds rather than guessed from the tier or the operation.
    pub fn kind(self) -> crate::checkpoint::RetainedKind {
        match self {
            RetainedBlob::Checkpoint(_) => crate::checkpoint::RetainedKind::Checkpoint,
            RetainedBlob::Prefix(_) => crate::checkpoint::RetainedKind::Prefix,
        }
    }
}
use crate::kept::{Keepers, KeptFor};
use crate::types::{LaneId, RequestClass, RequestId};

/// How long a retained Interactive entry in KV-RAM keeps its class's priority
/// after its conversation last used it (GitHub #190, `--reuse-retained-interactive-ttl`).
///
/// Class alone would let a handful of Interactive conversations nobody is
/// coming back to fill KV-RAM for good: every Agent spill ranks below them and
/// is turned away. Past this idle time an Interactive entry ranks as an
/// Agent's probation entry would. Five minutes is a starting value, not a
/// measured one.
pub const DEFAULT_RETAINED_INTERACTIVE_TTL: Duration = Duration::from_secs(300);

/// The two-tier eviction tiers of the host tier (`GLOSSARY.md`: "two-tier
/// eviction (probation → protected)"). Request class (ADR 0023, GitHub
/// #127) is the *primary* discard key; this tier is the secondary one — see
/// the module-level doc.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    /// A freshly captured snapshot: discarded before any same-class
    /// protected entry (like a fresh page on an LRU "inactive" list).
    Probation,
    /// A snapshot proven worth retaining (restored at least once):
    /// discarded only after every same-class probation entry (like an
    /// "active" page, evicted last).
    Protected,
}

/// Which lifecycle phase a snapshot resumes into (P4-07, GitHub #125): the
/// two shapes [`Request::evict`](crate::request::Request::evict) /
/// [`Request::evict_prefilling`](crate::request::Request::evict_prefilling)
/// suspend, and the two
/// [`Request::restore_lane`](crate::request::Request::restore_lane) /
/// [`Request::restore_prefilling`](crate::request::Request::restore_prefilling)
/// resume. A restricted two-variant discriminant rather than the general
/// `RequestState` on purpose: a host-tier entry can only ever have been
/// evicted from one of these two states, so this makes the other three
/// states unrepresentable here instead of merely unreachable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResumePhase {
    /// Evicted mid-prefill (half-prefilled, GitHub #125): held no decode
    /// lane, and restores back into `Prefilling` — [`HostEntry::prefill_progress`]
    /// is where it resumes chunking from, not from zero. It re-earns a
    /// decode lane the normal way once prefill completes.
    Prefilling,
    /// Evicted from a decode lane: restores straight back onto one and
    /// resumes generation with no re-prefill at all.
    Running,
}

/// A GPU-resident snapshot captured into the host tier: everything needed
/// to **restore** the request without re-prefilling (its KV page
/// reservation, its generation and prefill progress, and the GDN state at
/// a valid boundary).
#[derive(Debug, Clone)]
pub struct HostEntry {
    /// The suspended (evicted) request this snapshot belongs to.
    pub request: RequestId,
    /// Which phase this snapshot resumes into (P4-07, GitHub #125): decides
    /// whether restore hands the request a decode lane or puts it back into
    /// `Prefilling` with no lane at all.
    pub resume_phase: ResumePhase,
    /// The decode lane it was evicted from (KV block mapping / telemetry),
    /// or `None` for a half-prefilled ([`ResumePhase::Prefilling`]) entry,
    /// which held no lane to begin with.
    pub lane: Option<LaneId>,
    /// The class owning the request (retained-lane victim priority: Agent
    /// before Interactive — see [`crate::admission`]).
    pub owner: RequestClass,
    /// The main-pool KV pages the request holds (re-charged on the GPU pool
    /// at restore — unrelated to this tier's own budget, which is bytes,
    /// not pages).
    pub pages: u32,
    /// The snapshot's real size in pinned host memory (P4-07, GitHub #125):
    /// what [`Compute::evict`](crate::scheduler::Compute::evict) actually
    /// wrote. This is the tier's own budget unit ([`HostTier::capacity_bytes`]).
    pub bytes: u64,
    /// Tokens generated so far (the request resumes from here — no
    /// re-prefill).
    pub tokens: u32,
    /// Prompt tokens already sent to the compute backend at the moment of
    /// eviction (P4-07, GitHub #125; mirrors
    /// [`crate::request::Request::prefill_progress`]): a half-prefilled
    /// request resumes chunking from here, not from zero. Meaningless (and
    /// unused) for a [`ResumePhase::Running`] entry, whose prefill was
    /// already complete when it was evicted.
    pub prefill_progress: u32,
    /// Remaining service work (quanta; 1 quantum per decode token) — frozen
    /// while suspended.
    pub remaining_work: u64,
    /// The GDN recurrent state at the snapshot point (core-02): the
    /// boundary set + position. The snapshot is only valid at a recorded
    /// boundary (a mid-prefill position is invalid for GDN layers).
    pub gdn: GdnState,
    /// The eviction tier this snapshot sits in.
    pub tier: Tier,
    /// The last-use tick (the LRU key within a tier: the oldest capture is
    /// evicted / restored first).
    pub use_tick: u64,
}

/// A retained prompt checkpoint whose materialized blob lives in KV-RAM
/// (GitHub #190): the budget half of the entry. What it matches and which
/// conversation it belongs to stay in [`crate::checkpoint::CheckpointPool`],
/// so an entry changes tier without changing identity.
#[derive(Debug, Clone)]
pub struct RetainedKvRamEntry {
    pub blob: RetainedBlob,
    /// The backend's name for the blob (the request that captured it).
    pub publisher: RequestId,
    /// The capturing request's class.
    pub owner: RequestClass,
    pub bytes: u64,
    /// Probation until a restore lands on it, protected after.
    pub tier: Tier,
    /// When its conversation last captured or claimed it.
    pub used_at: Instant,
    /// The scopes it is kept for (GitHub #1030).
    pub kept_for: Keepers,
    /// Requests that chose this blob and whose restore has not landed yet.
    /// A claimed entry is never discarded: the blob is the only copy of the
    /// state their first prefill job is about to be built on.
    claimants: u32,
    /// Discarded while claimed: out of every ranking, its bytes still held,
    /// released when the last claimant lets go.
    discarded: bool,
}

impl RetainedKvRamEntry {
    /// An entry fresh into KV-RAM: probation, unclaimed.
    pub fn new(
        blob: RetainedBlob,
        publisher: RequestId,
        owner: RequestClass,
        bytes: u64,
        used_at: Instant,
    ) -> Self {
        Self {
            blob,
            publisher,
            owner,
            bytes,
            tier: Tier::Probation,
            used_at,
            kept_for: Keepers::default(),
            claimants: 0,
            discarded: false,
        }
    }

    /// The requests that chose this blob and still hold it: their restore
    /// has not landed, nor have they let go (tests).
    pub fn claimants(&self) -> u32 {
        self.claimants
    }
}

/// Where a retained KV-RAM entry stands in the discard order: lowest first.
/// Class, then probation before protected, then least recently used — ADR
/// 0023's order, with an Interactive entry idle past the TTL ranked as an
/// Agent's probation entry (GitHub #190). One kept for an open scope comes
/// after all of them (GitHub #1030), so no retained newcomer displaces it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct RetainedRank {
    kept: bool,
    class: u8,
    tier: u8,
    used_at: Instant,
    blob: RetainedBlob,
}

/// One host-budget victim. Retained state is always selected before a live
/// suspended request, regardless of class or probation/protected status.
#[derive(Debug, Clone)]
pub enum KvRamVictim {
    Retained(RetainedKvRamEntry),
    Live(HostEntry),
}

/// Errors from capturing a lane into the host tier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostError {
    /// The snapshot's GDN position is not a resumable boundary (core-02: GDN
    /// state is resumable only at a checkpoint / frontier boundary — a
    /// mid-prefill snapshot is invalid for GDN layers).
    InvalidSnapshotPoint,
    /// The snapshot alone exceeds the tier's host-RAM byte budget (it can
    /// never be held, even alone).
    Oversized,
}

impl std::fmt::Display for HostError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HostError::InvalidSnapshotPoint => {
                write!(f, "the snapshot's GDN position is not a resumable boundary")
            }
            HostError::Oversized => {
                write!(f, "the snapshot alone exceeds the host tier's byte budget")
            }
        }
    }
}

impl std::error::Error for HostError {}

/// `Probation` ranks before `Protected` in the discard ordering (ADR 0023,
/// GitHub #127's secondary key — see the module-level doc).
fn tier_discard_rank(tier: Tier) -> u8 {
    match tier {
        Tier::Probation => 0,
        Tier::Protected => 1,
    }
}

/// True when `candidate` is the lower discard-value entry between
/// `candidate` and `incumbent` under the host tier's ordering (ADR 0023,
/// GitHub #127): request class first (Agent before Interactive — the same
/// [`RequestClass::eviction_rank`] GPU residency uses), then probation
/// before protected, then least-recently-used (`use_tick` ascending).
fn is_better_discard_victim(candidate: &HostEntry, incumbent: &HostEntry) -> bool {
    let candidate_rank = candidate.owner.eviction_rank();
    let incumbent_rank = incumbent.owner.eviction_rank();
    if candidate_rank != incumbent_rank {
        return candidate_rank < incumbent_rank;
    }
    let candidate_tier = tier_discard_rank(candidate.tier);
    let incumbent_tier = tier_discard_rank(incumbent.tier);
    if candidate_tier != incumbent_tier {
        return candidate_tier < incumbent_tier;
    }
    candidate.use_tick < incumbent.use_tick
}

/// The bounded host-RAM KV tier: holds evicted (suspended) request
/// snapshots in two tiers (probation → protected), discards its lowest-
/// value entries when full (class first, then probation before protected,
/// then LRU — ADR 0023, GitHub #127), and restores a snapshot to the GPU on
/// request.
pub struct HostTier {
    /// The host-RAM budget in bytes (P4-07, GitHub #125): the tier never
    /// holds more than this many bytes of snapshots — entries are evicted
    /// to keep it bounded.
    capacity_bytes: u64,
    /// Probation entries (LRU order: oldest capture at the front, evicted
    /// first).
    probation: Vec<HostEntry>,
    /// Protected entries (LRU order: oldest capture at the front, evicted
    /// after every probation entry).
    protected: Vec<HostEntry>,
    /// Retained prompt checkpoints spilled from the device (GitHub #190).
    retained: Vec<RetainedKvRamEntry>,
    /// [`DEFAULT_RETAINED_INTERACTIVE_TTL`] unless configured.
    interactive_ttl: Duration,
    /// The tier's current host-RAM usage, in bytes (the sum of every held
    /// entry's [`HostEntry::bytes`]).
    used_bytes: u64,
    /// Requests proven worth retaining (restored at least once): their next
    /// capture lands directly in the protected tier.
    promoted: HashSet<RequestId>,
    /// Entries on their way to KV-disk (spec vram-budget/03): still here and
    /// still charged until the file commits, but nobody's victim, never
    /// restored, never claimed -- the writer is reading their bytes.
    moving_live: HashSet<RequestId>,
    moving_retained: HashSet<RetainedBlob>,
    /// Live snapshots on their way in from the device, a window at a time
    /// (GitHub #309): their bytes charged from the move's start, no entry
    /// until the last window lands.
    landing: HashMap<RequestId, u64>,
    /// Entries on their way back to the device, a window at a time (GitHub
    /// #309): charged there already, so out of every ranking and never a
    /// victim -- the copies are reading their bytes -- until the move ends.
    restoring_live: HashSet<RequestId>,
}

impl HostTier {
    /// A host tier holding `capacity_bytes` of host-RAM snapshot budget
    /// (P4-07, GitHub #125). The tier never holds more than `capacity_bytes`
    /// bytes: entries are evicted (lowest discard value first — class, then
    /// tier, then LRU; ADR 0023, GitHub #127) to make room (bounded
    /// eviction — the tier does not grow without bound).
    pub fn new(capacity_bytes: u64) -> Self {
        Self {
            capacity_bytes,
            probation: Vec::new(),
            protected: Vec::new(),
            retained: Vec::new(),
            interactive_ttl: DEFAULT_RETAINED_INTERACTIVE_TTL,
            used_bytes: 0,
            promoted: HashSet::new(),
            moving_live: HashSet::new(),
            moving_retained: HashSet::new(),
            landing: HashMap::new(),
            restoring_live: HashSet::new(),
        }
    }

    /// `request`'s snapshot of `bytes` is on its way in from the device
    /// (GitHub #309): the bytes are KV-RAM's from now, the entry is
    /// [`Self::capture`]d once it has landed.
    pub fn begin_landing(&mut self, request: RequestId, bytes: u64) {
        if let Some(previous) = self.landing.insert(request, bytes) {
            self.used_bytes = self.used_bytes.saturating_sub(previous);
        }
        self.used_bytes += bytes;
    }

    /// The move in of `request`'s snapshot ended, whichever way it went: its
    /// bytes are given back, for the entry's [`Self::capture`] to take again
    /// when it landed.
    pub fn end_landing(&mut self, request: RequestId) {
        if let Some(bytes) = self.landing.remove(&request) {
            self.used_bytes = self.used_bytes.saturating_sub(bytes);
        }
    }

    /// `request`'s snapshot is on its way back to the device (GitHub #309):
    /// out of every ranking until [`Self::end_restore`].
    pub fn begin_restore(&mut self, request: RequestId) {
        self.restoring_live.insert(request);
    }

    /// The move of `request`'s snapshot back to the device ended.
    pub fn end_restore(&mut self, request: RequestId) {
        self.restoring_live.remove(&request);
    }

    /// `request`'s snapshot is on its way to KV-disk (spec vram-budget/03):
    /// out of every ranking and never restored until [`Self::end_move_live`].
    pub fn begin_move_live(&mut self, request: RequestId) {
        self.moving_live.insert(request);
    }

    /// The move of `request`'s snapshot ended, whichever way it went.
    pub fn end_move_live(&mut self, request: RequestId) {
        self.moving_live.remove(&request);
    }

    /// `blob` is on its way to KV-disk: out of every ranking, and not
    /// claimable, until [`Self::end_move_retained`].
    pub fn begin_move_retained(&mut self, blob: RetainedBlob) {
        self.moving_retained.insert(blob);
    }

    /// The move of `blob` ended, whichever way it went.
    pub fn end_move_retained(&mut self, blob: RetainedBlob) {
        self.moving_retained.remove(&blob);
    }

    /// Whether anything here is on its way out of KV-RAM -- to KV-disk, or
    /// back to the device (GitHub #309) -- and gives its bytes up when it
    /// lands.
    pub fn is_moving(&self) -> bool {
        !self.moving_live.is_empty() || !self.moving_retained.is_empty() || !self.restoring_live.is_empty()
    }

    /// The live snapshot `request` holds here, if it does.
    pub fn entry(&self, request: RequestId) -> Option<&HostEntry> {
        self.probation
            .iter()
            .chain(self.protected.iter())
            .find(|e| e.request == request)
    }

    /// Every live snapshot held here, in no particular order, with whether it
    /// is moving ([`Self::begin_move_live`]): on KV-RAM's ledger, on its way
    /// to KV-disk; on KV-disk's, on its way back to the device. ADR 0045:
    /// entries onto the device are taken in rank order, which is not this
    /// tier's discard order. One on its way back a window at a time
    /// ([`Self::begin_restore`], GitHub #309) is not listed: it is charged on
    /// the device already.
    pub fn live_entries(&self) -> impl Iterator<Item = (&HostEntry, bool)> {
        self.probation
            .iter()
            .chain(self.protected.iter())
            .filter(|e| !self.restoring_live.contains(&e.request))
            .map(|e| (e, self.moving_live.contains(&e.request)))
    }

    /// What making room for a live snapshot would give up first, without
    /// giving it up: [`Self::evict_for_live`]'s order -- retained state, then
    /// the lowest live entry -- for a caller that may move it rather than
    /// discard it (spec vram-budget/03).
    pub fn peek_for_live(&self, now: Instant) -> Option<KvRamVictim> {
        if let Some((_, pos)) = self.discardable(now).into_iter().next() {
            return Some(KvRamVictim::Retained(self.retained[pos].clone()));
        }
        self.victim().cloned().map(KvRamVictim::Live)
    }

    /// The tier's host-RAM budget, in bytes.
    pub fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes
    }

    /// The tier's current host-RAM usage, in bytes.
    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    /// The number of snapshots currently held (both tiers).
    pub fn entry_count(&self) -> usize {
        self.probation.len() + self.protected.len()
    }

    /// Whether the tier holds a snapshot for `request`.
    pub fn contains(&self, request: RequestId) -> bool {
        self.probation.iter().any(|e| e.request == request)
            || self.protected.iter().any(|e| e.request == request)
    }

    /// The lowest-value entry (the first to be discarded from host RAM):
    /// request class first (Agent before Interactive), then probation
    /// before protected, then least-recently-used (ADR 0023, GitHub #127).
    /// Peeks without removing.
    pub fn victim(&self) -> Option<&HostEntry> {
        let mut selected: Option<&HostEntry> = None;
        for entry in self
            .probation
            .iter()
            .chain(self.protected.iter())
            .filter(|e| !self.moving_live.contains(&e.request) && !self.restoring_live.contains(&e.request))
        {
            selected = match selected {
                None => Some(entry),
                Some(incumbent) if is_better_discard_victim(entry, incumbent) => Some(entry),
                _ => selected,
            };
        }
        selected
    }

    /// Capture a lane's state into the tier (GPU → host). Fails with
    /// [`HostError::InvalidSnapshotPoint`] when the snapshot's GDN position
    /// is not a resumable boundary (core-02), and
    /// [`HostError::Oversized`] when the snapshot alone exceeds the byte
    /// budget. On success the entry is placed in the **protected** tier
    /// when the request has been proven worth retaining (restored before),
    /// else in **probation**; entries are evicted (lowest discard value
    /// first — [`Self::victim`]'s ordering) to make room, keeping the tier
    /// within its budget.
    pub fn capture(&mut self, mut entry: HostEntry) -> Result<(), HostError> {
        // core-02: the GDN boundary invariant — a mid-prefill (non-
        // boundary) snapshot is invalid for GDN layers.
        if !entry.gdn.is_valid_snapshot_point(entry.gdn.position()) {
            return Err(HostError::InvalidSnapshotPoint);
        }
        // A snapshot that alone exceeds the tier can never be held.
        if entry.bytes > self.capacity_bytes {
            return Err(HostError::Oversized);
        }
        // A previously-restored request re-enters as protected (proven); a
        // fresh capture starts in probation.
        let tier = if self.promoted.contains(&entry.request) {
            Tier::Protected
        } else {
            Tier::Probation
        };
        // Make room: evict the lowest discard-value entries ([`Self::victim`]'s
        // ordering) until the new snapshot fits. An empty tier fits any
        // snapshot ≤ the budget, so the loop always terminates with room
        // available.
        while self.used_bytes + entry.bytes > self.capacity_bytes {
            // Unreachable (an empty tier fits a snapshot ≤ the budget);
            // guard against an infinite loop regardless.
            if self.evict_one().is_none() {
                return Err(HostError::Oversized);
            }
        }
        entry.tier = tier;
        let bytes = entry.bytes;
        match tier {
            Tier::Protected => self.protected.push(entry),
            Tier::Probation => self.probation.push(entry),
        }
        self.used_bytes += bytes;
        Ok(())
    }

    /// How long a retained Interactive entry keeps its class's priority.
    pub fn set_retained_interactive_ttl(&mut self, ttl: Duration) {
        self.interactive_ttl = ttl;
    }

    /// Retained checkpoints held, claimed or not.
    pub fn retained_count(&self) -> usize {
        self.retained.len()
    }

    /// The retained entry for `checkpoint`, if it is still ranked.
    pub fn retained(&self, blob: RetainedBlob) -> Option<&RetainedKvRamEntry> {
        if self.moving_retained.contains(&blob) {
            return None;
        }
        self.retained
            .iter()
            .find(|e| e.blob == blob && !e.discarded)
    }

    fn rank_of(&self, owner: RequestClass, tier: Tier, used_at: Instant, now: Instant) -> (u8, u8) {
        let expired = owner == RequestClass::Interactive
            && now.saturating_duration_since(used_at) >= self.interactive_ttl;
        if expired {
            (RequestClass::Agent.eviction_rank(), tier_discard_rank(Tier::Probation))
        } else {
            (owner.eviction_rank(), tier_discard_rank(tier))
        }
    }

    fn retained_rank(&self, entry: &RetainedKvRamEntry, now: Instant) -> RetainedRank {
        let (class, tier) = self.rank_of(entry.owner, entry.tier, entry.used_at, now);
        RetainedRank {
            kept: entry.kept_for.any(),
            class,
            tier,
            used_at: entry.used_at,
            blob: entry.blob,
        }
    }

    /// The retained entries that could be given up, lowest rank first.
    fn discardable(&self, now: Instant) -> Vec<(RetainedRank, usize)> {
        let mut ranked: Vec<(RetainedRank, usize)> = self
            .retained
            .iter()
            .enumerate()
            .filter(|(_, e)| e.claimants == 0 && !e.discarded && !self.moving_retained.contains(&e.blob))
            .map(|(pos, e)| (self.retained_rank(e, now), pos))
            .collect();
        ranked.sort();
        ranked
    }

    /// Which retained entries to discard so a spilled checkpoint of `bytes`,
    /// captured by `owner` and last used at `used_at`, fits — or `None` when
    /// it cannot (GitHub #190). Plans only; nothing changes.
    ///
    /// Only entries ranking **strictly below** the newcomer may go, so a spill
    /// never pushes out something the tier values more than what it brings: a
    /// subagent's checkpoint does not displace the main conversation's, and
    /// an entry nobody has come back to for longer than the TTL does not hold
    /// out against one that was just in use. Live snapshots are never
    /// candidates — a bet does not displace certain work.
    pub fn plan_retained_room(
        &self,
        bytes: u64,
        owner: RequestClass,
        used_at: Instant,
        now: Instant,
    ) -> Option<Vec<RetainedBlob>> {
        if bytes > self.capacity_bytes {
            return None;
        }
        let (class, tier) = self.rank_of(owner, Tier::Probation, used_at, now);
        let newcomer = RetainedRank {
            kept: false,
            class,
            tier,
            used_at,
            blob: RetainedBlob::Prefix(u64::MAX),
        };
        let mut free = self.capacity_bytes - self.used_bytes.min(self.capacity_bytes);
        let mut victims = Vec::new();
        for (rank, pos) in self.discardable(now) {
            if free >= bytes || rank >= newcomer {
                break;
            }
            free += self.retained[pos].bytes;
            victims.push(self.retained[pos].blob);
        }
        (free >= bytes).then_some(victims)
    }

    /// Which retained entries to give up so a **live** blob of `bytes` fits,
    /// lowest rank first, or `None` when even all of them would not make the
    /// room (spec vram-budget/03). Every retained entry ranks below live work
    /// (ADR 0023), so any of them may go; no live entry
    /// ever does. Plans only; nothing changes.
    pub fn plan_live_room(&self, bytes: u64, now: Instant) -> Option<Vec<RetainedBlob>> {
        if bytes > self.capacity_bytes {
            return None;
        }
        let mut free = self.capacity_bytes - self.used_bytes.min(self.capacity_bytes);
        let mut victims = Vec::new();
        for (_, pos) in self.discardable(now) {
            if free >= bytes {
                break;
            }
            free += self.retained[pos].bytes;
            victims.push(self.retained[pos].blob);
        }
        (free >= bytes).then_some(victims)
    }

    /// The retained entries a newcomer of `bytes`, captured by `owner` and
    /// last used at `used_at`, takes its room from, in the order it takes
    /// them (GitHub #213, #828): every entry ranking strictly below it, lowest
    /// first, or `None` when even all of them would not free the bytes.
    ///
    /// [`Self::plan_retained_room`] answers "which entries make `bytes`
    /// free", the first of these. The rest are for a caller that has the
    /// bytes and still no span to place the blob in: KV-RAM is one arena, so
    /// free bytes are not the whole question, and such a caller keeps taking
    /// the next until the backend says the blob fits. The bytes cannot answer
    /// that. Plans only; nothing changes.
    pub fn retained_room_order(
        &self,
        bytes: u64,
        owner: RequestClass,
        used_at: Instant,
        now: Instant,
    ) -> Option<Vec<RetainedBlob>> {
        if bytes > self.capacity_bytes {
            return None;
        }
        let (class, tier) = self.rank_of(owner, Tier::Probation, used_at, now);
        let newcomer = RetainedRank {
            kept: false,
            class,
            tier,
            used_at,
            blob: RetainedBlob::Prefix(u64::MAX),
        };
        let mut free = self.capacity_bytes - self.used_bytes.min(self.capacity_bytes);
        let mut order = Vec::new();
        for (rank, pos) in self.discardable(now) {
            if rank >= newcomer {
                break;
            }
            free = free.saturating_add(self.retained[pos].bytes);
            order.push(self.retained[pos].blob);
        }
        (free >= bytes).then_some(order)
    }

    /// Whether retained entry `blob` ranks below a newcomer captured by
    /// `owner` and last used at `used_at`, whatever the newcomer's own name,
    /// so stays below it once it is in (GitHub #918): by class, probation and
    /// use alone, the newcomer's order ([`Self::retained_room_order`]).
    /// `false` for an entry not ranked here.
    pub fn retained_ranks_below(&self, blob: RetainedBlob, owner: RequestClass, used_at: Instant, now: Instant) -> bool {
        let Some(entry) = self.retained(blob) else {
            return false;
        };
        let rank = self.retained_rank(entry, now);
        let (class, tier) = self.rank_of(owner, Tier::Probation, used_at, now);
        (rank.kept, rank.class, rank.tier, rank.used_at) < (false, class, tier, used_at)
    }

    /// The bytes of KV-RAM's budget no entry holds.
    pub fn free_bytes(&self) -> u64 {
        self.capacity_bytes.saturating_sub(self.used_bytes)
    }

    /// Admit a materialized retained checkpoint. The caller made room first
    /// ([`Self::plan_retained_room`]).
    pub fn capture_retained(&mut self, entry: RetainedKvRamEntry) -> Result<(), HostError> {
        if self.used_bytes.saturating_add(entry.bytes) > self.capacity_bytes {
            return Err(HostError::Oversized);
        }
        self.used_bytes += entry.bytes;
        self.retained.push(entry);
        Ok(())
    }

    /// Discard the lowest-ranked unclaimed retained checkpoint, never live
    /// work.
    pub fn evict_retained(&mut self, now: Instant) -> Option<RetainedKvRamEntry> {
        let (_, pos) = self.discardable(now).into_iter().next()?;
        let entry = self.retained.remove(pos);
        self.used_bytes = self.used_bytes.saturating_sub(entry.bytes);
        Some(entry)
    }

    /// Make room for a live snapshot: retained bets go before any suspended
    /// live request, then the existing class/tier/LRU ordering applies.
    pub fn evict_for_live(&mut self, now: Instant) -> Option<KvRamVictim> {
        if let Some(entry) = self.evict_retained(now) {
            return Some(KvRamVictim::Retained(entry));
        }
        self.evict_one().map(KvRamVictim::Live)
    }

    /// Keep `blob`, if it is held here, for `scope` (GitHub #1030).
    pub fn keep_for(&mut self, blob: RetainedBlob, scope: &KeptFor) {
        if let Some(entry) = self.retained.iter_mut().find(|e| e.blob == blob) {
            entry.kept_for.add(scope);
        }
    }

    /// Whom `blob` is kept for (GitHub #1030); nobody where it is not held.
    pub fn keepers(&self, blob: RetainedBlob) -> Keepers {
        self.retained.iter().find(|e| e.blob == blob).map(|e| e.kept_for.clone()).unwrap_or_default()
    }

    /// The conversation or burst behind `blob` used its device copy until
    /// `used_at` (GitHub #190): a prefix given back to KV-RAM that already had
    /// a blob there ranks by its latest use, not by when it was spilled.
    pub fn refresh_retained(&mut self, blob: RetainedBlob, used_at: Instant) {
        if let Some(entry) = self.retained.iter_mut().find(|e| e.blob == blob && !e.discarded) {
            entry.used_at = entry.used_at.max(used_at);
        }
    }

    /// A request chose `checkpoint` to restore from: hold it until the
    /// restore lands or the request lets go. `false` when it is not held.
    pub fn claim_retained(&mut self, blob: RetainedBlob) -> bool {
        if self.moving_retained.contains(&blob) {
            return false;
        }
        let Some(entry) = self
            .retained
            .iter_mut()
            .find(|e| e.blob == blob && !e.discarded)
        else {
            return false;
        };
        entry.claimants += 1;
        true
    }

    /// A claimant let go of `checkpoint`, and `restored_at` says whether its
    /// restore landed. A landed restore is the proof two-tier eviction waits
    /// for: the entry moves to protected and its idle time starts again.
    ///
    /// Returns the entry when this was the last claimant of one discarded
    /// while claimed — its blob is the caller's to release now.
    pub fn release_retained_claim(
        &mut self,
        blob: RetainedBlob,
        restored_at: Option<Instant>,
    ) -> Option<RetainedKvRamEntry> {
        let pos = self.retained.iter().position(|e| e.blob == blob)?;
        let entry = &mut self.retained[pos];
        entry.claimants = entry.claimants.saturating_sub(1);
        if let Some(at) = restored_at
            && !entry.discarded
        {
            entry.tier = Tier::Protected;
            entry.used_at = at;
        }
        if !(entry.discarded && entry.claimants == 0) {
            return None;
        }
        let entry = self.retained.remove(pos);
        self.used_bytes = self.used_bytes.saturating_sub(entry.bytes);
        Some(entry)
    }

    /// Discard `checkpoint` (its lineage superseded it, or the scheduler gave
    /// it up). Returns the entry when its blob can go now; a claimed one is
    /// marked instead and handed back by [`Self::release_retained_claim`].
    pub fn discard_retained(&mut self, blob: RetainedBlob) -> Option<RetainedKvRamEntry> {
        let pos = self.retained.iter().position(|e| e.blob == blob)?;
        if self.retained[pos].claimants > 0 {
            self.retained[pos].discarded = true;
            return None;
        }
        let entry = self.retained.remove(pos);
        self.used_bytes = self.used_bytes.saturating_sub(entry.bytes);
        Some(entry)
    }

    /// Discard the lowest-value entry (host RAM → discard): [`Self::victim`]'s
    /// ordering (class, then probation before protected, then LRU). The
    /// discarded entry's warmed KV is lost (the request re-prefills later).
    /// Returns the discarded entry, or `None` when the tier is empty.
    pub fn evict_one(&mut self) -> Option<HostEntry> {
        let request = self.victim()?.request;
        self.remove(request)
    }

    /// Restore a request from the tier (host RAM → GPU). Removes its
    /// snapshot, records it as proven worth retaining (its next capture
    /// lands in the protected tier), and returns the snapshot (the caller
    /// re-charges the GPU pool and re-acquires a lane). Returns `None` when
    /// the request is not in the tier.
    pub fn restore(&mut self, request: RequestId) -> Option<HostEntry> {
        let entry = self.remove(request)?;
        // A restored request has proven its value: its next snapshot is
        // protected (evicted last).
        self.promoted.insert(request);
        Some(entry)
    }

    /// Discard a specific request's snapshot without promoting it (P4-07,
    /// GitHub #125): the scheduler's fallback when a physical restore
    /// attempt fails (a corrupt/foreign blob, or a leaf-level error) — the
    /// snapshot is dropped from the tier exactly as [`HostTier::evict_one`]
    /// would drop it, and the request falls back to re-prefilling. Returns
    /// the discarded entry, or `None` when `request` is not in the tier.
    pub fn discard_request(&mut self, request: RequestId) -> Option<HostEntry> {
        self.remove(request)
    }

    /// Remove a request's snapshot from whichever tier holds it, updating
    /// the usage accounting. Returns the removed entry, or `None` when the
    /// request is not in the tier.
    fn remove(&mut self, request: RequestId) -> Option<HostEntry> {
        if let Some(i) = self.probation.iter().position(|e| e.request == request) {
            let entry = self.probation.remove(i);
            self.used_bytes = self.used_bytes.saturating_sub(entry.bytes);
            return Some(entry);
        }
        if let Some(i) = self.protected.iter().position(|e| e.request == request) {
            let entry = self.protected.remove(i);
            self.used_bytes = self.used_bytes.saturating_sub(entry.bytes);
            return Some(entry);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gdn::GdnState;

    /// A GDN state resumable at `position` (a recorded boundary): a valid
    /// snapshot point. Position 0 is always a boundary.
    fn gdn_boundary(position: usize) -> GdnState {
        let mut gdn = GdnState::new();
        gdn.checkpoint(position);
        gdn
    }

    /// A GDN state mid-prefill (position not a boundary): an *invalid*
    /// snapshot point (a mid-prefill snapshot is invalid for GDN layers).
    fn gdn_mid_prefill(position: usize) -> GdnState {
        let mut gdn = GdnState::new();
        gdn.advance(position); // moves forward without recording a boundary
        gdn
    }

    fn entry(request: u64, bytes: u64, gdn: GdnState, tick: u64) -> HostEntry {
        HostEntry {
            request,
            resume_phase: ResumePhase::Running,
            lane: Some(0),
            owner: RequestClass::Agent,
            pages: 1, // GPU-pool accounting, unrelated to this tier's byte budget
            bytes,
            tokens: 0,
            prefill_progress: 0,
            remaining_work: 8,
            gdn,
            tier: Tier::Probation,
            use_tick: tick,
        }
    }

    #[test]
    fn fresh_snapshots_start_in_probation() {
        let mut tier = HostTier::new(100);
        tier.capture(entry(1, 10, gdn_boundary(0), 0)).unwrap();
        tier.capture(entry(2, 10, gdn_boundary(0), 1)).unwrap();
        assert_eq!(tier.entry_count(), 2);
        // Both are probation (never restored): the victim is the oldest
        // capture (LRU).
        assert_eq!(tier.victim().unwrap().request, 1);
        assert_eq!(tier.used_bytes(), 20);
    }

    #[test]
    fn gdn_mid_prefill_snapshot_is_rejected() {
        let mut tier = HostTier::new(100);
        // A mid-prefill snapshot (position not a boundary) must be rejected
        // (core-02: a mid-prefill snapshot is invalid for GDN layers).
        let e = entry(1, 10, gdn_mid_prefill(128), 0);
        assert_eq!(tier.capture(e), Err(HostError::InvalidSnapshotPoint));
        assert_eq!(
            tier.entry_count(),
            0,
            "a mid-prefill snapshot is not stored"
        );
    }

    #[test]
    fn gdn_boundary_snapshot_is_accepted() {
        let mut tier = HostTier::new(100);
        // A snapshot at a recorded boundary is valid.
        tier.capture(entry(1, 10, gdn_boundary(512), 0)).unwrap();
        assert_eq!(tier.entry_count(), 1);
        assert!(tier.contains(1));
    }

    #[test]
    fn two_tier_eviction_probation_before_protected() {
        // A 30-byte tier with 20-byte snapshots: only one fits at a time.
        let mut tier = HostTier::new(30);
        tier.capture(entry(1, 20, gdn_boundary(0), 0)).unwrap(); // probation
        tier.capture(entry(2, 20, gdn_boundary(0), 1)).unwrap(); // evicts 1 (probation LRU)
        assert_eq!(
            tier.entry_count(),
            1,
            "only one 20-byte snapshot fits a 30-byte tier"
        );
        assert_eq!(tier.victim().unwrap().request, 2);
        // Promote request 2 (restore, so its next capture is protected).
        tier.restore(2).unwrap();
        tier.capture(entry(2, 20, gdn_boundary(0), 2)).unwrap(); // protected (proven)
        // A new probation 20-byte snapshot cannot coexist with the
        // protected 20-byte snapshot (30 < 40): the protected entry is
        // evicted as a last resort.
        tier.capture(entry(3, 20, gdn_boundary(0), 3)).unwrap();
        assert_eq!(tier.entry_count(), 1);
        assert_eq!(
            tier.victim().unwrap().request,
            3,
            "the probation entry is the victim (the protected entry was evicted last)"
        );
    }

    #[test]
    fn evict_one_drops_probation_before_protected() {
        let mut tier = HostTier::new(100);
        tier.capture(entry(1, 10, gdn_boundary(0), 0)).unwrap(); // probation
        tier.restore(1).unwrap(); // promote: next capture is protected
        tier.capture(entry(1, 10, gdn_boundary(0), 1)).unwrap(); // protected
        tier.capture(entry(2, 10, gdn_boundary(0), 2)).unwrap(); // probation
        // Two entries: 1 (protected) + 2 (probation). Evicting one drops
        // the probation entry (2) first.
        let evicted = tier.evict_one().unwrap();
        assert_eq!(evicted.request, 2, "probation is evicted before protected");
        assert_eq!(tier.entry_count(), 1);
        assert_eq!(
            tier.victim().unwrap().request,
            1,
            "the protected entry remains"
        );
    }

    #[test]
    fn usage_is_bounded_by_capacity() {
        // A 40-byte tier with 10-byte snapshots: at most 4 fit. The tier
        // evicts (probation LRU) to stay within the budget — it never
        // exceeds `capacity_bytes`.
        let mut tier = HostTier::new(40);
        for i in 0..10u64 {
            tier.capture(entry(i, 10, gdn_boundary(0), i)).unwrap();
            assert!(
                tier.used_bytes() <= tier.capacity_bytes(),
                "the tier must never exceed its budget (used {} > {})",
                tier.used_bytes(),
                tier.capacity_bytes()
            );
        }
        assert_eq!(
            tier.used_bytes(),
            40,
            "the tier holds exactly its budget worth of bytes"
        );
        assert_eq!(
            tier.entry_count(),
            4,
            "only four 10-byte snapshots fit a 40-byte tier"
        );
    }

    #[test]
    fn an_oversized_snapshot_is_rejected() {
        let mut tier = HostTier::new(10);
        // A 20-byte snapshot exceeds the 10-byte budget: it can never be
        // held.
        assert_eq!(
            tier.capture(entry(1, 20, gdn_boundary(0), 0)),
            Err(HostError::Oversized)
        );
        assert_eq!(tier.entry_count(), 0);
    }

    #[test]
    fn restore_returns_the_snapshot_and_promotes() {
        let mut tier = HostTier::new(100);
        tier.capture(entry(1, 10, gdn_boundary(0), 0)).unwrap();
        let snap = tier.restore(1).unwrap();
        assert_eq!(snap.request, 1);
        assert!(!tier.contains(1), "a restored request leaves the tier");
        // A restored request is promoted: its next capture is protected.
        tier.capture(entry(1, 10, gdn_boundary(0), 1)).unwrap();
        assert_eq!(
            tier.victim().unwrap().tier,
            Tier::Protected,
            "a proven request's snapshot is protected"
        );
        // Restoring a request not in the tier returns None.
        assert!(tier.restore(99).is_none());
    }

    #[test]
    fn a_half_prefilled_entry_carries_its_resume_phase_and_progress() {
        // P4-07, GitHub #125: a half-prefilled (Prefilling) eviction holds
        // no lane and must resume chunking from its snapshotted progress,
        // not from zero.
        let mut tier = HostTier::new(100);
        let half_prefilled = HostEntry {
            resume_phase: ResumePhase::Prefilling,
            lane: None,
            prefill_progress: 384,
            ..entry(1, 10, gdn_boundary(384), 0)
        };
        tier.capture(half_prefilled).unwrap();
        let snap = tier.restore(1).unwrap();
        assert_eq!(snap.resume_phase, ResumePhase::Prefilling);
        assert_eq!(snap.lane, None);
        assert_eq!(
            snap.prefill_progress, 384,
            "resumes from the snapshotted chunk boundary, not from zero"
        );
    }

    #[test]
    fn discard_request_removes_without_promoting() {
        // P4-07, GitHub #125: the scheduler's fallback when a physical
        // restore fails — the snapshot leaves the tier but the request is
        // never marked "proven" (it did not actually resume).
        let mut tier = HostTier::new(100);
        tier.capture(entry(1, 10, gdn_boundary(0), 0)).unwrap();
        let discarded = tier.discard_request(1).unwrap();
        assert_eq!(discarded.request, 1);
        assert!(!tier.contains(1));
        assert_eq!(tier.used_bytes(), 0);
        // Not promoted: a fresh capture lands back in probation.
        tier.capture(entry(1, 10, gdn_boundary(0), 1)).unwrap();
        assert_eq!(tier.victim().unwrap().tier, Tier::Probation);
        // Discarding a request not in the tier returns None.
        assert!(tier.discard_request(99).is_none());
    }

    // ── ADR 0023 / GitHub #127: class-first discard ordering ───────────

    #[test]
    fn an_interactive_snapshot_in_probation_outlives_an_agent_snapshot_in_protected() {
        // The asymmetry test ADR 0023 calls out by name: on the host tier
        // nothing is being served, so class outranks tier — the opposite
        // of the GPU, where protection outranks class.
        let mut tier = HostTier::new(100);
        // Agent request 1: capture, restore (promotes it), re-capture —
        // lands in protected.
        tier.capture(entry(1, 10, gdn_boundary(0), 0)).unwrap();
        tier.restore(1).unwrap();
        tier.capture(entry(1, 10, gdn_boundary(0), 1)).unwrap();
        assert_eq!(
            tier.victim().unwrap().tier,
            Tier::Protected,
            "sanity: request 1 (Agent) is protected"
        );

        // Interactive request 2: a fresh capture — lands in probation, and
        // is captured *after* request 1, so it is also the more-recently-
        // used entry (never mind LRU, class alone must decide this).
        tier.capture(HostEntry {
            owner: RequestClass::Interactive,
            ..entry(2, 10, gdn_boundary(0), 2)
        })
        .unwrap();

        assert_eq!(
            tier.victim().unwrap().request,
            1,
            "the protected Agent snapshot is discarded first: class outranks tier"
        );
    }

    #[test]
    fn a_protected_lane_is_not_evicted_ahead_of_an_unprotected_lower_class() {
        // AC: a protected lane mid-stream is not evicted ahead of an
        // unprotected one of a lower class — the mirror of the asymmetry
        // test, phrased from the protected entry's side.
        let mut tier = HostTier::new(100);
        tier.capture(HostEntry {
            owner: RequestClass::Interactive,
            ..entry(1, 10, gdn_boundary(0), 0)
        })
        .unwrap();
        tier.restore(1).unwrap();
        tier.capture(HostEntry {
            owner: RequestClass::Interactive,
            ..entry(1, 10, gdn_boundary(0), 1)
        })
        .unwrap(); // protected Interactive
        tier.capture(entry(2, 10, gdn_boundary(0), 2)).unwrap(); // probation Agent (default)

        assert_eq!(
            tier.victim().unwrap().request,
            2,
            "the probation Agent snapshot is the victim; the protected Interactive one is not evicted ahead of it"
        );
    }

    #[test]
    fn a_single_class_workload_reproduces_probation_before_protected() {
        // AC: with every request defaulting to `Interactive` (no tags in
        // play), the ordering reproduces today's (pre-#127) behavior
        // exactly — class ties collapse to tier, then LRU. Exercised here
        // with `Interactive` (the wire default) rather than the `entry()`
        // helper's `Agent`, mirroring `two_tier_eviction_probation_before_protected`.
        let mut tier = HostTier::new(30);
        let interactive = |id, tick| HostEntry {
            owner: RequestClass::Interactive,
            ..entry(id, 20, gdn_boundary(0), tick)
        };
        tier.capture(interactive(1, 0)).unwrap();
        tier.capture(interactive(2, 1)).unwrap(); // evicts 1 (probation LRU)
        assert_eq!(tier.entry_count(), 1);
        assert_eq!(tier.victim().unwrap().request, 2);
        tier.restore(2).unwrap();
        tier.capture(interactive(2, 2)).unwrap(); // protected (proven)
        tier.capture(interactive(3, 3)).unwrap(); // probation
        assert_eq!(tier.entry_count(), 1);
        assert_eq!(
            tier.victim().unwrap().request,
            3,
            "same class throughout: the probation entry is the victim, exactly as before #127"
        );
    }

    fn ck(id: CheckpointId) -> RetainedBlob {
        RetainedBlob::Checkpoint(id)
    }

    fn retained_entry(checkpoint: CheckpointId, owner: RequestClass, bytes: u64, at: Instant) -> RetainedKvRamEntry {
        RetainedKvRamEntry::new(ck(checkpoint), checkpoint * 10, owner, bytes, at)
    }

    #[test]
    fn retained_state_is_discarded_before_a_live_interactive_snapshot() {
        let now = Instant::now();
        let mut tier = HostTier::new(20);
        tier.capture(HostEntry {
            owner: RequestClass::Interactive,
            ..entry(1, 10, gdn_boundary(0), 1)
        })
        .unwrap();
        tier.capture_retained(retained_entry(7, RequestClass::Agent, 10, now))
            .unwrap();

        assert!(matches!(
            tier.evict_for_live(now),
            Some(KvRamVictim::Retained(entry)) if entry.blob == ck(7)
        ));
        assert!(tier.contains(1), "certain live work outlives retained state");
    }

    /// GitHub #1030: what is kept for an open scope is displaced by no other
    /// retained state, goes last of it for live work, and ranks by its class
    /// again once that scope closed.
    #[test]
    fn a_kept_blob_is_given_up_after_every_other_retained_one_until_its_scope_closes() {
        let now = Instant::now();
        let later = now + Duration::from_millis(1);
        let mut tier = HostTier::new(20);
        tier.capture_retained(retained_entry(1, RequestClass::Agent, 10, now)).unwrap();
        tier.capture_retained(retained_entry(2, RequestClass::Interactive, 10, now)).unwrap();
        let scope = crate::kept::KeptScope::new();
        tier.keep_for(ck(1), &scope.kept_for());

        let room = |tier: &HostTier, bytes| tier.plan_retained_room(bytes, RequestClass::Interactive, later, later);
        assert_eq!((room(&tier, 10), room(&tier, 20)), (Some(vec![ck(2)]), None));
        assert!(!tier.retained_ranks_below(ck(1), RequestClass::Interactive, later, later));
        assert_eq!(tier.plan_live_room(20, later), Some(vec![ck(2), ck(1)]));
        drop(scope);
        assert_eq!(room(&tier, 20), Some(vec![ck(1), ck(2)]));
    }

    #[test]
    fn retained_discard_order_is_class_then_tier_then_lru() {
        let now = Instant::now();
        let mut host = HostTier::new(40);
        host.capture_retained(retained_entry(1, RequestClass::Interactive, 10, now))
            .unwrap();
        host.capture_retained(retained_entry(2, RequestClass::Agent, 10, now))
            .unwrap();
        assert!(host.claim_retained(ck(2)));
        assert!(host.release_retained_claim(ck(2), Some(now)).is_none(), "promote the agent entry");
        assert_eq!(host.retained(ck(2)).unwrap().tier, Tier::Protected);
        assert_eq!(
            host.evict_retained(now).unwrap().blob,
            ck(2),
            "class outranks both the agent entry's protected tier and its newer use"
        );
    }

    #[test]
    fn an_interactive_entry_idle_past_the_ttl_ranks_as_an_agent_probation_entry() {
        let start = Instant::now();
        let mut host = HostTier::new(40);
        host.set_retained_interactive_ttl(Duration::from_secs(300));
        host.capture_retained(retained_entry(1, RequestClass::Interactive, 10, start))
            .unwrap();
        assert!(host.claim_retained(ck(1)));
        host.release_retained_claim(ck(1), Some(start));
        host.capture_retained(retained_entry(2, RequestClass::Agent, 10, start + Duration::from_secs(10)))
            .unwrap();

        let fresh = start + Duration::from_secs(299);
        assert_eq!(
            host.plan_retained_room(40, RequestClass::Agent, fresh, fresh),
            None,
            "inside the TTL the protected Interactive entry outranks an Agent newcomer"
        );

        let stale = start + Duration::from_secs(300);
        assert_eq!(
            host.plan_retained_room(30, RequestClass::Agent, stale, stale),
            Some(vec![ck(1)]),
            "past it, the idle Interactive entry goes first — even protected, even \
             before the Agent entry used after it"
        );
    }

    #[test]
    fn a_spill_only_displaces_entries_ranking_below_it() {
        let now = Instant::now();
        let later = now + Duration::from_secs(1);
        let mut host = HostTier::new(30);
        host.capture_retained(retained_entry(1, RequestClass::Agent, 10, now))
            .unwrap();
        host.capture_retained(retained_entry(2, RequestClass::Interactive, 10, now))
            .unwrap();
        host.capture_retained(retained_entry(3, RequestClass::Interactive, 10, later))
            .unwrap();

        assert_eq!(
            host.plan_retained_room(10, RequestClass::Agent, later, later),
            Some(vec![ck(1)]),
            "an Agent newcomer displaces the older Agent entry"
        );
        assert_eq!(
            host.plan_retained_room(20, RequestClass::Agent, later, later),
            None,
            "and never the main conversation's, even when that is the only way to fit"
        );
        assert_eq!(
            host.plan_retained_room(20, RequestClass::Interactive, later, later),
            Some(vec![ck(1), ck(2)]),
            "an Interactive newcomer displaces the Agent entry, then the older Interactive one"
        );
        assert_eq!(
            host.plan_retained_room(40, RequestClass::Interactive, later, later),
            None,
            "a blob larger than the whole budget never fits"
        );
        assert_eq!(host.retained_count(), 3, "planning changes nothing");
        assert_eq!(host.used_bytes(), 30);
    }

    #[test]
    fn a_claimed_entry_outlives_its_discard_until_the_claim_lets_go() {
        let now = Instant::now();
        let mut host = HostTier::new(20);
        host.capture_retained(retained_entry(1, RequestClass::Agent, 10, now))
            .unwrap();
        assert!(host.claim_retained(ck(1)));

        assert!(host.evict_retained(now).is_none(), "a claimed blob is not a victim");
        assert_eq!(
            host.plan_retained_room(20, RequestClass::Interactive, now, now),
            None,
            "nor room a spill may plan on"
        );
        assert!(host.discard_retained(ck(1)).is_none(), "a discard waits for the claim");
        assert!(host.retained(ck(1)).is_none(), "but the entry is out of every ranking");
        assert_eq!(host.used_bytes(), 10, "and its blob is still held");

        let released = host.release_retained_claim(ck(1), Some(now));
        assert_eq!(released.map(|e| e.blob), Some(ck(1)), "the last claimant releases it");
        assert_eq!(host.used_bytes(), 0);
        assert_eq!(host.retained_count(), 0);
    }

    // ── GitHub #309: moves through KV-RAM a window at a time ────────────────

    #[test]
    fn a_landing_holds_its_bytes_until_it_ends_and_capture_takes_them_back() {
        let mut host = HostTier::new(10);
        host.capture(entry(1, 4, gdn_boundary(0), 1)).unwrap();
        host.begin_landing(2, 6);
        assert_eq!(host.used_bytes(), 10, "the landing's bytes are KV-RAM's from its start");
        assert!(!host.contains(2), "with no entry until it has landed");
        assert_eq!(host.plan_live_room(1, Instant::now()), None, "and room no one else may take");
        // It landed: the bytes are handed to its entry, nothing given up.
        host.end_landing(2);
        assert_eq!(host.used_bytes(), 4);
        host.capture(entry(2, 6, gdn_boundary(0), 2)).unwrap();
        assert_eq!(host.used_bytes(), 10);
        assert_eq!(host.entry_count(), 2, "nothing was discarded to make the room");
        // One that did not land gives its bytes back, once.
        host.begin_landing(3, 5);
        host.end_landing(3);
        host.end_landing(3);
        assert_eq!(host.used_bytes(), 10);
    }

    #[test]
    fn an_entry_on_its_way_back_is_nobodys_victim_and_not_waiting_to_come_back() {
        let mut host = HostTier::new(10);
        host.capture(entry(1, 4, gdn_boundary(0), 1)).unwrap();
        host.capture(entry(2, 4, gdn_boundary(0), 2)).unwrap();
        assert!(!host.is_moving());
        host.begin_restore(1);
        assert!(host.is_moving(), "its bytes come back when it lands");
        assert_eq!(host.victim().map(|e| e.request), Some(2), "the restoring entry is passed over");
        let waiting: Vec<u64> = host.live_entries().map(|(e, _)| e.request).collect();
        assert_eq!(waiting, vec![2], "it is charged on the device already");
        assert!(host.entry(1).is_some(), "and still here, its bytes held");
        assert_eq!(host.used_bytes(), 8);
        host.end_restore(1);
        assert!(!host.is_moving());
        assert_eq!(host.restore(1).map(|e| e.request), Some(1));
        assert_eq!(host.used_bytes(), 4);
    }
}
