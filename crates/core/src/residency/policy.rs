//! The **policy model**: expert residency's replacement policy as a pure,
//! trace-driven CPU model. Fed one layer step at a time — which experts the
//! router selected, and optionally the next layer's lookahead ranking — it
//! decides, exactly and deterministically, what hits, what misses, what is
//! evicted and what is prefetched. The GPU implementation is tested against
//! it: on the same trace, its hit/miss sequence must equal this model's
//! (spec flash-next/03, acceptance 4).
//!
//! # The contract, step by step
//!
//! A **layer step** is one layer's MoE for one decode round or one prefill
//! chunk. The model's **logical clock** advances by one per step, and every
//! projection the step touches is stamped with it. A step:
//!
//! 1. drops whatever the staging ring held for any layer but this one;
//! 2. takes the union of its selected experts, both projections of each;
//! 3. **hits** every selected projection resident in a class pool (stamping
//!    it, which is the LRU refresh) or staged for this layer by the previous
//!    step's prefill lookahead;
//! 4. admits every other selected projection — a **miss** — in canonical key
//!    order ([`ProjectionId`]'s derived order):
//!    - *decode*: a free slot of its class, else the class's **victim**;
//!    - *prefill* (scan-resistant, owner 2026-10-04): a free slot of its
//!      class, else the **staging ring**. A staged projection is never an
//!      entry of the pool, so a prefill evicts nothing;
//! 5. with a lookahead, takes the first `prefetch_width` experts of each
//!    lane's ranking for the next layer (`prefill_prefetch_width` for a
//!    prefill), both projections of each — the
//!    **candidates**, in **rank order**: every lane's first expert, then
//!    every lane's second, …, gate/up before down, a repeat kept where it
//!    first appears — skips what is resident or staged, and admits the rest
//!    in that order the same way, except that a decode prefetch is
//!    **dropped**, not an error, when no victim is available or when it
//!    would take the step's prefetches past its [`PrefetchBudget`], which
//!    grows with the step's lookahead rows (the walk then goes on down the
//!    rank for one that fits; decode only — a prefill streams its
//!    lookahead whole);
//! 6. releases this layer's staged projections: the expert kernel has run.
//!
//! **Victim:** of a class's resident projections not stamped by the current
//! step, the one with the smallest `(stamp, key)`. Everything the current
//! step stamped — its hits, its misses, its prefetches — is **pinned** until
//! the step ends, so a step never evicts what its own kernel reads. That
//! makes a step's victims order-independent: the `k` victims of a class are
//! its `k` smallest unpinned `(stamp, key)` pairs, however the misses are
//! walked.
//!
//! A decode step whose class cannot hold its selection — more misses than
//! free plus unpinned slots — is refused whole with
//! [`StepError::NoEvictableSlot`], before anything changes. The plan sizes
//! every pool so that this cannot happen (see `plan`).
//!
//! **A prefetched projection is an ordinary entry** stamped at its arrival
//! (the step that issued it). Its first use is a hit and counts as
//! *prefetch used*; a wrong prefetch costs one eviction and nothing more.
//!
//! **Prefetch width is in experts**, each bringing both projections: the
//! router ranks experts, and the study's recall figures (62/77/81% at
//! 10/16/20) are per expert.
//!
//! **Warm start** ([`ResidencyModel::warm_start`]) fills each pool from a
//! hottest-first list before the first step; the hottest gets the most
//! recent stamp, so the least hot is evicted first.
//!
//! **The pinned hot set** ([`ResidencyModel::pin`], GitHub #329 item 12): a
//! load may keep some projections in VRAM for its whole life, each in a slot
//! of its class's pool past the LRU's `capacity`. A pinned projection is a
//! hit whenever it is selected (counted as one) and nothing else: it is
//! never stamped, evicted, prefetched or staged, takes none of its class's
//! capacity, and the warm start skips it. The LRU around the pins decides
//! exactly what it would decide for a trace with the pinned experts taken out
//! of every selection and, after the cut to the lookahead width, out of
//! every lookahead ranking. Not the pin a step puts on what it stamped, which
//! lasts until the step ends.
//!
//! **Rebalancing** ([`ResidencyModel::set_rebalance`], off unless set): the
//! pools' split follows the decode traffic across classes at run time. The
//! split the plan makes at load is one LRU over calibration traffic; a text
//! whose routing leans on one class (a JSON array on the K = 2 experts)
//! misses there while other pools idle. Each class's LRU slots are cut into
//! **extents** of about `extent_bytes` (whole slots of the class), and an
//! extent moves toward the class whose demand misses it would save the most
//! bytes of, the marginal miss cost per byte:
//!
//! - every projection a decode step evicts (or a rebalance does) becomes
//!   its class's **ghost**, stamped with the class's eviction count, until it
//!   is admitted again (to a slot or the staging ring); a decode step's
//!   demand miss on a ghost evicted fewer than an extent's slots of its
//!   class ago (the **window**) is a **ghost hit**: a miss one more extent
//!   would have saved. A class's **cost** is its ghost hits since the last
//!   check times its slot bytes;
//! - every `period_rounds`-th decode round (a decode step of layer 0 whose
//!   experts are in the catalog, counted before it classifies, whatever it
//!   then does) is a check, which clears the ghost hits and moves at most
//!   one extent: to the **recipient**, the class of the largest cost among
//!   those of a cost above 0 that hold fewer slots than they have projections
//!   outside the pinned hot set; from the **donor**, the class of the
//!   smallest cost among the others that can give an extent and keep
//!   `min_slots` (ties to the lower class, both ways); of the donor's
//!   extents, the one giving the recipient the most slots, then the one of
//!   fewest slots, then of fewest bytes. It moves only when the recipient's
//!   cost is above the donor's and at least `ratio_permille` / 1000 times it,
//!   and at least `min_gain_permille` / 1000 of the extent's bytes (the
//!   **floor**: without it one ghost hit against an idle donor moves an
//!   extent). A class may start with more slots than it has projections outside the
//!   pinned hot set (pools set larger than that, whose spare slots never
//!   fill): it is never the recipient while it holds at least that many, and
//!   it gives like any other class;
//! - the donor's capacity drops by the extent's slots and its oldest
//!   projections, by `(stamp, key)`, are evicted until it fits (into the
//!   step's `evictions`); the recipient gains `extent bytes / slot bytes`
//!   free slots, no more than it has projections to hold. The pools' bytes
//!   never change: the extent is the same memory under another class.
//!
//! The ghost hits count demand misses alone, by their bytes: a K = 2 gate/up
//! miss the lookahead would have prefetched anyway costs nothing on the
//! critical path, so an LRU-age rule, which counts it, moved too many slots
//! there (`expert_residency_rebalance.rs`). Off, every pool keeps the plan's
//! slots for the life of the model, as before rebalancing existed.
//!
//! **Lending** ([`ResidencyModel::set_lend`], off unless set): memory only a
//! prefill uses, the prefill staging ring, is lent to the LRU while no prefill
//! runs and handed back before one does. The load cuts it into LRU slots per
//! class ([`Lend`]: the slots the plan's split would add were the cache that
//! many bytes larger, [`lend_slots`](super::lend::lend_slots)):
//!
//! - [`ResidencyModel::lend`] gives each class its lent slots, no more than
//!   it has projections outside the pinned hot set to fill. The new slots are
//!   free, so the next misses take them before any victim;
//! - [`ResidencyModel::hand_back`], the **hand-back**, takes them back: each
//!   class's capacity drops by the slots it was lent, and its oldest
//!   projections by `(stamp, key)` are evicted until the rest fit. The coldest
//!   go, wherever they sit (the device copies the survivors out of the lent
//!   memory), so what stays is what a cache that never lent would hold, for
//!   an LRU alone exactly. Its evictions are no class's ghosts: the class did not
//!   ask to lose those slots;
//! - a prefill step while lent is refused ([`StepError::PrefillWhileLent`])
//!   before anything changes: the caller hands back first, so a prefill (and
//!   an image encode) finds the ring as it would with no lending;
//! - with rebalancing, a lent slot never moves between classes: a donor gives
//!   its own extents only and keeps `min_slots` of its own slots, so a
//!   hand-back never takes a class below its minimum by a rebalance (a class
//!   whose own slots are below it gives none);
//! - GitHub #934 (ADR 0113): the solo read's loan, the scratch a solo width
//!   wider than the chunk adds ([`ResidencyModel::set_solo_lend`]), is lent
//!   and handed back the same way on its own ([`ResidencyModel::lend_solo`],
//!   [`ResidencyModel::hand_back_solo`]): the ring's hand-back leaves it lent,
//!   and the two share a class's room to fill, the one lent first first.
//!   GitHub #1016: its own slots, which its hand-back leaves a class, may be
//!   below `min_slots` by the load's plan, never below a decode step's
//!   selection: the prefill the loan is out for stages what finds no free
//!   slot, and a decode step after a lend of the loan that failed finds room.
//!
//! When to lend and when to hand back is the caller's
//! ([`LendSchedule`](super::lend::LendSchedule)). Off, nothing is lent and
//! every step is what it was before lending existed.
//!
//! **A swap** ([`ResidencyModel::swap`], GitHub #855, spec #853) exchanges an
//! LRU projection with a pinned one of the same class, between steps: the LRU
//! one is pinned in the slot it holds, and the pinned one stays resident in
//! the slot it held, now an entry of the LRU and its oldest, the class's next
//! victim. No class's LRU slots or pinned count change, nothing is copied
//! host-to-device and no counter moves; the demoted projection's bytes are
//! what the caller writes back to host RAM, whose copy the promoted one no
//! longer needs. When to swap, and what, is the caller's. No device
//! implements swaps: only the replay studies call it (swaps left the spec
//! for idea #915), so the GPU test above has nothing of it to hold.

use std::collections::BTreeSet;

use super::class::{ExpertCatalog, KClass, Projection, ProjectionId};
use super::counters::ResidencyCounters;

/// The router's lookahead width the spec sets by default (a load option).
pub const DEFAULT_PREFETCH_WIDTH: usize = 16;

/// What kind of step a layer step is: one decode round, or one prefill chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Phase {
    Decode,
    Prefill,
}

impl Phase {
    pub const ALL: [Phase; 2] = [Phase::Decode, Phase::Prefill];

    pub fn index(self) -> usize {
        match self {
            Phase::Decode => 0,
            Phase::Prefill => 1,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Phase::Decode => "decode",
            Phase::Prefill => "prefill",
        }
    }
}

/// Where a copied projection lands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Admission {
    /// A slot of its class's pool: a cache entry from now on.
    Slot,
    /// The prefill staging ring: read by this (or the next) layer's kernel
    /// and released, never a cache entry.
    Staging,
}

/// The pools' shape: slots per class and the lookahead widths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PolicyConfig {
    /// Slots per class, indexed by class slot ([`KClass::index`]).
    pub capacity: [u32; KClass::COUNT],
    /// Experts taken from the top of each lane's lookahead ranking.
    pub prefetch_width: usize,
    /// The same for each token of a prefill chunk. A chunk streams its
    /// lookahead unbudgeted, so every rank past what the next router selects
    /// is link time the chunk waits on: Flash-Next takes the router's own
    /// top-k there (GitHub #306).
    pub prefill_prefetch_width: usize,
    /// The most a decode step may prefetch, by the rows it decodes; `None`:
    /// no limit. The link is shared with the step's own misses, so a
    /// prefetch only pays while it is done by the next layer's step.
    pub prefetch_budget: Option<PrefetchBudget>,
}

/// A decode step's prefetch budget, which follows the rows the step decodes
/// (its lookahead's rows: one per lane, or per column of a verify round):
/// `one_row_bytes` at one row, `per_row_bytes` more for each further row.
/// One lane's prefetch must end inside the next layer's compute, while
/// three lanes' misses saturate the link and their prefetches displace
/// demand bytes (GitHub #306).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefetchBudget {
    pub one_row_bytes: u64,
    pub per_row_bytes: u64,
}

impl PrefetchBudget {
    /// The same budget at every row count.
    pub const fn flat(bytes: u64) -> Self {
        Self { one_row_bytes: bytes, per_row_bytes: 0 }
    }

    /// A step of `rows` rows' budget, saturating as the device's does; a
    /// step with no rows has one row's.
    pub fn bytes_for(&self, rows: usize) -> u64 {
        let further = rows.saturating_sub(1) as u64;
        self.one_row_bytes.saturating_add(self.per_row_bytes.saturating_mul(further))
    }
}

/// Run-time rebalancing of the class pools (see the module documentation).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rebalance {
    /// Decode rounds from one check to the next (at least 1).
    pub period_rounds: u32,
    /// The bytes an extent is cut to at most: as many whole slots of its
    /// class as fit (at least one). Also the ghost window: an extent's slots.
    pub extent_bytes: u64,
    /// How much the recipient's cost must reach of the donor's, in
    /// thousandths (at least 1000).
    pub ratio_permille: u32,
    /// How much the recipient's cost must reach of the moving extent's
    /// bytes, in thousandths: the floor (0, none).
    pub min_gain_permille: u32,
    /// The LRU slots every class keeps: one decode step's selection and
    /// lookahead ([`min_slots_per_class`](super::plan::min_slots_per_class)).
    pub min_slots: u32,
}

impl Rebalance {
    /// Why these settings cannot run, if they cannot.
    pub fn validate(&self) -> Result<(), String> {
        if self.period_rounds == 0 {
            return Err("a rebalance period of 0 rounds".to_owned());
        }
        if self.extent_bytes == 0 {
            return Err("an extent of 0 bytes".to_owned());
        }
        if self.ratio_permille < 1000 {
            return Err(format!(
                "a cost ratio of {} permille, below 1000: two classes would trade the same extent back and forth",
                self.ratio_permille
            ));
        }
        Ok(())
    }
}

/// How a load asks its expert cache to rebalance (`vram.expert_rebalance_*`):
/// [`Rebalance`] but for the class minimum, which is the load's own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertRebalance {
    pub period_rounds: u32,
    pub extent_bytes: u64,
    pub ratio_permille: u32,
    pub min_gain_permille: u32,
}

impl ExpertRebalance {
    /// The policy model's settings, every class keeping `min_slots`.
    pub fn keeping(self, min_slots: u32) -> Rebalance {
        Rebalance {
            period_rounds: self.period_rounds,
            extent_bytes: self.extent_bytes,
            ratio_permille: self.ratio_permille,
            min_gain_permille: self.min_gain_permille,
            min_slots,
        }
    }
}

/// One extent a rebalance moved from one class's pool to another's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Transfer {
    pub from: KClass,
    pub to: KClass,
    /// The extent's bytes, which both classes' pools count while they hold it.
    pub bytes: u64,
    /// The slots `from` gave up.
    pub from_slots: u32,
    /// The slots `to` gained: the extent's bytes in its slots, capped at the
    /// projections it has no slot for yet.
    pub to_slots: u32,
}

/// Memory a load lends to the LRU while no prefill runs (see the module
/// documentation): the LRU slots per class it is cut into.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Lend {
    /// Indexed by class slot ([`KClass::index`]).
    pub slots: [u32; KClass::COUNT],
}

impl Lend {
    /// Whether it lends nothing.
    pub fn is_empty(&self) -> bool {
        self.slots.iter().all(|&s| s == 0)
    }

    /// The bytes its slots hold over `catalog`.
    pub fn bytes(&self, catalog: &ExpertCatalog) -> u64 {
        self.slots.iter().enumerate().map(|(c, &s)| u64::from(s) * catalog.slot_bytes_at(c)).sum()
    }
}

/// The lends and hand-backs a model made so far
/// ([`ResidencyModel::lend_counts`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LendCounts {
    pub lends: u64,
    pub hand_backs: u64,
}

/// What a hand-back ([`ResidencyModel::hand_back`]) did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HandBack {
    /// Per class, the lent slots handed back.
    pub slots: [u32; KClass::COUNT],
    /// The projections evicted so that the rest fit: each class's oldest by
    /// `(stamp, key)`, in canonical key order.
    pub evictions: Vec<ProjectionId>,
}

/// The state lending keeps beside the pools: the staging ring's slots and
/// the solo read's loan's (GitHub #934), each lent and handed back on its own.
#[derive(Debug, Clone)]
struct Lending {
    ring: LentGroup,
    solo: LentGroup,
    /// The most LRU slots a class can use: its projections less its pinned
    /// ones, as rebalancing's.
    max_slots: [u32; KClass::COUNT],
    lends: u64,
    hand_backs: u64,
}

/// Memory lent as one: its slots per class, those lent now (all 0 unless
/// lent) and whether it is lent.
#[derive(Debug, Clone, Default)]
struct LentGroup {
    settings: Lend,
    lent: [u32; KClass::COUNT],
    is_lent: bool,
}

/// An extent of a class's LRU slots: its bytes and the slots its class cut
/// it into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Extent {
    bytes: u64,
    slots: u32,
}

/// The state rebalancing keeps beside the pools.
#[derive(Debug, Clone)]
struct Rebalancing {
    settings: Rebalance,
    /// Per class, its extents (order does not matter: the pick is by size).
    extents: [Vec<Extent>; KClass::COUNT],
    /// The most LRU slots a class can use: its projections less its pinned
    /// ones. A class may start above it; it then gives and never receives.
    max_slots: [u32; KClass::COUNT],
    /// Decode rounds so far (decode steps of layer 0).
    rounds: u64,
    transfers: u64,
    /// Per key (indexed as `resident`), the class's eviction count when it
    /// was last evicted, until it is admitted again.
    ghost: Vec<Option<u16>>,
    /// Evictions per class, wrapping.
    evict_count: [u16; KClass::COUNT],
    /// Per class, the ghost window: an extent's slots of the class.
    window: [u32; KClass::COUNT],
    /// Per class, decode demand misses on a projection evicted within its window, since the last check.
    ghost_hits: [u64; KClass::COUNT],
}

/// One layer step of a routing trace.
#[derive(Debug, Clone, Copy)]
pub struct LayerStep<'a> {
    pub layer: u16,
    pub phase: Phase,
    /// The experts the router selected for this layer, over every token of
    /// the step (lanes or chunk); repeats are one selection.
    pub selected: &'a [u16],
    /// Per lane (decode) or per token (prefill), the next layer's router
    /// applied to this layer's MoE input, ranked best first. Empty: no
    /// prefetch.
    pub lookahead: &'a [&'a [u16]],
}

impl<'a> LayerStep<'a> {
    pub fn decode(layer: u16, selected: &'a [u16]) -> Self {
        Self {
            layer,
            phase: Phase::Decode,
            selected,
            lookahead: &[],
        }
    }

    pub fn prefill(layer: u16, selected: &'a [u16]) -> Self {
        Self {
            layer,
            phase: Phase::Prefill,
            selected,
            lookahead: &[],
        }
    }

    pub fn lookahead(self, lookahead: &'a [&'a [u16]]) -> Self {
        Self { lookahead, ..self }
    }
}

/// What one step did. Every list is in canonical key order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StepOutcome {
    /// Selected and already resident (or staged for this layer): no copy.
    pub hits: Vec<ProjectionId>,
    /// Of [`StepOutcome::hits`], the first uses of a prefetch.
    pub prefetch_hits: Vec<ProjectionId>,
    /// Selected and copied in by this step.
    pub misses: Vec<(ProjectionId, Admission)>,
    /// Given up to make room, by misses and prefetches alike.
    pub evictions: Vec<ProjectionId>,
    /// Copied ahead for the next layer.
    pub prefetches: Vec<(ProjectionId, Admission)>,
    /// Lookahead candidates that found no slot (decode only).
    pub prefetch_dropped: Vec<ProjectionId>,
    /// Bytes this step copied host-to-device: its misses and prefetches.
    pub bytes_moved: u64,
    /// The extent the round's rebalance moved before the step classified,
    /// if it moved one; the projections it evicted are in `evictions`.
    pub transfer: Option<Transfer>,
}

/// A step the model refuses, before changing anything.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StepError {
    /// A layer or an expert the catalog does not have.
    OutOfCatalog { layer: u16, expert: u16 },
    /// A decode step's misses in `class` outnumber its free and unpinned
    /// slots: the pool is smaller than one step's selection.
    NoEvictableSlot { class: KClass, layer: u16 },
    /// A prefill step while the pools hold lent memory, which the prefill
    /// stages into: [`ResidencyModel::hand_back`] comes first.
    PrefillWhileLent { layer: u16 },
}

impl std::fmt::Display for StepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::OutOfCatalog { layer, expert } => {
                write!(f, "expert {expert} of layer {layer} is not in the catalog")
            }
            Self::NoEvictableSlot { class, layer } => write!(
                f,
                "layer {layer}'s selection needs more {} slots than are free or unpinned",
                class.as_str()
            ),
            Self::PrefillWhileLent { layer } => write!(
                f,
                "a prefill step of layer {layer} while the expert cache holds lent memory: hand it back first"
            ),
        }
    }
}

impl std::error::Error for StepError {}

/// A swap the model refuses ([`ResidencyModel::swap`]), before changing
/// anything.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SwapError {
    /// The projection to promote is not an entry of its class's LRU: not
    /// resident, pinned already, or outside the catalog.
    NotInLru(ProjectionId),
    /// The projection to demote is not pinned.
    NotPinned(ProjectionId),
    /// The two are of different classes: a swap keeps every class's slots.
    ClassesDiffer { promote: KClass, demote: KClass },
}

impl std::fmt::Display for SwapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::NotInLru(id) => write!(f, "{id:?} is not in its class's LRU"),
            Self::NotPinned(id) => write!(f, "{id:?} is not pinned"),
            Self::ClassesDiffer { promote, demote } => {
                write!(f, "a swap of a {} projection for a {} one", promote.as_str(), demote.as_str())
            }
        }
    }
}

impl std::error::Error for SwapError {}

#[derive(Debug, Clone, Copy)]
struct Entry {
    stamp: u64,
    /// Admitted by a prefetch and not used since.
    prefetched: bool,
}

/// Every projection's entry, if resident, indexed densely by (layer,
/// expert, plane): the model's hottest lookup.
#[derive(Debug, Clone)]
struct Resident {
    experts: usize,
    entries: Vec<Option<Entry>>,
}

impl Resident {
    fn new(catalog: &ExpertCatalog) -> Self {
        let experts = usize::from(catalog.experts());
        Self {
            experts,
            entries: vec![None; usize::from(catalog.layers()) * experts * 2],
        }
    }

    fn at(&self, id: &ProjectionId) -> usize {
        (usize::from(id.layer) * self.experts + usize::from(id.expert)) * 2
            + usize::from(id.projection == Projection::Down)
    }

    fn contains_key(&self, id: &ProjectionId) -> bool {
        self.entries[self.at(id)].is_some()
    }

    fn get(&self, id: &ProjectionId) -> Option<&Entry> {
        self.entries[self.at(id)].as_ref()
    }

    fn insert(&mut self, id: ProjectionId, entry: Entry) {
        let at = self.at(&id);
        self.entries[at] = Some(entry);
    }

    fn remove(&mut self, id: &ProjectionId) {
        let at = self.at(id);
        self.entries[at] = None;
    }
}

/// The policy model. See the module documentation for its contract.
#[derive(Debug, Clone)]
pub struct ResidencyModel {
    catalog: ExpertCatalog,
    config: PolicyConfig,
    /// LRU slots per class now: the config's, unless a rebalance moved some.
    capacity: [u32; KClass::COUNT],
    rebalancing: Option<Rebalancing>,
    lending: Option<Lending>,
    clock: u64,
    resident: Resident,
    /// Per class, its resident projections by `(stamp, key)`: the first
    /// unpinned one is the victim.
    lru: [BTreeSet<(u64, ProjectionId)>; KClass::COUNT],
    /// The staging ring's contents: this layer's and the next one's.
    staged: BTreeSet<ProjectionId>,
    /// The pinned hot set, indexed as `resident`'s entries.
    pinned: Vec<bool>,
    pinned_counts: [u32; KClass::COUNT],
    counters: ResidencyCounters,
}

impl ResidencyModel {
    /// A cold model: every pool empty, nothing pinned.
    pub fn new(catalog: ExpertCatalog, config: PolicyConfig) -> Self {
        let resident = Resident::new(&catalog);
        Self {
            pinned: vec![false; resident.entries.len()],
            pinned_counts: [0; KClass::COUNT],
            resident,
            catalog,
            capacity: config.capacity,
            rebalancing: None,
            lending: None,
            config,
            clock: 0,
            lru: Default::default(),
            staged: BTreeSet::new(),
            counters: ResidencyCounters::default(),
        }
    }

    pub fn catalog(&self) -> &ExpertCatalog {
        &self.catalog
    }

    pub fn config(&self) -> &PolicyConfig {
        &self.config
    }

    /// LRU slots per class now, indexed by class slot ([`KClass::index`]): the config's
    /// capacity until a rebalance moves an extent.
    pub fn capacity(&self) -> [u32; KClass::COUNT] {
        self.capacity
    }

    /// The rebalancing settings, if any.
    pub fn rebalance(&self) -> Option<Rebalance> {
        self.rebalancing.as_ref().map(|r| r.settings)
    }

    /// The extents rebalancing has moved so far.
    pub fn transfers(&self) -> u64 {
        self.rebalancing.as_ref().map_or(0, |r| r.transfers)
    }

    /// Turn rebalancing on (see the module documentation): each class's LRU
    /// slots are cut into extents of as many whole slots as fit in
    /// `extent_bytes` (at least one), the last one shorter when they do not
    /// divide its slots. Meant for a model before its first step, after
    /// [`ResidencyModel::pin`]; refused when the settings cannot run, never
    /// for the pools: a class whose capacity passes its projections outside
    /// the pinned hot set gives extents and receives none while it does (the
    /// leaf takes the same descriptor, `kernel/src/residency.cu`'s
    /// `lru_slots`).
    pub fn set_rebalance(&mut self, settings: Rebalance) -> Result<(), String> {
        settings.validate()?;
        let extents = std::array::from_fn(|c| {
            let slot = self.catalog.slot_bytes_at(c);
            initial_extents(self.capacity[c], slot, settings.extent_bytes)
        });
        self.rebalancing = Some(Rebalancing {
            settings,
            extents,
            max_slots: max_lru_slots(&self.catalog, self.pinned_counts),
            rounds: 0,
            transfers: 0,
            ghost: vec![None; self.resident.entries.len()],
            evict_count: [0; KClass::COUNT],
            window: std::array::from_fn(|c| {
                slots_per_extent(settings.extent_bytes, self.catalog.slot_bytes_at(c))
            }),
            ghost_hits: [0; KClass::COUNT],
        });
        Ok(())
    }

    /// Turn lending on (see the module documentation): `settings` are the
    /// LRU slots per class the lent memory is cut into. Meant for a model
    /// before its first step, after [`ResidencyModel::pin`]; nothing is lent
    /// until [`ResidencyModel::lend`].
    pub fn set_lend(&mut self, settings: Lend) -> Result<(), String> {
        if self.is_lent() || self.is_solo_lent() {
            return Err("lending is set while memory is lent".to_owned());
        }
        self.lending = Some(Lending {
            ring: LentGroup { settings, ..LentGroup::default() },
            solo: LentGroup::default(),
            max_slots: max_lru_slots(&self.catalog, self.pinned_counts),
            lends: 0,
            hand_backs: 0,
        });
        Ok(())
    }

    /// GitHub #934 (ADR 0113): the solo read's loan, `settings` the LRU slots
    /// per class it is cut into, lent and handed back on its own beside the
    /// ring ([`ResidencyModel::lend_solo`], [`ResidencyModel::hand_back_solo`]).
    /// After [`ResidencyModel::set_lend`]: the loan rides lending, as on the
    /// device; refused without it and while anything is lent.
    pub fn set_solo_lend(&mut self, settings: Lend) -> Result<(), String> {
        if self.is_lent() || self.is_solo_lent() {
            return Err("the solo read's loan is set while memory is lent".to_owned());
        }
        let l = self.lending.as_mut().ok_or("the solo read's loan is lent with the ring: set lending first")?;
        l.solo = LentGroup { settings, ..LentGroup::default() };
        Ok(())
    }

    /// The lending settings, if any: the ring's slots.
    pub fn lend_settings(&self) -> Option<Lend> {
        self.lending.as_ref().map(|l| l.ring.settings)
    }

    /// GitHub #934: the solo read's loan's slots, if lending is set (all 0
    /// with no loan).
    pub fn solo_lend_settings(&self) -> Option<Lend> {
        self.lending.as_ref().map(|l| l.solo.settings)
    }

    /// Whether the pools hold the lent ring now: between a
    /// [`ResidencyModel::lend`] and the next [`ResidencyModel::hand_back`].
    pub fn is_lent(&self) -> bool {
        self.lending.as_ref().is_some_and(|l| l.ring.is_lent)
    }

    /// GitHub #934: whether the pools hold the solo read's lent loan now:
    /// between a [`ResidencyModel::lend_solo`] and the next
    /// [`ResidencyModel::hand_back_solo`].
    pub fn is_solo_lent(&self) -> bool {
        self.lending.as_ref().is_some_and(|l| l.solo.is_lent)
    }

    /// The lent LRU slots per class now, the ring's and the loan's: within
    /// [`ResidencyModel::capacity`], all 0 unless lent.
    pub fn lent_slots(&self) -> [u32; KClass::COUNT] {
        self.lending.as_ref().map_or([0; KClass::COUNT], |l| std::array::from_fn(|c| l.ring.lent[c] + l.solo.lent[c]))
    }

    /// The lends and the hand-backs so far, the ring's and the loan's.
    pub fn lend_counts(&self) -> LendCounts {
        self.lending.as_ref().map_or(LendCounts::default(), |l| LendCounts { lends: l.lends, hand_backs: l.hand_backs })
    }

    /// Lend the ring: each class gains its lent slots, free, no more than it
    /// has projections outside the pinned hot set beyond its capacity now.
    /// Returns the slots each class gained; nothing without lending or while
    /// lent already.
    pub fn lend(&mut self) -> [u32; KClass::COUNT] {
        self.lend_group(|l| &mut l.ring)
    }

    /// GitHub #934: [`ResidencyModel::lend`] of the solo read's loan.
    pub fn lend_solo(&mut self) -> [u32; KClass::COUNT] {
        self.lend_group(|l| &mut l.solo)
    }

    fn lend_group(&mut self, group: impl Fn(&mut Lending) -> &mut LentGroup) -> [u32; KClass::COUNT] {
        let Some(l) = self.lending.as_mut() else { return [0; KClass::COUNT] };
        let max_slots = l.max_slots;
        let g = group(l);
        if g.is_lent {
            return [0; KClass::COUNT];
        }
        for c in 0..KClass::COUNT {
            let room = max_slots[c].saturating_sub(self.capacity[c]);
            g.lent[c] = g.settings.slots[c].min(room);
            self.capacity[c] += g.lent[c];
        }
        g.is_lent = true;
        let gained = g.lent;
        l.lends += 1;
        gained
    }

    /// The ring's hand-back (see the module documentation): each class's
    /// capacity drops by the ring's slots it was lent, and its oldest
    /// projections by `(stamp, key)` are evicted until the rest fit. The
    /// solo read's loan stays lent (GitHub #934). Nothing unless lent.
    pub fn hand_back(&mut self) -> HandBack {
        self.hand_back_group(|l| &mut l.ring)
    }

    /// GitHub #934: [`ResidencyModel::hand_back`] of the solo read's loan,
    /// which a solo read wider than the chunk takes; the ring stays as it is.
    pub fn hand_back_solo(&mut self) -> HandBack {
        self.hand_back_group(|l| &mut l.solo)
    }

    fn hand_back_group(&mut self, group: impl Fn(&mut Lending) -> &mut LentGroup) -> HandBack {
        let Some(lent) = self.lending.as_mut().map(&group).filter(|g| g.is_lent).map(|g| g.lent) else {
            return HandBack::default();
        };
        let mut out = HandBack { slots: lent, evictions: Vec::new() };
        for c in 0..KClass::COUNT {
            self.capacity[c] -= lent[c];
            out.evictions.extend(self.evict_until_fit(c));
        }
        if let Some(l) = self.lending.as_mut() {
            let g = group(l);
            g.lent = [0; KClass::COUNT];
            g.is_lent = false;
            l.hand_backs += 1;
        }
        out.evictions.sort();
        out
    }

    /// The oldest projections of `class` by `(stamp, key)` evicted until the
    /// rest fit its capacity, oldest first: a donor's at a transfer, each
    /// class's at a hand-back.
    fn evict_until_fit(&mut self, class: usize) -> Vec<ProjectionId> {
        let mut gone = Vec::new();
        while self.lru[class].len() as u32 > self.capacity[class] {
            let (stamp, victim) = *self.lru[class].first().expect("more entries than slots");
            self.lru[class].remove(&(stamp, victim));
            self.resident.remove(&victim);
            gone.push(victim);
        }
        gone
    }

    /// A projection evicted from its class, whose eviction count is now
    /// `count`: its ghost entry.
    fn mark_ghost(&mut self, id: ProjectionId, count: u16) {
        let at = self.resident.at(&id);
        if let Some(r) = self.rebalancing.as_mut() {
            r.ghost[at] = Some(count);
        }
    }

    /// Resident projections per class, indexed by class slot ([`KClass::index`]).
    pub fn occupancy(&self) -> [u32; KClass::COUNT] {
        std::array::from_fn(|i| self.lru[i].len() as u32)
    }

    /// Whether a projection is in its class's pool now, pinned or in the LRU.
    pub fn is_resident(&self, id: ProjectionId) -> bool {
        self.catalog.contains(id) && (self.resident.contains_key(&id) || self.pinned_at(&id))
    }

    /// Whether a projection is pinned ([`ResidencyModel::pin`]).
    pub fn is_pinned(&self, id: ProjectionId) -> bool {
        self.catalog.contains(id) && self.pinned_at(&id)
    }

    /// The projections the staging ring holds between steps: within a
    /// prefill forward, the next layer's its lookahead staged; none once a
    /// forward's last layer ran (it looks ahead at nothing). Between forwards
    /// the ring may be lent to the LRU ([`ResidencyModel::lend`]); an image
    /// encode may take it because the lend is handed back first
    /// ([`ResidencyModel::hand_back`]), the device refusing a ring take while
    /// it is lent (GitHub #558, #784, ADR 0087).
    pub fn staged_len(&self) -> usize {
        self.staged.len()
    }

    /// Pinned projections per class, indexed by class slot ([`KClass::index`]): the
    /// slots each class's pool holds past the LRU's capacity.
    pub fn pinned_counts(&self) -> [u32; KClass::COUNT] {
        self.pinned_counts
    }

    /// Everything counted since the model was made.
    pub fn counters(&self) -> &ResidencyCounters {
        &self.counters
    }

    /// Pin `ids`, the load's pinned hot set (see the module documentation):
    /// each keeps a slot of its own past its class's LRU for the model's
    /// life. Meant for a cold model, before the warm start and the first
    /// step; a projection outside the catalog, resident or already pinned is
    /// skipped. Returns how many were pinned.
    pub fn pin(&mut self, ids: &[ProjectionId]) -> usize {
        let mut pinned = 0;
        for &id in ids {
            if !self.catalog.contains(id) || self.resident.contains_key(&id) || self.pinned_at(&id) {
                continue;
            }
            let at = self.resident.at(&id);
            self.pinned[at] = true;
            self.pinned_counts[self.catalog.class_of(id).index()] += 1;
            pinned += 1;
        }
        pinned
    }

    fn pinned_at(&self, id: &ProjectionId) -> bool {
        self.pinned[self.resident.at(id)]
    }

    /// A swap (see the module documentation): `promote`, an entry of its
    /// class's LRU, is pinned in its slot, and `demote`, pinned, of the same
    /// class, becomes the LRU's oldest entry in the slot it held. Returns the
    /// bytes the demoted projection writes back to host RAM. Between steps
    /// only; refused, changing nothing, unless the two are of one class and
    /// `promote` is in the LRU and `demote` pinned.
    pub fn swap(&mut self, promote: ProjectionId, demote: ProjectionId) -> Result<u64, SwapError> {
        if !self.catalog.contains(promote) || !self.resident.contains_key(&promote) {
            return Err(SwapError::NotInLru(promote));
        }
        if !self.catalog.contains(demote) || !self.pinned_at(&demote) {
            return Err(SwapError::NotPinned(demote));
        }
        let (class, other) = (self.catalog.class_of(promote), self.catalog.class_of(demote));
        if class != other {
            return Err(SwapError::ClassesDiffer { promote: class, demote: other });
        }
        let stamp = self.resident.get(&promote).expect("an LRU entry").stamp;
        self.lru[class.index()].remove(&(stamp, promote));
        self.resident.remove(&promote);
        self.clear_ghost(promote);
        let at = self.resident.at(&promote);
        self.pinned[at] = true;
        let at = self.resident.at(&demote);
        self.pinned[at] = false;
        // Stamp 0: older than any step's, so the class's next victim.
        self.insert(demote, 0, false);
        Ok(self.catalog.bytes(demote))
    }

    /// Fill each pool from `hottest_first`, up to its capacity, skipping a
    /// projection whose class is full or that is pinned. The hottest admitted
    /// projection gets the most recent stamp. Returns how many were admitted.
    /// Meant for a cold model, before the first step; nothing it admits
    /// counts as moved.
    pub fn warm_start(&mut self, hottest_first: &[ProjectionId]) -> usize {
        let mut admitted = Vec::new();
        let mut room: [u32; KClass::COUNT] =
            std::array::from_fn(|i| self.capacity[i].saturating_sub(self.lru[i].len() as u32));
        let mut seen = BTreeSet::new();
        for &id in hottest_first {
            if !self.catalog.contains(id) || self.resident.contains_key(&id) || self.pinned_at(&id) || !seen.insert(id) {
                continue;
            }
            let class = self.catalog.class_of(id).index();
            if room[class] > 0 {
                room[class] -= 1;
                admitted.push(id);
            }
        }
        for &id in admitted.iter().rev() {
            self.clock += 1;
            self.insert(id, self.clock, false);
        }
        admitted.len()
    }

    /// Run one layer step. See the module documentation for what it does.
    pub fn step(&mut self, step: &LayerStep<'_>) -> Result<StepOutcome, StepError> {
        let layer = step.layer;
        let check = |expert: u16| {
            if layer < self.catalog.layers() && expert < self.catalog.experts() {
                Ok(())
            } else {
                Err(StepError::OutOfCatalog { layer, expert })
            }
        };
        if step.selected.is_empty() {
            check(0)?;
        }
        for &expert in step.selected {
            check(expert)?;
        }
        let next_layer = (layer + 1 < self.catalog.layers()).then_some(layer + 1);
        let width = match step.phase {
            Phase::Decode => self.config.prefetch_width,
            Phase::Prefill => self.config.prefill_prefetch_width,
        };
        if next_layer.is_some() {
            for lane in step.lookahead {
                for &expert in lane.iter().take(width) {
                    check(expert)?;
                }
            }
        }
        if step.phase == Phase::Prefill && self.is_lent() {
            return Err(StepError::PrefillWhileLent { layer });
        }

        // A decode round's rebalance, before the step classifies: it belongs
        // to the round, so a step then refused for room keeps it.
        let mut rebalanced = Vec::new();
        let transfer = if step.phase == Phase::Decode && layer == 0 {
            self.rebalance_round(&mut rebalanced)
        } else {
            None
        };

        let selected = projections_of(layer, step.selected.iter().copied());
        let candidates = match next_layer {
            Some(next) => ranked_candidates(next, step.lookahead, width),
            None => Vec::new(),
        };
        let (mut hits, mut misses) = (Vec::new(), Vec::new());
        for &id in &selected {
            if self.resident.contains_key(&id) || self.staged.contains(&id) || self.pinned_at(&id) {
                hits.push(id);
            } else {
                misses.push(id);
            }
        }
        if step.phase == Phase::Decode {
            self.check_room(layer, &hits, &misses)?;
        }

        // From here the step is committed.
        self.staged.retain(|id| id.layer == layer);
        self.clock += 1;
        let now = self.clock;
        let phase = step.phase.index();
        let mut out = StepOutcome { evictions: rebalanced, transfer, ..StepOutcome::default() };

        for &id in &hits {
            let class = self.catalog.class_of(id).index();
            self.counters.hits[class][phase] += 1;
            if self.pinned_at(&id) {
                continue; // outside the LRU: no recency to refresh
            }
            if let Some(entry) = self.resident.get(&id).copied() {
                if entry.prefetched {
                    out.prefetch_hits.push(id);
                }
                self.lru[class].remove(&(entry.stamp, id));
                self.insert(id, now, false);
            } else {
                // Staged for this layer: only a prefill lookahead stages.
                out.prefetch_hits.push(id);
            }
        }
        self.counters.prefetch_used += out.prefetch_hits.len() as u64;
        out.hits = hits;

        for id in misses {
            let class = self.catalog.class_of(id).index();
            let admission = match step.phase {
                Phase::Decode => {
                    self.count_ghost(id, class);
                    let room = self.make_room(class, now, &mut out.evictions);
                    debug_assert!(room, "check_room promised a slot");
                    self.insert(id, now, false);
                    Admission::Slot
                }
                Phase::Prefill => self.admit_without_evicting(id, now, false),
            };
            let bytes = self.catalog.bytes(id);
            self.counters.misses[class][phase] += 1;
            self.counters.bytes_moved[phase] += bytes;
            out.bytes_moved += bytes;
            out.misses.push((id, admission));
        }

        let budget = match step.phase {
            Phase::Decode => self.config.prefetch_budget.map(|b| b.bytes_for(step.lookahead.len())),
            Phase::Prefill => None,
        };
        let mut spent = 0u64;
        for id in candidates {
            if self.resident.contains_key(&id) || self.staged.contains(&id) || self.pinned_at(&id) {
                continue;
            }
            let bytes = self.catalog.bytes(id);
            if budget.is_some_and(|b| spent + bytes > b) {
                out.prefetch_dropped.push(id);
                continue;
            }
            let class = self.catalog.class_of(id).index();
            let admission = match step.phase {
                Phase::Decode => {
                    if !self.make_room(class, now, &mut out.evictions) {
                        out.prefetch_dropped.push(id);
                        continue;
                    }
                    self.insert(id, now, true);
                    Admission::Slot
                }
                Phase::Prefill => self.admit_without_evicting(id, now, true),
            };
            spent += bytes;
            self.counters.prefetch_issued += 1;
            self.counters.bytes_moved[phase] += bytes;
            out.bytes_moved += bytes;
            out.prefetches.push((id, admission));
        }

        self.staged.retain(|id| id.layer != layer);
        out.evictions.sort();
        out.prefetches.sort();
        out.prefetch_dropped.sort();
        Ok(out)
    }

    /// Refuse a decode step whose misses some class cannot place.
    fn check_room(
        &self,
        layer: u16,
        hits: &[ProjectionId],
        misses: &[ProjectionId],
    ) -> Result<(), StepError> {
        let mut need = [0u32; KClass::COUNT];
        // The LRU slots this step's hits hold until it ends (not the pinned hot set).
        let mut held = [0u32; KClass::COUNT];
        for &id in misses {
            need[self.catalog.class_of(id).index()] += 1;
        }
        for &id in hits {
            if self.resident.contains_key(&id) {
                held[self.catalog.class_of(id).index()] += 1;
            }
        }
        for &class in self.catalog.classes() {
            let i = class.index();
            let usable = self.capacity[i].saturating_sub(held[i]);
            if need[i] > usable {
                return Err(StepError::NoEvictableSlot { class, layer });
            }
        }
        Ok(())
    }

    /// A free slot in `class`, evicting its victim if it has none. False
    /// when every resident projection of the class is pinned.
    fn make_room(&mut self, class: usize, now: u64, evictions: &mut Vec<ProjectionId>) -> bool {
        if (self.lru[class].len() as u32) < self.capacity[class] {
            return true;
        }
        // Pinned entries carry `now`, the largest stamp, so they sit last.
        match self.lru[class].first().copied() {
            Some((stamp, victim)) if stamp < now => {
                self.lru[class].remove(&(stamp, victim));
                self.resident.remove(&victim);
                evictions.push(victim);
                // Only a decode step evicts: the victim is its class's ghost.
                if let Some(r) = self.rebalancing.as_mut() {
                    r.evict_count[class] = r.evict_count[class].wrapping_add(1);
                    let count = r.evict_count[class];
                    self.mark_ghost(victim, count);
                }
                true
            }
            _ => false,
        }
    }

    /// A decode demand miss on a projection its class evicted within its
    /// window: a hit one more extent would have given.
    fn count_ghost(&mut self, id: ProjectionId, class: usize) {
        let at = self.resident.at(&id);
        if let Some(r) = self.rebalancing.as_mut() {
            if let Some(evicted) = r.ghost[at] {
                if u32::from(r.evict_count[class].wrapping_sub(evicted)) < r.window[class] {
                    r.ghost_hits[class] += 1;
                }
            }
        }
    }

    /// The round's rebalance (see the module documentation): counts the
    /// round and, at a check, moves at most one extent, its evictions pushed
    /// to `evictions`. Nothing without rebalancing.
    fn rebalance_round(&mut self, evictions: &mut Vec<ProjectionId>) -> Option<Transfer> {
        let r = self.rebalancing.as_mut()?;
        r.rounds += 1;
        if r.rounds % u64::from(r.settings.period_rounds) != 0 {
            return None;
        }
        let ghosts = std::mem::take(&mut r.ghost_hits);
        let settings = r.settings;
        let cost: [u64; KClass::COUNT] =
            std::array::from_fn(|c| ghosts[c].saturating_mul(self.catalog.slot_bytes_at(c)));
        let r = self.rebalancing.as_ref()?;
        let to = (0..KClass::COUNT)
            .filter(|&c| cost[c] > 0 && self.capacity[c] < r.max_slots[c])
            .max_by_key(|&c| (cost[c], std::cmp::Reverse(c)))?;
        let to_slot = self.catalog.slot_bytes_at(to);
        let room = r.max_slots[to] - self.capacity[to];
        let gives = |e: &Extent| ((e.bytes / to_slot).min(u64::from(room))) as u32;
        // Each class that could give: its best extent for the recipient. Its
        // own slots alone count toward its minimum: lent ones go back.
        let lent = self.lent_slots();
        let (from, extent) = (0..KClass::COUNT)
            .filter(|&c| c != to)
            .filter_map(|c| {
                let keep = (self.capacity[c] - lent[c]).saturating_sub(settings.min_slots);
                r.extents[c]
                    .iter()
                    .filter(|e| e.slots <= keep && gives(e) > 0)
                    .min_by_key(|e| (std::cmp::Reverse(gives(e)), e.slots, e.bytes))
                    .map(|e| (c, *e))
            })
            .min_by_key(|&(c, _)| (cost[c], c))?;
        let pays = cost[to] > cost[from]
            && cost[to].saturating_mul(1000) >= cost[from].saturating_mul(u64::from(settings.ratio_permille))
            && cost[to].saturating_mul(1000) >= extent.bytes.saturating_mul(u64::from(settings.min_gain_permille));
        if !pays {
            return None;
        }
        let to_slots = gives(&extent);
        // The donor gives the extent up: its oldest projections go until the rest fit.
        self.capacity[from] -= extent.slots;
        let gone = self.evict_until_fit(from);
        evictions.extend_from_slice(&gone);
        if let Some(r) = self.rebalancing.as_mut() {
            r.evict_count[from] = r.evict_count[from].wrapping_add(gone.len() as u16);
        }
        let count = self.rebalancing.as_ref().map_or(0, |r| r.evict_count[from]);
        for victim in gone {
            self.mark_ghost(victim, count);
        }
        self.capacity[to] += to_slots;
        let r = self.rebalancing.as_mut()?;
        let at = r.extents[from].iter().position(|e| *e == extent).expect("the donor's extent");
        r.extents[from].swap_remove(at);
        r.extents[to].push(Extent { bytes: extent.bytes, slots: to_slots });
        r.transfers += 1;
        Some(Transfer {
            from: self.catalog.class_set().class_at(from).expect("a donor's slot holds its class"),
            to: self.catalog.class_set().class_at(to).expect("a recipient's slot holds its class"),
            bytes: extent.bytes,
            from_slots: extent.slots,
            to_slots,
        })
    }

    /// Prefill admission: a free slot, else the staging ring.
    fn admit_without_evicting(&mut self, id: ProjectionId, now: u64, prefetched: bool) -> Admission {
        let class = self.catalog.class_of(id).index();
        if (self.lru[class].len() as u32) < self.capacity[class] {
            self.insert(id, now, prefetched);
            Admission::Slot
        } else {
            self.staged.insert(id);
            self.clear_ghost(id);
            Admission::Staging
        }
    }

    fn insert(&mut self, id: ProjectionId, stamp: u64, prefetched: bool) {
        let class = self.catalog.class_of(id).index();
        self.lru[class].insert((stamp, id));
        self.resident.insert(id, Entry { stamp, prefetched });
        self.clear_ghost(id);
    }

    /// A projection admitted again (to a slot or the staging ring) is no
    /// one's ghost.
    fn clear_ghost(&mut self, id: ProjectionId) {
        let at = self.resident.at(&id);
        if let Some(r) = self.rebalancing.as_mut() {
            r.ghost[at] = None;
        }
    }
}

/// Per class, the most LRU slots it can use while rebalancing: its
/// projections less the `pinned` ones (the descriptor's `max_slots` too).
pub(crate) fn max_lru_slots(catalog: &ExpertCatalog, pinned: [u32; KClass::COUNT]) -> [u32; KClass::COUNT] {
    let counts = catalog.class_counts();
    std::array::from_fn(|c| (counts[c] as u32).saturating_sub(pinned[c]))
}

/// The whole slots of `slot_bytes` an extent of `extent_bytes` holds, at
/// least one: also a class's ghost window.
fn slots_per_extent(extent_bytes: u64, slot_bytes: u64) -> u32 {
    (extent_bytes / slot_bytes.max(1)).clamp(1, u64::from(u32::MAX)) as u32
}

/// A class's `capacity` LRU slots of `slot_bytes` cut into extents of as many
/// whole slots as fit in `extent_bytes` (at least one), the last one shorter
/// when they do not divide the slots; none for a class of no bytes.
fn initial_extents(capacity: u32, slot_bytes: u64, extent_bytes: u64) -> Vec<Extent> {
    if slot_bytes == 0 || capacity == 0 {
        return Vec::new();
    }
    let per = slots_per_extent(extent_bytes, slot_bytes).min(capacity);
    let mut out = vec![Extent { bytes: u64::from(per) * slot_bytes, slots: per }; (capacity / per) as usize];
    if capacity % per != 0 {
        out.push(Extent { bytes: u64::from(capacity % per) * slot_bytes, slots: capacity % per });
    }
    out
}

/// Both projections of every listed expert of `layer`, deduplicated, in
/// canonical key order.
fn projections_of(layer: u16, experts: impl Iterator<Item = u16>) -> Vec<ProjectionId> {
    let mut set = BTreeSet::new();
    for expert in experts {
        for projection in Projection::ALL {
            set.insert(ProjectionId::new(layer, expert, projection));
        }
    }
    set.into_iter().collect()
}

/// The lookahead's candidates for `layer` in rank order: every lane's
/// first expert, then every lane's second, up to `width`, both projections
/// of each, a repeat kept where it first appears.
fn ranked_candidates(layer: u16, lanes: &[&[u16]], width: usize) -> Vec<ProjectionId> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for rank in 0..width {
        for lane in lanes {
            let Some(&expert) = lane.get(rank) else { continue };
            for projection in Projection::ALL {
                let id = ProjectionId::new(layer, expert, projection);
                if seen.insert(id) {
                    out.push(id);
                }
            }
        }
    }
    out
}
