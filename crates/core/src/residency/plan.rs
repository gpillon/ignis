//! Expert residency's reservations as **plan lines** computed at load (ADR
//! 0030): the host plan (the 27B's mapped token embedding, ADR 0062, and its
//! vision tower and embedding pool under the `host` vision residency, ADR
//! 0075; the
//! pinned expert pool or a device-only load's layer buffers, the n-gram hot
//! rows, KV-disk's staging buffers, and prompt reuse's host retained slots
//! and KV-RAM arena) with its refusal margin, charged at its peak, and the
//! VRAM lines — the expert cache,
//! split into eight K-class pools, the prefill staging ring and residency's
//! tables.
//!
//! The VRAM lines compose with [`crate::vram::plan_vram`] rather than
//! extending its line set: the Flash-Next load names its KV pool
//! (`kv_pool_bytes`), so the plan leaves `budget − total` free, and the
//! expert cache takes that rest after the staging ring and the tables. Pure
//! arithmetic over numbers the loader measured or read from the artifact;
//! every refusal is pinned on the CPU.

use super::class::{ClassSet, ExpertCatalog, KClass, Projection, ProjectionId};
use super::policy::PrefetchBudget;

const GIB: u64 = 1024 * 1024 * 1024;

/// What the host plan leaves of the available physical memory unless the
/// operator names another (`--model-host-margin-bytes`): below it, Windows
/// starts paging. Spec flash-next/03 set "6 GB", taken as GiB; 4 GiB since
/// 2026-10-12 (the owner's call): on the 64 GB box with its working desktop,
/// 6 GiB left Flash-Next no room for its KV-RAM arena.
pub const DEFAULT_HOST_MARGIN_BYTES: u64 = 4 * GIB;

/// The VRAM expert cache floor of a Flash-Next load whose experts stream
/// (spec flash-next/03: "12 GB", taken as GiB), not measured. What was
/// measured is about half the speed and no collapse: 102 tokens a second
/// with a cache of 15.6 GB, 96 with 13.7 GB and 51-59 with 7.38 GB (a 16 GB
/// budget), the same text; nothing between 13.7 and 7.4 GB, nor below 7.4 GB
/// (`docs/findings/2026-12-04-the-expert-cache-levers-served-on-the-rtx-5090-after-spec-781.md`).
/// Below it a load starts with a warning, or is refused with
/// `vram.allow_expert_cache_below_floor` off (GitHub #923).
pub const EXPERT_CACHE_FLOOR_BYTES: u64 = 12 * GIB;

/// Qwen4-35B-A3B's floor (GitHub #857), measured in GitHub #863: the expert
/// cache at which an offloaded load writes alone at about half the speed of
/// one with every expert on the card, where moving experts costs a token as
/// much as the model's own work. The speed falls steadily with the cache,
/// about 27 tokens a second a GB, with no cliff, so the floor is that rule's.
/// On the RTX 5090, at the 12 GB class's shape (262,144 tokens, 4 lanes, a
/// 4,096-token chunk, no drafter, the offloaded KV pool's default, the floor
/// lifted and the budget moving the cache byte for byte), one request wrote
/// 304.6 tokens a second device-only, 159.1 with a cache of 3.98 GB and
/// 132.4 with 2.98 GB: half at about 3.72 GB (3.47 GiB), rounded up to half
/// a GiB
/// (`docs/findings/2026-12-09-qwen4-35b-a3b-on-12-and-16-gb-budgets-on-the-rtx-5090.md`).
/// Below the expert cache its 12 and 16 GB profiles leave (about 6 and 9
/// GB). A rule of speed, not a limit: below it a load starts with a warning,
/// or is refused with `vram.allow_expert_cache_below_floor` off (GitHub
/// #923), as a desktop's VRAM on a real 12 GB card can put it there. It is
/// the family's, so both of its files
/// have it (GitHub #864): about 31% of the trellis file's 12.1 GB of experts
/// and about 21% of the NVFP4 file's 18.1 GB.
const QWEN4_EXPERT_CACHE_FLOOR_BYTES: u64 = 7 * GIB / 2;

/// The expert cache floor of a load of `family` unless the operator names
/// one (`vram.expert_cache_floor_bytes`): each family's own, 0 for one with
/// no experts.
pub const fn expert_cache_floor_bytes(family: crate::compute::ModelFamily) -> u64 {
    use crate::compute::ModelFamily;
    match family {
        ModelFamily::FlashNext => EXPERT_CACHE_FLOOR_BYTES,
        ModelFamily::Qwen4_35bA3b => QWEN4_EXPERT_CACHE_FLOOR_BYTES,
        ModelFamily::Qwen38_27b | ModelFamily::QwenImage21 | ModelFamily::Nemotron3Diarization => 0,
    }
}

/// What the host plan is made from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostPlanRequest {
    /// Physical memory available at load (`MEMORYSTATUSEX::ullAvailPhys`),
    /// measured before the first pinned allocation.
    pub available_physical_bytes: u64,
    /// The config scope of the model whose load this plans (`qwen38`,
    /// `qwen38flashnext`): a refusal names that model's own flags.
    pub scope: &'static str,
    /// The 27B's token embedding in mapped pinned host memory, for the life
    /// of the load (ADR 0062); 0 on Flash-Next, whose embedding is on the
    /// device.
    pub token_embedding_bytes: u64,
    /// The vision tower in mapped pinned host memory, staged into the
    /// prefill scratch for each media encode (ADR 0075): its spans, with
    /// their 4 KiB padding -- the 27B's in the token embedding's allocation,
    /// Flash-Next's vision companion's in one of its own, made before its
    /// residency phase (GitHub #557, ADR 0087). 0 when the tower is on the
    /// device, and without vision.
    pub vision_tower_bytes: u64,
    /// The embedding pool in a mapped pinned allocation of its own, made by
    /// the model's load, which the encode writes and the prefill chunk's
    /// scatter reads in place (ADR 0075, GitHub #415): the load's
    /// `--vision-embedding-pool-mib`, floored and rounded to column pages at
    /// the model's hidden width ([`crate::Vision::pool_bytes`]). 0 when the
    /// pool is on the device, and without vision.
    pub vision_pool_bytes: u64,
    /// The expert pool, pinned for the life of the load: every expert
    /// projection ([`ExpertCatalog::total_bytes`] of the artifact) but a
    /// pinned hot set's, which have no host copy (ADR 0055). 0 on a
    /// device-only load (ADR 0054), whose experts live only in VRAM.
    pub expert_pool_bytes: u64,
    /// The layer buffers experts stream through on their way to VRAM, held
    /// only while the load reads them and freed before it reads the n-gram
    /// hot rows: pageable. A device-only load's every expert (ADR 0054,
    /// [`stream_staging_bytes`](super::load::stream_staging_bytes)), or a
    /// pinned hot set's (ADR 0055,
    /// [`pinned_staging_bytes`](super::load::pinned_staging_bytes)); 0 on a
    /// load that pins nothing beside its expert pool.
    pub load_staging_bytes: u64,
    /// The n-gram table's hot rows held in RAM (spec flash-next/04).
    pub ngram_hot_rows_bytes: u64,
    /// KV-disk's pinned staging windows (spec vram-budget/03).
    pub staging_bytes: u64,
    /// Prompt reuse's host retained slots (`--reuse-retained-host`, spec
    /// flash-next/05): one pinned block of a state image per slot.
    pub retained_host_slots_bytes: u64,
    /// Prompt reuse's KV-RAM arena (`--reuse-kv-host-pool-bytes`, spec
    /// flash-next/05): materialized blobs the device gave up.
    pub kv_ram_arena_bytes: u64,
    /// What the plan must leave of `available_physical_bytes`
    /// (`--model-host-margin-bytes`, [`DEFAULT_HOST_MARGIN_BYTES`] unless
    /// named): not a line, the room the lines may not take.
    pub margin_bytes: u64,
}

/// The host plan the load carries out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostPlan {
    pub request: HostPlanRequest,
    /// What the load holds at its peak: the residency phase's lines (the
    /// expert pool and the layer buffers) or the lines held while serving
    /// (every line but the layer buffers), whichever is more.
    pub total_bytes: u64,
    /// What stays available at that peak: at least the request's margin.
    pub left_bytes: u64,
}

impl HostPlan {
    /// `(name, bytes)` in plan order.
    pub fn entries(&self) -> [(&'static str, u64); HOST_PLAN_LINES] {
        host_lines(&self.request)
    }
}

/// The host plan's lines.
pub const HOST_PLAN_LINES: usize = 9;

/// When a line holds its bytes, in the order a Flash-Next load allocates
/// them (`FlashNextLeaf::open`, then the server's load): the residency phase
/// (the 27B's token embedding, which a Flash-Next load has none of, the
/// vision tower -- Flash-Next's placed before its residency phase, GitHub
/// #557 -- and the expert pool, or a device-only load's layer buffers); then
/// the embedding pool, which the model load makes; then the n-gram
/// hot rows and the KV-RAM arena; the model's sequence pool with the retained
/// host slots; KV-disk's staging last. Nothing the plan holds is freed before
/// the model drops but the layer buffers, which are gone when the residency
/// phase ends, so the plan's peak is that phase or serving.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Held {
    /// From the residency phase for the life of the load.
    FromResidency,
    /// Only during the residency phase.
    DuringResidency,
    /// From after the residency phase for the life of the load.
    AfterResidency,
}

/// The lines in plan order: what the model needs to run first, prompt
/// reuse's last, so a plan short of room names a reuse line -- the one an
/// operator can shrink without losing the model -- whenever giving up reuse
/// would make it fit. The layer buffers follow the experts: a residency
/// phase that does not fit is named before any line serving holds.
fn held_lines(request: &HostPlanRequest) -> [(&'static str, u64, Held); HOST_PLAN_LINES] {
    use Held::*;
    [
        ("token_embedding", request.token_embedding_bytes, FromResidency),
        ("vision_tower", request.vision_tower_bytes, FromResidency),
        ("vision_pool", request.vision_pool_bytes, AfterResidency),
        ("expert_pool", request.expert_pool_bytes, FromResidency),
        ("load_staging", request.load_staging_bytes, DuringResidency),
        ("ngram_hot_rows", request.ngram_hot_rows_bytes, AfterResidency),
        ("staging", request.staging_bytes, AfterResidency),
        ("retained_host_slots", request.retained_host_slots_bytes, AfterResidency),
        ("kv_ram_arena", request.kv_ram_arena_bytes, AfterResidency),
    ]
}

fn host_lines(request: &HostPlanRequest) -> [(&'static str, u64); HOST_PLAN_LINES] {
    held_lines(request).map(|(name, bytes, _)| (name, bytes))
}

/// What a run of lines holds in the residency phase and while serving.
#[derive(Debug, Clone, Copy, Default)]
struct Phases {
    residency: u64,
    serving: u64,
}

impl Phases {
    fn with(self, bytes: u64, held: Held) -> Self {
        let add = |sum: u64, holds: bool| if holds { sum.saturating_add(bytes) } else { sum };
        Self {
            residency: add(self.residency, held != Held::AfterResidency),
            serving: add(self.serving, held != Held::DuringResidency),
        }
    }

    fn peak(self) -> u64 {
        self.residency.max(self.serving)
    }
}

/// The running [`Phases`] of `request`'s lines in plan order: the last is
/// the whole plan's.
fn running_phases(request: &HostPlanRequest) -> [Phases; HOST_PLAN_LINES] {
    let mut phases = Phases::default();
    held_lines(request).map(|(_, bytes, held)| {
        phases = phases.with(bytes, held);
        phases
    })
}

/// A load the host plan refuses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostPlanError {
    /// The plan leaves less than the request's margin of the available
    /// physical memory.
    BelowMargin {
        /// The request's [`HostPlanRequest::scope`].
        scope: &'static str,
        available_bytes: u64,
        /// What the load holds at its peak ([`HostPlan::total_bytes`]).
        planned_bytes: u64,
        margin_bytes: u64,
        /// The first line, in plan order, at which the running peak passes
        /// what the margin leaves usable.
        crossing_line: &'static str,
        lines: [(&'static str, u64); HOST_PLAN_LINES],
    },
}

impl HostPlanError {
    /// What the plan needed available: its peak and the margin.
    pub fn needed_bytes(&self) -> u64 {
        let Self::BelowMargin { planned_bytes, margin_bytes, .. } = self;
        planned_bytes.saturating_add(*margin_bytes)
    }

    /// How much more available memory the plan needed than there was.
    pub fn short_bytes(&self) -> u64 {
        let Self::BelowMargin { available_bytes, .. } = self;
        self.needed_bytes().saturating_sub(*available_bytes)
    }
}

/// For a person, in the binary units the plan is laid out in: what the load
/// needed, what it had, how far short it fell, and what would make room.
/// The exact bytes are the refusal's log event's
/// (`ignis.runtime.flash_next_host_plan_refused`) and `GET /v1/models`'s.
impl std::fmt::Display for HostPlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self::BelowMargin {
            scope,
            available_bytes,
            planned_bytes,
            margin_bytes,
            crossing_line,
            lines,
        } = self;
        let line = |name: &str| lines.iter().find(|(line, _)| *line == name).map_or(0, |(_, bytes)| *bytes);
        write!(
            f,
            "not enough RAM: the load holds {} and keeps {} free for the system, so it needs {} \
             available, but only {} is ({} short). ",
            human_bytes(*planned_bytes),
            human_bytes(*margin_bytes),
            human_bytes(self.needed_bytes()),
            human_bytes(*available_bytes),
            human_bytes(self.short_bytes()),
        )?;
        match *crossing_line {
            "token_embedding" => write!(
                f,
                "Even the token embedding alone ({}) does not fit in pinned memory: close other applications",
                human_bytes(line("token_embedding"))
            ),
            // ADR 0075: a `host` start never falls back to the device, so the
            // refusal names both ways out, for the tower and the pool together.
            // GitHub #557: Flash-Next's tower is its vision companion's, with
            // no token embedding to fit before it.
            "vision_tower" => {
                let fits = if line("token_embedding") > 0 { "The token embedding fits, the" } else { "The" };
                match line("vision_pool") {
                    0 => write!(
                        f,
                        "{fits} vision tower ({}) does not: keep it in VRAM {VISION_WAYS_OUT}",
                        human_bytes(line("vision_tower"))
                    ),
                    pool => write!(
                        f,
                        "{fits} vision tower ({}) and its embedding pool ({}) do not: keep them in VRAM \
                         {VISION_WAYS_OUT}",
                        human_bytes(line("vision_tower")),
                        human_bytes(pool)
                    ),
                }
            }
            "vision_pool" => {
                let fits = if line("token_embedding") > 0 {
                    "The token embedding and the vision tower fit"
                } else {
                    "The vision tower fits"
                };
                write!(
                    f,
                    "{fits}, the embedding pool ({}) does not: keep them in VRAM {VISION_WAYS_OUT}",
                    human_bytes(line("vision_pool"))
                )
            }
            // GitHub #557: a Flash-Next vision load's tower and pool come
            // before its experts, and dropping them is a way out.
            "expert_pool" => match line("vision_tower") + line("vision_pool") {
                0 => write!(
                    f,
                    "Even the experts alone ({}) do not fit: close other applications",
                    human_bytes(line("expert_pool"))
                ),
                vision => write!(
                    f,
                    "The experts ({}) do not fit beside the vision tower and its embedding pool ({}): keep those in \
                     VRAM {VISION_WAYS_OUT}",
                    human_bytes(line("expert_pool")),
                    human_bytes(vision)
                ),
            },
            "load_staging" => f.write_str(
                "The experts' layer buffers do not fit while the load reads them into VRAM: close other applications",
            ),
            "ngram_hot_rows" => f.write_str(
                "The experts fit, the n-gram hot rows do not: hold fewer (--ngram-hot-bytes) or close other applications",
            ),
            "staging" => {
                let fits = if line("token_embedding") > 0 {
                    "The token embedding fits"
                } else {
                    "The experts and the n-gram hot rows fit"
                };
                write!(
                    f,
                    "{fits}, KV-disk's staging buffers do not: --{scope}-kv-disk-bytes 0 drops them, or close \
                     other applications"
                )
            }
            "retained_host_slots" => write!(
                f,
                "The model fits, prompt reuse's retained host slots do not: fewer of them \
                 (--{scope}-reuse-retained-host) or close other applications",
            ),
            "kv_ram_arena" => write!(
                f,
                "The model and its retained slots fit, the KV-RAM arena does not: a smaller one \
                 (--{scope}-reuse-kv-host-pool-bytes, 0 turns it off) or close other applications",
            ),
            _ => f.write_str("Close other applications"),
        }?;
        f.write_str(". Plan: ")?;
        // The lines the load holds: the model's own (the 27B's table, or
        // Flash-Next's experts) and what it was configured to pin. The layer
        // buffers only where a load streams experts through them (device-only,
        // or a pinned hot set's), and said apart: the peak does not add them to
        // the lines serving holds.
        let listed = lines.iter().filter(|&&(_, bytes)| bytes > 0);
        for (i, (name, bytes)) in listed.enumerate() {
            write!(f, "{}{} {}", if i == 0 { "" } else { ", " }, line_label(name), human_bytes(*bytes))?;
            if *name == "load_staging" {
                f.write_str(" (while the experts load)")?;
            }
        }
        write!(f, "; margin {} (--{scope}-model-host-margin-bytes).", human_bytes(*margin_bytes))
    }
}

impl std::error::Error for HostPlanError {}

/// What follows "keep them in VRAM" when the `host` vision residency's tower
/// or pool does not fit (ADR 0075): the setting that does so, and vision off.
/// One text for this refusal and for a pin the host refuses after the plan
/// passed (the server's `qwen27b_pin_refused`).
pub const VISION_WAYS_OUT: &str =
    "(vision.residency: device, --vision-residency device), turn vision off, or close other applications";

/// A plan line as the refusal names it to a person.
fn line_label(name: &str) -> &str {
    match name {
        "token_embedding" => "token embedding",
        "vision_tower" => "vision tower",
        "vision_pool" => "embedding pool",
        "expert_pool" => "experts",
        "load_staging" => "expert layer buffers",
        "ngram_hot_rows" => "n-gram hot rows",
        "retained_host_slots" => "retained host slots",
        "kv_ram_arena" => "KV-RAM arena",
        other => other,
    }
}

/// `4 GiB`, `35.2 GiB`, `992 MiB`, `512 KiB`, `100 bytes`: binary units,
/// whole GiB without a decimal, one decimal otherwise, MiB and KiB rounded.
pub fn human_bytes(bytes: u64) -> String {
    const MIB: u64 = 1 << 20;
    const KIB: u64 = 1 << 10;
    if bytes >= GIB {
        if bytes % GIB == 0 {
            format!("{} GiB", bytes / GIB)
        } else {
            format!("{:.1} GiB", bytes as f64 / GIB as f64)
        }
    } else if bytes >= MIB {
        format!("{} MiB", (bytes as f64 / MIB as f64).round() as u64)
    } else if bytes >= KIB {
        format!("{} KiB", (bytes as f64 / KIB as f64).round() as u64)
    } else {
        format!("{bytes} bytes")
    }
}

/// Lay the host plan out, or refuse the load.
pub fn plan_host(request: &HostPlanRequest) -> Result<HostPlan, HostPlanError> {
    let lines = host_lines(request);
    let running = running_phases(request);
    let total = running[HOST_PLAN_LINES - 1].peak();
    let usable = request
        .available_physical_bytes
        .saturating_sub(request.margin_bytes);
    if total > usable {
        let crossing_line = lines
            .iter()
            .zip(running)
            .find(|(_, phases)| phases.peak() > usable)
            .map_or(lines[0].0, |((name, _), _)| *name);
        return Err(HostPlanError::BelowMargin {
            scope: request.scope,
            available_bytes: request.available_physical_bytes,
            planned_bytes: total,
            margin_bytes: request.margin_bytes,
            crossing_line,
            lines,
        });
    }
    Ok(HostPlan {
        request: *request,
        total_bytes: total,
        left_bytes: request.available_physical_bytes - total,
    })
}

/// What the host plan leaves its n-gram hot-row line (`--ngram-hot-bytes
/// auto`, GitHub #306): the available memory past the margin and every
/// other line held while serving. The residency phase's layer buffers are
/// freed before the rows are read, so they take none of it (GitHub #329);
/// a residency phase that does not fit on its own leaves 0.
/// `request.ngram_hot_rows_bytes` is not read, so, when the residency phase
/// fits, a line no larger than this is one [`plan_host`] accepts.
pub fn ngram_hot_rows_room(request: &HostPlanRequest) -> u64 {
    let others = running_phases(&HostPlanRequest { ngram_hot_rows_bytes: 0, ..*request })[HOST_PLAN_LINES - 1];
    let usable = request
        .available_physical_bytes
        .saturating_sub(request.margin_bytes);
    if others.residency > usable {
        return 0;
    }
    usable.saturating_sub(others.serving)
}

/// The sidecar's `expert_traffic`: calibration selections per (layer,
/// expert), layer-major, checked against the catalog it describes. Both the
/// pool split and the warm start read it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertTraffic {
    experts: u16,
    counts: Vec<u64>,
}

/// Traffic that does not cover the catalog's experts exactly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrafficMismatch {
    pub expected: usize,
    pub got: usize,
}

impl std::fmt::Display for TrafficMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "the expert traffic counts {} experts, the model has {}",
            self.got, self.expected
        )
    }
}

impl std::error::Error for TrafficMismatch {}

impl ExpertTraffic {
    /// `counts` holds `layers × experts` entries of `catalog`, layer-major.
    pub fn new(catalog: &ExpertCatalog, counts: Vec<u64>) -> Result<Self, TrafficMismatch> {
        let expected = usize::from(catalog.layers()) * usize::from(catalog.experts());
        if counts.len() != expected {
            return Err(TrafficMismatch {
                expected,
                got: counts.len(),
            });
        }
        Ok(Self {
            experts: catalog.experts(),
            counts,
        })
    }

    /// `(layer, expert, selections)` for every expert, layer-major.
    fn per_expert(&self) -> impl Iterator<Item = (u16, u16, u64)> + '_ {
        let experts = usize::from(self.experts);
        self.counts
            .iter()
            .enumerate()
            .map(move |(i, &count)| ((i / experts) as u16, (i % experts) as u16, count))
    }
}

/// What the expert cache line is made from.
#[derive(Debug, Clone, Copy)]
pub struct ExpertCacheRequest<'a> {
    /// The VRAM plan's budget ([`crate::vram::VramPlan::budget_bytes`]).
    pub budget_bytes: u64,
    /// Everything the VRAM plan placed, the named KV pool included
    /// ([`crate::vram::VramPlan::total_bytes`]): non-expert weights, the
    /// CUDA context, workspaces, graphs, lane state, KV.
    pub planned_bytes: u64,
    /// [`prefill_staging_ring_bytes`].
    pub staging_ring_bytes: u64,
    /// [`residency_table_bytes`].
    pub table_bytes: u64,
    /// The family's floor for a real load ([`expert_cache_floor_bytes`]).
    pub floor_bytes: u64,
    /// `--vram-allow-expert-cache-below-floor` (ADR 0045), the server's default
    /// (GitHub #923): a cache below the floor is planned anyway, flagged
    /// [`ExpertCachePlan::below_floor`] for the load's warning, instead of
    /// refused. The class minimum still refuses.
    pub allow_below_floor: bool,
    /// The artifact's experts: slot bytes and projections per class.
    pub catalog: &'a ExpertCatalog,
    /// The sidecar's calibration traffic over `catalog`'s experts.
    pub traffic: &'a ExpertTraffic,
    /// [`min_slots_per_class`]: what every populated class gets first.
    pub min_slots: u32,
}

/// One class's pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ClassPool {
    pub slots: u32,
    pub bytes: u64,
}

/// The expert cache line and its pools.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExpertCachePlan {
    /// The line: budget − planned − staging ring − tables.
    pub cache_bytes: u64,
    /// Indexed by class slot ([`KClass::index`]). Their sum is at most `cache_bytes`,
    /// short of it by less than one slot of some class, or two on the solo
    /// read's loan, whose short classes take whole slots from the others
    /// (GitHub #1016, [`solo_loan_pools`](super::lend::solo_loan_pools)).
    pub pools: [ClassPool; KClass::COUNT],
    pub staging_ring_bytes: u64,
    pub table_bytes: u64,
    /// The decode hit rate these pools are expected to reach from the
    /// calibration rates alone: each class one LRU over its slots, a
    /// projection resident with the Che probability of [`plan_expert_cache`].
    /// Printed beside the cache (spec user story 3) to show what a smaller
    /// cache costs. It sees no locality, which real routing has: on the
    /// study's routing at 21.5 GB it reads 73.8% where the replay measures
    /// 94.5%, so read it as a floor and compare plans by it, not tok/s.
    pub expected_hit_rate: f64,
    /// The cache is below the request's floor, planned because the request
    /// allowed it (`--vram-allow-expert-cache-below-floor`, on by default).
    pub below_floor: bool,
    /// The catalog's classes, which the load's per-class lines name
    /// (`ignis.runtime.flash_next_pinned_experts`).
    pub classes: ClassSet,
}

impl ExpertCachePlan {
    /// Slots per class: the policy model's
    /// [`PolicyConfig::capacity`](super::policy::PolicyConfig::capacity).
    pub fn capacity(&self) -> [u32; KClass::COUNT] {
        std::array::from_fn(|i| self.pools[i].slots)
    }

    /// What the pools hold.
    pub fn pooled_bytes(&self) -> u64 {
        self.pools.iter().map(|p| p.bytes).sum()
    }

    /// The LRU's bytes beside the fixed part `fixed`, which these pools gave
    /// its slots (GitHub #857).
    pub fn lru_bytes(&self, fixed: &PinnedExperts) -> u64 {
        self.pooled_bytes().saturating_sub(fixed.bytes)
    }

    /// `(name, bytes)` of residency's VRAM lines, in plan order, beside the
    /// ones [`crate::vram::VramLines::entries`] prints.
    pub fn entries(&self) -> [(&'static str, u64); 3] {
        [
            ("expert_cache", self.cache_bytes),
            ("prefill_staging", self.staging_ring_bytes),
            ("residency_tables", self.table_bytes),
        ]
    }
}

/// A load the expert cache line refuses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExpertCachePlanError {
    /// What the plan leaves is below the floor.
    BelowFloor {
        cache_bytes: u64,
        floor_bytes: u64,
        budget_bytes: u64,
        planned_bytes: u64,
        staging_ring_bytes: u64,
        table_bytes: u64,
    },
    /// What the plan leaves cannot hold every class's minimum: one decode
    /// step's selection and lookahead.
    BelowClassMinimum {
        cache_bytes: u64,
        needed_bytes: u64,
        min_slots: u32,
    },
}

impl std::fmt::Display for ExpertCachePlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (cache_bytes, floor_bytes, budget_bytes, planned_bytes, staging_ring_bytes, table_bytes) =
            match *self {
                Self::BelowFloor {
                    cache_bytes,
                    floor_bytes,
                    budget_bytes,
                    planned_bytes,
                    staging_ring_bytes,
                    table_bytes,
                } => (cache_bytes, floor_bytes, budget_bytes, planned_bytes, staging_ring_bytes, table_bytes),
                Self::BelowClassMinimum {
                    cache_bytes,
                    needed_bytes,
                    min_slots,
                } => {
                    return write!(
                        f,
                        "the VRAM expert cache would get {cache_bytes} bytes, short of the \
                         {needed_bytes} its K-class pools need for {min_slots} slots each, one \
                         decode step's selection and lookahead"
                    );
                }
            };
        // GitHub #857: the floor is the family's, and the bytes missing are
        // what the settings below must free.
        let missing = floor_bytes - cache_bytes;
        write!(
            f,
            "the VRAM expert cache would get {cache_bytes} bytes, {missing} bytes below its \
             {floor_bytes}-byte floor: the {budget_bytes}-byte VRAM budget holds {planned_bytes} for the weights, \
             workspaces, graphs and KV pool, {staging_ring_bytes} for the prefill staging ring \
             and {table_bytes} for residency's tables; shrink the KV pool (a smaller \
             --vram-kv-pool-bytes, or a shorter --model-max-context at one lane), the prefill chunk, \
             --vram-headroom-bytes or --reuse-retained-device, turn the drafter off (--spec-backend off), \
             let a context you did not set pay part of the shortfall (a lower --vram-context-priority), \
             or close what holds VRAM on the desktop; \
             --vram-allow-expert-cache-below-floor true, its default, (or a lower --vram-expert-cache-floor-bytes) \
             starts anyway, with a warning: writing slows roughly in proportion to the bytes the cache lacks"
        )
    }
}

impl std::error::Error for ExpertCachePlanError {}

/// The expert cache line and its split, or a refusal below the floor, which a
/// cache that holds every expert has none of.
///
/// Every class with projections first gets `min(min_slots, projections)`
/// slots. The rest is split the way **one LRU over all classes** would hold
/// it: each class gets the bytes such an LRU of that size is expected to
/// keep of it, from the calibration selection rates (the Che approximation:
/// a projection selected at rate λ is resident with probability
/// `1 − e^(−λT)`, with `T` set so the expected bytes fill the cache). Whole
/// slots are floored, and what flooring leaves goes one slot at a time to
/// the classes with the largest remainders that still fit.
///
/// The pools start from this split, which rebalancing then moves with the
/// decode traffic (ADR 0107) and which stays for the load with it off, so
/// it is the static split closest
/// to the single LRU the study simulated: splitting by raw byte traffic
/// starves the K = 2 classes, whose many cold experts an LRU keeps far more
/// of than their traffic suggests, and cost 1.5x the simulated three-lane
/// residency on the study's routing (`expert_residency_study_replay.rs`).
pub fn plan_expert_cache(
    request: &ExpertCacheRequest<'_>,
) -> Result<ExpertCachePlan, ExpertCachePlanError> {
    let cache = request
        .budget_bytes
        .saturating_sub(request.planned_bytes)
        .saturating_sub(request.staging_ring_bytes)
        .saturating_sub(request.table_bytes);
    // GitHub #804: the floor is for a cache that misses, and one that holds the
    // whole catalog never does, however small the catalog is.
    let whole = holds_every_expert(request.catalog, cache);
    let below_floor = !whole && cache < request.floor_bytes;
    if below_floor && !request.allow_below_floor {
        return Err(ExpertCachePlanError::BelowFloor {
            cache_bytes: cache,
            floor_bytes: request.floor_bytes,
            budget_bytes: request.budget_bytes,
            planned_bytes: request.planned_bytes,
            staging_ring_bytes: request.staging_ring_bytes,
            table_bytes: request.table_bytes,
        });
    }

    let catalog = request.catalog;
    let slot_bytes: [u64; KClass::COUNT] = std::array::from_fn(|i| catalog.slot_bytes_at(i));
    let projections = catalog.class_counts();
    // A cache that holds the whole catalog (ADR 0045's resident load) gives
    // every class all of its projections. The split below models an LRU of
    // calibration traffic, which holds no never-selected projection and
    // floors each class's share: at exactly the catalog's bytes it left 244
    // projections slotless at one lane and 1,944 at eight (1.2 GB unused) on
    // the trellis-a25 artifact, so those were copied from RAM on a miss.
    if whole {
        let pools = std::array::from_fn(|i| ClassPool { slots: projections[i] as u32, bytes: projections[i] * slot_bytes[i] });
        return Ok(ExpertCachePlan {
            cache_bytes: cache,
            pools,
            staging_ring_bytes: request.staging_ring_bytes,
            table_bytes: request.table_bytes,
            // Every projection resident: every selection hits.
            expected_hit_rate: 1.0,
            below_floor,
            classes: catalog.class_set(),
        });
    }
    let mut slots: [u64; KClass::COUNT] =
        std::array::from_fn(|i| u64::from(request.min_slots).min(projections[i]));
    let needed: u64 = (0..KClass::COUNT).map(|i| slots[i] * slot_bytes[i]).sum();
    if needed > cache {
        return Err(ExpertCachePlanError::BelowClassMinimum {
            cache_bytes: cache,
            needed_bytes: needed,
            min_slots: request.min_slots,
        });
    }
    let mut left = cache - needed;

    let target = expected_lru_bytes(catalog, request.traffic, left);
    let mut remainder = [0f64; KClass::COUNT];
    for i in 0..KClass::COUNT {
        if slot_bytes[i] == 0 {
            continue;
        }
        let exact = target[i] / slot_bytes[i] as f64;
        let more = (exact.floor() as u64).min(projections[i] - slots[i]);
        slots[i] += more;
        left = left.saturating_sub(more * slot_bytes[i]);
        remainder[i] = exact - more as f64;
    }
    let mut order: Vec<usize> = (0..KClass::COUNT).collect();
    order.sort_by(|&a, &b| remainder[b].total_cmp(&remainder[a]).then(a.cmp(&b)));
    for i in order {
        if slots[i] < projections[i] && slot_bytes[i] > 0 && slot_bytes[i] <= left {
            slots[i] += 1;
            left -= slot_bytes[i];
        }
    }

    let pools = std::array::from_fn(|i| ClassPool {
        slots: slots[i] as u32,
        bytes: slots[i] * slot_bytes[i],
    });
    Ok(ExpertCachePlan {
        cache_bytes: cache,
        pools,
        staging_ring_bytes: request.staging_ring_bytes,
        table_bytes: request.table_bytes,
        expected_hit_rate: expected_hit_rate(catalog, request.traffic, &slots),
        below_floor,
        classes: catalog.class_set(),
    })
}

/// Every selected projection's `(class, bytes, selections)`, and per class
/// the bytes of the never-selected ones.
fn selected_projections(
    catalog: &ExpertCatalog,
    traffic: &ExpertTraffic,
) -> (Vec<(usize, f64, f64)>, [f64; KClass::COUNT]) {
    let mut selected = Vec::new();
    let mut idle = [0f64; KClass::COUNT];
    for (layer, expert, count) in traffic.per_expert() {
        for projection in Projection::ALL {
            let id = ProjectionId::new(layer, expert, projection);
            let class = catalog.class_of(id).index();
            let bytes = catalog.bytes(id) as f64;
            if count > 0 {
                selected.push((class, bytes, count as f64));
            } else {
                idle[class] += bytes;
            }
        }
    }
    (selected, idle)
}

/// The characteristic time `T` at which `Σ weight · (1 − e^(−rate·T))`
/// reaches `target`, which must lie below the sum of the weights. Bisected
/// on a log scale.
fn che_time(items: &[(f64, f64)], target: f64) -> f64 {
    let held = |t: f64| -> f64 { items.iter().map(|(w, r)| w * -(-r * t).exp_m1()).sum() };
    let (mut lo, mut hi) = (1e-9f64, 1.0f64);
    while held(hi) < target {
        hi *= 2.0;
    }
    for _ in 0..200 {
        let mid = (lo * hi).sqrt();
        if held(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// The share of calibration selections that would hit pools of `slots`,
/// each class one LRU over its own slots (the Che approximation per class).
pub(crate) fn expected_hit_rate(catalog: &ExpertCatalog, traffic: &ExpertTraffic, slots: &[u64; KClass::COUNT]) -> f64 {
    let (selected, _) = selected_projections(catalog, traffic);
    let rate_sum: f64 = selected.iter().map(|(_, _, c)| c).sum();
    if rate_sum == 0.0 {
        return 0.0;
    }
    let mut hits = 0.0;
    for class in 0..KClass::COUNT {
        // Weight 1 per projection: the pool holds `slots` of them.
        let items: Vec<(f64, f64)> = selected
            .iter()
            .filter(|(c, _, _)| *c == class)
            .map(|(_, _, count)| (1.0, count / rate_sum))
            .collect();
        let capacity = slots[class] as f64;
        if capacity >= items.len() as f64 {
            hits += items.iter().map(|(_, r)| r).sum::<f64>();
        } else if capacity > 0.0 {
            let t = che_time(&items, capacity);
            hits += items.iter().map(|(_, r)| r * -(-r * t).exp_m1()).sum::<f64>();
        }
    }
    hits
}

/// Bytes per class that one LRU of `cache` bytes over every projection is
/// expected to hold (the Che approximation, see [`plan_expert_cache`]). A
/// cache larger than every selected projection holds them all, and its rest
/// is shared by the never-selected bytes of each class.
fn expected_lru_bytes(catalog: &ExpertCatalog, traffic: &ExpertTraffic, cache: u64) -> [f64; KClass::COUNT] {
    let (selected, idle) = selected_projections(catalog, traffic);
    let cache = cache as f64;
    let total: f64 = selected.iter().map(|(_, b, _)| b).sum();
    let mut out = [0f64; KClass::COUNT];
    if total <= cache {
        for (class, bytes, _) in &selected {
            out[*class] += bytes;
        }
        let idle_total: f64 = idle.iter().sum();
        if idle_total > 0.0 {
            for i in 0..KClass::COUNT {
                out[i] += (cache - total).min(idle_total) * idle[i] / idle_total;
            }
        }
        return out;
    }
    let rate_sum: f64 = selected.iter().map(|(_, _, c)| c).sum();
    let items: Vec<(f64, f64)> = selected.iter().map(|(_, b, c)| (*b, c / rate_sum)).collect();
    let t = che_time(&items, cache);
    for (class, bytes, count) in &selected {
        out[*class] += bytes * -(-(count / rate_sum) * t).exp_m1();
    }
    out
}

/// The slots a class needs so that no decode step can be refused and its
/// prefetches still find room: every lane's selection and every lane's
/// lookahead, as if all of them fell in that one class.
pub fn min_slots_per_class(lanes: u32, top_k: u32, prefetch_width: u32) -> u32 {
    lanes * (top_k + prefetch_width)
}

/// The decode prefetch budget that served Flash-Next best at one lane, at
/// the 262K x 3-lane default (GitHub #306,
/// `docs/findings/2026-10-06-flash-next-decode-round.md`): 0.67x the
/// 1.75 MB the earlier rule gave every step. Less prefetch is then still
/// copying at the next layer's join.
pub const MEASURED_ONE_ROW_PREFETCH_BUDGET_BYTES: u64 = 1_172_500;

/// The same at three lanes: 1.5x the 1.75 MB. Three lanes' misses saturate
/// the link, and a larger budget's prefetches displace demand bytes.
pub const MEASURED_THREE_ROW_PREFETCH_BUDGET_BYTES: u64 = 2_625_000;

/// The default decode prefetch budget: the line through the two measured
/// points (1,172,500 B at one row, 726,250 B more per further row), so it
/// follows the rows each step decodes — the lanes decoding now, or a verify
/// round's columns — not the lanes configured. No floor: at one row a
/// gate/up projection at K >= 3 (1.24-1.65 MB) is never prefetched, which
/// served faster than the old floor of one such projection.
pub fn default_prefetch_budget() -> PrefetchBudget {
    let per_row = (MEASURED_THREE_ROW_PREFETCH_BUDGET_BYTES - MEASURED_ONE_ROW_PREFETCH_BUDGET_BYTES) / 2;
    PrefetchBudget { one_row_bytes: MEASURED_ONE_ROW_PREFETCH_BUDGET_BYTES, per_row_bytes: per_row }
}

/// The prefill staging ring of a residency that fixes nothing: two whole
/// layers, each as large as the heaviest layer's projections. The most a ring
/// is ([`staging_ring_bytes_outside`] with no fixed part), and what the VRAM
/// plan places before the split is known ([`settle_staging_ring`]).
pub fn prefill_staging_ring_bytes(catalog: &ExpertCatalog) -> u64 {
    let heaviest = (0..catalog.layers())
        .map(|layer| catalog.layer_bytes(layer))
        .max()
        .unwrap_or(0);
    2 * heaviest
}

/// The prefill staging ring beside the fixed part `fixed` (GitHub #858): two
/// halves, each as large as the heaviest layer's projections outside the
/// fixed part -- the most one chunk can stage in a layer, since a fixed
/// projection is always a hit and is never staged -- one for the layer being
/// computed, one for the layer its lookahead fills. The LRU's projections
/// count as non-resident: a chunk can evict them. The device refuses a smaller
/// half (`ignis_residency_create`).
pub fn staging_ring_bytes_outside(catalog: &ExpertCatalog, fixed: &PinnedExperts) -> u64 {
    let mut fixed_in = vec![0u64; usize::from(catalog.layers())];
    for &id in &fixed.projections {
        fixed_in[usize::from(id.layer)] += catalog.bytes(id);
    }
    let heaviest = (0..catalog.layers())
        .map(|layer| catalog.layer_bytes(layer) - fixed_in[usize::from(layer)])
        .max()
        .unwrap_or(0);
    2 * heaviest
}

/// Whether an expert cache of `cache_bytes` holds every projection of
/// `catalog`: its residency is then device-only (ADR 0054) -- every
/// projection has its slot, there is no host pool, and no step misses.
pub fn holds_every_expert(catalog: &ExpertCatalog, cache_bytes: u64) -> bool {
    cache_bytes >= catalog.total_bytes()
}

/// The prefill staging ring a residency with an expert cache of
/// `cache_bytes` and the fixed part `fixed` reserves: none when the cache
/// [`holds_every_expert`], since with no miss nothing stages (GitHub #329
/// item 2), else two layers of the projections outside the fixed part
/// ([`staging_ring_bytes_outside`], GitHub #858).
pub fn staging_ring_bytes_for(catalog: &ExpertCatalog, cache_bytes: u64, fixed: &PinnedExperts) -> u64 {
    if holds_every_expert(catalog, cache_bytes) { 0 } else { staging_ring_bytes_outside(catalog, fixed) }
}

/// The prefill staging ring a load reserves, and lends, beside the VRAM
/// plan's ring `planned` (GitHub #858): its own ([`staging_ring_bytes_for`]),
/// or the plan's where that is wider. [`settle_staging_ring_keeping_items`]
/// keeps the placed ring of two whole layers where the load's own holds no
/// image item, and the load then reserves that one, so the plan, the load
/// and the device's item bound name one ring. A device-only load reserves
/// none whatever the plan's; a `planned` of 0 is the load's own.
pub fn staging_ring_bytes_reserved(catalog: &ExpertCatalog, cache_bytes: u64, fixed: &PinnedExperts, planned: u64) -> u64 {
    match staging_ring_bytes_for(catalog, cache_bytes, fixed) {
        0 => 0,
        own => own.max(planned),
    }
}

/// The most passes [`settle_staging_ring`] makes: each moves the cache by
/// what the ring gave back, and the fixed part's share of those bytes in the
/// heaviest layer -- a layer's worth of an even spread -- is all the next
/// ring gives back, so the bytes still moving shrink by about the layers'
/// count a pass.
const STAGING_RING_SETTLE_PASSES: usize = 8;

/// The VRAM plan `vram` with its staging ring sized on the projections
/// outside the fixed part (GitHub #858). The offloaded plan places today's
/// ring, two whole layers ([`prefill_staging_ring_bytes`]); the expert cache
/// and the ring then share what that leaves them, the **room**. `ring_at`
/// is the ring a load whose expert cache holds the bytes it is given
/// reserves -- its split's fixed part's ([`staging_ring_bytes_for`]) -- or
/// `None` where that load is refused.
///
/// The cache takes what each ring gives back, and the ring follows the larger
/// fixed part it then holds, for at most `STAGING_RING_SETTLE_PASSES`
/// passes. Each pass's cache is larger and its ring no larger, so cache and
/// ring never pass the room; the plan keeps the last pair, whose ring is the
/// one the load reserves at that cache, so the plan, the load and the
/// device's check name one ring. A pass whose ring would grow (the split
/// moves a class's slots by its rounding) ends the walk, and the room the
/// last ring gave back, if any, stays unplaced.
/// A resident plan, which places no ring, a load refused at the plan's own
/// cache, and a split that fixes nothing are the plan as it came.
pub fn settle_staging_ring(vram: &crate::VramPlan, mut ring_at: impl FnMut(u64) -> Option<u64>) -> crate::VramPlan {
    let placed = vram.staging_ring_bytes;
    if placed == 0 {
        return vram.clone();
    }
    let room = vram.expert_cache_bytes + placed;
    let mut cache = vram.expert_cache_bytes;
    let ring = match ring_at(cache) {
        Some(ring) if ring < placed => ring,
        _ => return vram.clone(),
    };
    let mut ring = ring;
    for _ in 0..STAGING_RING_SETTLE_PASSES {
        let wider = room - ring;
        if wider == cache {
            break;
        }
        match ring_at(wider) {
            Some(next) if next <= ring => (cache, ring) = (wider, next),
            _ => break,
        }
    }
    let mut settled = vram.clone();
    settled.staging_ring_bytes = ring;
    settled.residency_bytes = vram.residency_bytes - placed + ring;
    settled.expert_cache_bytes = cache;
    settled.total_bytes = vram.total_bytes - placed - vram.expert_cache_bytes + ring + cache;
    settled.oversubscribed = settled.total_bytes > settled.free_at_start_bytes;
    settled
}

/// [`settle_staging_ring`] for a load whose image encode runs in the ring
/// (GitHub #858, ADR 0087): `item_bound` is the largest image item a ring of
/// the bytes it is given holds, 0 where it holds none. A ring whose bound is
/// 0 where the placed ring's is not ends the walk as a refused load does, so
/// the plan keeps the last ring with an item above 0, or the placed one,
/// which the load then reserves although its own at that cache holds no
/// item ([`staging_ring_bytes_reserved`]): a load the placed ring allowed
/// vision on still allows it. Where the placed
/// ring allows none, or the load has no vision (a bound of 0 at every ring),
/// it settles as [`settle_staging_ring`] does.
pub fn settle_staging_ring_keeping_items(
    vram: &crate::VramPlan,
    mut ring_at: impl FnMut(u64) -> Option<u64>,
    mut item_bound: impl FnMut(u64) -> u32,
) -> crate::VramPlan {
    if vram.staging_ring_bytes == 0 || item_bound(vram.staging_ring_bytes) == 0 {
        return settle_staging_ring(vram, ring_at);
    }
    settle_staging_ring(vram, |cache| ring_at(cache).filter(|&ring| item_bound(ring) > 0))
}

/// Per projection, what the leaf's residency keeps (`kernel/src/residency.cu`):
/// its slot-table entry as the expert kernels read it (16 bytes), its state
/// (class, K, host offset, slot, flags: 15 bytes) and the LRU entry of the
/// slot it may hold (owner and stamp: 12 bytes), rounded up.
pub const TABLE_BYTES_PER_PROJECTION: u64 = 48;

/// Residency's device tables, an upper bound of the leaf's own line
/// (`ignis_residency_plan_bytes`'s `tables`, which a cuda load reserves): the
/// per-projection tables counted for as many slots as there are projections,
/// so it does not depend on the cache split it is subtracted before; two
/// copy-job lists and the ring's key lists of one layer each; the lookahead
/// ranking of a chunk; and the scalars and allocation rounding.
pub fn residency_table_bytes(layers: u64, experts: u64, max_tokens: u64, lookahead_width: u64) -> u64 {
    let keys = layers * experts * 2;
    keys * TABLE_BYTES_PER_PROJECTION + 2 * (2 * experts) * (24 + 4) + max_tokens * lookahead_width * 4 + 16 * 1024
}

/// The load's **pinned hot set** (GitHub #329 item 12,
/// `docs/findings/2026-10-18-partial-exclusive-expert-pool.md`): experts held
/// in VRAM for the load's whole life, each projection in a slot of its
/// class's pool that the LRU gives up, so the host expert pool keeps no copy
/// of them.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PinnedExperts {
    /// Both projections of each pinned expert, gate/up first, hottest expert
    /// first.
    pub projections: Vec<ProjectionId>,
    /// Pinned projections per class, indexed by class slot ([`KClass::index`]).
    pub per_class: [u32; KClass::COUNT],
    /// What they weigh: the bytes the host pool no longer holds.
    pub bytes: u64,
}

impl PinnedExperts {
    pub fn is_empty(&self) -> bool {
        self.projections.is_empty()
    }

    pub fn experts(&self) -> usize {
        self.projections.len() / 2
    }

    /// The LRU's slots per class: `pools` (the split's
    /// [`ExpertCachePlan::capacity`]) less the pinned ones.
    pub fn lru_capacity(&self, pools: [u32; KClass::COUNT]) -> [u32; KClass::COUNT] {
        std::array::from_fn(|i| pools[i].saturating_sub(self.per_class[i]))
    }

    /// Whether each projection of `catalog` is pinned, in key order
    /// (`(layer · experts + expert) · 2 + projection`).
    pub fn by_key(&self, catalog: &ExpertCatalog) -> Vec<bool> {
        let experts = usize::from(catalog.experts());
        let mut keys = vec![false; usize::from(catalog.layers()) * experts * 2];
        for id in &self.projections {
            keys[(usize::from(id.layer) * experts + usize::from(id.expert)) * 2 + usize::from(id.projection == Projection::Down)] =
                true;
        }
        keys
    }
}

/// A pinned hot set the expert cache cannot hold (`flash_next::pinned_experts`,
/// GitHub #329 item 12): the bytes asked, the most whole experts it can pin
/// while every K class keeps `keep` LRU slots, and the widest decode step
/// those are for -- `rows` rows at `lanes` lanes, more rows than lanes when it
/// is a verify round.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinRefused {
    pub asked: u64,
    pub most: u64,
    pub keep: u32,
    pub rows: u32,
    pub lanes: u32,
}

impl PinRefused {
    /// The refusal, naming the budget as `named`: where the operator set it
    /// (the flag, the environment variable, the file key or the profile, as
    /// the server's config spells it).
    pub fn naming(&self, named: &str) -> String {
        let Self { asked, most, keep, rows, lanes } = *self;
        let at = match lanes {
            1 => "1 lane".to_owned(),
            n => format!("{n} lanes"),
        };
        let step = if rows > lanes {
            format!("{rows} rows: a verify round, lanes x (drafts + 1), at {at}")
        } else {
            format!("{rows} rows: {at}")
        };
        format!(
            "`{named}` asks for {asked} bytes ({}) of pinned experts, but this expert cache can pin at most \
             {most} bytes ({}) of whole experts while every K class keeps {keep} LRU slots for the widest \
             decode step ({step}). Ask for at most {most} bytes, or 0 for no pinned experts",
            human_bytes(asked),
            human_bytes(most),
        )
    }
}

/// Named by its flag, for a load no config resolved.
impl std::fmt::Display for PinRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.naming("--vram-pinned-expert-bytes"))
    }
}

impl std::error::Error for PinRefused {}

/// How an offloaded expert model's expert cache is split between its **fixed
/// part** and its **LRU** (GitHub #857, ADR 0055). The fixed part is the
/// **pinned hot set**: calibration-hottest whole experts held in their slots
/// for the load's whole life, with no copy in the expert pool. The LRU is the
/// rest, whose projections keep their copy there. One field decides the split.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertSplit {
    /// The pinned hot set's bytes (`vram.pinned_expert_bytes`): whole experts
    /// until their bytes reach these ([`pin_hot_experts`]), the LRU taking
    /// the rest. `Fixed(0)` fixes nothing: the whole cache is the LRU.
    Fixed(u64),
    /// The LRU's bytes (`vram.expert_lru_bytes`): the LRU keeps at least
    /// these, and the fixed part takes the rest ([`fixed_part`]).
    Lru(u64),
}

impl Default for ExpertSplit {
    /// Nothing fixed: the whole cache is the LRU.
    fn default() -> Self {
        Self::Fixed(0)
    }
}

impl ExpertSplit {
    /// Whether the split can fix anything: every split but `Fixed(0)`.
    pub fn fixes_any(self) -> bool {
        self != Self::Fixed(0)
    }

    /// The `vram.` field that decided the split, as the load's events and
    /// refusals name it.
    pub fn field_name(self) -> &'static str {
        match self {
            Self::Fixed(_) => "pinned_expert_bytes",
            Self::Lru(_) => "expert_lru_bytes",
        }
    }

    /// The other `vram.` field, the one that did not decide the split.
    pub fn other_field_name(self) -> &'static str {
        match self {
            Self::Fixed(_) => Self::Lru(0).field_name(),
            Self::Lru(_) => Self::Fixed(0).field_name(),
        }
    }

    /// The bytes that field asked for.
    pub fn bytes(self) -> u64 {
        match self {
            Self::Fixed(bytes) | Self::Lru(bytes) => bytes,
        }
    }

    /// The pinned hot set's bytes asked for: a `Fixed` split's, 0 where the
    /// LRU's bytes decided the split.
    pub fn pinned_budget(self) -> u64 {
        match self {
            Self::Fixed(bytes) => bytes,
            Self::Lru(_) => 0,
        }
    }
}

/// The field that decided the split and its bytes, as the load's events name
/// it: `pinned_expert_bytes 2147483648`, `expert_lru_bytes 8589934592`.
impl std::fmt::Display for ExpertSplit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.field_name(), self.bytes())
    }
}

/// A pinned hot set's bytes that pools cannot hold whole experts of while
/// every class keeps its LRU minimum: what was asked and the most they can
/// fix. A load names it with its widest decode step ([`PinRefused`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FixedPartShort {
    pub asked: u64,
    pub most: u64,
}

/// The fixed part of an offloaded expert cache whose class pools hold
/// `capacity` slots per class (the split's [`ExpertCachePlan::capacity`]),
/// as `split` asks, each class keeping `keep` slots for its LRU (the widest
/// decode step's, [`min_slots_per_class`]):
///
/// - `Fixed(b)`: [`pin_hot_experts`] at `b`, refused when the walk cannot
///   reach it, naming the most it can.
/// - `Lru(b)`: whole experts in [`warm_start_order`] while the LRU keeps at
///   least `b` bytes of the pools: the walk ends at the first expert that
///   would take it below them. An expert that would take a class below `keep`
///   is skipped, so an LRU asked for less than the class minimum gets the
///   minimum, and one asked for the whole pools fixes nothing. Never refused.
pub fn fixed_part(
    catalog: &ExpertCatalog,
    traffic: &ExpertTraffic,
    capacity: [u32; KClass::COUNT],
    keep: u32,
    split: ExpertSplit,
) -> Result<PinnedExperts, FixedPartShort> {
    match split {
        ExpertSplit::Fixed(asked) => {
            let pinned = pin_hot_experts(catalog, traffic, capacity, keep, asked);
            if pinned.bytes >= asked {
                return Ok(pinned);
            }
            let most = pin_hot_experts(catalog, traffic, capacity, keep, u64::MAX).bytes;
            Err(FixedPartShort { asked, most })
        }
        ExpertSplit::Lru(lru_bytes) => {
            let pooled: u64 = (0..KClass::COUNT).map(|i| u64::from(capacity[i]) * catalog.slot_bytes_at(i)).sum();
            let fixed_bytes = pooled.saturating_sub(lru_bytes);
            Ok(walk_hot_experts(catalog, traffic, capacity, keep, |pinned, expert| pinned + expert <= fixed_bytes))
        }
    }
}

/// The pinned hot set of pools of `capacity` slots per class: whole experts
/// in [`warm_start_order`] (the calibration-hottest first) until their bytes
/// reach `budget_bytes`, so the last one may pass it by less than one expert.
/// Each class keeps at least `keep` slots for its LRU (the class minimum,
/// [`min_slots_per_class`]): an expert that would take one below it is
/// skipped and the walk goes on. Never-selected experts are never pinned.
///
/// The pins come out of the pools the cache split already made, as the
/// study measured them (under 1% of three-lane decode for 1-2 GB on the
/// rtx5090 profile's cache); splitting the rest again was not measured.
pub fn pin_hot_experts(
    catalog: &ExpertCatalog,
    traffic: &ExpertTraffic,
    capacity: [u32; KClass::COUNT],
    keep: u32,
    budget_bytes: u64,
) -> PinnedExperts {
    walk_hot_experts(catalog, traffic, capacity, keep, |pinned, _| pinned < budget_bytes)
}

/// Whole experts of `traffic` in [`warm_start_order`], each class keeping
/// `keep` of its `capacity` slots: an expert that would take a class below it
/// is skipped. The walk ends at the first expert `takes(pinned bytes, its
/// bytes)` refuses.
fn walk_hot_experts(
    catalog: &ExpertCatalog,
    traffic: &ExpertTraffic,
    capacity: [u32; KClass::COUNT],
    keep: u32,
    takes: impl Fn(u64, u64) -> bool,
) -> PinnedExperts {
    let mut room: [u32; KClass::COUNT] = std::array::from_fn(|i| capacity[i].saturating_sub(keep));
    let mut pinned = PinnedExperts::default();
    for expert in warm_start_order(traffic).chunks_exact(2) {
        let mut need = [0u32; KClass::COUNT];
        for &id in expert {
            need[catalog.class_of(id).index()] += 1;
        }
        if (0..KClass::COUNT).any(|c| need[c] > room[c]) {
            continue;
        }
        let bytes = expert.iter().map(|&id| catalog.bytes(id)).sum::<u64>();
        if !takes(pinned.bytes, bytes) {
            break;
        }
        for c in 0..KClass::COUNT {
            room[c] -= need[c];
            pinned.per_class[c] += need[c];
        }
        pinned.bytes += bytes;
        pinned.projections.extend_from_slice(expert);
    }
    pinned
}

/// The warm start's order: both projections of every selected expert,
/// hottest first by calibration selections, ties in canonical key order.
/// Never-selected experts are not warmed.
pub fn warm_start_order(traffic: &ExpertTraffic) -> Vec<ProjectionId> {
    let mut experts: Vec<(u64, u16, u16)> = traffic
        .per_expert()
        .filter(|&(_, _, count)| count > 0)
        .map(|(layer, expert, count)| (count, layer, expert))
        .collect();
    experts.sort_by(|a, b| b.0.cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
    experts
        .into_iter()
        .flat_map(|(_, layer, expert)| {
            Projection::ALL.map(|projection| ProjectionId::new(layer, expert, projection))
        })
        .collect()
}
