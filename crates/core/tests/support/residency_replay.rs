//! The expert cache's split replayed on recorded routing (GitHub #855, spec
//! #853): an expert cache of a given size holds a **fixed part**, the
//! calibration-hottest whole experts (the pinned hot set made automatic, with
//! no host copy), and an **LRU** of the rest, with the router lookahead's
//! prefetch as served. Per LRU size it counts the demand bytes and the hit
//! rate per decoded token. With **swaps**, at rebalancing's checks an LRU
//! projection the decode keeps reloading takes the place of the coldest fixed
//! projection of its class, whose bytes the swap writes back to host RAM.
//!
//! The pieces a load builds are the load's own: the expert cache's bytes are
//! what [`plan_vram`] leaves of a budget beside a served plan's lines
//! ([`PlanLines`]), its split, the fixed part and the lent slots are
//! `flash_next::residency_pools`' (which a CPU test cannot call: it is
//! `cuda`-gated) in the same calls, and the policy model runs them. The swap
//! rule ([`SwapRule`]) is the replay's alone: no device implements swaps,
//! which left the spec for idea #915.
//!
//! Shared by the CI test on the committed reduced trace
//! (`core_cpu/expert_residency_split_replay.rs`) and the studies over the
//! full traces (`expert_residency_lru_split.rs`, Flash-Next's;
//! `qwen4_routing_replay.rs`, Qwen4-35B-A3B's).

#![allow(dead_code)] // each replay that includes it uses its own part of it

use std::collections::BTreeSet;

use ignis_core::residency::{
    DEFAULT_LEND_AFTER_ROUNDS, DEFAULT_PREFETCH_WIDTH, ExpertCachePlan, ExpertCacheRequest, ExpertCatalog, ExpertSplit,
    ExpertTraffic, KClass, LayerStep, Lend, LendSchedule, PinnedExperts, PolicyConfig, Projection, ProjectionId, Rebalance,
    ResidencyModel, StepOutcome, default_prefetch_budget, fixed_part, lend_slots, min_slots_per_class,
    pin_hot_experts, plan_expert_cache, prefill_staging_ring_bytes, residency_table_bytes, staging_ring_bytes_for, warm_start_order,
};
use ignis_core::{
    ExpertResidency, KvPoolSize, Residency, VramLines, VramMode, VramPlan, VramPlanError, VramRequest, plan_vram,
};

use crate::routing_traces::Study;

/// A served load's VRAM plan lines as its `ignis.runtime.flash_next_plan`
/// event logs them: what the loader measured at one shape (the weights, the
/// CUDA context, the program, the sequence pool). The expert cache at another
/// budget is what the VRAM plan leaves of that budget beside the same lines
/// ([`PlanLines::expert_cache_bytes`]).
#[derive(Debug, Clone, Copy)]
pub struct PlanLines {
    pub weights_bytes: u64,
    pub cuda_context_bytes: u64,
    pub program_bytes: u64,
    pub verify_round_bytes: u64,
    /// The sequence pool: the KV pool's arena and the lanes' state.
    pub pool_bytes: u64,
    /// Of `pool_bytes`, the KV pool's arena.
    pub kv_pool_bytes: u64,
    pub kv_pool_tokens: u32,
    pub max_context_tokens: u32,
    pub lanes: u32,
    /// The prefill chunk: the most tokens one step classifies, which sizes
    /// residency's lookahead table.
    pub chunk_tokens: u32,
    /// The prompt chunk graphs (GitHub #878): 0 on the Flash-Next loads
    /// below, logged before that line.
    pub prefill_graphs_bytes: u64,
}

/// The rtx5090 profile's Flash-Next load as #781's acceptance logged it
/// (2026-12-04, `.scratch/781/acc/32gb/pass-1`): 3 lanes, MTP at 2 drafts
/// (1 at 3 lanes), a 589,824-token context and KV pool (offloaded), an
/// 8,192-token chunk. At its 30,108,516,352-byte budget the plan left
/// 16,376,012,880 bytes of expert cache.
pub const RTX5090_PLAN: PlanLines = PlanLines {
    weights_bytes: 6_059_321_088,
    cuda_context_bytes: 452_161_536,
    program_bytes: 2_540_870_640,
    verify_round_bytes: 9_764_608,
    pool_bytes: 3_092_532_672,
    kv_pool_bytes: 2_699_175_168,
    kv_pool_tokens: 589_824,
    max_context_tokens: 589_824,
    lanes: 3,
    chunk_tokens: 8_192,
    prefill_graphs_bytes: 0,
};
pub const RTX5090_BUDGET_BYTES: u64 = 30_108_516_352;
/// The widest decode step of that load: 3 lanes x (1 draft + 1).
pub const RTX5090_ROWS: u32 = 6;

/// #526's 16 GB load as its full run logged it (2026-12-01,
/// `.scratch/526/run-2048-full`): 1 lane, no speculation, a 131,072-token
/// context in a 133,120-token KV pool (offloaded), a 2,048-token chunk. At
/// its 15,753,940,042-byte budget (the 16 GB card's free memory at start
/// less 512 MiB, `ignis_bench::expert_cache::BUDGET_16GB_BYTES`) the plan
/// left 7,382,366,490 bytes of expert cache.
pub const CARD_16GB_PLAN: PlanLines = PlanLines {
    weights_bytes: 5_022_463_744,
    cuda_context_bytes: 452_161_536,
    program_bytes: 627_167_216,
    verify_round_bytes: 0,
    pool_bytes: 692_321_344,
    kv_pool_bytes: 562_316_288,
    kv_pool_tokens: 133_120,
    max_context_tokens: 131_072,
    lanes: 1,
    chunk_tokens: 2_048,
    prefill_graphs_bytes: 0,
};
pub const CARD_16GB_BUDGET_BYTES: u64 = 15_753_940_042;
/// What the 16 GB card's budget leaves of its 16 GiB: the memory not free
/// at start and the 512 MiB of headroom. Carried over to the 12 and 24 GB
/// cards no load of which was logged ([`card_budget_bytes`]).
pub const CARD_RESERVE_BYTES: u64 = (16 << 30) - CARD_16GB_BUDGET_BYTES;

/// The budget of a `gib` GiB card, its reserve the 16 GB card's.
pub const fn card_budget_bytes(gib: u64) -> u64 {
    (gib << 30) - CARD_RESERVE_BYTES
}

/// Qwen4-35B-A3B's 16 GB load as #854's leg logged it (2026-12-08,
/// `.scratch/853/854-scratch/q16/A-s1`): 4 lanes, no speculation, a
/// 131,072-token context in the offloaded pool's default 8,192 pages, a
/// 2,048-token chunk, at [`CARD_16GB_BUDGET_BYTES`]. The plan left
/// 9,034,098,266 bytes of expert cache beside 607,760,384 of residency
/// (606,601,216 of staging ring, the rest tables).
pub const QWEN4_16GB_PLAN: PlanLines = PlanLines {
    weights_bytes: 2_854_497_792,
    cuda_context_bytes: 452_161_536,
    program_bytes: 628_014_832,
    verify_round_bytes: 0,
    pool_bytes: 2_152_241_408,
    kv_pool_bytes: 1_845_557_248,
    kv_pool_tokens: 524_288,
    max_context_tokens: 131_072,
    lanes: 4,
    chunk_tokens: 2_048,
    prefill_graphs_bytes: 25_165_824,
};

/// Qwen4-35B-A3B's rtx5090 profile load as #854's A/B logged it
/// (2026-12-08, `.scratch/853/854-scratch/ab-fixed/off-1-baseline`): 8
/// lanes, no speculation, a 262,144-token context, a 2,048-token chunk;
/// resident, its 12,130,058,240-byte cache every expert, the KV pool the
/// rest (53,780 pages).
pub const QWEN4_RTX5090_PLAN: PlanLines = PlanLines {
    weights_bytes: 2_854_497_792,
    cuda_context_bytes: 486_928_384,
    program_bytes: 921_817_584,
    verify_round_bytes: 0,
    pool_bytes: 12_729_119_232,
    kv_pool_bytes: 12_115_750_912,
    kv_pool_tokens: 3_441_920,
    max_context_tokens: 262_144,
    lanes: 8,
    chunk_tokens: 2_048,
    prefill_graphs_bytes: 25_165_824,
};
pub const QWEN4_RTX5090_BUDGET_BYTES: u64 = 29_148_897_280;

/// Qwen4-35B-A3B's NVFP4 catalog at `layers` and `experts`: every
/// projection an NVFP4 record of its kind's bytes (1,179,904 gate/up,
/// 590,080 down, [`KClass::NVFP4`]'s two classes), the classes no projection
/// uses sized as a load sizes them (`ignis_core::residency::load::catalog`).
pub fn qwen4_nvfp4_catalog(layers: u16, experts: u16) -> ExpertCatalog {
    use ignis_artifact::flash_next::{ExpertFormat, FlashNextGeometry, Projection as ArtifactProjection, nvfp4};
    let geometry = FlashNextGeometry::qwen4_35b_a3b();
    let mut slot_bytes: [u64; KClass::COUNT] = std::array::from_fn(|i| 16 * (i as u64 + 1));
    for class in KClass::NVFP4 {
        let of = match class.projection {
            Projection::GateUp => ArtifactProjection::GateUp,
            Projection::Down => ArtifactProjection::Down,
        };
        slot_bytes[class.index()] = nvfp4::record_bytes(&geometry, of).expect("a record's bytes");
    }
    let map = vec![(ExpertFormat::Nvfp4, ExpertFormat::Nvfp4); usize::from(layers) * usize::from(experts)];
    ExpertCatalog::with_formats(layers, experts, map, slot_bytes).expect("the NVFP4 catalog")
}

impl PlanLines {
    /// Residency's lines for `catalog` at these lines' chunk and lanes, as
    /// a load plans them: the whole expert pool, the prefill staging ring,
    /// the tables.
    pub fn residency(&self, catalog: &ExpertCatalog) -> ExpertResidency {
        ExpertResidency {
            expert_pool_bytes: catalog.total_bytes(),
            staging_ring_bytes: prefill_staging_ring_bytes(catalog),
            table_bytes: residency_table_bytes(
                u64::from(catalog.layers()),
                u64::from(catalog.experts()),
                u64::from(self.chunk_tokens.max(self.lanes)),
                DEFAULT_PREFETCH_WIDTH as u64,
            ),
            decode_lanes: self.lanes,
        }
    }

    /// The expert cache [`plan_vram`] leaves at `budget_bytes` beside these
    /// lines, the KV pool named at their size, and `experts`' residency (the
    /// prefill staging ring and the tables on the offloaded branch, every
    /// projection on the resident one). The cache is the plan's before the
    /// ring settles: a served load gives it what a ring outside the fixed
    /// part gives back (`settle_staging_ring`, GitHub #858), so where the
    /// split fixes experts the replayed cache is short by that much (the
    /// #855 finding's Limits).
    pub fn expert_cache_bytes(&self, budget_bytes: u64, experts: ExpertResidency) -> Result<u64, VramPlanError> {
        Ok(self.logged_plan(budget_bytes, experts)?.expert_cache_bytes)
    }

    /// The whole plan [`Self::expert_cache_bytes`] reads its cache from.
    pub fn logged_plan(&self, budget_bytes: u64, experts: ExpertResidency) -> Result<VramPlan, VramPlanError> {
        let pool = KvPoolSize::Tokens(u64::from(self.kv_pool_tokens));
        self.plan(budget_bytes, experts, self.max_context_tokens, Some(pool))
    }

    /// The plan [`plan_vram`] makes at `budget_bytes` beside these lines for
    /// a load of `max_context_tokens` that names no KV pool, as a served one
    /// names none: the pool the policy gives (ADR 0045), the rest to the
    /// expert cache. The lines are these, measured at their own context: a
    /// line that grows with the context, if any, is held at theirs; the KV
    /// arena is theirs per page.
    pub fn plan_at(&self, budget_bytes: u64, experts: ExpertResidency, max_context_tokens: u32) -> Result<VramPlan, VramPlanError> {
        self.plan(budget_bytes, experts, max_context_tokens, None)
    }

    fn plan(
        &self, budget_bytes: u64, experts: ExpertResidency, max_context_tokens: u32, kv_pool: Option<KvPoolSize>,
    ) -> Result<VramPlan, VramPlanError> {
        let pages = u64::from(self.kv_pool_tokens / 64);
        let kv = self.kv_pool_bytes;
        let arena = move |p: u32| kv * u64::from(p) / pages;
        plan_vram(&VramRequest {
            mode: VramMode::Explicit { budget_bytes, allow_oversubscription: false },
            free_at_start_bytes: budget_bytes,
            lines: VramLines {
                weights: self.weights_bytes,
                cuda_context: self.cuda_context_bytes,
                workspace: self.program_bytes,
                verify_round: self.verify_round_bytes,
                lane_state: self.pool_bytes - self.kv_pool_bytes,
                prefill_graphs: self.prefill_graphs_bytes,
                ..VramLines::default()
            },
            kv_page_bytes: kv / pages,
            max_context_tokens,
            retained_slots: 0,
            holder_pages: 0,
            kv_pool,
            residency: Residency::Experts(ExpertResidency { decode_lanes: self.lanes, ..experts }),
            embedding_pool_named: false,
            kv_arena_bytes: &arena,
            can_page: false,
        })
    }
}

/// What a load's step shape asks of the expert cache: the rows of its widest
/// decode step (a verify round's `lanes x (k + 1)` under speculation), the
/// tokens one step classifies at most (the prefill chunk), and the router's
/// top-k.
#[derive(Debug, Clone, Copy)]
pub struct StepShape {
    pub rows: u32,
    pub step_tokens: u32,
    pub top_k: u32,
}

impl StepShape {
    /// The slots every K class keeps for its LRU: the widest decode step's
    /// selection and lookahead.
    pub fn min_slots(&self) -> u32 {
        min_slots_per_class(self.rows, self.top_k, DEFAULT_PREFETCH_WIDTH as u32)
    }
}

/// An expert cache split into its fixed part and its LRU, as a load splits
/// it: the class pools from the cache's bytes, the fixed part the
/// calibration-hottest whole experts out of them, each class keeping its
/// minimum, and the staging ring's lent slots, the ring two layers of the
/// projections outside the fixed part (GitHub #858; the cache's
/// `staging_ring_bytes`).
#[derive(Debug, Clone)]
pub struct Split {
    pub cache: ExpertCachePlan,
    pub fixed: PinnedExperts,
    pub lend: Option<Lend>,
    pub min_slots: u32,
    /// The fixed part asked: what it reaches may pass it by less than one
    /// expert, or fall short where no class has room left.
    pub fixed_asked: u64,
}

impl Split {
    /// `cache_bytes` of expert cache over `catalog`, a fixed part of
    /// `fixed_bytes` asked, for a load of `shape`.
    pub fn new(catalog: &ExpertCatalog, traffic: &ExpertTraffic, shape: StepShape, cache_bytes: u64, fixed_bytes: u64) -> Self {
        Self::split(catalog, traffic, shape, cache_bytes, ExpertSplit::Fixed(fixed_bytes))
    }

    /// `cache_bytes` of expert cache over `catalog` split as a load splits it
    /// by `split` (GitHub #857, [`fixed_part`]): its pinned hot set's bytes,
    /// or its LRU's. A pinned hot set the pools cannot reach fixes what they
    /// can, as the study swept it, where a load refuses it.
    pub fn split(catalog: &ExpertCatalog, traffic: &ExpertTraffic, shape: StepShape, cache_bytes: u64, split: ExpertSplit) -> Self {
        let tables = residency_table_bytes(
            u64::from(catalog.layers()),
            u64::from(catalog.experts()),
            u64::from(shape.step_tokens),
            DEFAULT_PREFETCH_WIDTH as u64,
        );
        let request = ExpertCacheRequest {
            budget_bytes: cache_bytes + tables,
            planned_bytes: 0,
            staging_ring_bytes: 0,
            table_bytes: tables,
            floor_bytes: 0,
            allow_below_floor: false,
            catalog,
            traffic,
            min_slots: shape.min_slots(),
        };
        let mut cache = plan_expert_cache(&request).expect("the cache's split");
        let fixed = fixed_part(catalog, traffic, cache.capacity(), request.min_slots, split)
            .unwrap_or_else(|_| pin_hot_experts(catalog, traffic, cache.capacity(), request.min_slots, u64::MAX));
        let fixed_asked = match split {
            ExpertSplit::Fixed(bytes) => bytes,
            ExpertSplit::Lru(_) => fixed.bytes,
        };
        // GitHub #858: the ring beside the fixed part, as a load sizes it, and
        // the slots it lends with it.
        let ring = staging_ring_bytes_for(catalog, cache_bytes, &fixed);
        cache.staging_ring_bytes = ring;
        let lend = lend_slots(&request, ring).expect("the lent slots");
        Self { cache, fixed, lend: Some(lend).filter(|l| !l.is_empty()), min_slots: request.min_slots, fixed_asked }
    }

    /// The bytes the class pools hold: the fixed part and the LRU.
    pub fn pooled_bytes(&self) -> u64 {
        self.cache.pooled_bytes()
    }

    pub fn fixed_bytes(&self) -> u64 {
        self.fixed.bytes
    }

    /// The LRU's bytes, lent slots not counted.
    pub fn lru_bytes(&self) -> u64 {
        self.pooled_bytes() - self.fixed.bytes
    }

    /// The LRU's slots per class.
    pub fn lru_capacity(&self) -> [u32; KClass::COUNT] {
        self.fixed.lru_capacity(self.cache.capacity())
    }

    /// The expert pool in host RAM: every projection outside the fixed part.
    pub fn host_pool_bytes(&self, catalog: &ExpertCatalog) -> u64 {
        catalog.total_bytes() - self.fixed.bytes
    }
}

/// The levers a served load runs with on the expert cache: rebalancing and
/// lending, at the server's defaults (`crates/server/src/config.rs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Levers {
    pub rebalance: bool,
    pub lend: bool,
}

impl Levers {
    pub const SERVED: Self = Self { rebalance: true, lend: true };
    pub const NONE: Self = Self { rebalance: false, lend: false };
}

/// The rounds a served load decodes before it lends the ring
/// (`vram.expert_lend_after_rounds`' default).
pub const LEND_AFTER_ROUNDS: u32 = DEFAULT_LEND_AFTER_ROUNDS;

/// A warm-started model of `split` over `study`'s catalog, the lookahead as
/// served (W = 16 at the default budget, the router's own top-k for a
/// prefill), with `levers`.
pub fn model(study: &Study, split: &Split, levers: Levers) -> ResidencyModel {
    let mut model = ResidencyModel::new(
        study.catalog.clone(),
        PolicyConfig {
            capacity: split.lru_capacity(),
            prefetch_width: DEFAULT_PREFETCH_WIDTH,
            prefill_prefetch_width: study.top_k,
            prefetch_budget: Some(default_prefetch_budget()),
        },
    );
    model.pin(&split.fixed.projections);
    if levers.rebalance {
        let rebalance = Rebalance {
            period_rounds: 16,
            extent_bytes: 64 << 20,
            ratio_permille: 3000,
            min_gain_permille: 100,
            min_slots: split.min_slots,
        };
        model.set_rebalance(rebalance).expect("rebalance");
    }
    if let (true, Some(lend)) = (levers.lend, split.lend) {
        model.set_lend(lend).expect("lend");
    }
    model.warm_start(&warm_start_order(&study.traffic));
    model
}

/// Swaps as the replay models them, at rebalancing's checks.
///
/// A projection's **reloads** are its decode copies host-to-device that
/// `reloads` counts (the study's: demand misses and prefetches), its
/// **uses** its decode selections, each count decayed by half every
/// `half_life_checks` checks. At a check, per class, the LRU projections
/// resident now, most reloaded first, pair with the fixed ones of the class,
/// least used first; a pair swaps while the LRU one's reloads pass
/// `min_reloads` and `margin` times the fixed one's uses. The pairs that
/// would save the most bytes swap first, at most `per_check` a check.
/// Promoting on reloads, not uses: the LRU projection it never evicts costs
/// nothing to leave where it is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SwapRule {
    /// Decode rounds from one check to the next.
    pub period_rounds: u32,
    pub per_check: u32,
    pub half_life_checks: f64,
    pub min_reloads: f64,
    pub reloads: Reloads,
    /// How many times the fixed projection's uses the LRU one's reloads must
    /// pass: 1 swaps as soon as they pass them.
    pub margin: f64,
}

/// Which decode copies count as a projection's reloads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reloads {
    /// Demand misses and every prefetch, used or not.
    Copies,
    /// Demand misses and the prefetches a selection then used.
    UsedCopies,
    /// Demand misses alone.
    Misses,
}

impl Reloads {
    /// The projections a step's outcome reloads, as this source counts them.
    pub fn of(self, out: &StepOutcome) -> Vec<ProjectionId> {
        let misses = out.misses.iter().map(|&(id, _)| id);
        match self {
            Self::Copies => misses.chain(out.prefetches.iter().map(|&(id, _)| id)).collect(),
            Self::UsedCopies => misses.chain(out.prefetch_hits.iter().copied()).collect(),
            Self::Misses => misses.collect(),
        }
    }
}

impl SwapRule {
    /// The study's rule: rebalancing's 16 rounds, 4 swaps a check, counts
    /// that halve every 64 checks (1,024 rounds), two reloads at least, every
    /// copy a reload, no margin.
    pub const STUDY: Self = Self {
        period_rounds: 16,
        per_check: 4,
        half_life_checks: 64.0,
        min_reloads: 2.0,
        reloads: Reloads::Copies,
        margin: 1.0,
    };

    /// Whether an LRU projection of `reloads` takes the place of a fixed one
    /// of `uses` (`min_reloads` aside).
    pub fn passes(&self, reloads: f64, uses: f64) -> bool {
        reloads > self.margin * uses
    }

    /// The swaps the rule may make at most over `rounds` decode rounds.
    pub fn cap(&self, rounds: u64) -> u64 {
        rounds / u64::from(self.period_rounds) * u64::from(self.per_check)
    }
}

/// The swaps of `swaps`, made at the rounds `rounds` holds, that a later
/// swap within `window` rounds reverses: their promoted projection demoted
/// again, or their demoted one promoted again.
pub fn reversed_within(swaps: &[(ProjectionId, ProjectionId)], rounds: &[u64], window: u64) -> u64 {
    assert_eq!(swaps.len(), rounds.len(), "a round per swap");
    let mut reversed = 0;
    for (i, &(promoted, demoted)) in swaps.iter().enumerate() {
        let later = (i + 1..swaps.len()).take_while(|&j| rounds[j] <= rounds[i] + window);
        reversed += u64::from(later.filter(|&j| rounds[j] > rounds[i]).any(|j| swaps[j].1 == promoted || swaps[j].0 == demoted));
    }
    reversed
}

/// The swap rule's state over one replay.
pub struct Swapper {
    rule: SwapRule,
    decay: f64,
    experts: usize,
    reloads: Vec<f64>,
    uses: Vec<f64>,
    fixed: Vec<bool>,
    rounds: u64,
    /// Every swap made, in order: (promoted, demoted).
    pub swaps: Vec<(ProjectionId, ProjectionId)>,
    /// The decode round of each swap's check, in the same order.
    pub swap_rounds: Vec<u64>,
    /// The checks made.
    pub checks: u64,
    pub write_back_bytes: u64,
}

impl Swapper {
    pub fn new(rule: SwapRule, model: &ResidencyModel) -> Self {
        let catalog = model.catalog();
        let experts = usize::from(catalog.experts());
        let keys = usize::from(catalog.layers()) * experts * 2;
        let mut fixed = vec![false; keys];
        for (key, slot) in fixed.iter_mut().enumerate() {
            *slot = model.is_pinned(id_of(key, experts));
        }
        Self {
            rule,
            decay: 0.5f64.powf(1.0 / rule.half_life_checks),
            experts,
            reloads: vec![0.0; keys],
            uses: vec![0.0; keys],
            fixed,
            rounds: 0,
            swaps: Vec::new(),
            swap_rounds: Vec::new(),
            checks: 0,
            write_back_bytes: 0,
        }
    }

    fn key(&self, id: ProjectionId) -> usize {
        (usize::from(id.layer) * self.experts + usize::from(id.expert)) * 2 + usize::from(id.projection == Projection::Down)
    }

    /// A decode step's outcome: its selections are uses, its demand misses
    /// reloads, and its prefetches as the rule counts them.
    pub fn observe(&mut self, out: &StepOutcome) {
        for id in self.rule.reloads.of(out) {
            let key = self.key(id);
            self.reloads[key] += 1.0;
        }
        for id in out.hits.iter().copied().chain(out.misses.iter().map(|&(id, _)| id)) {
            let key = self.key(id);
            self.uses[key] += 1.0;
        }
    }

    /// Before a decode round: at a check, the swaps the rule makes on `model`.
    pub fn round(&mut self, model: &mut ResidencyModel) {
        self.rounds += 1;
        if self.rounds % u64::from(self.rule.period_rounds) != 0 {
            return;
        }
        self.checks += 1;
        let catalog = model.catalog().clone();
        let mut lru: [Vec<usize>; KClass::COUNT] = Default::default();
        let mut fixed: [Vec<usize>; KClass::COUNT] = Default::default();
        for key in 0..self.fixed.len() {
            let id = id_of(key, self.experts);
            let class = catalog.class_of(id).index();
            if self.fixed[key] {
                fixed[class].push(key);
            } else if self.reloads[key] >= self.rule.min_reloads && model.is_resident(id) {
                lru[class].push(key);
            }
        }
        let mut pairs = Vec::new();
        for class in 0..KClass::COUNT {
            lru[class].sort_by(|&a, &b| self.reloads[b].total_cmp(&self.reloads[a]).then(a.cmp(&b)));
            fixed[class].sort_by(|&a, &b| self.uses[a].total_cmp(&self.uses[b]).then(a.cmp(&b)));
            let slot = catalog.slot_bytes(KClass::ALL[class]) as f64;
            for (&p, &d) in lru[class].iter().zip(&fixed[class]) {
                if !self.rule.passes(self.reloads[p], self.uses[d]) {
                    break;
                }
                pairs.push(((self.reloads[p] - self.uses[d]) * slot, p, d));
            }
        }
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        for &(_, p, d) in pairs.iter().take(self.rule.per_check as usize) {
            let (promote, demote) = (id_of(p, self.experts), id_of(d, self.experts));
            self.write_back_bytes += model.swap(promote, demote).expect("a swap the rule chose");
            self.fixed[p] = true;
            self.fixed[d] = false;
            self.swaps.push((promote, demote));
            self.swap_rounds.push(self.rounds);
        }
        for count in self.reloads.iter_mut().chain(self.uses.iter_mut()) {
            *count *= self.decay;
        }
    }
}

/// The projection of dense key `key` (`(layer · experts + expert) · 2 +
/// projection`).
fn id_of(key: usize, experts: usize) -> ProjectionId {
    let projection = if key % 2 == 0 { Projection::GateUp } else { Projection::Down };
    let expert = key / 2;
    ProjectionId::new((expert / experts) as u16, (expert % experts) as u16, projection)
}

/// How the replay feeds the traces to the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Protocol {
    /// One serving life: every test chunk decoded in id order, token by
    /// token; several lanes decode consecutive chunks together, each group
    /// for its shortest chunk (the partial-exclusive study's protocol). The
    /// ring, lent at the first round, is never handed back.
    Life,
    /// Turns: on every lane a prompt of `prompt` tokens prefilled, then
    /// `decodes` tokens decoded, repeated over the chunks in id order, the
    /// lanes' first turns staggered so that their prefills fall between the
    /// others' rounds; the ring is lent at a decode round and handed back
    /// before each prefill (the lending study's protocol).
    Turns { prompt: usize, decodes: usize },
}

/// What a replay counted.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Tally {
    /// Decode selections, one per lane per selected projection.
    pub uses: u64,
    pub hits: u64,
    /// Of `hits`, those the fixed part served.
    pub fixed_hits: u64,
    pub decoded: u64,
    pub rounds: u64,
    pub demand_bytes: u64,
    pub prefetch_bytes: u64,
    pub prefill_bytes: u64,
    pub swaps: u64,
    pub write_back_bytes: u64,
}

impl Tally {
    pub fn hit_rate(&self) -> f64 {
        self.hits as f64 / self.uses as f64
    }

    pub fn demand_per_token(&self) -> f64 {
        self.demand_bytes as f64 / self.decoded as f64
    }

    pub fn prefetch_per_token(&self) -> f64 {
        self.prefetch_bytes as f64 / self.decoded as f64
    }

    pub fn write_back_per_token(&self) -> f64 {
        self.write_back_bytes as f64 / self.decoded as f64
    }
}

/// Two replays' counts as one: every count summed (a study's halves).
impl std::ops::Add for Tally {
    type Output = Tally;

    fn add(self, b: Tally) -> Tally {
        Tally {
            uses: self.uses + b.uses,
            hits: self.hits + b.hits,
            fixed_hits: self.fixed_hits + b.fixed_hits,
            decoded: self.decoded + b.decoded,
            rounds: self.rounds + b.rounds,
            demand_bytes: self.demand_bytes + b.demand_bytes,
            prefetch_bytes: self.prefetch_bytes + b.prefetch_bytes,
            prefill_bytes: self.prefill_bytes + b.prefill_bytes,
            swaps: self.swaps + b.swaps,
            write_back_bytes: self.write_back_bytes + b.write_back_bytes,
        }
    }
}

/// The threads a study replays on: `IGNIS_REPLAY_THREADS`, 2 by default, 3
/// at most (a study shares the host).
pub fn threads() -> usize {
    std::env::var("IGNIS_REPLAY_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(2).clamp(1, 3)
}

/// `run` over every job on [`threads`] threads, each taking the next job
/// left; the results in the jobs' order, whatever order they finished in.
pub fn run_jobs<J: Sync, R: Send>(jobs: &[J], run: impl Fn(&J) -> R + Sync) -> Vec<R> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done = std::sync::Mutex::new(Vec::with_capacity(jobs.len()));
    std::thread::scope(|s| {
        for _ in 0..threads() {
            s.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(job) = jobs.get(i) else { break };
                let r = run(job);
                done.lock().unwrap().push((i, r));
            });
        }
    });
    let mut done = done.into_inner().unwrap();
    done.sort_by_key(|(i, _)| *i);
    done.into_iter().map(|(_, r)| r).collect()
}

/// Bytes in MB, as the studies print them.
pub fn mb(bytes: f64) -> f64 {
    bytes / 1e6
}

/// A token of the traces: its chunk (an index into the study's chunks) and
/// its position.
#[derive(Debug, Clone, Copy)]
struct Token {
    chunk: usize,
    at: usize,
}

/// Replay `study` on `model` at `lanes` lanes under `protocol`, swapping by
/// `swaps` if given.
pub fn replay(study: &Study, model: &mut ResidencyModel, lanes: usize, protocol: Protocol, swaps: Option<SwapRule>) -> Tally {
    let mut swapper = swaps.map(|rule| Swapper::new(rule, model));
    replay_with(study, model, lanes, protocol, swapper.as_mut())
}

/// [`replay`], swapping by the caller's `swapper` if given, which keeps the
/// swaps it made.
pub fn replay_with(
    study: &Study,
    model: &mut ResidencyModel,
    lanes: usize,
    protocol: Protocol,
    mut swapper: Option<&mut Swapper>,
) -> Tally {
    let mut tally = Tally::default();
    let lend = model.lend_settings().is_some();
    let mut schedule = LendSchedule::new(LEND_AFTER_ROUNDS);
    match protocol {
        Protocol::Life => {
            for (g, group) in study.chunks.chunks(lanes).enumerate().filter(|(_, g)| g.len() == lanes) {
                let first = g * lanes;
                let len = group.iter().map(|c| c.tokens).min().expect("a lane");
                for at in 0..len {
                    if lend && schedule.round() {
                        model.lend();
                    }
                    let round: Vec<Token> = (0..lanes).map(|l| Token { chunk: first + l, at }).collect();
                    decode(study, model, &round, swapper.as_deref_mut(), &mut tally);
                }
            }
        }
        Protocol::Turns { prompt, decodes } => {
            turns(study, model, lanes, prompt, decodes, lend.then_some(schedule), swapper.as_deref_mut(), &mut tally)
        }
    }
    if let Some(s) = swapper {
        tally.swaps = s.swaps.len() as u64;
        tally.write_back_bytes = s.write_back_bytes;
    }
    tally
}

/// One decode round of `tokens`, one a lane: a step per layer of their
/// selections' union, each lane's lookahead ranking cut to W.
fn decode(study: &Study, model: &mut ResidencyModel, tokens: &[Token], mut swapper: Option<&mut Swapper>, tally: &mut Tally) {
    if let Some(s) = swapper.as_deref_mut() {
        s.round(model);
    }
    let layers = usize::from(model.catalog().layers());
    for layer in 0..layers {
        let picks: Vec<BTreeSet<u16>> = tokens.iter().map(|t| study.chunks[t.chunk].selected(t.at, layer).into_iter().collect()).collect();
        let union: Vec<u16> = picks.iter().flatten().copied().collect::<BTreeSet<u16>>().into_iter().collect();
        let ahead: Vec<Vec<u16>> = if layer + 1 < layers {
            tokens.iter().map(|t| study.chunks[t.chunk].lookahead(t.at, layer, DEFAULT_PREFETCH_WIDTH)).collect()
        } else {
            Vec::new()
        };
        let refs: Vec<&[u16]> = ahead.iter().map(Vec::as_slice).collect();
        let out = model.step(&LayerStep::decode(layer as u16, &union).lookahead(&refs)).expect("decode step");
        if let Some(s) = swapper.as_deref_mut() {
            s.observe(&out);
        }
        let catalog = model.catalog();
        tally.demand_bytes += out.misses.iter().map(|(p, _)| catalog.bytes(*p)).sum::<u64>();
        tally.prefetch_bytes += out.prefetches.iter().map(|(p, _)| catalog.bytes(*p)).sum::<u64>();
        let hit: BTreeSet<ProjectionId> = out.hits.iter().copied().collect();
        for pick in &picks {
            for &expert in pick {
                for projection in Projection::ALL {
                    let id = ProjectionId::new(layer as u16, expert, projection);
                    tally.uses += 1;
                    if hit.contains(&id) {
                        tally.hits += 1;
                        tally.fixed_hits += u64::from(model.is_pinned(id));
                    }
                }
            }
        }
    }
    tally.decoded += tokens.len() as u64;
    tally.rounds += 1;
}

/// One lane's prefill of `tokens`: a step per layer of their selections'
/// union, each token's lookahead row for the next layer at the router's own
/// top-k.
fn prefill(study: &Study, model: &mut ResidencyModel, tokens: &[Token], tally: &mut Tally) {
    let layers = usize::from(model.catalog().layers());
    for layer in 0..layers {
        let union: Vec<u16> = tokens
            .iter()
            .flat_map(|t| study.chunks[t.chunk].selected(t.at, layer))
            .collect::<BTreeSet<u16>>()
            .into_iter()
            .collect();
        let ahead: Vec<Vec<u16>> = if layer + 1 < layers {
            tokens.iter().map(|t| study.chunks[t.chunk].lookahead(t.at, layer, study.top_k)).collect()
        } else {
            Vec::new()
        };
        let refs: Vec<&[u16]> = ahead.iter().map(Vec::as_slice).collect();
        let out = model.step(&LayerStep::prefill(layer as u16, &union).lookahead(&refs)).expect("prefill step");
        tally.prefill_bytes += out.bytes_moved;
    }
}

/// [`Protocol::Turns`]: every token of the study in chunk order cut into
/// `lanes` streams; lane `l`'s first turn `l / lanes` of a turn shorter.
#[allow(clippy::too_many_arguments)]
fn turns(
    study: &Study,
    model: &mut ResidencyModel,
    lanes: usize,
    prompt: usize,
    decodes: usize,
    mut schedule: Option<LendSchedule>,
    mut swapper: Option<&mut Swapper>,
    tally: &mut Tally,
) {
    let all: Vec<Token> = (0..study.chunks.len())
        .flat_map(|chunk| (0..study.chunks[chunk].tokens).map(move |at| Token { chunk, at }))
        .collect();
    let per = all.len() / lanes;
    let streams: Vec<&[Token]> = (0..lanes).map(|l| &all[l * per..(l + 1) * per]).collect();
    let mut at = vec![0usize; lanes];
    let mut left = vec![0usize; lanes];
    let mut first = vec![true; lanes];
    loop {
        for l in 0..lanes {
            if left[l] > 0 {
                continue;
            }
            if at[l] + prompt + decodes > streams[l].len() {
                return;
            }
            if schedule.as_mut().is_some_and(|s| s.prefill()) {
                model.hand_back();
            }
            prefill(study, model, &streams[l][at[l]..at[l] + prompt], tally);
            at[l] += prompt;
            left[l] = if first[l] { decodes - l * decodes / lanes } else { decodes };
            first[l] = false;
        }
        if schedule.as_mut().is_some_and(|s| s.round()) {
            model.lend();
        }
        let round: Vec<Token> = (0..lanes).map(|l| streams[l][at[l]]).collect();
        decode(study, model, &round, swapper.as_deref_mut(), tally);
        for l in 0..lanes {
            at[l] += 1;
            left[l] -= 1;
        }
    }
}

/// The runs the CI test replays on the committed reduced trace
/// (`fixtures/residency_replay/`) and expects the tallies of
/// (`expected.json`): a cache of a third of the slice's experts split for
/// one lane at a 2,048-token chunk, served levers; all LRU, and the most the
/// pools can fix fixed, the LRU left its minimum, one serving life at one
/// lane, where the fixed part's room costs the LRU hits (at a quarter, or
/// half the most fixed, the two counted the same hits and demand); and half
/// that fixed with swaps in turns at two lanes, a 16-token prompt before 32
/// decoded tokens, where swaps happen.
pub fn fixture_runs(study: &Study) -> Vec<(&'static str, Tally)> {
    let (cache, fixed) = fixture_split_bytes(study);
    let shape = StepShape { rows: 1, step_tokens: 2048, top_k: study.top_k as u32 };
    let split = |fixed| Split::new(&study.catalog, &study.traffic, shape, cache, fixed);
    let run = |name, fixed, lanes, protocol, swaps| {
        let split = split(fixed);
        let mut m = model(study, &split, Levers::SERVED);
        (name, replay(study, &mut m, lanes, protocol, swaps))
    };
    let most = split(u64::MAX).fixed_bytes();
    let turns = Protocol::Turns { prompt: 16, decodes: 32 };
    vec![
        run("all_lru", 0, 1, Protocol::Life, None),
        run("fixed", most, 1, Protocol::Life, None),
        run("turns_swaps", fixed, 2, turns, Some(SwapRule::STUDY)),
    ]
}

/// The fixture runs' cache and fixed part: a third of the slice's
/// experts, and half the most whole experts the class pools then fix beside
/// each class's LRU minimum (which leaves a small cache of Qwen4-35B-A3B's
/// 256 experts little room to fix).
pub fn fixture_split_bytes(study: &Study) -> (u64, u64) {
    let cache = study.catalog.total_bytes() / 3;
    let shape = StepShape { rows: 1, step_tokens: 2048, top_k: study.top_k as u32 };
    let most = Split::new(&study.catalog, &study.traffic, shape, cache, u64::MAX).fixed_bytes();
    (cache, most / 2)
}
