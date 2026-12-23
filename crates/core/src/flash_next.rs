//! A Flash-Next load end to end, on the host side of the program (spec
//! flash-next/04, GitHub #302): the artifact bound and its non-expert
//! tensors on the device, the expert residency created and its pinned pool
//! filled, the n-gram table open, the model loaded over both, a sequence
//! pool with Flash-Next's sections, and the round graphs captured.
//!
//! [`FlashNextEngine`] is what the acceptance scorers and the GPU tests
//! drive: a span's logits teacher-forced from position 0, and greedy
//! generation through decode rounds. The server's runtime builds the same
//! pieces in the same order; ownership is the point of keeping them in one
//! struct -- the model borrows the residency and the device weights, so its
//! fields drop first (no process-wide singleton, spec flash-next/05).

use std::path::{Path, PathBuf};

use ignis_artifact::flash_next::{self, FlashNextGeometry, FlashNextPlan};
use ignis_artifact::packer::{ARTIFACT_FILE_NAME, QWEN4_35B_A3B_ARTIFACT_FILE_NAME, QWEN4_35B_A3B_NVFP4_ARTIFACT_FILE_NAME};
use ignis_artifact::{materialize, CudaDevice, Device, MaterializedArtifact, Reader};

use crate::compute::{ModelConfig, ModelFamily};
use crate::kv_format::KvFormat;
use crate::model_load::{load_flash_next, plan_flash_next_reservations, FlashNextLoadShape, IgnisModelReservations, Model};
use crate::ngram::NgramContext;
use crate::ngram_table::{NgramTable, NgramTableOptions};
use crate::residency::device::{budget_words, DeviceResidency, LendDesc, RebalanceDesc, ResidencyDesc};
use crate::residency::load::{
    catalog, fill_expert_pool, fill_expert_pool_except, pool_layout, pool_layout_without, stream_expert_layers,
    stream_pinned_records,
};
use crate::residency::{
    default_prefetch_budget, fixed_part, holds_every_expert, lend_slots, min_slots_per_class,
    plan_expert_cache,
    residency_table_bytes, staging_ring_bytes_reserved, warm_start_order, ClassPool, ExpertCachePlan, ExpertCachePlanError,
    ExpertCacheRequest, ExpertCatalog, ExpertLend, ExpertRebalance, ExpertSplit, ExpertTraffic, KClass, Lend,
    PinRefused, PinnedExperts, Rebalance,
};
use crate::rope_scaling::RopeScaling;
use crate::seq::{SeqPool, SeqPoolBudget};
use crate::speculation::{FlashNextSpeculation, Proposed, SpeculativeBackend};
use crate::step::{
    capture_decode_graphs, decode_flash_next, decode_flash_next_verify, decode_flash_next_verify_deferred,
    decode_program_round_deferred, prefill_flash_next, prefill_flash_next_deferred, LaneDraw, MediaEmbedding,
    MultimodalPrefill, Redirect, SamplingParams, VerifyLane,
};

/// The prefetch lookahead residency ranks per lane: the next layer's top 16.
pub const LOOKAHEAD_WIDTH: u32 = 16;

/// The decode lanes a Flash-Next load serves by default (spec flash-next/04:
/// three agents); the leaf's own default for a load option of 0. The
/// family's own figure (GitHub #336), where the 27B's 8 sits beside it.
pub const DEFAULT_DECODE_LANES: u32 = crate::compute::ModelFamily::FlashNext.default_decode_lanes();

/// What a Flash-Next engine is loaded with.
#[derive(Debug, Clone)]
pub struct EngineOptions {
    pub prefill_chunk_tokens: u32,
    pub max_context_tokens: u32,
    pub kv_format: KvFormat,
    pub decode_lanes: u32,
    /// The experts the model's router selects per token, what a step needs of
    /// the cache: the model's own ([`EngineOptions::for_model`]).
    pub experts_per_token: u32,
    /// The VRAM expert cache, split into the eight K-class pools.
    pub expert_cache_bytes: u64,
    /// The prefill staging ring the server's VRAM plan names (GitHub #858):
    /// the load reserves it where it is wider than its own, two layers of
    /// the projections outside the fixed part
    /// ([`crate::residency::staging_ring_bytes_reserved`]) -- the plan keeps
    /// the placed ring of two whole layers where that one holds no image
    /// item. 0, the load's own ring.
    pub planned_staging_ring_bytes: u64,
    /// How the expert cache splits into its fixed part, the pinned hot set
    /// (GitHub #329 item 12): the calibration-hottest experts held in the
    /// cache's pools outside the LRU, with no copy in the host pool; and its
    /// LRU (GitHub #857): `vram.pinned_expert_bytes` or `vram.expert_lru_bytes`.
    /// `Fixed(0)` fixes none; a device-only load ignores it ([`pinned_experts`]).
    pub expert_split: ExpertSplit,
    /// The expert cache's pools follow the decode traffic across classes
    /// (`vram.expert_rebalance`, [`rebalance_settings`]); `None` keeps the
    /// split made at load for the life of the load.
    pub rebalance: Option<ExpertRebalance>,
    /// The prefill staging ring lent to the expert cache between prefills
    /// (`vram.expert_lend`, [`lend_settings`]); `None` lends nothing: the
    /// plan, the tables and every step are what they were without lending.
    pub lend: Option<ExpertLend>,
    /// GitHub #934 (ADR 0113): the solo read's loan, on a load whose solo
    /// width (`prefill_chunk_tokens`) is wider than its prefill chunk, which
    /// lends and whose experts stream: the program's buffers at the chunk,
    /// and the loan its buffers at the solo width add, taken from
    /// `expert_cache_bytes` and lent to the LRU on its own beside the
    /// staging ring. The server's plan decides it once, where it sizes the
    /// workspace line at the chunk (`runtime::flash_next_load`), and every
    /// other site reads it: a load that lends no ring refuses it by name
    /// ([`residency_pools`]) rather than run without it on that plan. `None`:
    /// the buffers are the program's own at `prefill_chunk_tokens`, as before.
    pub solo_loan: Option<SoloLoan>,
    /// The KV pool's pages, shared by the lanes (ADR 0045): what the server's
    /// VRAM plan gave the pool (`ignis_core::plan_vram`, 524,288 tokens when
    /// experts stream). `None` is every lane's whole context and a page per
    /// retained slot -- not a policy, but what an engine that allocates a
    /// whole context per lane and never plans needs ([`FlashNextEngine`] and
    /// the leaf's GPU tests).
    pub kv_pool_pages: Option<u32>,
    pub ngram: NgramTableOptions,
    /// Persist the selected n-gram hot rows between process loads.
    pub ngram_cache: crate::ngram_cache::PersistenceOptions,
    /// Capture the decode rounds' graphs after the pool exists.
    pub capture_graphs: bool,
    /// Prompt reuse's retained slots (spec flash-next/05): on the device
    /// (`--reuse-retained-device`, each one an image's worth of expert cache) and
    /// in the pool's pinned host block (`--reuse-retained-host`). Both 0 for an
    /// engine that retains nothing.
    pub retained_device_slots: u32,
    pub retained_host_slots: u32,
    /// The KV-RAM arena this load pins for its host tier
    /// (`--reuse-kv-host-pool-bytes`); 0 creates none.
    pub kv_ram_arena_bytes: u64,
    /// Speculative decoding (spec flash-next/07): the verify round at the
    /// load's windows; `None` runs one-token rounds only.
    pub speculation: Option<FlashNextSpeculation>,
    /// The text rotary table (ADR 0059): [`RopeScaling::NONE`] is the
    /// checkpoint's linear one, a YaRN factor rescales its trained
    /// positions -- on attention, the indexer and the MTP head alike. The
    /// plan and the load are handed this one value.
    pub rope_scaling: RopeScaling,
    /// Vision (GitHub #557, ADR 0087): the media embedding pool the forward
    /// reads image rows from; `None`, a text load as before.
    pub vision: Option<crate::vision::Vision>,
    /// GitHub #881: Qwen4-35B-A3B's dense matrices in six bits
    /// ([`crate::dense_six_bit`]), rewritten in place once placed
    /// ([`DeviceWeights::rewrite_six_bit`]); a load of another model drops
    /// it ([`EngineOptions::for_model`]).
    pub dense_six_bit: bool,
    /// GitHub #880: the activations a prompt chunk's dense FP8 matrices take
    /// (`model.prefill_dense_activations`); FP8 is Qwen4-35B-A3B's alone,
    /// the leaf refusing it on Flash-Next by name.
    pub prefill_dense_activations: crate::prefill_attention::PrefillDenseActivations,
    /// GitHub #944: the activations its hyper-connection mixes' prompt
    /// products take (`model.prefill_hc_activations`); `Follow`, the
    /// default here, takes the dense products' route, the load before the
    /// field. Qwen4-35B-A3B's alone: another model's load reads none
    /// ([`EngineOptions::for_model`]).
    pub prefill_hc_activations: crate::prefill_attention::PrefillHcActivations,
    /// GitHub #949: whether its listed prompt calls attend their rows in
    /// pairs (`model.prefill_attention_pairs`). Qwen4-35B-A3B's alone:
    /// another model's load reads none ([`EngineOptions::for_model`]).
    pub prefill_attention_pairs: crate::prefill_attention::PrefillAttentionPairs,
    /// GitHub #951: what its prompt chunk graphs are planned to take
    /// (`vram.prefill_graph_slots`, `vram.prefill_graph_exec_bytes`).
    pub prefill_graphs: crate::vram::PrefillGraphBudget,
}

/// GitHub #934 (ADR 0113): the solo read's loan. A load whose solo width is
/// wider than its prefill chunk carves its buffers that follow the width --
/// the call scratch, the activations and the MoE block -- at the chunk, in
/// one block before the staging ring, and a span wider than the chunk carves
/// them at the solo width over the narrow part and the loan after it. The
/// plan reserves the buffers at the chunk (`narrow_bytes`) and gives the
/// expert cache what the solo width adds (`lent_bytes`): the cache's own
/// pools leave it out, and it is lent to the LRU on its own
/// ([`ResidencyPools::solo_lend`]), so writing keeps the cache of a load at
/// the chunk and a solo read takes it back for its span alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SoloLoan {
    /// The prefill chunk, the width the buffers are carved at between solo
    /// reads.
    pub narrow_tokens: u32,
    /// The buffers at the chunk, a multiple of 256.
    pub narrow_bytes: u64,
    /// What the buffers at the solo width add, a multiple of 256: the loan.
    pub lent_bytes: u64,
}

impl SoloLoan {
    /// The loan of a load whose buffers take `narrow` bytes at its chunk of
    /// `narrow_tokens` and `wide` at its solo width (the plan's workspace and
    /// activations at each, [`IgnisModelReservations`]), each rounded up to
    /// the 256 bytes the block is cut by; `None` when the solo width adds
    /// nothing.
    pub fn of(narrow_tokens: u32, narrow: u64, wide: u64) -> Option<Self> {
        let narrow_bytes = narrow.div_ceil(256) * 256;
        let lent_bytes = (wide.div_ceil(256) * 256).saturating_sub(narrow_bytes);
        (lent_bytes > 0).then_some(Self { narrow_tokens, narrow_bytes, lent_bytes })
    }
}

impl EngineOptions {
    /// These options with the decode lanes normalized once: 0 is the
    /// default, as the leaf reads it -- so the pool, the residency and the
    /// load agree on one count.
    pub fn normalized(mut self) -> Self {
        if self.decode_lanes == 0 {
            self.decode_lanes = DEFAULT_DECODE_LANES;
        }
        self
    }

    /// These options for the model `config` describes, which a load reads
    /// from its container: what its steps select of the expert cache.
    pub fn for_model(mut self, config: &ModelConfig) -> Self {
        if let Some(moe) = config.moe {
            self.experts_per_token = moe.experts_per_token as u32;
        }
        self.dense_six_bit &= crate::dense_six_bit::applies(config.family);
        self.prefill_hc_activations = self.prefill_hc_activations.for_family(config.family);
        self.prefill_attention_pairs = self.prefill_attention_pairs.for_family(config.family);
        self
    }

    /// What the reservation plan and the leaf's load are both asked under
    /// (ADR 0059): one value of each, read off these options.
    pub fn load_shape(&self) -> FlashNextLoadShape {
        FlashNextLoadShape {
            prefill_chunk_tokens: self.prefill_chunk_tokens,
            max_context_tokens: self.max_context_tokens,
            kv_format: self.kv_format,
            decode_lanes: self.decode_lanes,
            speculation: self.speculation,
            rope_scaling: self.rope_scaling,
            vision: self.vision,
            dense_six_bit: self.dense_six_bit,
            prefill_dense_activations: self.prefill_dense_activations,
            prefill_hc_activations: self.prefill_hc_activations,
            prefill_attention_pairs: self.prefill_attention_pairs,
            prefill_graphs: self.prefill_graphs,
            solo_narrow_tokens: self.solo_loan.map_or(0, |loan| loan.narrow_tokens),
        }
    }

    /// The rows one decode step carries at most: the lanes, or a verify
    /// round's `lanes * (k + 1)` under speculation (the leaf's
    /// `verify::decode_rows`).
    pub fn decode_rows(&self) -> u32 {
        self.speculation.map_or(self.decode_lanes, |s| s.decode_rows(self.decode_lanes))
    }

    /// The slots every K class gets first and keeps for its LRU: those of
    /// the widest decode step ([`class_minimum_slots`] of
    /// [`EngineOptions::decode_rows`]). The one minimum the cache's split,
    /// the plan's and the load's alike, and the pinned hot set keep.
    pub fn class_minimum_slots(&self) -> u32 {
        class_minimum_slots(self.decode_rows(), self.experts_per_token)
    }

    /// GitHub #1016: the slots the widest decode step's selection takes at
    /// most in one K class, its lookahead aside: what the device's residency
    /// needs free or held in a class to run that step, refusing it otherwise.
    /// What a class keeps for its LRU while the solo read's loan is out
    /// ([`residency_pools`]).
    pub fn class_selection_slots(&self) -> u32 {
        min_slots_per_class(self.decode_rows(), self.experts_per_token, 0)
    }

    /// The speculative backend the pool is built for: an MTP load's head is
    /// one more attention section of it, a DFlash2 load's lanes keep its
    /// drafter's window (GitHub #814); nothing else changes the pool.
    pub fn pool_backend(&self) -> Option<SpeculativeBackend> {
        self.speculation
            .map(|s| s.backend())
            .filter(|&b| b == SpeculativeBackend::Mtp || b == SpeculativeBackend::Dflash2)
    }

    /// Every retained slot, device and host: the scheduler's slot indices,
    /// the device ones first.
    pub fn retained_slots(&self) -> u32 {
        self.retained_device_slots + self.retained_host_slots
    }

    /// The sequence pool these options build: [`EngineOptions::kv_pool_pages`]
    /// shared by the lanes, or with none every lane's whole context, plus one
    /// page per retained slot -- a checkpoint keeps the page its opener ends
    /// inside, as on the 27B (`VramRequest::retained_slots`).
    pub fn pool_budget(&self) -> SeqPoolBudget {
        let whole_contexts = self.max_context_tokens.div_ceil(64) * self.decode_lanes + self.retained_slots();
        self.pool_budget_of(self.kv_pool_pages.unwrap_or(whole_contexts))
    }

    /// [`EngineOptions::pool_budget`] at `pages` KV pages: what the VRAM plan
    /// asks the pool's arena of at any size.
    pub fn pool_budget_of(&self, pages: u32) -> SeqPoolBudget {
        SeqPoolBudget {
            kv_format: self.kv_format,
            kv_page_group_count: pages,
            max_context_tokens: self.max_context_tokens,
            slot_count: self.decode_lanes,
            retained_slot_count: self.retained_device_slots,
            retained_host_slot_count: self.retained_host_slots,
        }
    }
}

/// The device bytes a pool of `budget` holds for `config`: its KV arena,
/// the lanes' state, the device retained slots' images, the residual window
/// and the indexer and n-gram sections (the indexer's keys, 768 bytes per
/// token of context, are part of the context's price, not the KV line
/// alone). The host retained slots are host memory, in none of these.
pub fn pool_device_bytes(
    config: &ModelConfig,
    budget: &SeqPoolBudget,
    backend: Option<SpeculativeBackend>,
) -> Result<u64, String> {
    pool_device_bytes_with_drafter(config, budget, backend, None)
}

/// [`pool_device_bytes`] of a pool whose DFlash2 window is the drafter
/// `dflash2`'s (GitHub #814; `None`: the 27B's), the window in its lanes'
/// state.
pub fn pool_device_bytes_with_drafter(
    config: &ModelConfig,
    budget: &SeqPoolBudget,
    backend: Option<SpeculativeBackend>,
    dflash2: Option<&crate::dflash2_geometry::Dflash2Geometry>,
) -> Result<u64, String> {
    let plan = SeqPool::plan_with_drafter(config, budget, backend, dflash2)?;
    Ok(plan.kv_bytes
        + plan.lane_state_bytes
        + plan.retained_state_bytes
        + plan.hq_residual_bytes
        + plan.indexer_bytes
        + plan.ngram_conv_bytes)
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            prefill_chunk_tokens: 2048,
            max_context_tokens: 32 * 1024,
            kv_format: KvFormat::HqE8_2b,
            decode_lanes: DEFAULT_DECODE_LANES,
            experts_per_token: crate::moe::MoeGeometry::FLASH_NEXT.top_k,
            expert_cache_bytes: 12 << 30,
            planned_staging_ring_bytes: 0,
            expert_split: ExpertSplit::default(),
            rebalance: None,
            lend: None,
            solo_loan: None,
            kv_pool_pages: None,
            ngram: NgramTableOptions::default(),
            ngram_cache: crate::ngram_cache::PersistenceOptions::default(),
            capture_graphs: true,
            retained_device_slots: 0,
            retained_host_slots: 0,
            kv_ram_arena_bytes: 0,
            speculation: None,
            rope_scaling: RopeScaling::NONE,
            vision: None,
            dense_six_bit: false,
            prefill_dense_activations: crate::prefill_attention::PrefillDenseActivations::Bf16,
            prefill_hc_activations: crate::prefill_attention::PrefillHcActivations::Follow,
            prefill_attention_pairs: crate::prefill_attention::PrefillAttentionPairs::Auto,
            prefill_graphs: crate::vram::PrefillGraphBudget::default(),
        }
    }
}

/// The calibration selections per (layer, expert) the converter recorded
/// in the artifact's sidecar (`<artifact>.conversion.json`, its
/// `expert_traffic`), or `None` when the sidecar has none.
pub fn sidecar_traffic(artifact: &Path) -> Option<Vec<u64>> {
    let text = std::fs::read_to_string(ignis_artifact::packer::sidecar_path(artifact)).ok()?;
    let json: serde_json::Value = serde_json::from_str(&text).ok()?;
    json.get("expert_traffic")?
        .get("layers")?
        .as_array()?
        .iter()
        .map(|layer| layer.get("counts")?.as_array()?.iter().map(|c| c.as_u64()).collect::<Option<Vec<u64>>>())
        .collect::<Option<Vec<Vec<u64>>>>()
        .map(|layers| layers.concat())
}

/// The calibration traffic the expert cache is split by: the artifact's
/// sidecar's over `catalog`, or uniform when it has none (or one for other
/// experts). A `.ignis` model's is in its file
/// ([`crate::residency::load::recorded_traffic`]).
pub fn expert_traffic(path: &Path, catalog: &ExpertCatalog) -> Result<ExpertTraffic, String> {
    let entries = usize::from(catalog.layers()) * usize::from(catalog.experts());
    let recorded = if ignis_artifact::ignis::is_ignis(path) {
        let main = Reader::open(path).map_err(|e| e.to_string())?;
        crate::residency::load::recorded_traffic(&main, catalog)?
    } else {
        sidecar_traffic(path).filter(|counts| counts.len() == entries)
    };
    let counts = recorded.unwrap_or_else(|| vec![1; entries]);
    ExpertTraffic::new(catalog, counts).map_err(|e| e.to_string())
}

/// The slots a K class needs for a decode step of `rows` rows of a model
/// that selects `experts_per_token`: its selection and lookahead, as if all
/// of them fell in that class. A load asks it of its widest step
/// ([`EngineOptions::class_minimum_slots`]).
pub fn class_minimum_slots(rows: u32, experts_per_token: u32) -> u32 {
    min_slots_per_class(rows, experts_per_token, LOOKAHEAD_WIDTH)
}

/// The rebalancing a load of `options` runs over `catalog`, the policy
/// model's settings: `options.rebalance` with every class keeping the widest
/// decode step's slots ([`EngineOptions::class_minimum_slots`], the minimum
/// the split and the pinned hot set keep). None when the options ask for
/// none, and on a device-only load, whose cache holds every projection.
pub fn rebalance_settings(options: &EngineOptions, catalog: &ExpertCatalog) -> Option<Rebalance> {
    let r = options.rebalance?;
    if device_only(options, catalog) {
        return None;
    }
    Some(r.keeping(options.class_minimum_slots()))
}

/// The lending a load of `options` runs over `catalog`: `options.lend`, or
/// none when the options ask for none and on a device-only load, which has
/// no staging ring to lend. Its slots are the load's ([`ResidencyPools::lend`]).
pub fn lend_settings(options: &EngineOptions, catalog: &ExpertCatalog) -> Option<ExpertLend> {
    options.lend.filter(|_| !device_only(options, catalog))
}

/// The expert residency of the artifact at `path` bound as `plan`, for a
/// load of `options` (spec flash-next/03): the eight K-class pools split from
/// `expert_cache_bytes` the way one LRU over the calibration traffic would
/// hold them (the sidecar's; uniform when it has none), the pinned pool
/// filled from the file, and the warm start -- the hottest projections,
/// hottest first, up to each pool -- before the first step.
///
/// A cache that holds every projection (ADR 0045's resident load, a ~96 GB
/// card) gets no pinned pool at all: every record goes from the file straight
/// to its slot, a layer at a time ([`stream_expert_layers`]), and no step
/// ever misses. The ~38 GB the pool pinned for the life of the load stays
/// free for the rest of the host plan, the n-gram table first; and with no
/// miss nothing stages, so it reserves no prefill staging ring (~1.6 GB of
/// VRAM on the trellis-a25 artifact, the KV pool's on that branch).
///
/// With a pinned hot set ([`pinned_experts`], GitHub #329 item 12) the pool
/// is laid out without the pinned records, which go from the file straight
/// to their pinned slots ([`stream_pinned_records`]) before the pool is
/// filled and the LRU warm-started around them.
pub fn build_residency(path: &Path, plan: &FlashNextPlan, options: &EngineOptions) -> Result<DeviceResidency, String> {
    let index = &plan.experts;
    let cat = catalog(index)?;
    let layout = pool_layout(index);
    let traffic = expert_traffic(path, &cat)?;
    // A device-only residency never misses, so it never stages: no ring, as
    // the VRAM plan's resident branch placed none (GitHub #329 item 2).
    let no_host_pool = device_only(options, &cat);
    let ResidencyPools { cache, pinned, lend, solo_lend } =
        residency_pools(options, &cat, &traffic).map_err(|e| e.to_string())?;
    let desc = residency_desc(
        options,
        &cat,
        &cache,
        &PinnedExperts::default(),
        if no_host_pool { 0 } else { layout.bytes },
        lend,
        solo_lend,
    );
    if no_host_pool {
        let mut residency = DeviceResidency::new(&desc, &layout.k2, &[])?;
        stream_expert_layers(path, index, |layer| residency.admit(&layer.keys, &layer.bytes, &layer.offsets))
            .map_err(|e| format!("admit the experts: {e}"))?;
        residency.admit_finish()?;
        return Ok(residency);
    }
    if !pinned.is_empty() {
        let by_key = pinned.by_key(&cat);
        let layout = pool_layout_without(index, &by_key);
        let desc = residency_desc(options, &cat, &cache, &pinned, layout.bytes, lend, solo_lend);
        let mut residency = DeviceResidency::new(&desc, &layout.k2, &layout.offsets)?;
        stream_pinned_records(path, index, &by_key, |layer| residency.admit(&layer.keys, &layer.bytes, &layer.offsets))
            .map_err(|e| format!("admit the pinned experts: {e}"))?;
        residency.admit_finish()?;
        let pool = residency.host_pool_mut().ok_or("residency: no host pool")?;
        fill_expert_pool_except(path, index, &layout, pool).map_err(|e| format!("fill the expert pool: {e}"))?;
        residency.warm_start(&warm_start_order(&traffic))?;
        return Ok(residency);
    }
    let mut residency = DeviceResidency::new(&desc, &layout.k2, &layout.offsets)?;
    let pool = residency.host_pool_mut().ok_or("residency: no host pool")?;
    fill_expert_pool(path, index, pool).map_err(|e| format!("fill the expert pool: {e}"))?;
    residency.warm_start(&warm_start_order(&traffic))?;
    Ok(residency)
}

/// The residency descriptor [`build_residency`] creates for a load of
/// `options` over `catalog`: `cache`'s pools less the pinned hot set
/// `pinned` for the LRU, each class's pinned slots past it, the rebalancing
/// the options ask for ([`rebalance_settings`]), the ring's lent slots `lend`
/// ([`ResidencyPools::lend`]) and the solo read's block with its loan's lent
/// slots `solo_lend` ([`ResidencyPools::solo_lend`]); a host pool of
/// `host_pool_bytes`, 0 on a device-only load. Host arithmetic alone, so a
/// test holds every load's descriptor to the leaf's own checks with no GPU.
pub fn residency_desc(
    options: &EngineOptions,
    catalog: &ExpertCatalog,
    cache: &ExpertCachePlan,
    pinned: &PinnedExperts,
    host_pool_bytes: u64,
    lend: Option<Lend>,
    solo_lend: Option<Lend>,
) -> ResidencyDesc {
    let (one_row, per_row) = budget_words(Some(default_prefetch_budget()));
    ResidencyDesc {
        layers: u32::from(catalog.layers()),
        experts: u32::from(catalog.experts()),
        capacity: pinned.lru_capacity(cache.capacity()),
        record_bytes: std::array::from_fn(|i| catalog.slot_bytes_at(i)),
        max_tokens: residency_max_tokens(options),
        lookahead_width: LOOKAHEAD_WIDTH,
        // The lookahead a prefill chunk ranks per token is the next router's
        // own selection, since a chunk streams it unbudgeted (GitHub #306,
        // docs/findings/2026-10-07-flash-next-agent-turn-tail.md).
        prefill_lookahead_width: options.experts_per_token,
        top_k: options.experts_per_token,
        prefetch_budget_one_row_bytes: one_row,
        prefetch_budget_per_row_bytes: per_row,
        staging_half_bytes: cache.staging_ring_bytes / 2,
        host_pool_bytes,
        copy_blocks: 16,
        report: 0,
        pinned: pinned.per_class,
        rebalance: RebalanceDesc::new(rebalance_settings(options, catalog), catalog, pinned.per_class),
        lend: LendDesc::new(lend, lend_settings(options, catalog).map_or(0, |l| l.extent_bytes)),
        // GitHub #934: the solo read's block before the ring, and the loan's own lent slots.
        solo_narrow_bytes: options.solo_loan.map_or(0, |loan| loan.narrow_bytes),
        solo_lent_bytes: options.solo_loan.map_or(0, |loan| loan.lent_bytes),
        solo_lent_slots: solo_lend.unwrap_or_default().slots,
    }
}

/// Whether a load of `options` keeps every expert of `catalog` in VRAM and
/// none in RAM: its cache holds the whole catalog (the VRAM plan's resident
/// branch hands it exactly that).
pub fn device_only(options: &EngineOptions, catalog: &ExpertCatalog) -> bool {
    holds_every_expert(catalog, options.expert_cache_bytes)
}

/// The tokens one residency step classifies at most for a load of
/// `options`: a prefill chunk, or a decode round's lanes.
fn residency_max_tokens(options: &EngineOptions) -> u32 {
    options.prefill_chunk_tokens.max(options.decode_lanes)
}

/// The expert cache a load of `options` builds ([`residency_pools`]): its
/// eight K-class pools, the pinned hot set it keeps in them, the LRU slots
/// per class its staging ring is lent as ([`lend_settings`]; `None` when it
/// lends nothing), and those its solo read's loan is lent as (GitHub #934,
/// [`EngineOptions::solo_loan`]; `None` with no loan).
#[derive(Debug, Clone, PartialEq)]
pub struct ResidencyPools {
    pub cache: ExpertCachePlan,
    pub pinned: PinnedExperts,
    pub lend: Option<Lend>,
    pub solo_lend: Option<Lend>,
}

impl ResidencyPools {
    /// The LRU's slots per class: the pools less the pinned slots.
    pub fn lru_capacity(&self) -> [u32; KClass::COUNT] {
        self.pinned.lru_capacity(self.cache.capacity())
    }
}

/// Why [`residency_pools`] refused a load: the cache's split, a pinned
/// hot set it cannot hold, which the server names by where its budget was
/// set ([`PinRefused::naming`]), or (GitHub #934) a solo read's loan on a
/// load that lends no staging ring, whose plan sized the workspace at the
/// chunk on the loan it cannot run, or (GitHub #1016) one whose cache less
/// the loan cannot hold the fixed part, `fixed_bytes`, with each class's
/// widest decode step's selection beside it ([`residency_pools`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PoolsRefused {
    Split(ExpertCachePlanError),
    Pin(PinRefused),
    SoloLoanUnlent,
    SoloLoanOverFixedPart { lent_bytes: u64, fixed_bytes: u64 },
}

impl std::fmt::Display for PoolsRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Split(refused) => refused.fmt(f),
            Self::Pin(refused) => refused.fmt(f),
            Self::SoloLoanUnlent => f.write_str(
                "the solo read's loan is lent to the expert cache beside its staging ring, and this load lends \
                 none (vram.expert_lend off, or every expert in VRAM): a plan sized on the loan cannot run without it",
            ),
            Self::SoloLoanOverFixedPart { lent_bytes, fixed_bytes } => write!(
                f,
                "the expert cache less the solo read's {lent_bytes}-byte loan cannot hold its {fixed_bytes}-byte fixed \
                 part with each class's widest decode step's selection beside it: a narrower solo width, a larger \
                 vram.expert_lru_bytes or a larger cache runs the read"
            ),
        }
    }
}

/// The expert cache a load of `options` builds: the eight K-class pools
/// split from `expert_cache_bytes` the way one LRU over the calibration
/// traffic would hold them, each class given the widest decode step's slots
/// first ([`EngineOptions::class_minimum_slots`]), and the pinned hot set
/// ([`pinned_experts`]). [`build_residency`] builds them, and the server's
/// plan charges the host pool and names the pinned set from the same call
/// with the same options (GitHub #329 item 12), so the plan and the load pin
/// the same experts. The staging ring is two layers of the projections
/// outside that pinned set, or the plan's where that is wider
/// ([`staging_ring_bytes_reserved`], GitHub #858): the cache's
/// `staging_ring_bytes`, which the descriptor's halves and the lent slots
/// take.
pub fn residency_pools(
    options: &EngineOptions,
    catalog: &ExpertCatalog,
    traffic: &ExpertTraffic,
) -> Result<ResidencyPools, PoolsRefused> {
    let tables = residency_table_bytes(
        u64::from(catalog.layers()),
        u64::from(catalog.experts()),
        u64::from(residency_max_tokens(options)),
        u64::from(LOOKAHEAD_WIDTH),
    );
    // The split sees the cache's bytes alone: the ring follows the pinned set
    // the split gives.
    let whole = ExpertCacheRequest {
        budget_bytes: options.expert_cache_bytes + tables,
        planned_bytes: 0,
        staging_ring_bytes: 0,
        table_bytes: tables,
        floor_bytes: 0,
        allow_below_floor: false,
        catalog,
        traffic,
        min_slots: options.class_minimum_slots(),
    };
    let mut cache = plan_expert_cache(&whole).map_err(PoolsRefused::Split)?;
    let pinned = pinned_experts(options, catalog, traffic, &cache).map_err(PoolsRefused::Pin)?;
    // GitHub #934, #1016 (ADR 0113): the solo read's loan comes out of the
    // LRU of the cache's own pools, split as a cache that much smaller, and
    // is lent to it on its own; the fixed part is the whole cache's, expert
    // for expert, so writing, which always has the loan, has the fixed part
    // and the LRU of a load whose cache never lent one ([`solo_loan_pools`]).
    // It rides lending, as on the device.
    if options.solo_loan.is_some() && lend_settings(options, catalog).is_none() {
        return Err(PoolsRefused::SoloLoanUnlent);
    }
    let loan = options.solo_loan.map_or(0, |loan| loan.lent_bytes);
    let request = ExpertCacheRequest { budget_bytes: options.expert_cache_bytes.saturating_sub(loan) + tables, ..whole };
    let mut solo_lend = None;
    if loan > 0 {
        let smaller = plan_expert_cache(&request).map_err(PoolsRefused::Split)?;
        let floors = (options.class_minimum_slots(), options.class_selection_slots());
        let (own, lent) = solo_loan_pools(catalog, cache.capacity(), &smaller, pinned.per_class, floors, loan)
            .ok_or(PoolsRefused::SoloLoanOverFixedPart { lent_bytes: loan, fixed_bytes: pinned.bytes })?;
        let pool = |c: usize| ClassPool { slots: own[c], bytes: u64::from(own[c]) * catalog.slot_bytes_at(c) };
        cache = ExpertCachePlan { pools: std::array::from_fn(pool), ..smaller };
        solo_lend = Some(lent);
    }
    let staging_ring =
        staging_ring_bytes_reserved(catalog, options.expert_cache_bytes, &pinned, options.planned_staging_ring_bytes);
    cache.staging_ring_bytes = staging_ring;
    // The ring lent as the slots the split would add for its bytes: the
    // pins come out of both splits alike, so they cancel. GitHub #934: the
    // ring as those the cache with the loan adds for its own.
    let with_loan = ExpertCacheRequest { budget_bytes: request.budget_bytes + loan, ..request };
    let lend = match lend_settings(options, catalog) {
        Some(_) => Some(lend_slots(&with_loan, staging_ring).map_err(PoolsRefused::Split)?).filter(|l| !l.is_empty()),
        None => None,
    };
    Ok(ResidencyPools { cache, pinned, lend, solo_lend })
}

/// GitHub #1016 (ADR 0113): the own pools of a load on the solo read's loan
/// and the slots the loan is lent as, from the whole cache's pools `whole`,
/// the fixed part `pinned` they hold, and `smaller`, the split of the cache
/// less the loan. The own pools are `smaller`'s, each class holding its fixed
/// experts and, beside them, its widest decode step's selection (`floors.1`)
/// or every projection it has outside them; a class short of that takes the
/// slots from the class with the most LRU bytes above its own, one at a time.
/// Below the step's lookahead is allowed there: the loan is out only inside
/// one prefill call, and a prefill stages what finds no free slot, while a
/// decode step after a hand-back that failed still finds its selection's
/// room. The loan is lent as the slots that give each class back its pool in
/// `whole`, in no more than `lent_bytes`. Where they take more, a slot of the
/// class lending the most bytes (ties to the lower class) goes: dropped from
/// a class whose LRU stays above the widest decode step (`floors.0`) once
/// lent, else into the own pools where `smaller`'s bytes still hold it, else
/// dropped from a class whose LRU stays above its selection; so writing keeps
/// the step wherever the bytes allow. `None` where the cache less the loan
/// cannot hold that.
fn solo_loan_pools(
    catalog: &ExpertCatalog,
    whole: [u32; KClass::COUNT],
    smaller: &ExpertCachePlan,
    pinned: [u32; KClass::COUNT],
    (step, selection): (u32, u32),
    lent_bytes: u64,
) -> Option<([u32; KClass::COUNT], Lend)> {
    let slot = |c: usize| catalog.slot_bytes_at(c);
    let counts = catalog.class_counts();
    // The LRU slots a class keeps of `slots`: those, or every projection it has outside the pins.
    let least = |c: usize, slots: u32| (counts[c] - u64::from(pinned[c])).min(u64::from(slots)) as u32;
    let mut own = smaller.capacity();
    let mut short = 0;
    for c in 0..KClass::COUNT {
        let holds = pinned[c] + least(c, selection);
        if own[c] < holds {
            short += u64::from(holds - own[c]) * slot(c);
            own[c] = holds;
        }
    }
    while short > 0 {
        let spare = |c: usize| own[c] - pinned[c] - least(c, selection);
        let most = (0..KClass::COUNT)
            .filter(|&c| own[c] > pinned[c] + least(c, selection))
            .max_by_key(|&c| (u64::from(spare(c)) * slot(c), std::cmp::Reverse(c)))?;
        own[most] -= 1;
        short = short.saturating_sub(slot(most));
    }
    let mut lend = Lend { slots: std::array::from_fn(|c| whole[c].saturating_sub(own[c])) };
    while lend.bytes(catalog) > lent_bytes {
        let pooled: u64 = (0..KClass::COUNT).map(|c| u64::from(own[c]) * slot(c)).sum();
        let room = smaller.cache_bytes.saturating_sub(pooled);
        let most = |keeps: &dyn Fn(usize) -> bool| {
            (0..KClass::COUNT)
                .filter(|&c| lend.slots[c] > 0 && keeps(c))
                .max_by_key(|&c| (u64::from(lend.slots[c]) * slot(c), std::cmp::Reverse(c)))
        };
        let above = |floor: u32| move |c: usize| own[c] + lend.slots[c] > pinned[c] + least(c, floor);
        if let Some(c) = most(&above(step)) {
            lend.slots[c] -= 1;
        } else if let Some(c) = most(&|c| slot(c) <= room) {
            lend.slots[c] -= 1;
            own[c] += 1;
        } else {
            lend.slots[most(&above(selection))?] -= 1;
        }
    }
    Some((own, lend))
}

/// The expert cache's split the server's plan checks at start (ADR 0045):
/// the cache the VRAM plan `vram` left beside its other lines, against the
/// family's `floor_bytes` (GitHub #857, [`crate::residency::expert_cache_floor_bytes`];
/// `--vram-allow-expert-cache-below-floor`, on by default, lets it below with
/// a warning, GitHub #923) and the
/// class minimum of a load of `options` ([`EngineOptions::class_minimum_slots`]).
/// The same bytes and minimum as the load's split ([`residency_pools`]),
/// since the plan's residency line is the ring and `table_bytes`.
pub fn plan_cache_request<'a>(
    vram: &crate::VramPlan,
    table_bytes: u64,
    floor_bytes: u64,
    allow_below_floor: bool,
    options: &EngineOptions,
    catalog: &'a ExpertCatalog,
    traffic: &'a ExpertTraffic,
) -> ExpertCacheRequest<'a> {
    ExpertCacheRequest {
        budget_bytes: vram.total_bytes,
        planned_bytes: vram.total_bytes - vram.residency_bytes - vram.expert_cache_bytes,
        staging_ring_bytes: vram.staging_ring_bytes,
        table_bytes,
        floor_bytes,
        allow_below_floor,
        catalog,
        traffic,
        min_slots: options.class_minimum_slots(),
    }
}

/// The fixed part, the pinned hot set, a load of `options` keeps beside the
/// expert cache `cache` split for it (GitHub #329 item 12, #857): the
/// calibration-hottest whole experts, as `expert_split` asks ([`fixed_part`]):
/// until they reach the pinned hot set's bytes, or while the LRU keeps its
/// bytes. Each class keeps for its LRU the slots of the widest decode step the
/// load runs ([`EngineOptions::class_minimum_slots`]: a verify round's
/// `lanes * (k + 1)` rows under speculation, not the lanes), the minimum the
/// split gave it first, so no step finds its class without room. A pinned hot
/// set the walk cannot reach while keeping them is refused ([`PinRefused`]),
/// naming the most it can. None at `Fixed(0)`, and none on a device-only load,
/// which keeps no expert in RAM to begin with.
pub fn pinned_experts(
    options: &EngineOptions,
    catalog: &ExpertCatalog,
    traffic: &ExpertTraffic,
    cache: &ExpertCachePlan,
) -> Result<PinnedExperts, PinRefused> {
    if !options.expert_split.fixes_any() || device_only(options, catalog) {
        return Ok(PinnedExperts::default());
    }
    let keep = options.class_minimum_slots();
    fixed_part(catalog, traffic, cache.capacity(), keep, options.expert_split).map_err(|short| PinRefused {
        asked: short.asked,
        most: short.most,
        keep,
        rows: options.decode_rows(),
        lanes: options.decode_lanes,
    })
}

/// The artifact's non-expert tensors placed on the device, and the device
/// they live on. Dropping it frees the weight arena: `MaterializedArtifact`
/// has no `Drop` of its own, since its release needs the device that placed
/// it, and without this every load in a process left its ~5 GB of weights
/// behind (the fourth load of `flash_next_forward_gpu` ran out of VRAM).
pub struct DeviceWeights {
    artifact: MaterializedArtifact,
    device: CudaDevice,
    six_bit: bool,
}

impl DeviceWeights {
    /// Place the device tensors of `plan` on device 0.
    pub fn place(reader: &Reader, plan: &FlashNextPlan) -> Result<Self, String> {
        let mut device = CudaDevice::create(0).map_err(|e| format!("CUDA device: {e}"))?;
        let artifact = materialize(reader, &plan.plan, &mut device, None).map_err(|e| format!("materialize: {e}"))?;
        Ok(Self { artifact, device, six_bit: false })
    }

    /// GitHub #881: rewrites the placed FP8 matrices the six-bit form takes
    /// ([`crate::dense_six_bit::holds`]) in place, once: a second call
    /// rewrites nothing. What a load under
    /// [`EngineOptions::dense_six_bit`] binds.
    pub fn rewrite_six_bit(&mut self, plan: &FlashNextPlan, geometry: &FlashNextGeometry) -> Result<(), String> {
        if self.six_bit {
            return Ok(());
        }
        let mut entries = flash_next::global_entries(geometry);
        for layer in 0..geometry.layers {
            entries.extend(flash_next::layer_entries(geometry, layer));
        }
        for entry in &entries {
            if entry.role != flash_next::Role::Device
                || entry.format != ignis_artifact::NumericFormat::Fp8E4M3FnRowBf16S
                || !crate::dense_six_bit::holds(&entry.name)
            {
                continue;
            }
            let flash_next::ShapeRule::Exact(dims) = &entry.shape else {
                return Err(format!("{}: a device tensor has an exact shape", entry.name));
            };
            let [rows, cols] = dims.as_slice() else {
                return Err(format!("{}: a matrix of rank {}", entry.name, dims.len()));
            };
            let handle = *plan.handles.get(&entry.name).ok_or_else(|| format!("{}: not bound by the plan", entry.name))?;
            let view = self.artifact.device_view(handle).map_err(|e| e.to_string())?;
            let (rows, cols) = (u32::try_from(*rows).map_err(|e| e.to_string())?, u32::try_from(*cols).map_err(|e| e.to_string())?);
            // SAFETY: the view is this load's own placed payload, which nothing reads before the
            // model is loaded, and `six_bit` keeps it from a second rewrite.
            unsafe { crate::dense_six_bit::rewrite(view.base as *mut std::ffi::c_void, rows, cols) }
                .map_err(|e| format!("{}: {e}", entry.name))?;
        }
        self.six_bit = true;
        Ok(())
    }

    /// Whether [`DeviceWeights::rewrite_six_bit`] rewrote the weights.
    pub fn six_bit(&self) -> bool {
        self.six_bit
    }

    pub fn artifact(&self) -> &MaterializedArtifact {
        &self.artifact
    }

    pub fn device(&self) -> &CudaDevice {
        &self.device
    }
}

impl Drop for DeviceWeights {
    fn drop(&mut self) {
        let _ = self.artifact.release_arena(&mut self.device);
    }
}

/// GitHub #814: the test-only readouts of a DFlash2 load's drafter, in a
/// module of their own so that this serving module names no replay seam
/// (`crates/core/tests/replay_seams_test_only.rs`).
#[cfg(feature = "cuda")]
mod readout;

/// GitHub #872: the KLD gate's writing route, test-only, in a module of its
/// own for the same reason: lanes walked teacher-forced along held-out texts.
#[doc(hidden)]
pub mod writing;

/// GitHub #878: what the prompt chunk graphs' test drives, test-only, in a
/// module of its own as well: a sequence prefilled span by span, and the
/// graphs turned on or off.
mod prefill_graphs;

/// GitHub #1010: a prompt prefilled with the attention-score tap armed,
/// test-only, in a module of its own as well, behind the tap's feature.
#[cfg(feature = "attn-tap")]
mod attention_tap;
#[cfg(feature = "attn-tap")]
pub use attention_tap::TappedPrompt;

/// A loaded Flash-Next model and everything it runs on. Field order is drop
/// order: the model goes before the pool it captured graphs against, the
/// residency and device weights it borrows, and the device they live on.
pub struct FlashNextEngine {
    model: Model,
    pool: SeqPool,
    // An MTP load's head (spec flash-next/07): the model points into it.
    _mtp: Option<crate::flash_next_mtp::MtpHead>,
    // A vision load's tower (GitHub #557): the model points into it too.
    _tower: Option<crate::flash_next_vision::Tower>,
    // A DFlash2 load's drafter (GitHub #814): the model points into it too.
    _dflash2: Option<crate::flash_next_dflash2::Dflash2Drafter>,
    residency: DeviceResidency,
    table: NgramTable,
    _weights: DeviceWeights,
    config: ModelConfig,
    options: EngineOptions,
    graphs_ready: u32,
    graph_error: Option<String>,
    planned: IgnisModelReservations,
}

/// [`qwen4_dir`] with `IGNIS_QWEN4_DIR` unset: a name no directory can have
/// on Windows, which says what is missing where a test or an example prints
/// the path it found no artifact at.
const QWEN4_DIR_UNSET: &str = "<IGNIS_QWEN4_DIR unset>";

/// Qwen4-35B-A3B's model directory, as `IGNIS_QWEN4_DIR` names it: the one
/// place the examples and the real-artifact tests look it up; each keeps its
/// own answer to a directory with no artifact in it. The library names no
/// machine's directory: unset, the variable gives [`QWEN4_DIR_UNSET`], and
/// `make` exports the machine's (`local.mk`).
pub fn qwen4_dir() -> PathBuf {
    qwen4_dir_from(std::env::var_os("IGNIS_QWEN4_DIR"))
}

fn qwen4_dir_from(set: Option<std::ffi::OsString>) -> PathBuf {
    set.map_or_else(|| PathBuf::from(QWEN4_DIR_UNSET), PathBuf::from)
}

/// GitHub #847: the directory of Qwen4-35B-A3B's file whose routed experts
/// are NVFP4 (GitHub #845), as `IGNIS_QWEN4_NVFP4_DIR` names it
/// ([`ignis_artifact::machine_path`]: unset, a path that names the variable
/// and holds nothing), as [`qwen4_dir`] the trellis file's. It may hold that
/// file alone: the references a test reads it against are the same model's,
/// in [`qwen4_dir`].
pub fn qwen4_nvfp4_dir() -> PathBuf {
    ignis_artifact::machine_path("IGNIS_QWEN4_NVFP4_DIR")
}

/// The main container of a model directory as the conversion writes it:
/// Qwen4-35B-A3B's where `dir` holds that one -- the trellis container, else
/// the `.ignis` file whose experts are NVFP4 (GitHub #847) -- else
/// Flash-Next's, there or not.
pub fn artifact_in(dir: &Path) -> PathBuf {
    [QWEN4_35B_A3B_ARTIFACT_FILE_NAME, QWEN4_35B_A3B_NVFP4_ARTIFACT_FILE_NAME]
        .iter()
        .map(|name| dir.join(name))
        .find(|path| path.exists())
        .unwrap_or_else(|| dir.join(ARTIFACT_FILE_NAME))
}

/// GitHub #847, test-only: whether the GPU tests that run on Qwen4-35B-A3B
/// run on its file whose routed experts are NVFP4: `IGNIS_TEST_QWEN4_EXPERTS`
/// set to `nvfp4`; unset, or `trellis`, they run on the trellis file, as
/// before. One run of a suite holds its rules on the NVFP4 file this way, as
/// `IGNIS_TEST_SPEED_OPTIONS` does on the speed options.
#[doc(hidden)]
pub fn qwen4_test_experts_nvfp4() -> bool {
    qwen4_test_experts_from(std::env::var("IGNIS_TEST_QWEN4_EXPERTS").ok().as_deref())
        .unwrap_or_else(|e| panic!("IGNIS_TEST_QWEN4_EXPERTS: {e}"))
}

fn qwen4_test_experts_from(set: Option<&str>) -> Result<bool, String> {
    match set {
        None | Some("trellis") => Ok(false),
        Some("nvfp4") => Ok(true),
        Some(other) => Err(format!("`{other}` is neither trellis nor nvfp4")),
    }
}

/// GitHub #847, test-only: the Qwen4-35B-A3B file a GPU test loads: the
/// NVFP4 one in [`qwen4_nvfp4_dir`] under [`qwen4_test_experts_nvfp4`],
/// else the trellis one in [`qwen4_dir`]. Either way its references are
/// [`qwen4_dir`]'s.
#[doc(hidden)]
pub fn qwen4_test_artifact() -> PathBuf {
    if qwen4_test_experts_nvfp4() {
        qwen4_nvfp4_dir().join(QWEN4_35B_A3B_NVFP4_ARTIFACT_FILE_NAME)
    } else {
        qwen4_dir().join(QWEN4_35B_A3B_ARTIFACT_FILE_NAME)
    }
}

/// GitHub #847, test-only: `options` for a test's load of
/// [`qwen4_test_artifact`]: as given, or, under
/// [`qwen4_test_experts_nvfp4`], with an expert cache of every NVFP4 expert
/// where it named fewer bytes, so a test sized for every trellis expert keeps
/// every NVFP4 one on the device too (#864: they offload as trellis ones do,
/// [`build_residency`]).
#[doc(hidden)]
pub fn qwen4_test_options(options: EngineOptions) -> EngineOptions {
    qwen4_test_options_for(qwen4_test_experts_nvfp4(), options)
}

fn qwen4_test_options_for(nvfp4: bool, options: EngineOptions) -> EngineOptions {
    if !nvfp4 {
        return options;
    }
    let geometry = FlashNextGeometry::qwen4_35b_a3b();
    let record = |projection| flash_next::nvfp4::record_bytes(&geometry, projection).expect("an NVFP4 record's bytes");
    let pair = record(flash_next::Projection::GateUp) + record(flash_next::Projection::Down);
    let every = geometry.layers as u64 * geometry.experts * pair;
    EngineOptions { expert_cache_bytes: options.expert_cache_bytes.max(every), ..options }
}

/// GitHub #820, test-only: how a deferred round's n-gram rows come
/// ([`FlashNextEngine::generate_deferred`],
/// [`FlashNextEngine::generate_speculative_deferred`]): `delay` after the
/// round asks for them, on every round; `stall` longer on the round it names
/// (a disk that stops answering for that long); none at all on `fail_round`,
/// whose fill fails.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DeferredRows {
    pub delay: std::time::Duration,
    pub stall: Option<(usize, std::time::Duration)>,
    pub fail_round: Option<usize>,
}

impl DeferredRows {
    /// What round `round`'s fill does before it gathers.
    fn before(&self, round: usize) -> Result<(), String> {
        if self.fail_round == Some(round) {
            return Err(format!("round {round} has no rows, by the test"));
        }
        let stall = self.stall.filter(|(at, _)| *at == round).map_or(std::time::Duration::ZERO, |(_, d)| d);
        std::thread::sleep(self.delay + stall);
        Ok(())
    }
}

impl FlashNextEngine {
    /// Load the artifact in `dir` ([`artifact_in`]).
    pub fn load(dir: &Path, options: EngineOptions) -> Result<Self, String> {
        Self::load_artifact(&artifact_in(dir), options)
    }

    /// Load the artifact at `path`, of any model Flash-Next's program runs
    /// ([`ModelFamily::WITH_EXPERTS`]), with its companions beside it.
    /// Refused with lending asked: this engine runs prefills with no
    /// hand-back, which is the server leaf's (`FlashNextLeaf`).
    pub fn load_artifact(path: &Path, options: EngineOptions) -> Result<Self, String> {
        if options.lend.is_some() {
            return Err("FlashNextEngine lends nothing (EngineOptions::lend): it prefills with no hand-back".to_owned());
        }
        // #710: the whole construction is the load the GPU profile's line
        // names: the experts, the n-gram table, the leaf, the pool, the graphs.
        let span = ignis_artifact::load_span();
        let reader = Reader::open(path).map_err(|e| format!("open {}: {e:?}", path.display()))?;
        let geometry = FlashNextGeometry::of(&reader).map_err(|e| e.to_string())?;
        let family = ModelFamily::of_flash_next_program(&reader.identity().model_id)?;
        let config = ModelConfig::flash_next_to_load(family, &geometry)?;
        let options = options.normalized().for_model(&config);
        let plan = flash_next::bind_as(&reader, family.model_id(), &geometry)
            .map_err(|e| format!("bind the {} artifact: {e:?}", family.name()))?;
        // Spec flash-next/07: the head's companion, pinned to this container before any byte of it
        // is read.
        let mtp = match options.pool_backend() {
            Some(SpeculativeBackend::Mtp) => Some(crate::flash_next_mtp::MtpHead::load(path, &reader, &geometry)?),
            Some(SpeculativeBackend::Dflash2 | SpeculativeBackend::VerifyOnly) | None => None,
        };
        // GitHub #814: a DFlash2 load's drafter, the model's own, held to this container before any
        // byte of it is read: a model with none (Flash-Next) is refused by name.
        let dflash2 = match options.pool_backend() {
            Some(SpeculativeBackend::Dflash2) => {
                Some(crate::flash_next_dflash2::Dflash2Drafter::load(path, &reader, &geometry)?)
            }
            Some(SpeculativeBackend::Mtp | SpeculativeBackend::VerifyOnly) | None => None,
        };
        // GitHub #557: a vision load's tower, from the companion held to this
        // container before any byte of it is read.
        let tower = crate::flash_next_vision::Tower::for_load(options.vision, path, &reader, config.hidden)?;
        let planned = plan_flash_next_reservations(
            &plan,
            &geometry,
            options.load_shape(),
            mtp.as_ref().map(|head| head.plan()),
            tower.as_ref().map(|tower| tower.plan()),
            dflash2.as_ref().map(|drafter| drafter.leaf()),
        )?;

        let mut weights = DeviceWeights::place(&reader, &plan)?;
        if options.dense_six_bit {
            weights.rewrite_six_bit(&plan, &geometry)?;
        }
        let residency = build_residency(path, &plan, &options)?;
        let ngram = config.ngram.ok_or("the Flash-Next topology has no n-gram embedding")?;
        let table = NgramTable::from_cached_artifact(
            path, reader, &plan, ngram, options.ngram, &options.ngram_cache,
        )?;
        let model = load_flash_next(
            &plan,
            &geometry,
            weights.artifact(),
            options.load_shape(),
            &residency,
            mtp.as_ref(),
            tower.as_ref(),
            dflash2.as_ref().map(|drafter| drafter.leaf()),
        )?;
        // The pool is planned against what is free before it is created, so a
        // context the card cannot hold is a refusal naming it, not an
        // allocation failure.
        let budget = options.pool_budget();
        let drafter = dflash2.as_ref().map(|drafter| drafter.leaf().geometry());
        let pool_bytes = pool_device_bytes_with_drafter(&config, &budget, options.pool_backend(), drafter)?;
        let free = weights.device().free_bytes().unwrap_or(u64::MAX);
        if pool_bytes > free {
            return Err(format!(
                "the sequence pool of {} lanes of {} tokens needs {pool_bytes} bytes (KV, lane state, the \
                 indexer's keys and the n-gram state), and {free} are free after the weights, the program and \
                 the expert cache: shorten max_context_tokens or the expert cache",
                options.decode_lanes, options.max_context_tokens
            ));
        }
        let pool = SeqPool::create_with_drafter(&config, &budget, options.pool_backend(), drafter)?;
        let (graphs_ready, graph_error) = if options.capture_graphs {
            // GitHub #820: the n-gram gate only where rows come from disk.
            crate::step::flash_next_ngram_rows_in_ram(&model, table.is_whole())?;
            let capture = capture_decode_graphs(&model, &pool)?;
            let mask = (1..=options.decode_lanes).filter(|&w| capture.is_ready(w)).fold(0, |mask, w| mask | 1 << (w - 1));
            let complete = mask == (1u32 << options.decode_lanes) - 1;
            (mask, (!complete).then(crate::step::last_decode_graph_error))
        } else {
            (0, None)
        };
        if let Some(span) = span {
            span.finish(&crate::model_load::flash_next_load_fields(
                family.model_id(),
                &options,
                weights.artifact().stats(),
                mtp.is_some(),
                dflash2.is_some(),
            ));
        }
        Ok(Self {
            model,
            pool,
            _mtp: mtp,
            _tower: tower,
            _dflash2: dflash2,
            residency,
            table,
            _weights: weights,
            config,
            options,
            graphs_ready,
            graph_error,
            planned,
        })
    }

    pub fn vocab(&self) -> usize {
        self.config.vocab as usize
    }

    pub fn options(&self) -> &EngineOptions {
        &self.options
    }

    /// GitHub #933: the GDN prefill route this load's prompt chunks run, as
    /// the leaf decided it at load (every model's ignis's own by default, the
    /// vendored kernels under `IGNIS_GDN_PREFILL=vendored`).
    pub fn gdn_prefill(&self) -> crate::GdnPrefill {
        self.model.gdn_prefill()
    }

    /// Bit `w - 1` set when the round of `w` lanes replays a graph.
    pub fn graphs_ready(&self) -> u32 {
        self.graphs_ready
    }

    /// Bit `w - 1` set when the verify round of `w` lanes replays its pass
    /// and commit graphs (spec flash-next/07); 0 without speculation.
    pub fn verify_graphs_ready(&self) -> Result<u32, String> {
        crate::step::program_stats(&self.model, &self.pool).map(|stats| stats.verify_graph_ready_mask)
    }

    /// What the round graphs hold (GitHub #820): the n-gram gate where the
    /// table is not whole in RAM, the mapped hand-backs.
    pub fn round_graphs(&self) -> Result<crate::step::RoundGraphs, String> {
        crate::step::flash_next_round_graphs(&self.model)
    }

    /// GitHub #940 (test-only): the prefill route the load's routed experts
    /// read a prompt chunk with, `crate::moe::PREFILL_*`: the integer route
    /// on Qwen4-35B-A3B's trellis experts, F16 elsewhere, or the one
    /// `IGNIS_MOE_PREFILL` named. No serving path calls it.
    #[doc(hidden)]
    pub fn moe_prefill_route(&self) -> Result<u32, String> {
        crate::step::flash_next_moe_prefill_route(&self.model)
    }

    /// GitHub #836 (test-only): the GPU's clock since the load's capture,
    /// under `IGNIS_ROUND_TIMING=1`: how long the GPU worked and its wait for
    /// the rounds' launches; nothing without the switch. No serving path
    /// calls it.
    #[doc(hidden)]
    pub fn gpu_clock(&self) -> (std::time::Duration, crate::chain_timing::LaunchWait) {
        (crate::step::gpu_worked(&self.model), crate::step::launch_waited(&self.model))
    }

    /// GitHub #829 (test-only): this load's DFlash2 rounds choose their draft
    /// length by `draft_length` from now on. The leaf is the same either way
    /// (it captured every window a DFlash2 round may run at), so one load
    /// writes with the rule and without it. No serving path calls it.
    #[doc(hidden)]
    pub fn set_draft_length(&mut self, draft_length: crate::speculation::DraftLength) {
        self.options.speculation = self.options.speculation.map(|s| s.with_draft_length(draft_length));
    }

    /// Why a width's graph did not capture (the leaf's last capture error),
    /// when one did not.
    pub fn graph_error(&self) -> Option<&str> {
        self.graph_error.as_deref()
    }

    /// The reservations the load planned before anything was on the device,
    /// and what the loaded model holds (`ignis_model_stats`): equal, or the
    /// plan no longer describes the load.
    pub fn planned(&self) -> IgnisModelReservations {
        self.planned
    }

    pub fn reserved(&self) -> IgnisModelReservations {
        self.model.stats().reserved
    }

    /// The item bound this load's encode holds (GitHub #557, #558): the
    /// largest item its prefill scratch and its expert staging ring take, at
    /// most the bound it was loaded with; 0 without vision.
    pub fn vision_item_max_tokens(&self) -> u32 {
        self.model.vision_item_max_tokens()
    }

    pub fn residency(&self) -> &DeviceResidency {
        &self.residency
    }

    pub fn ngram_table(&self) -> &NgramTable {
        &self.table
    }

    /// Prefill `tokens` from position 0 on a fresh sequence and hand every
    /// position's BF16 logits to `sink(first_row, rows)`, a chunk at a time.
    pub fn span_logits(
        &mut self,
        tokens: &[u32],
        sink: &mut dyn FnMut(usize, &[u16]) -> Result<(), String>,
    ) -> Result<(), String> {
        if tokens.len() > self.options.max_context_tokens as usize {
            return Err(format!("{} tokens past the load's {} context", tokens.len(), self.options.max_context_tokens));
        }
        let vocab = self.vocab();
        let mut seq = self.pool.alloc(self.options.max_context_tokens)?;
        let mut context = self.table.new_context();
        let chunk = self.options.prefill_chunk_tokens as usize;
        let mut rows = Vec::new();
        let mut logits = Vec::new();
        for (index, piece) in tokens.chunks(chunk).enumerate() {
            rows.resize(piece.len() * self.table.token_bytes(), 0);
            self.table.stage(&mut context, piece, &mut rows)?;
            logits.resize(piece.len() * vocab, 0);
            let ids: Vec<i32> = piece.iter().map(|&t| t as i32).collect();
            let start = (index * chunk) as u64;
            prefill_flash_next(
                &self.model,
                &self.pool,
                &mut seq,
                &ids,
                start,
                None,
                false,
                SamplingParams::greedy(),
                &[],
                Redirect::NONE,
                &rows,
                None,
                Some(&mut logits),
                None,
            )?;
            sink(index * chunk, &logits)?;
        }
        Ok(())
    }

    /// The last position's logits of `tokens` prefilled from position 0 on a
    /// fresh sequence, as floats: the draw's own row, which a span's row at
    /// the same position equals bit for bit where the two cut the same chunks.
    pub fn last_logits(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let mut seq = self.pool.alloc(self.options.max_context_tokens)?;
        let mut context = self.table.new_context();
        let mut rows = vec![0u8; tokens.len() * self.table.token_bytes()];
        self.table.stage(&mut context, tokens, &mut rows)?;
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let mut logits = vec![0f32; self.vocab()];
        prefill_flash_next(
            &self.model,
            &self.pool,
            &mut seq,
            &ids,
            0,
            None,
            false,
            SamplingParams::greedy(),
            &[],
            Redirect::NONE,
            &rows,
            None,
            None,
            Some(&mut logits),
        )?;
        Ok(logits)
    }

    /// GitHub #557: `columns` (BF16 bits, `[count][hidden]`) placed in a
    /// vision load's embedding pool as an embedding
    /// ([`crate::step::MediaEmbedding::place`]): rows a test knows, for
    /// [`FlashNextEngine::span`] to put over its placeholders.
    ///
    /// Test-only, as [`decode_standing`](Self::decode_standing) is: its
    /// callers, `tests/flash_next_vision_forward_gpu.rs` and
    /// `tests/flash_next_vision_speculative_gpu.rs`, are integration tests
    /// outside the crate. No serving path calls it.
    #[doc(hidden)]
    pub fn place_media(&self, columns: &[u16]) -> Result<MediaEmbedding<'_>, String> {
        MediaEmbedding::place(&self.model, columns)
            .map_err(|(rc, message)| format!("place the media columns ({rc}): {message}"))
    }

    /// GitHub #564: `item` encoded by a vision load's tower into its
    /// embedding pool, as the leaf encodes a request's image
    /// (`FlashNextLeaf::encode_media`): the columns [`FlashNextEngine::span`]
    /// puts over the item's placeholders.
    ///
    /// Test-only, as [`decode_standing`](Self::decode_standing) is: its
    /// caller, `tests/flash_next_vision_speculative_gpu.rs`, is an
    /// integration test outside the crate; a request's image is encoded by
    /// the leaf. No serving path calls it.
    #[doc(hidden)]
    pub fn encode_media(&self, item: &crate::vision::MediaItem) -> Result<MediaEmbedding<'_>, String> {
        let control = crate::vision::vision_item_control(item.grid);
        crate::step::encode_media(&self.model, item.grid, &item.patches, &control)
            .map_err(|(rc, message)| format!("encode the media item ({rc}): {message}"))
    }

    /// GitHub #557: `tokens` prefilled from position 0 on a fresh sequence as
    /// one span -- of a multimodal prompt with `multimodal`, a text one
    /// without -- its n-gram rows hashing `ngram_tokens` (the span's own ids
    /// when `None`: a test's reference may embed other ids than it hashes).
    /// Returns every position's BF16 logits, `[tokens][vocab]`, with the
    /// standing sequence and its context, for rounds after it.
    ///
    /// Test-only, as [`decode_standing`](Self::decode_standing) is: its
    /// callers, `tests/flash_next_vision_forward_gpu.rs` and
    /// `tests/flash_next_vision_speculative_gpu.rs`, are integration tests
    /// outside the crate. No serving path calls it.
    #[doc(hidden)]
    pub fn span(
        &self,
        tokens: &[u32],
        ngram_tokens: Option<&[u32]>,
        multimodal: Option<MultimodalPrefill<'_>>,
    ) -> Result<(crate::seq::Seq<'_>, NgramContext, Vec<u16>), String> {
        let hashed = ngram_tokens.unwrap_or(tokens);
        if hashed.len() != tokens.len() {
            return Err(format!("{} n-gram ids for {} tokens", hashed.len(), tokens.len()));
        }
        let mut seq = self.pool.alloc(self.options.max_context_tokens)?;
        let mut context = self.table.new_context();
        let mut rows = vec![0u8; tokens.len() * self.table.token_bytes()];
        self.table.stage(&mut context, hashed, &mut rows)?;
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let mut logits = vec![0u16; tokens.len() * self.vocab()];
        prefill_flash_next(
            &self.model,
            &self.pool,
            &mut seq,
            &ids,
            0,
            None,
            false,
            SamplingParams::greedy(),
            &[],
            Redirect::NONE,
            &rows,
            multimodal,
            Some(&mut logits),
            None,
        )?;
        Ok((seq, context, logits))
    }

    /// GitHub #837: [`Self::span`] of a text prompt, its n-gram rows gathered
    /// when its first chunk asks for them, at the n-gram layer
    /// (`step::prefill_flash_next_deferred`, the leaf's route), the fill
    /// acting as `deferred`'s round 0 first. Test-only, as
    /// [`Self::span`] is: `tests/ngram_gate_gpu.rs` holds it to the staged
    /// span. No serving path calls it.
    #[doc(hidden)]
    pub fn span_deferred(
        &self,
        tokens: &[u32],
        deferred: DeferredRows,
    ) -> Result<(crate::seq::Seq<'_>, NgramContext, Vec<u16>), String> {
        let mut seq = self.pool.alloc(self.options.max_context_tokens)?;
        let mut context = self.table.new_context();
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let mut logits = vec![0u16; tokens.len() * self.vocab()];
        let table = &self.table;
        let mut fill = |out: &mut [u8]| {
            deferred.before(0)?;
            table.stage(&mut context, tokens, out)
        };
        prefill_flash_next_deferred(
            &self.model,
            &self.pool,
            &mut seq,
            &ids,
            0,
            None,
            false,
            false,
            0,
            0,
            LaneDraw::free(SamplingParams::greedy()),
            &mut fill,
            None,
            Some(&mut logits),
            None,
        )?;
        Ok((seq, context, logits))
    }

    /// `tokens` prefilled from position 0 on a fresh sequence, returned so a
    /// test can read its K/V rows back (`Seq::capture_kv_rows_for_test`):
    /// the real-row fixture of spec flash-next/04 acceptance 7. One prefill
    /// call, so at most one chunk.
    #[cfg(feature = "kv-capture")]
    pub fn prefill_for_kv_capture(&mut self, tokens: &[u32]) -> Result<crate::seq::Seq<'_>, String> {
        if tokens.len() > self.options.prefill_chunk_tokens as usize {
            return Err(format!("{} tokens past the load's {}-token chunk", tokens.len(), self.options.prefill_chunk_tokens));
        }
        let mut seq = self.pool.alloc(self.options.max_context_tokens)?;
        let mut context = self.table.new_context();
        let mut rows = vec![0u8; tokens.len() * self.table.token_bytes()];
        self.table.stage(&mut context, tokens, &mut rows)?;
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        prefill_flash_next(&self.model, &self.pool, &mut seq, &ids, 0, None, false, SamplingParams::greedy(), &[], Redirect::NONE, &rows, None, None, None)?;
        Ok(seq)
    }

    /// `tokens` prefilled from position 0 on a fresh sequence with the
    /// residual-stack tap armed (spec flash-next/07 phase A): every
    /// position's final pre-mixer stack, and the engine's own greedy pick
    /// after it with that row's margin -- what the MTP head is fed and what a
    /// verify would accept, from one prefill.
    #[cfg(feature = "residual-tap")]
    pub fn tapped_span(&mut self, tokens: &[u32]) -> Result<TappedSpan, String> {
        let width = self.config.residual_width() as usize;
        let vocab = self.vocab();
        let mut argmax = Vec::with_capacity(tokens.len());
        let mut margin = Vec::with_capacity(tokens.len());
        let (result, stacks, written) = crate::residual_tap::with_residual_tap(0, tokens.len(), width, || {
            self.span_logits(tokens, &mut |_, rows| {
                for row in rows.chunks_exact(vocab) {
                    let (best, gap) = top_with_margin(row);
                    argmax.push(best);
                    margin.push(gap);
                }
                Ok(())
            })
        })?;
        result?;
        if written != tokens.len() || argmax.len() != tokens.len() {
            return Err(format!(
                "the tap wrote {written} rows and the span {} picks for {} tokens",
                argmax.len(),
                tokens.len()
            ));
        }
        Ok(TappedSpan { width, stacks, argmax, margin })
    }

    /// GitHub #813: `tokens` prefilled from position 0 on a fresh sequence
    /// with the attention-input tap armed on `layers`, Qwen4-35B-A3B only:
    /// every position's attention input of each layer -- its
    /// hyper-connection read's mixed row, before attention, what its DFlash2
    /// drafter reads -- and the engine's own greedy pick after it, from one
    /// prefill.
    #[cfg(feature = "residual-tap")]
    pub fn tapped_attention_inputs(&mut self, tokens: &[u32], layers: &[usize]) -> Result<TappedInputs, String> {
        if self.config.family != ModelFamily::Qwen4_35bA3b {
            return Err(format!("the attention-input tap is Qwen4-35B-A3B's alone, not {}'s", self.config.family.name()));
        }
        if let Some(layer) = layers.iter().find(|&&layer| layer >= self.config.num_layers) {
            return Err(format!("layer {layer} is not one of the model's {}", self.config.num_layers));
        }
        let hidden = self.config.hidden as usize;
        let vocab = self.vocab();
        let mut argmax = Vec::with_capacity(tokens.len());
        let (result, rows, written) = crate::residual_tap::with_attention_input_tap(0, tokens.len(), hidden, layers, || {
            self.span_logits(tokens, &mut |_, rows| {
                argmax.extend(rows.chunks_exact(vocab).map(|row| top_with_margin(row).0));
                Ok(())
            })
        })?;
        result?;
        if written != tokens.len() || argmax.len() != tokens.len() {
            return Err(format!("the tap wrote {written} positions and the span {} picks for {} tokens", argmax.len(), tokens.len()));
        }
        Ok(TappedInputs { width: layers.len() * hidden, rows, argmax })
    }

    /// GitHub #950: `tokens` prefilled from position 0 on a fresh sequence
    /// with the indexer tap armed on attention layer `attn_ordinal` (its place
    /// among the model's attention layers), Qwen4-35B-A3B only: every
    /// position's `index_qk_proj` output and the layer's norms and rope, the
    /// QSA indexer's own inputs from real text, for its kernel bench. The
    /// indexer's geometry is the one its kernels hold (4 query heads and one
    /// key of 128).
    #[cfg(feature = "residual-tap")]
    pub fn tapped_indexer_inputs(
        &mut self,
        tokens: &[u32],
        attn_ordinal: usize,
    ) -> Result<crate::residual_tap::IndexerInputs, String> {
        if self.config.family != ModelFamily::Qwen4_35bA3b {
            return Err(format!("the indexer tap is Qwen4-35B-A3B's alone, not {}'s", self.config.family.name()));
        }
        let attention = self.config.layer_kinds.iter().filter(|kind| matches!(kind, crate::compute::LayerKind::Gqa)).count();
        if attn_ordinal >= attention {
            return Err(format!("attention layer {attn_ordinal} is not one of the model's {attention}"));
        }
        const ROW_ELEMS: usize = (4 + 1) * 128;
        let prompt = vec![tokens.to_vec()];
        let (result, inputs) =
            crate::residual_tap::with_indexer_tap(0, tokens.len(), ROW_ELEMS, attn_ordinal, || self.prefilled(&prompt).map(|_| ()))?;
        result?;
        if inputs.rows_written != tokens.len() {
            return Err(format!("the indexer tap wrote {} rows for {} tokens", inputs.rows_written, tokens.len()));
        }
        Ok(inputs)
    }

    /// Greedy generation of `count` tokens after `prompt`, on lanes of one
    /// prompt each (all of them at once: one round of `prompts.len()` lanes
    /// per token).
    pub fn generate(&mut self, prompts: &[Vec<u32>], count: usize) -> Result<Vec<Vec<u32>>, String> {
        self.generate_timed(prompts, count).map(|(tokens, _)| tokens)
    }

    /// [`generate`](Self::generate), handing every round's logits to
    /// `on_round` (GitHub #329 item 5): one row a lane, as its draw read it.
    pub fn generate_with_logits(
        &mut self,
        prompts: &[Vec<u32>],
        count: usize,
        on_round: &mut dyn FnMut(RoundLogits<'_>),
    ) -> Result<Vec<Vec<u32>>, String> {
        self.generate_rounds(prompts, count, Some(on_round)).map(|(tokens, _)| tokens)
    }

    /// [`generate`](Self::generate), with each round's wall time: the host's
    /// n-gram staging of the round's tokens plus the round itself, as a
    /// serving loop pays it (spec flash-next/07 phase A's cost per row).
    pub fn generate_timed(
        &mut self,
        prompts: &[Vec<u32>],
        count: usize,
    ) -> Result<(Vec<Vec<u32>>, Vec<std::time::Duration>), String> {
        self.generate_rounds(prompts, count, None)
    }

    fn generate_rounds(
        &mut self,
        prompts: &[Vec<u32>],
        count: usize,
        on_round: Option<&mut dyn FnMut(RoundLogits<'_>)>,
    ) -> Result<(Vec<Vec<u32>>, Vec<std::time::Duration>), String> {
        let (seqs, contexts) = self.prefilled(prompts)?;
        self.rounds_on(seqs, contexts, count, on_round)
    }

    /// GitHub #820: [`generate`](Self::generate) through the deferred round
    /// the server's leaf runs (`step::decode_program_round_deferred`), each
    /// round's rows written when the round asks for them, as `rows` says:
    /// after the graph's launch on a load whose graphs hold the n-gram gate,
    /// so the graph waits for them on the card.
    ///
    /// Test-only: its caller, `tests/ngram_gate_gpu.rs`, is an integration
    /// test outside the crate. No serving path calls it.
    #[doc(hidden)]
    pub fn generate_deferred(
        &mut self,
        prompts: &[Vec<u32>],
        count: usize,
        rows: DeferredRows,
    ) -> Result<Vec<Vec<u32>>, String> {
        let (mut seqs, mut contexts) = self.prefilled(prompts)?;
        let mut out = vec![Vec::with_capacity(count); seqs.len()];
        for round in 0..count {
            let pending: Vec<[u32; 1]> = seqs
                .iter()
                .map(|seq| seq.pending_token().map(|t| [t as u32]).ok_or("a lane has no pending token"))
                .collect::<Result<_, _>>()?;
            let table = &self.table;
            let mut fill = |out: &mut [u8]| -> Result<(), String> {
                rows.before(round)?;
                let mut lanes: Vec<(&mut NgramContext, &[u32])> =
                    contexts.iter_mut().zip(pending.iter()).map(|(c, t)| (c, &t[..])).collect();
                table.begin_batch(&mut lanes)?.finish(out)
            };
            let mut handles: Vec<_> = seqs.iter_mut().collect();
            let draws: Vec<LaneDraw<'_>> = (0..handles.len()).map(|_| LaneDraw::free(SamplingParams::greedy())).collect();
            let drawn = decode_program_round_deferred(&self.model, &self.pool, &mut handles, &draws, &mut fill)?;
            for (lane, drawn) in drawn.into_iter().enumerate() {
                out[lane].push(drawn.token as u32);
            }
        }
        Ok(out)
    }

    /// Each prompt prefilled on a sequence of its own, with its n-gram
    /// context at its end.
    fn prefilled(&self, prompts: &[Vec<u32>]) -> Result<(Vec<crate::seq::Seq<'_>>, Vec<NgramContext>), String> {
        if prompts.is_empty() || prompts.len() > self.options.decode_lanes as usize {
            return Err(format!("{} prompts on {} lanes", prompts.len(), self.options.decode_lanes));
        }
        let mut seqs = Vec::with_capacity(prompts.len());
        let mut contexts = Vec::with_capacity(prompts.len());
        for prompt in prompts {
            let mut seq = self.pool.alloc(self.options.max_context_tokens)?;
            let mut context = self.table.new_context();
            let mut rows = vec![0u8; prompt.len() * self.table.token_bytes()];
            self.table.stage(&mut context, prompt, &mut rows)?;
            let ids: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
            prefill_flash_next(&self.model, &self.pool, &mut seq, &ids, 0, None, false, SamplingParams::greedy(), &[], Redirect::NONE, &rows, None, None, None)?;
            seqs.push(seq);
            contexts.push(context);
        }
        Ok((seqs, contexts))
    }

    /// GitHub #564: [`generate_with_logits`](Self::generate_with_logits) on
    /// sequences [`FlashNextEngine::span`] left standing (`contexts` theirs)
    /// -- a multimodal prompt's, which the generate paths cannot prefill --
    /// rather than on prompts it prefills itself: `count` one-token rounds,
    /// each lane's tokens returned.
    ///
    /// Test-only, as [`decode_standing`](Self::decode_standing) is: its
    /// caller, `tests/flash_next_vision_speculative_gpu.rs`, is an
    /// integration test outside the crate. No serving path calls it.
    #[doc(hidden)]
    pub fn generate_standing(
        &self,
        sequences: Vec<crate::seq::Seq<'_>>,
        contexts: Vec<NgramContext>,
        count: usize,
        on_round: Option<&mut dyn FnMut(RoundLogits<'_>)>,
    ) -> Result<Vec<Vec<u32>>, String> {
        self.check_standing(sequences.len(), contexts.len())?;
        self.rounds_on(sequences, contexts, count, on_round).map(|(tokens, _)| tokens)
    }

    /// Standing lanes a round can take: at least one, at most the load's
    /// lanes, a context each.
    fn check_standing(&self, sequences: usize, contexts: usize) -> Result<(), String> {
        if sequences == 0 || sequences > self.options.decode_lanes as usize || contexts != sequences {
            return Err(format!(
                "{sequences} standing sequences with {contexts} contexts on {} lanes",
                self.options.decode_lanes
            ));
        }
        Ok(())
    }

    /// `count` one-token rounds over standing sequences, all lanes at once.
    fn rounds_on(
        &self,
        mut seqs: Vec<crate::seq::Seq<'_>>,
        mut contexts: Vec<NgramContext>,
        count: usize,
        on_round: Option<&mut dyn FnMut(RoundLogits<'_>)>,
    ) -> Result<(Vec<Vec<u32>>, Vec<std::time::Duration>), String> {
        let mut out = vec![Vec::with_capacity(count); seqs.len()];
        let mut times = Vec::with_capacity(count);
        let mut rows = vec![0u8; seqs.len() * self.table.token_bytes()];
        let all: Vec<usize> = (0..seqs.len()).collect();
        let mut logits = LogitsSink::new(on_round, self.vocab());
        for _ in 0..count {
            let began = std::time::Instant::now();
            let pending: Vec<[u32; 1]> = seqs
                .iter()
                .map(|seq| seq.pending_token().map(|t| [t as u32]).ok_or("a lane has no pending token"))
                .collect::<Result<_, _>>()?;
            let mut lanes: Vec<(&mut crate::ngram::NgramContext, &[u32])> =
                contexts.iter_mut().zip(pending.iter()).map(|(c, t)| (c, &t[..])).collect();
            self.table.begin_batch(&mut lanes)?.finish(&mut rows)?;
            let mut handles: Vec<_> = seqs.iter_mut().collect();
            let greedy = vec![(SamplingParams::greedy(), &[][..]); handles.len()];
            let read = logits.round(all.len());
            let emitted = decode_flash_next(&self.model, &self.pool, &mut handles, &greedy, &rows, read)?;
            times.push(began.elapsed());
            for (lane, (token, _)) in emitted.into_iter().enumerate() {
                out[lane].push(token as u32);
            }
            logits.hand(&all, 1);
        }
        Ok((out, times))
    }

    /// Greedy generation of `count` tokens after each prompt with the
    /// load's speculation (spec flash-next/07), on lanes of one prompt each.
    /// Every round, `drafter(lane, emitted, window)` proposes the lane's
    /// drafts (at most `window`, the width's; empty: extent 0); with no
    /// drafter an MTP load verifies its head's own, made at the end of the
    /// lane's last round (a verify-only load then verifies none). A round of
    /// window 0, or whose lanes cannot all fit the positions it writes, runs
    /// as a one-token round.
    pub fn generate_speculative(
        &self,
        prompts: &[Vec<u32>],
        count: usize,
        drafter: Option<&mut dyn FnMut(usize, &[u32], u32) -> Vec<u32>>,
    ) -> Result<SpeculativeRun<'_>, String> {
        self.generate_speculative_with_logits(prompts, count, drafter, None)
    }

    /// [`generate_speculative`](Self::generate_speculative), handing every
    /// round's logits to `on_round` (GitHub #329 item 5): a one-token round's
    /// row a lane, a verify round's every column of every lane -- drafted or
    /// padding -- as the accept read them.
    pub fn generate_speculative_with_logits(
        &self,
        prompts: &[Vec<u32>],
        count: usize,
        drafter: Option<&mut dyn FnMut(usize, &[u32], u32) -> Vec<u32>>,
        on_round: Option<&mut dyn FnMut(RoundLogits<'_>)>,
    ) -> Result<SpeculativeRun<'_>, String> {
        self.generate_speculative_under(prompts, count, SamplingParams::greedy(), drafter, on_round)
    }

    /// GitHub #816 (#815's): [`generate_speculative`](Self::generate_speculative)
    /// whose lanes draw under `sampling` -- the prompt's last token and every
    /// round's -- rather than greedily.
    ///
    /// Test-only: `tests/flash_next_speculative_gpu.rs` holds a sampling lane
    /// on a DFlash2 load to the drafter's fixed draft with it. No serving path
    /// calls it.
    #[doc(hidden)]
    pub fn generate_speculative_sampling(
        &self,
        prompts: &[Vec<u32>],
        count: usize,
        sampling: SamplingParams,
        drafter: Option<&mut dyn FnMut(usize, &[u32], u32) -> Vec<u32>>,
    ) -> Result<SpeculativeRun<'_>, String> {
        self.generate_speculative_under(prompts, count, sampling, drafter, None)
    }

    /// GitHub #976: [`generate_speculative_sampling`](Self::generate_speculative_sampling)
    /// on the load's own drafts, every round's logits handed to `on_round`.
    ///
    /// Test-only: its caller, `tests/qwen4_sampled_draft_gpu.rs`, is an
    /// integration test outside the crate. No serving path calls it.
    #[doc(hidden)]
    pub fn generate_speculative_sampling_with_logits(
        &self,
        prompts: &[Vec<u32>],
        count: usize,
        sampling: SamplingParams,
        on_round: &mut dyn FnMut(RoundLogits<'_>),
    ) -> Result<SpeculativeRun<'_>, String> {
        self.generate_speculative_under(prompts, count, sampling, None, Some(on_round))
    }

    /// GitHub #834: [`generate_speculative`](Self::generate_speculative)
    /// whose every round runs at the window `shape` names for it, given each
    /// running lane's tokens so far (at most the width's; on a DFlash2 load
    /// any narrower one from 1 up): draft-free rounds of the shapes another
    /// run's rounds had, whose state a drafted run's is held to.
    ///
    /// Test-only: `tests/flash_next_speculative_gpu.rs` holds the draft
    /// length's rounds across lanes to them, and GitHub #882's
    /// `examples/qwen4_dflash2_round_costs.rs` times a round by its window
    /// with it. No serving path calls it.
    #[doc(hidden)]
    pub fn generate_speculative_shaped(
        &self,
        prompts: &[Vec<u32>],
        count: usize,
        drafter: Option<&mut dyn FnMut(usize, &[u32], u32) -> Vec<u32>>,
        shape: &mut dyn FnMut(&[usize]) -> u32,
    ) -> Result<SpeculativeRun<'_>, String> {
        self.generate_speculative_shaped_under(prompts, count, SamplingParams::greedy(), drafter, None, Some(shape))
    }

    /// The speculative run of `prompts`, each lane drawing under `sampling`.
    fn generate_speculative_under(
        &self,
        prompts: &[Vec<u32>],
        count: usize,
        sampling: SamplingParams,
        drafter: Option<&mut dyn FnMut(usize, &[u32], u32) -> Vec<u32>>,
        on_round: Option<&mut dyn FnMut(RoundLogits<'_>)>,
    ) -> Result<SpeculativeRun<'_>, String> {
        self.generate_speculative_shaped_under(prompts, count, sampling, drafter, on_round, None)
    }

    /// [`Self::generate_speculative_under`], every round at the window
    /// `shape` names for it when there is one.
    #[allow(clippy::too_many_arguments)]
    fn generate_speculative_shaped_under(
        &self,
        prompts: &[Vec<u32>],
        count: usize,
        sampling: SamplingParams,
        drafter: Option<&mut dyn FnMut(usize, &[u32], u32) -> Vec<u32>>,
        on_round: Option<&mut dyn FnMut(RoundLogits<'_>)>,
        shape: Option<&mut dyn FnMut(&[usize]) -> u32>,
    ) -> Result<SpeculativeRun<'_>, String> {
        self.options.speculation.ok_or("this engine was loaded without speculation")?;
        if prompts.is_empty() || prompts.len() > self.options.decode_lanes as usize {
            return Err(format!("{} prompts on {} lanes", prompts.len(), self.options.decode_lanes));
        }
        let mut seqs = Vec::with_capacity(prompts.len());
        let mut contexts = Vec::with_capacity(prompts.len());
        for prompt in prompts {
            let mut seq = self.pool.alloc(self.options.max_context_tokens)?;
            let mut context = self.table.new_context();
            let mut rows = vec![0u8; prompt.len() * self.table.token_bytes()];
            self.table.stage(&mut context, prompt, &mut rows)?;
            let ids: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
            prefill_flash_next(&self.model, &self.pool, &mut seq, &ids, 0, None, false, sampling, &[], Redirect::NONE, &rows, None, None, None)?;
            seqs.push(seq);
            contexts.push(context);
        }
        self.speculative_on(seqs, contexts, count, sampling, drafter, on_round, None, shape)
    }

    /// GitHub #820: [`generate_speculative`](Self::generate_speculative)
    /// with the load's own drafts, every round through the deferred round the
    /// server's leaf runs (`step::decode_flash_next_verify_deferred`, and
    /// `step::decode_program_round_deferred` for a one-token round), each
    /// round's rows written when the round asks for them, as `rows` says:
    /// after the pass's launch on a load whose verify graphs hold the n-gram
    /// gate, so the pass waits for them on the card.
    ///
    /// Test-only: its caller, `tests/ngram_gate_gpu.rs`, is an integration
    /// test outside the crate. No serving path calls it.
    #[doc(hidden)]
    pub fn generate_speculative_deferred(
        &self,
        prompts: &[Vec<u32>],
        count: usize,
        rows: DeferredRows,
    ) -> Result<SpeculativeRun<'_>, String> {
        self.options.speculation.ok_or("this engine was loaded without speculation")?;
        let (seqs, contexts) = self.prefilled(prompts)?;
        self.speculative_on(seqs, contexts, count, SamplingParams::greedy(), None, None, Some(rows), None)
    }

    /// GitHub #564: [`generate_speculative_with_logits`](Self::generate_speculative_with_logits)
    /// on sequences [`FlashNextEngine::span`] left standing (`contexts`
    /// theirs) -- a multimodal prompt's, which the generate paths cannot
    /// prefill -- rather than on prompts it prefills itself.
    ///
    /// Test-only, as [`decode_standing`](Self::decode_standing) is: its
    /// caller, `tests/flash_next_vision_speculative_gpu.rs`, is an
    /// integration test outside the crate. No serving path calls it.
    #[doc(hidden)]
    pub fn generate_speculative_standing<'p>(
        &'p self,
        sequences: Vec<crate::seq::Seq<'p>>,
        contexts: Vec<NgramContext>,
        count: usize,
        drafter: Option<&mut dyn FnMut(usize, &[u32], u32) -> Vec<u32>>,
        on_round: Option<&mut dyn FnMut(RoundLogits<'_>)>,
    ) -> Result<SpeculativeRun<'p>, String> {
        self.options.speculation.ok_or("this engine was loaded without speculation")?;
        self.check_standing(sequences.len(), contexts.len())?;
        self.speculative_on(sequences, contexts, count, SamplingParams::greedy(), drafter, on_round, None, None)
    }

    /// The speculative rounds over standing sequences until every lane has
    /// `count` tokens, each lane drawing under `sampling`; with `deferred`,
    /// every round through the deferred round
    /// ([`generate_speculative_deferred`](Self::generate_speculative_deferred));
    /// with `shape`, every round at the window it names
    /// ([`generate_speculative_shaped`](Self::generate_speculative_shaped)).
    #[allow(clippy::too_many_arguments)]
    fn speculative_on<'p>(
        &'p self,
        mut seqs: Vec<crate::seq::Seq<'p>>,
        mut contexts: Vec<NgramContext>,
        count: usize,
        sampling: SamplingParams,
        mut drafter: Option<&mut dyn FnMut(usize, &[u32], u32) -> Vec<u32>>,
        on_round: Option<&mut dyn FnMut(RoundLogits<'_>)>,
        deferred: Option<DeferredRows>,
        mut shape: Option<&mut dyn FnMut(&[usize]) -> u32>,
    ) -> Result<SpeculativeRun<'p>, String> {
        let speculation = self.options.speculation.ok_or("this engine was loaded without speculation")?;
        let lanes = seqs.len();
        let mut out = vec![Vec::with_capacity(count); lanes];
        let mut rounds = Vec::new();
        let mut proposals = Vec::new();
        let mut times = Vec::new();
        let mut windows = Vec::new();
        let context_tokens = self.table.new_context().recent().len();
        let mtp = speculation.backend() == SpeculativeBackend::Mtp;
        // GitHub #829: how many of its drafts a DFlash2 lane verifies.
        let draft_length = speculation.draft_length();
        // An MTP load's drafts for each lane's next round: none after a prefill or a one-token round.
        let mut head_drafts: Vec<Vec<u32>> = vec![Vec::new(); lanes];
        let mut head_chances: Vec<Vec<f32>> = vec![Vec::new(); lanes];
        let mut chances = Vec::new();
        let mut logits = LogitsSink::new(on_round, self.vocab());
        loop {
            let active: Vec<usize> = (0..lanes).filter(|&i| out[i].len() < count).collect();
            if active.is_empty() {
                break;
            }
            let began = std::time::Instant::now();
            let width = active.len() as u32;
            // GitHub #829: the width's window, the drafts its next round is handed; a round of the
            // load's own drafts runs at its lanes' longest draft length.
            let drafted = speculation.window(width);
            let longest = active.iter().map(|&i| head_drafts[i].len()).max().unwrap_or(0);
            let window = match shape.as_mut() {
                Some(shape) => shape(&active.iter().map(|&i| out[i].len()).collect::<Vec<_>>()).min(drafted),
                None if drafter.is_some() => drafted,
                None => draft_length.round_window(drafted, longest, width),
            };
            let anchors: Vec<u32> = active
                .iter()
                .map(|&i| seqs[i].pending_token().map(|t| t as u32).ok_or("a lane has no pending token"))
                .collect::<Result<_, _>>()?;
            // GitHub #833: an MTP round writes its columns and the head's chain toward the width's window.
            let written = if mtp { window + drafted } else { window + 1 };
            let fits = active
                .iter()
                .all(|&i| seqs[i].stats().position + u64::from(written) <= u64::from(self.options.max_context_tokens));
            let mut round = Vec::with_capacity(active.len());
            if window == 0 || !fits {
                let mut lane_contexts: Vec<NgramContext> = active.iter().map(|&i| contexts[i].clone()).collect();
                let mut handles: Vec<_> =
                    seqs.iter_mut().enumerate().filter(|(i, _)| active.contains(i)).map(|(_, s)| s).collect();
                let emitted = match deferred {
                    None => {
                        let mut rows = vec![0u8; active.len() * self.table.token_bytes()];
                        {
                            let mut batch: Vec<(&mut NgramContext, &[u32])> = lane_contexts
                                .iter_mut()
                                .zip(&anchors)
                                .map(|(c, t)| (c, std::slice::from_ref(t)))
                                .collect();
                            self.table.begin_batch(&mut batch)?.finish(&mut rows)?;
                        }
                        let lanes = vec![(sampling, &[][..]); handles.len()];
                        let read = logits.round(active.len());
                        decode_flash_next(&self.model, &self.pool, &mut handles, &lanes, &rows, read)?
                    }
                    Some(deferred) => {
                        let index = rounds.len();
                        let table = &self.table;
                        let mut fill = |out: &mut [u8]| -> Result<(), String> {
                            deferred.before(index)?;
                            let mut batch: Vec<(&mut NgramContext, &[u32])> = lane_contexts
                                .iter_mut()
                                .zip(&anchors)
                                .map(|(c, t)| (c, std::slice::from_ref(t)))
                                .collect();
                            table.begin_batch(&mut batch)?.finish(out)
                        };
                        let draws: Vec<LaneDraw<'_>> =
                            (0..handles.len()).map(|_| LaneDraw::free(sampling)).collect();
                        decode_program_round_deferred(&self.model, &self.pool, &mut handles, &draws, &mut fill)?
                            .into_iter()
                            .map(|drawn| (drawn.token, drawn.probability))
                            .collect()
                    }
                };
                logits.hand(&active, 1);
                for ((&lane, (token, _)), context) in active.iter().zip(emitted).zip(lane_contexts) {
                    out[lane].push(token as u32);
                    contexts[lane] = context;
                    head_drafts[lane].clear();
                    head_chances[lane].clear();
                    round.push(LaneRound { extent: 0, committed: 1 });
                }
            } else {
                let columns = window as usize + 1;
                let drafts: Vec<Vec<i32>> = active
                    .iter()
                    .map(|&i| {
                        let head = std::mem::take(&mut head_drafts[i]);
                        head_chances[i].clear();
                        let mut proposed = match drafter.as_mut() {
                            Some(drafter) => drafter(i, &out[i], window),
                            None => head,
                        };
                        proposed.truncate(window as usize);
                        proposed.into_iter().map(|t| t as i32).collect()
                    })
                    .collect();
                // Each lane's columns hashed as if committed in order: the
                // anchor, its drafts, then the anchor again up to the window.
                let column_tokens: Vec<Vec<u32>> = (0..active.len())
                    .map(|a| {
                        let mut tokens = vec![anchors[a]];
                        tokens.extend(drafts[a].iter().map(|&t| t as u32));
                        tokens.resize(columns, anchors[a]);
                        tokens
                    })
                    .collect();
                let mut scratch: Vec<NgramContext> = active.iter().map(|&i| contexts[i].clone()).collect();
                let lanes: Vec<VerifyLane<'_>> = active
                    .iter()
                    .zip(&drafts)
                    .map(|(&i, d)| VerifyLane {
                        sampling,
                        remaining_tokens: (count - out[i].len()) as u32,
                        stop_ids: &[],
                        drafts: d,
                        reasoning_close: -1,
                    })
                    .collect();
                let mut handles: Vec<_> =
                    seqs.iter_mut().enumerate().filter(|(i, _)| active.contains(i)).map(|(_, s)| s).collect();
                let runs = match deferred {
                    None => {
                        let mut rows = vec![0u8; active.len() * columns * self.table.token_bytes()];
                        {
                            let mut batch: Vec<(&mut NgramContext, &[u32])> =
                                scratch.iter_mut().zip(&column_tokens).map(|(c, t)| (c, &t[..])).collect();
                            self.table.begin_batch(&mut batch)?.finish(&mut rows)?;
                        }
                        let read = logits.round(active.len() * columns);
                        decode_flash_next_verify(&self.model, &self.pool, &mut handles, &lanes, window, drafted, &rows, read)?
                    }
                    Some(deferred) => {
                        let index = rounds.len();
                        let table = &self.table;
                        let mut fill = |out: &mut [u8]| -> Result<(), String> {
                            deferred.before(index)?;
                            let mut batch: Vec<(&mut NgramContext, &[u32])> =
                                scratch.iter_mut().zip(&column_tokens).map(|(c, t)| (c, &t[..])).collect();
                            table.begin_batch(&mut batch)?.finish(out)
                        };
                        decode_flash_next_verify_deferred(&self.model, &self.pool, &mut handles, &lanes, window, drafted, &mut fill)?
                    }
                };
                logits.hand(&active, columns);
                // GitHub #829, #834: the drafts that pay, of each lane's block, allotted
                // across the round's lanes.
                let keeps = draft_length.allot(
                    &runs
                        .iter()
                        .zip(&lanes)
                        .map(|(run, lane)| Proposed {
                            drafts: run.next_drafts.len(),
                            chances: &run.next_chances,
                            drawn: lane.sampling.temperature > 0.0,
                        })
                        .collect::<Vec<_>>(),
                );
                for ((&lane, run), keep) in active.iter().zip(runs).zip(keeps) {
                    let committed: Vec<u32> = run.tokens.iter().map(|&t| t as u32).collect();
                    // The context after the run: its last tokens.
                    let mut history = contexts[lane].recent().to_vec();
                    history.extend_from_slice(&committed);
                    contexts[lane] =
                        NgramContext::from_recent(self.table.hasher(), &history[history.len() - context_tokens..])?;
                    round.push(LaneRound { extent: run.extent, committed: committed.len() as u32 });
                    out[lane].extend_from_slice(&committed);
                    head_drafts[lane] = run.next_drafts[..keep].iter().map(|&t| t as u32).collect();
                    head_chances[lane] = run.next_chances.get(..keep).map_or_else(Vec::new, <[f32]>::to_vec);
                }
            }
            times.push(began.elapsed());
            windows.push(if window == 0 || !fits { 0 } else { window });
            rounds.push(round);
            proposals.push(active.iter().map(|&i| head_drafts[i].clone()).collect());
            chances.push(active.iter().map(|&i| head_chances[i].clone()).collect());
        }
        Ok(SpeculativeRun {
            tokens: out,
            rounds,
            head_drafts: proposals,
            head_chances: chances,
            windows,
            times,
            sequences: seqs,
            contexts,
        })
    }

    /// The logits after one more token on a sequence `generate_speculative`
    /// left standing: its pending token prefilled at its frontier, through
    /// every state section the next step reads (spec flash-next/07's probe
    /// of "the state a later step reads"). Moves the sequence one token on.
    pub fn probe_logits(&self, seq: &mut crate::seq::Seq<'_>, context: &mut NgramContext) -> Result<Vec<f32>, String> {
        let pending = seq.pending_token().ok_or("the sequence has no pending token")?;
        let mut rows = vec![0u8; self.table.token_bytes()];
        self.table.stage(context, &[pending as u32], &mut rows)?;
        let mut logits = vec![0f32; self.vocab()];
        let position = seq.stats().position;
        prefill_flash_next(
            &self.model,
            &self.pool,
            seq,
            &[pending],
            position,
            None,
            false,
            SamplingParams::greedy(),
            &[],
            Redirect::NONE,
            &rows,
            None,
            None,
            Some(&mut logits),
        )?;
        Ok(logits)
    }

    /// One plain round over sequences [`generate_speculative`](Self::generate_speculative)
    /// (or [`FlashNextEngine::span`]) left standing (`contexts` theirs), each
    /// lane drawn under its own sampling and permitted set, its logits copied
    /// to `out_logits` if `Some` ([`decode_flash_next`]): a round no generate
    /// path runs, for a test of what the leaf refuses (GitHub #329 item 5) or
    /// of the round after an image (GitHub #557). Moves each sequence and its
    /// context one token on, or neither when the round is refused.
    ///
    /// Test-only: public because its callers,
    /// `a_permitted_set_refuses_the_logits_copy` in
    /// `tests/flash_next_speculative_gpu.rs` and
    /// `the_axes_and_the_rope_delta_reach_the_forward` in
    /// `tests/flash_next_vision_forward_gpu.rs`, are integration tests outside
    /// the crate, and it reads the engine's private model, pool and n-gram
    /// table. No serving path calls it.
    #[doc(hidden)]
    pub fn decode_standing(
        &self,
        sequences: &mut [crate::seq::Seq<'_>],
        contexts: &mut [NgramContext],
        lanes: &[(SamplingParams, &[i32])],
        out_logits: Option<&mut [u16]>,
    ) -> Result<Vec<(i32, f32)>, String> {
        let pending: Vec<u32> = sequences
            .iter()
            .map(|seq| seq.pending_token().map(|t| t as u32).ok_or("a lane has no pending token"))
            .collect::<Result<_, _>>()?;
        let mut rows = vec![0u8; sequences.len() * self.table.token_bytes()];
        let mut staged = contexts.to_vec();
        {
            let mut batch: Vec<(&mut NgramContext, &[u32])> =
                staged.iter_mut().zip(&pending).map(|(c, t)| (c, std::slice::from_ref(t))).collect();
            self.table.begin_batch(&mut batch)?.finish(&mut rows)?;
        }
        let mut handles: Vec<_> = sequences.iter_mut().collect();
        let drawn = decode_flash_next(&self.model, &self.pool, &mut handles, lanes, &rows, out_logits)?;
        contexts.clone_from_slice(&staged);
        Ok(drawn)
    }
}

/// A run's `on_round` callback and the buffer its rounds copy their logits
/// into: a round asks for the buffer only when someone listens.
struct LogitsSink<'r> {
    on_round: Option<&'r mut dyn FnMut(RoundLogits<'_>)>,
    vocab: usize,
    rows: Vec<u16>,
}

impl<'r> LogitsSink<'r> {
    fn new(on_round: Option<&'r mut dyn FnMut(RoundLogits<'_>)>, vocab: usize) -> Self {
        Self { on_round, vocab, rows: Vec::new() }
    }

    /// The buffer a round of `rows` rows copies its logits into, or None.
    fn round(&mut self, rows: usize) -> Option<&mut [u16]> {
        self.on_round.as_ref()?;
        self.rows.resize(rows * self.vocab, 0);
        Some(&mut self.rows[..])
    }

    /// Hands the round just copied -- `lanes` (prompt indices), `columns` a
    /// lane -- to the callback.
    fn hand(&mut self, lanes: &[usize], columns: usize) {
        if let Some(on_round) = self.on_round.as_mut() {
            on_round(RoundLogits { lanes, columns, rows: &self.rows });
        }
    }
}

/// One lane's share of a speculative round ([`FlashNextEngine::generate_speculative`]):
/// the drafts it verified (its extent; 0 in a one-token round) and the tokens
/// it committed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaneRound {
    pub extent: u32,
    pub committed: u32,
}

/// One round's logits, as a run hands them to its `on_round`
/// ([`FlashNextEngine::generate_with_logits`],
/// [`FlashNextEngine::generate_speculative_with_logits`]): the prompt indices
/// of the lanes that ran it, in order, its columns a lane (1 in a one-token
/// round, the window + 1 in a verify round) and its BF16 rows,
/// `[lanes][columns][vocab]`. Every row the round's head produced, copied
/// while the round still samples -- not a **readout**, which reads named
/// tokens and draws nothing (GLOSSARY.md).
pub struct RoundLogits<'a> {
    pub lanes: &'a [usize],
    pub columns: usize,
    pub rows: &'a [u16],
}

/// What [`FlashNextEngine::generate_speculative`] produced: each lane's
/// tokens, every round's lanes (the lanes still generating, in prompt order)
/// and wall time, and the lanes' sequences, standing after their last
/// committed token with their next one pending.
pub struct SpeculativeRun<'p> {
    pub tokens: Vec<Vec<u32>>,
    pub rounds: Vec<Vec<LaneRound>>,
    /// Every round's lanes' drafts the MTP head made for their next round,
    /// whether or not a drafter overrides them (empty after a one-token round
    /// and on a verify-only load). GitHub #829: a DFlash2 load's, those its
    /// draft length keeps of the drafter's block.
    pub head_drafts: Vec<Vec<Vec<u32>>>,
    /// GitHub #829: the chance the DFlash2 drafter stated for each of
    /// `head_drafts`' drafts (empty on any other load).
    pub head_chances: Vec<Vec<Vec<f32>>>,
    /// GitHub #834: each round's window, the columns past its anchor every
    /// lane of it carried (0 for a one-token round).
    pub windows: Vec<u32>,
    pub times: Vec<std::time::Duration>,
    pub sequences: Vec<crate::seq::Seq<'p>>,
    pub contexts: Vec<NgramContext>,
}

/// What [`FlashNextEngine::tapped_span`] captured: `stacks` is BF16 bits
/// `[tokens][width]`, stream-major (`width` = streams x hidden); `argmax[p]`
/// is the greedy pick after position p and `margin[p]` its lead over the
/// runner-up, in logits.
#[cfg(feature = "residual-tap")]
pub struct TappedSpan {
    pub width: usize,
    pub stacks: Vec<u16>,
    pub argmax: Vec<u32>,
    pub margin: Vec<f32>,
}

/// What [`FlashNextEngine::tapped_attention_inputs`] captured: `rows` is BF16
/// bits `[tokens][width]`, a position's layers concatenated (`width` = layers
/// x hidden); `argmax[p]` is the greedy pick after position p.
#[cfg(feature = "residual-tap")]
pub struct TappedInputs {
    pub width: usize,
    pub rows: Vec<u16>,
    pub argmax: Vec<u32>,
}

/// One BF16 row's argmax (the lowest id among equals) and its lead over the
/// runner-up.
#[cfg_attr(not(feature = "residual-tap"), allow(dead_code))]
fn top_with_margin(row: &[u16]) -> (u32, f32) {
    let (mut best, mut first, mut second) = (0u32, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (id, &bits) in row.iter().enumerate() {
        let v = f32::from_bits(u32::from(bits) << 16);
        if v > first {
            second = first;
            first = v;
            best = id as u32;
        } else if v > second {
            second = v;
        }
    }
    (best, first - second)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The library names no machine's directory: the variable's, else one
    /// that holds no artifact and says the variable is unset.
    #[test]
    fn qwen4_dir_is_the_variables_alone() {
        assert_eq!(qwen4_dir_from(Some("models/m".into())), PathBuf::from("models/m"));
        let unset = qwen4_dir_from(None);
        assert_eq!(unset, PathBuf::from("<IGNIS_QWEN4_DIR unset>"));
        assert!(!artifact_in(&unset).exists(), "{}", artifact_in(&unset).display());
    }

    /// GitHub #847: the tests' switch takes trellis (or nothing) and nvfp4,
    /// and refuses anything else by its value.
    #[test]
    fn the_tests_expert_switch_is_trellis_or_nvfp4() {
        assert_eq!(qwen4_test_experts_from(None), Ok(false));
        assert_eq!(qwen4_test_experts_from(Some("trellis")), Ok(false));
        assert_eq!(qwen4_test_experts_from(Some("nvfp4")), Ok(true));
        assert!(qwen4_test_experts_from(Some("NVFP4")).unwrap_err().contains("`NVFP4`"));
    }

    /// GitHub #847: a test's NVFP4 load takes a cache of every expert, the
    /// 18,124,636,160 bytes of 10,240 records of each projection, where it
    /// named fewer; a larger one, or a trellis load, keeps its own.
    #[test]
    fn a_tests_nvfp4_load_holds_every_expert() {
        let at = |nvfp4, bytes| qwen4_test_options_for(nvfp4, EngineOptions { expert_cache_bytes: bytes, ..EngineOptions::default() });
        assert_eq!(at(true, 12 << 30).expert_cache_bytes, 18_124_636_160);
        assert_eq!(at(true, 20 << 30).expert_cache_bytes, 20 << 30);
        assert_eq!(at(false, 12 << 30).expert_cache_bytes, 12 << 30);
    }

    fn bf16(v: f32) -> u16 {
        (v.to_bits() >> 16) as u16
    }

    /// The pick is the first of equal maxima, and the margin is the lead over
    /// the runner-up (zero on a tie).
    #[test]
    fn the_span_pick_is_the_first_maximum_with_its_lead() {
        let row: Vec<u16> = [1.0, 3.0, -2.0, 2.5].iter().map(|&v| bf16(v)).collect();
        assert_eq!(top_with_margin(&row), (1, 0.5));
        let tie: Vec<u16> = [3.0, 1.0, 3.0].iter().map(|&v| bf16(v)).collect();
        assert_eq!(top_with_margin(&tie), (0, 0.0));
    }

    /// GitHub #806: the GPU tests and examples take a model directory, which
    /// may be Qwen4-35B-A3B's -- GitHub #847: one that holds its NVFP4 file
    /// alone too, and the trellis container where it holds both.
    #[test]
    fn a_model_directory_s_artifact_is_the_one_it_holds() {
        let dir = std::env::temp_dir().join(format!("ignis-artifact-in-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create the directory");
        assert_eq!(artifact_in(&dir), dir.join("qwen3_8_flash_next_trellis_a25-v2.ninfer"), "Flash-Next's, there or not");
        let nvfp4 = dir.join("qwen4_35b_a3b_nvfp4.ignis");
        std::fs::write(&nvfp4, []).expect("write");
        assert_eq!(artifact_in(&dir), nvfp4);
        let qwen4 = dir.join("qwen4_35b_a3b_trellis_3p0-v2.ninfer");
        std::fs::write(&qwen4, []).expect("write");
        assert_eq!(artifact_in(&dir), qwen4);
        std::fs::remove_dir_all(&dir).expect("remove the directory");
    }

    /// ADR 0045: the pool is the plan's pages, shared by the lanes, whenever
    /// the load planned them; every lane's whole context and a page per
    /// retained slot only for an engine that never plans.
    #[test]
    fn the_pool_takes_the_plan_s_pages_when_the_load_planned_them() {
        let options = EngineOptions {
            max_context_tokens: 262_144,
            decode_lanes: 3,
            retained_host_slots: 8,
            ..EngineOptions::default()
        };
        assert_eq!(options.pool_budget().kv_page_group_count, 3 * 4_096 + 8);
        let planned = EngineOptions { kv_pool_pages: Some(8_192), ..options.clone() };
        let budget = planned.pool_budget();
        assert_eq!(budget.kv_page_group_count, 8_192);
        assert_eq!((budget.max_context_tokens, budget.slot_count, budget.retained_host_slot_count), (262_144, 3, 8));
        assert_eq!(planned.pool_budget_of(100).kv_page_group_count, 100);
    }

    /// The engine prefills with no hand-back, so it refuses lending before
    /// it opens anything: only the server's leaf lends.
    #[test]
    fn the_engine_refuses_lending_before_it_opens_anything() {
        let dir = Path::new("no-such-flash-next-artifact-dir");
        let lend = Some(ExpertLend { after_rounds: 0, extent_bytes: 64 << 20 });
        let refused = FlashNextEngine::load(dir, EngineOptions { lend, ..EngineOptions::default() }).err().expect("refused");
        assert!(refused.contains("lends nothing"), "{refused}");
        // Without lending the same call gets as far as opening the artifact.
        let missing = FlashNextEngine::load(dir, EngineOptions::default()).err().expect("no artifact there");
        assert!(missing.starts_with("open "), "{missing}");
    }

    /// 128 experts over `layers` layers, every projection K = 2 (gate/up 200
    /// bytes, down 100), every expert selected; and a split of `slots` slots
    /// in each of their two classes.
    fn two_class_catalog(layers: u16, slots: u32) -> (ExpertCatalog, ExpertTraffic, ExpertCachePlan) {
        use crate::residency::{ClassPool, KBits};
        let slot_bytes = [200, 250, 300, 400, 100, 125, 150, 200];
        let catalog = ExpertCatalog::new(layers, 128 / layers, vec![(KBits::K2, KBits::K2); 128], slot_bytes).expect("catalog");
        let traffic = ExpertTraffic::new(&catalog, (0..128).map(|i| 1 + i % 7).collect()).expect("traffic");
        let mut pools = [ClassPool::default(); KClass::COUNT];
        let n = u64::from(slots);
        (pools[0], pools[4]) = (ClassPool { slots, bytes: n * 200 }, ClassPool { slots, bytes: n * 100 });
        let cache = ExpertCachePlan {
            cache_bytes: n * 300,
            pools,
            staging_ring_bytes: 0,
            table_bytes: 0,
            expected_hit_rate: 0.0,
            below_floor: false,
            classes: Default::default(),
        };
        (catalog, traffic, cache)
    }

    /// GitHub #329 item 12: a load pins the plan's hottest experts at its
    /// budget, each class keeping its decode minimum for the LRU, and none at
    /// 0 or on a device-only load (a cache that holds every expert).
    #[test]
    fn a_load_pins_its_hottest_experts_only_when_asked_and_only_beside_a_host_pool() {
        let (catalog, traffic, cache) = two_class_catalog(2, 40);
        let options = EngineOptions { decode_lanes: 1, expert_cache_bytes: cache.cache_bytes, ..EngineOptions::default() };
        let pin = |options: &EngineOptions| pinned_experts(options, &catalog, &traffic, &cache);
        assert!(pin(&options).expect("0").is_empty(), "0 pins none");
        let asked = EngineOptions { expert_split: ExpertSplit::Fixed(1_000), ..options.clone() };
        let pinned = pin(&asked).expect("1,000 bytes fit");
        assert_eq!(pinned, crate::residency::pin_hot_experts(&catalog, &traffic, cache.capacity(), class_minimum_slots(1, crate::moe::MoeGeometry::FLASH_NEXT.top_k), 1_000));
        assert_eq!((pinned.experts(), pinned.bytes), (4, 1_200), "whole experts until the budget is reached");
        // Each class keeps 26 LRU slots of 40: at most 14 experts pinned, 4,200 bytes.
        let most = EngineOptions { expert_split: ExpertSplit::Fixed(4_200), ..options.clone() };
        assert_eq!(pin(&most).expect("the most it can pin").per_class, [14, 0, 0, 0, 14, 0, 0, 0]);
        let device_only = EngineOptions { expert_cache_bytes: catalog.total_bytes(), ..asked };
        assert!(pin(&device_only).expect("ignored").is_empty(), "nothing in RAM to save");
    }

    /// GitHub #329 item 12, review 2026-10-18: the pin leaves each class the
    /// LRU slots of the widest decode step the load can run -- under MTP a
    /// verify round's `lanes * (k + 1)` rows, more than the lanes -- and a
    /// pin that cannot leave them is refused at plan time, naming what can.
    #[test]
    fn a_pin_leaves_every_class_the_widest_decode_step_or_is_refused() {
        let (catalog, traffic, cache) = two_class_catalog(2, 100);
        let mtp = FlashNextSpeculation::new(SpeculativeBackend::Mtp, 2, 0).expect("mtp");
        let plain = EngineOptions { decode_lanes: 1, expert_cache_bytes: cache.cache_bytes, ..EngineOptions::default() };
        let speculative = EngineOptions { speculation: Some(mtp), ..plain.clone() };
        assert_eq!((plain.decode_rows(), speculative.decode_rows()), (1, 3), "one lane verifies 2 drafts: 3 rows");
        let pin = |options: &EngineOptions, bytes| {
            pinned_experts(&EngineOptions { expert_split: ExpertSplit::Fixed(bytes), ..options.clone() }, &catalog, &traffic, &cache)
        };
        // 24 experts (7,200 bytes) leave each class 76 LRU slots: one lane's
        // step needs 26, a 3-row verify round 78.
        let starving = pin(&plain, 7_000).expect("one lane keeps 26");
        assert_eq!(starving.lru_capacity(cache.capacity())[0], 76);
        let err = pin(&speculative, 7_000).expect_err("a verify round would find too few slots");
        assert_eq!(err, PinRefused { asked: 7_000, most: 6_600, keep: 78, rows: 3, lanes: 1 });
        let named = err.naming("vram.pinned_expert_bytes (profile p in c.yaml)");
        for part in ["`vram.pinned_expert_bytes (profile p in c.yaml)` asks for 7000", "at most 6600", "78 LRU slots", "3 rows: a verify round"] {
            assert!(named.contains(part), "{part}: {named}");
        }
        let kept = pin(&speculative, 6_600).expect("22 experts leave 78");
        assert!(kept.lru_capacity(cache.capacity()).iter().zip(cache.capacity()).all(|(&lru, pool)| pool == 0 || lru >= 78));
        // A class too small for one verify round's step pins nothing.
        let (catalog, traffic, cache) = two_class_catalog(2, 40);
        let options = EngineOptions { expert_split: ExpertSplit::Fixed(1), ..speculative };
        let err = pinned_experts(&options, &catalog, &traffic, &cache).expect_err("40 slots, 78 kept");
        assert_eq!(err.most, 0, "{err}");
    }

    /// 256 experts over eight layers (so that the plan's staging ring, two
    /// of them, offloads): the first four layers' hot (100 selections each)
    /// at K = 2, 300 bytes an expert, the last four layers' cold (1 each) at
    /// K = 3, 450 bytes -- four classes of 128 projections, the cold ones
    /// (gate/up and down K3) those a split by traffic gives least.
    fn hot_and_cold_catalog() -> (ExpertCatalog, ExpertTraffic) {
        use crate::residency::KBits;
        let ks = (0..256).map(|i| if i < 128 { (KBits::K2, KBits::K2) } else { (KBits::K3, KBits::K3) }).collect();
        let catalog = ExpertCatalog::new(8, 32, ks, [200, 250, 300, 400, 100, 125, 150, 200]).expect("catalog");
        let traffic = ExpertTraffic::new(&catalog, (0..256).map(|i| if i < 128 { 100 } else { 1 }).collect()).expect("traffic");
        (catalog, traffic)
    }

    /// GitHub #329 item 12, second review 2026-10-18: the split gives every
    /// class the slots of the widest decode step first -- under MTP a verify
    /// round's `lanes * (k + 1)` rows, not the lanes -- the minimum the pin
    /// keeps too, so no class is split below what one round selects and
    /// looks ahead, pinned or not.
    /// Without speculation the widest step is the lanes', so a load with MTP
    /// off (the rtx5090 profile's) splits as before.
    #[test]
    fn the_split_gives_every_class_the_widest_decode_step() {
        let (catalog, traffic) = hot_and_cold_catalog();
        let mtp = FlashNextSpeculation::new(SpeculativeBackend::Mtp, 2, 0).expect("mtp");
        let plain = EngineOptions { decode_lanes: 1, prefill_chunk_tokens: 64, expert_cache_bytes: 60_000, ..EngineOptions::default() };
        let speculative = EngineOptions { speculation: Some(mtp), ..plain.clone() };
        assert_eq!((plain.class_minimum_slots(), speculative.class_minimum_slots()), (26, 78));
        assert_eq!(EngineOptions::default().class_minimum_slots(), class_minimum_slots(DEFAULT_DECODE_LANES, crate::moe::MoeGeometry::FLASH_NEXT.top_k), "MTP off: the lanes");
        // GitHub #329 item 5: a row budget past 8 widens the step -- 8 lanes
        // x 4 columns at 32 rows -- and the minimum with it.
        let wide = FlashNextSpeculation::new(SpeculativeBackend::Mtp, 3, 32).expect("a 32-row budget");
        let wide = EngineOptions { decode_lanes: 8, speculation: Some(wide), ..plain.clone() };
        assert_eq!((wide.decode_rows(), wide.class_minimum_slots()), (32, class_minimum_slots(32, crate::moe::MoeGeometry::FLASH_NEXT.top_k)));
        let split = |options: &EngineOptions| residency_pools(options, &catalog, &traffic).expect("split").cache.capacity();
        // One lane's step: 26 slots a class first, and the cold classes get
        // little more.
        let lanes = split(&plain);
        assert!(lanes[2] < 78 && lanes[6] < 78, "{lanes:?}");
        // A 3-row verify round's: 78 a class first.
        let rows = split(&speculative);
        assert!(rows.iter().all(|&slots| slots == 0 || slots >= 78), "{rows:?}");
        // The plan's split takes the same minimum from the same options.
        let tables = residency_table_bytes(8, 32, 64, u64::from(LOOKAHEAD_WIDTH));
        let vram = offloaded_vram(&catalog, tables, 60_000);
        for (options, split) in [(&plain, lanes), (&speculative, rows)] {
            let request = plan_cache_request(&vram, tables, 0, true, options, &catalog, &traffic);
            assert_eq!(plan_expert_cache(&request).expect("plan's split").capacity(), split);
        }
    }

    /// An offloaded VRAM plan at one lane of `catalog`'s experts: the pool's
    /// one page of one byte (a lane's whole 64-token context), the staging
    /// ring, `tables`, and `cache_bytes` left to the cache.
    fn offloaded_vram(catalog: &ExpertCatalog, tables: u64, cache_bytes: u64) -> crate::VramPlan {
        use crate::vram::{ExpertResidency, Residency, VramLines, VramMode, VramRequest};
        let ring = crate::residency::prefill_staging_ring_bytes(catalog);
        let budget = 1 + ring + tables + cache_bytes;
        let vram = crate::plan_vram(&VramRequest {
            mode: VramMode::Explicit { budget_bytes: budget, allow_oversubscription: false },
            free_at_start_bytes: budget,
            lines: VramLines::default(),
            kv_page_bytes: 1,
            max_context_tokens: 64,
            retained_slots: 0,
            holder_pages: 0,
            kv_pool: None,
            residency: Residency::Experts(ExpertResidency {
                expert_pool_bytes: catalog.total_bytes(),
                staging_ring_bytes: ring,
                table_bytes: tables,
                decode_lanes: 1,
            }),
            embedding_pool_named: false,
            kv_arena_bytes: &|pages: u32| u64::from(pages),
            can_page: true,
        })
        .expect("plan");
        assert_eq!(vram.expert_cache_bytes, cache_bytes, "offloaded");
        vram
    }

    /// GitHub #329 item 12, review 2026-10-18: the server's plan and the load
    /// split one cache alike. The plan checks the floor on what the VRAM
    /// plan left the cache ([`plan_cache_request`]); the load splits the
    /// options' `expert_cache_bytes`, and the plan charges the host pool and
    /// names the pinned set from the same [`residency_pools`] the load
    /// builds from -- so the pinned set the plan logs is the one the load
    /// pins.
    #[test]
    fn the_plan_and_the_load_split_the_cache_alike_and_pin_the_same_experts() {
        // Four layers, so that the staging ring (two of them) is less than
        // every expert and the plan offloads.
        let (catalog, traffic, _) = two_class_catalog(4, 0);
        let options = EngineOptions { decode_lanes: 1, prefill_chunk_tokens: 64, ..EngineOptions::default() };
        let tables = residency_table_bytes(4, 32, 64, u64::from(LOOKAHEAD_WIDTH));
        for cache_bytes in [9_000u64, 12_000, 15_000] {
            let vram = offloaded_vram(&catalog, tables, cache_bytes);
            let planned =
                plan_expert_cache(&plan_cache_request(&vram, tables, 0, true, &options, &catalog, &traffic)).expect("plan's split");
            let options = EngineOptions { expert_cache_bytes: vram.expert_cache_bytes, expert_split: ExpertSplit::Fixed(600), ..options.clone() };
            let pools = residency_pools(&options, &catalog, &traffic).expect("load's split");
            assert_eq!(pools.cache.capacity(), planned.capacity(), "{cache_bytes}: one split");
            assert_eq!(pools.pinned, pinned_experts(&options, &catalog, &traffic, &planned).expect("pin"), "{cache_bytes}");
            assert_eq!(pools.lru_capacity(), pools.pinned.lru_capacity(planned.capacity()));
            assert!(!pools.pinned.is_empty(), "{cache_bytes}: something pinned to compare");
            // GitHub #858: the load's ring is two layers outside the set it pins.
            assert_eq!(
                pools.cache.staging_ring_bytes,
                crate::residency::staging_ring_bytes_outside(&catalog, &pools.pinned),
                "{cache_bytes}: the ring outside the pinned set"
            );
        }
        // A plan that kept the placed ring of two whole layers, for an image
        // item the smaller ring would not hold: the load reserves that ring,
        // lends it and hands it to the leaf, its split unmoved. An LRU at its
        // minimum fixes experts in every layer here, so the load's own ring
        // is the smaller one.
        let vram = offloaded_vram(&catalog, tables, 15_000);
        let own = EngineOptions { expert_cache_bytes: vram.expert_cache_bytes, expert_split: ExpertSplit::Lru(0), ..options.clone() };
        let kept = EngineOptions { planned_staging_ring_bytes: vram.staging_ring_bytes, ..own.clone() };
        let own_pools = residency_pools(&own, &catalog, &traffic).expect("load's split");
        let kept_pools = residency_pools(&kept, &catalog, &traffic).expect("load's split at the kept ring");
        assert!(own_pools.cache.staging_ring_bytes < vram.staging_ring_bytes, "{} {}", own_pools.cache.staging_ring_bytes, vram.staging_ring_bytes);
        assert_eq!(kept_pools.cache.staging_ring_bytes, vram.staging_ring_bytes, "the plan's ring");
        assert_eq!((kept_pools.cache.capacity(), &kept_pools.pinned), (own_pools.cache.capacity(), &own_pools.pinned));
        let desc = residency_desc(&kept, &catalog, &kept_pools.cache, &kept_pools.pinned, 0, kept_pools.lend, None);
        assert_eq!(2 * desc.staging_half_bytes, vram.staging_ring_bytes, "the leaf's ring");
    }

    /// Flash-Next's expert geometry: 48 layers of 512 experts at its eight
    /// record sizes. Gate/up K = 4 on 24 experts alone, fewer than any load's
    /// class minimum; the rest drawn mostly at K = 2 to 3, as the converter
    /// spends its bits. Calibration traffic falls off by rank in each layer,
    /// an eighth of the experts never selected.
    fn flash_next_like_catalog() -> (ExpertCatalog, ExpertTraffic) {
        use crate::residency::KBits;
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut draw = |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        let (layers, experts) = (48u16, 512u16);
        let mut map = Vec::new();
        for layer in 0..layers {
            for expert in 0..experts {
                let gate_up = match draw(10) {
                    _ if expert == 7 && layer < 24 => KBits::K4,
                    0..=3 => KBits::K2,
                    4..=6 => KBits::K2_5,
                    _ => KBits::K3,
                };
                let down = KBits::ALL[[0, 0, 0, 0, 1, 1, 2, 2, 2, 3][draw(10) as usize]];
                map.push((gate_up, down));
            }
        }
        let record_bytes = [827_392, 1_032_192, 1_236_992, 1_646_592, 417_792, 520_192, 622_592, 827_392];
        let catalog = ExpertCatalog::new(layers, experts, map, record_bytes).expect("catalog");
        let counts = (0..u64::from(layers) * u64::from(experts))
            .map(|i| {
                let rank = (i % 512 * 37 + i / 512 * 11) % 512;
                if rank >= 448 { 0 } else { 100_000 / (rank + 1) }
            })
            .collect();
        let traffic = ExpertTraffic::new(&catalog, counts).expect("traffic");
        (catalog, traffic)
    }

    /// Rebalancing is on by default in the server, so a load whose
    /// descriptor the leaf refused would not start. Every load the plan lets
    /// through, at the shipped profiles' Flash-Next shapes (`rtx5090`: three
    /// lanes, an 8,192-token chunk, 2 GiB pinned; `rtx-24gb` and `rtx-16gb`:
    /// three lanes at 4,096 and 2,048; `rtxpro6000`: eight lanes verifying MTP
    /// drafts), with or without a fixed part (its pinned hot set's bytes or
    /// its LRU's, GitHub #857), at caches from a 16 GB
    /// card's (or any card's with vision on) to every expert, and at the
    /// smallest, the default and the largest extent the config takes: its
    /// descriptor passes the leaf's own checks
    /// (`ignis_residency_plan_bytes`, `create`'s first), and no class starts
    /// with more LRU slots than projections outside the pinned hot set, since
    /// the split gives no class more slots than projections and the pins come
    /// out of the split. The leaf refused that until 2026-11-11, but no load
    /// could reach it.
    #[test]
    fn every_load_s_residency_descriptor_passes_the_leaf_s_checks() {
        let (catalog, traffic) = flash_next_like_catalog();
        let counts = catalog.class_counts();
        let total = catalog.total_bytes();
        let mtp = FlashNextSpeculation::new(SpeculativeBackend::Mtp, 3, 0).expect("mtp");
        // The chunk bounds the descriptor's steps and never moves the split:
        // one split per decode shape, its profiles' chunks on the descriptor.
        let shapes = [("rtx5090, rtx-24gb, rtx-16gb", 3, None, &[8192, 4096, 2048][..]), ("rtxpro6000", 8, Some(mtp), &[8192][..])];
        let caches = [3_000_000_000, 11_000_000_000, 18_443_439_440, 30_000_000_000, total - (1 << 30), total - (4 << 20), total];
        // The config's extent floor (32 MiB), its default (64 MiB) and its ceiling (256 MiB).
        let rebalances = [32u64 << 20, 64 << 20, 256 << 20]
            .map(|extent_bytes| ExpertRebalance { period_rounds: 16, extent_bytes, ratio_permille: 3000, min_gain_permille: 100 });
        let (mut rebalancing, mut pinned_loads, mut device_only_loads, mut full_classes, mut lending) = (0, 0, 0, 0, 0);
        for (name, decode_lanes, speculation, chunks) in shapes {
            let splits = [ExpertSplit::Fixed(0), ExpertSplit::Fixed(2 << 30), ExpertSplit::Lru(1 << 30), ExpertSplit::Lru(8 << 30)];
            for expert_split in splits {
                for expert_cache_bytes in caches {
                    let options = EngineOptions {
                        decode_lanes,
                        speculation,
                        prefill_chunk_tokens: chunks[0],
                        max_context_tokens: 589_824,
                        expert_cache_bytes,
                        expert_split,
                        lend: Some(ExpertLend { after_rounds: 0, extent_bytes: 64 << 20 }),
                        ..EngineOptions::default()
                    };
                    // A refused split or pin stops the start at the plan, by name.
                    let Ok(pools) = residency_pools(&options, &catalog, &traffic) else { continue };
                    let host_pool = if device_only(&options, &catalog) { 0 } else { total - pools.pinned.bytes };
                    for &prefill_chunk_tokens in chunks {
                        for (r, lend) in rebalances.into_iter().flat_map(|r| [(r, None), (r, pools.lend)]) {
                            let options = EngineOptions {
                                prefill_chunk_tokens,
                                rebalance: Some(r),
                                lend: lend.map(|_| ExpertLend { after_rounds: 0, extent_bytes: r.extent_bytes }),
                                ..options.clone()
                            };
                            let at = format!(
                                "{name} at {prefill_chunk_tokens}, {expert_split}, a {expert_cache_bytes}-byte cache, {r:?}, lend {lend:?}"
                            );
                            let desc = residency_desc(&options, &catalog, &pools.cache, &pools.pinned, host_pool, lend, None);
                            let plan =
                                crate::residency::device::plan_bytes(&desc).unwrap_or_else(|e| panic!("{at}: the leaf refuses it: {e}"));
                            // The tables the plan subtracted hold the lent extents too: no new VRAM,
                            // at every extent the config takes (its 256 MiB ceiling keeps rebalancing's
                            // relocation lists within the bound, lending or not).
                            let bound = residency_table_bytes(48, 512, u64::from(residency_max_tokens(&options)), u64::from(LOOKAHEAD_WIDTH));
                            assert!(plan.tables <= bound, "{at}: tables {} past the plan's {bound}", plan.tables);
                            if host_pool == 0 {
                                assert_eq!(desc.rebalance, RebalanceDesc::OFF, "{at}: a device-only load does not rebalance");
                                assert_eq!((desc.lend, lend), (LendDesc::OFF, None), "{at}: a device-only load lends nothing");
                                device_only_loads += 1;
                                continue;
                            }
                            if let Some(l) = lend {
                                assert_eq!(desc.lend.slots, l.slots, "{at}");
                                let ring = pools.cache.staging_ring_bytes;
                                assert!(l.bytes(&catalog) <= ring, "{at}: the lent slots fit the ring");
                                // Short of the ring by a few slots' rounding, unless the cache and the ring hold every expert.
                                if expert_cache_bytes + ring < total {
                                    assert!(l.bytes(&catalog) + 64 * catalog.slot_bytes(KClass::ALL[3]) > ring, "{at}: the ring is lent near whole");
                                }
                                lending += 1;
                            } else {
                                assert_eq!(desc.lend, LendDesc::OFF, "{at}");
                            }
                            let max_slots = desc.rebalance.max_slots;
                            for c in 0..KClass::COUNT {
                                assert_eq!(u64::from(max_slots[c]), counts[c] - u64::from(pools.pinned.per_class[c]), "{at}: class {c}");
                                assert!(desc.capacity[c] <= max_slots[c], "{at}: class {c} starts with {} slots for {}", desc.capacity[c], max_slots[c]);
                                full_classes += usize::from(desc.capacity[c] == max_slots[c]);
                            }
                            rebalancing += 1;
                            pinned_loads += usize::from(!pools.pinned.is_empty());
                        }
                    }
                }
            }
        }
        assert!(rebalancing > 0 && pinned_loads > 0 && device_only_loads > 0, "{rebalancing} {pinned_loads} {device_only_loads}");
        assert!(full_classes > 0, "no class held every projection it can: the edge went untested");
        assert!(lending > 0, "no load lent its ring");
    }

    /// GitHub #934 (ADR 0113): the loan is what the buffers at the solo width
    /// add over those at the chunk, each at the block's 256 bytes; a width
    /// that adds nothing lends nothing.
    #[test]
    fn a_solo_loan_is_what_the_solo_width_adds_in_whole_256_bytes() {
        assert_eq!(
            SoloLoan::of(2048, 300_000_100, 1_210_000_000),
            Some(SoloLoan { narrow_tokens: 2048, narrow_bytes: 300_000_256, lent_bytes: 909_999_872 })
        );
        assert_eq!(SoloLoan::of(2048, 512, 512), None);
        assert_eq!(SoloLoan::of(2048, 512, 300), None);
    }

    /// GitHub #934 (ADR 0113): on a load that lends, the solo read's loan
    /// comes out of the LRU of the expert cache's own pools -- split as a
    /// load's whose cache is that much smaller -- and is lent to it on its
    /// own, as the slots the cache with the loan would add, the ring as those
    /// a cache that much larger again would: so writing, which always has the
    /// loan, has the fixed part and the LRU of a load that lends no loan, and
    /// the ring's slots on top once lent. The descriptor names the block and
    /// the loan's slots, which the leaf takes. A loan on a load that lends no
    /// ring is refused by name: its plan sized the workspace on the loan.
    ///
    /// GitHub #1016: at the drafter's default shape since #983, 7 draft
    /// tokens on 32 rows, the cache less the loan cannot hold the fixed part
    /// beside every class's widest decode step. The fixed part is still the
    /// one without the loan, expert for expert, and the own pools the smaller
    /// cache's split: a class holds fewer LRU slots than that step while the
    /// loan is out, which no decode step sees, and writing, which has the loan
    /// lent, holds them all.
    #[test]
    fn the_solo_read_s_loan_comes_out_of_the_own_pools_and_is_lent_on_its_own() {
        let (catalog, traffic) = flash_next_like_catalog();
        let lent_bytes = 909_999_872;
        let loan = SoloLoan { narrow_tokens: 2048, narrow_bytes: 300_000_256, lent_bytes };
        let lend = Some(ExpertLend { after_rounds: 0, extent_bytes: 64 << 20 });
        let mtp = FlashNextSpeculation::new(SpeculativeBackend::Mtp, 2, 0).expect("mtp");
        let wide = FlashNextSpeculation::new(SpeculativeBackend::Mtp, 7, 32).expect("mtp at 32 rows");
        let shapes = [
            (3, None, ExpertSplit::Lru(4 << 30)),
            (3, None, ExpertSplit::Fixed(0)),
            (8, Some(mtp), ExpertSplit::Lru(4 << 30)),
            (8, Some(wide), ExpertSplit::Lru(4 << 30)),
        ];
        let mut below_minimum = 0;
        for (decode_lanes, speculation, expert_split) in shapes {
            let base = EngineOptions {
                prefill_chunk_tokens: 8192,
                max_context_tokens: 262_144,
                decode_lanes,
                speculation,
                expert_cache_bytes: 7_770_000_000,
                expert_split,
                lend,
                ..EngineOptions::default()
            };
            let at = format!("{} rows, {expert_split}", base.decode_rows());
            let with = EngineOptions { solo_loan: Some(loan), ..base.clone() };
            let pools = residency_pools(&with, &catalog, &traffic).expect("pools with the loan");
            let without = residency_pools(&base, &catalog, &traffic).expect("pools without the loan");
            let smaller = EngineOptions { expert_cache_bytes: base.expert_cache_bytes - lent_bytes, ..base.clone() };
            let smaller = residency_pools(&smaller, &catalog, &traffic).expect("pools of the smaller cache");
            assert!(!pools.pinned.is_empty() || expert_split == ExpertSplit::Fixed(0), "{at}: a fixed part to keep");
            // The fixed part of the cache that lends no loan: the same experts.
            assert_eq!(
                (pools.pinned.bytes, pools.pinned.per_class),
                (without.pinned.bytes, without.pinned.per_class),
                "{at}: the fixed part on the loan is the one without it"
            );
            assert_eq!(pools.pinned, without.pinned, "{at}: the same experts");
            // The own pools: the smaller cache's split, in the cache less the loan, each class
            // holding its fixed experts; the read's LRU is what is left, below a class's widest
            // decode step where the pins and that step do not both fit.
            let (keep, fixed, own) = (base.class_minimum_slots(), without.pinned.per_class, pools.cache.capacity());
            assert_eq!(own, smaller.cache.capacity(), "{at}: the own pools are the smaller cache's");
            assert!(pools.cache.pooled_bytes() <= base.expert_cache_bytes - lent_bytes, "{at}: the own pools hold the cache less the loan");
            for c in 0..KClass::COUNT {
                assert!(own[c] >= fixed[c], "{at}: class {c} holds {} slots for its {} fixed experts", own[c], fixed[c]);
            }
            let read = pools.lru_capacity();
            if (0..KClass::COUNT).any(|c| read[c] < keep.min(without.lru_capacity()[c])) {
                below_minimum += 1;
                eprintln!("{at}: the solo read's LRU slots {read:?}, {keep} each for a decode step");
            }
            let ring = pools.cache.staging_ring_bytes;
            assert_eq!(ring, without.cache.staging_ring_bytes, "{at}: the ring of the cache without the loan");
            let (ring_lend, solo_lend) = (pools.lend.expect("the ring's lent slots"), pools.solo_lend.expect("the loan's lent slots"));
            let near_whole = 64 * catalog.slot_bytes(KClass::ALL[3]);
            for (what, lent, bytes) in [("ring", ring_lend.bytes(&catalog), ring), ("loan", solo_lend.bytes(&catalog), lent_bytes)] {
                assert!(lent <= bytes && lent + near_whole > bytes, "{at}: the {what}'s {bytes} bytes lent as {lent}");
            }
            // Writing has the loan lent at every round, and the ring once lent: each class holds the
            // LRU slots of the cache that lends no loan, and its ring's, but for the trimming that
            // fits the lent slots to their bytes.
            let writing = |p: &ResidencyPools, ring: bool| -> [u64; KClass::COUNT] {
                let lent = |l: Option<Lend>, c: usize| l.map_or(0, |l| l.slots[c]);
                std::array::from_fn(|c| u64::from(p.lru_capacity()[c] + lent(p.solo_lend, c) + if ring { lent(p.lend, c) } else { 0 }))
            };
            for ring in [false, true] {
                let (now, then) = (writing(&pools, ring), writing(&without, ring));
                for c in 0..KClass::COUNT {
                    assert!(now[c].abs_diff(then[c]) <= 64, "{at}, ring lent {ring}: class {c} writes with {} LRU slots, not {}", now[c], then[c]);
                    // Never below its widest decode step, or all the class has outside the pins.
                    let minimum = u64::from(keep.min(without.lru_capacity()[c]));
                    assert!(now[c] >= minimum, "{at}, ring lent {ring}: class {c} writes with {} LRU slots, below {minimum}", now[c]);
                }
            }
            assert_eq!(without.solo_lend, None, "{at}: no loan, no loan's slots");
            assert_eq!(with.load_shape().solo_narrow_tokens, 2048, "{at}");
            let host_pool = catalog.total_bytes() - pools.pinned.bytes;
            let desc = residency_desc(&with, &catalog, &pools.cache, &pools.pinned, host_pool, pools.lend, pools.solo_lend);
            assert_eq!((desc.solo_narrow_bytes, desc.solo_lent_bytes), (loan.narrow_bytes, lent_bytes), "{at}");
            assert_eq!((desc.lend.slots, desc.solo_lent_slots), (ring_lend.slots, solo_lend.slots), "{at}: two groups");
            let plan = crate::residency::device::plan_bytes(&desc).unwrap_or_else(|e| panic!("{at}: the leaf refuses it: {e}"));
            assert_eq!(plan.staging, (loan.narrow_bytes + lent_bytes + ring).div_ceil(256) * 256, "{at}: the block before the ring");
            // A loan on a load that lends no ring: refused by name, not dropped.
            let unlent = EngineOptions { lend: None, ..with.clone() };
            assert_eq!(residency_pools(&unlent, &catalog, &traffic), Err(PoolsRefused::SoloLoanUnlent), "{at}");
        }
        assert!(below_minimum > 0, "no shape's read held a class below its decode step: the edge went untested");
    }

    /// GitHub #1016 (ADR 0113): where a class of the smaller cache's split
    /// cannot hold its fixed experts and its widest decode step's selection
    /// beside them, it holds them, the slots taken from the classes with the
    /// most LRU bytes above theirs: the fixed part is still the one without
    /// the loan, the own pools still in the cache less the loan, and writing,
    /// the loan lent, holds every class's widest decode step. A loan the LRU
    /// cannot give beside each class's selection is refused by name, never
    /// paid for with the fixed part.
    #[test]
    fn a_class_short_of_its_fixed_experts_on_the_loan_takes_slots_from_the_others() {
        let (catalog, traffic) = flash_next_like_catalog();
        let lend = Some(ExpertLend { after_rounds: 0, extent_bytes: 64 << 20 });
        let wide = FlashNextSpeculation::new(SpeculativeBackend::Mtp, 7, 32).expect("mtp at 32 rows");
        let (cache_bytes, lent_bytes) = (7_770_000_000, 2_200_000_000);
        let base = EngineOptions {
            prefill_chunk_tokens: 8192,
            max_context_tokens: 262_144,
            decode_lanes: 8,
            speculation: Some(wide),
            expert_cache_bytes: cache_bytes,
            expert_split: ExpertSplit::Lru(4 << 30),
            lend,
            ..EngineOptions::default()
        };
        let loan = SoloLoan { narrow_tokens: 2048, narrow_bytes: 300_000_256, lent_bytes };
        let with = EngineOptions { solo_loan: Some(loan), ..base.clone() };
        let pools = residency_pools(&with, &catalog, &traffic).expect("pools with the loan");
        let without = residency_pools(&base, &catalog, &traffic).expect("pools without the loan");
        let smaller = EngineOptions { expert_cache_bytes: cache_bytes - lent_bytes, ..base.clone() };
        let split = residency_pools(&smaller, &catalog, &traffic).expect("pools of the smaller cache").cache.capacity();
        assert_eq!(pools.pinned, without.pinned, "the fixed part on the loan is the one without it");
        let (fixed, own, slot) = (without.pinned.per_class, pools.cache.capacity(), |c: usize| catalog.slot_bytes_at(c));
        let (keep, selection) = (base.class_minimum_slots(), base.class_selection_slots());
        assert_eq!(selection, 32 * 10, "a verify round's rows, each selecting its experts");
        assert!(
            (0..KClass::COUNT).any(|c| fixed[c] > 0 && split[c] < fixed[c] + selection),
            "the edge: no class of the smaller split short of its fixed experts and its selection"
        );
        for c in 0..KClass::COUNT {
            let least = (catalog.class_counts()[c] - u64::from(fixed[c])).min(u64::from(selection));
            assert!(u64::from(own[c] - fixed[c]) >= least, "class {c} keeps its selection, or all it has outside its fixed experts");
        }
        // The own pools: the cache less the loan, as full as the smaller split, but for the slot
        // the last class to give may give past what the short ones take.
        let (pooled, split_bytes) = (pools.cache.pooled_bytes(), (0..KClass::COUNT).map(|c| u64::from(split[c]) * slot(c)).sum::<u64>());
        let largest = (0..KClass::COUNT).map(slot).max().unwrap();
        assert!(pooled <= cache_bytes - lent_bytes && pooled + largest > split_bytes, "own pools of {pooled} bytes, the split's {split_bytes}");
        assert_eq!(pools.cache.staging_ring_bytes, without.cache.staging_ring_bytes, "the ring of the cache without the loan");
        // Writing: the loan's slots give each class back its pool of the whole cache, in the loan's bytes.
        let solo_lend = pools.solo_lend.expect("the loan's lent slots");
        assert!(solo_lend.bytes(&catalog) <= lent_bytes, "the loan's slots in its bytes");
        for c in 0..KClass::COUNT {
            let writing = pools.lru_capacity()[c] + solo_lend.slots[c];
            assert!(writing.abs_diff(without.lru_capacity()[c]) <= 64, "class {c} writes with {writing} LRU slots, not {}", without.lru_capacity()[c]);
            assert!(writing >= keep.min(without.lru_capacity()[c]), "class {c} writes with {writing} LRU slots, below {keep}");
        }
        let host_pool = catalog.total_bytes() - pools.pinned.bytes;
        let desc = residency_desc(&with, &catalog, &pools.cache, &pools.pinned, host_pool, pools.lend, pools.solo_lend);
        crate::residency::device::plan_bytes(&desc).unwrap_or_else(|e| panic!("the leaf refuses it: {e}"));

        // An LRU of 1 GiB at three lanes: the loan and every class's selection do not fit in it.
        let small = EngineOptions { decode_lanes: 3, speculation: None, expert_split: ExpertSplit::Lru(1 << 30), ..base.clone() };
        let loan = SoloLoan { lent_bytes: 909_999_872, ..loan };
        let fixed_bytes = residency_pools(&small, &catalog, &traffic).expect("pools without the loan").pinned.bytes;
        assert_eq!(
            residency_pools(&EngineOptions { solo_loan: Some(loan), ..small }, &catalog, &traffic),
            Err(PoolsRefused::SoloLoanOverFixedPart { lent_bytes: loan.lent_bytes, fixed_bytes }),
            "refused by name"
        );
    }

    /// GitHub #934 (ADR 0113, #923): the floor check reads the cache writing
    /// has. The plan checks the floor on the whole expert cache it left
    /// ([`plan_cache_request`]); on a load with the solo read's loan writing
    /// has the class pools' own slots and the loan's lent slots, lent at load
    /// and at every round after (the ring's hand-back leaves them), which hold
    /// that cache per class and in bytes but for the trimming that fits the
    /// loan's slots to its bytes.
    #[test]
    fn the_floor_check_reads_the_cache_writing_has_on_the_solo_read_s_loan() {
        let (catalog, traffic) = flash_next_like_catalog();
        let tables = residency_table_bytes(48, 512, 8192, u64::from(LOOKAHEAD_WIDTH));
        let vram = offloaded_vram(&catalog, tables, 7_770_000_000);
        let loan = SoloLoan { narrow_tokens: 2048, narrow_bytes: 300_000_256, lent_bytes: 909_999_872 };
        let options = EngineOptions {
            prefill_chunk_tokens: 8192,
            max_context_tokens: 262_144,
            decode_lanes: 3,
            expert_cache_bytes: vram.expert_cache_bytes,
            expert_split: ExpertSplit::Lru(4 << 30),
            lend: Some(ExpertLend { after_rounds: 4, extent_bytes: 64 << 20 }),
            solo_loan: Some(loan),
            ..EngineOptions::default()
        };
        let floor = vram.expert_cache_bytes + 1;
        let checked = plan_expert_cache(&plan_cache_request(&vram, tables, floor, true, &options, &catalog, &traffic)).expect("the plan's split");
        assert!(checked.below_floor, "the check reads the whole cache, {} bytes", vram.expert_cache_bytes);
        let pools = residency_pools(&options, &catalog, &traffic).expect("the load's pools");
        let loan_slots = pools.solo_lend.expect("the loan's lent slots").slots;
        let writing: [u32; KClass::COUNT] = std::array::from_fn(|c| pools.cache.capacity()[c] + loan_slots[c]);
        let bytes = |slots: &[u32; KClass::COUNT]| -> u64 { (0..KClass::COUNT).map(|c| u64::from(slots[c]) * catalog.slot_bytes_at(c)).sum() };
        for c in 0..KClass::COUNT {
            assert!(writing[c].abs_diff(checked.capacity()[c]) <= 64, "class {c}: writing has {} slots, the check {}", writing[c], checked.capacity()[c]);
        }
        let (has, read) = (bytes(&writing), bytes(&checked.capacity()));
        assert!(has.abs_diff(read) < 64 * catalog.slot_bytes(KClass::ALL[3]), "writing has {has} bytes, the check read {read}");
    }

    /// The sidecar's `expert_traffic`, layer after layer, as the residency's
    /// split reads it; none without a sidecar or the section.
    #[test]
    fn the_sidecar_traffic_is_read_layer_major() {
        let dir = std::env::temp_dir().join(format!("ignis-sidecar-traffic-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let artifact = dir.join("model.ninfer");
        assert_eq!(sidecar_traffic(&artifact), None, "no sidecar");
        let sidecar = ignis_artifact::packer::sidecar_path(&artifact);
        std::fs::write(
            &sidecar,
            r#"{"expert_traffic": {"layers": [{"layer": 0, "counts": [1, 2]}, {"layer": 1, "counts": [3, 4]}]}}"#,
        )
        .unwrap();
        assert_eq!(sidecar_traffic(&artifact), Some(vec![1, 2, 3, 4]));
        std::fs::write(&sidecar, r#"{"schema": "flash-next-converter-v1"}"#).unwrap();
        assert_eq!(sidecar_traffic(&artifact), None, "a sidecar without the section");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
