//! Server construction over the safe step-ABI compute adapter.
//!
//! [`scheduler`] is the leaf-agnostic construction point: a loader hands it
//! a model handle and EOS token without leaking either into HTTP or
//! scheduler code. [`cuda_scheduler`] (GitHub #61 / P1-25, feature `cuda`)
//! is the production path built on it: materialize an artifact's weights
//! on the device and wrap the loaded model behind
//! [`ignis_runtime::CudaLeaf`] — the binary falls back to CPU `MockCompute`
//! (`main.rs`) only without this feature or without an artifact.
//!
//! A 27B load plans before it allocates, and adapts ([`crate::adaptation`],
//! ADR 0063): `qwen27b_load` gives the ladder the closure that plans the
//! leaf's lines again at each attempt's context, lanes, head and solo width.
//! The [`EngineShape`] carries which values may adapt and the ladder's two
//! fields, both set by the resolution alone ([`EngineShape::from`]): a shape
//! built by hand adapts nothing and names its rope table, so a gate the card
//! cannot hold is refused, never served at a context it did not ask for. The
//! values the load kept are the load's everywhere after the plan
//! ([`EngineShape::at`]): the leaf's, the scheduler's, KV disk's identity,
//! an `auto` rope table resolved again for the context kept (ADR 0057);
//! `GET /v1/config` keeps the values configured.

use std::sync::Arc;

use ignis_core::{ConcreteScheduler, SchedulerConfig, TokenId};
use ignis_runtime::{Model, RuntimeCompute, StepLeaf};

/// Build the server's concrete scheduler over a loaded step-ABI model.
pub fn scheduler<L: StepLeaf>(
    config: SchedulerConfig,
    model: Arc<Model<L>>,
    eos: TokenId,
) -> ConcreteScheduler {
    ConcreteScheduler::with_config(config, Arc::new(RuntimeCompute::new(model, eos)))
}

/// The engine shape the operator configured (`--model-prefill-chunk`,
/// `--model-max-context` — GitHub #87, resolved and validated by [`crate::config`]
/// before any loader work starts). Carried as one value so the flags
/// travel together from `main` to the leaf.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngineShape {
    /// The prefill chunk width, in tokens (a nonzero multiple of 128): the
    /// one while a lane is decode-ready.
    pub prefill_chunk: u32,
    /// The solo width (`--model-prefill-chunk-solo`, GitHub #489): the
    /// prefill chunk while no lane is decode-ready, as configured until a
    /// 27B load resolves it ([`EngineShape::at`]), or a Qwen4-35B-A3B one
    /// (GitHub #935); [`EngineShape::solo_width`] is the width it stands for.
    pub prefill_chunk_solo: crate::config::SoloWidth,
    /// The longest a span of a Qwen4-35B-A3B read under the `auto` solo width
    /// is planned to take, in milliseconds (`--model-prefill-solo-wait-ms`,
    /// GitHub #946, [`EngineShape::solo_read`]).
    pub prefill_solo_wait_ms: u32,
    /// The decode share, in percent (`--model-decode-share`, GitHub #306); `None`
    /// takes the family's ([`EngineShape::for_family`]), and the 27B's is 0.
    pub decode_share_percent: Option<u32>,
    /// The overtake share, in percent (`--model-overtake-share`, GitHub
    /// #769); 0 is none.
    pub overtake_share_percent: u32,
    /// How many overtakes may pass a waiting request before it goes first
    /// (`--model-overtake-max-passes`, GitHub #769).
    pub overtake_max_passes: u32,
    /// The maximum per-sequence context, in tokens.
    pub max_context: u32,
    /// The generation cap of a request that sends none
    /// (`--model-default-max-tokens`, ADR 0045); 0 = none. A scheduler setting, not
    /// a load option: it never reaches the leaf or a blob's identity.
    pub default_max_tokens: u32,
    /// The KV storage format the load runs on (`--model-kv-format`, GitHub #122).
    pub kv_format: ignis_core::KvFormat,
    /// The KV pool the operator named (`--vram-kv-pool-bytes`), in bytes or
    /// tokens. `None` takes the KV pool policy's size (ADR 0045): the rest of
    /// the VRAM budget on a resident load, 524,288 tokens on an offloaded one.
    pub kv_pool: Option<ignis_core::KvPoolSize>,
    /// How the load's VRAM budget is chosen (GitHub #210, ADR 0030).
    pub vram: ignis_core::VramMode,
    /// `--vram-allow-expert-cache-below-floor` (ADR 0045): an expert model's load
    /// whose expert cache falls below its floor starts with a warning; on by
    /// default (GitHub #923), off it refuses that start.
    pub allow_expert_cache_below_floor: bool,
    /// `--vram-expert-cache-floor-bytes` (GitHub #857): the floor the operator
    /// named; `None` takes the family's ([`EngineShape::expert_cache_floor_for`]).
    pub expert_cache_floor_bytes: Option<u64>,
    /// How an offloaded expert model's expert cache splits into its fixed
    /// part, the pinned hot set held with no copy in the expert pool (GitHub
    /// #329 item 12), and its LRU (GitHub #857): `--vram-pinned-expert-bytes`
    /// or `--vram-expert-lru-bytes`.
    pub expert_split: ignis_core::residency::ExpertSplit,
    /// `--vram-expert-rebalance` and its settings: a Flash-Next load's class
    /// pools follow the decode traffic; `None` keeps the split made at load.
    pub expert_rebalance: Option<ignis_core::residency::ExpertRebalance>,
    /// `--vram-expert-lend` and its settings: a Flash-Next load lends its
    /// staging ring to the expert cache between prefills. `None` lends
    /// nothing; ignored by the 27B.
    pub expert_lend: Option<ignis_core::residency::ExpertLend>,
    /// The KV-RAM host tier's budget, in bytes (`--reuse-kv-host-pool-bytes`,
    /// P4-07 GitHub #125): pinned host memory for evicted (suspended)
    /// request snapshots, independent of the GPU-resident pool above.
    pub host_pool_bytes: u64,
    /// What a text model's host plan must leave of the physical memory
    /// available at load (`--model-host-margin-bytes`): Flash-Next's, and the
    /// 27B's (ADR 0062).
    pub host_margin_bytes: u64,
    /// Cross-request state reuse (`--reuse-prompt`, GitHub #186, ADR 0029).
    pub prompt_reuse: bool,
    /// Whether the generation opener's page rides the checkpoint capture (ADR
    /// 0029, GitHub #306, #508): decided
    /// by [`crate::config::arch::opener_page_rides_capture`] for the family
    /// the config was fitted to and the card's generation, and again by
    /// [`EngineShape::for_family`]; no flag names it.
    pub opener_page_rides_capture: bool,
    /// The measurement switch `IGNIS_SECOND_TAIL_CUT=1` as the load read it
    /// (GitHub #649, [`EngineShape::with_second_tail_cut`]): what the opener
    /// policy above is decided with. False on every shape no load read it
    /// for: the resolution's, the default, a test's.
    pub second_tail_cut: bool,
    /// The GPU generation of the card the start read, `None` when it read
    /// none (the mock build, a test's shape): what the opener policy above
    /// is decided by.
    pub gpu_generation: Option<crate::config::arch::GpuGeneration>,
    /// The retained slots the load reserves (GitHub #215, #281, ADR 0030):
    /// in VRAM (`--reuse-retained-device`) and in the pinned host block
    /// (`--reuse-retained-host`), both 0 with prompt reuse off unless named.
    pub retained_device_slots: u32,
    pub retained_host_slots: u32,
    /// Whether the operator named the host count; unnamed, a Flash-Next load
    /// takes its family's default ([`EngineShape::for_family`]).
    pub retained_host_named: bool,
    /// How long a retained Interactive checkpoint in KV-RAM keeps its class's
    /// priority (`--reuse-retained-interactive-ttl`, GitHub #190).
    pub retained_interactive_ttl: std::time::Duration,
    /// Speculative decoding (`--spec-backend`/`--spec-draft-tokens`, P5-02 GitHub #150):
    /// `None` binds nothing of the drafter -- on Flash-Next, unless its MTP
    /// head is on by default ([`flash_next_speculation`]).
    pub speculation: Option<ignis_core::Speculation>,
    /// `--spec-backend off` (GitHub #307): no speculation, the default one included.
    pub speculation_off: bool,
    /// Flash-Next's draft row budget (`--spec-draft-rows`, GitHub #307); 0 = the
    /// default's 8 rows.
    pub draft_rows: u32,
    /// Qwen4-35B-A3B's draft length (`--spec-draft-column-cost`, GitHub
    /// #829, #833), in thousandths: 0 verifies the whole window every round.
    pub draft_column_cost: u32,
    /// Qwen4-35B-A3B's MTP head's chain step (`--spec-draft-step-cost`,
    /// GitHub #833), in thousandths of a round of one row.
    pub draft_step_cost: u32,
    /// Qwen4-35B-A3B's MTP head's rounds past 8 rows
    /// (`--spec-draft-wide-round-cost`, `--spec-draft-wide-row-cost`, GitHub
    /// #986): a base and each row, in thousandths of a round of one row.
    pub draft_wide_round_cost: u32,
    pub draft_wide_row_cost: u32,
    /// The rows from which Qwen4-35B-A3B's verify rounds take their dense
    /// matrices and mixes in one launch (`--spec-draft-launch-rows`, GitHub
    /// #987).
    pub draft_launch_rows: u32,
    /// The rows Qwen4-35B-A3B's draft length allots a round within
    /// (`--spec-draft-length-rows`, GitHub #869).
    pub draft_length_rows: u32,
    /// The rounds Qwen4-35B-A3B's DFlash2 draft length prices a round at
    /// (`--spec-draft-round-costs`, GitHub #890).
    pub draft_round_costs: ignis_core::speculation::DraftRoundCosts,
    /// Qwen4-35B-A3B's draft vocabulary (`--spec-draft-vocab`, GitHub #869):
    /// off, both drafters score the whole head ([`flash_next_draft_vocab`]).
    pub draft_vocab: bool,
    /// Qwen4-35B-A3B's dense matrices in six bits (`model.dense_six_bit`,
    /// GitHub #881): the engine option of the same name, which a load of
    /// another model drops.
    pub dense_six_bit: bool,
    /// The decode lanes (`--spec-decode-lanes`, GitHub #306; the 27B's too
    /// since GitHub #336); 0 = the family's default
    /// ([`EngineShape::decode_lanes_for`]).
    pub decode_lanes: u32,
    /// Vision (`--vision-enabled`/`--vision-max-tokens`, GitHub #177): `None` binds
    /// and reserves nothing of the vision tower.
    pub vision: Option<ignis_core::Vision>,
    /// The text rotary table (`--model-rope-scaling`, GitHub #227):
    /// [`ignis_core::RopeScaling::NONE`] is the linear one, a YaRN factor
    /// rescales the checkpoint's trained position envelope.
    pub rope_scaling: ignis_core::RopeScaling,
    /// The setting [`Self::rope_scaling`] was resolved from (ADR 0057): an
    /// `auto` table is resolved again for a context the load adapts
    /// ([`Self::at`]); a spelled-out one stays.
    pub rope_setting: ignis_core::RopeSetting,
    /// Which of the 27B's context, decode lanes and drafter head its load
    /// may lower when the VRAM plan refuses them (ADR 0063): those the
    /// profile or the hardcoded default gave, as the resolution says
    /// ([`crate::config::Config::adaptable`]). The default shape, which no
    /// resolution made, adapts nothing. An expert model's load reads the
    /// context's alone, lowered by its share of the shortfall (#843, #861,
    /// [`Self::experts_adapt_context`]).
    pub adaptable: crate::adaptation::Adaptable,
    /// The adaptation's ladder: its context step, every adapting model's,
    /// and the 27B's spare reservation (`--model-adapt-context-step`,
    /// `--vram-adapt-spare-tokens`, ADR 0063).
    pub adapt_ladder: crate::adaptation::Ladder,
    /// `vram.context_priority` (#861, ADR 0063): of the shortfall at which
    /// an expert model's every expert and one full sequence do not fit, the
    /// context pays `100 - this` percent and the experts the rest. The
    /// default shape's is the field's default, 100: it lowers nothing.
    pub context_priority: u32,
    /// The 27B's prompt attention precision (`--model-prefill-attention`,
    /// GitHub #335); Flash-Next ignores it.
    pub prefill_attention: ignis_core::PrefillAttention,
    /// The 27B's trellis prefill route (`--model-prefill-linear`, GitHub
    /// #505); Flash-Next ignores it.
    pub prefill_linear: ignis_core::PrefillLinear,
    /// How the 27B holds its BF16 exception tensors (`--model-exception-weights`,
    /// GitHub #341): the binder places them converted to FP8 or as stored.
    pub exception_weights: ignis_core::ExceptionWeights,
    /// The switch of 8-bit activations on Qwen4-35B-A3B's dense prompt
    /// products (`--model-prefill-dense-activations`, GitHub #880, #944) and
    /// their format (`--model-prefill-dense-format`, GitHub #941): the load
    /// makes the route from them and the file it binds
    /// ([`Self::prompt_activations`]); every other model keeps BF16, its
    /// configuration refusing a named value.
    pub prefill_dense_activations: ignis_core::PrefillDenseSwitch,
    pub prefill_dense_format: ignis_core::PrefillDenseFormat,
    /// The activations Qwen4-35B-A3B's prompt chunks feed the
    /// hyper-connection mixes (`--model-prefill-hc-activations`, GitHub
    /// #944).
    pub prefill_hc_activations: ignis_core::PrefillHcActivations,
    /// Whether Qwen4-35B-A3B's prompt chunks attend their rows in pairs
    /// (`--model-prefill-attention-pairs`, GitHub #949).
    pub prefill_attention_pairs: ignis_core::PrefillAttentionPairs,
    /// What a Flash-Next program's prompt chunk graphs are planned to take
    /// (`vram.prefill_graph_slots`, `vram.prefill_graph_exec_bytes`, GitHub
    /// #951), the line the leaf holds their execs to.
    pub prefill_graphs: ignis_core::vram::PrefillGraphBudget,
    /// Flash-Next's n-gram hot-row budget (`--ngram-hot-bytes`, GitHub
    /// #306): 1 GiB unless named; `auto` is resolved against the host plan
    /// at load.
    pub ngram_hot_bytes: ignis_core::ngram_table::HotBudget,
    /// How long an n-gram gather waits while the artifact's disk answers
    /// none of its reads (`--ngram-read-timeout`, GitHub #820): 30 s unless
    /// named.
    pub ngram_read_timeout: std::time::Duration,
    /// KV-disk's budget (`--kv-disk-bytes`, spec vram-budget/03); `None`
    /// takes the family's ([`EngineShape::kv_disk_bytes_for`]). Where its
    /// files go is not a shape's: the loader is handed it.
    pub kv_disk_bytes: Option<u64>,
    /// KV-disk's restore floor (`--kv-disk-restore-floor-tokens`); `None` takes
    /// the family's ([`EngineShape::kv_disk_restore_floor_for`]).
    pub kv_disk_restore_floor_tokens: Option<u32>,
    /// The windows a live move keeps on the link, each way (GitHub #309);
    /// `None` takes the load's ([`ignis_runtime::TransferPace::for_load`]).
    /// No flag names it: the named constants are the policy, and a
    /// measurement harness sets another.
    pub transfer_pace: Option<ignis_runtime::TransferPace>,
}

impl Default for EngineShape {
    /// The configured defaults, taken from [`ignis_runtime`] rather than
    /// restated here — one source of truth for what `ignis-server` runs
    /// with when the operator passes no flags.
    fn default() -> Self {
        Self {
            prefill_chunk: ignis_runtime::DEFAULT_PREFILL_CHUNK,
            // A shape built by hand plans one width, as before GitHub #489:
            // `auto` resolves only where a 27B load on an RTX 30 or RTX 40
            // card finds room for a wider one.
            prefill_chunk_solo: crate::config::SoloWidth::Auto,
            prefill_solo_wait_ms: crate::config::DEFAULT_SOLO_WAIT_MS,
            decode_share_percent: None,
            overtake_share_percent: ignis_core::concrete::DEFAULT_OVERTAKE_SHARE_PERCENT,
            overtake_max_passes: ignis_core::concrete::DEFAULT_OVERTAKE_MAX_PASSES,
            max_context: ignis_runtime::DEFAULT_MAX_CONTEXT,
            default_max_tokens: crate::config::DEFAULT_MAX_TOKENS,
            kv_format: ignis_core::KvFormat::default(),
            kv_pool: None,
            vram: ignis_core::VramMode::Derived {
                headroom_bytes: crate::config::DEFAULT_VRAM_HEADROOM_BYTES,
            },
            allow_expert_cache_below_floor: true,
            expert_cache_floor_bytes: None,
            expert_split: ignis_core::residency::ExpertSplit::Fixed(0),
            expert_rebalance: crate::config::default_expert_rebalance(),
            expert_lend: crate::config::default_expert_lend(),
            host_pool_bytes: crate::config::DEFAULT_HOST_POOL_BYTES,
            host_margin_bytes: crate::config::DEFAULT_HOST_MARGIN_BYTES,
            prompt_reuse: crate::config::DEFAULT_PROMPT_REUSE,
            opener_page_rides_capture: false,
            second_tail_cut: false,
            gpu_generation: None,
            retained_device_slots: crate::config::DEFAULT_RETAINED_DEVICE_SLOTS,
            retained_host_slots: crate::config::DEFAULT_RETAINED_HOST_SLOTS,
            retained_host_named: false,
            retained_interactive_ttl: ignis_core::host::DEFAULT_RETAINED_INTERACTIVE_TTL,
            speculation: None,
            speculation_off: false,
            draft_rows: 0,
            draft_column_cost: ignis_core::speculation::DraftLength::DEFAULT_COLUMN_COST_MILLI,
            draft_step_cost: ignis_core::speculation::MTP_CHAIN_STEP_COST_MILLI,
            draft_wide_round_cost: ignis_core::speculation::MTP_WIDE_ROUND_COST_MILLI,
            draft_wide_row_cost: ignis_core::speculation::MTP_WIDE_ROW_COST_MILLI,
            draft_launch_rows: ignis_core::speculation::VERIFY_LAUNCH_FROM_ROWS,
            draft_length_rows: ignis_core::speculation::DraftLength::DEFAULT_ROWS,
            draft_round_costs: ignis_core::speculation::DraftRoundCosts::Linear,
            draft_vocab: true,
            dense_six_bit: false,
            decode_lanes: 0,
            vision: None,
            rope_scaling: ignis_core::RopeScaling::NONE,
            // A shape built by hand names its table and adapts nothing: a
            // GPU test's shape is refused as it was, never served smaller.
            rope_setting: ignis_core::RopeSetting::Fixed(ignis_core::RopeScaling::NONE),
            adaptable: crate::adaptation::Adaptable::NONE,
            adapt_ladder: crate::adaptation::Ladder::default(),
            context_priority: crate::config::DEFAULT_CONTEXT_PRIORITY,
            prefill_attention: ignis_core::PrefillAttention::default(),
            prefill_linear: ignis_core::PrefillLinear::default(),
            exception_weights: ignis_core::ExceptionWeights::default(),
            prefill_dense_activations: ignis_core::PrefillDenseSwitch::default(),
            prefill_dense_format: ignis_core::PrefillDenseFormat::default(),
            prefill_hc_activations: ignis_core::PrefillHcActivations::Auto,
            prefill_attention_pairs: ignis_core::PrefillAttentionPairs::Auto,
            prefill_graphs: ignis_core::vram::PrefillGraphBudget::default(),
            ngram_hot_bytes: ignis_core::ngram_table::HotBudget::default(),
            ngram_read_timeout: std::time::Duration::from_secs(u64::from(
                ignis_core::ngram_table::DEFAULT_READ_TIMEOUT_SECS,
            )),
            kv_disk_bytes: None,
            kv_disk_restore_floor_tokens: None,
            transfer_pace: None,
        }
    }
}

impl From<&crate::config::Config> for EngineShape {
    fn from(config: &crate::config::Config) -> Self {
        let gpu_generation = config.card().and_then(crate::config::profile::CardReading::generation);
        Self {
            prefill_chunk: config.prefill_chunk,
            prefill_chunk_solo: config.prefill_chunk_solo,
            prefill_solo_wait_ms: config.prefill_solo_wait_ms,
            decode_share_percent: config.decode_share_percent,
            overtake_share_percent: config.overtake_share_percent,
            overtake_max_passes: config.overtake_max_passes,
            max_context: config.max_context,
            default_max_tokens: config.default_max_tokens,
            kv_format: config.kv_format,
            kv_pool: config.kv_pool,
            vram: config.vram,
            allow_expert_cache_below_floor: config.allow_expert_cache_below_floor,
            expert_cache_floor_bytes: config.expert_cache_floor_bytes,
            expert_split: config.expert_split,
            expert_rebalance: config.expert_rebalance,
            expert_lend: config.expert_lend,
            host_pool_bytes: config.host_pool_bytes,
            host_margin_bytes: config.host_margin_bytes,
            prompt_reuse: config.prompt_reuse,
            // GitHub #508: a config fitted to a family decides it on the card;
            // one fitted to none leaves it to `for_family`. GitHub #649: the
            // measurement switch is the load's to read, not the config's.
            opener_page_rides_capture: config
                .basis
                .family()
                .is_some_and(|family| crate::config::arch::opener_page_rides_capture(family, gpu_generation, false)),
            second_tail_cut: false,
            gpu_generation,
            retained_device_slots: config.retained_device_slots,
            retained_host_slots: config.retained_host_slots,
            retained_host_named: config.retained_host_named,
            retained_interactive_ttl: std::time::Duration::from_secs(u64::from(
                config.retained_interactive_ttl_secs,
            )),
            speculation: config.speculation,
            speculation_off: config.speculation_off,
            draft_rows: config.draft_rows.unwrap_or(0),
            draft_column_cost: config.draft_column_cost,
            draft_step_cost: config.draft_step_cost,
            draft_wide_round_cost: config.draft_wide_round_cost,
            draft_wide_row_cost: config.draft_wide_row_cost,
            draft_launch_rows: config.draft_launch_rows,
            draft_length_rows: config.draft_length_rows,
            draft_round_costs: config.draft_round_costs,
            draft_vocab: config.draft_vocab,
            dense_six_bit: config.dense_six_bit,
            decode_lanes: config.decode_lanes.unwrap_or(0),
            vision: config.vision,
            rope_scaling: config.rope_scaling,
            rope_setting: config.settings().model.rope_scaling,
            adaptable: config.adaptable(),
            adapt_ladder: config.adapt_ladder(),
            context_priority: config.settings().vram.context_priority,
            prefill_attention: config.prefill_attention,
            prefill_linear: config.prefill_linear,
            exception_weights: config.exception_weights,
            prefill_dense_activations: config.prefill_dense_activations,
            prefill_dense_format: config.prefill_dense_format,
            prefill_hc_activations: config.prefill_hc_activations,
            prefill_attention_pairs: config.prefill_attention_pairs,
            prefill_graphs: ignis_core::vram::PrefillGraphBudget {
                slots: config.settings().vram.prefill_graph_slots,
                exec_bytes: config.settings().vram.prefill_graph_exec_bytes,
                node_bytes: config.settings().vram.prefill_graph_node_bytes,
                margin_bytes: config.settings().vram.prefill_graph_margin_bytes,
            },
            ngram_hot_bytes: config.ngram_hot_bytes.unwrap_or_default(),
            ngram_read_timeout: std::time::Duration::from_secs(u64::from(config.ngram_read_timeout_secs)),
            kv_disk_bytes: config.kv_disk_bytes,
            kv_disk_restore_floor_tokens: config.kv_disk_restore_floor_tokens,
            transfer_pace: None,
        }
    }
}

/// A Flash-Next load's speculation (spec flash-next/07): its MTP head only
/// when `--spec-backend mtp` names it -- off by default, the owner's call after the
/// head measured PCIe-bound on the 5090 (finding 2026-10-07) -- at the
/// operator's draft tokens, cut by the row budget. A named head needs the
/// model's own `companion`, which a load without one never opens (GitHub
/// #806). GitHub #815: or, when `--spec-backend dflash2` names it, the
/// model's DFlash2 drafter at its draft tokens and the row budget, whose own
/// file the plan opens and refuses by name, missing or another model's,
/// before any weight is read. The served-model check refused any other
/// backend before this, DFlash2 on Flash-Next among them.
pub fn flash_next_speculation(
    shape: &EngineShape,
    companion: &std::path::Path,
) -> Result<Option<ignis_core::speculation::FlashNextSpeculation>, String> {
    use ignis_core::speculation::FlashNextSpeculation;
    use ignis_core::SpeculativeBackend;
    let Some(speculation) = shape.speculation.filter(|_| !shape.speculation_off) else {
        return Ok(None);
    };
    // The review of #810: each backend by name, so none silently becomes the MTP head.
    let backend = match speculation.backend() {
        SpeculativeBackend::Dflash2 => SpeculativeBackend::Dflash2,
        SpeculativeBackend::Mtp => SpeculativeBackend::Mtp,
        SpeculativeBackend::VerifyOnly => {
            return Err(
                "--spec-backend verify-only: the verify substrate drafts nothing a server load fills (a test's fake drafter does)"
                    .to_string(),
            )
        }
    };
    if backend == SpeculativeBackend::Mtp && !companion.exists() {
        return Err(format!(
            "--spec-backend mtp: the MTP head's companion container {} is not beside the artifact (spec flash-next/07)",
            companion.display()
        ));
    }
    // GitHub #829: a DFlash2 lane verifies the drafts that pay at the load's column cost; GitHub #833: so does
    // the MTP head on Qwen4-35B-A3B's draft vocabulary, whose chain stops at that cost and its step's. GitHub
    // #869: within the load's rows. GitHub #890: DFlash2's at the measured rounds the load names, where it
    // names some; GitHub #986: the head's priced by their rows, past 8 rows at its wide costs. GitHub #987:
    // either drafter's rounds take one launch from the load's rows.
    let round_costs = if backend == SpeculativeBackend::Dflash2 { shape.draft_round_costs.table() } else { None };
    let draft_length = ignis_core::speculation::DraftLength::new(shape.draft_column_cost)
        .with_rows(shape.draft_length_rows)
        .with_round_costs(round_costs);
    FlashNextSpeculation::new(backend, speculation.draft_tokens(), shape.draft_rows)
        .map(|s| {
            s.with_draft_length(draft_length)
                .with_chain_step_cost(shape.draft_step_cost)
                .with_wide_costs(shape.draft_wide_round_cost, shape.draft_wide_row_cost)
                .with_launch_from(shape.draft_launch_rows)
        })
        // GitHub #976: read by the MTP head on a draft vocabulary alone.
        .map(|s| Some(s.with_draft_rule(speculation.draft_rule(), speculation.drafter_sampling())))
}

/// GitHub #829: a load's speculation with its drafter's head on the draft
/// vocabulary of `model_id`, whose head has `vocab` rows, where the model has
/// one; a list that cannot be read is refused by name. GitHub #869: unless
/// `spec.draft_vocab` turns it off, when both drafters score the whole head,
/// the list never read, as on a model without one.
pub fn flash_next_draft_vocab(
    speculation: ignis_core::speculation::FlashNextSpeculation,
    shape: &EngineShape,
    model_id: &str,
    vocab: u32,
) -> Result<ignis_core::speculation::FlashNextSpeculation, String> {
    if !shape.draft_vocab {
        return Ok(speculation.with_draft_vocab(None));
    }
    Ok(speculation.with_draft_vocab(ignis_core::draft_vocab::DraftVocab::of_model(model_id, vocab)?))
}

impl EngineShape {
    /// The prompt routes a Flash-Next program's load of `family` crosses the
    /// leaf, from a file whose routed experts are `experts` (GitHub #944,
    /// spec #937's default set): its dense products' route
    /// ([`ignis_core::PrefillDenseSwitch::route`]: `auto` turns 8-bit on for
    /// an NVFP4 file and, from GitHub #971, gives a trellis file the route
    /// the leaf runs INT8 on compute capability 8 to 11) and the
    /// hyper-connection mixes' field, which the leaf resolves by the card. A model without them crosses BF16 and
    /// [`ignis_core::PrefillHcActivations::Follow`], the codes it reads as
    /// none.
    pub fn prompt_activations(
        &self,
        family: ignis_core::compute::ModelFamily,
        experts: ignis_core::residency::ClassSet,
    ) -> (ignis_core::PrefillDenseActivations, ignis_core::PrefillHcActivations) {
        (
            self.prefill_dense_activations.route(self.prefill_dense_format, family, experts),
            self.prefill_hc_activations.for_family(family),
        )
    }

    /// Every retained slot the load reserves, device and host together: the
    /// one pool the scheduler hands out (GitHub #281).
    pub fn retained_slots(&self) -> u32 {
        self.retained_device_slots + self.retained_host_slots
    }

    /// The decode lanes a load of `family` runs (GitHub #336): the operator's
    /// or the profile's, else the family's own -- 8 on the 27B, 3 on
    /// Flash-Next.
    pub fn decode_lanes_for(&self, family: ignis_core::compute::ModelFamily) -> u32 {
        family.decode_lanes(self.decode_lanes)
    }

    /// This shape for an artifact of `family`: the host retained slots the
    /// operator did not name are the family's default when prompt reuse is
    /// on (Flash-Next's 8, spec flash-next/05) -- the config resolved the
    /// 27B's before the artifact named its model. A named count, or reuse
    /// off, is left as it is.
    pub fn for_family(self, family: ignis_core::compute::ModelFamily) -> Self {
        // GitHub #306: and so is an unnamed decode share, and where the
        // opener's page is published -- on the card's generation (#508).
        let this = Self {
            opener_page_rides_capture: crate::config::arch::opener_page_rides_capture(family, self.gpu_generation, self.second_tail_cut),
            ..self.with_family_decode_share(family)
        };
        if this.retained_host_named || !this.prompt_reuse {
            return this;
        }
        // The config's own function (ADR 0046), from the lanes as named.
        Self { retained_host_slots: family.default_retained_host_slots(this.decode_lanes), ..this }
    }

    /// This shape under the measurement switch `IGNIS_SECOND_TAIL_CUT` as a
    /// load read it (GitHub #649, [`crate::config::arch::second_tail_cut`]):
    /// where the opener's page is published decided again with it, for
    /// `family`, the family the config was fitted to, as
    /// [`EngineShape::from`] decides it, and by [`EngineShape::for_family`]
    /// from then on. Off, a shape the resolution made is the one it was.
    pub fn with_second_tail_cut(self, family: Option<ignis_core::compute::ModelFamily>, on: bool) -> Self {
        Self {
            opener_page_rides_capture: family.is_some_and(|family| {
                crate::config::arch::opener_page_rides_capture(family, self.gpu_generation, on)
            }),
            second_tail_cut: on,
            ..self
        }
    }

    /// The solo width this shape stands for (GitHub #489): a width it names,
    /// else -- `auto` not resolved to a wider one -- the prefill chunk. The
    /// prefill scratch is planned for it, the wider of the load's two widths.
    pub fn solo_width(&self) -> u32 {
        match self.prefill_chunk_solo {
            crate::config::SoloWidth::Tokens(tokens) => tokens.max(self.prefill_chunk),
            crate::config::SoloWidth::Auto => self.prefill_chunk,
        }
    }

    /// What `ignis.runtime.prefill_chunk_solo` says of this loaded shape's
    /// solo width (GitHub #489), configured as `configured`: `auto` and what
    /// it resolved to -- the prefill chunk said as such -- or the width
    /// named, and where adaptation dropped it, to what.
    pub fn solo_text(&self, configured: crate::config::SoloWidth) -> String {
        let width = self.solo_width();
        let chunk = if width == self.prefill_chunk { " (= prefill_chunk)" } else { "" };
        match configured {
            crate::config::SoloWidth::Tokens(named) if named == width => format!("prefill_chunk_solo {named}"),
            setting => format!("prefill_chunk_solo {setting} -> {width}{chunk}"),
        }
    }

    /// The solo widths a load of `family` tries before adapting (GitHub
    /// #489, ADR 0063): `auto`'s, the card's ladder above the
    /// prefill chunk and within the context; or the width named. On
    /// Qwen4-35B-A3B each read adapts below the width kept (GitHub #946,
    /// [`EngineShape::solo_read`]).
    pub fn solo_widths(&self, family: ignis_core::compute::ModelFamily) -> crate::adaptation::SoloCandidates {
        match self.prefill_chunk_solo {
            crate::config::SoloWidth::Tokens(tokens) => crate::adaptation::SoloCandidates::Named(tokens),
            crate::config::SoloWidth::Auto => crate::adaptation::SoloCandidates::Auto(
                crate::config::arch::solo_ladder(family, self.gpu_generation)
                    .iter()
                    .copied()
                    .filter(|&width| width > self.prefill_chunk && width <= self.max_context)
                    .collect(),
            ),
        }
    }

    /// How a solo read of this loaded shape cuts its spans (GitHub #946,
    /// [`ignis_core::solo_read::SoloRead`]): on Qwen4-35B-A3B at a solo width
    /// wider than the chunk, its first span at the chunk, or on hq-e8-2b KV at
    /// a width proven from the prompt's first token, and a wider one on the
    /// grid its widths are proven on (decision F of spec #954); under
    /// `auto` (`adaptive`, the setting before the load resolved it) each
    /// one the widest proven width up to the solo width whose time the timed
    /// spans predict within `prefill_solo_wait_ms`, the load's first wide one
    /// on hq-e8-2b untimed (GitHub #969). `None`
    /// elsewhere: the 27B, Flash-Next, a load at one width.
    pub fn solo_read(&self, family: ignis_core::compute::ModelFamily, adaptive: bool) -> Option<ignis_core::solo_read::SoloRead> {
        use ignis_core::compute::{QWEN4_PROVEN_FIRST_SOLO_WIDTHS_HQ_E8_2B, QWEN4_PROVEN_SOLO_GRID, QWEN4_PROVEN_SOLO_WIDTHS};
        let (chunk, solo) = (self.prefill_chunk, self.solo_width());
        if family != ignis_core::compute::ModelFamily::Qwen4_35bA3b || solo <= chunk {
            return None;
        }
        // The proven widths above the chunk and within the solo width.
        let kept = |widths: &[u32]| -> Vec<u32> { widths.iter().copied().filter(|&width| width > chunk && width <= solo).collect() };
        // GitHub #946, the owner's option (b): on BF16 KV every width moves
        // the bits from a first span's end, so its first span is the chunk.
        let first = match self.kv_format {
            ignis_core::KvFormat::HqE8_2b => kept(QWEN4_PROVEN_FIRST_SOLO_WIDTHS_HQ_E8_2B),
            ignis_core::KvFormat::Bf16 => Vec::new(),
        };
        let adapt = adaptive.then(|| ignis_core::solo_read::SoloAdapt {
            widths: kept(QWEN4_PROVEN_SOLO_WIDTHS),
            wait: std::time::Duration::from_millis(u64::from(self.prefill_solo_wait_ms)),
        });
        // A width the load kept that no proven width is at or below: one width, as named.
        let adapt = adapt.filter(|adapt| !adapt.widths.is_empty());
        Some(ignis_core::solo_read::SoloRead { grid: QWEN4_PROVEN_SOLO_GRID, first, adapt })
    }

    /// The values the 27B's adaptation starts from (ADR 0063): this
    /// shape's context, its lanes and its drafter's head, at the prefill
    /// chunk, above which `adaptation::adapt_solo` tries the solo widths.
    pub fn adaptation_start(&self) -> crate::adaptation::Attempt {
        crate::adaptation::Attempt {
            max_context: self.max_context,
            decode_lanes: self.decode_lanes_for(ignis_core::compute::ModelFamily::Qwen38_27b),
            // GitHub #619: the head is the load's drafter's to choose: DFlash2
            // scores with the full head or its shortlist; no other drafter
            // the 27B takes has a head to choose.
            draft_head: self.speculation.and_then(|speculation| match speculation.backend() {
                ignis_core::SpeculativeBackend::Dflash2 => Some(speculation.proposal_head()),
                ignis_core::SpeculativeBackend::VerifyOnly | ignis_core::SpeculativeBackend::Mtp => None,
            }),
            prefill_chunk_solo: self.prefill_chunk,
        }
    }

    /// This 27B shape at `attempt`'s values (ADR 0063), each changed only
    /// where it differs, with what follows it: the context, an `auto` rope
    /// table re-resolved for it (ADR 0057), and the vision encoder's item
    /// bound kept within the envelope at it; the lanes, and the host retained
    /// slots nobody named -- two a lane (GitHub #336), and with them the
    /// plan's per-slot pages; the drafter's head; the solo width, as the
    /// width planned (GitHub #489). At its own values, the shape itself.
    pub fn at(self, attempt: crate::adaptation::Attempt) -> Self {
        let family = ignis_core::compute::ModelFamily::Qwen38_27b;
        let mut shape = self.at_context(family, attempt.max_context);
        if attempt.decode_lanes != self.decode_lanes_for(family) {
            shape.decode_lanes = attempt.decode_lanes;
            if self.prompt_reuse && !self.retained_host_named {
                shape.retained_host_slots = family.default_retained_host_slots(attempt.decode_lanes);
            }
        }
        if let (Some(head), Some(speculation)) = (attempt.draft_head, self.speculation) {
            shape.speculation = Some(speculation.with_proposal_head(head));
        }
        if attempt.prefill_chunk_solo != self.solo_width() {
            shape.prefill_chunk_solo = crate::config::SoloWidth::Tokens(attempt.prefill_chunk_solo);
        }
        shape
    }

    /// This shape of a `family` load at a context adaptation lowered it to
    /// (ADR 0063; the expert models' since #843), with what follows the
    /// context: an `auto` rope table resolved again for it over the family's
    /// trained positions (ADR 0057), and the vision encoder's item bound
    /// kept within the envelope at it. At its own context, the shape itself.
    pub fn at_context(self, family: ignis_core::compute::ModelFamily, max_context: u32) -> Self {
        if max_context == self.max_context {
            return self;
        }
        let mut shape = self;
        shape.max_context = max_context;
        if self.rope_setting.is_auto() {
            shape.rope_scaling =
                self.rope_setting.resolve(max_context, family.trained_positions()).expect("adaptation only lowers a context `auto` resolved");
        }
        // The processor the load serves bounds an item at the envelope of
        // the context it runs (`load::serve_vision`).
        shape.vision = self.vision.map(|vision| {
            let envelope = vision.envelope_tokens(max_context);
            if vision.item_max_tokens() > envelope { vision.with_item_max_tokens(envelope) } else { vision }
        });
        shape
    }

    /// Whether an expert model's load may lower this shape's context to pay
    /// its share of the shortfall (#843, #861): only a context the profile or the
    /// hardcoded default gave, beside a KV pool nobody named, so a context the
    /// operator set, or a pool they or the profile sized, is planned as it
    /// always was. `rtx-12gb` sizes Qwen4-35B-A3B's pool in tokens, where a
    /// shorter context would free nothing.
    pub fn experts_adapt_context(&self) -> bool {
        self.adaptable.max_context && self.kv_pool.is_none()
    }

    /// The settings beside which this shape's `vram.context_priority` is
    /// ignored (#861): a context the operator named, a KV pool they or the
    /// profile sized (`rtx-12gb`'s on Qwen4-35B-A3B), or both
    /// ([`crate::adaptation::ExpertContext::priority_ignored`]).
    pub fn context_priority_ignored(&self) -> Option<&'static str> {
        crate::adaptation::ExpertContext::priority_ignored(self.context_priority, !self.adaptable.max_context, self.kv_pool.is_some())
    }

    /// KV-disk's budget on a load of `family` (spec vram-budget/03): the
    /// operator's, or the family's -- 4 GiB on Flash-Next and Qwen4-35B-A3B,
    /// 0 (off) on the 27B.
    pub fn kv_disk_bytes_for(&self, family: ignis_core::compute::ModelFamily) -> u64 {
        self.kv_disk_bytes.unwrap_or_else(|| ignis_runtime::kv_disk::default_bytes(family))
    }

    /// The expert cache floor of an offloaded load of `family` (ADR 0045,
    /// GitHub #857): the operator's, or the family's -- 12 GiB on Flash-Next,
    /// 3.5 GiB on Qwen4-35B-A3B.
    pub fn expert_cache_floor_for(&self, family: ignis_core::compute::ModelFamily) -> u64 {
        self.expert_cache_floor_bytes.unwrap_or_else(|| ignis_core::residency::expert_cache_floor_bytes(family))
    }

    /// The fewest tokens a restore from KV-disk must save on a load of
    /// `family`: the operator's, or the family's.
    pub fn kv_disk_restore_floor_for(&self, family: ignis_core::compute::ModelFamily) -> u32 {
        self.kv_disk_restore_floor_tokens.unwrap_or_else(|| ignis_runtime::kv_disk::restore_floor_tokens(family))
    }

    /// This shape with the decode share the operator did not name taken from
    /// `family` (GitHub #306): the one step of [`EngineShape::for_family`]
    /// the 27B's load takes too, its retained slots being the config's.
    pub fn with_family_decode_share(self, family: ignis_core::compute::ModelFamily) -> Self {
        let decode_share_percent = Some(self.decode_share_percent.unwrap_or(family.default_decode_share_percent()));
        Self { decode_share_percent, ..self }
    }
}

/// What a load needs to open KV-disk, Tier 2 (spec vram-budget/03).
#[cfg(feature = "cuda")]
struct KvDiskLoad<'a> {
    artifact_path: &'a std::path::Path,
    model_id: &'a str,
    location: &'a ignis_core::ngram_cache::CacheLocation,
    /// The budget the operator or the family named; 0 opens nothing.
    bytes: u64,
    rope_scaling: ignis_core::RopeScaling,
    /// What the tier's IO threads wait on: Flash-Next's prefill gathers.
    gate: ignis_core::ngram_table::GatherGate,
    restore_floor_tokens: u32,
    /// The pace of every live move, through KV-RAM and the disk alike
    /// (GitHub #309).
    pace: ignis_runtime::TransferPace,
}

/// [`scheduler`], with KV-disk when `disk` names a budget and its volume has
/// room above the margin (spec vram-budget/03): the store under the load's
/// identity, its two staging windows pinned now (serving allocates nothing,
/// ADR 0030), and the scheduler's ledger sized to the store's effective
/// budget. A location the tier cannot open, or a volume with no room, leaves
/// the load without the tier and says so: it is a cache, and never refuses a
/// start. The second value is the tier's budget, `None` without it.
#[cfg(feature = "cuda")]
fn scheduler_with_kv_disk<L: StepLeaf>(
    config: SchedulerConfig,
    model: Arc<Model<L>>,
    eos: TokenId,
    disk: KvDiskLoad<'_>,
) -> Result<(ConcreteScheduler, Option<u64>), String> {
    use ignis_runtime::kv_disk::{self, DiskIdentity, DiskStore};

    let compute = RuntimeCompute::new(model, eos).with_transfer_pace(disk.pace);
    let store = if disk.bytes == 0 {
        None
    } else {
        let opened = disk.location.directory(disk.artifact_path, "kv-disk").and_then(|location| {
            let identity = DiskIdentity::of_load(
                disk.model_id,
                &ignis_core::Compute::blob_identity(&compute),
                disk.rope_scaling,
                kv_disk::sidecar_sha256(disk.artifact_path),
            );
            DiskStore::open_on_volume(&location, disk.bytes, identity, disk.gate)
                .map_err(|e| format!("{}: {e}", location.display()))
        });
        match opened {
            Ok(store) => store,
            Err(error) => {
                // hotpath-lint-allow: one line per model load.
                tracing::warn!(
                    name: "ignis.kv_disk.off",
                    %error,
                    "the KV-disk directory cannot be opened: the load goes on without the tier"
                );
                None
            }
        }
    };
    let Some(store) = store else {
        return Ok((ConcreteScheduler::with_config(config, Arc::new(compute)), None));
    };
    let budget_bytes = store.budget_bytes();
    let arena = ignis_core::seq::HostArena::create(kv_disk::STAGING_BYTES)
        .map_err(|e| format!("KV-disk staging: {e}; --kv-disk-bytes 0 turns the tier off"))?;
    let staging = (0..kv_disk::STAGING_WINDOWS)
        .map(|_| {
            arena
                .alloc(kv_disk::WINDOW_BYTES)
                .map(|window| Box::new(window) as ignis_runtime::StagingWindow)
                .map_err(|e| format!("KV-disk staging: {e}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let config = SchedulerConfig {
        kv_disk_capacity_bytes: budget_bytes,
        kv_disk_restore_floor_tokens: disk.restore_floor_tokens,
        ..config
    };
    let compute = compute.with_kv_disk(store, staging);
    Ok((ConcreteScheduler::with_config(config, Arc::new(compute)), Some(budget_bytes)))
}

/// A load's scheduler over `shape`, its pool's pages and its `lanes`
/// (GitHub #336): the decode lanes the leaf's pool has slots for and its
/// model's widest round serves, on both families -- no more requests in
/// flight, in one prefill batch or holding a pool slot than that.
#[cfg(any(feature = "cuda", test))]
fn scheduler_config_for_shape(
    model: String,
    shape: EngineShape,
    kv_page_tokens: u32,
    capacity_pages: u32,
    lanes: u32,
) -> SchedulerConfig {
    SchedulerConfig {
        model,
        max_in_flight: lanes as usize,
        max_prefill_batch: lanes as usize,
        resident_slot_capacity: lanes,
        kv_page_tokens,
        // GitHub #1032: every served model is a GDN hybrid on the one leaf.
        #[cfg(feature = "cuda")]
        gdn_prefill_min_tokens: ignis_core::gdn_layer::prefill_min_tokens(),
        max_sequence_tokens: shape.max_context,
        // ADR 0045: one home for the default cap, on both models' loads.
        default_max_tokens: shape.default_max_tokens,
        kv_capacity_pages: capacity_pages,
        host_capacity_bytes: shape.host_pool_bytes,
        serving_chunk_tokens: shape.prefill_chunk,
        // GitHub #489: the width the leaf's scratch was planned for, when it
        // is the wider.
        solo_chunk_tokens: (shape.solo_width() > shape.prefill_chunk).then(|| shape.solo_width()),
        decode_share: f64::from(shape.decode_share_percent.unwrap_or(0)) / 100.0,
        overtake_share: f64::from(shape.overtake_share_percent) / 100.0,
        overtake_max_passes: shape.overtake_max_passes,
        prompt_reuse: shape.prompt_reuse,
        opener_page_rides_capture: shape.opener_page_rides_capture,
        // GitHub #215: the same count the leaf's pool reserved, so every slot
        // the scheduler hands out is one the pool holds -- both kinds, the
        // device ones at the low indices it hands out first (GitHub #281).
        retained_slots: shape.retained_slots(),
        retained_interactive_ttl: shape.retained_interactive_ttl,
        ..SchedulerConfig::default()
    }
}

/// The VRAM plan's lines for a load (GitHub #210), in `ignis_runtime` since
/// GitHub #340 so the replay examples plan with the same lines.
pub use ignis_runtime::vram_lines;

/// A load's retained slots beside its VRAM plan (GitHub #281): how many of
/// each kind, and the pinned host block the host ones live in -- host
/// memory, which is why it rides the plan's event rather than a plan line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetainedSlotsPlan {
    pub device_slots: u32,
    pub host_slots: u32,
    pub host_bytes: u64,
}

/// The startup report of the VRAM plan (GitHub #210): one
/// `ignis.runtime.vram_plan` event with every line in bytes, the mode, what
/// was free, the headroom or the budget, whether the plan oversubscribes and
/// the retained slots of both kinds (GitHub #281) -- then one
/// `ignis.runtime.vram_oversubscribed` warning per reason the start proceeds
/// anyway. `start` is where the plan started (GitHub #324, #604,
/// [`ignis_runtime::plan_start`]): the event's `process_held_bytes` is what of
/// the free memory this process already held and `process_held_source` where
/// that figure came from, and `cuda_context_source` says whether the
/// `cuda_context` line was measured or is the fallback.
/// `adapted` is every adaptation the load took to fit the plan (ADR 0063),
/// in order: the event's `adapted`, empty when it took none.
/// `vision` is where a vision load keeps its tower (ADR 0075), the event's
/// `vision_residency`; a text load (`None`) logs none.
pub fn log_vram_plan(
    plan: &ignis_core::VramPlan, retained: RetainedSlotsPlan, start: ignis_runtime::PlanStart,
    adapted: &[crate::adaptation::AdaptStep], vision: Option<ignis_core::VisionResidency>,
) {
    let lines = plan.lines;
    let adapted = crate::adaptation::steps_text(adapted);
    macro_rules! vram_plan_event {
        ($($mode_field:ident = $mode_value:expr),*) => {
            // hotpath-lint-allow: one line per model load.
            tracing::info!(
                name: "ignis.runtime.vram_plan",
                mode = plan.mode.as_str(),
                free_at_start_bytes = plan.free_at_start_bytes,
                process_held_bytes = start.held.bytes,
                process_held_source = start.held.source.as_str(),
                $($mode_field = $mode_value,)*
                budget_bytes = plan.budget_bytes,
                weights_bytes = lines.weights,
                cuda_context_bytes = lines.cuda_context,
                cuda_context_source = start.context.source.as_str(),
                workspace_bytes = lines.workspace,
                trellis_workspace_bytes = lines.trellis_workspace,
                trellis_dense_bytes = lines.trellis_dense,
                tma_descriptors_bytes = lines.tma_descriptors,
                media_embedding_bytes = lines.media_embedding,
                sampling_bytes = lines.sampling,
                decode_graph_bytes = lines.decode_graph,
                verify_round_bytes = lines.verify_round,
                drafter_round_bytes = lines.drafter_round,
                mixed_graphs_bytes = lines.mixed_graphs,
                draft_length_graphs_bytes = lines.draft_length_graphs,
                prefill_graphs_bytes = lines.prefill_graphs,
                lane_state_bytes = lines.lane_state,
                retained_slots_bytes = lines.retained_slots,
                hq_residual_window_bytes = lines.hq_residual_window,
                residual_bytes = lines.residual,
                kv_pool_bytes = plan.kv_pool_bytes,
                kv_page_count = plan.kv_page_count,
                kv_pool_policy = plan.kv_pool_policy.as_str(),
                kv_pool_pages = plan.kv_page_count,
                kv_pool_tokens = plan.kv_token_capacity(),
                // GitHub #623: of the pool's pages, those admission keeps back
                // for the MTP head's holders (0 on every other load).
                kv_holder_pages = plan.holder_pages,
                total_bytes = plan.total_bytes,
                allocated_at_load_bytes = plan.total_bytes,
                oversubscribed = plan.oversubscribed,
                retained_device_slots = retained.device_slots,
                retained_host_slots = retained.host_slots,
                retained_host_bytes = retained.host_bytes,
                adapted = %adapted,
                vision_residency = vision.map(ignis_core::VisionResidency::as_str),
                "vram plan"
            )
        };
    }
    match plan.mode {
        ignis_core::VramMode::Derived { headroom_bytes } => {
            vram_plan_event!(headroom_bytes = headroom_bytes)
        }
        ignis_core::VramMode::Explicit {
            allow_oversubscription,
            ..
        } => vram_plan_event!(allow_oversubscription = allow_oversubscription),
    }
    log_vram_warnings(plan);
}

/// `ignis.runtime.draft_head` (ADR 0063, spec 27b-16gb/04 AC 5): a load whose
/// drafter's head is left to `auto` says the head `auto` chose -- the full
/// head on every card class, the shortlist being bound beside it rather than
/// instead of it.
pub fn log_draft_head_auto(head: ignis_core::ProposalHead) {
    // hotpath-lint-allow: one line per model load.
    tracing::info!(
        name: "ignis.runtime.draft_head",
        setting = "auto",
        draft_head = head.as_str(),
        "draft_head auto -> {}",
        head.as_str()
    );
}

/// A 27B load's exception weights (GitHub #682, ADR 0065): the ones it holds,
/// the setting they resolved from (`auto`, `bf16`, `fp8`) and where that
/// setting came from (`default`, `profile`, `file`, `env`, `flag`, `patch`).
/// Without `exception_tensors`, a body that has none (the trellis artifacts),
/// the line says that it holds none in the weights the setting resolved to.
pub fn log_exception_weights(
    weights: ignis_core::ExceptionWeights,
    setting: ignis_core::ExceptionWeightsSetting,
    origin: &str,
    exception_tensors: bool,
) {
    let held = if exception_tensors { "" } else { ": the body has no BF16 exception tensor, so none is held" };
    // hotpath-lint-allow: one line per model load.
    tracing::info!(
        name: "ignis.runtime.exception_weights",
        exception_weights = weights.as_str(),
        setting = setting.as_str(),
        origin,
        exception_tensors,
        "exception_weights {setting} -> {weights} ({origin}){held}"
    );
}

/// A Flash-Next load the host plan refused (spec flash-next/03), as an agent
/// reads it: one `ignis.runtime.flash_next_host_plan_refused` event with
/// every line, the memory available, the margin, what the plan needed and how
/// far short it fell, in exact bytes, and where a vision load keeps its
/// tower (GitHub #557). Its message is the refusal as a person reads it, the
/// text the load then fails with.
pub fn log_host_plan_refused(
    refusal: &ignis_core::residency::HostPlanError, vision: Option<ignis_core::VisionResidency>,
) {
    let ignis_core::residency::HostPlanError::BelowMargin {
        available_bytes,
        planned_bytes,
        margin_bytes,
        crossing_line,
        lines,
        ..
    } = refusal;
    let line = |name: &str| lines.iter().find(|(line, _)| *line == name).map_or(0, |(_, bytes)| *bytes);
    // hotpath-lint-allow: one line per refused load.
    tracing::warn!(
        name: "ignis.runtime.flash_next_host_plan_refused",
        available_bytes = *available_bytes,
        planned_bytes = *planned_bytes,
        margin_bytes = *margin_bytes,
        needed_bytes = refusal.needed_bytes(),
        short_bytes = refusal.short_bytes(),
        crossing_line = *crossing_line,
        vision_tower_bytes = line("vision_tower"),
        vision_pool_bytes = line("vision_pool"),
        vision_residency = vision.map(ignis_core::VisionResidency::as_str),
        expert_pool_bytes = line("expert_pool"),
        load_staging_bytes = line("load_staging"),
        ngram_hot_rows_bytes = line("ngram_hot_rows"),
        staging_bytes = line("staging"),
        retained_host_slots_bytes = line("retained_host_slots"),
        kv_ram_arena_bytes = line("kv_ram_arena"),
        "{refusal}"
    );
}

/// What a Flash-Next vision load pins in host memory (GitHub #557, ADR
/// 0087): under the `host` residency, the companion's tower -- its spans,
/// `tower_host_mapped_bytes` -- and the embedding pool at the shape's context
/// and the merger's `width`, as the 27B's (ADR 0075, GitHub #415); `(0, 0)`
/// under `device`, whose tower and pool are VRAM lines, and without vision.
pub fn flash_next_vision_host_bytes(
    shape: &EngineShape, tower_host_mapped_bytes: u64, width: ignis_core::EmbeddingWidth,
) -> (u64, u64) {
    match shape.vision {
        Some(vision) if vision.residency() == ignis_core::VisionResidency::Host => {
            (tower_host_mapped_bytes, vision.pool_bytes(shape.max_context, width))
        }
        _ => (0, 0),
    }
}

/// A Flash-Next load's VRAM `lines` with its vision (GitHub #557, ADR 0087):
/// under the `device` residency the companion's tower, `tower_device_bytes`,
/// on the weights line and the embedding pool the leaf's plan places in VRAM,
/// `media_embedding_bytes`, on a line of its own; under `host` both are 0,
/// and the encode's share is held by the prefill scratch the text sizes and
/// the expert staging ring (GitHub #558). The leaf's reservations are a text
/// load's line for line, so a host vision load plans the expert cache a
/// text-only load does.
pub fn with_flash_next_vision(
    lines: ignis_core::VramLines, tower_device_bytes: u64, media_embedding_bytes: u64,
) -> ignis_core::VramLines {
    ignis_core::VramLines {
        weights: lines.weights + tower_device_bytes,
        media_embedding: lines.media_embedding + media_embedding_bytes,
        ..lines
    }
}

/// The `ignis.runtime.flash_next_host_plan` fields no [`ignis_core::residency::HostPlanRequest`]
/// line carries: how the n-gram hot rows were sized, the host retained
/// slots, and where a vision load keeps its tower.
pub struct FlashNextHostDetails {
    /// GitHub #857: the expert cache's split beside the expert pool line.
    pub expert_split: ExpertSplitLine,
    pub ngram_hot_budget: ignis_core::ngram_table::HotBudget,
    pub ngram_hot_budget_bytes: u64,
    pub ngram_whole_table: bool,
    pub retained_host_slots: u32,
    pub vision: Option<ignis_core::VisionResidency>,
}

/// Flash-Next's host plan as its load carries it out (spec flash-next/03):
/// one `ignis.runtime.flash_next_host_plan` event with every line it pins in
/// bytes -- under the `host` vision residency the tower's and the embedding
/// pool's among them (GitHub #557) -- what was available and what the plan
/// leaves.
pub fn log_flash_next_host_plan(
    family: ignis_core::compute::ModelFamily, request: &ignis_core::residency::HostPlanRequest, host: &ignis_core::residency::HostPlan,
    details: FlashNextHostDetails,
) {
    // hotpath-lint-allow: one line per model load.
    tracing::info!(
        name: "ignis.runtime.flash_next_host_plan",
        model = family.model_id(),
        available_bytes = request.available_physical_bytes,
        planned_bytes = host.total_bytes,
        left_bytes = host.left_bytes,
        margin_bytes = request.margin_bytes,
        ngram_hot_budget = %details.ngram_hot_budget,
        ngram_hot_budget_bytes = details.ngram_hot_budget_bytes,
        ngram_hot_rows_bytes = request.ngram_hot_rows_bytes,
        ngram_whole_table = details.ngram_whole_table,
        retained_host_slots = details.retained_host_slots,
        retained_host_bytes = request.retained_host_slots_bytes,
        kv_ram_arena_bytes = request.kv_ram_arena_bytes,
        vision_tower_bytes = request.vision_tower_bytes,
        vision_pool_bytes = request.vision_pool_bytes,
        vision_residency = details.vision.map(ignis_core::VisionResidency::as_str),
        expert_pool_bytes = request.expert_pool_bytes,
        expert_split = %details.expert_split.split,
        expert_fixed_bytes = details.expert_split.fixed_bytes,
        expert_lru_planned_bytes = details.expert_split.lru_bytes,
        load_staging_bytes = request.load_staging_bytes,
        staging_bytes = request.staging_bytes,
        kv_disk_staging_bytes = request.staging_bytes,
        "{} host plan",
        program_model(family)
    );
}

/// The 27B's host plan request (ADR 0062): what its load pins for its life
/// -- the token embedding's mapped table (`token_embedding_bytes`), the
/// vision tower's spans beside it under the `host` vision residency
/// (`vision_tower_bytes`, ADR 0075; the two make the plan's mapped
/// allocation), the embedding pool the model's load maps under the same
/// residency (GitHub #415: the shape's [`ignis_core::Vision::pool_bytes`] at
/// its context, the leaf's own sizing, as wide as the vision objects the 27B
/// binds write, GitHub #562), KV-disk's staging windows when the
/// tier is on, the host retained slots and the KV-RAM arena -- against the
/// shape's margin (`model.host_margin_bytes`). No experts and no n-gram table.
pub fn qwen27b_host_request(
    available_physical_bytes: u64,
    token_embedding_bytes: u64,
    vision_tower_bytes: u64,
    retained_host_slots_bytes: u64,
    shape: &EngineShape,
) -> ignis_core::residency::HostPlanRequest {
    let family = ignis_core::compute::ModelFamily::Qwen38_27b;
    let kv_disk_on = shape.kv_disk_bytes_for(family) > 0;
    let vision_pool_bytes = shape
        .vision
        .filter(|vision| vision.residency() == ignis_core::VisionResidency::Host)
        .map_or(0, |vision| vision.pool_bytes(shape.max_context, ignis_core::EmbeddingWidth::qwen38_27b()));
    ignis_core::residency::HostPlanRequest {
        available_physical_bytes,
        scope: crate::config::field::scope(family),
        token_embedding_bytes,
        vision_tower_bytes,
        vision_pool_bytes,
        expert_pool_bytes: 0,
        load_staging_bytes: 0,
        ngram_hot_rows_bytes: 0,
        staging_bytes: if kv_disk_on { ignis_runtime::kv_disk::STAGING_BYTES } else { 0 },
        retained_host_slots_bytes,
        kv_ram_arena_bytes: shape.host_pool_bytes,
        margin_bytes: shape.host_margin_bytes,
    }
}

/// A 27B load the host plan refused (ADR 0062), as an agent reads it: one
/// `ignis.runtime.qwen27b_host_plan_refused` event with the 27B's lines, the
/// memory available, the margin, what the plan needed and how far short it
/// fell, in exact bytes, and where a vision load keeps its tower (ADR 0075).
/// Its message is the refusal as a person reads it, the text the load then
/// fails with.
pub fn log_qwen27b_host_plan_refused(
    refusal: &ignis_core::residency::HostPlanError, vision: Option<ignis_core::VisionResidency>,
) {
    let ignis_core::residency::HostPlanError::BelowMargin {
        available_bytes,
        planned_bytes,
        margin_bytes,
        crossing_line,
        lines,
        ..
    } = refusal;
    let line = |name: &str| lines.iter().find(|(line, _)| *line == name).map_or(0, |(_, bytes)| *bytes);
    // hotpath-lint-allow: one line per refused load.
    tracing::warn!(
        name: "ignis.runtime.qwen27b_host_plan_refused",
        available_bytes = *available_bytes,
        planned_bytes = *planned_bytes,
        margin_bytes = *margin_bytes,
        needed_bytes = refusal.needed_bytes(),
        short_bytes = refusal.short_bytes(),
        crossing_line = *crossing_line,
        // Not `token_embedding_bytes`: a key with a bare `token` reads as a
        // credential and is redacted (ignis-logging's record.rs).
        embedding_table_bytes = line("token_embedding"),
        vision_tower_bytes = line("vision_tower"),
        vision_pool_bytes = line("vision_pool"),
        vision_residency = vision.map(ignis_core::VisionResidency::as_str),
        staging_bytes = line("staging"),
        retained_host_slots_bytes = line("retained_host_slots"),
        kv_ram_arena_bytes = line("kv_ram_arena"),
        "{refusal}"
    );
}

/// The 27B's host plan as its load carries it out (ADR 0062): one
/// `ignis.runtime.qwen27b_host_plan` event with every line it pins in bytes,
/// what was available and what the plan leaves, and where a vision load
/// keeps its tower and pool (ADR 0075: `vision_residency`, none on a text
/// load) with the tower's and the pool's own lines.
pub fn log_qwen27b_host_plan(
    request: &ignis_core::residency::HostPlanRequest, host: &ignis_core::residency::HostPlan, shape: &EngineShape,
    vision: Option<ignis_core::VisionResidency>,
) {
    // hotpath-lint-allow: one line per model load.
    tracing::info!(
        name: "ignis.runtime.qwen27b_host_plan",
        available_bytes = request.available_physical_bytes,
        planned_bytes = host.total_bytes,
        left_bytes = host.left_bytes,
        margin_bytes = request.margin_bytes,
        embedding_table_bytes = request.token_embedding_bytes,
        vision_tower_bytes = request.vision_tower_bytes,
        vision_pool_bytes = request.vision_pool_bytes,
        vision_residency = vision.map(ignis_core::VisionResidency::as_str),
        staging_bytes = request.staging_bytes,
        retained_host_slots = shape.retained_host_slots,
        retained_host_bytes = request.retained_host_slots_bytes,
        kv_ram_arena_bytes = request.kv_ram_arena_bytes,
        "qwen3.8-27b host plan"
    );
}

/// ADR 0062: a pin the host plan let through but the host then refused --
/// the plan reads the memory available, and the OS may still decline to lock
/// it. The materialize error, followed by the host plan's own figures, so the
/// refusal reads as the plan's and says what it had counted on. Under the
/// `host` vision residency it names both ways out, as the plan's refusal does
/// (ADR 0075): the device residency, and vision off.
pub fn qwen27b_pin_refused(error: &str, request: &ignis_core::residency::HostPlanRequest, planned_bytes: u64) -> String {
    // ADR 0075: the `host` vision residency's tower is pinned with the table,
    // and its embedding pool by the model's load after (GitHub #415).
    let mut vision_lines = String::new();
    for (name, bytes) in [("vision tower", request.vision_tower_bytes), ("embedding pool", request.vision_pool_bytes)] {
        if bytes > 0 {
            vision_lines.push_str(&format!(", the {name} {bytes} bytes"));
        }
    }
    let ways_out = if vision_lines.is_empty() {
        String::new()
    } else {
        format!(
            "; keep the vision tower and its embedding pool in VRAM {}",
            ignis_core::residency::VISION_WAYS_OUT
        )
    };
    format!(
        "materialize weights: {error}; the host plan had counted {planned_bytes} bytes of pinned host memory \
         (the token embedding {} bytes{vision_lines}) against {} bytes available and a {}-byte margin \
         (--{}-model-host-margin-bytes){ways_out}",
        request.token_embedding_bytes, request.available_physical_bytes, request.margin_bytes, request.scope
    )
}

/// Why a 27B load failed: its host plan's refusal (ADR 0062), kept whole so
/// a switch can report it in bytes as Flash-Next's is; its VRAM plan's
/// refusal after every adaptation it could take (ADR 0063), kept whole so
/// a caller reads the deficit from its fields; or anything else, as the text
/// it always was.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Qwen27bLoadError {
    HostPlan(ignis_core::residency::HostPlanError),
    VramPlan(crate::adaptation::StartRefusal),
    Other(String),
}

impl From<String> for Qwen27bLoadError {
    fn from(message: String) -> Self {
        Self::Other(message)
    }
}

impl std::fmt::Display for Qwen27bLoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::HostPlan(refusal) => refusal.fmt(f),
            Self::VramPlan(refusal) => refusal.fmt(f),
            Self::Other(message) => f.write_str(message),
        }
    }
}

/// Why a Flash-Next load failed: its host plan's refusal, kept whole so a
/// switch can report it in bytes (`GET /v1/models`, `last_switch.host_plan`),
/// a pinned hot set it cannot hold, kept whole so the load names its budget
/// where the config took it from (`LoadError::from_flash_next`), or anything
/// else, as the text it always was.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FlashNextLoadError {
    HostPlan(ignis_core::residency::HostPlanError),
    PinnedExperts(ignis_core::residency::PinRefused),
    Other(String),
}

impl From<String> for FlashNextLoadError {
    fn from(message: String) -> Self {
        Self::Other(message)
    }
}

impl From<&str> for FlashNextLoadError {
    fn from(message: &str) -> Self {
        Self::Other(message.to_owned())
    }
}

impl std::fmt::Display for FlashNextLoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::HostPlan(refusal) => refusal.fmt(f),
            Self::PinnedExperts(refusal) => refusal.fmt(f),
            Self::Other(message) => f.write_str(message),
        }
    }
}

/// One `ignis.runtime.vram_oversubscribed` warning per reason a plan's start
/// proceeds anyway, on either model's load.
pub fn log_vram_warnings(plan: &ignis_core::VramPlan) {
    for warning in &plan.warnings {
        // hotpath-lint-allow: at most two lines per model load.
        tracing::warn!(name: "ignis.runtime.vram_oversubscribed", warning = %warning, "vram oversubscribed");
    }
}

/// How the plan events' text names the model a Flash-Next program load runs.
fn program_model(family: ignis_core::compute::ModelFamily) -> &'static str {
    match family {
        ignis_core::compute::ModelFamily::FlashNext => "flash-next",
        _ => family.model_id(),
    }
}

/// What a Flash-Next load's drafter takes of its VRAM plan (GitHub #815),
/// the MTP head's or the DFlash2 drafter's: its weights, inside the plan's
/// `weights` line, and its window in the sequence pool's lanes and device
/// retained slots, inside `lane_state` and `retained_slots`. Its round
/// buffers are a line of their own (`verify_round`, `drafter_round`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DrafterBytes {
    pub weights: u64,
    pub window: u64,
}

/// The routed experts a Flash-Next program's VRAM plan names (#842, story
/// 23): their expert format, read from the file, and the bytes every one of
/// them takes in it, which the plan holds whole in VRAM or streams through
/// its expert cache (`expert_cache_bytes`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedExperts {
    pub format: ignis_core::residency::ClassSet,
    pub bytes: u64,
}

impl PlannedExperts {
    /// `catalog`'s experts: its one format and their total bytes.
    pub fn of(catalog: &ignis_core::residency::ExpertCatalog) -> Self {
        Self { format: catalog.class_set(), bytes: catalog.total_bytes() }
    }
}

/// The `speculation` a Flash-Next load's plan names (GitHub #815): `off`, or
/// the drafter, its draft tokens, the row budget and the window a round of
/// each lane count of the load verifies at, 0 where it steps aside to a
/// one-token round.
pub fn flash_next_speculation_text(speculation: Option<ignis_core::speculation::FlashNextSpeculation>, lanes: u32) -> String {
    speculation.map_or_else(
        || "off".to_owned(),
        |s| {
            let windows: Vec<String> = (1..=lanes).map(|w| s.window(w).to_string()).collect();
            // GitHub #829: and the draft vocabulary its head scores, where it has one.
            let vocabulary = s.draft_vocab().map_or_else(String::new, |v| format!(", draft vocabulary {} ids", v.len()));
            format!(
                "{} draft tokens {} rows {} (k at 1..{lanes} lanes: {}){vocabulary}",
                s.backend().as_str(),
                s.draft_tokens(),
                s.row_budget(),
                windows.join("/")
            )
        },
    )
}

/// The startup report of a Flash-Next load's VRAM plan, or Qwen4-35B-A3B's,
/// which the same program runs: one
/// `ignis.runtime.flash_next_plan` event with the model, the budget, the lines the load
/// reports, the KV pool policy's branch with the pool's pages, tokens and
/// bytes (ADR 0045), residency's fixed lines and, of them, the prefill staging
/// ring (0 on the resident branch, whose residency never stages: GitHub #329),
/// the expert cache and the hit
/// rate its split expects, the lanes and the speculation, and where the plan
/// started (GitHub #324, #604): what of the free memory this process already
/// held and where that figure came from, and the `cuda_context` line, measured
/// or the fallback, as `ignis.runtime.vram_plan` carries them. With vision (GitHub #557,
/// ADR 0087), where it keeps its tower and pool, the pool's VRAM line, and
/// the item bound the prefill scratch and the staging ring hold (GitHub
/// #558), which the processor serves. GitHub #815: the drafter that runs,
/// in `speculation` ([`flash_next_speculation_text`]), and what it takes
/// ([`DrafterBytes`], and the plan's `drafter_round` line). #843, #861 (ADR
/// 0063): what the load made of its context ([`crate::adaptation::ExpertContext`]):
/// the context configured and the one kept, `vram.context_priority` and
/// the settings it was ignored beside (empty when none), the context step
/// it took in `adapted` as `ignis.runtime.vram_plan` spells it (empty when it
/// adapted nothing), and the experts' bytes the plan leaves off the card.
/// #842 (story 23): the routed experts' format and their bytes in it
/// ([`PlannedExperts`]), `expert_format` and `expert_bytes`.
/// GitHub #857: the expert cache's fixed part and LRU and the expert pool
/// beside them, the context's `expert_split` ([`ExpertSplitLine`]). GitHub
/// #923: whether the cache is below its floor, `expert_cache_below_floor`.
/// GitHub #943: the INT8 copies of Qwen4-35B-A3B's hyper-connection mixes,
/// `trellis_dense_bytes` (the plan's `trellis_dense` line; 0 unless they
/// read the prompt INT8 by INT8).
#[allow(clippy::too_many_arguments)]
pub fn log_flash_next_plan(
    family: ignis_core::compute::ModelFamily, plan: &ignis_core::VramPlan, expected_hit_rate: f64, lanes: u32, speculation: &str,
    drafter: DrafterBytes, experts: PlannedExperts, start: ignis_runtime::PlanStart, vision: Option<ignis_core::Vision>,
    context: &crate::adaptation::ExpertContext,
) {
    let lines = plan.lines;
    let adapted = crate::adaptation::steps_text(&context.adapted);
    let expert_split = context.expert_split;
    // hotpath-lint-allow: one line per model load.
    tracing::info!(
        name: "ignis.runtime.flash_next_plan",
        model = family.model_id(),
        budget_bytes = plan.budget_bytes,
        weights_bytes = lines.weights,
        cuda_context_bytes = lines.cuda_context,
        cuda_context_source = start.context.source.as_str(),
        program_bytes = lines.workspace + lines.sampling + lines.decode_graph,
        pool_bytes = plan.kv_pool_bytes + lines.lane_state + lines.hq_residual_window,
        kv_pool_policy = plan.kv_pool_policy.as_str(),
        kv_pool_pages = plan.kv_page_count,
        kv_pool_tokens = plan.kv_token_capacity(),
        kv_pool_bytes = plan.kv_pool_bytes,
        retained_device_bytes = lines.retained_slots,
        residency_fixed_bytes = plan.residency_bytes,
        prefill_staging_bytes = plan.staging_ring_bytes,
        expert_format = experts.format.as_str(),
        expert_bytes = experts.bytes,
        expert_cache_bytes = plan.expert_cache_bytes,
        expert_split = %expert_split.split,
        expert_fixed_bytes = expert_split.fixed_bytes,
        expert_lru_planned_bytes = expert_split.lru_bytes,
        expert_pool_bytes = expert_split.expert_pool_bytes,
        expert_cache_below_floor = context.expert_cache_below_floor,
        expected_hit_rate,
        oversubscribed = plan.oversubscribed,
        lanes,
        verify_round_bytes = lines.verify_round,
        trellis_dense_bytes = lines.trellis_dense,
        draft_length_graphs_bytes = lines.draft_length_graphs,
        prefill_graphs_bytes = lines.prefill_graphs,
        speculation,
        drafter_weights_bytes = drafter.weights,
        drafter_window_bytes = drafter.window,
        drafter_round_bytes = lines.drafter_round,
        process_held_bytes = start.held.bytes,
        process_held_source = start.held.source.as_str(),
        vision_residency = vision.map(|vision| vision.residency().as_str()),
        vision_item_max_tokens = vision.map_or(0, |vision| vision.item_max_tokens()),
        media_embedding_bytes = lines.media_embedding,
        max_context_configured = context.configured,
        max_context = context.kept,
        context_priority = context.priority,
        context_priority_ignored = context.priority_ignored.unwrap_or(""),
        experts_offloaded_bytes = context.experts_offloaded_bytes,
        adapted = %adapted,
        "{} vram plan",
        program_model(family)
    );
}

/// The expert cache's split as a load's plan and host plan name it (GitHub
/// #857): the field that decided it, the fixed part's bytes (the pinned hot
/// set, no copy in the expert pool), the LRU's, and the expert pool's.
/// A device-only load holds every expert in its slot for its life with no
/// pool (ADR 0054): its whole cache is fixed, it has no LRU, and the field
/// moves nothing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExpertSplitLine {
    pub split: ignis_core::residency::ExpertSplit,
    pub fixed_bytes: u64,
    pub lru_bytes: u64,
    pub expert_pool_bytes: u64,
}

impl ExpertSplitLine {
    /// The line of a load whose class pools `cache` hold `fixed` beside their
    /// LRU, as `split` asked, and an expert pool of `expert_pool_bytes`.
    pub fn of(
        split: ignis_core::residency::ExpertSplit,
        cache: &ignis_core::residency::ExpertCachePlan,
        fixed: &ignis_core::residency::PinnedExperts,
        expert_pool_bytes: u64,
        device_only: bool,
    ) -> Self {
        if device_only {
            return Self { split, fixed_bytes: cache.pooled_bytes(), lru_bytes: 0, expert_pool_bytes: 0 };
        }
        Self { split, fixed_bytes: fixed.bytes, lru_bytes: cache.lru_bytes(fixed), expert_pool_bytes }
    }
}

/// Whether a load logs `ignis.runtime.flash_next_pinned_experts` (GitHub
/// #857): where a pinned hot set's bytes were asked, whatever it pinned (none
/// on a device-only load, which it says), and where the LRU's split fixed
/// some; an LRU that took the whole cache, or a device-only load, is as quiet
/// as a load that fixes none.
pub fn logs_pinned_experts(split: ignis_core::residency::ExpertSplit, pinned: &ignis_core::residency::PinnedExperts) -> bool {
    match split {
        ignis_core::residency::ExpertSplit::Fixed(bytes) => bytes > 0,
        ignis_core::residency::ExpertSplit::Lru(_) => !pinned.is_empty(),
    }
}

/// `ignis.runtime.flash_next_pinned_experts` (GitHub #329 item 12, #857): a load
/// whose split fixes a part (`--vram-pinned-expert-bytes` or
/// `--vram-expert-lru-bytes`) says what it pinned -- the bytes the host pool
/// no longer holds, the experts and projections, per class, and the LRU's
/// slots left around them -- or, on a device-only load, that it pinned
/// nothing, its pool being 0 already. `pinned_expert_budget_bytes` is the
/// pinned hot set's bytes asked, 0 when the LRU's decided the split.
pub fn log_flash_next_pinned_experts(
    split: ignis_core::residency::ExpertSplit, pinned: &ignis_core::residency::PinnedExperts,
    cache: &ignis_core::residency::ExpertCachePlan, device_only: bool,
) {
    let budget_bytes = split.pinned_budget();
    use ignis_core::residency::KClass;
    let lru = pinned.lru_capacity(cache.capacity());
    let per_class = |slots: &[u32; KClass::COUNT]| {
        cache.classes.classes().iter().map(|c| format!("{} {}", c.as_str(), slots[c.index()])).collect::<Vec<_>>().join(", ")
    };
    // hotpath-lint-allow: one line per model load.
    tracing::info!(
        name: "ignis.runtime.flash_next_pinned_experts",
        expert_split = %split,
        pinned_expert_budget_bytes = budget_bytes,
        pinned_bytes = pinned.bytes,
        pinned_experts = pinned.experts(),
        pinned_projections = pinned.projections.len(),
        pinned_per_class = %per_class(&pinned.per_class),
        lru_slots_per_class = %per_class(&lru),
        device_only,
        "flash-next pinned experts"
    );
}

/// `ignis.runtime.flash_next_expert_rebalance`: whether a Flash-Next load's
/// expert cache follows the decode traffic across its class pools, and with
/// what settings (`--vram-expert-rebalance*`; the class minimum is the
/// load's widest decode step). `off` on a load that keeps the split made at
/// load: asked off, or a card that holds every expert.
pub fn log_flash_next_expert_rebalance(settings: Option<ignis_core::residency::Rebalance>) {
    let r = settings.unwrap_or(ignis_core::residency::Rebalance {
        period_rounds: 0,
        extent_bytes: 0,
        ratio_permille: 0,
        min_gain_permille: 0,
        min_slots: 0,
    });
    // hotpath-lint-allow: one line per model load.
    tracing::info!(
        name: "ignis.runtime.flash_next_expert_rebalance",
        rebalance = if settings.is_some() { "on" } else { "off" },
        period_rounds = r.period_rounds,
        extent_bytes = r.extent_bytes,
        ratio_permille = r.ratio_permille,
        min_gain_permille = r.min_gain_permille,
        min_slots = r.min_slots,
        "flash-next expert cache rebalancing"
    );
}

/// `ignis.runtime.flash_next_expert_lend`: whether a Flash-Next load lends its
/// staging ring to the expert cache between prefills, after how many quiet
/// decode rounds, and as how many LRU slots per K class (`lent_bytes` of the
/// ring's `ring_bytes`, cut into extents of `extent_bytes`). `off` on a load
/// that keeps the ring for prefills: asked off, or a card that holds every
/// expert and has no ring. The plan's lines are the same either way.
pub fn log_flash_next_expert_lend(
    settings: Option<ignis_core::residency::ExpertLend>,
    lend: Option<ignis_core::residency::Lend>,
    catalog: &ignis_core::residency::ExpertCatalog,
    ring_bytes: u64,
) {
    use ignis_core::residency::KClass;
    let lent = lend.unwrap_or_default();
    let on = settings.is_some() && lend.is_some();
    let (after_rounds, extent_bytes) = settings.filter(|_| on).map_or((0, 0), |s| (s.after_rounds, s.extent_bytes));
    let per_class = |slots: &[u32; KClass::COUNT]| {
        catalog.classes().iter().map(|c| format!("{} {}", c.as_str(), slots[c.index()])).collect::<Vec<_>>().join(", ")
    };
    // hotpath-lint-allow: one line per model load.
    tracing::info!(
        name: "ignis.runtime.flash_next_expert_lend",
        lend = if on { "on" } else { "off" },
        after_rounds,
        extent_bytes,
        ring_bytes,
        lent_bytes = lent.bytes(catalog),
        lent_slots_per_class = %per_class(&lent.slots),
        "flash-next staging ring lent to the expert cache"
    );
}

/// Whether an expert model's plan keeps the solo read's loan (GitHub #934,
/// ADR 0113), whose program buffers at the chunk take `narrow_bytes`: where
/// `request`, its workspace those buffers, offloads the experts (it places
/// the staging ring the loan is lent beside), and the request's workspace is
/// then those buffers; elsewhere it keeps the solo width's buffers, planned
/// for the whole load as before. What Qwen4-35B-A3B's `auto` solo width
/// widens on (GitHub #935): a plan that keeps it.
pub fn plan_keeps_solo_loan(request: &mut ignis_core::VramRequest<'_>, narrow_bytes: u64) -> bool {
    let wide = request.lines.workspace;
    request.lines.workspace = narrow_bytes;
    let offloaded = ignis_core::plan_vram(request).is_ok_and(|vram| vram.staging_ring_bytes > 0);
    if !offloaded {
        request.lines.workspace = wide;
    }
    offloaded
}

/// Whether the expert cache a plan at a solo width left (`expert_cache_bytes`,
/// beside its staging ring of `staging_ring_bytes`) holds the solo read's loan
/// of `options` in the load's own split (GitHub #946,
/// [`ignis_core::flash_next::residency_pools`]): its pools less the loan still
/// split with every class its widest decode step, and hold the fixed part of a
/// load without the loan with each class's selection of that step beside it,
/// the loan's slots giving each class back that step (GitHub #1016, ADR
/// 0113, [`ignis_core::residency::solo_loan_pools`]). Where they do not, the load at that
/// width is refused there, so `auto` keeps a narrower width instead, down to
/// the prefill chunk, and never refuses a load a narrower width starts.
#[cfg(feature = "cuda")]
pub fn pools_hold_solo_loan(
    options: &ignis_core::flash_next::EngineOptions,
    expert_cache_bytes: u64,
    staging_ring_bytes: u64,
    catalog: &ignis_core::residency::ExpertCatalog,
    traffic: &ignis_core::residency::ExpertTraffic,
) -> bool {
    let options =
        ignis_core::flash_next::EngineOptions { expert_cache_bytes, planned_staging_ring_bytes: staging_ring_bytes, ..options.clone() };
    ignis_core::flash_next::residency_pools(&options, catalog, traffic).is_ok()
}

/// `ignis.runtime.solo_loan` (GitHub #934, ADR 0113): where an offloaded
/// expert model's solo read takes the scratch its solo width adds -- on (`on`)
/// the bytes lent to the expert cache with the staging ring between solo
/// reads, all of them from the cache's LRU slots and none from the KV pool's
/// free pages, and the program's buffers at the chunk; off, the scratch at
/// the solo width the plan reserves for the whole load, as before (a solo
/// width no wider than the chunk, a load that does not lend or holds every
/// expert, or `IGNIS_SOLO_LOAN=0`).
/// `loan` is the program's buffers at the chunk and the loan, in bytes.
pub fn log_flash_next_solo_loan(prefill_chunk: u32, solo_width: u32, loan: Option<(u64, u64)>) {
    let (narrow_bytes, lent_bytes) = loan.unwrap_or((0, 0));
    // hotpath-lint-allow: one line per model load.
    tracing::info!(
        name: "ignis.runtime.solo_loan",
        solo_loan = if loan.is_some() { "on" } else { "off" },
        prefill_chunk,
        solo_width,
        narrow_bytes,
        lent_bytes,
        from_lru_bytes = lent_bytes,
        from_kv_pages_bytes = 0u64,
        "the solo read's scratch, lent to the expert cache between solo reads"
    );
}

/// `ignis.runtime.expert_cache_below_floor` (ADR 0045): the WARN an offloaded
/// expert model's load emits when `--vram-allow-expert-cache-below-floor`,
/// on by default (GitHub #923), started it with an expert cache below
/// `floor_bytes`, its family's (GitHub #857) -- the cache, the floor, what
/// was measured below it, and the knobs that would lift it. Qwen4-35B-A3B
/// wrote slower in proportion to the bytes its cache lacked, with no cliff
/// (GitHub #863); Flash-Next's floor was never measured, which the warning
/// says. Nothing for a cache at or above the floor.
pub fn warn_expert_cache_below_floor(
    cache: &ignis_core::residency::ExpertCachePlan, floor_bytes: u64, family: ignis_core::compute::ModelFamily,
) {
    if !cache.below_floor {
        return;
    }
    let not_measured = if matches!(family, ignis_core::compute::ModelFamily::FlashNext) {
        "; Flash-Next's floor is not measured"
    } else {
        ""
    };
    // hotpath-lint-allow: one line per model load.
    tracing::warn!(
        name: "ignis.runtime.expert_cache_below_floor",
        expert_cache_bytes = cache.cache_bytes,
        floor_bytes,
        expected_hit_rate = cache.expected_hit_rate,
        knobs = "a smaller --vram-kv-pool-bytes, --model-prefill-chunk or --vram-headroom-bytes, fewer --reuse-retained-device, \
                 or --spec-backend off; --vram-expert-cache-floor-bytes names the floor",
        "the expert cache gets {} bytes, below its {}-byte floor: writing slows roughly in proportion to the bytes the cache lacks{}",
        cache.cache_bytes,
        floor_bytes,
        not_measured
    );
}

/// The leaf the operator's [`EngineShape`] is loaded as: the last step
/// before a device exists, and the whole of what `ignis-runtime` is told
/// about the operator's flags.
///
/// Separate from [`cuda_scheduler`] because it is the only link in the chain
/// from a flag to a blob's identity that needs no card — `Config` reaches
/// `EngineShape` by [`From`], `EngineShape` reaches the leaf here, and
/// [`ignis_runtime::CudaLeafConfig::blob_identity`] decides which of *these*
/// fields the identity is made of (GitHub #189). Leaving this inline in
/// `cuda_scheduler` would put a field-by-field copy behind a GPU.
///
/// `kv_pool_bytes` is the pool's payload budget as the VRAM plan resolved it
/// (GitHub #210): the operator's `--vram-kv-pool-bytes`, or the rest of the
/// budget, which only a device can say.
#[cfg(feature = "cuda")]
fn leaf_config_for_shape(shape: EngineShape, kv_pool_bytes: u64) -> ignis_runtime::CudaLeafConfig {
    ignis_runtime::CudaLeafConfig {
        max_context_tokens: shape.max_context,
        kv_format: shape.kv_format,
        kv_pool_bytes,
        // GitHub #336: the pool's slots and the model's widest round.
        slot_count: shape.decode_lanes_for(ignis_core::compute::ModelFamily::Qwen38_27b),
        // GitHub #489: the scratch serves the wider width; the scheduler
        // narrows to the prefill chunk while a lane is decode-ready.
        prefill_chunk_tokens: shape.solo_width(),
        speculation: shape.speculation,
        vision: shape.vision,
        rope_scaling: shape.rope_scaling,
        prefill_attention: shape.prefill_attention,
        prefill_linear: shape.prefill_linear,
        retained_device_slots: shape.retained_device_slots,
        retained_host_slots: shape.retained_host_slots,
        ..ignis_runtime::CudaLeafConfig::default()
    }
}

/// Build the server's real GPU-backed scheduler (GitHub #61 / P1-25):
/// open a second [`ignis_artifact::Reader`] over `artifact_path` (the
/// caller already verified the container through the loader path — this
/// read is for the device-materialization + model-load path, which needs
/// the reader kept alive, not just the frontend set it returned),
/// materialize the text-scope weights on the device, and wrap the loaded
/// model behind the production [`ignis_runtime::CudaLeaf`].
///
/// GitHub #210 (ADR 0030): before the first large allocation, the load lays
/// every reservation out inside the VRAM budget, logs the plan, and refuses
/// the start when it does not fit; after the load it checks the leaf holds
/// what the plan laid out.
#[cfg(feature = "cuda")]
pub fn cuda_scheduler(
    artifact_path: &std::path::Path,
    model_id: String,
    eos: TokenId,
    shape: EngineShape,
) -> Result<(ConcreteScheduler, crate::metrics::LoadReservations), String> {
    cuda_scheduler_with_thinking_close(artifact_path, model_id, eos, shape, None, &Default::default())
}

/// [`cuda_scheduler`], with the model's close sequence the thinking budget
/// forces (2026-09-24, `ignis_core::thinking_budget`); `None` leaves every
/// budget inert.
#[cfg(feature = "cuda")]
pub fn cuda_scheduler_with_thinking_close(
    artifact_path: &std::path::Path,
    model_id: String,
    eos: TokenId,
    shape: EngineShape,
    thinking_close: Option<Arc<ignis_core::thinking_budget::ThinkingClose>>,
    kv_disk_location: &ignis_core::ngram_cache::CacheLocation,
) -> Result<(ConcreteScheduler, crate::metrics::LoadReservations), String> {
    qwen27b_load(artifact_path, model_id, eos, shape, thinking_close, kv_disk_location)
        .map(|(scheduler, reserved, _, _)| (scheduler, reserved))
        .map_err(|e| e.to_string())
}

/// GitHub #341: what a wider prefill chunk's workspace takes from the KV pool, if anything.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn workspace_saving(workspace: u64, default_workspace: u64) -> Option<u64> {
    (workspace > default_workspace).then(|| workspace - default_workspace)
}

/// The 27B's binder scope for `shape` (GitHub #177, #341): the drafter and
/// the vision tower when asked for, and how the exception tensors are held.
#[cfg(feature = "cuda")]
pub(crate) fn model_scope_27b(shape: &EngineShape) -> ignis_artifact::ModelScope {
    ignis_core::model_load::model_scope(shape.speculation, shape.vision, shape.exception_weights)
}

/// The pages a 27B load of `shape` with `slot_count` lanes keeps back from
/// admission beside the scheduler's ledger (GitHub #622) and its VRAM plan
/// holds beside its floor (GitHub #623): on the MTP head's pool, where every
/// holder of a frontier keeps its own copy of the frontier's last page, one a
/// lane and one a retained slot; none on any other.
///
/// Why that bounds the leaf: the ledger charges a prefix its whole pages and
/// each holder the pages past them, as on every pool. What the leaf holds
/// beyond that is one copy per holder of a prefix's last page or of a
/// checkpoint's page on a page boundary. A live sequence holds at most one
/// copy (the one frontier it continues from), and a lane holds one live
/// sequence; a retained slot holds one image, a prefix's or a checkpoint's,
/// with at most one copy, gone with it; the prefix's own last page, as
/// charged, covers one holder's. So the leaf holds at most the ledger plus
/// `slot_count + retained` pages, and a ledger admission keeps within the
/// pool less those never asks the leaf for a page it does not have.
#[cfg(feature = "cuda")]
fn holder_pages_27b(shape: &EngineShape, slot_count: u32) -> u32 {
    ignis_core::seq::holder_page_reserve(
        &ignis_core::compute::ModelConfig::qwen38_27b(),
        shape.speculation.map(|s| s.backend()),
        slot_count,
        shape.retained_slots(),
    )
}

/// A scope the binder bound, with its plan and handles.
#[cfg(feature = "cuda")]
struct BoundScope {
    scope: ignis_artifact::ModelScope,
    plan: ignis_artifact::MaterializationPlan,
    handles: Vec<ignis_artifact::ObjectHandle>,
}

/// Where `bound` holds `scope`, if it does.
#[cfg(feature = "cuda")]
fn bound_index(bound: &[BoundScope], scope: ignis_artifact::ModelScope) -> Option<usize> {
    bound.iter().position(|bound| bound.scope == scope)
}

/// The binder's plan and handles for `scope`, bound the first time a load
/// asks for it: adaptation plans at a second scope only when it drops the
/// shortlist head (ADR 0063), which is bound beside the full one.
#[cfg(feature = "cuda")]
fn bound_scope<'a>(
    reader: &ignis_artifact::Reader,
    bound: &'a mut Vec<BoundScope>,
    scope: ignis_artifact::ModelScope,
) -> Result<&'a BoundScope, String> {
    let index = match bound_index(bound, scope) {
        Some(index) => index,
        None => {
            let (plan, handles) =
                ignis_artifact::bind_model_scope_27b_with(reader, scope).map_err(|e| format!("bind model scope: {e}"))?;
            bound.push(BoundScope { scope, plan, handles });
            bound.len() - 1
        }
    };
    Ok(&bound[index])
}

/// [`cuda_scheduler_with_thinking_close`], with a host plan's refusal kept
/// whole ([`Qwen27bLoadError::HostPlan`], ADR 0062), and the VRAM plan's
/// ([`Qwen27bLoadError::VramPlan`]): the server's load reads them, and a GPU
/// test reads a plan's deficit from the second. Beside the scheduler and its
/// reservations, the shape the load runs: `shape` at the values its
/// adaptation kept (ADR 0063) -- `shape` itself when the plan fit as
/// configured -- and the adaptations that got there, in order (none when it
/// fit), which `GET /v1/models` reports (#340).
#[cfg(feature = "cuda")]
pub fn qwen27b_load(
    artifact_path: &std::path::Path,
    model_id: String,
    eos: TokenId,
    shape: EngineShape,
    thinking_close: Option<Arc<ignis_core::thinking_budget::ThinkingClose>>,
    kv_disk_location: &ignis_core::ngram_cache::CacheLocation,
) -> Result<(ConcreteScheduler, crate::metrics::LoadReservations, EngineShape, Vec<crate::adaptation::AdaptStep>), Qwen27bLoadError> {
    // A load with no configuration says no speed options (`LoadReservations::speed_options`).
    let said = crate::config::speed_options::SpeedOptions::default();
    qwen27b_load_with_speed_options(artifact_path, model_id, eos, shape, thinking_close, kv_disk_location, said)
}

/// [`qwen27b_load`], its reservations carrying `speed_options`, the speed
/// options the load said (GitHub #886): the server's load passes the ones
/// its configuration gives (`load::prepare_model`).
#[cfg(feature = "cuda")]
pub(crate) fn qwen27b_load_with_speed_options(
    artifact_path: &std::path::Path,
    model_id: String,
    eos: TokenId,
    shape: EngineShape,
    thinking_close: Option<Arc<ignis_core::thinking_budget::ThinkingClose>>,
    kv_disk_location: &ignis_core::ngram_cache::CacheLocation,
    speed_options: crate::config::speed_options::SpeedOptions,
) -> Result<(ConcreteScheduler, crate::metrics::LoadReservations, EngineShape, Vec<crate::adaptation::AdaptStep>), Qwen27bLoadError> {
    use crate::adaptation::{AdaptError, Planned};
    use ignis_artifact::{CudaDevice, Reader, materialize};
    use ignis_runtime::{CudaLeaf, KV_PAGE_TOKENS};

    let reader = Reader::open(artifact_path).map_err(|e| format!("open artifact: {e}"))?;
    // GitHub #210: what is free before this process holds anything, as NVML
    // (and so nvidia-smi and Task Manager) reports it, read before the context
    // exists; the context is a plan line. Not `cudaMemGetInfo`, which on
    // Windows ignores the caller's context and reads ~400 MiB optimistic.
    // GitHub #324: on a later load the context exists, and what the process
    // still holds is added back. GitHub #604: the device made here is the
    // process's first on a cold start, and the context it makes is measured;
    // the plan's `cuda_context` line is that figure.
    let (start, mut device) = ignis_runtime::plan_start(ignis_core::compute::ModelFamily::Qwen38_27b)?;
    let free_at_start_bytes = start.free_at_start_bytes;
    // ADR 0063: the plan at the shape's values, and when it refuses them
    // below its minimum, at each adaptation's in turn -- the leaf's lines
    // planned again at the attempt's context (the hq prompt planes, the rope
    // table), lanes and head, before anything is allocated.
    // P5-02 (GitHub #150) / GitHub #177: the drafter's and the vision tower's
    // objects are bound and uploaded only when the operator asked for them;
    // otherwise the plan is the text scope's alone, as before.
    let mut bound = Vec::new();
    // GitHub #489: the solo width first, at the shape's values (ADR 0063).
    let solo = shape.solo_widths(ignis_core::compute::ModelFamily::Qwen38_27b);
    let adapted = crate::adaptation::adapt_solo(shape.adaptation_start(), &solo, shape.adaptable, shape.adapt_ladder, |attempt| {
        let shape = shape.at(attempt);
        let BoundScope { plan, handles, .. } = bound_scope(&reader, &mut bound, model_scope_27b(&shape))?;
        let planning = leaf_config_for_shape(shape, 0);
        let reservations = planning.plan_reservations(&reader, plan, handles)?;
        // Asked once where its error can surface: the plan below reads a
        // pool the leaf refuses to plan as one that never fits.
        planning.kv_pool_arena_bytes(1)?;
        let kv_arena_bytes = |pages: u32| planning.kv_pool_arena_bytes(pages).unwrap_or(u64::MAX);
        let planned = ignis_core::plan_vram(&ignis_core::VramRequest {
            mode: shape.vram,
            free_at_start_bytes,
            lines: vram_lines(plan.device_capacity_bytes, start.context.bytes, reservations.reserved),
            // GitHub #619: the pool's geometry under the load's drafter.
            kv_page_bytes: shape.kv_format.page_bytes(planning.kv_geometry()),
            max_context_tokens: shape.max_context,
            // Every retained slot keeps one tail page, whichever kind it is.
            retained_slots: shape.retained_slots(),
            // GitHub #623: and the pages admission keeps back for the MTP
            // head's holders (below), so it still holds one context.
            holder_pages: holder_pages_27b(&shape, planning.slot_count),
            kv_pool: shape.kv_pool,
            // ADR 0045: every weight is a line, so the pool takes the rest.
            residency: ignis_core::Residency::Resident,
            // GitHub #243: only so a refusal names the knob the operator set,
            // and (GitHub #415) only where the pool is a VRAM line.
            embedding_pool_named: shape.vision.is_some_and(|v| {
                v.residency() == ignis_core::VisionResidency::Device
                    && v.requested_pool_bytes() != ignis_core::vision::DEFAULT_EMBEDDING_POOL_BYTES
            }),
            kv_arena_bytes: &kv_arena_bytes,
            // Windows WDDM pages an oversubscribed device allocation to system
            // RAM; elsewhere it fails.
            can_page: cfg!(windows),
        });
        Ok::<_, String>(match planned {
            Ok(vram) => Planned::Fits { kv_tokens: vram.kv_token_capacity(), plan: (vram, reservations) },
            Err(refusal) => Planned::Unfit(refusal),
        })
    })
    .map_err(|error| match error {
        AdaptError::Refused(refused) => Qwen27bLoadError::VramPlan(refused),
        AdaptError::Failed(error) => Qwen27bLoadError::Other(error),
    })?;
    let shape = shape.at(adapted.attempt);
    let (vram, reservations) = adapted.plan;
    let geometry = leaf_config_for_shape(shape, 0).kv_geometry();
    let index = bound_index(&bound, model_scope_27b(&shape)).expect("the kept plan's scope is bound");
    let BoundScope { plan, handles, .. } = bound.swap_remove(index);
    // Only where the scratch is the prefill chunk's: a wider solo width is
    // one the plan held with nothing adapted, or one the operator named
    // (GitHub #489), and narrowing the chunk alone would free nothing.
    if shape.prefill_chunk > ignis_runtime::DEFAULT_PREFILL_CHUNK && shape.solo_width() == shape.prefill_chunk {
        let narrow = EngineShape {
            prefill_chunk: ignis_runtime::DEFAULT_PREFILL_CHUNK,
            prefill_chunk_solo: crate::config::SoloWidth::Auto,
            ..shape
        };
        let narrow = leaf_config_for_shape(narrow, 0).plan_reservations(&reader, &plan, &handles)?;
        if let Some(bytes) = workspace_saving(reservations.reserved.workspace, narrow.reserved.workspace) {
            // hotpath-lint-allow: one line per model load.
            tracing::info!(
                name: "ignis.runtime.prefill_chunk_hint",
                prefill_chunk = shape.prefill_chunk,
                freed_bytes = bytes,
                freed_tokens = bytes / shape.kv_format.page_bytes(geometry) * 64,
                "--model-prefill-chunk {} frees VRAM for the KV pool", ignis_runtime::DEFAULT_PREFILL_CHUNK
            );
        }
    }
    log_vram_plan(
        &vram,
        RetainedSlotsPlan {
            device_slots: shape.retained_device_slots,
            host_slots: shape.retained_host_slots,
            host_bytes: reservations.retained_host_bytes,
        },
        start,
        &adapted.steps,
        shape.vision.map(|v| v.residency()),
    );
    // ADR 0062: the host plan, measured before the first pinned allocation
    // (the token embedding's, at materialization): the table, KV-disk's
    // staging, the host retained slots and the KV-RAM arena must leave the
    // margin, or the start is refused naming the line that crosses it, as
    // Flash-Next's is. A host whose available memory cannot be read starts
    // unplanned, as Flash-Next does. ADR 0075: under the `host` vision
    // residency the tower shares the table's mapped allocation and the
    // embedding pool takes one of its own (GitHub #415), each on a line of its
    // own, and a start that cannot pin them is refused, never moved to the
    // device.
    let mut host_planned = None;
    if let Some(available) = ignis_core::residency::available_physical_bytes() {
        let tower_bytes = ignis_artifact::vision_host_mapped_bytes(&reader, &plan);
        let request = qwen27b_host_request(
            available,
            plan.host_mapped_capacity_bytes - tower_bytes,
            tower_bytes,
            reservations.retained_host_bytes,
            &shape,
        );
        let vision = shape.vision.map(|v| v.residency());
        let host = ignis_core::residency::plan_host(&request).map_err(|refusal| {
            log_qwen27b_host_plan_refused(&refusal, vision);
            Qwen27bLoadError::HostPlan(refusal)
        })?;
        log_qwen27b_host_plan(&request, &host, &shape, vision);
        host_planned = Some((request, host.total_bytes));
    }

    let artifact = materialize(&reader, &plan, &mut device, None).map_err(|e| match &host_planned {
        Some((request, planned_bytes)) => qwen27b_pin_refused(&e.to_string(), request, *planned_bytes),
        None => format!("materialize weights: {e}"),
    })?;

    let leaf_config = leaf_config_for_shape(shape, vram.kv_budget_bytes(shape.kv_format, geometry));

    // Match the scheduler's KV admission accounting to the pool the leaf
    // actually built. Both sides read the page count from the *same*
    // `kv_pool_plan` call — one byte budget, one format, one derived page
    // count — so growing the configured context (or the pool, or changing
    // the format) can never let admission promise capacity the GPU does not
    // have. The slot count is the load's decode lanes (GitHub #336), and the
    // scheduler below is handed the same number.
    let expected_pages = leaf_config
        .kv_pool_plan()
        .map_err(|e| e.to_string())?
        .page_count;

    // GitHub #687, #700: the lanes and the speculation the leaf builds, by
    // which the process keeps state once the load is torn down; GitHub #714:
    // and the mixed graphs it planned, whose pages the driver keeps too.
    let state_load = ignis_runtime::Qwen27bLoad {
        lanes: leaf_config.slot_count,
        speculation: leaf_config.speculation,
        mixed_graphs: reservations.reserved.mixed_graphs,
    };
    // GitHub #213: the whole KV-RAM tier, pinned once here and held for the
    // life of the load — the same figure the scheduler's host tier budgets in
    // bytes, so the ledger and the arena describe one region. A size the host
    // cannot page-lock refuses the start rather than surfacing as a spill
    // that quietly never happens.
    let leaf = CudaLeaf::new(device, reader, artifact, handles, leaf_config)
        .with_kv_ram_arena(shape.host_pool_bytes)?;
    let model = Arc::new(Model::load(Arc::new(leaf)).map_err(|e| format!("model load: {e:?}"))?);
    ignis_runtime::note_qwen27b_loaded(state_load);

    // GitHub #98 (P3-02): do not just trust that formula — ask the leaf
    // what it actually built (`ignis_seq_pool_stats`, surfaced through
    // `RuntimeStats::kv_page_count`/`kv_page_bytes`), refuse to start on a
    // disagreement, and hand the admission machine the real, leaf-verified
    // pool's own page count rather than the formula's guess.
    let stats = model.stats().map_err(|e| format!("runtime stats: {e:?}"))?;
    let kv_pool = ignis_core::kv::verified_kv_pool(
        expected_pages,
        ignis_core::kv::LeafPoolGeometry {
            page_count: stats.kv_page_count,
            page_bytes: stats.kv_page_bytes,
        },
    )
    .map_err(|e| e.to_string())?;
    let capacity_pages = kv_pool.block_count() as u32;
    // GitHub #622: admission keeps back the pages an MTP pool's holders copy
    // past the ledger -- none under any other drafter. The plan held them
    // beside its floor (GitHub #623), so admission still holds one context
    // and the retained slots' pages.
    let the_27bs_config = ignis_core::compute::ModelConfig::qwen38_27b();
    let drafter = shape.speculation.map(|s| s.backend());
    let admission_pages = capacity_pages.saturating_sub(holder_pages_27b(&shape, leaf_config.slot_count));

    // GitHub #210: the same for every reservation the plan laid out -- the
    // leaf's buffers, read back, must be the plan's lines, or the plan no
    // longer describes what this process holds.
    stats.reserved.check_planned(reservations.reserved, vram.kv_pool_bytes)?;
    // What NVML says the load took, beside what the plan said it would
    // (GitHub #210): every line, the retained slots included -- since GitHub
    // #215 serving allocates nothing more. The delta also moves with anything
    // else on the card.
    if let Ok((free_after_load_bytes, _)) = CudaDevice::nvml_memory(0) {
        // hotpath-lint-allow: one line per model load.
        tracing::info!(
            name: "ignis.runtime.vram_loaded",
            allocated_at_load_bytes = vram.total_bytes,
            free_memory_delta_bytes = free_at_start_bytes.saturating_sub(free_after_load_bytes),
            free_after_load_bytes,
            "vram loaded"
        );
    }

    let family = ignis_core::compute::ModelFamily::Qwen38_27b;
    let kv_disk = KvDiskLoad {
        artifact_path,
        model_id: &model_id,
        location: kv_disk_location,
        bytes: shape.kv_disk_bytes_for(family),
        rope_scaling: shape.rope_scaling,
        gate: Default::default(),
        restore_floor_tokens: shape.kv_disk_restore_floor_for(family),
        pace: shape.transfer_pace.unwrap_or_else(|| ignis_runtime::TransferPace::for_family(family)),
    };
    // GitHub #336: the scheduler's lanes are the load's, as Flash-Next's are:
    // the pool's slots and the model's widest round.
    let (sched, kv_disk_bytes) = scheduler_with_kv_disk(
        SchedulerConfig {
            thinking_close,
            kv_holder_lag: ignis_core::seq::holder_lag(&the_27bs_config, drafter),
            prompt_keys_by_chunk: family.prompt_keys_by_chunk(),
            ..scheduler_config_for_shape(model_id.clone(), shape, KV_PAGE_TOKENS, admission_pages, leaf_config.slot_count)
        },
        model,
        eos,
        kv_disk,
    )?;
    // GitHub #216 (ADR 0030): the plan was a value this
    // function built, read once and dropped. What it reserved outlives it
    // now, so an operator can read it off `/metrics` instead of off the one
    // log line the load wrote. The retained slot count is the scheduler's
    // own, not the flags': prompt reuse off hands out none whatever
    // `--reuse-retained-device` and `--reuse-retained-host` said.
    let reserved = crate::metrics::LoadReservations {
        lines: vram.lines,
        budget_bytes: vram.budget_bytes,
        kv_pool_pages: capacity_pages,
        kv_page_bytes: stats.kv_page_bytes,
        residency_bytes: 0,
        expert_cache_bytes: 0,
        condition_budget_bytes: 0,
        kv_ram_arena_bytes: shape.host_pool_bytes,
        retained_slots: sched.retained_slot_count(),
        retained_host_slots: shape.retained_host_slots,
        retained_host_bytes: reservations.retained_host_bytes,
        kv_disk_bytes,
        flash_next: None,
        // GitHub #685: the positions its rounds report, by its own window.
        draft_positions: shape.speculation.map_or(0, |s| s.draft_positions()),
        // GitHub #815: and the drafter it runs, for `/metrics` to name.
        drafter,
        drafter_file: None,
        // GitHub #886: the speed options the load said, from its configuration.
        speed_options,
    };
    Ok((sched, reserved, shape, adapted.steps))
}

/// GitHub #302: the scheduler for a Qwen3.8-Flash-Next artifact, over
/// [`ignis_runtime::FlashNextLeaf`]. The VRAM budget (`shape.vram`, as the
/// 27B's) holds the weights, the CUDA context, the program's reservations,
/// the sequence pool, residency's staging ring and tables; the expert cache
/// takes the rest and warns below its floor (spec flash-next/03; GitHub #923).
///
/// Prompt reuse and the KV-RAM tier are the 27B's (spec flash-next/05, ADR
/// 0029): the shape's `--reuse-prompt`, retained slots (host 8 and device 0
/// unless named, [`EngineShape::for_family`]) and `--reuse-kv-host-pool-bytes`
/// arena, which the leaf pins as its own. The retained slots are lines of
/// the pool (device) and of the host plan (host), the arena a host-plan
/// line; the scheduler's lanes are the load's decode lanes.
#[cfg(feature = "cuda")]
pub fn flash_next_scheduler(
    artifact_path: &std::path::Path,
    model_id: String,
    eos: TokenId,
    shape: EngineShape,
    thinking_close: Option<Arc<ignis_core::thinking_budget::ThinkingClose>>,
) -> Result<(ConcreteScheduler, crate::metrics::LoadReservations), String> {
    flash_next_scheduler_with_ngram_cache(
        artifact_path,
        model_id,
        eos,
        shape,
        thinking_close,
        Default::default(),
        &Default::default(),
    )
}

#[cfg(feature = "cuda")]
pub fn flash_next_scheduler_with_ngram_cache(
    artifact_path: &std::path::Path, model_id: String, eos: TokenId, shape: EngineShape,
    thinking_close: Option<Arc<ignis_core::thinking_budget::ThinkingClose>>,
    ngram_cache: ignis_core::ngram_cache::PersistenceOptions,
    kv_disk_location: &ignis_core::ngram_cache::CacheLocation,
) -> Result<(ConcreteScheduler, crate::metrics::LoadReservations), String> {
    // A load with no configuration says no speed options (`LoadReservations::speed_options`).
    let said = crate::config::speed_options::SpeedOptions::default();
    flash_next_load(artifact_path, model_id, eos, shape, thinking_close, ngram_cache, kv_disk_location, said)
        .map(|(scheduler, reserved, _, _)| (scheduler, reserved))
        .map_err(|e| e.to_string())
}

/// The options a Flash-Next load of `shape` runs with, but for what its
/// plans decide (the KV pool's pages, the expert cache, the n-gram hot
/// rows). Separate from [`flash_next_load`] for the same reason as
/// [`leaf_config_for_shape`]: the rotary table among them (ADR 0059) is the
/// one value the reservation plan, the leaf's load and KV-disk's identity
/// read, and a field left to `EngineOptions::default()` here would load the
/// linear table under a plan and a label that say otherwise.
#[cfg(feature = "cuda")]
fn flash_next_engine_options(
    shape: &EngineShape,
    lanes: u32,
    speculation: Option<ignis_core::speculation::FlashNextSpeculation>,
    ngram_cache: ignis_core::ngram_cache::PersistenceOptions,
    (prefill_dense_activations, prefill_hc_activations): (
        ignis_core::PrefillDenseActivations,
        ignis_core::PrefillHcActivations,
    ),
) -> ignis_core::flash_next::EngineOptions {
    ignis_core::flash_next::EngineOptions {
        ngram_cache,
        // GitHub #489: as the 27B's, the wider of the two widths.
        prefill_chunk_tokens: shape.solo_width(),
        max_context_tokens: shape.max_context,
        kv_format: shape.kv_format,
        decode_lanes: lanes,
        expert_split: shape.expert_split,
        rebalance: shape.expert_rebalance,
        lend: shape.expert_lend,
        capture_graphs: true,
        retained_device_slots: shape.retained_device_slots,
        retained_host_slots: shape.retained_host_slots,
        kv_ram_arena_bytes: shape.host_pool_bytes,
        speculation,
        rope_scaling: shape.rope_scaling,
        // GitHub #557: its embedding pool, and the companion's tower.
        vision: shape.vision,
        dense_six_bit: shape.dense_six_bit,
        // GitHub #880, #944: Qwen4-35B-A3B's prompt routes, made from the file
        // (`EngineShape::prompt_activations`; BF16 and none on every other model).
        prefill_dense_activations,
        prefill_hc_activations,
        // GitHub #949: Qwen4-35B-A3B's alone (`EngineOptions::for_model`); GitHub #951: the graphs' line.
        prefill_attention_pairs: shape.prefill_attention_pairs,
        prefill_graphs: shape.prefill_graphs,
        ..ignis_core::flash_next::EngineOptions::default()
    }
}

/// A Flash-Next program's load planned at one context (#843): the shape at
/// it, the options the leaf would load with, the sequence pool's plan and
/// the VRAM plan made from them.
#[cfg(feature = "cuda")]
struct FlashNextAtContext {
    shape: EngineShape,
    options: ignis_core::flash_next::EngineOptions,
    pool_plan: ignis_core::seq::IgnisSeqPoolPlan,
    vram: ignis_core::VramPlan,
}

#[cfg(feature = "cuda")]
impl std::borrow::Borrow<ignis_core::VramPlan> for FlashNextAtContext {
    fn borrow(&self) -> &ignis_core::VramPlan {
        &self.vram
    }
}

/// [`flash_next_scheduler_with_ngram_cache`], with a host plan's refusal
/// kept whole ([`FlashNextLoadError::HostPlan`]): the server's load reads it.
/// Beside the scheduler and what the load reserved, the shape it runs: with
/// vision (GitHub #557), at the item bound its encoder holds, and at the
/// context it kept, and what it made of its context (#843, #861, ADR 0063:
/// a context the profile or the default gave, lowered to pay its share of
/// the shortfall `vram.context_priority` gives it). Its reservations carry
/// `speed_options`, the speed options the load said (GitHub #886).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn flash_next_load(
    artifact_path: &std::path::Path, model_id: String, eos: TokenId, shape: EngineShape,
    thinking_close: Option<Arc<ignis_core::thinking_budget::ThinkingClose>>,
    ngram_cache: ignis_core::ngram_cache::PersistenceOptions,
    kv_disk_location: &ignis_core::ngram_cache::CacheLocation,
    speed_options: crate::config::speed_options::SpeedOptions,
) -> Result<(ConcreteScheduler, crate::metrics::LoadReservations, EngineShape, crate::adaptation::ExpertContext), FlashNextLoadError> {
    use crate::adaptation::{adapt_experts, ExpertPlanned};
    use ignis_artifact::flash_next::{self, FlashNextGeometry};
    use ignis_artifact::Reader;
    use ignis_core::compute::ModelConfig;
    use ignis_core::flash_next::{
        device_only, expert_traffic, plan_cache_request, residency_pools, PoolsRefused,
        LOOKAHEAD_WIDTH,
    };
    use ignis_core::residency::load::{catalog, host_expert_lines};
    use ignis_core::ngram_table::NgramTable;
    use ignis_core::residency::{
        available_physical_bytes, ngram_hot_rows_room, plan_expert_cache, plan_host, prefill_staging_ring_bytes,
        residency_table_bytes, HostPlanRequest,
    };
    use ignis_core::seq::SeqPool;
    use ignis_runtime::{FlashNextLeaf, KV_PAGE_TOKENS};

    // GitHub #804: the model is the artifact's, of those this program runs.
    let reader = Reader::open(artifact_path).map_err(|e| format!("open artifact: {e}"))?;
    let family = ignis_core::compute::ModelFamily::of_flash_next_program(&reader.identity().model_id)?;
    let shape = shape.for_family(family);
    // GitHub #946: `auto`'s width adapts span by span below the one the load keeps.
    let adaptive = shape.prefill_chunk_solo == crate::config::SoloWidth::Auto;
    let lanes = shape.decode_lanes_for(family);
    // As the 27B's load reads it (GitHub #210, #324), but for the 27B's
    // per-process state: no line here charges it, so a 27B's, if one ran,
    // stays outside this budget. GitHub #604: the weights make the device the
    // leaf loads on, after the plan, so the context the plan charges is made
    // and measured here, first; this device only does that.
    let (start, context_device) = ignis_runtime::plan_start(family)?;
    drop(context_device);
    let free_at_start_bytes = start.free_at_start_bytes;

    // The plan, before anything but the context is on the device.
    let geometry = FlashNextGeometry::of(&reader).map_err(|e| e.to_string())?;
    let config = ModelConfig::flash_next_to_load(family, &geometry)?;
    let plan = flash_next::bind_as(&reader, family.model_id(), &geometry)
        .map_err(|e| format!("bind the {} artifact: {e:?}", family.name()))?;
    // Spec flash-next/07: the MTP head, its companion pinned to this container and bound for the
    // plan (its weights are a line of their own, taken from the expert cache).
    let companion = flash_next::mtp::companion_path(artifact_path, &reader).map_err(|e| e.to_string())?;
    let speculation = flash_next_speculation(&shape, &companion)?;
    // GitHub #829: the drafter's head on the model's draft vocabulary, where it has one and (GitHub #869)
    // the load leaves it on; a list that cannot be read is refused here, by name, before anything is placed.
    let speculation = match speculation {
        Some(s) => {
            let vocab = u32::try_from(geometry.vocab).map_err(|_| format!("a vocabulary of {} rows", geometry.vocab))?;
            Some(flash_next_draft_vocab(s, &shape, family.model_id(), vocab)?)
        }
        None => None,
    };
    let backend = speculation.map(|s| s.backend());
    let mtp_plan = match backend {
        Some(ignis_core::SpeculativeBackend::Mtp) => {
            Some(flash_next::mtp::open(artifact_path, &reader, &geometry).map_err(|e| e.to_string())?.1)
        }
        Some(ignis_core::SpeculativeBackend::Dflash2 | ignis_core::SpeculativeBackend::VerifyOnly) | None => None,
    };
    // GitHub #815: a DFlash2 load's drafter, its part or its container held to
    // this one and bound for the plan before any of its weights is read --
    // refused by name when it is missing, incomplete or another model's, and
    // on a model that has none. The plan reads its sizes from its file: its
    // weights a line of their own, its round buffers and window the leaf's.
    let dflash2 = match backend {
        Some(ignis_core::SpeculativeBackend::Dflash2) => {
            let opened = flash_next::dflash2::open(artifact_path, &reader, &geometry).map_err(|e| e.to_string())?;
            let load = ignis_core::flash_next_dflash2::Dflash2Load::planned(&opened)?;
            Some((opened, load))
        }
        Some(ignis_core::SpeculativeBackend::Mtp | ignis_core::SpeculativeBackend::VerifyOnly) | None => None,
    };
    let dflash2_load = dflash2.as_ref().map(|(_, load)| load);
    let drafter_geometry = dflash2_load.map(|load| *load.geometry());
    // GitHub #557 (ADR 0087): with vision, the companion's tower, held to
    // this container and bound for the plan where its residency keeps it --
    // its descriptors in the reservation plan, its bytes a host line (host)
    // or a weights line (device).
    let tower = match shape.vision {
        Some(vision) => {
            let companion = ignis_core::flash_next_vision::Companion::open(artifact_path, &reader, config.hidden)
                .map_err(|refused| refused.to_string())?;
            Some((companion.bind(vision.residency())?, companion.width()))
        }
        None => None,
    };
    // The sequence pool at any page count (ADR 0045): the lanes' state, the
    // retained slots, the residual window and the n-gram state do not move
    // with it; the arena its pages take -- KV and the indexer's keys, both
    // paged -- is the plan's KV pool. GitHub #815: a DFlash2 load's lanes
    // keep its drafter's window at the sizes its file states.
    let pool_plan_at = |options: &ignis_core::flash_next::EngineOptions, pages: u32| {
        SeqPool::plan_with_drafter(&config, &options.pool_budget_of(pages), options.pool_backend(), drafter_geometry.as_ref())
    };
    let cat = catalog(&plan.experts)?;
    // GitHub #944: the prompt routes the plan and the load both cross, made once from the file's
    // experts (`auto` turns the dense products' 8-bit activations on for an NVFP4 file, and from
    // GitHub #971 for a trellis file on a card of compute capability 8 to 11).
    let prompt_activations = shape.prompt_activations(family, cat.class_set());
    // The start line, the metric and the Monitor say that same route as this card runs it (the
    // leaf's own choice, asked once), not the field's `auto`.
    let speed_options = speed_options.resolved_dense(ignis_core::model_load::prefill_dense_route_run(prompt_activations.0));
    // GitHub #949: and the pairs, as the card's plan makes them (the leaf's own choice, asked once).
    let speed_options = speed_options.resolved_pairs(ignis_core::model_load::prefill_attention_pairs_run(shape.prefill_attention_pairs));
    speed_options.log();
    // GitHub #847: NVFP4 experts run on Blackwell's kernels alone; #864: they offload as trellis ones do.
    if cat.class_set() == ignis_core::residency::ClassSet::Nvfp4 {
        let (card, (major, minor)) = ignis_artifact::CudaDevice::identity(0).map_err(|e| e.to_string())?;
        let capability = crate::config::arch::ComputeCapability::new(major, minor);
        if let Some(refused) = crate::config::arch::nvfp4_experts_refusal(&card, capability) {
            return Err(refused.into());
        }
    }
    // GitHub #934: `IGNIS_SOLO_LOAN=0` plans the solo width's scratch for the whole load, as before.
    let solo_loan_switch = crate::config::arch::solo_loan_for_load()?;
    let staging_ring = prefill_staging_ring_bytes(&cat);
    // The residency's tables, for the wider of a shape's two widths (GitHub
    // #935: the solo width `auto` keeps, planned with them).
    let tables_at = |shape: &EngineShape| {
        residency_table_bytes(
            u64::from(cat.layers()),
            u64::from(cat.experts()),
            u64::from(shape.solo_width().max(lanes)),
            u64::from(LOOKAHEAD_WIDTH),
        )
    };
    // The plan of `shape` at a context (#843): what the leaf loads with but for the KV
    // pool's pages and the expert cache, which the plan decides -- one budget
    // for the pool the plan charges and the pool the leaf builds -- and every
    // line that follows the context, all made again at it.
    let plan_at = |shape: EngineShape, max_context: u32| -> Result<ExpertPlanned<FlashNextAtContext>, FlashNextLoadError> {
        let tables = tables_at(&shape);
        let shape = shape.at_context(family, max_context);
        let options =
            flash_next_engine_options(&shape, lanes, speculation, ngram_cache.clone(), prompt_activations).for_model(&config);
        let reserved = ignis_core::model_load::plan_flash_next_reservations(
            &plan,
            &geometry,
            options.load_shape(),
            mtp_plan.as_ref(),
            tower.as_ref().map(|(tower, _)| tower),
            dflash2_load,
        )?;
        // GitHub #934 (ADR 0113): the solo read's loan, asked where the solo
        // width is wider than the chunk on a load that lends: the program's
        // buffers at the chunk, and what the solo width adds.
        let loan = match solo_loan_switch {
            true if shape.solo_width() > shape.prefill_chunk && options.lend.is_some() => {
                let narrow = ignis_core::model_load::plan_flash_next_reservations(
                    &plan,
                    &geometry,
                    ignis_core::model_load::FlashNextLoadShape { prefill_chunk_tokens: shape.prefill_chunk, ..options.load_shape() },
                    mtp_plan.as_ref(),
                    tower.as_ref().map(|(tower, _)| tower),
                    dflash2_load,
                )?;
                ignis_core::flash_next::SoloLoan::of(
                    shape.prefill_chunk,
                    narrow.workspace_bytes + narrow.activation_bytes,
                    reserved.workspace_bytes + reserved.activation_bytes,
                )
            }
            _ => None,
        };
        let pool_plan = pool_plan_at(&options, 1)?;
        let kv_arena_bytes = |pages: u32| pool_plan_at(&options, pages).map_or(u64::MAX, |plan| plan.kv_bytes + plan.indexer_bytes);
        let lines = with_flash_next_vision(
            ignis_core::VramLines {
                weights: plan.plan.device_capacity_bytes
                    + mtp_plan.as_ref().map_or(0, |p| p.plan.device_capacity_bytes)
                    + dflash2.as_ref().map_or(0, |(opened, _)| opened.device_bytes()),
                cuda_context: start.context.bytes,
                workspace: reserved.workspace_bytes + reserved.activation_bytes,
                // GitHub #943: Qwen4-35B-A3B's INT8 copies of its hyper-connection mixes, where they read the
                // prompt INT8 by INT8; 0 on every other load.
                trellis_dense: reserved.trellis_dense_bytes,
                sampling: reserved.sampling_bytes,
                decode_graph: reserved.decode_graph_bytes,
                verify_round: reserved.verify_round_bytes,
                drafter_round: reserved.drafter_round_bytes,
                // The review of #810: the graph pairs the leaf captures at each width's narrower windows,
                // which its own reservations do not hold.
                draft_length_graphs: speculation.map_or(0, |s| s.draft_length_graph_bytes(lanes)),
                // GitHub #878: the execs the leaf keeps of a prompt chunk's graph, one a shape, with
                // either drafter (GitHub #974).
                prefill_graphs: options.prefill_graphs.bytes(),
                lane_state: pool_plan.lane_state_bytes + pool_plan.ngram_conv_bytes,
                retained_slots: pool_plan.retained_state_bytes,
                hq_residual_window: pool_plan.hq_residual_bytes,
                ..ignis_core::VramLines::default()
            },
            tower.as_ref().map_or(0, |(tower, _)| tower.device_bytes()),
            reserved.media_embedding_bytes,
        );
        // ADR 0045: the KV pool follows residency -- offloaded on a card that
        // cannot hold every expert, 524,288 tokens reserved first and the rest to
        // the expert cache; resident on one that can, the pool taking the rest,
        // the staging ring's bytes included (a device-only residency never
        // stages, ADR 0054: the plan places the ring on the offloaded branch only).
        // The arena reads a pool the leaf refuses to plan as one that never fits;
        // `pool_plan` above already surfaced that refusal by name.
        let mut request = ignis_core::VramRequest {
            mode: shape.vram,
            free_at_start_bytes,
            lines,
            kv_page_bytes: config.paged_sections(shape.kv_format).bytes_per_token() * u64::from(KV_PAGE_TOKENS),
            max_context_tokens: shape.max_context,
            retained_slots: options.retained_slots(),
            holder_pages: 0,
            kv_pool: shape.kv_pool,
            residency: ignis_core::Residency::Experts(ignis_core::ExpertResidency {
                expert_pool_bytes: cat.total_bytes(),
                staging_ring_bytes: staging_ring,
                table_bytes: tables,
                decode_lanes: lanes,
            }),
            embedding_pool_named: false,
            kv_arena_bytes: &kv_arena_bytes,
            can_page: cfg!(windows),
        };
        // GitHub #934: with the loan, the workspace line is the program's
        // buffers at the chunk, and the expert cache the plan leaves holds the
        // loan: kept where the plan offloads the experts (it places the ring),
        // else the plan with the buffers at the solo width, as before.
        let solo_loan = loan.filter(|loan| plan_keeps_solo_loan(&mut request, loan.narrow_bytes));
        // #861: the shortfall the context priority splits, of the same request.
        let shortfall = ignis_core::expert_shortfall(&request);
        let vram = ignis_core::plan_vram(&request);
        let options = ignis_core::flash_next::EngineOptions { solo_loan, ..options };
        Ok(ExpertPlanned::of(vram.map(|vram| FlashNextAtContext { shape, options, pool_plan, vram }), shortfall))
    };
    // #843, #861 (ADR 0063): where every expert and one full sequence do not
    // fit, a context the profile or the default gave pays the share of the
    // shortfall `vram.context_priority` gives it, a step at a time, and the
    // experts the rest, offloaded; at 100, or a context or KV pool the
    // operator named, the configured context's plan is the load's, offloaded,
    // or its refusal, NVFP4 experts as trellis ones (GitHub #864).
    let configured_context = shape.max_context;
    let priority_ignored = shape.context_priority_ignored();
    let ladder_of = |shape: EngineShape| {
        adapt_experts(shape.max_context, shape.experts_adapt_context(), shape.adapt_ladder.context_step, shape.context_priority, |max_context| {
            plan_at(shape, max_context)
        })
    };
    // GitHub #935: `auto`'s solo width on Qwen4-35B-A3B, the widest of its
    // widths whose plan keeps the solo read's loan -- the experts offloaded
    // and lent, `IGNIS_SOLO_LOAN` not 0 -- so it costs writing no cache; else
    // the prefill chunk, its tables with it. A named width, and every other
    // model, plan as configured. GitHub #946: each read adapts below it within
    // the wait bound (`EngineShape::solo_read`).
    // GitHub #946: and whose cache holds that loan in the load's own split
    // ([`pools_hold_solo_loan`]), so a card with less free memory than the
    // class's takes a narrower width, not a refusal.
    let traffic = expert_traffic(artifact_path, &cat)?;
    let auto_widths = match shape.solo_widths(family) {
        crate::adaptation::SoloCandidates::Auto(widths) => widths,
        crate::adaptation::SoloCandidates::Named(_) => Vec::new(),
    };
    let ladder = crate::adaptation::widest_lent_solo(
        &auto_widths,
        |width| ladder_of(width.map_or(shape, |width| EngineShape { prefill_chunk_solo: crate::config::SoloWidth::Tokens(width), ..shape })),
        |ladder| {
            ladder.plan().is_some_and(|at| {
                at.options.solo_loan.is_some()
                    && pools_hold_solo_loan(&at.options, at.vram.expert_cache_bytes, at.vram.staging_ring_bytes, &cat, &traffic)
            })
        },
    )?;
    let (kept, adapted) = ladder.into_plan();
    let FlashNextAtContext { shape, mut options, pool_plan, vram } = kept.map_err(|e| e.to_string())?;
    let tables = tables_at(&shape);
    // GitHub #858: the ring the plan placed is two whole layers, the most it
    // is; the load's is two layers of the projections outside the fixed part
    // its cache holds (`residency_pools`), so the plan gives the cache what
    // that ring gives back, and names the ring the load reserves, before the
    // context, the item bound and the cache's split read it. A resident plan
    // places no ring, and a split that fixes nothing keeps the whole one.
    // With vision on, an image encodes in the ring too: the ring stays one
    // that holds an item wherever the placed one did.
    let tower_plan = tower.as_ref().map(|(tower, _)| tower);
    let vram = ignis_core::residency::settle_staging_ring_keeping_items(
        &vram,
        |expert_cache_bytes| {
            let options =
                ignis_core::flash_next::EngineOptions { expert_cache_bytes, planned_staging_ring_bytes: 0, ..options.clone() };
            residency_pools(&options, &cat, &traffic).ok().map(|pools| pools.cache.staging_ring_bytes)
        },
        |ring| {
            ignis_core::model_load::plan_flash_next_item_bound(
                &plan, &geometry, options.load_shape(), mtp_plan.as_ref(), tower_plan, dflash2_load, ring,
            )
            .unwrap_or(0)
        },
    );
    let mut expert_context = crate::adaptation::ExpertContext {
        configured: configured_context,
        kept: shape.max_context,
        priority: shape.context_priority,
        priority_ignored,
        experts_offloaded_bytes: cat.total_bytes().saturating_sub(vram.expert_cache_bytes),
        adapted,
        expert_split: ExpertSplitLine::default(),
        staging_ring_bytes: vram.staging_ring_bytes,
        expert_cache_below_floor: false,
    };
    let lines = vram.lines;
    // GitHub #815: what the drafter takes, for the start to say: its weights,
    // and its window, the slots' state beyond a pool without it.
    let drafter_bytes = match backend {
        Some(_) => {
            let without = SeqPool::plan(&config, &options.pool_budget_of(1), None)?;
            let slots = |plan: &ignis_core::seq::IgnisSeqPoolPlan| plan.lane_state_bytes + plan.retained_state_bytes;
            DrafterBytes {
                weights: mtp_plan.as_ref().map_or(0, |p| p.plan.device_capacity_bytes)
                    + dflash2.as_ref().map_or(0, |(opened, _)| opened.device_bytes()),
                window: slots(&pool_plan).saturating_sub(slots(&without)),
            }
        }
        None => DrafterBytes::default(),
    };
    let indexer_bytes = pool_plan_at(&options, vram.kv_page_count)?.indexer_bytes;
    // GitHub #557, #558 (ADR 0087): the encode runs in the prefill scratch
    // the text sizes, idle while an item encodes, and the expert staging
    // ring this plan placed (none on the resident branch), free at an encode
    // since the expert cache hands it back first when lent (ADR 0107), so
    // the item bound is the largest item those hold, at most the
    // processor's: the load runs at it, and serves it. It moves no line of
    // the plan. GitHub #934: the scratch is the solo width's, under the solo
    // read's loan too: an item past the chunk's takes the loan to encode.
    let item_max_tokens = ignis_core::model_load::plan_flash_next_item_bound(
        &plan,
        &geometry,
        options.load_shape(),
        mtp_plan.as_ref(),
        tower_plan,
        dflash2_load,
        vram.staging_ring_bytes,
    )?;
    let shape = EngineShape { vision: shape.vision.map(|vision| vision.with_item_max_tokens(item_max_tokens)), ..shape };
    options.vision = shape.vision;
    // The expert cache's floor and class minimum, at plan time: what the
    // plan left it, split by the calibration traffic as the leaf will split
    // it. Below the floor with a warning while --vram-allow-expert-cache-below-floor
    // is on, its default (GitHub #923), and refused with it off; below a
    // class's minimum -- the widest decode step's slots, a verify round's
    // rows under MTP -- never. The plan's total holds the cache, so that
    // total is the budget the cache's share is read against, and the ring is
    // the one the plan placed (none on the resident branch).
    // GitHub #857: the family's floor, unless the operator named one, the
    // same for both of Qwen4-35B-A3B's files (#864). GitHub #934: with the
    // solo read's loan the cache is its own pools and the loan, which writing
    // has at every round -- lent at load and when each solo span ends, the
    // ring's hand-back leaving it -- so the check reads what writing has.
    let floor_bytes = shape.expert_cache_floor_for(family);
    let plan_split = plan_expert_cache(&plan_cache_request(
        &vram,
        tables,
        floor_bytes,
        shape.allow_expert_cache_below_floor,
        &options,
        &cat,
        &traffic,
    ))
    .map_err(|refused| refused.to_string())?;
    log_vram_warnings(&vram);
    warn_expert_cache_below_floor(&plan_split, floor_bytes, family);
    expert_context.expert_cache_below_floor = plan_split.below_floor;
    let speculation_text = flash_next_speculation_text(speculation, lanes);
    options.kv_pool_pages = Some(vram.kv_page_count);
    options.expert_cache_bytes = vram.expert_cache_bytes;
    // GitHub #858: the ring the plan names, which the load reserves where it
    // is wider than the load's own -- the placed one the settle kept for an
    // image item -- so the leaf's item bound reads the plan's ring.
    options.planned_staging_ring_bytes = vram.staging_ring_bytes;
    // GitHub #329 item 12, #857: the load's pools and its fixed part, the
    // pinned hot set, from the call `build_residency` makes with these same
    // options, so the plan names the split and the host plan charges the
    // pool the load fills; refused here, before anything loads, when a
    // pinned hot set cannot leave every class its widest decode step (the
    // load names where its bytes were set). The pins are logged when a
    // pinned hot set's bytes were asked, or where the LRU's split fixed some
    // ([`logs_pinned_experts`]).
    let load_pools = residency_pools(&options, &cat, &traffic).map_err(|refused| match refused {
        PoolsRefused::Pin(refusal) => FlashNextLoadError::PinnedExperts(refusal),
        split => FlashNextLoadError::Other(split.to_string()),
    })?;
    let every_expert_resident = device_only(&options, &cat);
    // A load whose cache holds every expert pins no expert pool: its records
    // go from the file to their slots through a few layer buffers, the
    // load staging line's (`build_residency`), all freed before the leaf
    // reads the n-gram hot rows (`FlashNextLeaf::open`). An offloaded one's
    // pool holds every projection outside the fixed part, whose records go
    // to their slots through the same buffers.
    let (expert_pool_bytes, load_staging_bytes) =
        host_expert_lines(&plan.experts, &cat, &load_pools.pinned, every_expert_resident).map_err(|e| e.to_string())?;
    expert_context.expert_split =
        ExpertSplitLine::of(shape.expert_split, &load_pools.cache, &load_pools.pinned, expert_pool_bytes, every_expert_resident);
    log_flash_next_plan(
        family, &vram, plan_split.expected_hit_rate, lanes, &speculation_text, drafter_bytes, PlannedExperts::of(&cat), start,
        shape.vision, &expert_context,
    );
    if logs_pinned_experts(shape.expert_split, &load_pools.pinned) {
        log_flash_next_pinned_experts(shape.expert_split, &load_pools.pinned, &load_pools.cache, every_expert_resident);
    }
    log_flash_next_expert_rebalance(ignis_core::flash_next::rebalance_settings(&options, &cat));
    log_flash_next_expert_lend(
        ignis_core::flash_next::lend_settings(&options, &cat),
        load_pools.lend,
        &cat,
        load_pools.cache.staging_ring_bytes,
    );
    log_flash_next_solo_loan(
        shape.prefill_chunk,
        shape.solo_width(),
        options.solo_loan.map(|loan| (loan.narrow_bytes, loan.lent_bytes)),
    );
    // Spec flash-next/05: what one sequence's reusable state costs, derived
    // from the topology -- the image a retained slot or a blob holds, and
    // what each token adds to the pages.
    // hotpath-lint-allow: one line per model load.
    tracing::info!(
        name: "ignis.runtime.flash_next_state",
        state_image = %config.state_image(shape.kv_format),
        paged = %config.paged_sections(shape.kv_format),
        "flash-next sequence state"
    );
    // The host plan (spec flash-next/03), measured before the first pinned
    // allocation: the expert pool and the n-gram hot rows must leave the
    // margin, or the start is refused naming the line that crosses it.
    let footprint = NgramTable::footprint(
        &reader,
        &plan,
        config.ngram.ok_or("the Flash-Next topology has no n-gram embedding")?,
    )?;
    // Spec vram-budget/03: KV-disk's two pinned windows are the plan's
    // staging line when the tier is named.
    let kv_disk_bytes = shape.kv_disk_bytes_for(family);
    let kv_disk_staging_bytes = if kv_disk_bytes > 0 { ignis_runtime::kv_disk::STAGING_BYTES } else { 0 };
    // GitHub #557: under the host residency, the tower's spans and the
    // embedding pool, each a line of its own.
    let (vision_tower_bytes, vision_pool_bytes) = tower.as_ref().map_or((0, 0), |(tower, width)| {
        flash_next_vision_host_bytes(&shape, tower.host_mapped_bytes(), *width)
    });
    let mut host_request = available_physical_bytes().map(|available| HostPlanRequest {
        available_physical_bytes: available,
        scope: crate::config::field::scope(family),
        token_embedding_bytes: 0,
        vision_tower_bytes,
        vision_pool_bytes,
        expert_pool_bytes,
        load_staging_bytes,
        ngram_hot_rows_bytes: 0,
        staging_bytes: kv_disk_staging_bytes,
        retained_host_slots_bytes: pool_plan.retained_host_bytes,
        kv_ram_arena_bytes: options.kv_ram_arena_bytes,
        margin_bytes: shape.host_margin_bytes,
    });
    // GitHub #306: `--ngram-hot-bytes` as named, or `auto` from the room the
    // other lines leave; the line charges the budget, capped at what the
    // table can hold at it.
    options.ngram.hot_bytes = shape.ngram_hot_bytes.resolve(&footprint, host_request.as_ref().map(ngram_hot_rows_room));
    let ngram_hot_rows_bytes = footprint.line_bytes(options.ngram.hot_bytes);
    // GitHub #820: how long a gather waits on a disk that answers none of
    // its reads.
    options.ngram.read_timeout = shape.ngram_read_timeout;
    if let Some(note) = shape.ngram_hot_bytes.warning(&footprint, host_request.is_some()) {
        // hotpath-lint-allow: one line per model load.
        tracing::warn!(
            name: "ignis.runtime.ngram_hot_budget",
            ngram_hot_budget = %shape.ngram_hot_bytes,
            ngram_hot_budget_bytes = options.ngram.hot_bytes,
            ngram_hot_rows_bytes,
            ngram_whole_table_bytes = footprint.whole_table_bytes(),
            "{note}"
        );
    }
    if let Some(request) = host_request.as_mut() {
        request.ngram_hot_rows_bytes = ngram_hot_rows_bytes;
        let vision = shape.vision.map(|vision| vision.residency());
        let host = plan_host(request).map_err(|refusal| {
            log_host_plan_refused(&refusal, vision);
            FlashNextLoadError::HostPlan(refusal)
        })?;
        log_flash_next_host_plan(
            family,
            request,
            &host,
            FlashNextHostDetails {
                expert_split: expert_context.expert_split,
                ngram_hot_budget: shape.ngram_hot_bytes,
                ngram_hot_budget_bytes: options.ngram.hot_bytes,
                ngram_whole_table: footprint.is_whole(options.ngram.hot_bytes),
                retained_host_slots: options.retained_host_slots,
                vision,
            },
        );
    }
    drop(reader);
    // The leaf opens and places the drafter itself; the plan's copy maps its file.
    drop(dflash2);
    let experts_stream = !device_only(&options, &cat);
    let leaf = FlashNextLeaf::open(artifact_path, options)?;
    // ADR 0059: KV-disk labels its files with the table the leaf rotates at.
    let rope_scaling = leaf.options().rope_scaling;
    // GitHub #301, #302: the telemetry consumer reads the leaf's counters
    // through their source, never through the leaf, which drops with its
    // model.
    let counters = leaf.counter_source();
    let gate = leaf.prefill_gate();
    let model = Arc::new(Model::load(Arc::new(leaf)).map_err(|e| format!("model load: {e:?}"))?);
    let stats = model.stats().map_err(|e| format!("runtime stats: {e:?}"))?;
    let capacity_pages = stats.kv_page_count;
    // GitHub #557: the item bound the load holds is the one its plan named,
    // or the plan no longer describes the load (and the processor would
    // serve an item the encoder refuses).
    if stats.vision_item_max_tokens != item_max_tokens {
        return Err(format!(
            "the load holds a vision item bound of {} merged tokens, not the {item_max_tokens} its plan named",
            stats.vision_item_max_tokens
        )
        .into());
    }
    // The 27B's reuse configuration (prompt reuse, retained slots, the
    // KV-RAM tier's bytes), over this load's lanes, and KV-disk below it.
    let kv_disk = KvDiskLoad {
        artifact_path,
        model_id: &model_id,
        location: kv_disk_location,
        bytes: kv_disk_bytes,
        rope_scaling,
        gate,
        restore_floor_tokens: shape.kv_disk_restore_floor_for(family),
        pace: shape
            .transfer_pace
            .unwrap_or_else(|| ignis_runtime::TransferPace::for_load(family, experts_stream)),
    };
    let (sched, kv_disk_bytes) = scheduler_with_kv_disk(
        SchedulerConfig {
            thinking_close,
            // GitHub #946: Qwen4-35B-A3B's solo read, its first span at the
            // chunk and, under `auto`, each later one within the wait bound.
            solo_read: shape.solo_read(family, adaptive),
            prompt_keys_by_chunk: family.prompt_keys_by_chunk(),
            ..scheduler_config_for_shape(model_id.clone(), shape, KV_PAGE_TOKENS, capacity_pages, lanes)
        },
        model,
        eos,
        kv_disk,
    )?;
    let reserved = crate::metrics::LoadReservations {
        // `/metrics` keeps the indexer's keys under the lanes' state, as
        // before ADR 0045 moved them to the pool's pages in the plan: its
        // KV pool is the leaf's pages of KV alone.
        lines: ignis_core::VramLines { residual: 0, lane_state: lines.lane_state + indexer_bytes, ..lines },
        budget_bytes: vram.budget_bytes,
        kv_pool_pages: capacity_pages,
        kv_page_bytes: stats.kv_page_bytes,
        residency_bytes: vram.residency_bytes,
        expert_cache_bytes: vram.expert_cache_bytes,
        condition_budget_bytes: 0,
        kv_ram_arena_bytes: shape.host_pool_bytes,
        retained_slots: sched.retained_slot_count(),
        retained_host_slots: shape.retained_host_slots,
        retained_host_bytes: pool_plan.retained_host_bytes,
        kv_disk_bytes,
        flash_next: Some(counters),
        draft_positions: speculation.map_or(0, |s| s.draft_positions()),
        drafter: backend,
        // GitHub #870: and the file of the drafter it bound, from the identity its pool holds.
        drafter_file: sched.checkpoint_pool().identity().drafter_file,
        // GitHub #886: the speed options the load said, from its configuration.
        speed_options,
    };
    Ok((sched, reserved, shape, expert_context))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ignis_core::{DecodeParams, RequestClass, RequestInput, Scheduler};

    #[test]
    fn the_default_engine_shape_is_what_the_config_resolves_with_no_flags() {
        // Two ways to say "the defaults" must not drift: the one `main`
        // uses (`config::resolve`) and the one the GPU tests use
        // (`EngineShape::default`).
        let crate::config::ConfigOutcome::Config(config) =
            crate::config::resolve(&["--profile".to_owned(), "none".to_owned()], |_| None).expect("resolve")
        else {
            panic!("expected a runnable config");
        };
        // A resolution says what may adapt and that the rope table is
        // `auto`'s; a shape built by hand adapts nothing (ADR 0063). It also
        // knows the generation of the card it read, the 5090 `resolve`
        // injects, where a shape built by hand read none (GitHub #508). On that
        // card `auto`'s exception weights resolve to fp8 (ADR 0065), where a
        // shape built by hand keeps the engine's bf16.
        let resolved = EngineShape {
            adaptable: crate::adaptation::Adaptable::ALL,
            rope_setting: ignis_core::RopeSetting::Auto,
            gpu_generation: Some(crate::config::arch::GpuGeneration::Blackwell),
            exception_weights: ignis_core::ExceptionWeights::Fp8,
            ..EngineShape::default()
        };
        assert_eq!(EngineShape::from(&config), resolved);
    }

    /// Review of #336 part D: the default shape -- every GPU gate's hand-built
    /// one -- adapts nothing, so a gate the card cannot hold is refused as it
    /// was, never served at a context it did not ask for; its rope table is
    /// the one it names.
    #[test]
    fn the_default_shape_adapts_nothing() {
        let shape = EngineShape::default();
        assert_eq!(shape.adaptable, crate::adaptation::Adaptable::NONE);
        assert_eq!(shape.rope_setting, ignis_core::RopeSetting::Fixed(shape.rope_scaling));
        assert_eq!(shape.adapt_ladder, crate::adaptation::Ladder { context_step: 65_536, spare_tokens: 65_536 });
    }

    /// GitHub #335: `--model-prefill-attention` reaches the shape, and from it
    /// the 27B's leaf config the load crosses to the leaf.
    #[test]
    fn the_prefill_attention_flag_reaches_the_shape_and_the_leaf_config() {
        let crate::config::ConfigOutcome::Config(config) = crate::config::resolve(
            &["--profile".to_owned(), "none".to_owned(), "--model-prefill-attention".to_owned(), "fp16".to_owned()],
            |_| None,
        )
        .expect("resolve") else {
            panic!("expected a runnable config");
        };
        let shape = EngineShape::from(&config);
        assert_eq!(shape.prefill_attention, ignis_core::PrefillAttention::Fp16);
        assert_eq!(EngineShape::default().prefill_attention, ignis_core::PrefillAttention::Fp8);
        #[cfg(feature = "cuda")]
        assert_eq!(leaf_config_for_shape(shape, 0).prefill_attention, ignis_core::PrefillAttention::Fp16);
    }

    #[test]
    fn a_wider_chunk_hints_only_when_its_workspace_grows() {
        assert_eq!(workspace_saving(896_464_896, 487_837_184), Some(408_627_712));
        assert_eq!(workspace_saving(908_592_896, 908_592_896), None, "vision's encoder sizes both");
    }

    /// GitHub #341: `--model-exception-weights` reaches the shape, and from it
    /// the binder's scope, which converts the exception tensors only under
    /// `fp8` (the default is `bf16`).
    #[test]
    fn the_exception_weights_flag_reaches_the_shape_and_the_binder_scope() {
        let crate::config::ConfigOutcome::Config(config) = crate::config::resolve(
            &["--profile".to_owned(), "none".to_owned(), "--model-exception-weights".to_owned(), "fp8".to_owned()],
            |_| None,
        )
        .expect("resolve") else {
            panic!("expected a runnable config");
        };
        let shape = EngineShape::from(&config);
        assert_eq!(shape.exception_weights, ignis_core::ExceptionWeights::Fp8);
        assert_eq!(EngineShape::default().exception_weights, ignis_core::ExceptionWeights::Bf16);
        #[cfg(feature = "cuda")]
        {
            assert!(model_scope_27b(&shape).fp8_exceptions);
            assert!(!model_scope_27b(&EngineShape::default()).fp8_exceptions);
        }
    }

    /// ADR 0059: a Flash-Next load's options carry its shape's rotary table,
    /// the one value its reservation plan is asked under, its leaf loads with
    /// and KV-disk's identity reads back off the leaf; the identity's rope
    /// bits are then the four scalars the leaf's load crosses
    /// (`model_load::flash_next_options`, pinned in ignis-core). The plan
    /// and the load are both asked under the options' one load shape, the
    /// shape's own chunk, context and KV format among it.
    #[cfg(feature = "cuda")]
    #[test]
    fn flash_next_engine_options_carry_the_shapes_rope_table_to_the_kv_disk_identity() {
        use ignis_core::RopeScaling;
        for (scaling, scalars) in [
            (RopeScaling::NONE, [0.0f32, 0.1, 32.0, 1.0]),
            (RopeScaling::yarn(2.25).unwrap(), [2.25, 0.1, 32.0, 1.0]),
        ] {
            let shape = EngineShape { rope_scaling: scaling, ..EngineShape::default() };
            let routes = shape.prompt_activations(ignis_core::compute::ModelFamily::FlashNext, ignis_core::residency::ClassSet::Trellis);
            let options = flash_next_engine_options(&shape, 3, None, Default::default(), routes);
            assert_eq!(options.rope_scaling, scaling, "{scaling}");
            let load = options.load_shape();
            assert_eq!(
                (load.prefill_chunk_tokens, load.max_context_tokens, load.kv_format, load.decode_lanes, load.rope_scaling),
                (shape.prefill_chunk, shape.max_context, shape.kv_format, 3, scaling),
                "{scaling}"
            );
            let identity = ignis_runtime::kv_disk::DiskIdentity::of_load(
                "qwen3.8-flash-next",
                &ignis_core::BlobIdentity::UNSET,
                options.rope_scaling,
                None,
            );
            assert_eq!(identity.rope_scaling, scalars.map(f32::to_bits), "{scaling}");
        }
    }

    /// The whole chain from an operator's flags to a blob's identity, with no
    /// card in it: `Config` -> `EngineShape` -> `CudaLeafConfig` ->
    /// `BlobIdentity` (GitHub #189). Only the first hop is device-free on its
    /// own, which is why `leaf_config_for_shape` exists.
    #[cfg(feature = "cuda")]
    #[test]
    fn the_operator_flags_reach_the_identity_through_the_load_and_nothing_else() {
        let artifact = ignis_core::ArtifactHash::from_bytes([7; 32]);
        const LAYOUT: u32 = 2;
        let identity_of = |config: &crate::config::Config| {
            let kv_pool_bytes = match config.kv_pool {
                Some(ignis_core::KvPoolSize::Bytes(bytes)) => bytes,
                _ => 1 << 30,
            };
            leaf_config_for_shape(EngineShape::from(config), kv_pool_bytes).blob_identity(artifact, LAYOUT)
        };
        let crate::config::ConfigOutcome::Config(base) =
            crate::config::resolve(&[], |_| None).expect("resolve")
        else {
            panic!("expected a runnable config");
        };

        // Every serving knob at once: the bind address, the timeout, the UI,
        // the metrics listener, the API key, the prefill chunk, the context,
        // both pool budgets, the VRAM budget, `--reuse-prompt` and the
        // retained slots. The KV pool is the one that makes this a rule
        // rather than a nicety: unset, it is the rest of a budget derived from
        // the VRAM free at start, so it differs from one start of the same
        // server to the next, and an identity that moved with it would refuse
        // every blob after a reboot.
        let elsewhere = crate::config::Config {
            bind: "0.0.0.0:9999".into(),
            request_timeout_secs: base.request_timeout_secs + 7,
            ui: !base.ui,
            metrics: Some("127.0.0.1:9101".into()),
            api_key: Some(crate::config::ApiKeySetting::Generate),
            prefill_chunk: 512,
            max_context: base.max_context / 2,
            kv_pool: Some(ignis_core::KvPoolSize::Bytes(8 * 1024 * 1024 * 1024)),
            vram: ignis_core::VramMode::Explicit {
                budget_bytes: 20 * 1024 * 1024 * 1024,
                allow_oversubscription: true,
            },
            host_pool_bytes: base.host_pool_bytes * 2,
            prompt_reuse: !base.prompt_reuse,
            retained_device_slots: 3,
            retained_host_slots: 1,
            ..base.clone()
        };
        assert_ne!(base, elsewhere, "the two configs really do differ");
        assert_eq!(
            identity_of(&base),
            identity_of(&elsewhere),
            "no serving flag reaches what the engine is loaded as"
        );

        // And the two load options that do, end to end from the flag.
        let bf16 = crate::config::Config {
            kv_format: ignis_core::KvFormat::Bf16,
            ..base.clone()
        };
        let hq = crate::config::Config {
            kv_format: ignis_core::KvFormat::HqE8_2b,
            ..base.clone()
        };
        assert_eq!(
            identity_of(&bf16)
                .accepts(&identity_of(&hq))
                .expect_err("another KV format")
                .field,
            ignis_core::IdentityField::KvFormat
        );
        let drafted = crate::config::Config {
            speculation: Some(
                ignis_core::Speculation::new(ignis_core::SpeculativeBackend::Dflash2, 4).unwrap(),
            ),
            ..base.clone()
        };
        assert_eq!(
            identity_of(&base)
                .accepts(&identity_of(&drafted))
                .expect_err("a drafter this load has not bound")
                .field,
            ignis_core::IdentityField::Drafter
        );
    }

    #[test]
    fn the_serving_flags_never_reach_the_load_the_identity_names() {
        // GitHub #189, ADR 0029, upstream half. A blob's compatibility
        // identity is assembled by `CudaLeafConfig::blob_identity` (which
        // tests which of *its* fields count), and `cuda_scheduler` builds
        // that struct out of nothing but an `EngineShape`. So the operator
        // flags below cannot change a blob's identity for a reason stronger
        // than a rule someone remembers: they do not survive the step into
        // the only value the load is configured from.
        let crate::config::ConfigOutcome::Config(base) =
            crate::config::resolve(&[], |_| None).expect("resolve")
        else {
            panic!("expected a runnable config");
        };
        let elsewhere = crate::config::Config {
            bind: "0.0.0.0:9999".into(),
            request_timeout_secs: base.request_timeout_secs + 7,
            ui: !base.ui,
            metrics: Some("127.0.0.1:9101".into()),
            api_key: Some(crate::config::ApiKeySetting::Generate),
            ..base.clone()
        };
        assert_ne!(base, elsewhere, "the two configs really do differ");
        assert_eq!(
            EngineShape::from(&base),
            EngineShape::from(&elsewhere),
            "the bind address, the timeout, the UI, the metrics listener and \
             the API key are not part of what the engine is loaded as"
        );
    }

    #[test]
    fn a_flash_next_load_takes_its_family_decode_share_unless_one_is_named() {
        // GitHub #306: a Flash-Next chunk runs for seconds, the 27B's for
        // ~110 ms (ADR 0018); since #92 both default to a quarter (owner decision 2026-10-07).
        use ignis_core::compute::ModelFamily;
        let unnamed = EngineShape::default();
        let flash = unnamed.for_family(ModelFamily::FlashNext);
        // Owner decision 2026-10-07 (ADR 0018): a quarter on both.
        assert_eq!(ModelFamily::FlashNext.default_decode_share_percent(), 25);
        assert_eq!(ModelFamily::Qwen38_27b.default_decode_share_percent(), 25);
        assert_eq!(flash.decode_share_percent, Some(25));
        let on_27b = unnamed.with_family_decode_share(ModelFamily::Qwen38_27b);
        assert_eq!(on_27b.decode_share_percent, Some(25), "the 27B's load reads its family's share too");
        let zero_27b = EngineShape { decode_share_percent: Some(0), ..unnamed };
        assert_eq!(
            zero_27b.with_family_decode_share(ModelFamily::Qwen38_27b).decode_share_percent,
            Some(0),
            "--model-decode-share 0 restores one round per chunk"
        );
        let named_27b = EngineShape { decode_share_percent: Some(50), ..unnamed };
        assert_eq!(named_27b.with_family_decode_share(ModelFamily::Qwen38_27b).decode_share_percent, Some(50));
        let off = EngineShape { prompt_reuse: false, ..unnamed };
        assert_eq!(off.for_family(ModelFamily::FlashNext).decode_share_percent, flash.decode_share_percent);
        let named = EngineShape { decode_share_percent: Some(0), ..unnamed };
        assert_eq!(named.for_family(ModelFamily::FlashNext).decode_share_percent, Some(0), "a named share stands");
        let config = scheduler_config_for_shape("m".into(), unnamed, 16, 64, 8);
        assert_eq!(config.decode_share, 0.0, "unresolved, one round per chunk");
    }

    #[test]
    fn with_no_card_read_a_load_fitted_to_either_family_lets_the_opener_s_page_ride_the_capture() {
        // ADR 0029 (GitHub #306): Flash-Next hands the
        // pages below an opener over with its checkpoint; since GitHub #649
        // so does the 27B, on a shape that read no card as on
        // every card, unless the load read IGNIS_SECOND_TAIL_CUT=1.
        use ignis_core::compute::ModelFamily;
        let unnamed = EngineShape::default();
        let flash = scheduler_config_for_shape("m".into(), unnamed.for_family(ModelFamily::FlashNext), 64, 1024, 8);
        assert!(flash.opener_page_rides_capture);
        let off = EngineShape { prompt_reuse: false, ..unnamed };
        assert!(
            scheduler_config_for_shape("m".into(), off.for_family(ModelFamily::FlashNext), 64, 1024, 8)
                .opener_page_rides_capture,
            "a property of the family, inert while reuse is off"
        );
        // The 27B's load takes only the decode-share step (`main.rs`), which
        // leaves the shape's own flag alone; fitted to the family it rides on
        // every card and with none read (GitHub #649).
        let on_27b = unnamed.with_family_decode_share(ModelFamily::Qwen38_27b);
        assert!(!scheduler_config_for_shape("m".into(), on_27b, 64, 1024, 8).opener_page_rides_capture);
        assert!(scheduler_config_for_shape("m".into(), unnamed.for_family(ModelFamily::Qwen38_27b), 64, 1024, 8)
            .opener_page_rides_capture);
        let switched = unnamed.with_second_tail_cut(Some(ModelFamily::Qwen38_27b), true);
        assert!(!switched.opener_page_rides_capture, "the switch, no card read: the 27B cuts twice");
        assert!(!switched.for_family(ModelFamily::Qwen38_27b).opener_page_rides_capture, "and fitted to it again");
        assert!(switched.for_family(ModelFamily::FlashNext).opener_page_rides_capture, "Flash-Next whatever it says");
    }

    /// GitHub #508 (ADR 0029): the 27B's opener page
    /// rides the capture on the card the start read when it is an Ampere or an
    /// Ada one, on the path its load takes (`load::load_shape`, then its
    /// decode share) and when the shape is fitted to it again; on an RTX 5090
    /// too (GitHub #649), unless the load read `IGNIS_SECOND_TAIL_CUT=1`,
    /// handed here as the load hands it. Flash-Next's rides on every card.
    #[test]
    fn the_27b_s_opener_page_rides_the_capture_on_every_card() {
        use crate::config::profile::{testing, Card};
        use ignis_core::compute::ModelFamily;
        for (card, rides) in [(testing::rtx_3090(), true), (testing::rtx_4090(), true), (testing::rtx_5090(), true)] {
            let name = card.name.clone();
            let crate::config::ConfigOutcome::Config(config) =
                crate::config::resolve_on(&[], |_| None, &crate::config::file::NoFiles, &|| Card::Read(card.clone())).expect("resolve")
            else {
                panic!("expected a runnable config");
            };
            let qwen = config.for_family(ModelFamily::Qwen38_27b).expect("the 27B");
            let loaded = crate::load::load_shape(&qwen, None).with_family_decode_share(ModelFamily::Qwen38_27b);
            assert_eq!(scheduler_config_for_shape("m".into(), loaded, 64, 1024, 8).opener_page_rides_capture, rides, "{name}");
            assert_eq!(loaded.for_family(ModelFamily::Qwen38_27b).opener_page_rides_capture, rides, "{name}: fitted again");
            let switched = crate::load::load_shape(&qwen, None)
                .with_second_tail_cut(qwen.basis.family(), true)
                .with_family_decode_share(ModelFamily::Qwen38_27b);
            let one_cut = card.name != testing::rtx_5090().name;
            assert_eq!(scheduler_config_for_shape("m".into(), switched, 64, 1024, 8).opener_page_rides_capture, one_cut, "{name}: the switch");
            assert_eq!(switched.for_family(ModelFamily::Qwen38_27b).opener_page_rides_capture, one_cut, "{name}: the switch, fitted again");
            let flash = EngineShape::from(&config).for_family(ModelFamily::FlashNext);
            assert!(scheduler_config_for_shape("m".into(), flash, 64, 1024, 8).opener_page_rides_capture, "{name}: Flash-Next");
        }
    }

    #[test]
    fn a_flash_next_load_keeps_eight_host_retained_slots_unless_one_is_named() {
        // Spec flash-next/05: host 8, device 0 and a 2 GiB arena by default.
        use ignis_core::compute::ModelFamily;
        let unnamed = EngineShape::default();
        let flash = unnamed.for_family(ModelFamily::FlashNext);
        assert_eq!((flash.retained_device_slots, flash.retained_host_slots), (0, 8));
        assert_eq!(flash.host_pool_bytes, 2 << 30);
        assert_eq!(unnamed.for_family(ModelFamily::Qwen38_27b).retained_host_slots, 16, "the 27B's own");
        // GitHub #336: two per lane on the 27B, Flash-Next's 8 whatever its lanes.
        let two = EngineShape { decode_lanes: 2, ..EngineShape::default() };
        assert_eq!(two.for_family(ModelFamily::Qwen38_27b).retained_host_slots, 4);
        assert_eq!(two.for_family(ModelFamily::FlashNext).retained_host_slots, 8);

        let named = EngineShape { retained_host_slots: 16, retained_host_named: true, ..EngineShape::default() };
        assert_eq!(named.for_family(ModelFamily::FlashNext).retained_host_slots, 16, "a named count stands");
        let off = EngineShape { prompt_reuse: false, retained_host_slots: 0, ..EngineShape::default() };
        assert_eq!(off.for_family(ModelFamily::FlashNext).retained_host_slots, 0, "reuse off retains nothing");
    }

    /// GitHub #805: a Qwen4-35B-A3B load keeps the state a conversation's next
    /// turn and a subagent's siblings resume from, with nothing named.
    #[test]
    fn a_qwen4_35b_a3b_load_keeps_its_conversations_state_by_default() {
        use ignis_core::compute::ModelFamily::Qwen4_35bA3b;
        let shape = EngineShape::default().for_family(Qwen4_35bA3b);
        let config = scheduler_config_for_shape("m".into(), shape, 64, 1024, shape.decode_lanes_for(Qwen4_35bA3b));
        assert!(config.prompt_reuse);
        assert_eq!((config.retained_slots, config.host_capacity_bytes), (8, 2 << 30));
        // Below KV-RAM, the disk, where a whole 1,048,576-token conversation fits.
        assert_eq!(EngineShape::default().kv_disk_bytes_for(Qwen4_35bA3b), 4 << 30);
    }

    /// GitHub #307: Flash-Next's MTP head is off by default -- the owner's
    /// call after the bench found it PCIe-bound on the 5090 (finding
    /// 2026-10-07). `--spec-backend mtp` turns it on at its draft tokens and the
    /// operator's row budget, and refuses a load without the companion.
    #[test]
    fn flash_next_speculation_is_off_unless_named() {
        let shape = EngineShape { draft_rows: 6, ..EngineShape::default() };
        let (present, absent) = (std::path::Path::new(env!("CARGO_MANIFEST_DIR")), std::path::Path::new("no-head-v2.ninfer"));
        assert_eq!(flash_next_speculation(&shape, present).unwrap(), None, "off by default, companion or not");
        assert_eq!(flash_next_speculation(&shape, absent).unwrap(), None);
        let named = EngineShape {
            speculation: Some(ignis_core::Speculation::new(ignis_core::SpeculativeBackend::Mtp, 3).unwrap()),
            ..shape
        };
        let on = flash_next_speculation(&named, present).unwrap().expect("--spec-backend mtp turns it on");
        assert_eq!((on.draft_tokens(), on.row_budget()), (3, 6));
        let missing = flash_next_speculation(&named, absent).unwrap_err();
        assert!(missing.contains("companion") && missing.contains("no-head-v2.ninfer"), "{missing}");
        let off = EngineShape { speculation_off: true, ..named };
        assert_eq!(flash_next_speculation(&off, present).unwrap(), None);
        // GitHub #815: `--spec-backend dflash2` drafts with the model's DFlash2 drafter at its draft tokens and
        // the row budget; the head's companion is not its, its own file is opened by name at the plan.
        let dflash2 = EngineShape {
            speculation: Some(ignis_core::Speculation::new(ignis_core::SpeculativeBackend::Dflash2, 7).unwrap()),
            ..shape
        };
        let on = flash_next_speculation(&dflash2, absent).unwrap().expect("--spec-backend dflash2 turns it on");
        assert_eq!((on.backend(), on.draft_tokens(), on.row_budget()), (ignis_core::SpeculativeBackend::Dflash2, 7, 6));
        // GitHub #829: its rounds' draft length at the load's column cost, the measured one unless named;
        // 0 verifies the whole window. The head verifies its window whatever the cost.
        use ignis_core::speculation::DraftLength;
        assert_eq!(on.draft_length(), DraftLength::default());
        let whole = flash_next_speculation(&EngineShape { draft_column_cost: 0, ..dflash2 }, absent).unwrap().unwrap();
        assert!(!whole.draft_length().chooses());
        let head = flash_next_speculation(&named, present).unwrap().unwrap();
        assert!(!head.draft_length().chooses(), "the MTP head on the whole head keeps its window");
        // GitHub #833: on the model's draft vocabulary (the load attaches Qwen4-35B-A3B's) the head states a
        // chance for each draft, and its rounds verify the drafts that pay at the same column cost.
        let list = ignis_core::draft_vocab::DraftVocab::of_model("qwen4-35b-a3b", 248_320).unwrap();
        // GitHub #986: priced by their rows, past 8 rows at the load's wide costs.
        let by_rows = ignis_core::speculation::RowCosts { wide_milli: 2300, wide_row_milli: 70, step_milli: 73 };
        assert_eq!(head.with_draft_vocab(list).draft_length(), DraftLength::default().with_row_costs(Some(by_rows)));
        let chain =
            ignis_core::speculation::MtpChain { column_cost: 0.075, step_cost: 0.073, threshold: 0.0, wide_cost: 2.3, wide_row_cost: 0.07, rows: 8 };
        assert_eq!(head.with_draft_vocab(list).mtp_chain(), chain, "its chain stops at the price of its rows and steps");
        let wide = flash_next_speculation(&EngineShape { draft_wide_round_cost: 2000, draft_wide_row_cost: 100, ..named }, present).unwrap().unwrap();
        assert_eq!((wide.with_draft_vocab(list).mtp_chain().wide_cost, wide.with_draft_vocab(list).mtp_chain().wide_row_cost), (2.0, 0.1));
        // GitHub #987: and its rounds take one launch from the load's rows.
        let from_two = flash_next_speculation(&EngineShape { draft_launch_rows: 2, ..named }, present).unwrap().unwrap();
        assert_eq!((head.launch_from(), from_two.launch_from()), (9, 2));
        // GitHub #976: its lanes that sample draw their drafts unless the load names the fixed draft.
        let drafter = ignis_core::DrafterSampling::default();
        let with_rule = |rule| {
            let speculation = named.speculation.map(|s| s.with_draft_rule(rule, drafter));
            flash_next_speculation(&EngineShape { speculation, ..named }, present).unwrap().unwrap()
        };
        assert_eq!(with_rule(ignis_core::DraftRule::Sampled).with_draft_vocab(list).sampled_draft(), Some(drafter));
        let fixed = with_rule(ignis_core::DraftRule::Fixed);
        assert_eq!(fixed.with_draft_vocab(list).sampled_draft(), None);
        let stepless = flash_next_speculation(&EngineShape { draft_step_cost: 0, ..named }, present).unwrap().unwrap();
        assert_eq!(stepless.with_draft_vocab(list).mtp_chain().step_cost, 0.0);
        let listed_whole = flash_next_speculation(&EngineShape { draft_column_cost: 0, ..named }, present).unwrap().unwrap();
        assert!(!listed_whole.with_draft_vocab(list).draft_length().chooses(), "0 verifies every draft the head made");
    }

    /// GitHub #869: a Qwen4-35B-A3B load drafts on its draft vocabulary unless `spec.draft_vocab` turns it
    /// off. Off, both drafters score the whole head: the speculation ADR 0056's drafting suite loads its
    /// whole-head engines with (`crates/core/tests/flash_next_speculative_gpu.rs`, `FlashNextSpeculation::new`
    /// alone), field for field, where the MTP head states no chance and verifies its window every round and
    /// DFlash2 still verifies the drafts that pay. Flash-Next has no list either way. The rows the draft
    /// length allots within reach both drafters' rule, 8 unless named.
    #[test]
    fn the_draft_vocabulary_is_attached_unless_turned_off() {
        use ignis_core::speculation::{DraftLength, FlashNextSpeculation};
        use ignis_core::SpeculativeBackend::{Dflash2, Mtp};
        let present = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let served = |shape: &EngineShape, model: &str| {
            let speculation = flash_next_speculation(shape, present).unwrap().expect("a backend named");
            flash_next_draft_vocab(speculation, shape, model, 248_320).unwrap()
        };
        for (backend, drafts) in [(Mtp, 2), (Dflash2, 7)] {
            let on = EngineShape { speculation: Some(ignis_core::Speculation::new(backend, drafts).unwrap().with_draft_rule(ignis_core::DraftRule::Sampled, ignis_core::DrafterSampling::default())), ..EngineShape::default() };
            let off = EngineShape { draft_vocab: false, ..on };
            assert_eq!(served(&on, "qwen4-35b-a3b").draft_vocab().map(|list| list.len()), Some(81_878), "{backend:?}: on by default");
            let whole = served(&off, "qwen4-35b-a3b");
            // GitHub #976: the draft rule rides along unread, the head having no draft vocabulary to draw from.
            let suites = FlashNextSpeculation::new(backend, drafts, 0).unwrap().with_draft_rule(ignis_core::DraftRule::Sampled, ignis_core::DrafterSampling::default());
            assert_eq!(whole, suites, "{backend:?}: the suite's whole-head engine");
            assert_eq!(whole.sampled_draft(), None, "{backend:?}: the whole head draws no draft");
            assert_eq!(whole.draft_length().chooses(), backend == Dflash2, "{backend:?}: only DFlash2 states a chance on the whole head");
            assert_eq!(served(&on, "qwen3.8-flash-next").draft_vocab(), None, "{backend:?}: Flash-Next has no list");
            // GitHub #986: the head's rounds priced by their rows.
            let by_rows = ignis_core::speculation::RowCosts { wide_milli: 2300, wide_row_milli: 70, step_milli: 73 };
            let priced = |length: DraftLength| if backend == Mtp { length.with_row_costs(Some(by_rows)) } else { length };
            let wider = served(&EngineShape { draft_length_rows: 16, ..on }, "qwen4-35b-a3b");
            assert_eq!(wider.draft_length(), priced(DraftLength::default().with_rows(16)), "{backend:?}");
            assert_eq!(served(&on, "qwen4-35b-a3b").draft_length(), priced(DraftLength::default()), "{backend:?}: 8 rows by default");
        }
    }

    /// GitHub #890: a Qwen4-35B-A3B DFlash2 load prices its rounds at the measured rounds its config names,
    /// the `rtx5090` profile's: under a row budget of 16, two and four requests sure of every draft verify the
    /// widest window measured (7 and 3 drafts, past 8 rows), where the column cost keeps them within 8 rows
    /// (3 and 1), as it does under `--profile none`; under the default budget the window the budget hands back
    /// (3 and 1). The MTP head prices its rounds by their rows whatever the config names (GitHub #986), a row at the
    /// profile's 0.2 since GitHub #972, which DFlash2 prices its columns at too where no measured round holds its lanes.
    #[test]
    fn a_dflash2_load_prices_its_rounds_at_the_measured_rounds_its_config_names() {
        use ignis_core::compute::ModelFamily::Qwen4_35bA3b;
        use ignis_core::speculation::{DraftLength, DraftRoundCosts, Proposed, RoundCosts};
        let present = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let served = |flags: &[&str]| {
            let args: Vec<String> = flags.iter().map(|flag| flag.to_string()).collect();
            let crate::config::ConfigOutcome::Config(config) = crate::config::resolve(&args, |_| None).expect("resolve") else {
                panic!("expected a runnable config");
            };
            let shape = EngineShape::from(&config.for_family(Qwen4_35bA3b).expect("Qwen4-35B-A3B"));
            let speculation = flash_next_speculation(&shape, present).unwrap().expect("a backend named");
            flash_next_draft_vocab(speculation, &shape, "qwen4-35b-a3b", 248_320).unwrap()
        };
        // The drafts a round of `lanes` hands back, the width's window, each sure: the window allotted.
        let sure = |speculation: ignis_core::speculation::FlashNextSpeculation, lanes: u32| {
            let chances = vec![1.0f32; speculation.window(lanes) as usize];
            let proposed = vec![Proposed { drafts: chances.len(), chances: &chances, drawn: false }; lanes as usize];
            speculation.draft_length().allot(&proposed)[0]
        };
        let dflash2 = ["--qwen435ba3b-spec-backend", "dflash2", "--qwen435ba3b-spec-draft-tokens", "7"];
        let with = |profile: &str, rows: Option<&str>| {
            let mut flags = vec!["--profile", profile];
            flags.extend_from_slice(&dflash2);
            flags.extend(rows.map(|rows| ["--qwen435ba3b-spec-draft-rows", rows]).into_iter().flatten());
            served(&flags)
        };
        let profiles = DraftLength::new(200);
        let measured = with("rtx5090", Some("16"));
        assert_eq!(measured.draft_length(), profiles.with_round_costs(Some(&RoundCosts::QWEN4_DFLASH2_RTX5090)));
        assert_eq!((sure(measured, 2), sure(measured, 4)), (7, 3), "the widest windows measured");
        let linear = with("none", Some("16"));
        assert_eq!(linear.draft_length(), DraftLength::default());
        assert_eq!((sure(linear, 2), sure(linear, 4)), (3, 1), "the column cost within 8 rows");
        let budget8 = with("rtx5090", None);
        assert_eq!((sure(budget8, 2), sure(budget8, 4)), (3, 1), "the window the default budget hands back");
        let head = served(&["--profile", "rtx5090", "--qwen435ba3b-spec-backend", "mtp", "--qwen435ba3b-spec-draft-rows", "16"]);
        // GitHub #986: beside its own costs past 8 rows and of a chain step.
        let by_rows = ignis_core::speculation::RowCosts { wide_milli: 2300, wide_row_milli: 70, step_milli: 73 };
        assert_eq!(head.draft_length(), profiles.with_rows(16).with_row_costs(Some(by_rows)), "the MTP head at the profile's column cost, within its budget");
        let named = EngineShape {
            speculation: Some(ignis_core::Speculation::new(ignis_core::SpeculativeBackend::Mtp, 2).unwrap()),
            draft_round_costs: DraftRoundCosts::Rtx5090,
            ..EngineShape::default()
        };
        assert_eq!(flash_next_speculation(&named, present).unwrap().unwrap().draft_length().round_costs(), None);
    }

    /// The review of #810: a Flash-Next load drafts with the backend it was given or refuses it by
    /// name; none becomes the MTP head. The verify substrate alone drafts nothing a server could fill
    /// (a test's fake drafter fills it), so a load given it is refused, the head's companion beside it.
    #[test]
    fn a_flash_next_load_refuses_the_verify_substrate_by_name_and_never_takes_it_for_the_mtp_head() {
        let present = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let substrate = EngineShape {
            speculation: Some(ignis_core::Speculation::new(ignis_core::SpeculativeBackend::VerifyOnly, 3).unwrap()),
            ..EngineShape::default()
        };
        let refused = flash_next_speculation(&substrate, present).expect_err("not a drafter of a server load");
        assert!(refused.contains("verify-only"), "{refused}");
    }

    #[test]
    fn the_ngram_hot_budget_reaches_the_engine_shape_and_defaults_to_1_gib() {
        use ignis_core::ngram_table::{HotBudget, DEFAULT_HOT_BYTES};
        let shape_of = |flags: &[&str]| {
            let args: Vec<String> = flags.iter().map(|s| s.to_string()).collect();
            let crate::config::ConfigOutcome::Config(config) = crate::config::resolve(&args, |_| None).expect("resolve")
            else {
                panic!("expected a runnable config");
            };
            EngineShape::from(&config).ngram_hot_bytes
        };
        assert_eq!(shape_of(&[]), HotBudget::Bytes(DEFAULT_HOT_BYTES));
        assert_eq!(shape_of(&["--ngram-hot-bytes", "auto"]), HotBudget::Auto);
        assert_eq!(shape_of(&["--ngram-hot-bytes", "32G"]), HotBudget::Bytes(32 << 30));
    }

    /// GitHub #820: how long a round waits for a disk that answers none of
    /// its n-gram reads, `ngram.read_timeout` in seconds, reaches the engine
    /// shape: 30 s unless named; 0, which would fail every round whose rows
    /// are read, is refused, and so is a bound past an hour.
    #[test]
    fn the_ngram_read_timeout_reaches_the_engine_shape_and_defaults_to_thirty_seconds() {
        let resolved = |flags: &[&str]| {
            let args: Vec<String> = flags.iter().map(|s| s.to_string()).collect();
            crate::config::resolve(&args, |_| None)
        };
        let shape_of = |flags: &[&str]| {
            let Ok(crate::config::ConfigOutcome::Config(config)) = resolved(flags) else {
                panic!("expected a runnable config");
            };
            EngineShape::from(&config).ngram_read_timeout
        };
        assert_eq!(shape_of(&[]), std::time::Duration::from_secs(30));
        assert_eq!(shape_of(&["--ngram-read-timeout", "5"]), std::time::Duration::from_secs(5));
        for raw in ["0", "3601"] {
            assert!(resolved(&["--ngram-read-timeout", raw]).is_err(), "{raw} s is refused");
        }
    }

    /// Spec vram-budget/03 AC 12: KV-disk is on at 4 GiB on Flash-Next and
    /// off on the 27B unless named; a named budget, 0 included, is the
    /// operator's on both, as a named restore floor is. The shape alone never
    /// turns the tier on: the scheduler config it builds has no disk until a
    /// store opens.
    #[test]
    fn the_kv_disk_budget_and_restore_floor_are_the_family_defaults_unless_named() {
        use ignis_core::compute::ModelFamily;
        let shape_of = |argv: &[&str]| {
            let argv: Vec<String> = argv.iter().map(|s| s.to_string()).collect();
            match crate::config::resolve(&argv, |_| None).expect("resolve") {
                crate::config::ConfigOutcome::Config(config) => EngineShape::from(&config),
                _ => panic!("a config"),
            }
        };
        let unnamed = shape_of(&[]);
        assert_eq!(unnamed.kv_disk_bytes_for(ModelFamily::FlashNext), 4 << 30);
        assert_eq!(unnamed.kv_disk_bytes_for(ModelFamily::Qwen38_27b), 0, "the 27B writes nothing at its defaults");
        let floors = |shape: &EngineShape| {
            [ModelFamily::FlashNext, ModelFamily::Qwen4_35bA3b, ModelFamily::Qwen38_27b].map(|family| shape.kv_disk_restore_floor_for(family))
        };
        assert_eq!(floors(&unnamed), [8_192, 8_192, 16_384]);
        let named = shape_of(&["--kv-disk-bytes", "4G", "--kv-disk-restore-floor-tokens", "2048"]);
        assert_eq!(named.kv_disk_bytes_for(ModelFamily::FlashNext), 4 << 30);
        assert_eq!(named.kv_disk_bytes_for(ModelFamily::Qwen38_27b), 4 << 30);
        assert_eq!(floors(&named), [2_048; 3]);
        let off = shape_of(&["--kv-disk-bytes", "0"]);
        assert_eq!(off.kv_disk_bytes_for(ModelFamily::FlashNext), 0);
        let config = scheduler_config_for_shape("m".into(), unnamed.for_family(ModelFamily::FlashNext), 64, 1024, 8);
        assert_eq!(config.kv_disk_capacity_bytes, 0);
    }

    /// GitHub #489: the load line names the setting and the width it runs,
    /// the prefill chunk said as such -- never "off".
    #[test]
    fn the_solo_width_line_names_the_setting_and_the_width() {
        use crate::config::SoloWidth::{Auto, Tokens};
        let at = |solo| EngineShape { prefill_chunk: 2048, prefill_chunk_solo: solo, ..EngineShape::default() };
        assert_eq!(at(Tokens(8192)).solo_text(Auto), "prefill_chunk_solo auto -> 8192");
        assert_eq!(at(Auto).solo_text(Auto), "prefill_chunk_solo auto -> 2048 (= prefill_chunk)");
        assert_eq!(at(Tokens(4096)).solo_text(Tokens(4096)), "prefill_chunk_solo 4096");
        assert_eq!(at(Tokens(2048)).solo_text(Tokens(8192)), "prefill_chunk_solo 8192 -> 2048 (= prefill_chunk)", "dropped");
    }

    /// GitHub #489: `auto`'s widths are the card's ladder above the prefill
    /// chunk and within the context, on the 27B on Ampere and Ada alone; a
    /// named width is tried as named.
    #[test]
    fn the_solo_widths_follow_the_card_the_chunk_and_the_context() {
        use crate::adaptation::SoloCandidates;
        use crate::config::SoloWidth::{Auto, Tokens};
        use crate::config::arch::GpuGeneration::{Ada, Ampere, Blackwell};
        let shape = |generation, chunk, context| EngineShape {
            prefill_chunk: chunk,
            max_context: context,
            gpu_generation: generation,
            ..EngineShape::default()
        };
        use ignis_core::compute::ModelFamily;
        let qwen = ModelFamily::Qwen38_27b;
        assert_eq!(shape(Some(Ampere), 2048, 1_048_576).solo_widths(qwen), SoloCandidates::Auto(vec![8192, 4096]));
        assert_eq!(shape(Some(Ada), 1024, 1_048_576).solo_widths(qwen), SoloCandidates::Auto(vec![8192, 4096, 2048]));
        assert_eq!(shape(Some(Ada), 4096, 1_048_576).solo_widths(qwen), SoloCandidates::Auto(vec![8192]), "above the chunk only");
        assert_eq!(shape(Some(Ampere), 16_384, 1_048_576).solo_widths(qwen), SoloCandidates::Auto(vec![]), "a chunk wider than the ladder");
        assert_eq!(shape(Some(Ampere), 2048, 6144).solo_widths(qwen), SoloCandidates::Auto(vec![4096]), "within the context");
        assert_eq!(shape(Some(Blackwell), 2048, 1_048_576).solo_widths(qwen), SoloCandidates::Auto(vec![]));
        assert_eq!(shape(None, 2048, 1_048_576).solo_widths(qwen), SoloCandidates::Auto(vec![]));
        assert_eq!(shape(Some(Ampere), 2048, 1_048_576).solo_widths(ModelFamily::FlashNext), SoloCandidates::Auto(vec![]));
        let named = EngineShape { prefill_chunk_solo: Tokens(8192), ..shape(Some(Blackwell), 2048, 1_048_576) };
        assert_eq!(named.solo_widths(qwen), SoloCandidates::Named(8192));
        assert_eq!(named.solo_widths(ModelFamily::FlashNext), SoloCandidates::Named(8192));
        assert_eq!(EngineShape { prefill_chunk_solo: Auto, ..named }.solo_width(), 2048);
        assert_eq!(named.solo_width(), 8192);

        // GitHub #935: Qwen4-35B-A3B's, on every card, its proven widths
        // above the chunk and within the context.
        let qwen4 = ModelFamily::Qwen4_35bA3b;
        let bounded = |chunk| shape(Some(Blackwell), chunk, 1_048_576);
        assert_eq!(bounded(2048).solo_widths(qwen4), SoloCandidates::Auto(vec![16_384, 12_288, 8192, 4096]));
        assert_eq!(bounded(1024).solo_widths(qwen4), SoloCandidates::Auto(vec![16_384, 12_288, 8192, 4096, 2048]));
        assert_eq!(bounded(4096).solo_widths(qwen4), SoloCandidates::Auto(vec![16_384, 12_288, 8192]), "above the chunk only");
        assert_eq!(EngineShape { max_context: 9216, ..bounded(1024) }.solo_widths(qwen4), SoloCandidates::Auto(vec![8192, 4096, 2048]), "within the context");
        for generation in [Some(Ampere), Some(Ada), None] {
            let on = EngineShape { gpu_generation: generation, ..bounded(2048) };
            assert_eq!(on.solo_widths(qwen4), SoloCandidates::Auto(vec![16_384, 12_288, 8192, 4096]), "{generation:?}");
        }
        assert_eq!(EngineShape { prefill_chunk_solo: Tokens(8192), ..bounded(2048) }.solo_widths(qwen4), SoloCandidates::Named(8192));
        // The 27B's ladder is bounded by its plan's room (GitHub #489);
        // Flash-Next has none (#526).
        assert_eq!(shape(Some(Ampere), 2048, 1_048_576).solo_widths(qwen), SoloCandidates::Auto(vec![8192, 4096]));
        assert_eq!(bounded(2048).solo_widths(ModelFamily::FlashNext), SoloCandidates::Auto(vec![]));
    }

    /// GitHub #946 (decisions D and F of spec #954): a Qwen4-35B-A3B load at
    /// a solo width wider than its chunk reads a prompt's first span at the
    /// chunk and its wide ones from the 2,048-token grid; under `auto` each
    /// later span adapts over the proven widths up to the width kept, within
    /// `prefill_solo_wait_ms`. A named width is one width; the 27B, Flash-Next and
    /// a load at its chunk keep every solo span at the solo width, as before.
    #[test]
    fn qwen4s_solo_read_adapts_under_auto_within_the_wait_bound() {
        use crate::config::SoloWidth::Tokens;
        use ignis_core::compute::ModelFamily;
        use ignis_core::solo_read::{SoloAdapt, SoloRead};
        use std::time::Duration;
        let qwen4 = ModelFamily::Qwen4_35bA3b;
        let kept = |solo, wait_ms| EngineShape {
            prefill_chunk: 2048,
            prefill_chunk_solo: Tokens(solo),
            prefill_solo_wait_ms: wait_ms,
            ..EngineShape::default()
        };
        assert_eq!(EngineShape::default().prefill_solo_wait_ms, 2000, "decision D as amended by the owner, 2 s");
        let adapt = |widths: &[u32], wait_ms| SoloAdapt { widths: widths.to_vec(), wait: Duration::from_millis(wait_ms) };
        assert_eq!(
            kept(16_384, 1000).solo_read(qwen4, true),
            Some(SoloRead { grid: 2048, first: vec![4096, 8192, 12_288, 16_384], adapt: Some(adapt(&[4096, 8192, 12_288, 16_384], 1000)) })
        );
        assert_eq!(
            kept(8192, 500).solo_read(qwen4, true),
            Some(SoloRead { grid: 2048, first: vec![4096, 8192], adapt: Some(adapt(&[4096, 8192], 500)) })
        );
        assert_eq!(
            kept(16_384, 1000).solo_read(qwen4, false),
            Some(SoloRead { grid: 2048, first: vec![4096, 8192, 12_288, 16_384], adapt: None }),
            "named: on hq-e8-2b from the prompt's first token"
        );
        // GitHub #946: on BF16 KV a read's first span is the chunk, named or adapting.
        let bf16 = |solo| EngineShape { kv_format: ignis_core::KvFormat::Bf16, ..kept(solo, 1000) };
        assert_eq!(bf16(16_384).solo_read(qwen4, false), Some(SoloRead { grid: 2048, first: Vec::new(), adapt: None }));
        assert_eq!(bf16(16_384).solo_read(qwen4, true).map(|read| read.first), Some(Vec::new()));
        assert_eq!(kept(2048, 1000).solo_read(qwen4, true), None, "at the chunk: one width");
        for family in [ModelFamily::Qwen38_27b, ModelFamily::FlashNext] {
            assert_eq!(kept(8192, 1000).solo_read(family, true), None, "{family:?}");
        }
    }

    /// GitHub #934, #935: the solo read's loan is kept where the plan at the
    /// program's buffers at the chunk leaves part of the experts off the card
    /// (it places the staging ring), with the workspace those buffers; where
    /// every expert fits it is none, and the workspace stays the solo
    /// width's. What Qwen4-35B-A3B's `auto` widens on: a 16 GB card's plan
    /// keeps it, a card that holds every expert does not.
    #[test]
    fn the_solo_loan_is_kept_where_the_plan_offloads_the_experts_and_nowhere_else() {
        const EXPERTS: u64 = 12_130_058_240;
        const NARROW: u64 = 1_437_531_888;
        let lines = ignis_core::VramLines {
            weights: 3_211_771_392,
            cuda_context: 452_161_536,
            workspace: NARROW + 670_000_000,
            lane_state: 311_140_608,
            ..Default::default()
        };
        let arena = |pages: u32| u64::from(pages) * 247_808;
        let request = |budget_bytes: u64| ignis_core::VramRequest {
            mode: ignis_core::VramMode::Explicit { budget_bytes, allow_oversubscription: false },
            free_at_start_bytes: budget_bytes,
            lines,
            kv_page_bytes: 247_808,
            max_context_tokens: 524_288,
            retained_slots: 8,
            holder_pages: 0,
            kv_pool: None,
            residency: ignis_core::Residency::Experts(ignis_core::ExpertResidency {
                expert_pool_bytes: EXPERTS,
                staging_ring_bytes: 606_601_216,
                table_bytes: 1_290_240,
                decode_lanes: 4,
            }),
            embedding_pool_named: false,
            kv_arena_bytes: &arena,
            can_page: true,
        };
        let mut sixteen = request(crate::config::profile::RTX_16GB_SIMULATED_BUDGET_BYTES);
        assert!(plan_keeps_solo_loan(&mut sixteen, NARROW), "16 GB: part of the experts off the card");
        assert_eq!(sixteen.lines.workspace, NARROW, "the plan's workspace is the chunk's");
        let offloaded = ignis_core::plan_vram(&sixteen).expect("fits");
        assert!(offloaded.staging_ring_bytes > 0 && offloaded.expert_cache_bytes < EXPERTS, "{offloaded:?}");
        let mut whole = request(40 << 30);
        assert!(!plan_keeps_solo_loan(&mut whole, NARROW), "every expert on the card");
        assert_eq!(whole.lines.workspace, NARROW + 670_000_000, "the solo width's, planned for the whole load");
        assert_eq!(ignis_core::plan_vram(&whole).expect("fits").staging_ring_bytes, 0, "resident: no ring");
    }

    /// GitHub #946: `auto` never refuses a load a narrower solo width starts.
    /// On `rtx-16gb` (its widths 16,384, 12,288, 8,192 and 4,096) the load
    /// keeps the widest whose solo read's loan its expert cache holds in the
    /// load's own split, every class keeping its widest decode step: 16,384
    /// at the class's plan and with a desktop's 2 GB less; on a card left a
    /// smaller cache, 12,288, 8,192, then 4,096, then the prefill chunk; and the split at the
    /// width kept holds, so the load starts. A catalog of Qwen4-35B-A3B's size
    /// (40 layers of 256 experts, 12.08 GB at 3 bits); the loans grow with the
    /// tokens past the chunk, 2.30 GB at 16,384 as measured for #946. Built
    /// with the `cuda` feature, as the load's split is; no card is used.
    #[cfg(feature = "cuda")]
    #[test]
    fn auto_keeps_the_widest_solo_width_whose_loan_the_expert_cache_holds() {
        use crate::adaptation::{widest_lent_solo, SoloCandidates};
        use ignis_core::compute::ModelFamily::Qwen4_35bA3b as Qwen4;
        use ignis_core::flash_next::{residency_pools, EngineOptions, SoloLoan};
        use ignis_core::residency::{prefill_staging_ring_bytes, ExpertCatalog, ExpertLend, ExpertSplit, ExpertTraffic, KBits, KClass};
        const NARROW: u64 = 1_437_531_888;
        // The 16 GB class's plan at its whole memory (`runtime`'s plan test of the profiles).
        const AT_THE_CLASS: u64 = 9_091_798_800;
        let crate::config::ConfigOutcome::Config(config) =
            crate::config::resolve(&["--profile".to_owned(), "rtx-16gb".to_owned()], |_| None).expect("resolve")
        else {
            panic!("expected a runnable config");
        };
        let shape = EngineShape::from(&config.for_family(Qwen4).expect("Qwen4-35B-A3B")).for_family(Qwen4);
        let SoloCandidates::Auto(widths) = shape.solo_widths(Qwen4) else { panic!("`auto`") };
        assert_eq!((widths.as_slice(), shape.prefill_chunk), ([16_384, 12_288, 8192, 4096].as_slice(), 2048));
        let slots = [524_288, 655_360, 786_432, 1_048_576, 262_144, 327_680, 393_216, 524_288];
        let catalog = ExpertCatalog::new(40, 256, vec![(KBits::K3, KBits::K3); 40 * 256], slots).expect("catalog");
        let traffic = ExpertTraffic::new(&catalog, (0..40 * 256).map(|e| 1 + e % 7).collect()).expect("traffic");
        let ring = prefill_staging_ring_bytes(&catalog);
        let mtp = ignis_core::speculation::FlashNextSpeculation::new(ignis_core::SpeculativeBackend::Mtp, 2, 5).expect("mtp");
        let options = EngineOptions {
            prefill_chunk_tokens: shape.prefill_chunk,
            max_context_tokens: shape.max_context,
            decode_lanes: 4,
            speculation: Some(mtp),
            experts_per_token: 8,
            expert_split: ExpertSplit::Lru(12 << 30),
            lend: Some(ExpertLend { after_rounds: 0, extent_bytes: 64 << 20 }),
            ..EngineOptions::default()
        };
        let lent = |width: u32| 2_300_000_000 * u64::from(width - 2048) / (16_384 - 2048);
        let at_width = |width: Option<u32>| EngineOptions {
            solo_loan: width.and_then(|width| SoloLoan::of(2048, NARROW, NARROW + lent(width))),
            ..options.clone()
        };
        let kept = |cache: u64| {
            let (width, options) = widest_lent_solo(
                &widths,
                |width| Ok::<_, ()>((width.unwrap_or(shape.prefill_chunk), at_width(width))),
                |(_, options)| options.solo_loan.is_some() && pools_hold_solo_loan(options, cache, ring, &catalog, &traffic),
            )
            .unwrap();
            let load = EngineOptions { expert_cache_bytes: cache, planned_staging_ring_bytes: ring, ..options };
            assert!(residency_pools(&load, &catalog, &traffic).is_ok(), "the load at {width} on a cache of {cache} bytes starts");
            width
        };
        // The bytes every class's widest decode step takes: below them and a width's loan, the width is passed over.
        let counts = catalog.class_counts();
        let minimum: u64 = (0..KClass::COUNT)
            .map(|c| u64::from(options.class_minimum_slots()).min(counts[c]) * catalog.slot_bytes_at(c))
            .sum();
        let margin = 64 << 20;
        assert_eq!(kept(AT_THE_CLASS), 16_384, "the class's plan");
        assert_eq!(kept(AT_THE_CLASS - 2_000_000_000), 16_384, "a desktop's 2 GB less");
        assert_eq!(kept(minimum + lent(16_384) + margin), 16_384, "16,384's loan held");
        assert_eq!(kept(minimum + lent(16_384) - margin), 12_288, "16,384's loan not held");
        assert_eq!(kept(minimum + lent(12_288) - margin), 8192, "12,288's loan not held");
        assert_eq!(kept(minimum + lent(8192) - margin), 4096, "8,192's loan not held");
        assert_eq!(kept(minimum + lent(4096) - margin), 2048, "no loan held: the prefill chunk");
    }

    /// GitHub #1016 (ADR 0113): a decode step on the solo read's own pools,
    /// the loan not given back (its lend after the read failed, so it stays
    /// out), finds its selection's room in every class, on the decode rows,
    /// top-k and lookahead of every profile that loads Qwen4-35B-A3B. The
    /// policy model holds the device's guard (`kernel/src/residency.cu`: a
    /// decode step whose misses in a class outnumber its free and unpinned
    /// slots is refused); its pools are the load's, its fixed part pinned,
    /// the ring and the loan lent at load, then writing, then a solo read
    /// that takes both back and stages what finds no slot, then for every
    /// class the widest step a layer can ask of it: its `rows x top_k`
    /// experts, or every one outside the pins, in the layer that has most of
    /// that class, with the ring handed back and then lent. A catalog of
    /// Qwen4-35B-A3B's class counts and slot bytes, on the caches and loans
    /// of the RTX 5090 held to a 16 GB card (#1016's run) and the 16 GB
    /// class's plan; some class's LRU is below its widest decode step there.
    /// What only the device runs stays untested: the leaf's own descriptor
    /// on the card, and a lend that fails after a read.
    #[cfg(feature = "cuda")]
    #[test]
    fn a_decode_step_on_the_solo_read_s_own_pools_finds_its_selection_s_room_in_every_class() {
        use ignis_core::compute::ModelFamily::Qwen4_35bA3b as Qwen4;
        use ignis_core::flash_next::{rebalance_settings, residency_pools, EngineOptions, SoloLoan, LOOKAHEAD_WIDTH};
        use ignis_core::residency::{ExpertCatalog, ExpertTraffic, KBits, LayerStep, PolicyConfig, ProjectionId, ResidencyModel};
        use ignis_core::speculation::FlashNextSpeculation;
        const NARROW: u64 = 1_437_531_888;
        let (layers, experts) = (40u16, 256u16);
        // Qwen4-35B-A3B's trellis file: gate/up at K = 2, 2.5, 3, 4, then down, in blocks over the layers, so a
        // layer holds 256 projections of one class: the widest selection a step can ask of a class.
        let (gate_up, down) = ([2006, 3807, 7578, 10_240], [2600, 4198, 7247, 10_240]);
        let k = |bounds: [u32; 4], at: u32| KBits::ALL[bounds.iter().position(|&b| at < b).expect("within the catalog")];
        let map = (0..10_240u32).map(|i| (k(gate_up, i), k(down, i))).collect();
        let slots = [532_480, 663_552, 794_624, 1_056_768, 270_336, 335_872, 401_408, 532_480];
        let catalog = ExpertCatalog::new(layers, experts, map, slots).expect("catalog");
        assert_eq!(catalog.class_counts(), [2006, 1801, 3771, 2662, 2600, 1598, 3049, 2993]);
        let traffic = ExpertTraffic::new(&catalog, (0..10_240u64).map(|e| 1 + (e * 37 % 101).pow(2)).collect()).expect("traffic");
        let ring = ignis_core::residency::prefill_staging_ring_bytes(&catalog);
        let top_k = ignis_core::moe::MoeGeometry::QWEN4_35B_A3B.top_k;
        let (mut held, mut edges, mut widest, mut tightest) = (0, 0, 0, u32::MAX);
        for profile in ["rtx5090", "rtx-24gb", "rtxpro6000", "dgx-spark", "rtx-16gb", "rtx-12gb"] {
            let crate::config::ConfigOutcome::Config(config) =
                crate::config::resolve(&["--profile".to_owned(), profile.to_owned()], |_| None).expect("resolve")
            else {
                panic!("expected a runnable config");
            };
            let shape = EngineShape::from(&config.for_family(Qwen4).expect("Qwen4-35B-A3B")).for_family(Qwen4);
            let speculation = shape.speculation.filter(|_| !shape.speculation_off);
            let options = EngineOptions {
                prefill_chunk_tokens: shape.prefill_chunk,
                max_context_tokens: shape.max_context,
                decode_lanes: shape.decode_lanes_for(Qwen4),
                speculation: speculation.map(|s| FlashNextSpeculation::new(s.backend(), s.draft_tokens(), shape.draft_rows).expect("the drafter")),
                experts_per_token: top_k,
                expert_split: shape.expert_split,
                rebalance: shape.expert_rebalance,
                lend: shape.expert_lend,
                ..EngineOptions::default()
            };
            let rows = options.decode_rows();
            widest = widest.max(rows);
            let selection = (rows * top_k).min(u32::from(experts));
            for (cache, lent) in [(9_091_798_800, 1_115_756_544), (10_000_233_744, 1_115_756_544), (10_000_233_744, 2_700_097_536)] {
                let at = format!("{profile} ({rows} rows), a {cache}-byte cache lending {lent}");
                let with = EngineOptions {
                    expert_cache_bytes: cache,
                    planned_staging_ring_bytes: ring,
                    solo_loan: SoloLoan::of(shape.prefill_chunk, NARROW, NARROW + lent),
                    ..options.clone()
                };
                let Ok(pools) = residency_pools(&with, &catalog, &traffic) else { continue };
                held += 1;
                let config = PolicyConfig {
                    capacity: pools.lru_capacity(),
                    prefetch_width: LOOKAHEAD_WIDTH as usize,
                    prefill_prefetch_width: top_k as usize,
                    prefetch_budget: None,
                };
                let mut model = ResidencyModel::new(catalog.clone(), config);
                assert_eq!(model.pin(&pools.pinned.projections), pools.pinned.projections.len(), "{at}");
                if let Some(rebalance) = rebalance_settings(&with, &catalog) {
                    model.set_rebalance(rebalance).expect("rebalancing");
                }
                model.set_lend(pools.lend.unwrap_or_default()).expect("lending");
                model.set_solo_lend(pools.solo_lend.expect("the loan's slots")).expect("the loan");
                model.lend();
                model.lend_solo();
                for round in 0..3u32 {
                    for layer in 0..layers {
                        let chosen: Vec<u16> = (0..selection).map(|j| ((round * 31 + u32::from(layer) * 7 + j * 3) % 256) as u16).collect();
                        model.step(&LayerStep::decode(layer, &chosen)).unwrap_or_else(|e| panic!("{at}: writing, the loan lent: {e}"));
                    }
                }
                model.hand_back();
                model.hand_back_solo();
                let every: Vec<u16> = (0..experts).collect();
                for layer in 0..layers {
                    model.step(&LayerStep::prefill(layer, &every)).unwrap_or_else(|e| panic!("{at}: the solo read: {e}"));
                }
                let step = options.class_minimum_slots();
                for ring_lent in [false, true] {
                    if ring_lent {
                        model.lend();
                    }
                    for &class in catalog.classes() {
                        let outside = |layer: u16| -> Vec<u16> {
                            let id = |expert: u16| ProjectionId::new(layer, expert, class.projection);
                            (0..experts).filter(|&e| catalog.class_of(id(e)) == class && !model.is_pinned(id(e))).collect()
                        };
                        let (layer, mut chosen) = (0..layers).map(|l| (l, outside(l))).max_by_key(|(_, e)| e.len()).expect("a layer");
                        chosen.truncate(selection as usize);
                        let (c, room) = (class.index(), model.capacity()[class.index()]);
                        let outside_pins = catalog.class_counts()[c] - u64::from(pools.pinned.per_class[c]);
                        if !ring_lent && u64::from(room) < u64::from(step).min(outside_pins) {
                            edges += 1;
                            tightest = tightest.min(room.saturating_sub(chosen.len() as u32));
                        }
                        model.step(&LayerStep::decode(layer, &chosen)).unwrap_or_else(|e| {
                            panic!("{at}, the ring lent {ring_lent}: {} experts of class {c} in {room} LRU slots: {e}", chosen.len())
                        });
                    }
                }
            }
        }
        assert_eq!(widest, 32, "the drafter's 32 rows, the widest decode step a profile ships");
        assert!(held > 0 && edges > 0, "{held} loans held, {edges} classes below their decode step with the loan out, the closest {tightest} slots from refusal: the edge went untested");
    }

    #[test]
    fn the_operator_prefill_chunk_reaches_the_scheduler_config() {
        let shape = EngineShape {
            prefill_chunk: 512,
            prefill_chunk_solo: crate::config::SoloWidth::Tokens(2048),
            prefill_solo_wait_ms: 1000,
            decode_share_percent: Some(25),
            overtake_share_percent: 20,
            overtake_max_passes: 3,
            max_context: 65_536,
            default_max_tokens: 8_192,
            kv_format: ignis_core::KvFormat::Bf16,
            kv_pool: Some(ignis_core::KvPoolSize::Tokens(512 * 1024)),
            vram: EngineShape::default().vram,
            allow_expert_cache_below_floor: true,
            expert_cache_floor_bytes: None,
            expert_split: ignis_core::residency::ExpertSplit::Fixed(0),
            expert_rebalance: None,
            expert_lend: None,
            host_pool_bytes: crate::config::DEFAULT_HOST_POOL_BYTES,
            host_margin_bytes: crate::config::DEFAULT_HOST_MARGIN_BYTES,
            prompt_reuse: true,
            opener_page_rides_capture: false,
            second_tail_cut: false,
            gpu_generation: None,
            retained_device_slots: 2,
            retained_host_slots: 3,
            retained_host_named: true,
            retained_interactive_ttl: std::time::Duration::from_secs(60),
            speculation: None,
            speculation_off: false,
            draft_rows: 0,
            draft_column_cost: ignis_core::speculation::DraftLength::DEFAULT_COLUMN_COST_MILLI,
            draft_step_cost: ignis_core::speculation::MTP_CHAIN_STEP_COST_MILLI,
            draft_wide_round_cost: ignis_core::speculation::MTP_WIDE_ROUND_COST_MILLI,
            draft_wide_row_cost: ignis_core::speculation::MTP_WIDE_ROW_COST_MILLI,
            draft_launch_rows: ignis_core::speculation::VERIFY_LAUNCH_FROM_ROWS,
            draft_length_rows: ignis_core::speculation::DraftLength::DEFAULT_ROWS,
            draft_round_costs: ignis_core::speculation::DraftRoundCosts::Linear,
            draft_vocab: true,
            dense_six_bit: false,
            decode_lanes: 0,
            vision: None,
            rope_scaling: ignis_core::RopeScaling::NONE,
            rope_setting: ignis_core::RopeSetting::Fixed(ignis_core::RopeScaling::NONE),
            adaptable: crate::adaptation::Adaptable::NONE,
            adapt_ladder: crate::adaptation::Ladder::default(),
            context_priority: crate::config::DEFAULT_CONTEXT_PRIORITY,
            prefill_attention: ignis_core::PrefillAttention::default(),
            prefill_linear: ignis_core::PrefillLinear::default(),
            exception_weights: ignis_core::ExceptionWeights::default(),
            prefill_dense_activations: ignis_core::PrefillDenseSwitch::default(),
            prefill_dense_format: ignis_core::PrefillDenseFormat::default(),
            prefill_hc_activations: ignis_core::PrefillHcActivations::Auto,
            prefill_attention_pairs: ignis_core::PrefillAttentionPairs::Auto,
            prefill_graphs: ignis_core::vram::PrefillGraphBudget::default(),
            ngram_hot_bytes: ignis_core::ngram_table::HotBudget::Auto,
            ngram_read_timeout: std::time::Duration::from_secs(1),
            kv_disk_bytes: None,
            kv_disk_restore_floor_tokens: None,
            transfer_pace: None,
        };

        let config = scheduler_config_for_shape("test-model".into(), shape, 64, 32_768, 8);

        assert_eq!(config.serving_chunk_tokens, 512);
        // GitHub #489: and the solo width beside it.
        assert_eq!(config.solo_chunk_tokens, Some(2048));
        let off = EngineShape { prefill_chunk_solo: crate::config::SoloWidth::Auto, ..shape };
        assert_eq!(scheduler_config_for_shape("m".into(), off, 64, 32_768, 8).solo_chunk_tokens, None, "auto unresolved: one width");
        // ADR 0045: and the default cap.
        assert_eq!(config.default_max_tokens, 8_192);
        // GitHub #306: and the decode share, as a fraction.
        assert_eq!(config.decode_share, 0.25);
        // GitHub #769: and the overtake share, as a fraction, with its cap.
        assert_eq!(config.overtake_share, 0.20);
        assert_eq!(config.overtake_max_passes, 3);
        // GitHub #186: the reuse knobs reach the scheduler too -- and the
        // retained slots as the count the leaf's pool reserves (GitHub #215),
        // both kinds in one pool (GitHub #281).
        assert!(config.prompt_reuse);
        assert_eq!(config.retained_slots, 5);
        // GitHub #190: and so does the Interactive TTL.
        assert_eq!(config.retained_interactive_ttl, std::time::Duration::from_secs(60));
    }

    #[test]
    fn the_default_max_tokens_reaches_the_scheduler_on_both_models() {
        // ADR 0045: 38,912 unless named, and a named value -- 8,192 -- on
        // either family's load, through the one shape both build from.
        use ignis_core::compute::ModelFamily;
        let shape_of = |flags: &[&str]| {
            let args: Vec<String> = flags.iter().map(|s| s.to_string()).collect();
            let crate::config::ConfigOutcome::Config(config) = crate::config::resolve(&args, |_| None).expect("resolve")
            else {
                panic!("expected a runnable config");
            };
            EngineShape::from(&config)
        };
        for (flags, cap) in [(&[][..], 38_912), (&["--model-default-max-tokens", "8192"][..], 8_192), (&["--model-default-max-tokens", "0"][..], 0)] {
            let shape = shape_of(flags);
            let flash = shape.for_family(ModelFamily::FlashNext);
            let qwen = shape.with_family_decode_share(ModelFamily::Qwen38_27b);
            for (family, shape) in [("Flash-Next", flash), ("27B", qwen)] {
                assert_eq!(scheduler_config_for_shape("m".into(), shape, 64, 1024, 8).default_max_tokens, cap, "{family} {flags:?}");
            }
        }
    }

    /// The 27B's shape under `rtx5090` with `flags`, as its load is handed it.
    fn rtx5090_27b(flags: &[&str]) -> EngineShape {
        rtx5090_for(ignis_core::compute::ModelFamily::Qwen38_27b, flags)
    }

    /// A start's shape for `family` on the 5090 `resolve` reads, its profile
    /// `auto`'s, under `flags`.
    fn rtx5090_for(family: ignis_core::compute::ModelFamily, flags: &[&str]) -> EngineShape {
        let args: Vec<String> = flags.iter().map(|flag| flag.to_string()).collect();
        let crate::config::ConfigOutcome::Config(config) = crate::config::resolve(&args, |_| None).expect("resolve") else {
            panic!("expected a runnable config");
        };
        EngineShape::from(&config.for_family(family).unwrap_or_else(|e| panic!("{family:?}: {e}")))
    }

    /// #843: an expert model's context adapts where the profile or the
    /// default gave it beside a KV pool nobody named; a context or a pool
    /// the operator named, never. Its ladder steps by the field the 27B's
    /// does, and its shape at a lowered context resolves an `auto` rope
    /// table again over the family's own trained positions: Flash-Next's
    /// (262,144) moves with the context, Qwen4-35B-A3B's (1,048,576) stays
    /// the linear table at any context the ladder plans.
    #[test]
    fn an_expert_models_shape_says_whether_its_context_adapts_and_follows_it() {
        use ignis_core::compute::ModelFamily::{FlashNext, Qwen4_35bA3b};
        use ignis_core::RopeScaling;
        for family in [FlashNext, Qwen4_35bA3b] {
            assert!(rtx5090_for(family, &[]).experts_adapt_context(), "{family:?}: the profile's context");
            assert!(!rtx5090_for(family, &["--model-max-context", "524288"]).experts_adapt_context(), "{family:?}: named");
            assert!(!rtx5090_for(family, &["--vram-kv-pool-bytes", "8000000000"]).experts_adapt_context(), "{family:?}: a sized pool");
            let step = rtx5090_for(family, &["--model-adapt-context-step", "131072"]).adapt_ladder.context_step;
            assert_eq!(step, 131_072, "{family:?}: the field reaches the shape");
        }
        assert!(!EngineShape::default().experts_adapt_context(), "a shape built by hand adapts nothing");

        let qwen4 = rtx5090_for(Qwen4_35bA3b, &[]);
        assert_eq!((qwen4.max_context, qwen4.rope_scaling), (1_048_576, RopeScaling::NONE));
        assert_eq!(qwen4.at_context(Qwen4_35bA3b, 1_048_576), qwen4, "at its own context, itself");
        let lowered = qwen4.at_context(Qwen4_35bA3b, 917_504);
        assert_eq!((lowered.max_context, lowered.rope_scaling), (917_504, RopeScaling::NONE));
        assert_eq!(EngineShape { max_context: qwen4.max_context, ..lowered }, qwen4, "nothing else moves");

        let flash_next = rtx5090_for(FlashNext, &[]);
        assert_eq!((flash_next.max_context, flash_next.rope_scaling.factor()), (589_824, 2.25));
        let lowered = flash_next.at_context(FlashNext, 524_288);
        assert_eq!((lowered.max_context, lowered.rope_scaling.factor()), (524_288, 2.0), "auto re-resolved");
    }

    /// #861: the shape carries the priority its family resolved, the
    /// `rtx5090` profile's (Qwen4-35B-A3B's context pays, Flash-Next's
    /// experts) or the operator's, and names the settings it is ignored
    /// beside: a context they named, a KV pool they sized, or both. At 100,
    /// which lowers nothing, and on a shape built by hand, nothing is.
    #[test]
    fn an_expert_models_shape_carries_its_priority_and_says_what_it_is_ignored_beside() {
        use ignis_core::compute::ModelFamily::{FlashNext, Qwen4_35bA3b};
        assert_eq!(rtx5090_for(Qwen4_35bA3b, &[]).context_priority, 0);
        assert_eq!(rtx5090_for(FlashNext, &[]).context_priority, 100);
        assert_eq!(rtx5090_for(Qwen4_35bA3b, &["--vram-context-priority", "50"]).context_priority, 50);
        assert_eq!(EngineShape::default().context_priority, 100);

        let ignored = |family, flags: &[&str]| rtx5090_for(family, flags).context_priority_ignored();
        assert_eq!(ignored(Qwen4_35bA3b, &[]), None);
        assert_eq!(ignored(Qwen4_35bA3b, &["--model-max-context", "524288"]), Some("model.max_context"));
        assert_eq!(ignored(Qwen4_35bA3b, &["--vram-kv-pool-bytes", "8000000000"]), Some("vram.kv_pool_bytes"));
        assert_eq!(
            ignored(Qwen4_35bA3b, &["--model-max-context", "524288", "--vram-kv-pool-bytes", "8000000000"]),
            Some("model.max_context, vram.kv_pool_bytes")
        );
        assert_eq!(ignored(FlashNext, &["--model-max-context", "524288"]), None, "100 lowers nothing anyway");
        assert_eq!(ignored(FlashNext, &["--model-max-context", "524288", "--vram-context-priority", "0"]), Some("model.max_context"));
        assert_eq!(EngineShape::default().context_priority_ignored(), None);
    }

    /// #843: state saved under the context a profile gave, resumed under the
    /// one an expert model's load lowered it to. No retained slot, KV-RAM
    /// entry or KV-disk file outlives the load that wrote it, so a KV-disk
    /// file put in a later load's directory is the one place the two contexts
    /// could meet: its identity names no context, and the rotary table only
    /// where the context moves it, which is what these shapes give it.
    /// Qwen4-35B-A3B's table stays at any context the ladder plans, so the
    /// file is read; Flash-Next's moves, so the file is refused by name
    /// (the save and the resume through real files:
    /// `kv_disk_transfers::a_file_saved_at_the_profiles_context_is_read_or_refused_by_name_at_an_adapted_one`
    /// in ignis-runtime's CPU suite). Either way a conversation longer than
    /// the lowered context is refused at submission by the limit the
    /// scheduler is given, the lowered one (`SubmitError::ContextExceeded`).
    #[test]
    fn state_saved_at_the_profiles_context_is_read_or_refused_by_name_at_an_adapted_one() {
        use ignis_core::compute::ModelFamily::{FlashNext, Qwen4_35bA3b};
        use ignis_core::{ArtifactHash, BlobIdentity, KvFormat};
        use ignis_runtime::kv_disk::{window_count, BlobKind, DiskIdentity, FileHeader, Refusal};
        let blob = BlobIdentity::of_flash_next_load(ArtifactHash::from_bytes([3; 32]), KvFormat::HqE8_2b, None, None, 0x103);
        let header = |identity: DiskIdentity| FileHeader {
            identity,
            kind: BlobKind::Checkpoint,
            key: [9; 16],
            tokens: 200_000,
            blob_bytes: 8192,
            window_bytes: 4096,
            crcs: (0..window_count(8192, 4096) as u32).collect(),
        };
        // #861: at priority 0 the context may go to its last step, 65,536,
        // which a lowered Flash-Next runs without YaRN at all.
        for (family, lowered_to, read) in [
            (Qwen4_35bA3b, 917_504, Ok(())),
            (Qwen4_35bA3b, 65_536, Ok(())),
            (FlashNext, 524_288, Err(Refusal::Foreign("rope scaling"))),
            (FlashNext, 65_536, Err(Refusal::Foreign("rope scaling"))),
        ] {
            let configured = rtx5090_for(family, &[]);
            let lowered = configured.at_context(family, lowered_to);
            let identity = |shape: &EngineShape| DiskIdentity::of_load(family.model_id(), &blob, shape.rope_scaling, None);
            let written = header(identity(&configured));
            let page = written.encode().expect("a header");
            let restored = FileHeader::decode(&page).expect("it decodes");
            let expected = FileHeader { identity: identity(&lowered), ..written.clone() };
            assert_eq!(restored.check(&identity(&lowered), &expected), read, "{family:?}");
            if let Err(refused) = read {
                assert_eq!(refused.to_string(), "the file was taken under another load: its rope scaling differs");
            }
            // The conversation resumed at the lowered context: one that
            // fills it is refused by the limit, the lowered one.
            let config = scheduler_config_for_shape("m".into(), lowered, 64, 1024, 3);
            let mut scheduler = ConcreteScheduler::with_config(config, Arc::new(ignis_core::MockCompute::new()));
            let resumed = RequestInput {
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
                model: "m".into(),
                tokens: vec![1; lowered_to as usize],
                params: DecodeParams { max_tokens: Some(1), ..DecodeParams::default() },
            };
            match scheduler.submit(resumed, RequestClass::Interactive) {
                Err(ignis_core::types::SubmitError::ContextExceeded { limit, .. }) => assert_eq!(limit, lowered_to, "{family:?}"),
                other => panic!("{family:?}: a conversation of {lowered_to} tokens at a context of {lowered_to}: {other:?}"),
            }
        }
    }

    /// GitHub #619: the head the ladder may adapt is the load's drafter's to
    /// choose, DFlash2's (its shortlist is the step's one move); a load whose
    /// drafter has no head to choose, or that drafts nothing, brings none to
    /// the adaptation, and its shape at the start is itself.
    #[test]
    fn only_dflash2_brings_a_head_to_the_adaptation() {
        use ignis_core::{ProposalHead, Speculation, SpeculativeBackend};
        let shape = rtx5090_27b(&[]);
        assert_eq!(shape.adaptation_start().draft_head, Some(ProposalHead::Full));
        let verify_only =
            EngineShape { speculation: Some(Speculation::new(SpeculativeBackend::VerifyOnly, 7).unwrap()), ..shape };
        let off = EngineShape { speculation: None, ..shape };
        for (what, shape) in [("verify-only", verify_only), ("no speculation", off)] {
            assert_eq!(shape.adaptation_start().draft_head, None, "{what}");
            assert_eq!(shape.at(shape.adaptation_start()), shape, "{what}");
        }
    }

    /// ADR 0063: the shape carries what may adapt, and at an adapted
    /// attempt re-resolves what follows its values -- an `auto` rope table
    /// for the context (ADR 0057; a spelled-out one stays), the host retained
    /// slots nobody named for the lanes (two a lane), the drafter's head.
    #[test]
    fn a_shape_at_an_adapted_attempt_re_resolves_what_follows_its_values() {
        use crate::adaptation::{Adaptable, Attempt};
        use ignis_core::{ProposalHead, RopeScaling};
        let shape = rtx5090_27b(&[]);
        assert_eq!(shape.adaptable, Adaptable::ALL);
        assert_eq!(rtx5090_27b(&["--model-max-context", "131072"]).adaptable, Adaptable { max_context: false, ..Adaptable::ALL });
        assert_eq!(shape.rope_setting, ignis_core::RopeSetting::Auto);
        assert_eq!(shape.adapt_ladder, crate::adaptation::Ladder { context_step: 65_536, spare_tokens: 65_536 });
        let ladder = rtx5090_27b(&["--model-adapt-context-step", "131072", "--vram-adapt-spare-tokens", "0"]).adapt_ladder;
        assert_eq!(ladder, crate::adaptation::Ladder { context_step: 131_072, spare_tokens: 0 }, "the fields reach the shape");
        assert_eq!((shape.max_context, shape.rope_scaling.factor()), (1_048_576, 4.0));
        let start = shape.adaptation_start();
        assert_eq!(
            start,
            Attempt { max_context: 1_048_576, decode_lanes: 8, draft_head: Some(ProposalHead::Full), prefill_chunk_solo: 2048 }
        );
        assert_eq!(shape.at(start), shape, "at its own values, itself");
        // GitHub #489: a wider solo width planned is the shape's from then on.
        let solo = shape.at(Attempt { prefill_chunk_solo: 8192, ..start });
        assert_eq!((solo.prefill_chunk, solo.solo_width()), (2048, 8192));
        assert_eq!(solo.prefill_chunk_solo, crate::config::SoloWidth::Tokens(8192));
        let named = EngineShape { prefill_chunk_solo: crate::config::SoloWidth::Tokens(8192), ..shape };
        assert_eq!(named.at(start).solo_width(), 2048, "a named width dropped to the prefill chunk");
        assert_eq!(named.at(Attempt { prefill_chunk_solo: 8192, ..start }), named, "or kept");

        let narrower = shape.at(Attempt { max_context: 786_432, ..start });
        assert_eq!((narrower.max_context, narrower.rope_scaling.factor()), (786_432, 3.0), "auto re-resolved");
        assert_eq!(shape.at(Attempt { max_context: 196_608, ..start }).rope_scaling, RopeScaling::NONE, "within the trained positions");
        let fixed = rtx5090_27b(&["--model-rope-scaling", "yarn:4"]);
        assert!(!fixed.rope_setting.is_auto());
        assert_eq!(fixed.at(Attempt { max_context: 786_432, ..start }).rope_scaling, fixed.rope_scaling, "a spelled-out table stays");

        // The encoder's item bound stays within the envelope at the context
        // the load runs, as the processor it serves does (`load::serve_vision`).
        let wide = ignis_core::Vision::new(131_072).unwrap().with_item_max_tokens(131_072);
        let seen = EngineShape { vision: Some(wide), ..shape };
        let item = |context| seen.at(Attempt { max_context: context, ..start }).vision.map(|v| v.item_max_tokens());
        assert_eq!(item(65_536), Some(65_536), "the adapted envelope");
        assert_eq!(item(196_608), Some(131_072), "the vision envelope, below the context");
        let unbounded = EngineShape { vision: Some(ignis_core::Vision::default()), ..shape };
        assert_eq!(unbounded.at(Attempt { max_context: 65_536, ..start }).vision, Some(ignis_core::Vision::default()), "none named: the leaf reads the envelope");

        let one = shape.at(Attempt { decode_lanes: 1, ..start });
        assert_eq!((one.decode_lanes_for(ignis_core::compute::ModelFamily::Qwen38_27b), one.retained_host_slots), (1, 2));
        assert_eq!((one.max_context, one.rope_scaling), (shape.max_context, shape.rope_scaling));
        let named = rtx5090_27b(&["--reuse-retained-host", "16"]);
        assert_eq!(named.at(Attempt { decode_lanes: 1, ..start }).retained_host_slots, 16, "a named count stays");
        let off = rtx5090_27b(&["--reuse-prompt", "off"]);
        assert_eq!(off.at(Attempt { decode_lanes: 1, ..start }).retained_host_slots, 0, "reuse off keeps none");

        let full = shape.at(Attempt { draft_head: Some(ProposalHead::Full), ..start });
        assert_eq!(full, shape);
        let short = Attempt { draft_head: Some(ProposalHead::Shortlist), ..start };
        assert_eq!(shape.at(short).speculation.map(|s| s.proposal_head()), Some(ProposalHead::Shortlist));
    }

    /// GitHub #336: a load's scheduler holds no more requests in flight, in
    /// one prefill batch or on a pool slot than the load has lanes -- the
    /// 27B's as its shape names them, 8 when none is, as Flash-Next's.
    #[test]
    fn the_scheduler_takes_the_loads_decode_lanes() {
        use ignis_core::compute::ModelFamily;
        for (named, lanes) in [(1, 1), (2, 2), (8, 8), (0, 8)] {
            let shape = EngineShape { decode_lanes: named, ..EngineShape::default() };
            let config = scheduler_config_for_shape("m".into(), shape, 64, 1024, shape.decode_lanes_for(ModelFamily::Qwen38_27b));
            assert_eq!(
                (config.max_in_flight, config.max_prefill_batch, config.resident_slot_capacity),
                (lanes, lanes, lanes as u32),
                "the 27B at {named} lanes named"
            );
        }
        let flash = EngineShape::default().for_family(ModelFamily::FlashNext);
        let config = scheduler_config_for_shape("m".into(), flash, 64, 1024, flash.decode_lanes_for(ModelFamily::FlashNext));
        assert_eq!((config.max_in_flight, config.resident_slot_capacity), (3, 3), "Flash-Next's own 3");
        // Eight lanes are the scheduler's own defaults: the 27B's default load
        // admits as it did before its lanes were a setting.
        let eight = scheduler_config_for_shape("m".into(), EngineShape::default(), 64, 1024, 8);
        let default = SchedulerConfig::default();
        assert_eq!(
            (eight.max_in_flight, eight.max_prefill_batch, eight.resident_slot_capacity),
            (default.max_in_flight, default.max_prefill_batch, default.resident_slot_capacity)
        );
    }

    #[test]
    fn prompt_reuse_off_reaches_the_scheduler_config() {
        let crate::config::ConfigOutcome::Config(off) =
            crate::config::resolve(&["--reuse-prompt".to_owned(), "off".to_owned()], |_| None)
                .expect("resolve")
        else {
            panic!("expected a runnable config");
        };
        let shape = EngineShape::from(&off);
        let config = scheduler_config_for_shape("test-model".into(), shape, 64, 32_768, 8);
        assert!(!config.prompt_reuse);
        assert_eq!(config.retained_slots, 0, "reuse off reserves no retained slot");
    }

    // ── the VRAM plan (GitHub #210) ──────────────────────────────────────

    #[cfg(feature = "cuda")]
    #[test]
    fn the_leaf_reserves_the_retained_slots_the_scheduler_hands_out() {
        // GitHub #215, #281: the leaf reserves each kind and the scheduler
        // hands out all of them -- a slot the scheduler names is one the
        // pool holds.
        let shape = EngineShape {
            retained_device_slots: 2,
            retained_host_slots: 3,
            ..EngineShape::default()
        };
        let leaf = leaf_config_for_shape(shape, 1 << 30);
        assert_eq!((leaf.retained_device_slots, leaf.retained_host_slots), (2, 3));
        assert_eq!(scheduler_config_for_shape("m".into(), shape, 64, 1024, 8).retained_slots, 5);
    }

    /// GitHub #336: the 27B's leaf -- its pool's slots and its model's widest
    /// round -- takes the shape's lanes, and the 27B's own 8 when none is
    /// named; Flash-Next's 3 is never the 27B's.
    #[cfg(feature = "cuda")]
    #[test]
    fn the_27bs_leaf_takes_the_shapes_decode_lanes() {
        let lanes = |decode_lanes| leaf_config_for_shape(EngineShape { decode_lanes, ..EngineShape::default() }, 1 << 30).slot_count;
        assert_eq!(lanes(0), ignis_core::N_DECODE_LANES as u32);
        assert_eq!(lanes(2), 2);
        assert_eq!(lanes(1), 1);
        assert_eq!(EngineShape::default().decode_lanes_for(ignis_core::compute::ModelFamily::FlashNext), 3);
    }

    #[test]
    fn the_plan_lines_carry_every_reservation_the_leaf_planned() {
        let reserved = ignis_runtime::ReservedBytes {
            workspace: 1,
            trellis_workspace: 2,
            trellis_dense: 12,
            tma_descriptors: 13,
            media_embedding: 3,
            sampling: 4,
            decode_graph: 5,
            verify_round: 6,
            drafter_round: 7,
            mixed_graphs: 14,
            lane_state: 8,
            retained_slots: 10,
            hq_residual_window: 11,
            kv_pool: 1 << 40,
        };
        let lines = vram_lines(100, 9, reserved);
        assert_eq!(
            lines.entries().map(|(_, bytes)| bytes),
            [
                100,
                9,
                1,
                2,
                12,
                13,
                3,
                4,
                5,
                6,
                7,
                14,
                // The draft length's graphs and the prompt chunk graphs: the
                // Flash-Next program's alone.
                0,
                0,
                8,
                10,
                11,
                ignis_runtime::LOAD_RESIDUAL_BYTES,
            ],
            "every line in plan order, and never the KV pool the plan sizes itself"
        );
    }

    /// One retained image at the serving shape (hq-e8-2b, DFlash2), as the
    /// host block packs it.
    const HOST_IMAGE_BYTES: u64 = 232_532_224;
    /// A default load's retained slots: none in VRAM, the host ones in their
    /// pinned block.
    const DEFAULT_RETAINED: RetainedSlotsPlan = RetainedSlotsPlan {
        device_slots: crate::config::DEFAULT_RETAINED_DEVICE_SLOTS,
        host_slots: crate::config::DEFAULT_RETAINED_HOST_SLOTS,
        host_bytes: crate::config::DEFAULT_RETAINED_HOST_SLOTS as u64 * HOST_IMAGE_BYTES,
    };

    fn captured_vram_plan(plan: &ignis_core::VramPlan) -> Vec<serde_json::Value> {
        captured_adapted_vram_plan(plan, &[])
    }

    fn captured_adapted_vram_plan(plan: &ignis_core::VramPlan, adapted: &[crate::adaptation::AdaptStep]) -> Vec<serde_json::Value> {
        use tracing_subscriber::layer::SubscriberExt;
        let sink = std::sync::Arc::new(ignis_logging::MemorySink::new());
        let subscriber =
            tracing_subscriber::registry().with(ignis_logging::JsonLayer::new(sink.clone()));
        tracing::subscriber::with_default(subscriber, || log_vram_plan(plan, DEFAULT_RETAINED, RELOAD_START, adapted, None));
        sink.lines()
            .iter()
            .map(|line| serde_json::from_str(line).expect("valid json"))
            .collect()
    }

    /// Where a 27B reload's plan started (GitHub #324, #604), as it does under
    /// WSL: the context measured at 519,270,400 bytes, and no per-process
    /// figure, so what the plan charges again for the context and the 27B's
    /// state is added back.
    const RELOAD_START: ignis_runtime::PlanStart = ignis_runtime::PlanStart {
        free_at_start_bytes: 30 << 30,
        held: ignis_runtime::ProcessHeld { bytes: 577_998_848, source: ignis_runtime::HeldSource::ChargedAgain },
        context: ignis_runtime::ContextCharge { bytes: 519_270_400, source: ignis_runtime::ContextSource::Measured },
    };

    /// The host plan refused on 2026-10-13: 41.6 GB available.
    fn starved_plan() -> ignis_core::residency::HostPlanError {
        ignis_core::residency::plan_host(&ignis_core::residency::HostPlanRequest {
            available_physical_bytes: 41_632_530_432,
            scope: "qwen38flashnext",
            token_embedding_bytes: 0,
            vision_tower_bytes: 0,
            vision_pool_bytes: 0,
            expert_pool_bytes: 37_795_446_784,
            load_staging_bytes: 0,
            ngram_hot_rows_bytes: 1 << 30,
            staging_bytes: 64 << 20,
            retained_host_slots_bytes: 1_040_115_712,
            kv_ram_arena_bytes: 2 << 30,
            margin_bytes: ignis_core::residency::DEFAULT_HOST_MARGIN_BYTES,
        })
        .expect_err("short of RAM")
    }

    /// The one event [`log_host_plan_refused`] logs for `refusal`.
    fn refusal_event(refusal: &ignis_core::residency::HostPlanError) -> serde_json::Value {
        use tracing_subscriber::layer::SubscriberExt;
        let sink = std::sync::Arc::new(ignis_logging::MemorySink::new());
        let subscriber = tracing_subscriber::registry().with(ignis_logging::JsonLayer::new(sink.clone()));
        tracing::subscriber::with_default(subscriber, || log_host_plan_refused(refusal, None));
        let mut events: Vec<serde_json::Value> =
            sink.lines().iter().map(|line| serde_json::from_str(line).expect("valid json")).collect();
        assert_eq!(events.len(), 1, "{events:?}");
        events.remove(0)
    }

    #[test]
    fn a_refused_host_plan_logs_every_line_in_bytes_beside_the_persons_message() {
        let refusal = starved_plan();
        let event = refusal_event(&refusal);
        assert_eq!(event["event_name"], "ignis.runtime.flash_next_host_plan_refused");
        assert_eq!(event["severity_text"], "WARN");
        assert_eq!(event["body"], refusal.to_string(), "the message a person reads");
        let attributes = &event["attributes"];
        for (field, bytes) in [
            ("available_bytes", 41_632_530_432u64),
            ("planned_bytes", 42_123_896_832),
            ("margin_bytes", 4 << 30),
            ("needed_bytes", 46_418_864_128),
            ("short_bytes", 4_786_333_696),
            ("expert_pool_bytes", 37_795_446_784),
            ("load_staging_bytes", 0),
            ("ngram_hot_rows_bytes", 1 << 30),
            ("staging_bytes", 64 << 20),
            ("retained_host_slots_bytes", 1_040_115_712),
            ("kv_ram_arena_bytes", 2 << 30),
        ] {
            assert_eq!(attributes[field], bytes, "{field}: {attributes}");
        }
        assert_eq!(attributes["crossing_line"], "expert_pool");
    }

    /// ADR 0062: the 27B's host plan holds its token embedding, the host
    /// retained slots and the KV-RAM arena it pins, KV-disk's staging only
    /// with the tier on, against the shape's margin; the refusal names the
    /// 27B's own flags.
    #[test]
    fn the_27b_host_plan_holds_its_table_its_reuse_lines_and_kv_disks_staging_when_on() {
        const TABLE: u64 = 1_350_860_800;
        let shape = EngineShape {
            host_pool_bytes: 8 << 30,
            host_margin_bytes: 3 << 30,
            ..EngineShape::default()
        };
        let request = qwen27b_host_request(64 << 30, TABLE, 0, 2_080_000_000, &shape);
        assert_eq!(request.scope, "qwen38");
        assert_eq!(request.token_embedding_bytes, TABLE);
        assert_eq!(request.retained_host_slots_bytes, 2_080_000_000);
        assert_eq!(request.kv_ram_arena_bytes, 8 << 30);
        assert_eq!(request.margin_bytes, 3 << 30);
        assert_eq!(request.staging_bytes, 0, "KV-disk is off on the 27B unless named");
        assert_eq!(
            (request.expert_pool_bytes, request.load_staging_bytes, request.ngram_hot_rows_bytes),
            (0, 0, 0),
            "no experts and no n-gram table"
        );
        let with_disk = EngineShape { kv_disk_bytes: Some(4 << 30), ..shape };
        assert_eq!(
            qwen27b_host_request(64 << 30, TABLE, 0, 0, &with_disk).staging_bytes,
            ignis_runtime::kv_disk::STAGING_BYTES
        );

        let refusal = ignis_core::residency::plan_host(&qwen27b_host_request(1 << 30, TABLE, 0, 0, &shape))
            .expect_err("a GiB cannot hold the table beside the margin");
        assert!(refusal.to_string().contains("(--qwen38-model-host-margin-bytes)"), "{refusal}");

        // ADR 0075 (GitHub #414): the `host` residency's tower, on its own line.
        const TOWER: u64 = 297_000_960;
        let request = qwen27b_host_request(64 << 30, TABLE, TOWER, 0, &shape);
        assert_eq!((request.token_embedding_bytes, request.vision_tower_bytes), (TABLE, TOWER));
        let refusal = ignis_core::residency::plan_host(&qwen27b_host_request((3 << 30) + TABLE + (100 << 20), TABLE, TOWER, 0, &shape))
            .expect_err("the table fits beside the 3 GiB margin, the tower does not");
        let ignis_core::residency::HostPlanError::BelowMargin { crossing_line, .. } = &refusal;
        assert_eq!(*crossing_line, "vision_tower", "{refusal}");
        assert!(refusal.to_string().contains("--vision-residency device"), "{refusal}");

        // GitHub #415: and its embedding pool, host-mapped, on a line of its
        // own: the pool as the leaf sizes it, one envelope-wide item of 5,120
        // BF16 rows unless named, at the shape's context.
        use ignis_core::VisionResidency;
        let at = |residency: VisionResidency, vision: ignis_core::Vision| EngineShape {
            vision: Some(vision.with_residency(residency)),
            max_context: 262_144,
            ..shape
        };
        let envelope = ignis_core::Vision::new(4096).unwrap();
        let request = qwen27b_host_request(64 << 30, TABLE, TOWER, 0, &at(VisionResidency::Host, envelope));
        assert_eq!(request.vision_pool_bytes, 4096 * 5120 * 2, "one 4,096-token item, 32 column pages");
        let named = at(VisionResidency::Host, envelope.with_pool_bytes(640 << 20));
        assert_eq!(qwen27b_host_request(64 << 30, TABLE, TOWER, 0, &named).vision_pool_bytes, 640 << 20);
        let device = at(VisionResidency::Device, envelope.with_pool_bytes(640 << 20));
        assert_eq!(qwen27b_host_request(64 << 30, TABLE, 0, 0, &device).vision_pool_bytes, 0, "a VRAM line under device");
        assert_eq!(qwen27b_host_request(64 << 30, TABLE, 0, 0, &shape).vision_pool_bytes, 0, "none without vision");
        // The table and the tower fit beside the margin, the pool does not.
        let refusal = ignis_core::residency::plan_host(&qwen27b_host_request(
            (3 << 30) + TABLE + TOWER + (10 << 20),
            TABLE,
            TOWER,
            0,
            &at(VisionResidency::Host, envelope),
        ))
        .expect_err("the pool does not fit");
        let ignis_core::residency::HostPlanError::BelowMargin { crossing_line, .. } = &refusal;
        assert_eq!(*crossing_line, "vision_pool", "{refusal}");
        assert_eq!(refusal.short_bytes(), 4096 * 5120 * 2 - (10 << 20) + (8 << 30), "the pool's bytes and the arena's after it");
        assert!(refusal.to_string().contains("--vision-residency device"), "{refusal}");
    }

    /// GitHub #415: `--vision-embedding-pool-mib` sizes the host-mapped pool
    /// under `host` with the default and the floor it has on the device: one
    /// envelope-wide item unless named, and a named pool below it raised to it.
    #[test]
    fn the_embedding_pool_mib_sizes_the_host_plans_pool_line_under_host() {
        let pool = |flags: &[&str]| {
            qwen27b_host_request(64 << 30, 1_350_860_800, 297_000_960, 0, &rtx5090_27b(flags)).vision_pool_bytes
        };
        let host = ["--vision-enabled", "--vision-max-tokens", "4096", "--vision-residency", "host"];
        assert_eq!(pool(&host), 4096 * 5120 * 2, "the default: one envelope-wide item");
        assert_eq!(pool(&[&host[..], &["--vision-embedding-pool-mib", "640"]].concat()), 640 << 20);
        assert_eq!(pool(&[&host[..], &["--vision-embedding-pool-mib", "1"]].concat()), 4096 * 5120 * 2, "raised to the floor");
        let device = ["--vision-enabled", "--vision-max-tokens", "4096", "--vision-residency", "device", "--vision-embedding-pool-mib", "640"];
        assert_eq!(pool(&device), 0, "the device's pool is a VRAM line");
        let text_only = qwen27b_host_request(64 << 30, 1_350_860_800, 0, 0, &{
            let mut shape = rtx5090_27b(&host);
            shape.vision = None;
            shape
        });
        assert_eq!(text_only.vision_pool_bytes, 0, "no vision, no pool");
    }

    /// A pin the host refuses after its plan passed (the OS may decline to lock
    /// memory it reports available) fails with the plan's own figures and flag
    /// beside the materialize error, not the bare error.
    #[test]
    fn a_pin_the_host_refuses_after_the_plan_passed_reads_with_the_plans_figures() {
        let shape = EngineShape { host_pool_bytes: 8 << 30, ..EngineShape::default() };
        let request = qwen27b_host_request(64 << 30, 1_350_864_896, 0, 0, &shape);
        let host = ignis_core::residency::plan_host(&request).expect("64 GiB holds the plan");
        let message = qwen27b_pin_refused("the host cannot pin that much memory", &request, host.total_bytes);
        assert!(message.starts_with("materialize weights: the host cannot pin that much memory; "), "{message}");
        assert!(message.contains(&format!("{} bytes of pinned host memory", host.total_bytes)), "{message}");
        assert!(message.contains("the token embedding 1350864896 bytes"), "{message}");
        assert!(message.contains(&format!("{} bytes available", 64u64 << 30)), "{message}");
        assert!(message.contains("(--qwen38-model-host-margin-bytes)"), "{message}");
        assert!(!message.contains("vision tower"), "no tower, no word of one: {message}");
        // ADR 0075: a `host` start's pin counted the tower too, and says so.
        let request = qwen27b_host_request(64 << 30, 1_350_864_896, 297_000_960, 0, &shape);
        let host = ignis_core::residency::plan_host(&request).expect("64 GiB holds the plan");
        let message = qwen27b_pin_refused("the host cannot pin that much memory", &request, host.total_bytes);
        assert!(message.contains("the token embedding 1350864896 bytes, the vision tower 297000960 bytes)"), "{message}");
        // GitHub #415: and the embedding pool its model load pins after.
        let hosted = EngineShape { vision: Some(host_vision(4096)), max_context: 262_144, ..shape };
        let request = qwen27b_host_request(64 << 30, 1_350_864_896, 297_000_960, 0, &hosted);
        let host = ignis_core::residency::plan_host(&request).expect("64 GiB holds the plan");
        let message = qwen27b_pin_refused("the host cannot pin that much memory", &request, host.total_bytes);
        assert!(
            message.contains(
                "the token embedding 1350864896 bytes, the vision tower 297000960 bytes, the embedding pool 41943040 bytes)"
            ),
            "{message}"
        );
    }

    /// ADR 0075: a `host` start whose pin the host refuses after the plan
    /// passed names both ways out, as the plan's refusal and the leaf's do:
    /// the device residency and vision off. A pin with no vision in it names
    /// neither.
    #[test]
    fn a_pin_the_host_refuses_under_the_host_residency_names_both_ways_out() {
        const WAYS_OUT: &str = "keep the vision tower and its embedding pool in VRAM \
                                (vision.residency: device, --vision-residency device), turn vision off";
        let shape = EngineShape { host_pool_bytes: 8 << 30, ..EngineShape::default() };
        let hosted = EngineShape { vision: Some(host_vision(4096)), max_context: 262_144, ..shape };
        for (label, tower, shape) in [("tower", 297_000_960, &shape), ("tower and pool", 297_000_960, &hosted)] {
            let request = qwen27b_host_request(64 << 30, 1_350_864_896, tower, 0, shape);
            let host = ignis_core::residency::plan_host(&request).expect("64 GiB holds the plan");
            let message = qwen27b_pin_refused("the host cannot pin that much memory", &request, host.total_bytes);
            assert!(message.contains(WAYS_OUT), "{label}: {message}");
        }
        let request = qwen27b_host_request(64 << 30, 1_350_864_896, 0, 0, &shape);
        let host = ignis_core::residency::plan_host(&request).expect("64 GiB holds the plan");
        let message = qwen27b_pin_refused("the host cannot pin that much memory", &request, host.total_bytes);
        assert!(!message.contains("--vision-residency"), "no vision, no way out of it: {message}");
    }

    /// A vision envelope of `tokens` under the `host` residency.
    fn host_vision(tokens: u32) -> ignis_core::Vision {
        ignis_core::Vision::new(tokens).unwrap().with_residency(ignis_core::VisionResidency::Host)
    }

    /// The one event [`log_qwen27b_host_plan_refused`] logs: the 27B's lines
    /// in bytes beside the person's message.
    #[test]
    fn a_refused_27b_host_plan_logs_its_lines_in_bytes_beside_the_persons_message() {
        use tracing_subscriber::layer::SubscriberExt;
        let shape = EngineShape {
            host_pool_bytes: 8 << 30,
            vision: Some(host_vision(4096)),
            max_context: 262_144,
            ..EngineShape::default()
        };
        let refusal =
            ignis_core::residency::plan_host(&qwen27b_host_request(10 << 30, 1_350_860_800, 297_000_960, 1 << 30, &shape))
                .expect_err("short of the arena");
        let sink = std::sync::Arc::new(ignis_logging::MemorySink::new());
        let subscriber = tracing_subscriber::registry().with(ignis_logging::JsonLayer::new(sink.clone()));
        tracing::subscriber::with_default(subscriber, || {
            log_qwen27b_host_plan_refused(&refusal, Some(ignis_core::VisionResidency::Host))
        });
        let events: Vec<serde_json::Value> =
            sink.lines().iter().map(|line| serde_json::from_str(line).expect("valid json")).collect();
        assert_eq!(events.len(), 1, "{events:?}");
        let event = &events[0];
        assert_eq!(event["event_name"], "ignis.runtime.qwen27b_host_plan_refused");
        assert_eq!(event["severity_text"], "WARN");
        assert_eq!(event["body"], refusal.to_string());
        let attributes = &event["attributes"];
        for (field, bytes) in [
            ("available_bytes", 10u64 << 30),
            ("embedding_table_bytes", 1_350_860_800),
            ("vision_tower_bytes", 297_000_960),
            ("vision_pool_bytes", 41_943_040),
            ("staging_bytes", 0),
            ("retained_host_slots_bytes", 1 << 30),
            ("kv_ram_arena_bytes", 8 << 30),
            ("margin_bytes", 4 << 30),
        ] {
            assert_eq!(attributes[field], bytes, "{field}: {attributes}");
        }
        assert_eq!(attributes["crossing_line"], "kv_ram_arena");
        assert_eq!(attributes["vision_residency"], "host");
    }

    /// ADR 0075 (GitHub #414): the 27B's host plan event says where the load
    /// keeps its vision tower and how many bytes the tower's own line holds,
    /// and (GitHub #415) the embedding pool's; a text load names no residency.
    #[test]
    fn the_27b_host_plan_event_carries_the_vision_residency_and_the_towers_and_pools_lines() {
        use tracing_subscriber::layer::SubscriberExt;
        let shape = EngineShape {
            host_pool_bytes: 8 << 30,
            retained_host_slots: 4,
            max_context: 262_144,
            ..EngineShape::default()
        };
        let capture = |tower: u64, vision: Option<ignis_core::VisionResidency>| {
            let shape = EngineShape { vision: vision.map(|residency| host_vision(4096).with_residency(residency)), ..shape };
            let request = qwen27b_host_request(64 << 30, 1_350_860_800, tower, 1 << 30, &shape);
            let host = ignis_core::residency::plan_host(&request).expect("64 GiB holds the plan");
            let sink = std::sync::Arc::new(ignis_logging::MemorySink::new());
            let subscriber = tracing_subscriber::registry().with(ignis_logging::JsonLayer::new(sink.clone()));
            tracing::subscriber::with_default(subscriber, || log_qwen27b_host_plan(&request, &host, &shape, vision));
            let events: Vec<serde_json::Value> =
                sink.lines().iter().map(|line| serde_json::from_str(line).expect("valid json")).collect();
            assert_eq!(events.len(), 1, "{events:?}");
            assert_eq!(events[0]["event_name"], "ignis.runtime.qwen27b_host_plan");
            (events[0]["attributes"].clone(), host.total_bytes)
        };
        let (host, planned) = capture(297_000_960, Some(ignis_core::VisionResidency::Host));
        assert_eq!(host["vision_residency"], "host");
        assert_eq!(host["vision_tower_bytes"], 297_000_960u64);
        assert_eq!(host["vision_pool_bytes"], 41_943_040u64, "one 4,096-token item");
        assert_eq!(host["embedding_table_bytes"], 1_350_860_800u64, "the table's line, not the tower's");
        assert_eq!(host["planned_bytes"], planned);
        assert_eq!(planned, 1_350_860_800 + 297_000_960 + 41_943_040 + (1 << 30) + (8 << 30));
        assert_eq!(host["retained_host_slots"], 4);
        let (device, _) = capture(0, Some(ignis_core::VisionResidency::Device));
        assert_eq!(device["vision_residency"], "device");
        assert_eq!(device["vision_tower_bytes"], 0);
        assert_eq!(device["vision_pool_bytes"], 0, "the device's pool is a VRAM line");
        let (text, _) = capture(0, None);
        assert!(text.get("vision_residency").is_none(), "a text load has no residency: {text}");
        assert_eq!(text["vision_pool_bytes"], 0);
    }

    /// A device-only load (ADR 0054) on a machine with 8.5 GB available: its
    /// ~4.7 GB of layer buffers, the peak, do not fit. The event names them
    /// apart from KV-disk's staging (GitHub #329 item 3).
    #[test]
    fn a_refused_device_only_plan_logs_its_layer_buffers_apart_from_kv_disks_staging() {
        let refusal = ignis_core::residency::plan_host(&ignis_core::residency::HostPlanRequest {
            available_physical_bytes: 8_500_000_000,
            scope: "qwen38flashnext",
            token_embedding_bytes: 0,
            vision_tower_bytes: 0,
            vision_pool_bytes: 0,
            expert_pool_bytes: 0,
            load_staging_bytes: 4_700_000_000,
            ngram_hot_rows_bytes: 1 << 30,
            staging_bytes: 64 << 20,
            retained_host_slots_bytes: 1_040_115_712,
            kv_ram_arena_bytes: 2 << 30,
            margin_bytes: ignis_core::residency::DEFAULT_HOST_MARGIN_BYTES,
        })
        .expect_err("short of RAM");
        let event = refusal_event(&refusal);
        let attributes = &event["attributes"];
        for (field, bytes) in [
            ("planned_bytes", 4_700_000_000u64),
            ("expert_pool_bytes", 0),
            ("load_staging_bytes", 4_700_000_000),
            ("staging_bytes", 64 << 20),
        ] {
            assert_eq!(attributes[field], bytes, "{field}: {attributes}");
        }
        assert_eq!(attributes["crossing_line"], "load_staging");
    }

    fn plan_for(mode: ignis_core::VramMode, free: u64) -> ignis_core::VramPlan {
        plan_at(mode, free, ignis_runtime::CUDA_CONTEXT_BYTES)
    }

    /// [`plan_for`], its `cuda_context` line `context` bytes.
    fn plan_at(mode: ignis_core::VramMode, free: u64, context: u64) -> ignis_core::VramPlan {
        let reserved = ignis_runtime::ReservedBytes {
            workspace: 1 << 30,
            lane_state: 1 << 30,
            retained_slots: u64::from(crate::config::DEFAULT_RETAINED_DEVICE_SLOTS) * 196_880_384,
            ..Default::default()
        };
        let page_bytes = ignis_core::KvFormat::HqE8_2b.page_bytes(ignis_core::KvGeometry::qwen38_27b());
        let arena = move |pages: u32| 4096 + u64::from(pages) * page_bytes;
        ignis_core::plan_vram(&ignis_core::VramRequest {
            mode,
            free_at_start_bytes: free,
            lines: vram_lines(17 << 30, context, reserved),
            kv_page_bytes: page_bytes,
            max_context_tokens: 262_144,
            retained_slots: EngineShape::default().retained_slots(),
            holder_pages: 0,
            kv_pool: None,
            residency: ignis_core::Residency::Resident,
            embedding_pool_named: false,
            kv_arena_bytes: &arena,
            can_page: true,
        })
        .expect("fits")
    }

    #[test]
    fn one_vram_plan_event_carries_every_line_the_mode_and_the_headroom() {
        let plan = plan_at(ignis_core::VramMode::Derived { headroom_bytes: 1 << 30 }, 30 << 30, RELOAD_START.context.bytes);
        let records = captured_vram_plan(&plan);
        assert_eq!(records.len(), 1, "{records:?}");
        let event = &records[0];
        assert_eq!(event["event_name"], "ignis.runtime.vram_plan", "{event}");
        let field = |name: &str| {
            event
                .get(name)
                .or_else(|| event["attributes"].get(name))
                .cloned()
                .unwrap_or_else(|| panic!("no `{name}` in {event}"))
        };
        assert_eq!(field("mode"), "derived");
        assert_eq!(field("free_at_start_bytes"), 30u64 << 30);
        // GitHub #324: of which this process already held so much when NVML
        // read it; GitHub #604: a figure the plan charges again, there being
        // no per-process one, beside a context line that was measured.
        assert_eq!(field("process_held_bytes"), 577_998_848u64);
        assert_eq!(field("process_held_source"), "charged_again");
        assert_eq!(field("cuda_context_bytes"), 519_270_400u64);
        assert_eq!(field("cuda_context_source"), "measured");
        assert_eq!(field("headroom_bytes"), 1u64 << 30);
        assert_eq!(field("budget_bytes"), plan.budget_bytes);
        for (name, bytes) in plan.lines.entries() {
            assert_eq!(field(&format!("{name}_bytes")), bytes, "{name}");
        }
        assert_eq!(field("kv_pool_bytes"), plan.kv_pool_bytes);
        // ADR 0045 (AC 7): the branch the pool was sized by, and its size.
        assert_eq!(field("kv_pool_policy"), "resident");
        assert_eq!(field("kv_pool_pages"), plan.kv_page_count);
        assert_eq!(field("kv_pool_tokens"), u64::from(plan.kv_page_count) * 64);
        assert_eq!(field("total_bytes"), plan.total_bytes);
        assert_eq!(
            field("allocated_at_load_bytes"),
            plan.total_bytes,
            "what Task Manager shows right after load: every line, the retained slots included"
        );
        assert_eq!(field("oversubscribed"), false);
        // GitHub #281: the retained slots of both kinds, and the host block
        // that is none of the VRAM lines above.
        assert_eq!(field("retained_device_slots"), DEFAULT_RETAINED.device_slots);
        assert_eq!(field("retained_host_slots"), DEFAULT_RETAINED.host_slots);
        assert_eq!(field("retained_host_bytes"), DEFAULT_RETAINED.host_bytes);
        // ADR 0063: a load that adapted nothing says so.
        assert_eq!(field("adapted"), "");
    }

    /// ADR 0075 (GitHub #414): a vision load's plan event says where its
    /// tower lives, and a text load's names no residency.
    #[test]
    fn the_vram_plan_event_carries_the_vision_residency() {
        use tracing_subscriber::layer::SubscriberExt;
        let plan = plan_for(ignis_core::VramMode::Derived { headroom_bytes: 1 << 30 }, 30 << 30);
        let capture = |vision: Option<ignis_core::VisionResidency>| {
            let sink = std::sync::Arc::new(ignis_logging::MemorySink::new());
            let subscriber = tracing_subscriber::registry().with(ignis_logging::JsonLayer::new(sink.clone()));
            tracing::subscriber::with_default(subscriber, || log_vram_plan(&plan, DEFAULT_RETAINED, RELOAD_START, &[], vision));
            let events: Vec<serde_json::Value> =
                sink.lines().iter().map(|line| serde_json::from_str(line).expect("valid json")).collect();
            assert_eq!(events[0]["event_name"], "ignis.runtime.vram_plan");
            events[0]["attributes"].clone()
        };
        assert_eq!(capture(Some(ignis_core::VisionResidency::Host))["vision_residency"], "host");
        assert_eq!(capture(Some(ignis_core::VisionResidency::Device))["vision_residency"], "device");
        let text = capture(None);
        assert!(text.get("vision_residency").is_none(), "a text load has no residency: {text}");
    }

    /// ADR 0063 (AC 4): the plan event names every adaptation the load
    /// took, in the order taken, as one list.
    #[test]
    fn the_vram_plan_event_names_the_adaptations_the_load_took() {
        use crate::adaptation::{AdaptStep, Room};
        let plan = plan_for(ignis_core::VramMode::Derived { headroom_bytes: 1 << 30 }, 30 << 30);
        let steps = [
            AdaptStep::DraftHead { from: ignis_core::ProposalHead::Shortlist, to: ignis_core::ProposalHead::Full },
            AdaptStep::DecodeLanes { from: 2, to: 1 },
            AdaptStep::MaxContext { from: 262_144, to: 196_608, context_step: 65_536, room: Room::OneLane },
        ];
        let records = captured_adapted_vram_plan(&plan, &steps);
        assert_eq!(records.len(), 1, "{records:?}");
        assert_eq!(
            records[0]["attributes"]["adapted"],
            "draft_head shortlist -> full, decode_lanes 2 -> 1, max_context 262144 -> 196608 (adapt_context_step 65536, one lane)",
            "{}",
            records[0]
        );
    }

    #[test]
    fn make_s_named_pool_tokens_use_each_model_s_own_bytes_per_token() {
        // `make config` turns a named --vram-kv-pool-bytes into tokens in sh
        // (`mk/kv-pool-tokens.sh`, ADR 0045): its per-token costs are the
        // ones the plan divides a byte count by.
        use ignis_core::KvFormat;
        let script = include_str!("../../../mk/kv-pool-tokens.sh");
        let flash = ignis_core::compute::ModelConfig::qwen38_flash_next();
        let qwen4 = ignis_core::compute::ModelConfig::flash_next_from(
            ignis_core::compute::ModelFamily::Qwen4_35bA3b,
            &ignis_artifact::flash_next::FlashNextGeometry::qwen4_35b_a3b(),
        );
        let qwen = ignis_core::KvGeometry::qwen38_27b();
        for (case, bytes) in [
            ("qwen4:bf16", qwen4.paged_sections(KvFormat::Bf16).bytes_per_token()),
            ("qwen4:*", qwen4.paged_sections(KvFormat::HqE8_2b).bytes_per_token()),
            ("flash-next:bf16", flash.paged_sections(KvFormat::Bf16).bytes_per_token()),
            ("flash-next:*", flash.paged_sections(KvFormat::HqE8_2b).bytes_per_token()),
            ("27b:bf16", KvFormat::Bf16.bytes_per_token(qwen)),
            ("*", KvFormat::HqE8_2b.bytes_per_token(qwen)),
        ] {
            let line = format!("{case}) per_token={bytes} ;;");
            assert!(script.contains(&line), "`{line}` missing from mk/kv-pool-tokens.sh");
        }
    }

    #[test]
    fn the_flash_next_plan_event_says_which_branch_the_pool_took_and_its_size() {
        // ADR 0045 (AC 7): `ignis.runtime.flash_next_plan` carries the policy,
        // the pool's pages and tokens, on a plan the load's own call builds.
        const PAGE: u64 = 4_224 * 64;
        let arena = |pages: u32| 4_096 + u64::from(pages) * PAGE;
        const CONTEXT: u64 = 519_270_400;
        let lines = ignis_core::VramLines {
            weights: 5 << 30,
            cuda_context: CONTEXT,
            workspace: 2 << 30,
            lane_state: 400 << 20,
            ..Default::default()
        };
        let plan_of = |expert_pool_bytes: u64, free_at_start_bytes: u64| {
            ignis_core::plan_vram(&ignis_core::VramRequest {
                mode: ignis_core::VramMode::Derived { headroom_bytes: 4 << 30 },
                free_at_start_bytes,
                lines,
                kv_page_bytes: PAGE,
                max_context_tokens: 262_144,
                retained_slots: 8,
                holder_pages: 0,
                kv_pool: None,
                residency: ignis_core::Residency::Experts(ignis_core::ExpertResidency {
                    expert_pool_bytes,
                    staging_ring_bytes: 1_497 << 20,
                    table_bytes: 3 << 20,
                    decode_lanes: 3,
                }),
                embedding_pool_named: false,
                kv_arena_bytes: &arena,
                can_page: true,
            })
            .expect("fits")
        };
        let plan_at = |free_at_start_bytes: u64| plan_of(37 << 30, free_at_start_bytes);
        // GitHub #604: Flash-Next after a 27B where the driver reports the
        // process: its figure, capped at the context Flash-Next charges again.
        let start = ignis_runtime::PlanStart {
            free_at_start_bytes: 31 << 30,
            held: ignis_runtime::ProcessHeld { bytes: CONTEXT, source: ignis_runtime::HeldSource::PerProcess },
            context: ignis_runtime::ContextCharge { bytes: CONTEXT, source: ignis_runtime::ContextSource::Measured },
        };
        use ignis_core::compute::ModelFamily;
        use ignis_core::residency::ClassSet;
        let event_of_load = |family: ModelFamily,
                             plan: &ignis_core::VramPlan,
                             context: &crate::adaptation::ExpertContext,
                             experts: PlannedExperts| {
            use tracing_subscriber::layer::SubscriberExt;
            let sink = std::sync::Arc::new(ignis_logging::MemorySink::new());
            let subscriber = tracing_subscriber::registry().with(ignis_logging::JsonLayer::new(sink.clone()));
            tracing::subscriber::with_default(subscriber, || {
                log_flash_next_plan(family, plan, 0.5, 3, "off", DrafterBytes::default(), experts, start, None, context)
            });
            let records: Vec<serde_json::Value> =
                sink.lines().iter().map(|line| serde_json::from_str(line).expect("json")).collect();
            assert_eq!(records.len(), 1, "{records:?}");
            let event = records[0].clone();
            assert_eq!(event["event_name"], "ignis.runtime.flash_next_plan", "{event}");
            move |name: &str| {
                event.get(name).or_else(|| event["attributes"].get(name)).cloned().unwrap_or_else(|| panic!("no `{name}` in {event}"))
            }
        };
        // Flash-Next's 37 GiB of trellis experts, streamed.
        let trellis = PlannedExperts { format: ClassSet::Trellis, bytes: 37 << 30 };
        let event_of_context = |family: ModelFamily, plan: &ignis_core::VramPlan, context: &crate::adaptation::ExpertContext| {
            event_of_load(family, plan, context, trellis)
        };
        let event_of = |family: ModelFamily, plan: &ignis_core::VramPlan| event_of_context(family, plan, &Default::default());
        let plan = plan_at(31 << 30);
        let field = event_of(ModelFamily::FlashNext, &plan);
        assert_eq!(field("adapted"), "", "a load that adapted nothing says so");
        // GitHub #923: and a cache at or above its floor says it is not below.
        assert_eq!(field("expert_cache_below_floor"), false);
        // #842 (story 23): the experts' format, and their bytes beside the
        // cache that streams them.
        assert_eq!((field("expert_format"), field("expert_bytes")), ("trellis".into(), (37u64 << 30).into()));
        assert_eq!((field("model"), field("body")), ("qwen3.8-flash-next".into(), "flash-next vram plan".into()));
        assert_eq!(field("kv_pool_policy"), "offloaded");
        assert_eq!(field("kv_pool_pages"), 8_192);
        assert_eq!(field("kv_pool_tokens"), 524_288);
        assert_eq!(field("kv_pool_bytes"), arena(8_192));
        assert_eq!(field("expert_cache_bytes"), plan.expert_cache_bytes);
        assert_eq!(field("residency_fixed_bytes"), 1_500u64 << 20);
        assert_eq!(field("prefill_staging_bytes"), 1_497u64 << 20);
        assert_eq!(field("budget_bytes"), 27u64 << 30);
        assert_eq!(field("pool_bytes"), arena(8_192) + (400 << 20));
        assert_eq!(field("lanes"), 3);
        assert_eq!(field("oversubscribed"), false);
        assert_eq!(field("process_held_bytes"), CONTEXT);
        // GitHub #943: no INT8 copies on a load whose mixes do not read the prompt INT8 by INT8.
        assert_eq!(field("trellis_dense_bytes"), 0);
        assert_eq!(field("process_held_source"), "per_process");
        assert_eq!(field("cuda_context_bytes"), CONTEXT);
        assert_eq!(field("cuda_context_source"), "measured");

        // GitHub #329 item 2: resident, the residency is device-only and
        // stages nothing, so the event shows no ring and the pool has its
        // bytes: the budget less the lines, the tables and the experts.
        let plan = plan_at(96 << 30);
        let field = event_of(ModelFamily::FlashNext, &plan);
        assert_eq!(field("kv_pool_policy"), "resident");
        assert_eq!(field("prefill_staging_bytes"), 0);
        assert_eq!(field("residency_fixed_bytes"), 3u64 << 20);
        let rest = (92u64 << 30) - lines.total() - (3 << 20) - (37 << 30);
        assert_eq!(field("kv_pool_pages"), (rest - 4_096) / PAGE);

        // GitHub #804: Qwen4-35B-A3B's start says so too, by its own name:
        // its 11 GiB of experts are resident where Flash-Next's stream.
        let field = event_of(ModelFamily::Qwen4_35bA3b, &plan_of(11 << 30, 31 << 30));
        assert_eq!((field("model"), field("body")), ("qwen4-35b-a3b".into(), "qwen4-35b-a3b vram plan".into()));
        assert_eq!((field("kv_pool_policy"), field("expert_cache_bytes")), ("resident".into(), (11u64 << 30).into()));
        assert_eq!(field("prefill_staging_bytes"), 0);

        // #843 (ADR 0063): a context lowered to hold every expert is named
        // beside the plan it kept, as the 27B's plan event names its own.
        let lowered = crate::adaptation::AdaptStep::MaxContext {
            from: 1_048_576,
            to: 917_504,
            context_step: 65_536,
            room: crate::adaptation::Room::EveryExpert,
        };
        let context = crate::adaptation::ExpertContext {
            configured: 1_048_576,
            kept: 917_504,
            priority: 0,
            adapted: vec![lowered],
            ..Default::default()
        };
        let field = event_of_context(ModelFamily::Qwen4_35bA3b, &plan_of(11 << 30, 31 << 30), &context);
        assert_eq!(field("adapted"), "max_context 1048576 -> 917504 (adapt_context_step 65536, every expert in VRAM)");
        // #861: beside it the context configured and kept, the priority that
        // lowered it, and the experts' bytes the plan leaves off the card.
        assert_eq!((field("max_context_configured"), field("max_context")), (1_048_576.into(), 917_504.into()));
        assert_eq!((field("context_priority"), field("context_priority_ignored")), (0.into(), "".into()));
        assert_eq!(field("experts_offloaded_bytes"), 0);

        // A priority ignored beside a context the operator named: said so,
        // and the experts offloaded, named; GitHub #923: and a cache below
        // its floor, which started with a warning.
        let context = crate::adaptation::ExpertContext {
            configured: 524_288,
            kept: 524_288,
            priority: 0,
            priority_ignored: Some("model.max_context"),
            experts_offloaded_bytes: 3 << 30,
            adapted: Vec::new(),
            expert_split: ExpertSplitLine::default(),
            staging_ring_bytes: 0,
            expert_cache_below_floor: true,
        };
        let field = event_of_context(ModelFamily::Qwen4_35bA3b, &plan, &context);
        assert_eq!((field("context_priority_ignored"), field("adapted")), ("model.max_context".into(), "".into()));
        assert_eq!(field("experts_offloaded_bytes"), 3u64 << 30);
        assert_eq!(field("expert_cache_below_floor"), true);

        // #842 (story 23): NVFP4 experts by their name, every one of them in
        // the cache.
        let nvfp4 = PlannedExperts { format: ClassSet::Nvfp4, bytes: 11 << 30 };
        let field = event_of_load(ModelFamily::Qwen4_35bA3b, &plan_of(11 << 30, 31 << 30), &Default::default(), nvfp4);
        assert_eq!((field("expert_format"), field("expert_bytes")), ("nvfp4".into(), (11u64 << 30).into()));
        assert_eq!(field("expert_cache_bytes"), field("expert_bytes"));
        // GitHub #857: the plan names the expert cache's fixed part, its LRU
        // and the expert pool beside them, and the field that split it.
        let context = crate::adaptation::ExpertContext {
            expert_split: ExpertSplitLine {
                split: ignis_core::residency::ExpertSplit::Lru(8 << 30),
                fixed_bytes: 1_000_000_000,
                lru_bytes: 8_600_000_000,
                expert_pool_bytes: 11_130_058_240,
            },
            ..Default::default()
        };
        let field = event_of_context(ModelFamily::Qwen4_35bA3b, &plan_of(11 << 30, 31 << 30), &context);
        assert_eq!(field("expert_split"), "expert_lru_bytes 8589934592");
        assert_eq!(field("expert_fixed_bytes"), 1_000_000_000u64);
        assert_eq!(field("expert_lru_planned_bytes"), 8_600_000_000u64);
        assert_eq!(field("expert_pool_bytes"), 11_130_058_240u64);
        let field = event_of(ModelFamily::FlashNext, &plan_at(31 << 30));
        assert_eq!((field("expert_split"), field("expert_fixed_bytes")), ("pinned_expert_bytes 0".into(), 0.into()));
    }

    /// GitHub #857: a pinned hot set's bytes asked log what the load pinned,
    /// none on a device-only load; the LRU's split logs only a fixed part it
    /// made, so an LRU that took the whole cache (`rtx-16gb`'s, `rtx-12gb`'s)
    /// or a device-only load stays as quiet as a load that fixes none.
    #[test]
    fn a_load_logs_its_pins_where_it_asked_for_some_or_the_lru_left_some() {
        use ignis_core::residency::{ExpertSplit, PinnedExperts, Projection, ProjectionId};
        let none = PinnedExperts::default();
        let some = PinnedExperts { projections: Projection::ALL.map(|p| ProjectionId::new(0, 6, p)).to_vec(), per_class: [1, 0, 0, 0, 1, 0, 0, 0], bytes: 300 };
        assert!(!logs_pinned_experts(ExpertSplit::Fixed(0), &none));
        assert!(logs_pinned_experts(ExpertSplit::Fixed(2 << 30), &none), "asked: it says it pinned nothing");
        assert!(logs_pinned_experts(ExpertSplit::Fixed(2 << 30), &some));
        assert!(!logs_pinned_experts(ExpertSplit::Lru(12 << 30), &none), "the whole cache the LRU's");
        assert!(logs_pinned_experts(ExpertSplit::Lru(4 << 30), &some));
    }

    /// GitHub #857: an offloaded load's split is its pools' fixed part and
    /// the LRU beside it, and its expert pool; a device-only one's whole
    /// cache is fixed, with no LRU and no pool, whatever the field asked.
    #[test]
    fn the_split_line_names_the_fixed_part_the_lru_and_the_pool() {
        use ignis_core::residency::{ClassPool, ExpertCachePlan, ExpertSplit, KClass, PinnedExperts, Projection, ProjectionId};
        let mut pools = [ClassPool::default(); KClass::COUNT];
        (pools[0], pools[4]) = (ClassPool { slots: 40, bytes: 8_000 }, ClassPool { slots: 40, bytes: 4_000 });
        let cache = ExpertCachePlan {
            cache_bytes: 12_000,
            pools,
            staging_ring_bytes: 0,
            table_bytes: 0,
            expected_hit_rate: 0.5,
            below_floor: false,
            classes: Default::default(),
        };
        let fixed = PinnedExperts {
            projections: Projection::ALL.map(|p| ProjectionId::new(0, 6, p)).to_vec(),
            per_class: [1, 0, 0, 0, 1, 0, 0, 0],
            bytes: 300,
        };
        let split = ExpertSplit::Lru(10_000);
        let line = ExpertSplitLine::of(split, &cache, &fixed, 50_000, false);
        assert_eq!(line, ExpertSplitLine { split, fixed_bytes: 300, lru_bytes: 11_700, expert_pool_bytes: 50_000 });
        let resident = ExpertSplitLine::of(split, &cache, &PinnedExperts::default(), 0, true);
        assert_eq!(resident, ExpertSplitLine { split, fixed_bytes: 12_000, lru_bytes: 0, expert_pool_bytes: 0 });
    }

    /// GitHub #815: the start says which drafter runs and what it takes: its
    /// window at each lane count of the load (0 where a round of that many
    /// lanes steps aside to one-token rounds), its weights, its window in the
    /// lanes' state and its round buffers, each a figure of the plan.
    #[test]
    fn the_flash_next_plan_event_names_the_drafter_and_its_memory() {
        use ignis_core::speculation::FlashNextSpeculation;
        use ignis_core::SpeculativeBackend;
        let dflash2 = FlashNextSpeculation::new(SpeculativeBackend::Dflash2, 7, 0).ok();
        assert_eq!(flash_next_speculation_text(dflash2, 5), "dflash2 draft tokens 7 rows 0 (k at 1..5 lanes: 7/3/1/1/0)");
        let mtp = FlashNextSpeculation::new(SpeculativeBackend::Mtp, 2, 16).ok();
        assert_eq!(flash_next_speculation_text(mtp, 3), "mtp draft tokens 2 rows 16 (k at 1..3 lanes: 2/2/2)");
        assert_eq!(flash_next_speculation_text(None, 3), "off");
        // GitHub #829: and the draft vocabulary its head scores, where the model has one.
        let list = ignis_core::draft_vocab::DraftVocab::of_model("qwen4-35b-a3b", 248_320).unwrap();
        let listed = mtp.map(|s| s.with_draft_vocab(list));
        assert_eq!(
            flash_next_speculation_text(listed, 3),
            "mtp draft tokens 2 rows 16 (k at 1..3 lanes: 2/2/2), draft vocabulary 81878 ids"
        );
        let lines = ignis_core::VramLines { weights: 15 << 30, drafter_round: 3 << 20, ..Default::default() };
        let plan = ignis_core::plan_vram(&ignis_core::VramRequest {
            mode: ignis_core::VramMode::Derived { headroom_bytes: 1 << 30 },
            free_at_start_bytes: 30 << 30,
            lines,
            kv_page_bytes: 4_224 * 64,
            max_context_tokens: 65_536,
            retained_slots: 0,
            holder_pages: 0,
            kv_pool: None,
            residency: ignis_core::Residency::Experts(ignis_core::ExpertResidency {
                expert_pool_bytes: 11 << 30,
                staging_ring_bytes: 0,
                table_bytes: 0,
                decode_lanes: 3,
            }),
            embedding_pool_named: false,
            kv_arena_bytes: &|pages| u64::from(pages) * 4_224 * 64,
            can_page: true,
        })
        .expect("fits");
        let start = ignis_runtime::PlanStart {
            free_at_start_bytes: 30 << 30,
            held: ignis_runtime::ProcessHeld { bytes: 0, source: ignis_runtime::HeldSource::PerProcess },
            context: ignis_runtime::ContextCharge { bytes: 0, source: ignis_runtime::ContextSource::Measured },
        };
        use tracing_subscriber::layer::SubscriberExt;
        let sink = std::sync::Arc::new(ignis_logging::MemorySink::new());
        let subscriber = tracing_subscriber::registry().with(ignis_logging::JsonLayer::new(sink.clone()));
        let text = flash_next_speculation_text(dflash2, 3);
        let drafter = DrafterBytes { weights: 223_000_000, window: 10 << 20 };
        tracing::subscriber::with_default(subscriber, || {
            let experts = PlannedExperts { format: ignis_core::residency::ClassSet::Trellis, bytes: 11 << 30 };
            log_flash_next_plan(ignis_core::compute::ModelFamily::Qwen4_35bA3b, &plan, 1.0, 3, &text, drafter, experts, start, None, &Default::default())
        });
        let event: serde_json::Value = serde_json::from_str(&sink.lines()[0]).expect("json");
        let field = |name: &str| event["attributes"][name].clone();
        assert_eq!(field("speculation"), "dflash2 draft tokens 7 rows 0 (k at 1..3 lanes: 7/3/1)", "{event}");
        assert_eq!(
            (field("drafter_weights_bytes"), field("drafter_window_bytes"), field("drafter_round_bytes")),
            (223_000_000u64.into(), (10u64 << 20).into(), (3u64 << 20).into()),
            "{event}"
        );
    }

    /// GitHub #557, #558 (ADR 0087): on the RTX 5090 profile's settings a
    /// Flash-Next vision load plans the expert cache a text-only load does,
    /// with the MTP head and without. Vision moves nothing the plan reads:
    /// the shapes differ in their vision alone, the leaf's reservations are a
    /// text load's line for line (the leaf's bind test pins them at these
    /// settings: a chunk's vision inputs ride in the decode graph scratch, a
    /// round's rope deltas in the positions' alignment, the verify round's
    /// axis records in the prefill scratch), and under the host residency the
    /// tower and the embedding pool are host lines. Under the device residency
    /// the tower's weights and the pool are VRAM lines, out of the cache.
    #[test]
    fn a_flash_next_vision_load_plans_the_text_loads_expert_cache_on_the_rtx5090_profile() {
        use ignis_core::compute::ModelFamily;
        const PAGE: u64 = 4_224 * 64;
        let arena = |pages: u32| 4_096 + u64::from(pages) * PAGE;
        let shape_of = |flags: &[&str]| {
            let args: Vec<String> = flags.iter().map(|flag| flag.to_string()).collect();
            let crate::config::ConfigOutcome::Config(config) = crate::config::resolve(&args, |_| None).expect("resolve") else {
                panic!("expected a runnable config");
            };
            EngineShape::from(&config.for_family(ModelFamily::FlashNext).expect("Flash-Next")).for_family(ModelFamily::FlashNext)
        };
        for mtp in [false, true] {
            let spec: &[&str] = if mtp { &["--qwen38flashnext-spec-backend", "mtp"] } else { &[] };
            let text = shape_of(spec);
            let vision = shape_of(&[spec, &["--qwen38flashnext-vision-enabled"]].concat());
            assert!(text.vision.is_none(), "every built-in profile leaves Flash-Next's vision off");
            let on = vision.vision.expect("vision on");
            assert_eq!(on.residency(), ignis_core::VisionResidency::Host, "the rtx5090 profile's residency");
            assert_eq!(EngineShape { vision: None, ..vision }, text, "MTP {mtp}: the shapes differ in their vision alone");
            assert_eq!((text.max_context, text.prefill_chunk), (589_824, 8_192), "the profile's settings");
            let lanes = text.decode_lanes_for(ModelFamily::FlashNext);
            assert_eq!(lanes, 3);
            // A text load's lines at these settings, the MTP head's weights and verify round with it.
            let lines = ignis_core::VramLines {
                weights: (5 << 30) + if mtp { 900 << 20 } else { 0 },
                workspace: 2 << 30,
                verify_round: if mtp { 6 << 20 } else { 0 },
                lane_state: 400 << 20,
                ..Default::default()
            };
            let plan = |shape: &EngineShape, lines: ignis_core::VramLines| {
                ignis_core::plan_vram(&ignis_core::VramRequest {
                    mode: shape.vram,
                    free_at_start_bytes: 31 << 30,
                    lines,
                    kv_page_bytes: PAGE,
                    max_context_tokens: shape.max_context,
                    retained_slots: 8,
                    holder_pages: 0,
                    kv_pool: shape.kv_pool,
                    residency: ignis_core::Residency::Experts(ignis_core::ExpertResidency {
                        expert_pool_bytes: 37 << 30,
                        staging_ring_bytes: 1_497 << 20,
                        table_bytes: 3 << 20,
                        decode_lanes: lanes,
                    }),
                    embedding_pool_named: false,
                    kv_arena_bytes: &arena,
                    can_page: true,
                })
                .expect("fits")
            };
            let text_only = plan(&text, lines);
            assert_eq!(text_only.kv_pool_policy.as_str(), "offloaded", "a 32 GB card offloads");
            let host = plan(&vision, with_flash_next_vision(lines, 0, 0));
            assert_eq!(host.lines, text_only.lines, "MTP {mtp}: no VRAM line of its own");
            assert_eq!(
                (host.expert_cache_bytes, host.kv_page_count, host.staging_ring_bytes),
                (text_only.expert_cache_bytes, text_only.kv_page_count, text_only.staging_ring_bytes),
                "MTP {mtp}: the same expert cache, KV pool and ring"
            );
            const TOWER: u64 = 283_180_544;
            const POOL: u64 = 160 << 20;
            let device = plan(&vision, with_flash_next_vision(lines, TOWER, POOL));
            assert_eq!((device.lines.weights, device.lines.media_embedding), (lines.weights + TOWER, POOL));
            assert_eq!(text_only.expert_cache_bytes - device.expert_cache_bytes, TOWER + POOL, "MTP {mtp}: device");
        }
    }

    /// GitHub #862: under `rtx-24gb`, on the simulated 24 GB class's budget of
    /// 24 GiB, a Qwen4-35B-A3B load at 1,048,576 tokens is device-only: every
    /// expert in VRAM, nothing staged, the KV pool past one full sequence.
    /// The lines are those the RTX 5090 planned for the profile's values at
    /// that context (2026-12-07, MTP at 2 drafts on 8 lanes, vision off,
    /// which under the host residency moves no VRAM line), with 0.11.3's
    /// prompt-graph line (GitHub #878); the arena is that load's 247,825
    /// bytes a page, its drafter's included. Every expert and one sequence
    /// fit from 23,052,916,344 bytes, a byte below they do not, and the
    /// budget keeps 2,716,887,432 above that for a real card's desktop.
    /// The load on the card is `expert_context_adaptation_gpu`'s (owed).
    #[test]
    fn qwen4_35b_a3b_on_the_rtx_24gb_profile_is_device_only_at_1048576_tokens_under_24_gib() {
        use ignis_core::compute::ModelFamily::Qwen4_35bA3b as Qwen4;
        const PAGE: u64 = 247_825;
        const EXPERTS: u64 = 12_130_058_240;
        const TABLES: u64 = 1_159_168;
        const FLOOR: u64 = 23_052_916_344;
        let args: Vec<String> = ["--profile", "rtx-24gb", "--vram-budget-bytes", "25769803776"].map(String::from).to_vec();
        let crate::config::ConfigOutcome::Config(config) = crate::config::resolve(&args, |_| None).expect("resolve") else {
            panic!("expected a runnable config");
        };
        let shape = EngineShape::from(&config.for_family(Qwen4).expect("Qwen4-35B-A3B")).for_family(Qwen4);
        assert_eq!((shape.max_context, shape.prefill_chunk, shape.decode_lanes_for(Qwen4)), (1_048_576, 2048, 8));
        // GitHub #972: 7 drafts, the profile's since Qwen's updated head.
        assert_eq!(shape.speculation.map(|s| (s.backend(), s.draft_tokens())), Some((ignis_core::SpeculativeBackend::Mtp, 7)));
        assert_eq!(shape.vision.map(|v| v.residency()), Some(ignis_core::VisionResidency::Host));
        assert_eq!(shape.vram, ignis_core::VramMode::Explicit { budget_bytes: 24 << 30, allow_oversubscription: false });
        assert_eq!((shape.kv_pool, shape.retained_slots()), (None, 8), "the pool the plan sizes; 8 host slots");
        let lines = ignis_core::VramLines {
            weights: 3_211_771_392,
            cuda_context: 451_768_320,
            workspace: 2_532_446_704,
            verify_round: 11_019_520,
            drafter_round: 704_256,
            draft_length_graphs: 4_194_304,
            prefill_graphs: 25_165_824,
            lane_state: 622_281_216,
            ..Default::default()
        };
        let arena = |pages: u32| u64::from(pages) * PAGE;
        let plan_at = |mode: ignis_core::VramMode| {
            let budget = match mode {
                ignis_core::VramMode::Explicit { budget_bytes, .. } => budget_bytes,
                ignis_core::VramMode::Derived { .. } => unreachable!("explicit"),
            };
            ignis_core::plan_vram(&ignis_core::VramRequest {
                mode,
                free_at_start_bytes: budget,
                lines,
                kv_page_bytes: PAGE,
                max_context_tokens: shape.max_context,
                retained_slots: shape.retained_slots(),
                holder_pages: 0,
                kv_pool: shape.kv_pool,
                residency: ignis_core::Residency::Experts(ignis_core::ExpertResidency {
                    expert_pool_bytes: EXPERTS,
                    staging_ring_bytes: 1 << 30,
                    table_bytes: TABLES,
                    decode_lanes: 8,
                }),
                embedding_pool_named: false,
                kv_arena_bytes: &arena,
                can_page: true,
            })
            .expect("fits")
        };
        let plan = plan_at(shape.vram);
        assert_eq!(plan.kv_pool_policy.as_str(), "resident", "device-only");
        assert_eq!((plan.expert_cache_bytes, plan.staging_ring_bytes), (EXPERTS, 0), "every expert, nothing staged");
        assert_eq!(plan.kv_page_count, 27_354, "1,750,656 tokens");
        assert!(u64::from(plan.kv_page_count) * 64 >= 1_048_576 + 8 * 64, "one full sequence and a page a slot");
        let explicit = |budget_bytes| ignis_core::VramMode::Explicit { budget_bytes, allow_oversubscription: false };
        assert_eq!(plan_at(explicit(FLOOR)).kv_pool_policy.as_str(), "resident", "the smallest budget that holds it");
        assert_eq!(plan_at(explicit(FLOOR - 1)).kv_pool_policy.as_str(), "offloaded", "a byte below");
        assert_eq!((24u64 << 30) - FLOOR, 2_716_887_432, "what a real card's desktop and headroom may take");
    }

    /// GitHub #863: under `rtx-16gb` and `rtx-12gb`, on each class's
    /// simulated budget, its whole memory, a Qwen4-35B-A3B load keeps the
    /// profile's context, 524,288 or 262,144 tokens, and offloads part of its
    /// experts: a KV pool of one full sequence and a page a host slot (on
    /// 16 GB the offloaded default, 524,288 tokens; on 12 GB the profile's,
    /// where the default would hold two), the staging ring two whole layers
    /// (the LRU fixes nothing), and the expert cache the rest, above the
    /// family's floor. The lines are those the RTX 5090 planned for each
    /// profile's values on 4 lanes (2026-12-08, the CI build of 5acd2dd5,
    /// vision on in host RAM; MTP at 2 drafts on 16 GB, no drafter on
    /// 12 GB), the arena at those loads' bytes, and the cache is the one they
    /// logged, byte for byte. The 12 GB class's profile drafts with the MTP
    /// head since #865, whose lines no load on that budget has logged yet, so
    /// its load here names the drafter off, the load those lines are of: the
    /// head takes about 0.47 GB more of the cache (an RTX 5070 kept 5.24 GB
    /// with it, against 5.71 GB without). On this branch the
    /// cache moves byte for byte with the budget, so the smallest budget that
    /// holds the floor is the class's memory less what its cache has past the
    /// floor: what a real card's desktop, its headroom and a CUDA context
    /// larger than the RTX 5090's may take before the start is refused.
    #[test]
    fn qwen4_35b_a3b_on_the_16_and_12gb_profiles_offloads_part_of_its_experts_at_their_contexts() {
        use crate::config::profile::{RTX_12GB_SIMULATED_BUDGET_BYTES, RTX_16GB_SIMULATED_BUDGET_BYTES};
        use ignis_core::compute::ModelFamily::Qwen4_35bA3b as Qwen4;
        const EXPERTS: u64 = 12_130_058_240;
        const RING: u64 = 606_601_216;
        struct Class {
            profile: &'static str,
            named: &'static [&'static str],
            budget: u64,
            context: u32,
            chunk: u32,
            drafter: bool,
            kv_pool: Option<ignis_core::KvPoolSize>,
            weights: u64,
            program: u64,
            verify_round: u64,
            drafter_round: u64,
            draft_length_graphs: u64,
            lane_state: u64,
            tables: u64,
            pages: u32,
            kv: u64,
            cache: u64,
            past_floor: u64,
        }
        let classes = [
            Class {
                profile: "rtx-16gb",
                named: &[],
                budget: RTX_16GB_SIMULATED_BUDGET_BYTES,
                context: 524_288,
                chunk: 2048,
                drafter: true,
                kv_pool: None,
                weights: 3_211_771_392,
                program: 1_437_531_888,
                verify_round: 5_512_192,
                drafter_round: 641_792,
                draft_length_graphs: 4_194_304,
                lane_state: 311_140_608,
                tables: 1_159_168,
                pages: 8_200,
                kv: 2_032_190_464,
                cache: 9_091_798_800,
                past_floor: 5_333_702_416,
            },
            Class {
                profile: "rtx-12gb",
                named: &["--qwen435ba3b-spec-backend", "off"],
                budget: RTX_12GB_SIMULATED_BUDGET_BYTES,
                context: 262_144,
                chunk: 4096,
                drafter: false,
                kv_pool: Some(ignis_core::KvPoolSize::Tokens(262_656)),
                weights: 2_854_497_792,
                program: 1_203_431_152,
                verify_round: 0,
                drafter_round: 0,
                draft_length_graphs: 0,
                lane_state: 306_684_160,
                tables: 1_290_240,
                pages: 4_104,
                kv: 924_645_376,
                cache: 6_510_424_592,
                past_floor: 2_752_328_208,
            },
        ];
        for class in classes {
            let name = class.profile;
            let mut args: Vec<String> = vec!["--profile".into(), name.into(), "--vram-budget-bytes".into(), class.budget.to_string()];
            args.extend(class.named.iter().map(|word| word.to_string()));
            let crate::config::ConfigOutcome::Config(config) = crate::config::resolve(&args, |_| None).expect("resolve") else {
                panic!("expected a runnable config");
            };
            let shape = EngineShape::from(&config.for_family(Qwen4).expect("Qwen4-35B-A3B")).for_family(Qwen4);
            assert_eq!((shape.max_context, shape.prefill_chunk, shape.decode_lanes_for(Qwen4)), (class.context, class.chunk, 4), "{name}");
            let mtp = Some((ignis_core::SpeculativeBackend::Mtp, 7));
            assert_eq!(shape.speculation.map(|s| (s.backend(), s.draft_tokens())), mtp.filter(|_| class.drafter), "{name}");
            assert_eq!(shape.vision.map(|v| v.residency()), Some(ignis_core::VisionResidency::Host), "{name}");
            assert_eq!(shape.vram, ignis_core::VramMode::Explicit { budget_bytes: class.budget, allow_oversubscription: false }, "{name}");
            assert_eq!((shape.kv_pool, shape.retained_slots()), (class.kv_pool, 8), "{name}: 8 host slots");
            let floor = shape.expert_cache_floor_for(Qwen4);
            assert_eq!(floor, 7 << 29, "{name}: the family's floor, 3.5 GiB");
            let lines = ignis_core::VramLines {
                weights: class.weights,
                cuda_context: 452_161_536,
                workspace: class.program,
                verify_round: class.verify_round,
                drafter_round: class.drafter_round,
                draft_length_graphs: class.draft_length_graphs,
                prefill_graphs: 25_165_824,
                lane_state: class.lane_state,
                ..Default::default()
            };
            let arena = |pages: u32| u64::from(pages) * class.kv / u64::from(class.pages);
            let plan_at = |budget_bytes: u64| {
                ignis_core::plan_vram(&ignis_core::VramRequest {
                    mode: ignis_core::VramMode::Explicit { budget_bytes, allow_oversubscription: false },
                    free_at_start_bytes: budget_bytes,
                    lines,
                    kv_page_bytes: class.kv / u64::from(class.pages),
                    max_context_tokens: shape.max_context,
                    retained_slots: shape.retained_slots(),
                    holder_pages: 0,
                    kv_pool: shape.kv_pool,
                    residency: ignis_core::Residency::Experts(ignis_core::ExpertResidency {
                        expert_pool_bytes: EXPERTS,
                        staging_ring_bytes: RING,
                        table_bytes: class.tables,
                        decode_lanes: 4,
                    }),
                    embedding_pool_named: false,
                    kv_arena_bytes: &arena,
                    can_page: true,
                })
                .expect("fits")
            };
            let plan = plan_at(class.budget);
            assert_eq!(plan.kv_pool_policy.as_str(), "offloaded", "{name}: part of the experts off the card");
            assert_eq!((plan.kv_page_count, plan.kv_pool_bytes), (class.pages, class.kv), "{name}: one sequence and a page a slot");
            assert_eq!((plan.expert_cache_bytes, plan.staging_ring_bytes), (class.cache, RING), "{name}: the cache the load logged");
            assert!(plan.expert_cache_bytes < EXPERTS, "{name}");
            assert_eq!(plan.expert_cache_bytes - floor, class.past_floor, "{name}");
            let smallest = class.budget - class.past_floor;
            assert_eq!(plan_at(smallest).expert_cache_bytes, floor, "{name}: the smallest budget that holds the floor");
            assert!(plan_at(smallest - 1).expert_cache_bytes < floor, "{name}: a byte below");
        }
    }

    /// GitHub #557 (ADR 0087): what a Flash-Next vision load pins in host
    /// memory under the host residency -- the companion tower's spans and the
    /// embedding pool, one envelope-wide item of Flash-Next's 2,560 BF16 rows
    /// at the shape's context unless named -- and nothing under the device
    /// residency or without vision.
    #[test]
    fn a_flash_next_vision_loads_host_lines_are_its_towers_and_its_pools_under_host() {
        const TOWER: u64 = 280 << 20;
        let width = ignis_core::EmbeddingWidth::from_inventory(&ignis_artifact::flash_next::vision::scope(&ignis_artifact::flash_next::vision::geometry()), 2560).expect("2,560 rows");
        let shape = |vision: Option<ignis_core::Vision>| EngineShape { vision, max_context: 262_144, ..EngineShape::default() };
        let envelope = ignis_core::Vision::new(8192).unwrap();
        let host = shape(Some(envelope.with_residency(ignis_core::VisionResidency::Host)));
        assert_eq!(flash_next_vision_host_bytes(&host, TOWER, width), (TOWER, 8192 * 2560 * 2), "one 8,192-token item");
        let named = shape(Some(envelope.with_residency(ignis_core::VisionResidency::Host).with_pool_bytes(160 << 20)));
        assert_eq!(flash_next_vision_host_bytes(&named, TOWER, width), (TOWER, 160 << 20));
        let device = shape(Some(envelope.with_residency(ignis_core::VisionResidency::Device)));
        assert_eq!(flash_next_vision_host_bytes(&device, TOWER, width), (0, 0), "VRAM lines under device");
        assert_eq!(flash_next_vision_host_bytes(&shape(None), TOWER, width), (0, 0), "no vision, no lines");
    }

    /// GitHub #557: Flash-Next's host plan event carries the vision lines and
    /// where the tower lives; a start short of RAM for them is refused with
    /// the bytes short and their ways out, its event naming the lines too.
    #[test]
    fn a_flash_next_host_plan_shows_its_vision_lines_and_a_short_one_names_their_ways_out() {
        use tracing_subscriber::layer::SubscriberExt;
        const TOWER: u64 = 280 << 20;
        const POOL: u64 = 160 << 20;
        let request = |available: u64| ignis_core::residency::HostPlanRequest {
            available_physical_bytes: available,
            scope: "qwen38flashnext",
            token_embedding_bytes: 0,
            vision_tower_bytes: TOWER,
            vision_pool_bytes: POOL,
            expert_pool_bytes: 38 << 30,
            load_staging_bytes: 0,
            ngram_hot_rows_bytes: 1 << 30,
            staging_bytes: 0,
            retained_host_slots_bytes: 1 << 30,
            kv_ram_arena_bytes: 2 << 30,
            margin_bytes: 4 << 30,
        };
        let capture = |run: &dyn Fn()| {
            let sink = std::sync::Arc::new(ignis_logging::MemorySink::new());
            let subscriber = tracing_subscriber::registry().with(ignis_logging::JsonLayer::new(sink.clone()));
            tracing::subscriber::with_default(subscriber, run);
            let events: Vec<serde_json::Value> =
                sink.lines().iter().map(|line| serde_json::from_str(line).expect("valid json")).collect();
            assert_eq!(events.len(), 1, "{events:?}");
            events[0].clone()
        };
        let fits = request(64 << 30);
        let host = ignis_core::residency::plan_host(&fits).expect("64 GiB holds it");
        let details = || FlashNextHostDetails {
            expert_split: ExpertSplitLine {
                split: ignis_core::residency::ExpertSplit::Fixed(2 << 30),
                fixed_bytes: 2_200_000_000,
                lru_bytes: 14_000_000_000,
                expert_pool_bytes: 38 << 30,
            },
            ngram_hot_budget: ignis_core::ngram_table::HotBudget::default(),
            ngram_hot_budget_bytes: 1 << 30,
            ngram_whole_table: false,
            retained_host_slots: 8,
            vision: Some(ignis_core::VisionResidency::Host),
        };
        let event = capture(&|| log_flash_next_host_plan(ignis_core::compute::ModelFamily::FlashNext, &fits, &host, details()));
        assert_eq!(event["event_name"], "ignis.runtime.flash_next_host_plan");
        let attributes = &event["attributes"];
        assert_eq!((attributes["vision_tower_bytes"].as_u64(), attributes["vision_pool_bytes"].as_u64()), (Some(TOWER), Some(POOL)));
        assert_eq!(attributes["vision_residency"], "host");
        assert_eq!(attributes["planned_bytes"].as_u64(), Some(host.total_bytes));
        // GitHub #857: the expert pool's line beside the split it follows.
        assert_eq!(attributes["expert_split"], "pinned_expert_bytes 2147483648");
        assert_eq!((attributes["expert_fixed_bytes"].as_u64(), attributes["expert_lru_planned_bytes"].as_u64()), (Some(2_200_000_000), Some(14_000_000_000)));
        assert_eq!(host.total_bytes, TOWER + POOL + (38 << 30) + (1 << 30) + (1 << 30) + (2 << 30));

        // The tower alone does not fit beside the margin.
        let short = ignis_core::residency::plan_host(&request((4 << 30) + (100 << 20))).expect_err("short");
        let message = short.to_string();
        assert!(message.contains("The vision tower (280 MiB) and its embedding pool (160 MiB) do not: keep them in VRAM"), "{message}");
        assert!(message.contains("--vision-residency device") && message.contains("turn vision off"), "{message}");
        assert!(!message.contains("token embedding"), "Flash-Next has none: {message}");
        // The tower and the pool fit, the experts beside them do not.
        let short = ignis_core::residency::plan_host(&request((4 << 30) + (20 << 30))).expect_err("short of the experts");
        let ignis_core::residency::HostPlanError::BelowMargin { crossing_line, .. } = &short;
        assert_eq!(*crossing_line, "expert_pool");
        let message = short.to_string();
        assert!(message.contains("do not fit beside the vision tower and its embedding pool (440 MiB)"), "{message}");
        assert!(message.contains("--vision-residency device") && message.contains("turn vision off"), "{message}");
        let event = capture(&|| log_host_plan_refused(&short, Some(ignis_core::VisionResidency::Host)));
        let attributes = &event["attributes"];
        assert_eq!(event["event_name"], "ignis.runtime.flash_next_host_plan_refused");
        assert_eq!((attributes["vision_tower_bytes"].as_u64(), attributes["vision_pool_bytes"].as_u64()), (Some(TOWER), Some(POOL)));
        assert_eq!(attributes["short_bytes"].as_u64(), Some(short.short_bytes()));
        assert_eq!(attributes["vision_residency"], "host");
    }

    /// GitHub #329 item 12: a load that asked for a pinned hot set says what
    /// it pinned, by class, and what the LRU keeps around it.
    #[test]
    fn the_pinned_experts_event_names_the_bytes_the_host_pool_gives_up() {
        use ignis_core::residency::{ClassPool, ExpertCachePlan, KClass, PinnedExperts, Projection, ProjectionId};
        let mut pools = [ClassPool::default(); KClass::COUNT];
        (pools[3], pools[7]) = (ClassPool { slots: 100, bytes: 0 }, ClassPool { slots: 90, bytes: 0 });
        let cache = ExpertCachePlan {
            cache_bytes: 18 << 30,
            pools,
            staging_ring_bytes: 0,
            table_bytes: 0,
            expected_hit_rate: 0.6,
            below_floor: false,
            classes: Default::default(),
        };
        let pinned = PinnedExperts {
            projections: Projection::ALL.map(|p| ProjectionId::new(7, 3, p)).to_vec(),
            per_class: [0, 0, 0, 1, 0, 0, 0, 1],
            bytes: 1_646_592 + 827_392,
        };
        let event = |pinned: &PinnedExperts, device_only: bool| {
            use tracing_subscriber::layer::SubscriberExt;
            let sink = std::sync::Arc::new(ignis_logging::MemorySink::new());
            let subscriber = tracing_subscriber::registry().with(ignis_logging::JsonLayer::new(sink.clone()));
            tracing::subscriber::with_default(subscriber, || {
                log_flash_next_pinned_experts(ignis_core::residency::ExpertSplit::Fixed(1 << 30), pinned, &cache, device_only)
            });
            let records: Vec<serde_json::Value> =
                sink.lines().iter().map(|line| serde_json::from_str(line).expect("json")).collect();
            assert_eq!(records.len(), 1, "{records:?}");
            assert_eq!(records[0]["event_name"], "ignis.runtime.flash_next_pinned_experts", "{}", records[0]);
            let event = records[0].clone();
            move |name: &str| {
                event.get(name).or_else(|| event["attributes"].get(name)).cloned().unwrap_or_else(|| panic!("no `{name}` in {event}"))
            }
        };
        let field = event(&pinned, false);
        assert_eq!(field("pinned_expert_budget_bytes"), 1u64 << 30);
        assert_eq!(field("expert_split"), "pinned_expert_bytes 1073741824");
        assert_eq!(field("pinned_bytes"), 1_646_592 + 827_392);
        assert_eq!(field("pinned_experts"), 1);
        assert_eq!(field("pinned_projections"), 2);
        assert_eq!(
            field("pinned_per_class"),
            "gate_up_k2 0, gate_up_k2_5 0, gate_up_k3 0, gate_up_k4 1, down_k2 0, down_k2_5 0, down_k3 0, down_k4 1"
        );
        assert_eq!(
            field("lru_slots_per_class"),
            "gate_up_k2 0, gate_up_k2_5 0, gate_up_k3 0, gate_up_k4 99, down_k2 0, down_k2_5 0, down_k3 0, down_k4 89"
        );
        assert_eq!(field("device_only"), false);
        let field = event(&PinnedExperts::default(), true);
        assert_eq!((field("pinned_bytes"), field("device_only")), (0.into(), true.into()));
    }

    /// A Flash-Next load says whether its expert cache rebalances and with
    /// what settings, the class minimum its own: the config's defaults on a
    /// load that asked for nothing, `off` and zeros on one that keeps the
    /// split made at load.
    #[test]
    fn the_expert_rebalance_event_names_the_load_s_settings() {
        let event = |settings: Option<ignis_core::residency::Rebalance>| {
            use tracing_subscriber::layer::SubscriberExt;
            let sink = std::sync::Arc::new(ignis_logging::MemorySink::new());
            let subscriber = tracing_subscriber::registry().with(ignis_logging::JsonLayer::new(sink.clone()));
            tracing::subscriber::with_default(subscriber, || log_flash_next_expert_rebalance(settings));
            let records: Vec<serde_json::Value> =
                sink.lines().iter().map(|line| serde_json::from_str(line).expect("json")).collect();
            assert_eq!(records.len(), 1, "{records:?}");
            assert_eq!(records[0]["event_name"], "ignis.runtime.flash_next_expert_rebalance", "{}", records[0]);
            assert_eq!(records[0]["severity_text"], "INFO", "{}", records[0]);
            let event = records[0].clone();
            move |name: &str| {
                event.get(name).or_else(|| event["attributes"].get(name)).cloned().unwrap_or_else(|| panic!("no `{name}` in {event}"))
            }
        };
        let asked = crate::config::default_expert_rebalance().expect("on by default");
        let field = event(Some(asked.keeping(78)));
        assert_eq!(field("rebalance"), "on");
        assert_eq!(field("period_rounds"), 16);
        assert_eq!(field("extent_bytes"), 64u64 << 20);
        assert_eq!(field("ratio_permille"), 3000);
        assert_eq!(field("min_gain_permille"), crate::config::DEFAULT_EXPERT_REBALANCE_MIN_GAIN_PERMILLE);
        assert_eq!(field("min_slots"), 78);
        let field = event(None);
        assert_eq!(field("rebalance"), "off");
        for name in ["period_rounds", "extent_bytes", "ratio_permille", "min_gain_permille", "min_slots"] {
            assert_eq!(field(name), 0, "{name}");
        }
    }

    /// A Flash-Next load says whether it lends its staging ring to the expert
    /// cache, with the config's settings and the slots per class it lends;
    /// `off` and zeros, the ring's bytes still named, on one asked off and on
    /// one that has no ring to lend (a card that holds every expert).
    #[test]
    fn the_expert_lend_event_names_the_load_s_settings_and_lent_slots() {
        use ignis_core::residency::{ExpertCatalog, ExpertLend, KBits, Lend};
        let map = (0..64).map(|e| if e < 32 { (KBits::K2, KBits::K2) } else { (KBits::K4, KBits::K4) }).collect();
        let catalog = ExpertCatalog::new(1, 64, map, [1000, 1250, 1500, 2000, 500, 625, 750, 1000]).expect("catalog");
        let event = |settings: Option<ExpertLend>, lend: Option<Lend>| {
            use tracing_subscriber::layer::SubscriberExt;
            let sink = std::sync::Arc::new(ignis_logging::MemorySink::new());
            let subscriber = tracing_subscriber::registry().with(ignis_logging::JsonLayer::new(sink.clone()));
            tracing::subscriber::with_default(subscriber, || log_flash_next_expert_lend(settings, lend, &catalog, 10_000));
            let records: Vec<serde_json::Value> =
                sink.lines().iter().map(|line| serde_json::from_str(line).expect("json")).collect();
            assert_eq!(records.len(), 1, "{records:?}");
            assert_eq!(records[0]["event_name"], "ignis.runtime.flash_next_expert_lend", "{}", records[0]);
            assert_eq!(records[0]["severity_text"], "INFO", "{}", records[0]);
            let event = records[0].clone();
            move |name: &str| {
                event.get(name).or_else(|| event["attributes"].get(name)).cloned().unwrap_or_else(|| panic!("no `{name}` in {event}"))
            }
        };
        let asked = crate::config::default_expert_lend().expect("on by default");
        // 3 x 1000 + 2 x 2000 + 4 x 500 bytes.
        let field = event(Some(asked), Some(Lend { slots: [3, 0, 0, 2, 4, 0, 0, 0] }));
        assert_eq!(field("lend"), "on");
        assert_eq!(field("after_rounds"), crate::config::DEFAULT_EXPERT_LEND_AFTER_ROUNDS);
        assert_eq!(field("extent_bytes"), crate::config::DEFAULT_EXPERT_EXTENT_BYTES);
        assert_eq!((field("ring_bytes"), field("lent_bytes")), (10_000.into(), 9_000.into()));
        assert_eq!(
            field("lent_slots_per_class"),
            "gate_up_k2 3, gate_up_k2_5 0, gate_up_k3 0, gate_up_k4 2, down_k2 4, down_k2_5 0, down_k3 0, down_k4 0"
        );
        // Asked for, with no ring cut into lent slots; and asked off.
        for (settings, why) in [(Some(asked), "no ring to lend"), (None, "asked off")] {
            let field = event(settings, None);
            assert_eq!(field("lend"), "off", "{why}");
            for name in ["after_rounds", "extent_bytes", "lent_bytes"] {
                assert_eq!(field(name), 0, "{why}: {name}");
            }
            assert_eq!(field("ring_bytes"), 10_000, "{why}");
            assert_eq!(
                field("lent_slots_per_class"),
                "gate_up_k2 0, gate_up_k2_5 0, gate_up_k3 0, gate_up_k4 0, down_k2 0, down_k2_5 0, down_k3 0, down_k4 0",
                "{why}"
            );
        }
    }

    #[test]
    fn a_reload_plans_the_pool_its_cold_start_planned() {
        // GitHub #324: after a teardown NVML reads the free memory with the
        // context, and the 27B's per-process state once a 27B has loaded,
        // still held. The plan charges both again, so a reload that did not
        // add them back planned 8.2% fewer pages in the AC 14 live run.
        // GitHub #604: what the process holds and what the plan charges again
        // for it are two figures -- the RTX 5080 under Linux held 299,892,736
        // bytes where the plan charged 536,489,984 -- and the reload adds back
        // the driver's figure for the process where it has one.
        use ignis_core::compute::ModelFamily::Qwen38_27b;
        use ignis_runtime::{
            held_before_load, ContextCharge, ContextSource, HeldSource, ProcessHeld, Qwen27bState,
            QWEN27B_PROCESS_STATE_BYTES,
        };
        const COLD_FREE: u64 = 31_104_512_000;
        const HEADROOM: u64 = 1_258_291_200;
        let eight_lanes = Qwen27bState { held_bytes: QWEN27B_PROCESS_STATE_BYTES, charged_bytes: QWEN27B_PROCESS_STATE_BYTES };
        let mode = ignis_core::VramMode::Derived { headroom_bytes: HEADROOM };
        let cold_start = held_before_load(Qwen38_27b, None, Qwen27bState::default(), None);
        assert_eq!(cold_start, ProcessHeld { bytes: 0, source: HeldSource::Nothing }, "a first load reads before its context exists");
        // The context measured below `CUDA_CONTEXT_BYTES`, at it, and at what
        // one took under WSL; the plan keeps it for the process's life.
        for context in [300 << 20, ignis_runtime::CUDA_CONTEXT_BYTES, 519_270_400] {
            let measured = Some(ContextCharge { bytes: context, source: ContextSource::Measured });
            let cold = plan_at(mode, COLD_FREE + cold_start.bytes, context);
            let charged_again = context + QWEN27B_PROCESS_STATE_BYTES;
            // What the process holds after the cold load's teardown: what the
            // plan charges again, or 2 MiB of 27B state less, as at
            // `vram_reload_gpu`'s shape.
            for holds in [charged_again, charged_again - (2 << 20)] {
                let nvml_free = COLD_FREE - holds;
                let held = held_before_load(Qwen38_27b, measured, eight_lanes, Some(holds));
                let reload = plan_at(mode, nvml_free + held.bytes, context);
                assert_eq!(
                    (reload.kv_page_count, reload.budget_bytes),
                    (cold.kv_page_count, cold.budget_bytes),
                    "a per-process figure: context {context}, the process holding {holds}"
                );
                let held = held_before_load(Qwen38_27b, measured, eight_lanes, None);
                let reload = plan_at(mode, nvml_free + held.bytes, context);
                assert_eq!(
                    reload.budget_bytes,
                    nvml_free + charged_again - HEADROOM,
                    "no figure: the free memory and what the plan charges again, context {context}, holding {holds}"
                );
                let unadded = plan_at(mode, nvml_free, context);
                assert!(unadded.kv_page_count < cold.kv_page_count, "the double charge this adds back: context {context}");
            }
            // GitHub #700: a cold load at one lane, whose teardown leaves the
            // process holding the context and 8,826,880 B (the RTX 5090
            // under Windows): with no figure the reload's budget is no more
            // than the cold start's, where eight lanes' state would add back
            // 49.9 MB the card does not have.
            let one_lane = ignis_runtime::qwen27b_state_after(ignis_runtime::Qwen27bLoad {
                lanes: 1,
                speculation: Some(ignis_core::Speculation::new(ignis_core::SpeculativeBackend::Dflash2, 7).unwrap()),
                mixed_graphs: 0,
            });
            let nvml_free = COLD_FREE - (context + 8_826_880);
            let held = held_before_load(Qwen38_27b, measured, one_lane, None);
            let reload = plan_at(mode, nvml_free + held.bytes, context);
            assert!(
                reload.budget_bytes <= cold.budget_bytes,
                "a one-lane reload budgets {} B against its cold start's {} B: context {context}",
                reload.budget_bytes,
                cold.budget_bytes
            );
        }
    }

    /// GitHub #923 (ADR 0045): with nothing named, an expert model's plan
    /// whose cache lands between the class minimum and the family's floor
    /// starts, with a WARN that names the cache, the floor and what was
    /// measured below it, never a silent start; `vram.allow_expert_cache_below_floor`
    /// off refuses it as before; and below the class minimum, one decode
    /// step's slots in every class, the plan refuses it either way. On both
    /// expert models, at their own floors.
    #[test]
    fn a_cache_below_its_floor_starts_with_a_warning_by_default_and_the_class_minimum_still_refuses() {
        use ignis_core::compute::ModelFamily;
        use ignis_core::residency::{
            plan_expert_cache, ExpertCachePlan, ExpertCachePlanError, ExpertCacheRequest, ExpertCatalog, ExpertTraffic, KBits,
            EXPERT_CACHE_FLOOR_BYTES,
        };
        const GIB: u64 = 1 << 30;
        // Four experts of two 1 GiB projections, 8 GiB, which a cache below
        // either floor never holds whole; one slot a class, 2 GiB, is the
        // class minimum.
        let catalog = ExpertCatalog::new(1, 4, vec![(KBits::K4, KBits::K4); 4], [GIB; 8]).expect("catalog");
        let traffic = ExpertTraffic::new(&catalog, vec![1; 4]).expect("traffic");
        let shape_of = |flags: &[&str], family: ModelFamily| {
            let args: Vec<String> = flags.iter().map(|flag| flag.to_string()).collect();
            let crate::config::ConfigOutcome::Config(config) = crate::config::resolve(&args, |_| None).expect("resolve") else {
                panic!("expected a runnable config");
            };
            EngineShape::from(&config.for_family(family).expect("an expert model's start"))
        };
        // The plan the start checks: the shape's floor and its setting.
        let plan = |shape: &EngineShape, family: ModelFamily, cache_bytes: u64| {
            plan_expert_cache(&ExpertCacheRequest {
                budget_bytes: cache_bytes,
                planned_bytes: 0,
                staging_ring_bytes: 0,
                table_bytes: 0,
                floor_bytes: shape.expert_cache_floor_for(family),
                allow_below_floor: shape.allow_expert_cache_below_floor,
                catalog: &catalog,
                traffic: &traffic,
                min_slots: 1,
            })
        };
        let capture = |cache: &ExpertCachePlan, floor_bytes: u64, family: ModelFamily| {
            use tracing_subscriber::layer::SubscriberExt;
            let sink = std::sync::Arc::new(ignis_logging::MemorySink::new());
            let subscriber = tracing_subscriber::registry().with(ignis_logging::JsonLayer::new(sink.clone()));
            tracing::subscriber::with_default(subscriber, || warn_expert_cache_below_floor(cache, floor_bytes, family));
            sink.lines().iter().map(|line| serde_json::from_str::<serde_json::Value>(line).expect("json")).collect::<Vec<_>>()
        };
        for family in [ModelFamily::FlashNext, ModelFamily::Qwen4_35bA3b] {
            let default = shape_of(&[], family);
            let floor = default.expert_cache_floor_for(family);
            let cache = plan(&default, family, 3 * GIB)
                .unwrap_or_else(|e| panic!("{family:?}: a cache between the class minimum and the floor starts: {e}"));
            assert!(cache.below_floor, "{family:?}");
            let records = capture(&cache, floor, family);
            assert_eq!(records.len(), 1, "{family:?}: {records:?}");
            let event = &records[0];
            assert_eq!(event["event_name"], "ignis.runtime.expert_cache_below_floor", "{event}");
            assert_eq!(event["severity_text"], "WARN");
            let field = |name: &str| event.get(name).or_else(|| event["attributes"].get(name)).cloned();
            assert_eq!((field("expert_cache_bytes"), field("floor_bytes")), (Some((3 * GIB).into()), Some(floor.into())));
            let body = field("body").expect("body").as_str().unwrap().to_owned();
            assert!(body.contains("roughly in proportion to the bytes the cache lacks"), "{family:?}: {body}");
            assert!(!body.contains("sharply"), "{family:?}: {body}");
            // Flash-Next's 12 GiB was never measured; Qwen4-35B-A3B's 3.5 GiB was.
            let flash_next = matches!(family, ModelFamily::FlashNext);
            assert_eq!(body.contains("Flash-Next's floor is not measured"), flash_next, "{family:?}: {body}");
            let knobs = field("knobs").expect("knobs").as_str().unwrap().to_owned();
            for knob in [
                "--vram-kv-pool-bytes",
                "--model-prefill-chunk",
                "--vram-headroom-bytes",
                "--reuse-retained-device",
                "--vram-expert-cache-floor-bytes",
            ] {
                assert!(knobs.contains(knob), "{knob}: {knobs}");
            }
            let above = plan(&default, family, floor + GIB).expect("above the floor");
            assert!(capture(&above, floor, family).is_empty(), "{family:?}: a cache above its floor warns nothing");

            // Off, the refusal of before, naming the way past it.
            let off = shape_of(&["--vram-allow-expert-cache-below-floor", "false"], family);
            let refused = plan(&off, family, 3 * GIB).expect_err("off: refused below the floor");
            assert!(
                matches!(refused, ExpertCachePlanError::BelowFloor { cache_bytes, floor_bytes, .. } if (cache_bytes, floor_bytes) == (3 * GIB, floor)),
                "{family:?}: {refused:?}"
            );
            assert!(refused.to_string().contains("--vram-allow-expert-cache-below-floor"), "{refused}");

            // Below one decode step's slots in every class: refused either way.
            assert_eq!(
                plan(&default, family, GIB),
                Err(ExpertCachePlanError::BelowClassMinimum { cache_bytes: GIB, needed_bytes: 2 * GIB, min_slots: 1 }),
                "{family:?}"
            );
            assert!(plan(&off, family, GIB).is_err(), "{family:?}: off refuses it too");
        }
        assert_eq!(EXPERT_CACHE_FLOOR_BYTES, 12 << 30, "the floors stay where they were");
    }

    /// GitHub #857: each family's floor unless the operator names one.
    #[test]
    fn an_offloaded_load_s_floor_is_its_family_s_or_the_operator_s() {
        use ignis_core::compute::ModelFamily;
        let shape = EngineShape::default();
        assert_eq!(shape.expert_cache_floor_for(ModelFamily::FlashNext), 12 << 30);
        assert_eq!(shape.expert_cache_floor_for(ModelFamily::Qwen4_35bA3b), 7 << 29, "3.5 GiB, measured (GitHub #863)");
        let named = EngineShape { expert_cache_floor_bytes: Some(6 << 30), ..shape };
        assert_eq!(named.expert_cache_floor_for(ModelFamily::Qwen4_35bA3b), 6 << 30);
        assert_eq!(named.expert_cache_floor_for(ModelFamily::FlashNext), 6 << 30);
    }

    #[test]
    fn an_oversubscribed_explicit_plan_logs_the_budget_and_a_warning() {
        let mode = ignis_core::VramMode::Explicit {
            budget_bytes: 31 << 30,
            allow_oversubscription: true,
        };
        let plan = plan_for(mode, 30 << 30);
        let records = captured_vram_plan(&plan);
        assert_eq!(records.len(), 2, "{records:?}");
        let event = &records[0];
        let field = |name: &str| event.get(name).or_else(|| event["attributes"].get(name)).cloned();
        assert_eq!(field("mode").expect("mode"), "explicit");
        assert_eq!(field("budget_bytes").expect("budget"), 31u64 << 30);
        assert_eq!(field("oversubscribed").expect("oversubscribed"), true);
        assert!(field("headroom_bytes").is_none(), "{event}");
        assert_eq!(records[1]["event_name"], "ignis.runtime.vram_oversubscribed");
        assert_eq!(records[1]["severity_text"], "WARN");
    }

    struct StubLeaf;

    impl StepLeaf for StubLeaf {
        type Model = ();
        type Sequence = ();
        type Prefix = ();
        type SnapshotBuf = Vec<u8>;
        type Media = ();
        type Checkpoint = ();

        fn load_model(&self) -> Result<Self::Model, i32> {
            Ok(())
        }
        fn release_model(&self, _model: Self::Model) {}
        fn stats(&self, _model: &Self::Model) -> Result<ignis_runtime::RuntimeStats, i32> {
            Ok(ignis_runtime::RuntimeStats::default())
        }
        fn allocate_sequence(
            &self,
            _model: &Self::Model,
            _context_tokens: u32,
        ) -> Result<Self::Sequence, i32> {
            Ok(())
        }
        fn release_sequence(&self, _model: &Self::Model, _sequence: Self::Sequence) {}
        fn allocate_sequence_shared(
            &self,
            _model: &Self::Model,
            _context_tokens: u32,
            _prefix: &Self::Prefix,
        ) -> Result<Self::Sequence, i32> {
            Ok(())
        }
        fn publish_prefix(
            &self,
            _model: &Self::Model,
            _sequence: &mut Self::Sequence,
            _prefix_tokens: u32,
            _retained_slot: u32,
        ) -> Result<Self::Prefix, i32> {
            Ok(())
        }
        fn release_prefix(&self, _model: &Self::Model, _prefix: Self::Prefix) {}
        fn vocab(&self, _model: &Self::Model) -> u32 {
            8
        }
        fn prefill(
            &self,
            _model: &Self::Model,
            _sequence: &mut Self::Sequence,
            _tokens: &[TokenId],
            _start_position: u32,
            _drafter_floor: u32,
            _next_prompt_token: Option<TokenId>,
            _keeps_draw: bool,
            _keeps_scores: bool,
            _params: DecodeParams,
            _permitted: &[TokenId],
            _redirect: Option<&mut ignis_runtime::DrawRedirect<'_>>,
            _out_logits: Option<&mut [f32]>,
            _attention: Option<&mut ignis_runtime::AttentionRead>,
        ) -> Result<ignis_runtime::SpanDrawn, i32> {
            Ok(ignis_runtime::SpanDrawn::default())
        }
        fn pending_token(&self, _sequence: &Self::Sequence) -> Option<TokenId> {
            Some(7)
        }
        fn decode(
            &self,
            _model: &Self::Model,
            sequences: &mut [&mut Self::Sequence],
            _lanes: &[ignis_runtime::DecodeLane<'_>],
        ) -> Result<Vec<ignis_runtime::LaneRun>, i32> {
            Ok(vec![ignis_runtime::LaneRun::token(7); sequences.len()])
        }
        fn alloc_snapshot_buf(&self, bytes: u64) -> Result<Self::SnapshotBuf, i32> {
            Ok(vec![0u8; bytes as usize])
        }
        fn snapshot_bytes(&self, _model: &Self::Model, _sequence: &Self::Sequence) -> Result<u64, i32> {
            Ok(0)
        }
        fn snapshot_into(
            &self,
            _model: &Self::Model,
            _sequence: &Self::Sequence,
            _dst: &mut [u8],
        ) -> Result<(), i32> {
            Ok(())
        }
        fn restore_sequence(
            &self,
            _model: &Self::Model,
            _sequence: &mut Self::Sequence,
            _src: &[u8],
        ) -> Result<(), i32> {
            Ok(())
        }
    }

    #[test]
    fn scheduler_construction_uses_the_runtime_adapter() {
        let model = Arc::new(Model::load(Arc::new(StubLeaf)).unwrap());
        let mut scheduler = scheduler(
            SchedulerConfig {
                model: "stub".into(),
                ..SchedulerConfig::default()
            },
            model,
            99,
        );
        scheduler
            .submit(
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
                    model: "stub".into(),
                    tokens: vec![1],
                    params: DecodeParams {
                        max_tokens: Some(1),
                        ..DecodeParams::default()
                    },
                },
                RequestClass::Interactive,
            )
            .unwrap();

        assert!(
            scheduler
                .advance()
                .iter()
                .any(|event| matches!(event, ignis_core::SchedEvent::Done { tokens: 1, .. }))
        );
    }
}
