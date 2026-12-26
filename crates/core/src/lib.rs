//! ignis-core: the engine's scheduling and state layer.
//!
//! v1 scope (`records-2026-11-27:docs/archive/ignis-v1.md` §2):
//! - scheduler: 1 global prefill lane + N decode lanes, full admission state
//!   machine (ADR 0004)
//! - paged KV cache in VRAM + block tables
//! - GDN state management (resumable at checkpoint/frontier boundaries only)
//! - request state machine (admit → prefill → decode → done / evict)
//! - the model topology config (`compute::ModelConfig`) the forward pass
//!   will be parameterized by, once the vendored compute adapter lands
//!   (GitHub #39 deleted the superseded flat-C-ABI forward; the
//!   replacement is tracked at `records-2026-11-27:docs/archive/ROADMAP.md`, P1-24 / #60)
//! - the model-load step ABI call (`model_load`, feature `cuda`, GitHub
//!   #53 / ADR 0009): builds the bound-tensor + topology descriptors the
//!   kernel leaf's `ignis_model_load` consumes
//! - the degenerate step ABI call (`step`, feature `cuda`, GitHub #54 /
//!   ADR 0009): embedding -> final norm -> output head -> argmax with every
//!   decoder layer skipped (test-only until P1-21/P1-22 add the layer
//!   bodies)
//! - the sequence handle step ABI call (`seq`, feature `cuda`, GitHub #55 /
//!   ADR 0009): KV page + GDN slot alloc/release, zeroed on allocation;
//!   snapshot/restore declared, not implemented until G4
//!
//! The **public contract** (what `ignis-server` and tests code against) is
//! [`types`] + [`scheduler`]: the [`Scheduler`] trait is driven by the
//! server, and the [`Compute`] trait is the only GPU-coupled seam (mocked
//! in CPU tests, ADR 0006). The engine's concrete modules (paged KV, GDN
//! state, request state machine, scheduler, KV-RAM host tier, prefix
//! reuse) are implemented on top of this contract.

pub mod admission;
// The leaf's scratch-arena rounding, one copy for the VRAM plan's lines.
pub(crate) mod arena;
// Test-only: the attention-input tap, reachable only with both the kernel
// linked (`cuda`) and the non-default `attn-tap` feature on.
#[cfg(all(feature = "cuda", feature = "attn-tap"))]
pub mod attn_tap;
pub mod chain_timing;
pub mod checkpoint;
pub mod compute;
pub mod concrete;
pub mod decision;
pub mod decode_attention;
// GitHub #881: Qwen4-35B-A3B's dense matrices in six bits, the load's option (its rewrite is
// cuda-only; which matrices it takes is not).
pub mod dense_six_bit;
// GitHub #267: the drafter's proposals at a sequence's frontier, for the
// replay of recorded turns (its leaf call is cuda-only; the lattice walk is
// not).
pub mod dflash2_readout;
// GitHub #812: a DFlash2 drafter's dimensions, which the loader hands the leaf.
pub mod dflash2_geometry;
// GitHub #814: reference drafts of a DFlash2 drafter, and the near-tie rule ignis's are held to.
pub mod dflash2_reference;
pub mod disk;
// GitHub #829: how many of its drafts a DFlash2 lane verifies a round.
pub mod draft_length;
// GitHub #829: a model's draft vocabulary, the rows its drafting head scores.
pub mod draft_vocab;
// GitHub #846: the expert format where the leaf meets it, a slot's tag and
// the kernel entries a slot table runs on.
pub mod expert_format;
#[cfg(feature = "cuda")]
pub mod flash_next;
// Test-only (GitHub #1010): the Flash-Next program's attention-score tap,
// behind the 27B's tap feature as `attn_tap` is.
#[cfg(all(feature = "cuda", feature = "attn-tap"))]
pub mod fn_attn_tap;
#[cfg(feature = "cuda")]
pub mod flash_next_dflash2;
#[cfg(feature = "cuda")]
pub mod flash_next_mtp;
pub mod flash_next_vision;
pub mod flash_next_counters;
pub mod forced_literal;
pub mod gdn;
#[cfg(feature = "cuda")]
pub mod gdn_layer;
#[cfg(feature = "cuda")]
pub mod gqa_layer;
pub mod gpu_profile;
pub mod host;
pub mod hq_ring;
pub mod image;
#[cfg(feature = "cuda")]
pub mod image_attn;
pub mod image_autoencoder;
#[cfg(feature = "cuda")]
pub mod image_dit;
pub mod image_encoder;
#[cfg(feature = "cuda")]
pub mod image_encoder_attn;
#[cfg(feature = "cuda")]
pub mod image_gemm;
pub mod image_leaf;
pub mod image_transformer;
#[cfg(feature = "cuda")]
pub mod image_vae;
pub mod image_vision;
pub mod identity;
pub mod kept;
pub mod kv;
pub mod kv_format;
pub mod lane_lines;
pub mod locate;
pub mod mock;
#[cfg(feature = "cuda")]
pub mod model_load;
// GitHub #620 (spec #618): the 27B's MTP head on the VRAM plan, CPU
// arithmetic the leaf's plan is held to.
pub mod mtp_head;
// GitHub #620: the MTP head's proposal readout, a test-only measurement seam
// (its leaf calls are cuda-only; its layout pin is not).
pub mod mtp_readout;
#[cfg(feature = "cuda")]
pub mod moe;
pub mod ngram;
pub mod ngram_table;
pub mod ngram_cache;
pub mod pointing;
pub mod exception_weights;
pub mod prefill_attention;
pub mod prefix;
pub mod constrained;
pub mod question_cuts;
pub mod request;
pub mod residency;
#[cfg(all(feature = "cuda", feature = "residual-tap"))]
pub mod residual_tap;
pub mod retained_slot;
pub mod rope_scaling;
// GitHub #575 (spec #574): the sampled draft's rule as a host reference, no
// GPU in it, for the device kernels to be held to.
pub mod sampled_draft;
pub mod scheduler;
#[cfg(feature = "cuda")]
pub mod seq;
pub mod shape_grant;
// GitHub #946: the widths of a solo read's spans, Qwen4-35B-A3B's adapting to
// the read's own measured speed within a wait bound.
pub mod solo_read;
pub mod speculation;
pub mod structured;
pub mod thinking_budget;
#[cfg(feature = "cuda")]
pub mod step;
// GitHub #340: the step ABI's decode options, a kernel-free mirror whose
// layout pin runs on CPU.
pub(crate) mod step_abi;
// GitHub #712: a verify round's runs from what the leaf wrote, kernel-free so
// that their reading and counting run on CPU.
pub(crate) mod verify_run;
#[cfg(feature = "cuda")]
pub mod trellis;
pub mod types;
pub mod vision;
pub mod vram;

pub use admission::{
    ActiveAdmissionSnapshot, AdmissionError, AdmissionProtection, AdmissionResources,
    ProtectionPhase, RetainedLaneCandidate,
};
pub use checkpoint::{
    CheckpointCounters, CheckpointEntry, CheckpointId, CheckpointMatch, CheckpointPool,
    RetainedKind, ReuseSource,
};
pub use compute::{LayerKind, ModelConfig};
pub use decision::{AnswerAlphabet, AnswerToken, LabelTokenizer, Readout};
pub use concrete::{
    Clock, ConcreteScheduler, DEFAULT_SERVING_CHUNK_TOKENS, MAX_PREFILL_ATTEMPTS, RoomStanding, SchedulerConfig,
    resolve_serving_chunk_tokens,
};
pub use host::{HostEntry, HostError, HostTier, KvRamVictim, RetainedKvRamEntry, Tier};
pub use identity::{
    ArtifactHash, BlobHeader, BlobIdentity, IdentityField, IdentityMismatch, KeyCache, MATCH_KEY_VERSION,
    MatchKey, MatchKeyChain, MediaKey, PromptContent, PromptKeys,
};
pub use kv_format::{
    DEFAULT_KV_POOL_BYTES, KV_PAGE_TOKENS, KvBudgetTooSmall, KvFormat, KvGeometry, KvPlaneDtype,
    KvPlaneSpec, KvPoolPlan, auto_kv_pool_bytes, plan_kv_pool, plan_kv_pool_for_context,
};
pub use mock::{FakeDisk, MockCall, MockCompute, MockSections};
pub use exception_weights::{ExceptionWeights, ExceptionWeightsSetting};
pub use prefill_attention::{
    GdnPrefill, PrefillAttention, PrefillAttentionPairs, PrefillDenseActivations, PrefillDenseFormat, PrefillDenseSwitch, PrefillHcActivations, PrefillLinear,
    PrefillSwiglu, W4a4ActivationLayout,
};
pub use decode_attention::HqDecodeAttention;
pub use prefix::{PrefixCache, PrefixClaim, PrefixEntry, PrefixId};
pub use request::{Request, admit_candidates, basic_admission};
pub use retained_slot::{
    NotTaken, RetainedHolder, RetainedSkip, RetainedSlot, RetainedSlotLedger, RetainedSlots,
};
pub use scheduler::{
    Compute, DecodeJob, DecodeOutcome, DiskBlob, DiskBlobMeta, DiskEvent, DiskOp, DiskOutcome, DiskSource,
    DiskTarget, KvRamEvent, KvRamMove, KvRamOutcome, Occupancy, PrefillJob, PrefillOutcome, RepairJob, RetainedAt,
    Scheduler, PendingToken, TransferWaker,
};
pub use rope_scaling::{
    DEFAULT_YARN_BETA_FAST, DEFAULT_YARN_BETA_SLOW, DEFAULT_YARN_TEMPERATURE,
    MAX_YARN_FACTOR, RopeScaling, RopeScalingError, RopeSetting,
};
pub use speculation::{BASE_SHAPE_DRAFT_TOKENS, DFLASH2_MAX_DRAFT_TOKENS, DraftRule, DrafterSampling, EXTENDED_SHAPE_MAX_LANES, MTP_MAX_DRAFT_TOKENS, PeriodTable, PeriodTableSetting, ProposalHead, ProposalHeadSetting, RoundShape, ShapeEstimate, ShapePolicy, ShapeRule, SHAPE_ESTIMATE_MAX_ROUNDS, Speculation, SpeculativeBackend, VERIFY_ONLY_MAX_DRAFT_TOKENS, WIDEST_DRAFT_TOKENS};
pub use vision::{
    DEFAULT_VISION_MAX_TOKENS, EmbeddingWidth, VISION_MAX_TOKENS_LIMIT, VISION_OBJECTS, Vision,
    VisionEnvelopeOutOfRange, VisionResidency, VisionWidthMismatch,
};
pub use vram::{
    ExpertResidency, KvPoolPolicy, KvPoolSize, OFFLOADED_KV_POOL_TOKENS, Residency, VramLines, VramMode, VramPlan,
    VramPlanError, VramRequest, expert_shortfall, plan_vram,
};
pub use types::{
    BackfillClass, ComputeError, DecisionRead, DecodeParams, EngineMode, FinishReason, LaneId, N_DECODE_LANES,
    RequestClass, RequestId, RequestIds, RequestInput, RequestState, SchedEvent, SpecCounters, SubmitError,
    TokenId,
};
