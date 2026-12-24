//! The model-load step ABI call (ADR 0009, GitHub #53, P1-17).
//!
//! Builds the flat bound-tensor + topology descriptors the kernel leaf's
//! `ignis_model_load` (`kernel/include/ignis_model.h`) consumes from a
//! [`MaterializedArtifact`] the [`ignis_artifact::CudaDevice`] path placed on
//! the device, and wraps the loaded handle so it releases on [`Drop`].
//!
//! Scope (P1-17): the text-scope tensors ([`ignis_artifact::bind_text_scope_27b`]) become
//! bound-tensor descriptors; the [`ModelConfig::qwen38_27b`] topology
//! crosses once. The `*_input_scale_divisor` objects are bound and
//! shape-checked against the artifact (ADR 0002 — a missing or mis-shaped
//! one is still a load failure) and never get their own bound-tensor
//! descriptor, but each one's value is read and carried on its paired
//! NVFP4 weight's descriptor (GitHub #58): the reference's NVFP4 `Weight`
//! validation requires a finite, positive divisor regardless of compute
//! policy, even though the W4A4 path that multiplies by it is still G2
//! (GitHub #36).

#![cfg(feature = "cuda")]

use std::ffi::{CStr, CString};
use std::os::raw::c_void;

use ignis_artifact::flash_next::{self, FlashNextGeometry, FlashNextPlan};
use ignis_artifact::{
    model_scope_27b_of, DeviceEncoding, DraftModule, InventoryEntry, MaterializationPlan, MaterializedArtifact,
    ModelScope, NumericFormat, ObjectHandle, Reader, StorageLayout,
};

use crate::compute::{ModelConfig, ModelFamily};
use crate::exception_weights::ExceptionWeights;
use crate::expert_format::ExpertKernels;
use crate::kv_format::KvFormat;
use crate::prefill_attention::{PrefillAttention, PrefillAttentionPairs, PrefillDenseActivations, PrefillHcActivations, PrefillLinear};
use crate::rope_scaling::RopeScaling;
use crate::speculation::{FlashNextSpeculation, ProposalHead, SpeculativeBackend, Speculation};
use crate::vision::Vision;

pub(crate) mod ffi {
    use std::os::raw::{c_char, c_void};

    use crate::compute::IgnisTopology;

    /// Opaque loaded-model handle (`kernel/include/ignis_model.h`).
    ///
    /// FFI-safe: `#[repr(C)]` + non-zero-sized so `*mut IgnisModel` is a
    /// valid C pointer across the boundary (mirrors
    /// `ignis_artifact::ffi::IgnisDevice`). `pub(crate)`: the step ABI
    /// (`crate::step`, GitHub #54) passes the same handle to
    /// `ignis_prefill` / `ignis_decode`.
    #[repr(C)]
    pub struct IgnisModel([u8; 1]);

    /// 1:1 with `struct ignis_bound_tensor`.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct IgnisBoundTensor {
        pub name: *const c_char,
        pub qtype: i32,
        pub layout: i32,
        pub qdata: *const c_void,
        pub qhigh: *const c_void,
        pub scales: *const c_void,
        pub bytes: u64,
        pub shape: [i32; 4],
        pub padded_shape: [i32; 4],
        pub ndim: u32,
        pub weight_scale_divisor: f32,
        pub input_scale_divisor: f32,
    }

    /// 1:1 with `struct ignis_model_load_options` (ADR 0016: `size` first).
    /// `PartialEq` without `Eq`: the four rope scalars below are floats.
    #[repr(C)]
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct IgnisModelLoadOptions {
        pub size: u32,
        pub speculative_backend: i32,
        pub draft_tokens: u32,
        /// GitHub #177: the vision envelope, 0 = no vision.
        pub vision_max_tokens: u32,
        /// GitHub #243: the embedding pool's bytes, 0 without vision.
        pub vision_embedding_pool_bytes: u64,
        /// GitHub #227: the text rotary table. A factor of 0 or 1 is no
        /// scaling (the linear table); the three below are the YaRN ramp's
        /// and are read only with a factor.
        pub rope_scaling_factor: f32,
        pub rope_scaling_temperature: f32,
        pub rope_scaling_beta_fast: f32,
        pub rope_scaling_beta_slow: f32,
        /// The most merged tokens one vision item may hold; 0 = the envelope.
        pub vision_item_max_tokens: u32,
        /// GitHub #275 (ADR 0041): the most keys of a text span an attention
        /// readout reads, and so the room the load reserves for one; 0 =
        /// none.
        pub attention_text_max_keys: u32,
        /// GitHub #302: Flash-Next's decode lanes (0 = 3, at most 8); GitHub
        /// #336: the 27B's too (0 = 8, at most 8).
        pub decode_lanes: u32,
        /// GitHub #302: Flash-Next's expert residency, borrowed for the
        /// model's life (`ignis_residency`); null on the 27B.
        pub residency: *mut std::ffi::c_void,
        /// GitHub #307: Flash-Next's draft row budget (spec flash-next/07,
        /// [`crate::speculation::flash_next_window`]); 0 = the default's
        /// 8 rows, up to 32, and 0 on the 27B.
        pub draft_row_budget: u32,
        /// GitHub #307: the MTP head's expert slot table under the MTP
        /// backend (host `[512 * 2]` [`IgnisMoeSlot`]s), null otherwise.
        pub mtp_expert_slots: *const IgnisMoeSlot,
        /// GitHub #335: the 27B's prompt attention band pass,
        /// [`crate::prefill_attention::PrefillAttention::abi_code`]: 0 = 8-bit,
        /// 1 = FP16 accumulate, 2 = the integer band. Flash-Next's attention
        /// is QSA and takes 0.
        pub prefill_attention: u32,
        /// GitHub #414 (ADR 0075): where the vision tower lives,
        /// [`crate::vision::VisionResidency::abi_code`]: 0 = the device, 1 =
        /// pinned host memory, staged for each encode. 0 without vision.
        pub vision_residency: u32,
        /// GitHub #505 (spec #503): the 27B's trellis prefill route,
        /// [`crate::prefill_attention::PrefillLinear::abi_code`]: 0 = the
        /// fused prefill, 1 = the dense prefill (GitHub #509; the NVFP4 body
        /// refuses it). Flash-Next takes 0.
        pub prefill_linear: u32,
        /// GitHub #576 (ADR 0090): the verify round's draft rule,
        /// [`crate::speculation::DraftRule::abi_code`]: 0 = the fixed draft,
        /// 1 = the sampled draft, which needs a draft window and which
        /// Flash-Next refuses.
        pub draft_rule: u32,
        /// Read under the sampled draft only: the drafter's temperature as a
        /// factor of the lane's, and its top-p.
        pub drafter_temperature_factor: f32,
        pub drafter_top_p: f32,
        /// GitHub #689: the shape rule's thresholds, read on a DFlash2 load
        /// past 7 drafts alone ([`crate::speculation::ShapeRule`]); 0 is the
        /// rule's default.
        pub shape_enter_accepted: u32,
        pub shape_stay_accepted: u32,
        /// GitHub #690: the shape policy, read there alone
        /// ([`crate::speculation::ShapePolicy::abi_code`], 0 = `aggregate`),
        /// the rounds a lane's expectations read over and the period ratios
        /// at 1..4 lanes in thousandths ([`crate::speculation::ShapeEstimate`]);
        /// 0 is each's default.
        pub shape_policy: u32,
        pub shape_estimate_rounds: u32,
        pub shape_period_ratios: [u32; 4],
        /// GitHub #714 (spec #711): the device retained slots of the pool the
        /// load's rounds run on, whose GDN slots a mixed round's fold takes
        /// beside the lanes': read to plan the mixed graphs alone; 0 on
        /// Flash-Next.
        pub retained_device_slots: u32,
        /// GitHub #715: the cost table's mixed entries, in
        /// [`crate::lane_lines::MIXES`]' order, in thousandths
        /// ([`crate::speculation::PeriodTable::mixed`]), read by the shape
        /// policy `mixed` alone; 0 is each's default.
        pub shape_mixed_period_ratios: [u32; 12],
        /// GitHub #812: under DFlash2 the drafter's dimensions as its file
        /// states them; null is Qwen3.8-27B's.
        pub dflash2: *const crate::dflash2_geometry::Dflash2Geometry,
        /// GitHub #814: under DFlash2 on Flash-Next's program, the program
        /// layer whose attention input fills each feature tap, `dflash2.taps`
        /// of them ([`crate::flash_next_dflash2::Dflash2Load`]); null on the
        /// 27B, which taps its layers' outputs.
        pub dflash2_attention_inputs: *const u32,
        /// GitHub #829: the drafter's draft vocabulary, `draft_vocab_count`
        /// token ids ([`crate::draft_vocab::DraftVocab`]); null drafts over
        /// the whole head. Flash-Next's program alone, under MTP or DFlash2.
        pub draft_vocab: *const i32,
        pub draft_vocab_count: u32,
        /// GitHub #829: nonzero adds the load's context rows and the
        /// whole-head mode beside the list, a measurement's arm.
        pub draft_vocab_context: u32,
        /// GitHub #833: how a verify round's commit stops the MTP head's
        /// chain on a draft vocabulary
        /// ([`crate::speculation::MtpChain`]); all 0 drafts the window.
        pub mtp_chain_column_cost: f32,
        pub mtp_chain_step_cost: f32,
        pub mtp_chain_threshold: f32,
        /// GitHub #880: the activations Qwen4-35B-A3B's prompt chunks feed
        /// their dense FP8 matrices
        /// ([`crate::prefill_attention::PrefillDenseActivations::abi_code`]);
        /// 0 on every other load, the leaf refusing FP8 there by name.
        pub prefill_dense_activations: u32,
        /// GitHub #846: the kernel entries the routed experts' slot tables
        /// and the MTP head's run on, by their records' expert format
        /// ([`crate::expert_format::ExpertKernels::abi_code`]); 0 (trellis)
        /// on the 27B, which has neither.
        pub expert_format: u32,
        pub mtp_expert_format: u32,
        /// GitHub #847: the routed experts' static activation scales when
        /// they are NVFP4, `nvfp4_activation_scale_layers` pairs of floats,
        /// gate/up's then down's, as the checkpoint stores them; null and 0
        /// on any other load. The leaf copies them at load.
        pub nvfp4_activation_scales: *const f32,
        pub nvfp4_activation_scale_layers: u32,
        /// GitHub #934 (ADR 0113): on a Flash-Next program's load whose
        /// residency names the solo read's block, the prefill chunk the
        /// program's buffers are carved at there, below the load's solo
        /// width; 0 on every other load. In the tail padding.
        pub solo_narrow_tokens: u32,
        /// GitHub #944: the activations Qwen4-35B-A3B's prompt chunks feed
        /// the hyper-connection mixes
        /// ([`crate::prefill_attention::PrefillHcActivations::abi_code`]);
        /// 0 (the dense products' route) on every other load, which reads
        /// none. Appended at the end: the struct grew by one uint32 and its
        /// tail padding.
        pub prefill_hc_activations: u32,
        /// GitHub #951: on a Flash-Next program's load, the VRAM plan's line
        /// for its prompt chunk graphs in bytes
        /// ([`crate::vram::PrefillGraphBudget::bytes`]), which the execs it keeps
        /// and readies take no more of at once; 0 on every other load. In
        /// the tail padding.
        pub prefill_graph_bytes: u32,
        /// GitHub #949: whether Qwen4-35B-A3B's listed prompt calls attend
        /// their rows in pairs
        /// ([`crate::prefill_attention::PrefillAttentionPairs::abi_code`]);
        /// 0 (the card's plan) on every other load, which reads none.
        /// Appended at the end: the struct grew by one uint32 and its tail
        /// padding.
        pub prefill_attention_pairs: u32,
        /// GitHub #986: the MTP head's rounds past 8 rows, a base and a cost
        /// a row, and the rows a round is allotted within
        /// ([`crate::speculation::MtpChain`]). Appended at the end, in the
        /// padding and on: the struct grew by two words.
        pub mtp_chain_wide_cost: f32,
        pub mtp_chain_wide_row_cost: f32,
        pub mtp_chain_rows: u32,
        /// GitHub #987: the rows from which a Qwen4-35B-A3B verify call takes
        /// its dense matrices and mixes in one launch
        /// ([`crate::speculation::FlashNextSpeculation::launch_from`]); 0 is
        /// the leaf's 9. Appended at the end: the struct grew by one uint32
        /// and its tail padding.
        pub verify_launch_from: u32,
        /// GitHub #1024: beside `prefill_graph_bytes`, what one node of a
        /// prompt chunk graph's exec is planned to take of that line
        /// ([`crate::vram::PrefillGraphBudget::node_bytes`]); 0 on every
        /// other load, which reads none.
        pub prefill_graph_node_bytes: u32,
        /// GitHub #1024: and what the execs kept at once are planned to take
        /// of it past their nodes, together ([`crate::vram::PrefillGraphBudget::margin_bytes`]).
        /// Appended at the end: the struct grew by one uint32 and its tail
        /// padding.
        pub prefill_graph_margin_bytes: u32,
    }

    /// 1:1 with `struct ignis_moe_slot` (`kernel/include/ignis_moe.h`): an
    /// expert projection's device record and its expert format's tag
    /// ([`crate::expert_format::slot_tag`]: a trellis K as 2K).
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct IgnisMoeSlot {
        pub record: *const std::ffi::c_void,
        pub k2: u32,
        pub reserved: u32,
    }

    /// 1:1 with `struct ignis_model_reservations` (GitHub #210): every
    /// device reservation a load makes beside the weights, one field per
    /// VRAM plan line.
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct IgnisModelReservations {
        pub workspace_bytes: u64,
        pub media_embedding_bytes: u64,
        pub sampling_bytes: u64,
        pub decode_graph_bytes: u64,
        pub verify_round_bytes: u64,
        pub drafter_round_bytes: u64,
        /// GitHub #302: Flash-Next's activations and MoE buffers outside the
        /// workspace; 0 on the 27B.
        pub activation_bytes: u64,
        /// GitHub #339: the 27B trellis body's workspace (`ignis_trellis_workspace`),
        /// sized by the leaf's plan (`trellis_workspace_bytes` in
        /// `kernel/src/model.cu`, behind `ignis_model_plan_reservations`) as the
        /// op's answer for the load's widest call; 0 on the NVFP4 body and on
        /// Flash-Next.
        pub trellis_workspace_bytes: u64,
        /// GitHub #509: the dense prefill's one buffer, the INT8 copy of the
        /// body's largest trellis matrix; 0 unless the load runs the dense
        /// prefill.
        pub trellis_dense_bytes: u64,
        /// GitHub #650: on Windows, the NVFP4 body's W4A4 TMA products'
        /// descriptor slots (`kernel/src/tma_descriptor_cache.h`); 0 on Linux,
        /// the trellis body, Flash-Next, a card below compute capability 12, a
        /// chunk below 1,024 tokens and under `IGNIS_TMA_DESCRIPTOR_CACHE=0`.
        pub tma_descriptor_bytes: u64,
        /// GitHub #714 (spec #711): the mixed rounds' graphs, a verify and an
        /// append graph for each mix the load captures when mixed rounds are
        /// asked, at one mix's measured bytes
        /// ([`crate::lane_lines::mixed_graphs`] mirrors it); a loaded model
        /// reports the line it planned. 0 but on a DFlash2 load of either body
        /// at 15 drafts with mixed rounds asked: the shape policy `mixed` with
        /// `IGNIS_MIXED_ROUNDS` unset, or the switch at `1`.
        pub mixed_graphs_bytes: u64,
    }

    /// 1:1 with `struct ignis_model_stats`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    pub struct IgnisModelStats {
        /// The bound tensors' bytes in device memory.
        pub vram_bytes: u64,
        pub bound_tensor_count: u64,
        /// GitHub #177, #212: what vision adds beside a text load in VRAM --
        /// the output transient (the embedding pool, unless the `host` vision
        /// residency maps it, GitHub #415), and whatever the encoder's
        /// workspace grows the shared scratch past the prefill scratch.
        pub vision_reserved_bytes: u64,
        /// GitHub #210: what the load holds beside the weights, read off its
        /// own buffers.
        pub reserved: IgnisModelReservations,
        /// ADR 0062: the bound tensors' bytes the leaf found in mapped host
        /// memory (the 27B's token embedding, and its vision tower under the
        /// `host` vision residency, ADR 0075), apart from `vram_bytes`; under
        /// that residency with the embedding pool's mapped allocation beside
        /// them (GitHub #415).
        pub host_mapped_bytes: u64,
    }

    unsafe extern "C" {
        pub fn ignis_model_load(
            tensors: *const IgnisBoundTensor,
            count: u64,
            topology: *const IgnisTopology,
            prefill_chunk_tokens: u32,
            max_context_tokens: u32,
            kv_format: i32,
            options: *const IgnisModelLoadOptions,
            out_model: *mut *mut IgnisModel,
        ) -> i32;

        pub fn ignis_model_plan_reservations(
            tensors: *const IgnisBoundTensor,
            count: u64,
            topology: *const IgnisTopology,
            prefill_chunk_tokens: u32,
            max_context_tokens: u32,
            kv_format: i32,
            options: *const IgnisModelLoadOptions,
            out: *mut IgnisModelReservations,
        ) -> i32;

        pub fn ignis_model_plan_vision_item_max_tokens(
            tensors: *const IgnisBoundTensor,
            count: u64,
            topology: *const IgnisTopology,
            prefill_chunk_tokens: u32,
            max_context_tokens: u32,
            kv_format: i32,
            options: *const IgnisModelLoadOptions,
            staging_ring_bytes: u64,
            out_tokens: *mut u32,
        ) -> i32;

        pub fn ignis_model_stats(model: *const IgnisModel, out_stats: *mut IgnisModelStats) -> i32;

        pub fn ignis_model_gdn_prefill(model: *const IgnisModel) -> u32;

        pub fn ignis_model_prefill_attention_pairs_here(option: u32) -> i32;

        pub fn ignis_model_prefill_dense_route_here(option: u32) -> u32;

        pub fn ignis_model_hq_decode_attention(model: *const IgnisModel) -> u32;

        pub fn ignis_model_extended_attention(model: *const IgnisModel) -> u32;

        pub fn ignis_model_extended_one_pass(model: *const IgnisModel) -> u32;

        pub fn ignis_model_mtp_head_linear(model: *const IgnisModel) -> u32;

        pub fn ignis_model_prefill_swiglu(model: *const IgnisModel) -> u32;

        pub fn ignis_model_w4a4_activation_layout(model: *const IgnisModel) -> u32;

        pub fn ignis_model_vision_item_max_tokens(model: *const IgnisModel) -> u32;

        pub fn ignis_model_stream(model: *const IgnisModel) -> *mut c_void;

        pub fn ignis_model_free(model: *mut IgnisModel);

        pub fn ignis_model_last_error() -> *const c_char;
    }
}

pub use ffi::{IgnisModelReservations, IgnisModelStats};

/// A loaded model handle (releases via `ignis_model_free` on [`Drop`]).
pub struct Model {
    handle: *mut ffi::IgnisModel,
    /// The columns of every row of logits its steps write.
    vocab: usize,
    /// One token's n-gram table rows, as its steps read them; 0 on a model
    /// without the n-gram embedding.
    ngram_token_bytes: usize,
}

/// GitHub #949: whether a Qwen4-35B-A3B load of `option` on the current device attends its listed prompt calls
/// in pairs, as the leaf will decide it at load (the card's plan for `auto`), asked before the load.
pub fn prefill_attention_pairs_run(option: PrefillAttentionPairs) -> bool {
    unsafe { ffi::ignis_model_prefill_attention_pairs_here(option.abi_code()) == 1 }
}

/// GitHub #971: the route a Qwen4-35B-A3B load of `route` runs its dense prompt products on, on the current
/// device, as the leaf will decide it at load: BF16, FP8 or INT8, the two routes that follow the card
/// ([`PrefillDenseActivations::Auto`], [`PrefillDenseActivations::Int8Below12`]) resolved. Asked before the load.
pub fn prefill_dense_route_run(route: PrefillDenseActivations) -> PrefillDenseActivations {
    match unsafe { ffi::ignis_model_prefill_dense_route_here(route.abi_code()) } {
        1 => PrefillDenseActivations::Fp8,
        3 => PrefillDenseActivations::Int8,
        _ => PrefillDenseActivations::Bf16,
    }
}

impl Model {
    /// VRAM / bound-tensor statistics the leaf reports for this load.
    pub fn stats(&self) -> IgnisModelStats {
        let mut stats = IgnisModelStats::default();
        let rc = unsafe { ffi::ignis_model_stats(self.handle, &mut stats) };
        assert_eq!(rc, 0, "ignis_model_stats: null handle (unreachable — Model always holds one)");
        stats
    }

    /// The gated delta net prefill route this load runs (GitHub #514; a
    /// Flash-Next program's too, GitHub #933), as the leaf decided it at load.
    pub fn gdn_prefill(&self) -> crate::GdnPrefill {
        let code = unsafe { ffi::ignis_model_gdn_prefill(self.handle) };
        crate::GdnPrefill::from_abi(code).unwrap_or_else(|| panic!("ignis_model_gdn_prefill: unknown route {code}"))
    }

    /// The attention route this load's decode and verify rounds run (GitHub
    /// #572), as the leaf decided it at load: ours on a Blackwell card's
    /// hq-e8-2b load, the vendored one otherwise or under
    /// `IGNIS_HQ_DECODE_ATTENTION=vendored`.
    pub fn hq_decode_attention(&self) -> crate::HqDecodeAttention {
        let code = unsafe { ffi::ignis_model_hq_decode_attention(self.handle) };
        crate::HqDecodeAttention::from_abi(code)
            .unwrap_or_else(|| panic!("ignis_model_hq_decode_attention: unknown route {code}"))
    }

    /// GitHub #688 (spec #684): the route this load's extended rounds attend
    /// on, in chunks of the small-T tile, as the latest
    /// [`crate::step::capture_decode_graphs`] decided it (before the load's
    /// first, as the switch unset decides it): ours where
    /// [`Model::hq_decode_attention`] is, unless `IGNIS_EXTENDED_ATTENTION=vendored`;
    /// the vendored chunked route otherwise; `None` on a load without an
    /// extended round shape.
    pub fn extended_attention(&self) -> Option<crate::HqDecodeAttention> {
        let code = unsafe { ffi::ignis_model_extended_attention(self.handle) };
        crate::HqDecodeAttention::from_extended_abi(code)
            .unwrap_or_else(|unknown| panic!("ignis_model_extended_attention: unknown route {unknown}"))
    }

    /// GitHub #778: how this load's extended rounds on ignis's route run their
    /// two chunks, as the latest [`crate::step::capture_decode_graphs`]
    /// decided it (before the load's first, as the switch unset decides it):
    /// `Some(true)` both in one pass, the default; `Some(false)` one chunk at
    /// a time, under `IGNIS_EXTENDED_ONE_PASS=0`; `None` where
    /// [`Model::extended_attention`] is not ours.
    pub fn extended_one_pass(&self) -> Option<bool> {
        let code = unsafe { ffi::ignis_model_extended_one_pass(self.handle) };
        crate::HqDecodeAttention::one_pass_from_abi(code)
            .unwrap_or_else(|unknown| panic!("ignis_model_extended_one_pass: unknown code {unknown}"))
    }

    /// The route this load's MTP head runs its matrices on (GitHub #627), as
    /// the leaf decided it at load: ours on an RTX 30 or RTX 40 card, the
    /// vendored `ops::linear` on Blackwell unless `IGNIS_MTP_HEAD_LINEAR=ours`;
    /// `None` on a load without the head.
    pub fn mtp_head_linear(&self) -> Option<crate::mtp_head::HeadLinear> {
        let code = unsafe { ffi::ignis_model_mtp_head_linear(self.handle) };
        crate::mtp_head::HeadLinear::from_abi(code)
            .unwrap_or_else(|unknown| panic!("ignis_model_mtp_head_linear: unknown route {unknown}"))
    }

    /// The route this load's prefill runs its MLP gate and up product on and
    /// the epilogue it runs (GitHub #651, #653), as the leaf decided it at
    /// load: quant unless `IGNIS_PREFILL_SWIGLU` names `fused` or `split`;
    /// `None` on a load whose prefill runs no W4A4 TMA product, as
    /// [`Self::w4a4_activation_layout`] answers.
    pub fn prefill_swiglu(&self) -> Option<crate::PrefillSwiglu> {
        let code = unsafe { ffi::ignis_model_prefill_swiglu(self.handle) };
        crate::PrefillSwiglu::from_abi(code)
            .unwrap_or_else(|unknown| panic!("ignis_model_prefill_swiglu: unknown route {unknown}"))
    }

    /// The layout this load's W4A4 prefill products read their activations
    /// in (GitHub #652), as the leaf decided it at load: K-tile-major where
    /// the prefill runs the W4A4 TMA route, token-major there under
    /// `IGNIS_W4A4_ACTIVATION_LAYOUT=token`; `None` on a load whose prefill
    /// runs no such product.
    pub fn w4a4_activation_layout(&self) -> Option<crate::W4a4ActivationLayout> {
        let code = unsafe { ffi::ignis_model_w4a4_activation_layout(self.handle) };
        crate::W4a4ActivationLayout::from_abi(code)
            .unwrap_or_else(|unknown| panic!("ignis_model_w4a4_activation_layout: unknown layout {unknown}"))
    }

    /// The most merged tokens one media item may hold on this load (GitHub
    /// #557): what its encoder's share of the scratch was sized for, and so
    /// the item bound its processor serves. Flash-Next's is the largest item
    /// its prefill scratch and its expert staging ring hold (GitHub #558), at
    /// most the bound it was loaded with (ADR 0087). 0 without vision.
    pub fn vision_item_max_tokens(&self) -> u32 {
        unsafe { ffi::ignis_model_vision_item_max_tokens(self.handle) }
    }

    /// The stream every step of this load runs on (`ignis_model_stream`):
    /// work queued there runs after the last step and before the next, with
    /// no wait of the host's. Flash-Next's lending lends and hands back on it
    /// ([`DeviceResidency::lend`](crate::residency::device::DeviceResidency::lend)).
    pub fn stream(&self) -> *mut c_void {
        unsafe { ffi::ignis_model_stream(self.handle) }
    }

    /// The vocabulary the loaded model scores, a logits row's length.
    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// One token's n-gram table rows as this load's steps read them, a
    /// Flash-Next load's; 0 on the 27B, which reads none.
    pub fn ngram_token_bytes(&self) -> usize {
        self.ngram_token_bytes
    }

    /// The raw handle the step ABI (`crate::step`, GitHub #54) passes to
    /// `ignis_prefill` / `ignis_decode`. `pub(crate)`: never exposed outside
    /// this crate (mirrors the handle's own C-ABI opacity).
    pub(crate) fn handle(&self) -> *mut ffi::IgnisModel {
        self.handle
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { ffi::ignis_model_free(self.handle) };
    }
}

/// Mirrors `ninfer::QType` (`kernel/vendor/src/core/tensor.h`) numeric
/// values -- 1:1 with `enum ignis_qtype`, whose trellis codes (GitHub #339)
/// extend past the vendored enum: the leaf binds them into its own trellis
/// weights, never into a `ninfer::Weight`.
fn qtype_code(format: NumericFormat) -> i32 {
    match format {
        NumericFormat::Q4G64F16S => 0,
        NumericFormat::Q5G64F16S => 1,
        NumericFormat::Q6G64F16S => 2,
        NumericFormat::W8G32F16S => 3,
        NumericFormat::Bf16 => 4,
        NumericFormat::Fp32 => 5,
        NumericFormat::I32 => 6,
        NumericFormat::Nvfp4 => 7,
        NumericFormat::Fp8E4M3FnRowBf16S => 8,
        // The 27B's trellis body (spec 27b-16gb/05a), one code per K.
        NumericFormat::TrellisMul1K2 => 64,
        NumericFormat::TrellisMul1K2p5 => 65,
        NumericFormat::TrellisMul1K3 => 66,
        NumericFormat::TrellisMul1K4 => 67,
        NumericFormat::TrellisMul1K5 => 68,
        NumericFormat::TrellisMul1K6 => 69,
        // Flash-Next formats are not bound by the 27B loader.
        NumericFormat::I64 | NumericFormat::Q4G32F16S => -1,
    }
}

/// Mirrors `ninfer::QuantLayout` -- 1:1 with `enum ignis_quant_layout`, and
/// its trellis code (GitHub #339) past the vendored enum.
fn layout_code(layout: StorageLayout) -> i32 {
    match layout {
        StorageLayout::RowSplitK128V1 => 0,
        StorageLayout::ContiguousLeV1 => 1,
        StorageLayout::BlockScaleK16M128x4V1 => 2,
        StorageLayout::RowScaleV1 => 3,
        StorageLayout::TrellisTile16V1 => 64,
        // Flash-Next's n-gram table and Qwen4-35B-A3B's NVFP4 expert records
        // are not bound by the 27B loader.
        StorageLayout::RowInterleavedV1 | StorageLayout::BlockScaleK16M128x4ExpertV1 => -1,
    }
}

/// Validates the P2-01 (GitHub #83) load options before any device or FFI
/// work: `prefill_chunk_tokens` must be a nonzero multiple of 128 (the
/// reference's own alignment rule, and the alignment the vendored GDN
/// chunked kernels' 64-token chunk divides evenly), `max_context_tokens`
/// must be positive. The leaf validates the same rule again
/// (`kernel/src/model.cu`, defense in depth for a caller that bypasses this
/// wrapper); checking here first fails fast without touching the reader,
/// the artifact, or the device.
fn validate_prefill_config(prefill_chunk_tokens: u32, max_context_tokens: u32) -> Result<(), String> {
    if prefill_chunk_tokens == 0 || prefill_chunk_tokens % 128 != 0 {
        return Err(format!(
            "load_qwen38_27b: prefill_chunk_tokens ({prefill_chunk_tokens}) must be a nonzero multiple of 128"
        ));
    }
    if max_context_tokens == 0 {
        return Err("load_qwen38_27b: max_context_tokens must be positive".to_string());
    }
    // A chunk wider than the sequence pool's own context bound can never be
    // prefilled anyway, and the GQA attention workspace query needs
    // max_visible_keys >= the query width it is sized for.
    if prefill_chunk_tokens > max_context_tokens {
        return Err(format!(
            "load_qwen38_27b: prefill_chunk_tokens ({prefill_chunk_tokens}) must not exceed max_context_tokens ({max_context_tokens})"
        ));
    }
    Ok(())
}

/// The input divisor a weight-only NVFP4 descriptor carries. Nothing reads it
/// as a divisor (the drafter runs A16), but the vendored NVFP4 weight
/// validation requires every weight's input divisor to be finite and
/// positive whatever the route, so 0 fails the first dispatch ("invalid NVFP4
/// weight", P5-03, GitHub #152). 1.0 is the reference's own value for these
/// weights (`targets/qwen3_6_27b/impl/load/bindings.cpp`, `dflash2_matrix`).
pub(crate) const WEIGHT_ONLY_NVFP4_INPUT_DIVISOR: f32 = 1.0;

/// A bound tensor does not cross the ABI if it is a
/// `*_input_scale_divisor` scalar (the W4A4 path that reads them is
/// P2-03, GitHub #85) -- its presence and shape are already validated by
/// [`ignis_artifact::bind_text_scope_27b`].
fn crosses_the_abi(name: &str) -> bool {
    !name.ends_with("/input_scale_divisor")
}

/// An NVFP4 weight with no paired `*_input_scale_divisor` object: the DFlash2
/// drafter's matrices are weight-only (it runs A16; the reference's
/// `qwen3.8-27b-artifact.md` §15.1), so its descriptors carry
/// [`WEIGHT_ONLY_NVFP4_INPUT_DIVISOR`] — no W4A4 path reads it.
fn is_weight_only_nvfp4(name: &str) -> bool {
    name.starts_with("dflash2/")
}

/// The artifact module a speculation option binds beside the text scope
/// (P5-02, GitHub #150). One mapping, shared by the server's binder call and
/// this load, so the handles and the descriptors cannot name different
/// scopes.
pub fn draft_module(speculation: Option<Speculation>) -> Option<DraftModule> {
    speculation.and_then(|s| match s.backend() {
        SpeculativeBackend::Dflash2 => Some(match s.proposal_head() {
            ProposalHead::Full => DraftModule::Dflash2,
            ProposalHead::Shortlist => DraftModule::Dflash2ShortlistHead,
        }),
        // The verify substrate binds no drafter (P5-04, GitHub #153): the
        // text scope alone.
        SpeculativeBackend::VerifyOnly => None,
        // GitHub #620: the 27B's own MTP head, its 12 `mtp/` objects.
        // Flash-Next's head comes from a companion container, never from
        // this module (spec flash-next/07): its loads bind no 27B scope.
        SpeculativeBackend::Mtp => Some(DraftModule::Mtp),
    })
}

/// Every module a load with these options binds (GitHub #177): one mapping,
/// shared by the server's binder call and this load, so the handles and the
/// descriptors cannot name different scopes. `exceptions` (GitHub #341) is
/// how the binder holds the BF16 exception tensors; the load reads that back
/// from the placements, so it never has to be told.
pub fn model_scope(speculation: Option<Speculation>, vision: Option<Vision>, exceptions: ExceptionWeights) -> ModelScope {
    ModelScope {
        draft: draft_module(speculation),
        vision: vision.is_some(),
        vision_residency: vision.map_or_else(Default::default, |v| v.residency()),
        fp8_exceptions: exceptions.is_fp8(),
    }
}

/// The keys of a text span a load of `reader`'s artifact reserves an
/// attention readout's room for (GitHub #275, ADR 0041; GitHub #278, ADR
/// 0042): the widest span a `locate` reads in one prefill — the shortlist's
/// window, which is past the vote's measured ceiling — when the artifact is
/// calibrated for `locate`, and none otherwise: a load nobody calibrated for
/// `locate` never reads a text span, so it reserves nothing for one.
pub fn text_readout_keys(reader: &Reader) -> u32 {
    crate::locate::calibration(crate::identity::ArtifactHash::from_bytes(reader.content_hash()))
        .map_or(0, |calibration| calibration.window_keys.max(calibration.max_keys))
}

/// The options struct a load crosses the ABI with: `None` (a NULL pointer,
/// ADR 0016's production defaults) when the load selects none of
/// speculation, vision, a scaled rotary table, a text readout's room or
/// fewer decode lanes than the leaf's eight, so such a load is exactly what
/// it was before any of them existed. GitHub #720: the cost table it
/// crosses is the one a load of `body` runs
/// ([`crate::speculation::ShapeEstimate::period_table`]).
fn load_options(
    speculation: Option<Speculation>,
    vision: Option<Vision>,
    rope_scaling: RopeScaling,
    text_keys: u32,
    prefill_attention: PrefillAttention,
    prefill_linear: PrefillLinear,
    decode_lanes: u32,
    body: ignis_artifact::Body27b,
) -> Option<ffi::IgnisModelLoadOptions> {
    (speculation.is_some()
        || vision.is_some()
        || rope_scaling.is_yarn()
        || text_keys > 0
        || prefill_attention != PrefillAttention::default()
        || prefill_linear != PrefillLinear::default()
        || decode_lanes != crate::N_DECODE_LANES as u32)
    .then(|| {
        ffi::IgnisModelLoadOptions {
            size: std::mem::size_of::<ffi::IgnisModelLoadOptions>() as u32,
            // IGNIS_SPECULATIVE_NONE
            speculative_backend: speculation.map_or(0, |s| s.backend().abi_code()),
            draft_tokens: speculation.map_or(0, |s| s.draft_tokens()),
            vision_max_tokens: vision.map_or(0, |v| v.max_tokens()),
            vision_embedding_pool_bytes: vision.map_or(0, |v| v.requested_pool_bytes()),
            // GitHub #227: `none` crosses as a zero factor, which is the
            // leaf's linear branch -- the same table a NULL options pointer
            // gets, so a load that scales nothing is untouched by this.
            rope_scaling_factor: rope_scaling.factor(),
            rope_scaling_temperature: rope_scaling.temperature(),
            rope_scaling_beta_fast: rope_scaling.beta_fast(),
            rope_scaling_beta_slow: rope_scaling.beta_slow(),
            vision_item_max_tokens: vision.map_or(0, |v| v.item_max_tokens()),
            attention_text_max_keys: text_keys,
            // GitHub #336: the 27B's lanes, which the leaf reads 0 as 8 of.
            decode_lanes,
            residency: std::ptr::null_mut(),
            draft_row_budget: 0,
            mtp_expert_slots: std::ptr::null(),
            prefill_attention: prefill_attention.abi_code(),
            vision_residency: vision.map_or(0, |v| v.residency().abi_code()),
            prefill_linear: prefill_linear.abi_code(),
            // GitHub #576: the fixed draft crosses as 0 with its settings
            // beside it, which the leaf reads under the sampled draft only.
            draft_rule: speculation.map_or(0, |s| s.draft_rule().abi_code()),
            drafter_temperature_factor: speculation.map_or(0.0, |s| s.drafter_sampling().temperature_factor()),
            drafter_top_p: speculation.map_or(1.0, |s| s.drafter_sampling().top_p()),
            shape_enter_accepted: speculation.map_or(0, |s| s.shape_rule().enter_accepted()),
            shape_stay_accepted: speculation.map_or(0, |s| s.shape_rule().stay_accepted()),
            shape_policy: speculation.map_or(0, |s| s.shape_policy().abi_code()),
            shape_estimate_rounds: speculation.map_or(0, |s| s.shape_estimate().rounds()),
            shape_period_ratios: speculation.map_or([0; 4], |s| s.shape_estimate().period_table(body).uniform()),
            // GitHub #714: set by the loads that name their pool's slots.
            retained_device_slots: 0,
            shape_mixed_period_ratios: speculation.map_or([0; 12], |s| s.shape_estimate().period_table(body).mixed()),
            // GitHub #812: the 27B's container states no drafter config: its own.
            dflash2: std::ptr::null(),
            // GitHub #814: its taps are its layers' outputs.
            dflash2_attention_inputs: std::ptr::null(),
            // GitHub #829: its drafter's head is its own.
            draft_vocab: std::ptr::null(),
            draft_vocab_count: 0,
            draft_vocab_context: 0,
            // GitHub #833: its MTP head's chain is Flash-Next's program's alone.
            mtp_chain_column_cost: 0.0,
            mtp_chain_step_cost: 0.0,
            mtp_chain_threshold: 0.0,
            mtp_chain_wide_cost: 0.0,
            mtp_chain_wide_row_cost: 0.0,
            mtp_chain_rows: 0,
            // GitHub #987: a verify call's one launch is Flash-Next's program's alone.
            verify_launch_from: 0,
            prefill_graph_node_bytes: 0,
            prefill_graph_margin_bytes: 0,
            // GitHub #880: FP8 prompt activations are Qwen4-35B-A3B's.
            prefill_dense_activations: 0,
            // GitHub #944: and so are the hyper-connection mixes'.
            prefill_hc_activations: 0,
            // GitHub #951: its prompt chunks run no graphs.
            prefill_graph_bytes: 0,
            // GitHub #949: nor pairs of prompt rows.
            prefill_attention_pairs: 0,
            // GitHub #846: no expert of its own.
            expert_format: 0,
            mtp_expert_format: 0,
            // GitHub #847: nor NVFP4 activation scales.
            nvfp4_activation_scales: std::ptr::null(),
            nvfp4_activation_scale_layers: 0,
            solo_narrow_tokens: 0,
        }
    })
}

/// GitHub #714: `options` for a pool of `retained_device_slots` device
/// retained slots. A load that crosses no options has no speculation, so no
/// mixed graph for the slots to plan.
fn with_retained_device_slots(
    options: Option<ffi::IgnisModelLoadOptions>,
    retained_device_slots: u32,
) -> Option<ffi::IgnisModelLoadOptions> {
    options.map(|options| ffi::IgnisModelLoadOptions { retained_device_slots, ..options })
}

/// Read the NVFP4 blockscale layout's trailing FP32 weight divisor
/// directly from the container (host-side, via the mapping -- the same
/// bytes the device upload copied, ADR 0002).
fn read_weight_divisor(reader: &Reader, name: &str, shape: &[u64]) -> Result<f32, String> {
    let geometry = ignis_artifact::block_scale_geometry(NumericFormat::Nvfp4, shape)
        .map_err(|e| e.to_string())?;
    let span = reader.payload(name).map_err(|e| e.to_string())?;
    let offset = geometry.weight_divisor_offset as usize;
    let bytes: [u8; 4] = span.data[offset..offset + 4]
        .try_into()
        .map_err(|_| format!("{name}: weight divisor span is truncated"))?;
    Ok(f32::from_le_bytes(bytes))
}

/// Read a `*_input_scale_divisor` object's FP32 scalar directly from the
/// container (a standalone rank-0 object, not a trailing region of its
/// paired weight -- [`read_weight_divisor`] reads that one).
///
/// Every NVFP4 projection's reference `Weight` carries a finite, positive
/// `input_scale_divisor` regardless of which compute policy consumes it
/// (`kernel/vendor/src/ops/linear/nvfp4/nvfp4_format.cpp`'s
/// `validate_nvfp4_weight` requires it unconditionally). The W4A4 path that
/// multiplies by it is live (P2-03, GitHub #85), so a wrong or missing
/// divisor now fails a test rather than degrading quietly (acceptance #85.4).
fn read_input_scale_divisor(reader: &Reader, name: &str) -> Result<f32, String> {
    let span = reader.payload(name).map_err(|e| e.to_string())?;
    let bytes: [u8; 4] = span
        .data
        .get(0..4)
        .ok_or_else(|| format!("{name}: input divisor span is truncated"))?
        .try_into()
        .map_err(|_| format!("{name}: input divisor span is truncated"))?;
    Ok(f32::from_le_bytes(bytes))
}

/// Where one bound tensor's bytes are, as a descriptor carries them.
struct TensorPlacement {
    /// How the tensor is held where it is placed: the stored format and
    /// layout, or a conversion's (GitHub #341).
    format: NumericFormat,
    layout: StorageLayout,
    shape: Vec<u64>,
    bytes: u64,
    qdata: *const c_void,
    qhigh: *const c_void,
    scales: *const c_void,
}

/// The placements of a materialized artifact: its device views.
fn device_placement(
    artifact: &MaterializedArtifact,
) -> impl Fn(ObjectHandle, &InventoryEntry) -> Result<TensorPlacement, String> + '_ {
    move |handle, _entry| {
        let view = artifact.device_view(handle).map_err(|e| e.to_string())?;
        Ok(TensorPlacement {
            format: view.format,
            layout: view.layout,
            shape: view.shape.clone(),
            bytes: view.bytes,
            qdata: view.base as *const c_void,
            qhigh: view
                .high_plane()
                .map_or(std::ptr::null(), |p| p as *const c_void),
            scales: view
                .scale_plane()
                .map_or(std::ptr::null(), |p| p as *const c_void),
        })
    }
}

/// The placements a materialization plan will make, before any device
/// memory exists (GitHub #210): each tensor's inventory shape and planned
/// bytes, with no data pointers -- enough for the leaf to size a load, which
/// is all `ignis_model_plan_reservations` reads. A host-mapped tensor (ADR
/// 0062) is placed as surely as a device one.
fn planned_placement(
    plan: &MaterializationPlan,
) -> impl Fn(ObjectHandle, &InventoryEntry) -> Result<TensorPlacement, String> + '_ {
    move |handle, entry| {
        let device = plan
            .device_objects
            .iter()
            .find(|placed| placed.handle == handle)
            .map(|placed| (placed.bytes, placed.encoding));
        let host_mapped = || {
            plan.host_mapped_objects
                .iter()
                .find(|placed| placed.handle == handle)
                .map(|placed| (placed.bytes, DeviceEncoding::Stored))
        };
        let (bytes, encoding) = device
            .or_else(host_mapped)
            .ok_or_else(|| format!("{}: not a tensor the materialization plan places", entry.name))?;
        let (format, layout) = encoding.held_as(entry.format, entry.layout);
        Ok(TensorPlacement {
            format,
            layout,
            shape: entry.shape.to_vec(),
            bytes,
            qdata: std::ptr::null(),
            qhigh: std::ptr::null(),
            scales: std::ptr::null(),
        })
    }
}

/// Build the bound-tensor descriptors for every tensor
/// [`ignis_artifact::bind_model_scope_27b_with`] placed on the device for
/// `scope`, in [`model_scope_27b_of`] order -- over `reader`'s own body, the
/// served NVFP4 one or the trellis one (GitHub #339) -- at the addresses
/// `placement` gives. A trellis record's `suh` and `svh` cross as its
/// `qhigh` and `scales`, which its view names.
///
/// Returns the descriptors alongside the [`CString`] names they point
/// into: the caller must keep both alive across the `ignis_model_load`
/// call (the leaf only reads `name` for the duration of that call).
fn build_bound_tensors(
    reader: &Reader,
    handles: &[ObjectHandle],
    scope: ModelScope,
    placement: impl Fn(ObjectHandle, &InventoryEntry) -> Result<TensorPlacement, String>,
) -> Result<(Vec<CString>, Vec<ffi::IgnisBoundTensor>), String> {
    let entries = model_scope_27b_of(reader, scope).map_err(|e| e.to_string())?;
    if entries.len() != handles.len() {
        return Err(format!(
            "model-scope handle count ({}) does not match the inventory ({}, scope: {scope:?})",
            handles.len(),
            entries.len()
        ));
    }

    let mut names = Vec::with_capacity(entries.len());
    let mut tensors = Vec::with_capacity(entries.len());
    for (i, (entry, &handle)) in entries.iter().zip(handles.iter()).enumerate() {
        if !crosses_the_abi(entry.name) {
            continue;
        }
        let view = placement(handle, entry)?;

        let (weight_scale_divisor, input_scale_divisor) = if entry.format == NumericFormat::Nvfp4
            && is_weight_only_nvfp4(entry.name)
        {
            (
                read_weight_divisor(reader, entry.name, entry.shape)?,
                WEIGHT_ONLY_NVFP4_INPUT_DIVISOR,
            )
        } else if entry.format == NumericFormat::Nvfp4 {
            // The paired `<name>/..._projection/input_scale_divisor` object
            // (present for every NVFP4 projection) is generated immediately
            // after its weight in `text_scope_27b`'s per-layer templates
            // (`crates/artifact/src/inventory.rs`); the `real_artifact`
            // cross-check pins that adjacency against the container.
            let divisor_name = entries
                .get(i + 1)
                .map(|next| next.name)
                .filter(|name| name.ends_with("/input_scale_divisor"))
                .ok_or_else(|| {
                    format!("{}: expected a paired input_scale_divisor object", entry.name)
                })?;
            (
                read_weight_divisor(reader, entry.name, entry.shape)?,
                read_input_scale_divisor(reader, divisor_name)?,
            )
        } else {
            (0.0, 0.0)
        };

        let (name, tensor) = placed_descriptor(entry.name, &view, weight_scale_divisor, input_scale_divisor)?;
        tensors.push(tensor);
        names.push(name);
    }
    Ok((names, tensors))
}

/// One bound-tensor descriptor: `name` at `view`, with its NVFP4 divisors
/// (0 for any other format). The returned name is what the descriptor
/// points into.
fn placed_descriptor(
    name: &str,
    view: &TensorPlacement,
    weight_scale_divisor: f32,
    input_scale_divisor: f32,
) -> Result<(CString, ffi::IgnisBoundTensor), String> {
    if view.shape.len() > 4 {
        return Err(format!("{name}: rank {} exceeds the ABI's rank-4 shape", view.shape.len()));
    }
    let mut shape = [1i32; 4];
    for (dst, &dim) in shape.iter_mut().zip(view.shape.iter()) {
        *dst = i32::try_from(dim).map_err(|_| format!("{name}: dimension {dim} overflows i32"))?;
    }
    // No distinct padded shape is tracked by `TensorView` today (every
    // text-scope tensor's stored shape is already the padded one, per
    // the container's own geometry); carry the same value until a
    // padded-vs-logical distinction is needed.
    let padded_shape = shape;

    let name = CString::new(name).map_err(|e| e.to_string())?;
    let tensor = ffi::IgnisBoundTensor {
        name: name.as_ptr(),
        qtype: qtype_code(view.format),
        layout: layout_code(view.layout),
        qdata: view.qdata,
        qhigh: view.qhigh,
        scales: view.scales,
        bytes: view.bytes,
        shape,
        padded_shape,
        ndim: view.shape.len() as u32,
        weight_scale_divisor,
        input_scale_divisor,
    };
    Ok((name, tensor))
}

/// Flash-Next's vision tower descriptors (GitHub #557, ADR 0087): every
/// object of its companion, `entries` in the order `handles` were bound in
/// ([`ignis_artifact::flash_next::vision::bind`], the
/// [`ignis_artifact::vision_scope`] at its merger's width), at the addresses
/// `placement` gives -- the 27B's tower schema, which the leaf binds with the
/// merger at the text model's hidden width.
fn vision_bound_tensors(
    entries: &[InventoryEntry],
    handles: &[ObjectHandle],
    placement: impl Fn(ObjectHandle, &InventoryEntry) -> Result<TensorPlacement, String>,
) -> Result<(Vec<CString>, Vec<ffi::IgnisBoundTensor>), String> {
    if entries.len() != handles.len() {
        return Err(format!("the vision tower bound {} objects of {}", handles.len(), entries.len()));
    }
    let mut names = Vec::with_capacity(entries.len());
    let mut tensors = Vec::with_capacity(entries.len());
    for (entry, &handle) in entries.iter().zip(handles) {
        let (name, tensor) = placed_descriptor(entry.name, &placement(handle, entry)?, 0.0, 0.0)?;
        tensors.push(tensor);
        names.push(name);
    }
    Ok((names, tensors))
}

/// Load the Qwen 3.8-27B text model from a device-materialized artifact
/// (P1-17): build the bound-tensor + topology descriptors and call
/// `ignis_model_load`. `handles` must be the handles [`ignis_artifact::bind_text_scope_27b`]
/// returned for the same `reader` that produced `artifact`.
///
/// `prefill_chunk_tokens` is the widest prefill chunk this model handle will
/// ever be asked to run (P2-01, GitHub #83): the load reserves the program
/// scratch once for a chunk of that width. Must be a nonzero multiple of
/// 128. `max_context_tokens` must match (or bound) the largest
/// `max_context_tokens` the caller's [`crate::seq::SeqPool`] will be built
/// with — it sizes the GQA attention workspace for the worst-case visible-key
/// count.
///
/// `kv_format` must be the format of every [`crate::seq::SeqPool`] used with
/// the returned handle (P4-05, GitHub #123). It is a load argument, not
/// something the leaf reads off the pool, because the attention workspace is
/// part of the scratch reservation and its size depends on the format: the
/// hq-e8-2b prompt attention decodes the visible history into a fixed band
/// (GitHub #335; the vendored route's rotated-frame BF16 planes before it)
/// that BF16's own prompt route has no counterpart for. A pool built in the other format is refused by the
/// layer entry points rather than run against an arena sized for this one —
/// the format is fixed for the life of a load (ADR 0022).
pub fn load_qwen38_27b(
    reader: &Reader,
    artifact: &MaterializedArtifact,
    handles: &[ObjectHandle],
    prefill_chunk_tokens: u32,
    max_context_tokens: u32,
    kv_format: KvFormat,
) -> Result<Model, String> {
    load_qwen38_27b_with_speculation(
        reader,
        artifact,
        handles,
        prefill_chunk_tokens,
        max_context_tokens,
        kv_format,
        None,
    )
}

/// [`load_qwen38_27b`] with speculation chosen at load (P5-02, GitHub #150).
///
/// With `Some`, `handles` must be the handles
/// [`ignis_artifact::bind_model_scope_27b`] returned for [`draft_module`] of
/// the same option; the leaf binds the drafter's weights from them and sizes
/// the prefill scratch for its context append. The drafter's per-sequence
/// window lives in the pool, which must be built with
/// [`crate::seq::SeqPool::create_with_speculation`] for the same backend
/// (P5-03, GitHub #152); both are reported by [`crate::step::program_stats`].
/// With `None` the options pointer crosses as
/// NULL (ADR 0016: production defaults) and the load is exactly today's.
pub fn load_qwen38_27b_with_speculation(
    reader: &Reader,
    artifact: &MaterializedArtifact,
    handles: &[ObjectHandle],
    prefill_chunk_tokens: u32,
    max_context_tokens: u32,
    kv_format: KvFormat,
    speculation: Option<Speculation>,
) -> Result<Model, String> {
    load_qwen38_27b_with_options(
        reader,
        artifact,
        handles,
        prefill_chunk_tokens,
        max_context_tokens,
        kv_format,
        speculation,
        None,
        RopeScaling::NONE,
    )
}

/// [`load_qwen38_27b_with_speculation`] with vision chosen at load too
/// (GitHub #177). With `Some`, `handles` must be the handles
/// [`ignis_artifact::bind_model_scope_27b_with`] returned for [`model_scope`]
/// of the same options: the leaf binds every `vision/*` weight from them,
/// sizes its prefill scratch to fit the encoder workspace too (GitHub #212)
/// and reserves the output transient for the envelope, reported as
/// [`IgnisModelStats::vision_reserved_bytes`]. With neither
/// option the options pointer crosses as NULL and the load is exactly today's.
#[allow(clippy::too_many_arguments)]
pub fn load_qwen38_27b_with_options(
    reader: &Reader,
    artifact: &MaterializedArtifact,
    handles: &[ObjectHandle],
    prefill_chunk_tokens: u32,
    max_context_tokens: u32,
    kv_format: KvFormat,
    speculation: Option<Speculation>,
    vision: Option<Vision>,
    rope_scaling: RopeScaling,
) -> Result<Model, String> {
    load_qwen38_27b_with_prefill_attention(
        reader,
        artifact,
        handles,
        prefill_chunk_tokens,
        max_context_tokens,
        kv_format,
        speculation,
        vision,
        rope_scaling,
        PrefillAttention::default(),
    )
}

/// [`load_qwen38_27b_with_options`] with the prompt attention's precision
/// chosen at load too (GitHub #335, `--model-prefill-attention`): 8-bit by
/// default, or the FP16-accumulate fallback. Fixed for the life of the load.
#[allow(clippy::too_many_arguments)]
pub fn load_qwen38_27b_with_prefill_attention(
    reader: &Reader,
    artifact: &MaterializedArtifact,
    handles: &[ObjectHandle],
    prefill_chunk_tokens: u32,
    max_context_tokens: u32,
    kv_format: KvFormat,
    speculation: Option<Speculation>,
    vision: Option<Vision>,
    rope_scaling: RopeScaling,
    prefill_attention: PrefillAttention,
) -> Result<Model, String> {
    load_qwen38_27b_with_decode_lanes(
        reader,
        artifact,
        handles,
        prefill_chunk_tokens,
        max_context_tokens,
        kv_format,
        speculation,
        vision,
        rope_scaling,
        prefill_attention,
        PrefillLinear::default(),
        crate::N_DECODE_LANES as u32,
    )
}

/// [`load_qwen38_27b_with_prefill_attention`] with the decode lanes chosen
/// at load too (GitHub #336, `--spec-decode-lanes`): `1..=`[`crate::N_DECODE_LANES`],
/// the widest round the load serves. Every reservation that scales with the
/// round -- sampling, the decode and verify rounds' buffers, the drafter's --
/// is sized for them, and the round graphs are captured for widths
/// 1..=`decode_lanes` only; a round wider than them is refused. The leaf
/// refuses a value past the maximum by name. The sequence pool's lanes are
/// the caller's ([`crate::seq::SeqPoolBudget::slot_count`]).
#[allow(clippy::too_many_arguments)]
pub fn load_qwen38_27b_with_decode_lanes(
    reader: &Reader,
    artifact: &MaterializedArtifact,
    handles: &[ObjectHandle],
    prefill_chunk_tokens: u32,
    max_context_tokens: u32,
    kv_format: KvFormat,
    speculation: Option<Speculation>,
    vision: Option<Vision>,
    rope_scaling: RopeScaling,
    prefill_attention: PrefillAttention,
    prefill_linear: PrefillLinear,
    decode_lanes: u32,
) -> Result<Model, String> {
    load_qwen38_27b_with_pool_slots(
        reader,
        artifact,
        handles,
        prefill_chunk_tokens,
        max_context_tokens,
        kv_format,
        speculation,
        vision,
        rope_scaling,
        prefill_attention,
        prefill_linear,
        decode_lanes,
        0,
    )
}

/// [`load_qwen38_27b_with_decode_lanes`] for a sequence pool of
/// `retained_device_slots` device retained slots beside its lanes
/// ([`crate::seq::SeqPoolBudget::retained_slot_count`]), whose GDN slots a
/// mixed round's fold takes (GitHub #714): the mixed graphs the load plans
/// are those such a pool holds ([`crate::lane_lines::mixed_graphs`]).
#[allow(clippy::too_many_arguments)]
pub fn load_qwen38_27b_with_pool_slots(
    reader: &Reader,
    artifact: &MaterializedArtifact,
    handles: &[ObjectHandle],
    prefill_chunk_tokens: u32,
    max_context_tokens: u32,
    kv_format: KvFormat,
    speculation: Option<Speculation>,
    vision: Option<Vision>,
    rope_scaling: RopeScaling,
    prefill_attention: PrefillAttention,
    prefill_linear: PrefillLinear,
    decode_lanes: u32,
    retained_device_slots: u32,
) -> Result<Model, String> {
    let span = ignis_artifact::load_span();
    validate_prefill_config(prefill_chunk_tokens, max_context_tokens)?;
    let (_names, tensors) = build_bound_tensors(
        reader,
        handles,
        // The tensors' names; how each is held is its placement's.
        model_scope(speculation, vision, ExceptionWeights::default()),
        device_placement(artifact),
    )?;
    let topology = ModelConfig::qwen38_27b().topology_abi();
    let options = with_retained_device_slots(
        load_options(speculation, vision, rope_scaling, text_readout_keys(reader), prefill_attention, prefill_linear, decode_lanes, ignis_artifact::body_27b(reader)),
        retained_device_slots,
    );

    let mut handle: *mut ffi::IgnisModel = std::ptr::null_mut();
    let rc = unsafe {
        ffi::ignis_model_load(
            tensors.as_ptr(),
            tensors.len() as u64,
            topology.raw(),
            prefill_chunk_tokens,
            max_context_tokens,
            kv_format.abi_code(),
            options
                .as_ref()
                .map_or(std::ptr::null(), |o| o as *const ffi::IgnisModelLoadOptions),
            &mut handle,
        )
    };
    if rc != 0 || handle.is_null() {
        let message = unsafe { CStr::from_ptr(ffi::ignis_model_last_error()) };
        return Err(message.to_string_lossy().into_owned());
    }
    // #710: the load's line under the GPU profile, with the configuration
    // the leaf was handed.
    if let Some(span) = span {
        let mut fields = vec![
            ("model", "qwen3.8-27b".to_owned()),
            ("body", format!("{:?}", ignis_artifact::body_27b(reader)).to_lowercase()),
            ("artifact", reader.file_name()),
        ];
        fields.extend(load_timing_shape(prefill_chunk_tokens, max_context_tokens, kv_format, decode_lanes, vision, rope_scaling, artifact.stats()));
        fields.extend([
            ("spec", speculation.map_or("none", |s| s.backend().as_str()).to_owned()),
            ("draft_tokens", speculation.map_or(0, |s| s.draft_tokens()).to_string()),
            ("draft_rule", speculation.map_or("none", |s| s.draft_rule().as_str()).to_owned()),
            ("shape_policy", speculation.map_or("none", |s| s.shape_policy().as_str()).to_owned()),
            ("prefill_attention", prefill_attention.as_str().to_owned()),
            ("prefill_linear", prefill_linear.as_str().to_owned()),
            ("retained_slots", retained_device_slots.to_string()),
        ]);
        span.finish(&fields);
    }
    Ok(Model { handle, vocab: ModelConfig::qwen38_27b().vocab as usize, ngram_token_bytes: 0 })
}

/// #710: the settings every model load's line names under the GPU profile
/// ([`ignis_artifact::LoadSpan`]): its shape, its vision and its rotary
/// table, and the bytes its weights' placement converted to FP8, which is
/// where a load's exception setting shows.
fn load_timing_shape(
    prefill_chunk_tokens: u32,
    max_context_tokens: u32,
    kv_format: KvFormat,
    decode_lanes: u32,
    vision: Option<Vision>,
    rope_scaling: RopeScaling,
    placed: &ignis_artifact::MaterializationStats,
) -> Vec<(&'static str, String)> {
    vec![
        ("kv", kv_format.as_str().to_owned()),
        ("chunk", prefill_chunk_tokens.to_string()),
        ("context", max_context_tokens.to_string()),
        ("lanes", decode_lanes.to_string()),
        ("vision_tokens", vision.map_or(0, |v| v.max_tokens()).to_string()),
        ("vision_residency", vision.map_or(0, |v| v.residency().abi_code()).to_string()),
        ("rope_factor", rope_scaling.factor().to_string()),
        ("device_bytes", placed.device_capacity_bytes.to_string()),
        ("fp8_bytes", placed.fp8_device_bytes.to_string()),
    ]
}

/// What [`load_qwen38_27b_with_decode_lanes`] would reserve beside the
/// weights for the same options, asked before the weights are on the device
/// (GitHub #210): `plan` and `handles` are what
/// [`ignis_artifact::bind_model_scope_27b_with`] returned, not yet
/// materialized. The leaf binds the descriptors and sizes every reservation
/// exactly as the load would, and allocates nothing -- so a caller can ask
/// it again at other `decode_lanes` before it loads anything (GitHub #336).
#[allow(clippy::too_many_arguments)]
pub fn plan_qwen38_27b_reservations(
    reader: &Reader,
    plan: &MaterializationPlan,
    handles: &[ObjectHandle],
    prefill_chunk_tokens: u32,
    max_context_tokens: u32,
    kv_format: KvFormat,
    speculation: Option<Speculation>,
    vision: Option<Vision>,
    rope_scaling: RopeScaling,
    prefill_attention: PrefillAttention,
    prefill_linear: PrefillLinear,
    decode_lanes: u32,
) -> Result<IgnisModelReservations, String> {
    plan_qwen38_27b_reservations_with_pool_slots(
        reader,
        plan,
        handles,
        prefill_chunk_tokens,
        max_context_tokens,
        kv_format,
        speculation,
        vision,
        rope_scaling,
        prefill_attention,
        prefill_linear,
        decode_lanes,
        0,
    )
}

/// [`plan_qwen38_27b_reservations`] for a sequence pool of
/// `retained_device_slots` device retained slots, as
/// [`load_qwen38_27b_with_pool_slots`] loads (GitHub #714).
#[allow(clippy::too_many_arguments)]
pub fn plan_qwen38_27b_reservations_with_pool_slots(
    reader: &Reader,
    plan: &MaterializationPlan,
    handles: &[ObjectHandle],
    prefill_chunk_tokens: u32,
    max_context_tokens: u32,
    kv_format: KvFormat,
    speculation: Option<Speculation>,
    vision: Option<Vision>,
    rope_scaling: RopeScaling,
    prefill_attention: PrefillAttention,
    prefill_linear: PrefillLinear,
    decode_lanes: u32,
    retained_device_slots: u32,
) -> Result<IgnisModelReservations, String> {
    validate_prefill_config(prefill_chunk_tokens, max_context_tokens)?;
    let (_names, tensors) = build_bound_tensors(
        reader,
        handles,
        // The tensors' names; how each is held is its placement's.
        model_scope(speculation, vision, ExceptionWeights::default()),
        planned_placement(plan),
    )?;
    let topology = ModelConfig::qwen38_27b().topology_abi();
    let options = with_retained_device_slots(
        load_options(speculation, vision, rope_scaling, text_readout_keys(reader), prefill_attention, prefill_linear, decode_lanes, ignis_artifact::body_27b(reader)),
        retained_device_slots,
    );

    let mut reservations = IgnisModelReservations::default();
    let rc = unsafe {
        ffi::ignis_model_plan_reservations(
            tensors.as_ptr(),
            tensors.len() as u64,
            topology.raw(),
            prefill_chunk_tokens,
            max_context_tokens,
            kv_format.abi_code(),
            options
                .as_ref()
                .map_or(std::ptr::null(), |o| o as *const ffi::IgnisModelLoadOptions),
            &mut reservations,
        )
    };
    if rc != 0 {
        let message = unsafe { CStr::from_ptr(ffi::ignis_model_last_error()) };
        return Err(message.to_string_lossy().into_owned());
    }
    Ok(reservations)
}

// ---------------------------------------------------------------------------
// Flash-Next (spec flash-next/04, GitHub #302, ADR 0043)
// ---------------------------------------------------------------------------

/// The bound-tensor descriptors of a Flash-Next artifact's device tensors
/// (every non-expert tensor of `ignis_artifact::flash_next`'s inventory whose
/// role is the device), at the addresses `placement` gives, with the names
/// the leaf's binder (`kernel/src/flash_next/bind.cu`) reads. The experts are
/// residency's and the n-gram objects the host's: none of them crosses.
/// GitHub #881: with `six_bit`, the FP8 matrices the six-bit form takes
/// ([`crate::dense_six_bit::holds`]) cross as its qtype, the load having
/// rewritten them ([`crate::flash_next::DeviceWeights::rewrite_six_bit`]).
fn build_flash_next_bound_tensors(
    fn_plan: &FlashNextPlan,
    geometry: &FlashNextGeometry,
    six_bit: bool,
    placement: impl Fn(ObjectHandle) -> Result<(u64, *const c_void), String>,
) -> Result<(Vec<CString>, Vec<ffi::IgnisBoundTensor>), String> {
    let mut entries = flash_next::global_entries(geometry);
    for layer in 0..geometry.layers {
        entries.extend(flash_next::layer_entries(geometry, layer));
    }
    let (names, mut tensors) = bound_tensors(&entries, &fn_plan.handles, placement)?;
    if six_bit {
        for (name, tensor) in names.iter().zip(tensors.iter_mut()) {
            let fp8 = tensor.qtype == qtype_code(NumericFormat::Fp8E4M3FnRowBf16S);
            if fp8 && name.to_str().is_ok_and(crate::dense_six_bit::holds) {
                tensor.qtype = crate::dense_six_bit::QTYPE_F6B16_ROW_BF16S;
            }
        }
    }
    Ok((names, tensors))
}

/// The descriptors of `entries`' device tensors, each placed through `placement`.
fn bound_tensors(
    entries: &[flash_next::Entry],
    handles: &std::collections::BTreeMap<String, ObjectHandle>,
    placement: impl Fn(ObjectHandle) -> Result<(u64, *const c_void), String>,
) -> Result<(Vec<CString>, Vec<ffi::IgnisBoundTensor>), String> {
    let mut names = Vec::with_capacity(entries.len());
    let mut tensors = Vec::with_capacity(entries.len());
    for entry in entries.iter().filter(|entry| entry.role == flash_next::Role::Device) {
        let handle = *handles.get(&entry.name).ok_or_else(|| format!("{}: not bound by the Flash-Next plan", entry.name))?;
        let flash_next::ShapeRule::Exact(dims) = &entry.shape else {
            return Err(format!("{}: a device tensor has an exact shape", entry.name));
        };
        if dims.len() > 4 {
            return Err(format!("{}: rank {} exceeds the ABI's rank-4 shape", entry.name, dims.len()));
        }
        let mut shape = [1i32; 4];
        for (dst, &dim) in shape.iter_mut().zip(dims.iter()) {
            *dst = i32::try_from(dim).map_err(|_| format!("{}: dimension {dim} overflows i32", entry.name))?;
        }
        let (bytes, qdata) = placement(handle)?;
        let name = CString::new(entry.name.as_str()).map_err(|e| e.to_string())?;
        tensors.push(ffi::IgnisBoundTensor {
            name: name.as_ptr(),
            qtype: qtype_code(entry.format),
            layout: layout_code(entry.layout),
            qdata,
            qhigh: std::ptr::null(),
            scales: std::ptr::null(),
            bytes,
            shape,
            padded_shape: shape,
            ndim: dims.len() as u32,
            weight_scale_divisor: 0.0,
            input_scale_divisor: 0.0,
        });
        names.push(name);
    }
    Ok((names, tensors))
}

/// Flash-Next's vision tower descriptors at the addresses its materialized
/// companion `artifact` gives (GitHub #557): what a load with vision hands
/// the leaf beside the trunk's.
pub(crate) fn vision_tower_tensors(
    plan: &crate::flash_next_vision::TowerPlan,
    artifact: &MaterializedArtifact,
) -> Result<(Vec<CString>, Vec<ffi::IgnisBoundTensor>), String> {
    vision_bound_tensors(&plan.entries, &plan.plan.handles, device_placement(artifact))
}

/// The MTP head's 29 non-expert descriptors (flash-next-layout.md §13.3), each placed
/// through `placement`: what an MTP load hands the leaf beside the trunk's.
pub fn mtp_bound_tensors(
    plan: &ignis_artifact::flash_next::mtp::MtpPlan,
    geometry: &FlashNextGeometry,
    placement: impl Fn(ObjectHandle) -> Result<(u64, *const c_void), String>,
) -> Result<(Vec<CString>, Vec<ffi::IgnisBoundTensor>), String> {
    bound_tensors(&flash_next::mtp_entries(geometry), &plan.handles, placement)
}

/// GitHub #814: a DFlash2 drafter's descriptors -- the 27B drafter's
/// objects at its file's sizes (`entries`, [`ignis_artifact::flash_next::dflash2::Dflash2Geometry::entries`],
/// the config resource skipped), weight-only NVFP4 as the 27B's drafter's
/// -- each placed through `placement`, a plan's or a materialized one's.
pub(crate) fn dflash2_bound_tensors(
    reader: &Reader,
    entries: &[ignis_artifact::nvfp4_27b::Entry],
    handles: &std::collections::BTreeMap<String, ObjectHandle>,
    placement: impl Fn(ObjectHandle) -> Result<(u64, *const c_void, *const c_void), String>,
) -> Result<(Vec<CString>, Vec<ffi::IgnisBoundTensor>), String> {
    let mut names = Vec::with_capacity(entries.len());
    let mut tensors = Vec::with_capacity(entries.len());
    for entry in entries {
        let ignis_artifact::nvfp4_27b::Entry::Tensor { name, format, layout, shape } = entry else {
            continue;
        };
        let handle = *handles.get(name).ok_or_else(|| format!("{name}: not bound by the DFlash2 drafter's plan"))?;
        let (bytes, qdata, scales) = placement(handle)?;
        let view = TensorPlacement {
            format: *format,
            layout: *layout,
            shape: shape.clone(),
            bytes,
            qdata,
            qhigh: std::ptr::null(),
            scales,
        };
        let (weight_scale_divisor, input_scale_divisor) = if *format == NumericFormat::Nvfp4 {
            (read_weight_divisor(reader, name, shape)?, WEIGHT_ONLY_NVFP4_INPUT_DIVISOR)
        } else {
            (0.0, 0.0)
        };
        let (name, tensor) = placed_descriptor(name, &view, weight_scale_divisor, input_scale_divisor)?;
        tensors.push(tensor);
        names.push(name);
    }
    Ok((names, tensors))
}

/// What a Flash-Next plan and its load are both asked under: one value of
/// each, so the two cannot disagree (ADR 0059). Built from the engine's
/// options ([`crate::flash_next::EngineOptions::load_shape`]).
#[derive(Debug, Clone, Copy)]
pub struct FlashNextLoadShape {
    pub prefill_chunk_tokens: u32,
    pub max_context_tokens: u32,
    pub kv_format: KvFormat,
    pub decode_lanes: u32,
    /// Speculative decoding (spec flash-next/07); `None`: today's rounds only.
    pub speculation: Option<FlashNextSpeculation>,
    /// The text rotary table (ADR 0059).
    pub rope_scaling: RopeScaling,
    /// Vision (GitHub #557, ADR 0087): the media embedding pool the forward
    /// reads image rows from, sized and placed as the 27B's; `None`: a text
    /// load, exactly as before.
    pub vision: Option<Vision>,
    /// GitHub #881: Qwen4-35B-A3B's dense matrices in their six-bit form,
    /// which the load rewrote in place
    /// ([`crate::flash_next::DeviceWeights::rewrite_six_bit`]); ignored on
    /// another model.
    pub dense_six_bit: bool,
    /// GitHub #880: the activations a prompt chunk's dense FP8 matrices take
    /// (Qwen4-35B-A3B's program alone; FP8 widens the prefill scratch).
    pub prefill_dense_activations: PrefillDenseActivations,
    /// GitHub #944: the activations its hyper-connection mixes take
    /// (Qwen4-35B-A3B's program alone; INT8 plans their copies).
    pub prefill_hc_activations: PrefillHcActivations,
    /// GitHub #949: whether its listed prompt calls attend their rows in
    /// pairs (Qwen4-35B-A3B's program alone; no byte of the plan).
    pub prefill_attention_pairs: PrefillAttentionPairs,
    /// GitHub #951: what its prompt chunk graphs are planned to take, the
    /// line the leaf holds their execs to (`vram.prefill_graph_slots`,
    /// `vram.prefill_graph_exec_bytes`).
    pub prefill_graphs: crate::vram::PrefillGraphBudget,
    /// GitHub #934 (ADR 0113): the solo read's loan -- the prefill chunk,
    /// below `prefill_chunk_tokens` (then the solo width), that the
    /// program's buffers are carved at in the residency's solo block; 0, the
    /// buffers the program's own at `prefill_chunk_tokens`. The plan's lines
    /// are those at `prefill_chunk_tokens` whatever it names.
    pub solo_narrow_tokens: u32,
}

/// GitHub #951: the VRAM plan's line for a Flash-Next program's prompt chunk
/// graphs at `budget` ([`crate::vram::PrefillGraphBudget::bytes`]), which the
/// leaf holds its execs to.
fn prefill_graph_line(budget: crate::vram::PrefillGraphBudget) -> Result<u32, String> {
    let line = budget.bytes();
    u32::try_from(line).map_err(|_| format!("the prompt chunk graphs' line of {line} bytes does not fit the leaf's uint32"))
}

/// GitHub #1024: what the execs take of that line at `budget`, a node of them
/// ([`crate::vram::PrefillGraphBudget::node_bytes`]) and past their nodes
/// ([`crate::vram::PrefillGraphBudget::margin_bytes`]).
fn prefill_graph_exec(budget: crate::vram::PrefillGraphBudget) -> Result<(u32, u32), String> {
    let field = |what: &str, bytes: u64| {
        u32::try_from(bytes).map_err(|_| format!("a prompt chunk graph's {what} of {bytes} bytes does not fit the leaf's uint32"))
    };
    Ok((field("node", budget.node_bytes)?, field("margin", budget.margin_bytes)?))
}

/// A Flash-Next load's options: its decode lanes, its borrowed residency
/// (null when only planning), its speculation (spec flash-next/07), its
/// rotary table (ADR 0059) and its vision (GitHub #557: the envelope, the
/// pool, the item bound and the residency, crossed as the 27B's
/// `load_options` crosses them); nothing else of the 27B's.
fn flash_next_options(
    decode_lanes: u32,
    residency: *mut c_void,
    speculation: Option<FlashNextSpeculation>,
    rope_scaling: RopeScaling,
    vision: Option<Vision>,
    dflash2: Option<&crate::flash_next_dflash2::Dflash2Load>,
) -> ffi::IgnisModelLoadOptions {
    ffi::IgnisModelLoadOptions {
        size: std::mem::size_of::<ffi::IgnisModelLoadOptions>() as u32,
        speculative_backend: speculation.map_or(0, |s| s.backend().abi_code()),
        draft_tokens: speculation.map_or(0, |s| s.draft_tokens()),
        vision_max_tokens: vision.map_or(0, |v| v.max_tokens()),
        vision_embedding_pool_bytes: vision.map_or(0, |v| v.requested_pool_bytes()),
        // As the 27B's `load_options` crosses them: `none` is the factor 0
        // the leaf reads as its linear table.
        rope_scaling_factor: rope_scaling.factor(),
        rope_scaling_temperature: rope_scaling.temperature(),
        rope_scaling_beta_fast: rope_scaling.beta_fast(),
        rope_scaling_beta_slow: rope_scaling.beta_slow(),
        vision_item_max_tokens: vision.map_or(0, |v| v.item_max_tokens()),
        attention_text_max_keys: 0,
        decode_lanes,
        residency,
        draft_row_budget: speculation.map_or(0, |s| s.row_budget()),
        mtp_expert_slots: std::ptr::null(),
        prefill_attention: PrefillAttention::default().abi_code(),
        vision_residency: vision.map_or(0, |v| v.residency().abi_code()),
        prefill_linear: PrefillLinear::default().abi_code(),
        // GitHub #976: the sampled draft on the MTP head's draft vocabulary (ADR 0090).
        draft_rule: speculation.and_then(|s| s.sampled_draft()).map_or(0, |_| crate::speculation::DraftRule::Sampled.abi_code()),
        drafter_temperature_factor: speculation.and_then(|s| s.sampled_draft()).map_or(0.0, |d| d.temperature_factor()),
        drafter_top_p: speculation.and_then(|s| s.sampled_draft()).map_or(1.0, |d| d.top_p()),
        // GitHub #689, #690: no round shapes of its own.
        shape_enter_accepted: 0,
        shape_stay_accepted: 0,
        shape_policy: 0,
        shape_estimate_rounds: 0,
        shape_period_ratios: [0; 4],
        retained_device_slots: 0,
        shape_mixed_period_ratios: [0; 12],
        // GitHub #814: a DFlash2 load's drafter: its file's geometry and the
        // layers its model names for its taps.
        dflash2: dflash2.map_or(std::ptr::null(), |d| d.geometry() as *const _),
        dflash2_attention_inputs: dflash2.map_or(std::ptr::null(), |d| d.attention_inputs().as_ptr()),
        // GitHub #829: the drafter's head on the model's draft vocabulary.
        draft_vocab: speculation.and_then(|s| s.draft_vocab()).map_or(std::ptr::null(), |v| v.ids().as_ptr()),
        draft_vocab_count: speculation.and_then(|s| s.draft_vocab()).map_or(0, |v| v.len() as u32),
        draft_vocab_context: speculation.is_some_and(|s| s.draft_vocab().is_some() && s.draft_context()) as u32,
        // GitHub #833: where the MTP head's chain stops, on its draft vocabulary.
        mtp_chain_column_cost: speculation.map_or(0.0, |s| s.mtp_chain().column_cost),
        mtp_chain_step_cost: speculation.map_or(0.0, |s| s.mtp_chain().step_cost),
        mtp_chain_threshold: speculation.map_or(0.0, |s| s.mtp_chain().threshold),
        // GitHub #986: and how it prices a round past 8 rows, within its rows.
        mtp_chain_wide_cost: speculation.map_or(0.0, |s| s.mtp_chain().wide_cost),
        mtp_chain_wide_row_cost: speculation.map_or(0.0, |s| s.mtp_chain().wide_row_cost),
        mtp_chain_rows: speculation.map_or(0, |s| s.mtp_chain().rows),
        // GitHub #987: the rows its verify rounds take one launch from.
        verify_launch_from: speculation.map_or(0, |s| s.launch_from()),
        // GitHub #1024: set from the shape's budget.
        prefill_graph_node_bytes: 0,
        prefill_graph_margin_bytes: 0,
        // GitHub #880, #944: set from the shape (`with_prompt_activations`).
        prefill_dense_activations: 0,
        // GitHub #846: set from the records (`with_expert_formats`).
        expert_format: 0,
        mtp_expert_format: 0,
        // GitHub #847: set from the bind's (`with_activation_scales`).
        nvfp4_activation_scales: std::ptr::null(),
        nvfp4_activation_scale_layers: 0,
        // GitHub #934: set from the shape (`with_solo_narrow_tokens`).
        solo_narrow_tokens: 0,
        prefill_hc_activations: 0,
        // GitHub #951: set from the shape's budget (`prefill_graph_line`).
        prefill_graph_bytes: 0,
        // GitHub #949: set from the shape.
        prefill_attention_pairs: 0,
    }
}

/// #710: the configuration a Flash-Next program's load line names under the
/// GPU profile ([`ignis_artifact::LoadSpan`]): the model, its shape, its
/// speculation and companions, its experts' residency and its pool, as the
/// options asked for them, `placed` its trunk's weights' placement.
pub fn flash_next_load_fields(
    model_id: &str,
    options: &crate::flash_next::EngineOptions,
    placed: &ignis_artifact::MaterializationStats,
    mtp: bool,
    dflash2: bool,
) -> Vec<(&'static str, String)> {
    let shape = options.load_shape();
    let mut fields = vec![("model", model_id.to_owned())];
    fields.extend(load_timing_shape(
        shape.prefill_chunk_tokens,
        shape.max_context_tokens,
        shape.kv_format,
        shape.decode_lanes,
        shape.vision,
        shape.rope_scaling,
        placed,
    ));
    fields.extend([
        ("spec", shape.speculation.map_or("none", |s| s.backend().as_str()).to_owned()),
        ("draft_tokens", shape.speculation.map_or(0, |s| s.draft_tokens()).to_string()),
        ("draft_vocab", shape.speculation.and_then(|s| s.draft_vocab()).map_or(0, |v| v.len()).to_string()),
        ("mtp", mtp.to_string()),
        ("dflash2", dflash2.to_string()),
        ("six_bit", shape.dense_six_bit.to_string()),
        ("prefill_dense", shape.prefill_dense_activations.as_str().to_owned()),
        ("prefill_hc", shape.prefill_hc_activations.as_str().to_owned()),
        ("experts_per_token", options.experts_per_token.to_string()),
        ("expert_cache_bytes", options.expert_cache_bytes.to_string()),
        // GitHub #857: the field that split the expert cache, so a load
        // splitting it by its pinned hot set names it as it did.
        (options.expert_split.field_name(), options.expert_split.bytes().to_string()),
        ("rebalance", format!("{:?}", options.rebalance).replace(' ', "")),
        ("lend", format!("{:?}", options.lend).replace(' ', "")),
        ("kv_pool_pages", options.kv_pool_pages.unwrap_or(0).to_string()),
        ("kv_ram_arena_bytes", options.kv_ram_arena_bytes.to_string()),
        ("retained_device_slots", options.retained_device_slots.to_string()),
        ("retained_host_slots", options.retained_host_slots.to_string()),
        ("ngram_hot_bytes", options.ngram.hot_bytes.to_string()),
        ("graphs", options.capture_graphs.to_string()),
    ]);
    fields
}

/// GitHub #846: `options` with the kernel entries of each slot table, chosen
/// by its records' expert format ([`ExpertKernels::of_table`]): the routed
/// experts' `fn_plan` indexes, and the MTP head's `mtp` placed. A table of
/// two formats is refused here, by name, before any launch; one whose format
/// the leaf serves on no table of this model, by the leaf at bind. GitHub
/// #847: and the activation scales of `fn_plan`'s NVFP4 experts, through
/// `scales`, the call's own copy of [`FlashNextPlan::activation_scales`] or
/// that field itself ([`with_activation_scales`]): the one place the options
/// get them.
fn with_expert_formats(
    options: ffi::IgnisModelLoadOptions, fn_plan: &FlashNextPlan, mtp: Option<&ignis_artifact::flash_next::mtp::MtpPlan>,
    scales: &[[f32; 2]],
) -> Result<ffi::IgnisModelLoadOptions, String> {
    let routed = fn_plan.experts.class_counts().into_keys().map(|(_, format)| format);
    let expert_format = ExpertKernels::of_table("the routed experts", routed)?.abi_code();
    let mtp_expert_format = match mtp {
        Some(head) => ExpertKernels::of_table("the MTP head's experts", head.experts.iter().map(|e| e.format))?.abi_code(),
        None => 0,
    };
    Ok(with_activation_scales(ffi::IgnisModelLoadOptions { expert_format, mtp_expert_format, ..options }, scales))
}

/// GitHub #847: `options` naming `scales`, an NVFP4 file's static activation
/// scales per layer as its bind read them ([`FlashNextPlan::activation_scales`]),
/// or none where it has none (a trellis file). The options point into
/// `scales`, which must outlive every call they are passed to.
fn with_activation_scales(options: ffi::IgnisModelLoadOptions, scales: &[[f32; 2]]) -> ffi::IgnisModelLoadOptions {
    ffi::IgnisModelLoadOptions {
        nvfp4_activation_scales: if scales.is_empty() { std::ptr::null() } else { scales.as_ptr().cast() },
        nvfp4_activation_scale_layers: scales.len() as u32,
        ..options
    }
}

/// GitHub #880, #944: [`flash_next_options`] under the shape's prompt
/// activations, the dense products' and the hyper-connection mixes', the
/// values the plan and the load both cross.
fn with_prompt_activations(
    options: ffi::IgnisModelLoadOptions,
    dense: PrefillDenseActivations,
    hc: PrefillHcActivations,
) -> ffi::IgnisModelLoadOptions {
    ffi::IgnisModelLoadOptions {
        prefill_dense_activations: dense.abi_code(),
        prefill_hc_activations: hc.abi_code(),
        ..options
    }
}

/// Load a Flash-Next artifact whose non-expert tensors `artifact` holds on
/// the device (`fn_plan` and `geometry` as
/// [`ignis_artifact::flash_next::bind`] took them), under `shape` (its
/// decode lanes, its speculation and its rotary table among them), with the
/// expert residency it borrows, and with vision (GitHub #557) its
/// companion's `tower`; with DFlash2 (GitHub #814) its drafter `dflash2`,
/// placed. The returned model must be dropped before `residency`, `tower`,
/// `dflash2` and `artifact` (GitHub #302).
#[allow(clippy::too_many_arguments)]
pub fn load_flash_next(
    fn_plan: &FlashNextPlan,
    geometry: &FlashNextGeometry,
    artifact: &MaterializedArtifact,
    shape: FlashNextLoadShape,
    residency: &crate::residency::device::DeviceResidency,
    mtp: Option<&crate::flash_next_mtp::MtpHead>,
    tower: Option<&crate::flash_next_vision::Tower>,
    dflash2: Option<&crate::flash_next_dflash2::Dflash2Load>,
) -> Result<Model, String> {
    let FlashNextLoadShape {
        prefill_chunk_tokens,
        max_context_tokens,
        kv_format,
        decode_lanes,
        speculation,
        rope_scaling,
        vision,
        dense_six_bit,
        prefill_dense_activations,
        prefill_hc_activations,
        prefill_attention_pairs,
        prefill_graphs,
        solo_narrow_tokens,
    } = shape;
    validate_prefill_config(prefill_chunk_tokens, max_context_tokens)?;
    let placement = |handle: ObjectHandle| {
        let view = artifact.device_view(handle).map_err(|e| e.to_string())?;
        Ok((view.bytes, view.base as *const c_void))
    };
    let family = ModelFamily::of_flash_next_program(&fn_plan.model_id)?;
    let six_bit = dense_six_bit && crate::dense_six_bit::applies(family);
    let (_names, tensors) = build_flash_next_bound_tensors(fn_plan, geometry, six_bit, placement)?;
    let config = ModelConfig::flash_next_to_load(family, geometry)?;
    let topology = config.topology_abi();
    let mut options = with_expert_formats(
        with_prompt_activations(
            flash_next_options(decode_lanes, residency.as_raw(), speculation, rope_scaling, vision, dflash2),
            prefill_dense_activations,
            prefill_hc_activations,
        ),
        fn_plan,
        mtp.map(|head| head.plan()),
        &fn_plan.activation_scales,
    )?;
    // GitHub #934: the chunk its buffers are carved at in the residency's solo block, if any.
    options.solo_narrow_tokens = solo_narrow_tokens;
    // GitHub #951: the plan's line for its prompt chunk graphs, the most their execs take at once.
    options.prefill_graph_bytes = prefill_graph_line(prefill_graphs)?;
    // GitHub #1024: and what an exec takes of it, a node and past its nodes.
    (options.prefill_graph_node_bytes, options.prefill_graph_margin_bytes) = prefill_graph_exec(prefill_graphs)?;
    // GitHub #949: whether its prompt calls attend their rows in pairs.
    options.prefill_attention_pairs = prefill_attention_pairs.for_family(family).abi_code();
    // Spec flash-next/07: the MTP head's tensors beside the trunk's, and its expert slots.
    let mut tensors = tensors;
    if let Some(head) = mtp {
        tensors.extend_from_slice(head.bound_tensors());
        options.mtp_expert_slots = head.slots().as_ptr();
    }
    // GitHub #814: the DFlash2 drafter's tensors beside the trunk's.
    if let Some(drafter) = dflash2 {
        tensors.extend_from_slice(drafter.bound_tensors());
    }
    // GitHub #557: the vision companion's tower, which the leaf binds into
    // the 27B's tower schema; a load with vision needs it.
    if let Some(tower) = paired_tower(vision, tower, "load")? {
        tensors.extend_from_slice(tower.bound_tensors());
    }
    let mut handle: *mut ffi::IgnisModel = std::ptr::null_mut();
    let rc = unsafe {
        ffi::ignis_model_load(
            tensors.as_ptr(),
            tensors.len() as u64,
            topology.raw(),
            prefill_chunk_tokens,
            max_context_tokens,
            kv_format.abi_code(),
            &options,
            &mut handle,
        )
    };
    if rc != 0 || handle.is_null() {
        let message = unsafe { CStr::from_ptr(ffi::ignis_model_last_error()) };
        return Err(message.to_string_lossy().into_owned());
    }
    let ngram_token_bytes = config.ngram.map_or(0, |ngram| ngram.token_bytes() as usize);
    Ok(Model { handle, vocab: config.vocab as usize, ngram_token_bytes })
}

/// What a load of a Flash-Next artifact under `shape` would reserve beside
/// the weights, asked before the weights are on the device: `fn_plan` is
/// what [`ignis_artifact::flash_next::bind`] returned for `reader` and
/// `geometry`. The topology is the geometry's
/// ([`ModelConfig::flash_next_from`]). The leaf binds the descriptors
/// first and then checks the geometry its program runs, so a reduced
/// fixture's refusal still says its descriptors bind. With vision (GitHub
/// #557), `tower` is its companion's bind, whose descriptors the leaf binds
/// beside the trunk's; the item bound moves no line of the plan (ADR 0087).
///
/// With DFlash2 (GitHub #814), `dflash2` is its drafter, whose descriptors
/// and geometry the leaf binds and checks beside the trunk's.
pub fn plan_flash_next_reservations(
    fn_plan: &FlashNextPlan,
    geometry: &FlashNextGeometry,
    shape: FlashNextLoadShape,
    mtp: Option<&ignis_artifact::flash_next::mtp::MtpPlan>,
    tower: Option<&crate::flash_next_vision::TowerPlan>,
    dflash2: Option<&crate::flash_next_dflash2::Dflash2Load>,
) -> Result<IgnisModelReservations, String> {
    FlashNextPlanCall::new(fn_plan, geometry, shape, mtp, tower, dflash2)?.reservations()
}

/// With vision (GitHub #557, #558), the item bound a load of the same
/// arguments would hold ([`Model::vision_item_max_tokens`]): the largest
/// item whose encode fits its prefill scratch and the expert staging ring of
/// `staging_ring_bytes` -- the one the VRAM plan places, 0 on a card that
/// holds every expert, which stages nothing -- at most the one `shape`'s
/// vision asks for (ADR 0087); 0 without vision.
pub fn plan_flash_next_item_bound(
    fn_plan: &FlashNextPlan,
    geometry: &FlashNextGeometry,
    shape: FlashNextLoadShape,
    mtp: Option<&ignis_artifact::flash_next::mtp::MtpPlan>,
    tower: Option<&crate::flash_next_vision::TowerPlan>,
    dflash2: Option<&crate::flash_next_dflash2::Dflash2Load>,
    staging_ring_bytes: u64,
) -> Result<u32, String> {
    if shape.vision.is_none() {
        return Ok(0);
    }
    FlashNextPlanCall::new(fn_plan, geometry, shape, mtp, tower, dflash2)?.item_bound(staging_ring_bytes)
}

/// The vision companion's `tower` a Flash-Next `call` (a load, a plan) binds
/// (GitHub #557): one exactly when `vision` is on, refused otherwise.
fn paired_tower<T>(vision: Option<Vision>, tower: Option<T>, call: &str) -> Result<Option<T>, String> {
    match (vision, tower) {
        (Some(_), None) => Err(format!("a Flash-Next {call} with vision needs its vision companion's tower")),
        (None, Some(_)) => Err(format!("a vision tower on a Flash-Next {call} without vision")),
        (_, tower) => Ok(tower),
    }
}

/// The descriptors, the topology and the options both Flash-Next plan calls
/// hand the leaf, with the names the descriptors point into (kept alive
/// beside them).
struct FlashNextPlanCall {
    _names: [Vec<CString>; 3],
    /// GitHub #847: the NVFP4 activation scales `options` points into, its
    /// own copy, so a call outlives the plan it was made from.
    _activation_scales: Vec<[f32; 2]>,
    tensors: Vec<ffi::IgnisBoundTensor>,
    topology: crate::compute::TopologyAbi,
    options: ffi::IgnisModelLoadOptions,
    prefill_chunk_tokens: u32,
    max_context_tokens: u32,
    kv_format: KvFormat,
}

impl FlashNextPlanCall {
    fn new(
        fn_plan: &FlashNextPlan,
        geometry: &FlashNextGeometry,
        shape: FlashNextLoadShape,
        mtp: Option<&ignis_artifact::flash_next::mtp::MtpPlan>,
        tower: Option<&crate::flash_next_vision::TowerPlan>,
        dflash2: Option<&crate::flash_next_dflash2::Dflash2Load>,
    ) -> Result<Self, String> {
        let FlashNextLoadShape {
            prefill_chunk_tokens,
            max_context_tokens,
            kv_format,
            decode_lanes,
            speculation,
            rope_scaling,
            vision,
            dense_six_bit,
            prefill_dense_activations,
            prefill_hc_activations,
            prefill_attention_pairs: _,
            prefill_graphs: _,
            solo_narrow_tokens: _,
        } = shape;
        validate_prefill_config(prefill_chunk_tokens, max_context_tokens)?;
        let placement = |handle: ObjectHandle| {
            fn_plan
                .plan
                .device_objects
                .iter()
                .find(|placed| placed.handle == handle)
                .map(|placed| (placed.bytes, std::ptr::null()))
                .ok_or_else(|| "a Flash-Next tensor is not a device object of the plan".to_string())
        };
        let six_bit = dense_six_bit && crate::dense_six_bit::applies(ModelFamily::of_flash_next_program(&fn_plan.model_id)?);
        let (names, mut tensors) = build_flash_next_bound_tensors(fn_plan, geometry, six_bit, placement)?;
        // Spec flash-next/07: the MTP head's descriptors, placed nowhere yet (a plan reads no data).
        let (head_names, head) = match mtp {
            Some(plan) => mtp_bound_tensors(plan, geometry, |handle| {
                plan.plan
                    .device_objects
                    .iter()
                    .find(|placed| placed.handle == handle)
                    .map(|placed| (placed.bytes, std::ptr::null()))
                    .ok_or_else(|| "an MTP tensor is not a device object of its plan".to_string())
            })?,
            None => (Vec::new(), Vec::new()),
        };
        tensors.extend(head);
        // GitHub #557: the vision companion's tower, placed nowhere yet.
        let (tower_names, tower) = match paired_tower(vision, tower, "plan")? {
            Some(tower) => vision_bound_tensors(&tower.entries, &tower.plan.handles, planned_placement(&tower.plan.plan))?,
            None => (Vec::new(), Vec::new()),
        };
        tensors.extend(tower);
        // GitHub #814: the DFlash2 drafter's (its own names, which outlive the call).
        if let Some(drafter) = dflash2 {
            tensors.extend_from_slice(drafter.bound_tensors());
        }
        let activation_scales = fn_plan.activation_scales.clone();
        let options = with_expert_formats(
            with_prompt_activations(
                flash_next_options(decode_lanes, std::ptr::null_mut(), speculation, rope_scaling, vision, dflash2),
                prefill_dense_activations,
                prefill_hc_activations,
            ),
            fn_plan,
            mtp,
            &activation_scales,
        )?;
        Ok(Self {
            _names: [names, head_names, tower_names],
            options,
            _activation_scales: activation_scales,
            tensors,
            topology: ModelConfig::flash_next_from(ModelFamily::of_flash_next_program(&fn_plan.model_id)?, geometry)
                .topology_abi(),
            prefill_chunk_tokens,
            max_context_tokens,
            kv_format,
        })
    }

    fn refused() -> String {
        let message = unsafe { CStr::from_ptr(ffi::ignis_model_last_error()) };
        message.to_string_lossy().into_owned()
    }

    fn reservations(&self) -> Result<IgnisModelReservations, String> {
        let mut reservations = IgnisModelReservations::default();
        let rc = unsafe {
            ffi::ignis_model_plan_reservations(
                self.tensors.as_ptr(),
                self.tensors.len() as u64,
                self.topology.raw(),
                self.prefill_chunk_tokens,
                self.max_context_tokens,
                self.kv_format.abi_code(),
                &self.options,
                &mut reservations,
            )
        };
        if rc != 0 {
            return Err(Self::refused());
        }
        Ok(reservations)
    }

    fn item_bound(&self, staging_ring_bytes: u64) -> Result<u32, String> {
        let mut item_max_tokens = 0u32;
        let rc = unsafe {
            ffi::ignis_model_plan_vision_item_max_tokens(
                self.tensors.as_ptr(),
                self.tensors.len() as u64,
                self.topology.raw(),
                self.prefill_chunk_tokens,
                self.max_context_tokens,
                self.kv_format.abi_code(),
                &self.options,
                staging_ring_bytes,
                &mut item_max_tokens,
            )
        };
        if rc != 0 {
            return Err(Self::refused());
        }
        Ok(item_max_tokens)
    }
}

// ---------------------------------------------------------------------------
// Tests (CPU-only: no CUDA call in this file's mapping / host-read helpers,
// so these run without a GPU -- only `--features cuda` gates compiling them
// at all, the same as the rest of this module).
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use ignis_artifact::Body27b;
    use crate::vision::VisionResidency;

    /// #710: a Flash-Next load's line names what tells two loads apart (its
    /// lanes, its speculation's window, its FP8 bytes, its experts' cache),
    /// so the GPU profile counts a load of a configuration loaded before as a
    /// repeat, and only such a load.
    #[test]
    fn a_flash_next_loads_configuration_names_what_tells_two_loads_apart() {
        use crate::flash_next::EngineOptions;
        let placed = ignis_artifact::MaterializationStats { fp8_device_bytes: 7, ..Default::default() };
        let base = EngineOptions::default();
        let fields = |options: &EngineOptions, mtp: bool| flash_next_load_fields("qwen3.8-flash-next", options, &placed, mtp, false);
        let value = |fields: &[(&str, String)], key: &str| fields.iter().find(|(k, _)| *k == key).map(|(_, v)| v.clone());
        let line = fields(&base, false);
        assert_eq!(value(&line, "model").as_deref(), Some("qwen3.8-flash-next"));
        assert_eq!(value(&line, "fp8_bytes").as_deref(), Some("7"));
        assert_eq!(value(&line, "spec").as_deref(), Some("none"));
        assert!(line.iter().all(|(_, v)| !v.contains(char::is_whitespace)), "{line:?}");
        assert_eq!(line, fields(&base, false));
        let wider = EngineOptions { decode_lanes: base.decode_lanes + 1, ..base.clone() };
        let smaller_cache = EngineOptions { expert_cache_bytes: base.expert_cache_bytes / 2, ..base.clone() };
        let speculated =
            EngineOptions { speculation: Some(FlashNextSpeculation::new(SpeculativeBackend::Mtp, 3, 0).expect("mtp")), ..base.clone() };
        assert_ne!(line, fields(&wider, false));
        assert_ne!(line, fields(&smaller_cache, false));
        assert_eq!(value(&fields(&speculated, true), "draft_tokens").as_deref(), Some("3"));
        // GitHub #857: the field that split the expert cache, by its name.
        use crate::residency::ExpertSplit;
        assert_eq!(value(&line, "pinned_expert_bytes").as_deref(), Some("0"));
        let lru = fields(&EngineOptions { expert_split: ExpertSplit::Lru(8 << 30), ..base.clone() }, false);
        assert_eq!((value(&lru, "expert_lru_bytes").as_deref(), value(&lru, "pinned_expert_bytes")), (Some("8589934592"), None));
    }

    /// GitHub #302: the descriptors this loader builds for the artifact
    /// crate's Flash-Next fixture artifact (packed from its converter work
    /// tree) and the leaf's binder agree: every one binds. The fixture is a
    /// small geometry (hidden 256), which the program's specialized ops do
    /// not run, so the leaf refuses it -- after binding, and saying so. ADR
    /// 0059: a plan under a YaRN table reaches the same refusal, so the leaf
    /// takes the table it is handed.
    #[test]
    fn a_flash_next_fixture_artifacts_descriptors_bind_in_the_leaf() {
        let tree = flash_next::fixture::WorkTree::new("model-load-bind").expect("work tree");
        tree.write_all().expect("write the work tree");
        ignis_artifact::packer::pack(&tree.pack_options(), &mut |_| {}).expect("pack");
        let reader = Reader::open(&tree.artifact_path()).expect("open the fixture artifact");
        let fn_plan = flash_next::bind(&reader, &tree.geometry).expect("bind the fixture artifact");
        for scaling in [RopeScaling::NONE, RopeScaling::yarn(4.0).unwrap()] {
            let shape = FlashNextLoadShape {
                prefill_chunk_tokens: 128,
                max_context_tokens: 1024,
                kv_format: KvFormat::HqE8_2b,
                decode_lanes: 3,
                speculation: None,
                rope_scaling: scaling,
                vision: None,
                dense_six_bit: false,
                prefill_dense_activations: PrefillDenseActivations::Bf16,
                prefill_hc_activations: PrefillHcActivations::Follow,
                solo_narrow_tokens: 0,
                prefill_attention_pairs: PrefillAttentionPairs::Auto,
                prefill_graphs: crate::vram::PrefillGraphBudget::default(),
            };
            let err = plan_flash_next_reservations(&fn_plan, &tree.geometry, shape, None, None, None)
                .expect_err("the fixture's geometry is not one the program runs");
            assert!(err.contains("does not run this geometry (its weights bind)"), "{scaling}: {err}");
        }
    }

    /// GitHub #847: a plan call names the activation scales through its own
    /// copy, which it keeps, never through the plan it was made from, so it
    /// outlives that plan; and the options get them once, every layer's pair
    /// in order (`with_expert_formats`).
    #[test]
    fn a_plan_call_names_the_activation_scales_through_its_own_copy() {
        let tree = flash_next::fixture::WorkTree::new("model-load-scales").expect("work tree");
        tree.write_all().expect("write the work tree");
        ignis_artifact::packer::pack(&tree.pack_options(), &mut |_| {}).expect("pack");
        let reader = Reader::open(&tree.artifact_path()).expect("open the fixture artifact");
        let mut fn_plan = flash_next::bind(&reader, &tree.geometry).expect("bind the fixture artifact");
        fn_plan.activation_scales = vec![[0.25, 3.0], [1e-3, 7.5]];
        let shape = FlashNextLoadShape {
            prefill_chunk_tokens: 128,
            max_context_tokens: 1024,
            kv_format: KvFormat::HqE8_2b,
            decode_lanes: 3,
            speculation: None,
            rope_scaling: RopeScaling::NONE,
            vision: None,
            dense_six_bit: false,
            prefill_dense_activations: PrefillDenseActivations::Bf16,
            prefill_hc_activations: PrefillHcActivations::Follow,
            solo_narrow_tokens: 0,
            prefill_attention_pairs: PrefillAttentionPairs::Auto,
            prefill_graphs: crate::vram::PrefillGraphBudget::default(),
        };
        let call = FlashNextPlanCall::new(&fn_plan, &tree.geometry, shape, None, None, None).expect("a plan call");
        let named = call.options.nvfp4_activation_scales;
        assert_eq!(named, call._activation_scales.as_ptr().cast(), "the call's own copy");
        assert_ne!(named, fn_plan.activation_scales.as_ptr().cast(), "not the plan's");
        drop(fn_plan);
        assert_eq!(call.options.nvfp4_activation_scale_layers, 2);
        let read = unsafe { std::slice::from_raw_parts(named, 4) };
        assert_eq!(read, [0.25, 3.0, 1e-3, 7.5], "read once the plan is gone");
    }

    /// GitHub #880, #944: a plan call crosses the shape's prompt routes as the codes the leaf
    /// reads: BF16 and the zeroed follow by default, the dense products' INT8 and the mixes'
    /// `auto` as named.
    #[test]
    fn a_plan_call_crosses_the_shapes_prompt_routes() {
        let tree = flash_next::fixture::WorkTree::new("model-load-routes").expect("work tree");
        tree.write_all().expect("write the work tree");
        ignis_artifact::packer::pack(&tree.pack_options(), &mut |_| {}).expect("pack");
        let reader = Reader::open(&tree.artifact_path()).expect("open the fixture artifact");
        let fn_plan = flash_next::bind(&reader, &tree.geometry).expect("bind the fixture artifact");
        let shape = FlashNextLoadShape {
            prefill_chunk_tokens: 128,
            max_context_tokens: 1024,
            kv_format: KvFormat::HqE8_2b,
            decode_lanes: 3,
            speculation: None,
            rope_scaling: RopeScaling::NONE,
            vision: None,
            dense_six_bit: false,
            prefill_dense_activations: PrefillDenseActivations::Bf16,
            prefill_hc_activations: PrefillHcActivations::Follow,
            solo_narrow_tokens: 0,
            prefill_attention_pairs: PrefillAttentionPairs::Auto,
            prefill_graphs: crate::vram::PrefillGraphBudget::default(),
        };
        let call = FlashNextPlanCall::new(&fn_plan, &tree.geometry, shape, None, None, None).expect("a plan call");
        assert_eq!((call.options.prefill_dense_activations, call.options.prefill_hc_activations), (0, 0));
        let routed = FlashNextLoadShape {
            prefill_dense_activations: PrefillDenseActivations::Int8,
            prefill_hc_activations: PrefillHcActivations::Auto,
            ..shape
        };
        let call = FlashNextPlanCall::new(&fn_plan, &tree.geometry, routed, None, None, None).expect("a plan call");
        assert_eq!((call.options.prefill_dense_activations, call.options.prefill_hc_activations), (3, 4));
    }

    /// `ffi::IgnisMoeSlot` mirrors `struct ignis_moe_slot` by hand
    /// (`kernel/include/ignis_moe.h`: `const void *record; uint32_t k2;
    /// uint32_t reserved`); the leaf indexes a host table of them, so the
    /// size, alignment and field offsets are pinned to the C struct's.
    #[test]
    fn the_moe_slot_mirror_has_the_c_structs_layout() {
        use std::mem::{align_of, offset_of, size_of};
        assert_eq!(size_of::<ffi::IgnisMoeSlot>(), 2 * size_of::<usize>());
        assert_eq!(align_of::<ffi::IgnisMoeSlot>(), align_of::<usize>());
        assert_eq!(offset_of!(ffi::IgnisMoeSlot, record), 0);
        assert_eq!(offset_of!(ffi::IgnisMoeSlot, k2), size_of::<usize>());
        assert_eq!(offset_of!(ffi::IgnisMoeSlot, reserved), size_of::<usize>() + 4);
    }

    /// ADR 0062: the reservation plan reads a host-mapped tensor's planned
    /// bytes as it reads a device one's, and refuses one the plan never
    /// placed.
    #[test]
    fn a_planned_placement_is_found_on_the_device_or_in_mapped_host_memory() {
        let artifact = ignis_artifact::fixture::write_fixture(
            &ignis_artifact::fixture::all_layout_objects(),
            &ignis_artifact::fixture::all_layout_payload(),
            "planned-host-mapped",
        )
        .expect("fixture");
        let reader = Reader::open(&artifact.path).expect("open fixture");
        let mut binder = ignis_artifact::Binder::new(&reader);
        let entry = |name: &'static str, format, layout, shape: &'static [u64]| InventoryEntry {
            name,
            format,
            layout,
            shape,
            residence: ignis_artifact::Residence::Device,
            encoding: DeviceEncoding::Stored,
        };
        let bf16 = entry("w/bf16", NumericFormat::Bf16, StorageLayout::ContiguousLeV1, &[4, 8]);
        let q4 = entry("w/q4", NumericFormat::Q4G64F16S, StorageLayout::RowSplitK128V1, &[128, 128]);
        let fp8 = entry("w/fp8", NumericFormat::Fp8E4M3FnRowBf16S, StorageLayout::RowScaleV1, &[128, 64]);
        let on_device = binder.require_tensor(bf16.name, bf16.format, bf16.layout, bf16.shape).expect("bf16");
        binder.materialize_on_device(on_device).expect("device");
        let mapped = binder.require_tensor(q4.name, q4.format, q4.layout, q4.shape).expect("q4");
        binder.place_in_host_mapped(mapped).expect("host mapped");
        let unplaced = binder.require_tensor(fp8.name, fp8.format, fp8.layout, fp8.shape).expect("fp8");
        let plan = binder.plan();

        let placed = planned_placement(&plan);
        assert_eq!(placed(on_device, &bf16).expect("device").bytes, 64);
        let host = placed(mapped, &q4).expect("host mapped");
        assert_eq!((host.bytes, host.shape.as_slice()), (8704, [128u64, 128].as_slice()));
        assert!(host.qdata.is_null(), "a plan has no addresses yet");
        let err = placed(unplaced, &fp8).err().expect("never placed");
        assert!(err.contains("w/fp8: not a tensor the materialization plan places"), "{err}");
    }

    #[test]
    fn validate_prefill_config_accepts_the_default_chunk() {
        assert!(validate_prefill_config(1024, 4096).is_ok());
    }

    #[test]
    fn validate_prefill_config_rejects_a_zero_chunk() {
        let err = validate_prefill_config(0, 4096).unwrap_err();
        assert!(err.contains("nonzero multiple of 128"), "{err}");
    }

    #[test]
    fn validate_prefill_config_rejects_a_chunk_not_a_multiple_of_128() {
        let err = validate_prefill_config(100, 4096).unwrap_err();
        assert!(err.contains("nonzero multiple of 128"), "{err}");
    }

    #[test]
    fn validate_prefill_config_rejects_a_zero_max_context() {
        let err = validate_prefill_config(1024, 0).unwrap_err();
        assert!(err.contains("max_context_tokens"), "{err}");
    }

    #[test]
    fn validate_prefill_config_rejects_a_chunk_wider_than_the_context_bound() {
        let err = validate_prefill_config(1024, 128).unwrap_err();
        assert!(err.contains("must not exceed max_context_tokens"), "{err}");
    }

    #[test]
    fn qtype_code_matches_the_leaf_enum() {
        // 1:1 with `enum ignis_qtype` (kernel/include/ignis_model.h).
        assert_eq!(qtype_code(NumericFormat::Q4G64F16S), 0);
        assert_eq!(qtype_code(NumericFormat::Q5G64F16S), 1);
        assert_eq!(qtype_code(NumericFormat::Q6G64F16S), 2);
        assert_eq!(qtype_code(NumericFormat::W8G32F16S), 3);
        assert_eq!(qtype_code(NumericFormat::Bf16), 4);
        assert_eq!(qtype_code(NumericFormat::Fp32), 5);
        assert_eq!(qtype_code(NumericFormat::I32), 6);
        assert_eq!(qtype_code(NumericFormat::Nvfp4), 7);
        assert_eq!(qtype_code(NumericFormat::Fp8E4M3FnRowBf16S), 8);
        // GitHub #339: the leaf's trellis codes, one per K, past the vendored
        // enum (`IGNIS_QTYPE_TRELLIS_MUL1_K2` .. `_K6`).
        assert_eq!(qtype_code(NumericFormat::TrellisMul1K2), 64);
        assert_eq!(qtype_code(NumericFormat::TrellisMul1K2p5), 65);
        assert_eq!(qtype_code(NumericFormat::TrellisMul1K3), 66);
        assert_eq!(qtype_code(NumericFormat::TrellisMul1K4), 67);
        assert_eq!(qtype_code(NumericFormat::TrellisMul1K5), 68);
        assert_eq!(qtype_code(NumericFormat::TrellisMul1K6), 69);
        assert_eq!(qtype_code(NumericFormat::Q4G32F16S), -1, "Flash-Next's, no 27B code");
    }

    #[test]
    fn layout_code_matches_the_leaf_enum() {
        // 1:1 with `enum ignis_quant_layout` (kernel/include/ignis_model.h).
        assert_eq!(layout_code(StorageLayout::RowSplitK128V1), 0);
        assert_eq!(layout_code(StorageLayout::ContiguousLeV1), 1);
        assert_eq!(layout_code(StorageLayout::BlockScaleK16M128x4V1), 2);
        assert_eq!(layout_code(StorageLayout::RowScaleV1), 3);
        assert_eq!(layout_code(StorageLayout::TrellisTile16V1), 64, "IGNIS_LAYOUT_TRELLIS_TILE16");
        assert_eq!(layout_code(StorageLayout::RowInterleavedV1), -1, "Flash-Next's, no 27B code");
    }

    #[test]
    fn crosses_the_abi_excludes_only_input_scale_divisor_objects() {
        assert!(!crosses_the_abi(
            "text/layers/3/attention/input_projection/input_scale_divisor"
        ));
        assert!(crosses_the_abi("text/layers/3/attention/query_key_gate_value"));
        assert!(crosses_the_abi("text/token_embedding"));
    }

    #[test]
    fn a_weight_only_nvfp4_input_divisor_passes_the_vendored_weight_validation() {
        // nvfp4_format.cpp refuses a non-finite or non-positive input divisor
        // on every route, A16 included.
        assert!(WEIGHT_ONLY_NVFP4_INPUT_DIVISOR.is_finite());
        assert!(WEIGHT_ONLY_NVFP4_INPUT_DIVISOR > 0.0);
        assert_eq!(WEIGHT_ONLY_NVFP4_INPUT_DIVISOR, 1.0, "the reference's value");
    }

    #[test]
    fn only_the_drafter_carries_weight_only_nvfp4() {
        assert!(is_weight_only_nvfp4("dflash2/layers/0/mlp/gate_up"));
        assert!(is_weight_only_nvfp4("dflash2/selector/successor"));
        assert!(!is_weight_only_nvfp4("text/layers/3/mlp/gate_up"));
    }

    #[test]
    fn a_speculation_option_selects_its_draft_module_and_none_selects_nothing() {
        assert_eq!(draft_module(None), None);
        let spec = Speculation::new(SpeculativeBackend::Dflash2, 7).unwrap();
        assert_eq!(draft_module(Some(spec)), Some(DraftModule::Dflash2));
        let shortlist = spec.with_proposal_head(ProposalHead::Shortlist);
        assert_eq!(draft_module(Some(shortlist)), Some(DraftModule::Dflash2ShortlistHead));
        // The verify substrate binds no drafter, so no head either.
        let verify_only = Speculation::new(SpeculativeBackend::VerifyOnly, 7)
            .unwrap()
            .with_proposal_head(ProposalHead::Shortlist);
        assert_eq!(draft_module(Some(verify_only)), None);
        // GitHub #620: MTP binds the 27B's own head, whatever head the option
        // names (only DFlash2 has a shortlist).
        let mtp = Speculation::new(SpeculativeBackend::Mtp, 7).unwrap();
        assert_eq!(draft_module(Some(mtp)), Some(DraftModule::Mtp));
    }

    #[test]
    fn the_model_scope_names_vision_only_when_the_load_asks_for_it() {
        assert_eq!(model_scope(None, None, ExceptionWeights::Bf16), ModelScope::default());
        // ADR 0075 (GitHub #416): a vision load is host unless it asks for the device.
        let vision = Vision::default();
        assert_eq!(
            model_scope(None, Some(vision), ExceptionWeights::Bf16),
            ModelScope { draft: None, vision: true, vision_residency: VisionResidency::Host, fp8_exceptions: false }
        );
        let spec = Speculation::new(SpeculativeBackend::Dflash2, 3).unwrap();
        assert_eq!(
            model_scope(Some(spec), Some(vision), ExceptionWeights::Fp8),
            ModelScope { draft: Some(DraftModule::Dflash2), vision: true, vision_residency: VisionResidency::Host, fp8_exceptions: true }
        );
    }

    /// ADR 0075 (GitHub #414): the binder places the tower where the load's
    /// residency says, so the scope the server binds and the options the leaf
    /// loads under name the same residency; one mapping makes both.
    #[test]
    fn the_model_scope_and_the_options_carry_the_vision_residency() {
        let host = Vision::new(4096).unwrap().with_residency(VisionResidency::Host);
        assert_eq!(
            model_scope(None, Some(host), ExceptionWeights::Bf16),
            ModelScope { draft: None, vision: true, vision_residency: VisionResidency::Host, fp8_exceptions: false }
        );
        let options = load_options(None, Some(host), RopeScaling::NONE, 0, PrefillAttention::Fp8, PrefillLinear::default(), LANES, Body27b::Nvfp4).expect("options");
        assert_eq!(options.vision_residency, 1);
        let default = load_options(None, Some(Vision::new(4096).unwrap()), RopeScaling::NONE, 0, PrefillAttention::Fp8, PrefillLinear::default(), LANES, Body27b::Nvfp4)
            .expect("options");
        assert_eq!(default.vision_residency, 1, "GitHub #416: host by default");
        let device = Vision::new(4096).unwrap().with_residency(VisionResidency::Device);
        let device = load_options(None, Some(device), RopeScaling::NONE, 0, PrefillAttention::Fp8, PrefillLinear::default(), LANES, Body27b::Nvfp4).expect("options");
        assert_eq!(device.vision_residency, 0, "a zeroed field: the device, today's load");
        let text = load_options(None, None, RopeScaling::NONE, 4_554, PrefillAttention::Fp8, PrefillLinear::default(), LANES, Body27b::Nvfp4).expect("options");
        assert_eq!(text.vision_residency, 0, "no vision, no residency");
    }

    /// The leaf's eight lanes, which a load crosses no options struct for.
    const LANES: u32 = crate::N_DECODE_LANES as u32;

    #[test]
    fn a_load_with_neither_option_crosses_a_null_options_pointer() {
        assert_eq!(
            load_options(None, None, RopeScaling::NONE, 0, PrefillAttention::Fp8, PrefillLinear::default(), LANES, Body27b::Nvfp4),
            None,
            "today's load, byte for byte"
        );
        // GitHub #227: `none` and an explicit factor of 1 are the same
        // no-op, and neither is worth an options struct.
        assert_eq!(load_options(None, None, RopeScaling::parse("yarn:1").unwrap(), 0, PrefillAttention::Fp8, PrefillLinear::default(), LANES, Body27b::Nvfp4), None);
    }

    /// GitHub #275: an artifact calibrated for `locate` reserves the text
    /// readout's room, and that alone is worth an options struct.
    #[test]
    fn a_text_readouts_room_crosses_the_options_struct() {
        let options = load_options(None, None, RopeScaling::NONE, 4_554, PrefillAttention::Fp8, PrefillLinear::default(), LANES, Body27b::Nvfp4).expect("options");
        assert_eq!(options.attention_text_max_keys, 4_554);
        assert_eq!(options.vision_max_tokens, 0);
        let vision = load_options(None, Some(Vision::new(8192).unwrap()), RopeScaling::NONE, 4_554, PrefillAttention::Fp8, PrefillLinear::default(), LANES, Body27b::Nvfp4).expect("options");
        assert_eq!((vision.vision_max_tokens, vision.attention_text_max_keys), (8192, 4_554));
    }

    #[test]
    fn a_vision_only_load_crosses_the_envelope_with_no_speculation() {
        let options =
            load_options(None, Some(Vision::new(8192).unwrap()), RopeScaling::NONE, 0, PrefillAttention::Fp8, PrefillLinear::default(), LANES, Body27b::Nvfp4).expect("options");
        assert_eq!(options.size as usize, std::mem::size_of::<ffi::IgnisModelLoadOptions>());
        assert_eq!(options.speculative_backend, 0);
        assert_eq!(options.draft_tokens, 0);
        assert_eq!(options.vision_max_tokens, 8192);

        let spec = Speculation::new(SpeculativeBackend::Dflash2, 7).unwrap();
        let without_vision = load_options(Some(spec), None, RopeScaling::NONE, 0, PrefillAttention::Fp8, PrefillLinear::default(), LANES, Body27b::Nvfp4).expect("options");
        assert_eq!(without_vision.vision_max_tokens, 0);
        assert_eq!(without_vision.draft_tokens, 7);
        // Every load sends the rope scalars; with no scaling they are the
        // zero factor the leaf reads as "the linear table".
        assert_eq!(without_vision.rope_scaling_factor, 0.0);
    }

    #[test]
    fn a_rope_scaling_only_load_still_crosses_the_options_struct() {
        // GitHub #227: the options gate used to be "speculation or vision",
        // and a YaRN-only load would have crossed a NULL pointer -- serving
        // the linear table while the operator asked for a scaled one.
        let scaling = RopeScaling::parse("yarn:4,t=0.25,bf=16,bs=2").unwrap();
        let options = load_options(None, None, scaling, 0, PrefillAttention::Fp8, PrefillLinear::default(), LANES, Body27b::Nvfp4).expect("options");
        assert_eq!(options.speculative_backend, 0);
        assert_eq!(options.vision_max_tokens, 0);
        assert_eq!(options.rope_scaling_factor, 4.0);
        assert_eq!(options.rope_scaling_temperature, 0.25);
        assert_eq!(options.rope_scaling_beta_fast, 16.0);
        assert_eq!(options.rope_scaling_beta_slow, 2.0);
    }

    /// ADR 0059: a Flash-Next load crosses its rotary table as the 27B's
    /// does -- a YaRN table's four scalars, and `none` as the factor 0 the
    /// leaf reads as its linear table, beside `none`'s own ramp -- so they
    /// are the bits KV-disk's identity records for the load.
    #[test]
    fn a_flash_next_load_crosses_its_rope_scaling() {
        let scalars = |o: &ffi::IgnisModelLoadOptions| {
            [o.rope_scaling_factor, o.rope_scaling_temperature, o.rope_scaling_beta_fast, o.rope_scaling_beta_slow]
        };
        let scaling = RopeScaling::parse("yarn:2.25,t=0.25,bf=16,bs=2").unwrap();
        let options = flash_next_options(3, std::ptr::null_mut(), None, scaling, None, None);
        assert_eq!(scalars(&options), [2.25, 0.25, 16.0, 2.0]);
        assert_eq!(scalars(&options), scalars(&load_options(None, None, scaling, 0, PrefillAttention::Fp8, PrefillLinear::default(), LANES, Body27b::Nvfp4).expect("options")), "the 27B's");
        let none = flash_next_options(3, std::ptr::null_mut(), None, RopeScaling::NONE, None, None);
        assert_eq!(scalars(&none), [0.0, 0.1, 32.0, 1.0], "the factor 0 is the leaf's linear table");
        assert_eq!((none.decode_lanes, none.speculative_backend), (3, 0));
    }

    #[test]
    fn a_vision_item_bound_crosses_beside_the_envelope() {
        let bounded = Vision::new(32_768).unwrap().with_item_max_tokens(16_384);
        let options = load_options(None, Some(bounded), RopeScaling::NONE, 0, PrefillAttention::Fp8, PrefillLinear::default(), LANES, Body27b::Nvfp4).expect("options");
        assert_eq!(options.vision_max_tokens, 32_768, "the envelope is still the request's");
        assert_eq!(options.vision_item_max_tokens, 16_384);
        // No bound named: 0, which the leaf reads as "the envelope".
        let unbounded = load_options(None, Some(Vision::new(8192).unwrap()), RopeScaling::NONE, 0, PrefillAttention::Fp8, PrefillLinear::default(), LANES, Body27b::Nvfp4)
            .expect("options");
        assert_eq!(unbounded.vision_item_max_tokens, 0);
        let spec = Speculation::new(SpeculativeBackend::Dflash2, 7).unwrap();
        let text = load_options(Some(spec), None, RopeScaling::NONE, 0, PrefillAttention::Fp8, PrefillLinear::default(), LANES, Body27b::Nvfp4).expect("options");
        assert_eq!(text.vision_item_max_tokens, 0, "no vision, no item bound");
    }

    /// GitHub #576: a speculation's draft rule and its drafter settings
    /// cross beside its backend; the fixed draft is 0.
    #[test]
    fn the_draft_rule_and_the_drafters_settings_cross_with_the_speculation() {
        let spec = Speculation::new(SpeculativeBackend::Dflash2, 7).unwrap();
        let fixed = load_options(Some(spec), None, RopeScaling::NONE, 0, PrefillAttention::Fp8, PrefillLinear::default(), LANES, Body27b::Nvfp4)
            .expect("options");
        assert_eq!((fixed.draft_rule, fixed.drafter_temperature_factor, fixed.drafter_top_p), (0, 0.9, 0.95));
        let drafter = crate::speculation::DrafterSampling { temperature_factor_milli: 1250, top_p_milli: 800 };
        let sampled = spec.with_draft_rule(crate::speculation::DraftRule::Sampled, drafter);
        let options = load_options(Some(sampled), None, RopeScaling::NONE, 0, PrefillAttention::Fp8, PrefillLinear::default(), LANES, Body27b::Nvfp4)
            .expect("options");
        assert_eq!((options.draft_rule, options.drafter_temperature_factor, options.drafter_top_p), (1, 1.25, 0.8));
        assert_eq!(options.speculative_backend, 1);
        // GitHub #689: and the shape rule's thresholds, the defaults unless named.
        assert_eq!((options.shape_enter_accepted, options.shape_stay_accepted), (7, 6));
        let wide = Speculation::new(SpeculativeBackend::Dflash2, 15)
            .unwrap()
            .with_shape_rule(crate::speculation::ShapeRule::new(5, 12).unwrap())
            .unwrap();
        let options = load_options(Some(wide), None, RopeScaling::NONE, 0, PrefillAttention::Fp8, PrefillLinear::default(), LANES, Body27b::Nvfp4)
            .expect("options");
        assert_eq!((options.draft_tokens, options.shape_enter_accepted, options.shape_stay_accepted), (15, 5, 12));
        // GitHub #690: and the shape policy, `aggregate` at its defaults unless named.
        assert_eq!((options.shape_policy, options.shape_estimate_rounds, options.shape_period_ratios), (0, 16, [1128, 1290, 1363, 1344]));
        // GitHub #715: and the cost table's mixed entries, the defaults unless named.
        assert_eq!(options.shape_mixed_period_ratios, [1159, 1112, 1132, 1083, 1109, 1000, 1249, 1217, 1196, 1109, 1344, 1196]);
        // GitHub #720: on the trellis body, that body's own table.
        let trellis = load_options(Some(wide), None, RopeScaling::NONE, 0, PrefillAttention::Fp8, PrefillLinear::default(), LANES, Body27b::Trellis)
            .expect("options");
        assert_eq!(
            (trellis.shape_period_ratios, trellis.shape_mixed_period_ratios),
            ([1364, 1407, 1629, 1606], [1214, 1162, 1291, 1082, 1117, 1036, 1502, 1391, 1204, 1154, 1550, 1243])
        );
        let all = wide.with_shape_policy(
            crate::speculation::ShapePolicy::All,
            crate::speculation::ShapeEstimate::new(8, crate::speculation::PeriodTableSetting::uniform([1000, 1200, 1300, 2000]).unwrap())
                .unwrap(),
        );
        let options = load_options(Some(all), None, RopeScaling::NONE, 0, PrefillAttention::Fp8, PrefillLinear::default(), LANES, Body27b::Nvfp4)
            .expect("options");
        assert_eq!((options.shape_policy, options.shape_estimate_rounds, options.shape_period_ratios), (1, 8, [1000, 1200, 1300, 2000]));
        let rows: Vec<Vec<u32>> = (1..=7).map(|lanes| vec![1500; crate::speculation::PeriodTable::row_entries(lanes) as usize]).collect();
        let mixed = wide.with_shape_policy(
            crate::speculation::ShapePolicy::Mixed,
            crate::speculation::ShapeEstimate::new(16, crate::speculation::PeriodTable::from_rows(&rows).unwrap()).unwrap(),
        );
        let options = load_options(Some(mixed), None, RopeScaling::NONE, 0, PrefillAttention::Fp8, PrefillLinear::default(), LANES, Body27b::Nvfp4)
            .expect("options");
        assert_eq!((options.shape_policy, options.shape_period_ratios, options.shape_mixed_period_ratios), (2, [1500; 4], [1500; 12]));
    }

    #[test]
    fn the_prefill_linear_and_the_integer_band_cross_as_their_abi_codes() {
        let dense = load_options(None, None, RopeScaling::NONE, 0, PrefillAttention::Fp8, PrefillLinear::Int8, LANES, Body27b::Nvfp4).expect("options");
        assert_eq!((dense.prefill_linear, dense.prefill_attention), (1, 0));
        let band = load_options(None, None, RopeScaling::NONE, 0, PrefillAttention::Int8, PrefillLinear::Fp16, LANES, Body27b::Nvfp4).expect("options");
        assert_eq!((band.prefill_linear, band.prefill_attention), (0, 2));
        let fused = load_options(None, Some(Vision::new(8192).unwrap()), RopeScaling::NONE, 0, PrefillAttention::Fp8, PrefillLinear::Fp16, LANES, Body27b::Nvfp4)
            .expect("options");
        assert_eq!(fused.prefill_linear, 0, "the fused prefill is the NULL options' own");
    }

    #[test]
    fn the_prefill_attention_option_crosses_only_when_it_is_not_the_default() {
        assert_eq!(load_options(None, None, RopeScaling::NONE, 0, PrefillAttention::Fp8, PrefillLinear::default(), LANES, Body27b::Nvfp4), None, "8-bit is the NULL options' own");
        let fp16 = load_options(None, None, RopeScaling::NONE, 0, PrefillAttention::Fp16, PrefillLinear::default(), LANES, Body27b::Nvfp4).expect("options");
        assert_eq!(fp16.prefill_attention, 1);
        let with_vision = load_options(None, Some(Vision::new(8192).unwrap()), RopeScaling::NONE, 0, PrefillAttention::Fp8, PrefillLinear::default(), LANES, Body27b::Nvfp4)
            .expect("options");
        assert_eq!(with_vision.prefill_attention, 0);
        let flash = flash_next_options(3, std::ptr::null_mut(), None, RopeScaling::NONE, None, None);
        assert_eq!(flash.prefill_attention, 0, "Flash-Next's attention is QSA");
    }

    /// GitHub #557: a Flash-Next load's vision crosses its envelope, pool,
    /// item bound and residency as the 27B's `load_options` crosses them;
    /// a text load crosses none of them.
    #[test]
    fn a_flash_next_load_crosses_its_vision_as_the_27bs() {
        let vision = Vision::new(8192)
            .unwrap()
            .with_pool_bytes(50_000_000)
            .with_item_max_tokens(4096)
            .with_residency(VisionResidency::Host);
        let fields = |o: &ffi::IgnisModelLoadOptions| {
            (o.vision_max_tokens, o.vision_embedding_pool_bytes, o.vision_item_max_tokens, o.vision_residency)
        };
        let flash = flash_next_options(3, std::ptr::null_mut(), None, RopeScaling::NONE, Some(vision), None);
        assert_eq!(fields(&flash), (8192, 50_000_000, 4096, 1));
        let ours = load_options(None, Some(vision), RopeScaling::NONE, 0, PrefillAttention::Fp8, PrefillLinear::default(), LANES, Body27b::Nvfp4)
            .expect("options");
        assert_eq!(fields(&flash), fields(&ours), "the 27B's");
        let text = flash_next_options(3, std::ptr::null_mut(), None, RopeScaling::NONE, None, None);
        assert_eq!(fields(&text), (0, 0, 0, 0));
    }

    /// GitHub #336: fewer lanes than the leaf's eight cross the options
    /// struct on their own; eight cross nothing, or ride beside another
    /// option as the 8 the leaf reads 0 as, so a load at eight is today's.
    #[test]
    fn the_27bs_decode_lanes_cross_only_when_fewer_than_eight() {
        for lanes in 1..LANES {
            let options = load_options(None, None, RopeScaling::NONE, 0, PrefillAttention::Fp8, PrefillLinear::default(), lanes, Body27b::Nvfp4).expect("options");
            assert_eq!((options.decode_lanes, options.speculative_backend, options.vision_max_tokens), (lanes, 0, 0));
            assert!(options.residency.is_null() && options.draft_row_budget == 0 && options.mtp_expert_slots.is_null());
        }
        assert_eq!(load_options(None, None, RopeScaling::NONE, 0, PrefillAttention::Fp8, PrefillLinear::default(), LANES, Body27b::Nvfp4), None);
        let spec = Speculation::new(SpeculativeBackend::Dflash2, 7).unwrap();
        let eight = load_options(Some(spec), None, RopeScaling::NONE, 0, PrefillAttention::Fp8, PrefillLinear::default(), LANES, Body27b::Nvfp4).expect("options");
        assert_eq!(eight.decode_lanes, LANES);
        let two = load_options(Some(spec), None, RopeScaling::NONE, 0, PrefillAttention::Fp8, PrefillLinear::default(), 2, Body27b::Nvfp4).expect("options");
        assert_eq!((two.decode_lanes, two.draft_tokens), (2, 7));
    }

    /// GitHub #847: the options name an NVFP4 file's activation scales as its
    /// bind read them -- every layer's pair, gate/up's then down's, their bits
    /// and their order -- and a trellis file's none.
    #[test]
    fn the_options_carry_each_layers_activation_scales_in_order() {
        let scales = [[f32::from_bits(0x3AD6_DB6E), f32::from_bits(0x3BF5_5556)], [0.25, 3.0], [1e-3, 7.5]];
        let base = flash_next_options(3, std::ptr::null_mut(), None, RopeScaling::NONE, None, None);
        let named = with_activation_scales(base, &scales);
        assert_eq!(named.nvfp4_activation_scale_layers, 3);
        let read = unsafe { std::slice::from_raw_parts(named.nvfp4_activation_scales, 6) };
        let bits: Vec<u32> = read.iter().map(|v| v.to_bits()).collect();
        assert_eq!(bits, [0x3AD6_DB6E, 0x3BF5_5556, 0.25f32.to_bits(), 3.0f32.to_bits(), 1e-3f32.to_bits(), 7.5f32.to_bits()]);
        let none = with_activation_scales(base, &[]);
        assert!(none.nvfp4_activation_scales.is_null() && none.nvfp4_activation_scale_layers == 0);
        assert!(base.nvfp4_activation_scales.is_null() && base.nvfp4_activation_scale_layers == 0, "none before the bind's");
    }

    #[test]
    fn the_options_mirror_is_the_leaf_structs_size() {
        // uint32 size, int32 backend, uint32 draft_tokens, uint32
        // vision_max_tokens, (GitHub #243) uint64 pool bytes — which the four
        // uint32s above align for free — (GitHub #227) four float rope
        // scalars, the uint32 vision item bound and (GitHub #275) the uint32
        // text readout's keys, which fill what was the struct's padding --
        // so the size did not move (ADR 0041 records why that is accepted).
        // GitHub #302: then the uint32 decode lanes, padding, and the
        // residency pointer; GitHub #307: the uint32 draft row budget,
        // padding, and the MTP head's slot table pointer.
        // GitHub #335: then the uint32 prefill attention precision, padded
        // to the pointer's alignment.
        // GitHub #414: then the uint32 vision residency, in that padding, so
        // the size did not move again.
        // GitHub #505: then the uint32 prefill linear, appended at the end and
        // padded to the pointer's alignment.
        // GitHub #576: then the uint32 draft rule, in that padding, and the
        // drafter's two float settings, appended at the end.
        // GitHub #689: then the shape rule's two uint32 thresholds.
        // GitHub #690: then the shape policy, its estimate window and its
        // four period ratios, six uint32.
        // GitHub #714: then the pool's device retained slots, a uint32,
        // padded to the pointer's alignment.
        // GitHub #715: then the cost table's twelve mixed entries, uint32,
        // in that padding and on, padded to the pointer's alignment.
        // Every field is pinned, the leaf's static_asserts the same list
        // (kernel/include/ignis_model.h, GitHub #762): an append into the
        // padding leaves the size as it was.
        // GitHub #812: then the drafter's geometry, a pointer.
        // GitHub #814: then the program layers its taps read, a pointer.
        // GitHub #829: then the draft vocabulary, a pointer and two uint32.
        // GitHub #833: then the MTP chain's three floats, and the padding.
        // GitHub #847: then the NVFP4 activation scales, a pointer and a
        // uint32, appended at the end and padded to the pointer's alignment.
        // GitHub #944: then the hyper-connection mixes' prompt activations, a
        // uint32 appended at the end, padded to the pointer's alignment.
        // GitHub #949: then the prompt rows' pairs, a uint32 appended at the
        // end, padded to the pointer's alignment.
        // GitHub #986: then the MTP chain's two floats past 8 rows and its rows,
        // in the padding and on.
        // GitHub #987: then the rows a verify call takes one launch from, a
        // uint32 appended at the end, padded to the pointer's alignment.
        // GitHub #1024: then what an exec of a prompt chunk's graph takes, a node
        // (in the padding) and past its nodes, a uint32 padded to the alignment.
        assert_eq!(std::mem::size_of::<ffi::IgnisModelLoadOptions>(), 304);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, verify_launch_from), 288);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, prefill_graph_node_bytes), 292);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, prefill_graph_margin_bytes), 296);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, prefill_attention_pairs), 272);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, mtp_chain_wide_cost), 276);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, mtp_chain_wide_row_cost), 280);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, mtp_chain_rows), 284);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, prefill_hc_activations), 264);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, nvfp4_activation_scales), 248);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, nvfp4_activation_scale_layers), 256);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, solo_narrow_tokens), 260);
        // GitHub #951: then the prompt chunk graphs' line, a uint32 in the padding.
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, prefill_graph_bytes), 268);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, mtp_chain_column_cost), 224);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, mtp_chain_step_cost), 228);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, mtp_chain_threshold), 232);
        // GitHub #880: then the prompt activations' uint32, in the padding.
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, prefill_dense_activations), 236);
        // GitHub #846: then the two slot tables' expert formats, uint32,
        // appended at the end and padded to the pointer's alignment.
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, expert_format), 240);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, mtp_expert_format), 244);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, draft_vocab), 208);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, draft_vocab_count), 216);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, draft_vocab_context), 220);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, dflash2), 192);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, dflash2_attention_inputs), 200);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, size), 0);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, speculative_backend), 4);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, draft_tokens), 8);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, vision_max_tokens), 12);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, vision_embedding_pool_bytes), 16);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, rope_scaling_factor), 24);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, rope_scaling_temperature), 28);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, rope_scaling_beta_fast), 32);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, rope_scaling_beta_slow), 36);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, vision_item_max_tokens), 40);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, attention_text_max_keys), 44);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, retained_device_slots), 136);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, shape_mixed_period_ratios), 140);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, shape_policy), 112);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, shape_estimate_rounds), 116);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, shape_period_ratios), 120);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, shape_enter_accepted), 104);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, shape_stay_accepted), 108);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, prefill_linear), 88);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, draft_rule), 92);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, drafter_temperature_factor), 96);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, drafter_top_p), 100);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, prefill_attention), 80);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, vision_residency), 84);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, decode_lanes), 48);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, residency), 56);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, draft_row_budget), 64);
        assert_eq!(std::mem::offset_of!(ffi::IgnisModelLoadOptions, mtp_expert_slots), 72);
        // uint64 x 3, then (GitHub #210) the six uint64 reservation lines,
        // (GitHub #302) the seventh, Flash-Next's activations, (GitHub #339)
        // the eighth, the trellis workspace, (GitHub #509) the ninth, the
        // dense prefill's buffer, (GitHub #650) the tenth, the TMA
        // descriptor slots, (GitHub #714) the eleventh, the mixed graphs, and (ADR 0062) the uint64 host-mapped bytes. The leaf pins the same sizes (kernel/include/ignis_model.h).
        assert_eq!(std::mem::size_of::<IgnisModelReservations>(), 88);
        assert_eq!(std::mem::offset_of!(IgnisModelReservations, trellis_workspace_bytes), 56);
        assert_eq!(std::mem::offset_of!(IgnisModelReservations, trellis_dense_bytes), 64);
        assert_eq!(std::mem::offset_of!(IgnisModelReservations, tma_descriptor_bytes), 72);
        assert_eq!(std::mem::offset_of!(IgnisModelReservations, mixed_graphs_bytes), 80);
        assert_eq!(std::mem::size_of::<IgnisModelStats>(), 120);
        assert_eq!(std::mem::offset_of!(IgnisModelStats, reserved), 24);
        assert_eq!(std::mem::offset_of!(IgnisModelStats, host_mapped_bytes), 112);
    }

    #[test]
    fn read_weight_divisor_decodes_the_trailing_fp32() {
        let shape = vec![128u64, 64];
        let geometry = ignis_artifact::block_scale_geometry(NumericFormat::Nvfp4, &shape)
            .expect("blockscale geometry");
        let mut payload = vec![0u8; geometry.encoded_bytes as usize];
        let divisor: f32 = 2.5;
        let offset = geometry.weight_divisor_offset as usize;
        payload[offset..offset + 4].copy_from_slice(&divisor.to_le_bytes());

        let objects = vec![ignis_artifact::fixture::FixtureObject::Tensor {
            name: "w/nvfp4",
            shape: shape.clone(),
            format: "NVFP4",
            layout: "blockscale-k16-m128x4-v1",
            offset: 0,
            bytes: geometry.encoded_bytes,
        }];
        let artifact =
            ignis_artifact::fixture::write_fixture(&objects, &payload, "weight-divisor")
                .expect("write fixture");
        let reader = Reader::open(&artifact.path).expect("open fixture");

        let got = read_weight_divisor(&reader, "w/nvfp4", &shape).expect("read divisor");
        assert_eq!(got, divisor);
    }
}
