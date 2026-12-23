//! The degenerate step ABI call (ADR 0009, GitHub #54, P1-18): embedding ->
//! final RMSNorm -> W8G32 output head -> argmax, with every decoder layer
//! skipped.
//!
//! Scope (P1-18): `skip_layers` is a test-only switch on the leaf's
//! `ignis_prefill` / `ignis_decode` (`kernel/include/ignis_step.h`) -- no
//! production caller sets it, since the GQA/GDN layer bodies do not exist
//! yet (P1-21 / #57, P1-22 / #58). The functions here always set it, so
//! their names say what they do: [`prefill_degenerate`] and
//! [`decode_degenerate_batch`] are for the acceptance test only.

#![cfg(feature = "cuda")]

use std::ffi::CStr;

use std::marker::PhantomData;

use crate::model_load::Model;
use crate::seq::{Seq, SeqPool, ffi::IgnisSeq};
use crate::types::TokenId;
use crate::vision::{Grid, VisionItemControl};

pub(crate) mod ffi {
    use std::os::raw::c_char;

    use crate::model_load::ffi::IgnisModel;
    use crate::seq::ffi::{IgnisSeq, IgnisSeqPool};

    /// 1:1 with `struct ignis_sampling_params` (ADR 0016's size-prefixed
    /// options struct, P3-03, GitHub #99). `size` must be
    /// `sizeof(struct ignis_sampling_params)`; the leaf rejects a size it
    /// does not recognize.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct IgnisSamplingParams {
        pub size: u32,
        pub greedy: i32,
        pub temperature: f32,
        pub top_k: i32,
        pub top_p: f32,
        pub presence_penalty: f32,
        pub frequency_penalty: f32,
        pub seed: u64,
        /// P5-04 (GitHub #153): read only by the verify round. The lane's
        /// remaining budget in tokens, this round's anchor included; 0 = none.
        pub remaining_tokens: u32,
        /// P5-04: entries in `stop_ids`; 0 with a null pointer means none.
        pub stop_id_count: u32,
        /// P5-04: caller-owned, valid for the call.
        pub stop_ids: *const i32,
        /// P6-06 (GitHub #242, ADR 0034): entries in `permitted_ids`; 0 with
        /// a null pointer is an unconstrained draw, bit for bit what this
        /// ABI did before the field existed.
        pub permitted_count: u32,
        /// P6-06: caller-owned, valid for the call. At most
        /// `IGNIS_MAX_PERMITTED_TOKENS` ids; the leaf drives every other
        /// column of this lane's logits out of reach before it samples, so
        /// the constraint composes with temperature, top-k and the seed
        /// instead of replacing them.
        pub permitted_ids: *const i32,
        /// GitHub #315 (ADR 0048): `</think>` while this lane's reasoning
        /// block is open, -1 otherwise. A successor that is one of
        /// `stop_ids` becomes this id while the block is open, on every
        /// path that assigns one, so with it set every entry point reads
        /// `stop_ids`.
        pub reasoning_close_id: i32,
        /// GitHub #1004: the temperature the probability a constrained lane
        /// reports beside its draw is read at, never the draw's own. 0 and
        /// 1 are the model's own share, the leaf's arithmetic before the
        /// field existed.
        pub permitted_temperature: f32,
        /// GitHub #1001: the token whose share of the permitted set and
        /// itself a prefill's constrained draw writes to
        /// `out_measured_share`; read only beside that pointer.
        pub measured_token: i32,
        /// GitHub #1001: where that share goes, or null: nothing read or
        /// written, the leaf as before. A decode round never reads it.
        pub out_measured_share: *mut f32,
    }

    /// `IGNIS_MAX_PERMITTED_TOKENS` (GitHub #242): the most ids one lane's
    /// permitted set may carry. Ten digits and a few forced literals is what
    /// a constrained decode needs, and the cap is what lets the set live in
    /// a fixed per-lane staging row; a larger set is refused, never
    /// truncated.
    pub const MAX_PERMITTED_TOKENS: usize = 32;

    /// 1:1 with `struct ignis_decode_options`, kept beside the kernel-free
    /// mirrors so its layout pin runs in the CPU suite.
    pub use crate::step_abi::{IgnisDecodeOptions, IgnisNgramRowsSource};

    /// 1:1 with `struct ignis_prefill_options` and the opaque
    /// `struct ignis_media_embedding` it points at, kept beside the
    /// kernel-free mirrors so the options' layout pin runs in the CPU suite.
    pub use crate::step_abi::{IgnisMediaEmbedding, IgnisPrefillOptions};

    /// 1:1 with `struct ignis_media_encode_input` (GitHub #178).
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct IgnisMediaEncodeInput {
        pub size: u32,
        pub grid_t: u32,
        pub grid_h: u32,
        pub grid_w: u32,
        pub patches: *const u16,
        pub position_ids: *const i32,
        pub cu_seqlens: *const i32,
        pub position_table_indices: *const i32,
        pub position_table_weights: *const f32,
    }

    /// `enum ignis_prefill_route`.
    pub const IGNIS_PREFILL_ROUTE_CHUNKED: i32 = 0;
    pub const IGNIS_PREFILL_ROUTE_PER_TOKEN: i32 = 1;

    /// `enum ignis_prefill_compute_policy`. `ENGINE_DEFAULT` leaves the
    /// route decision to the vendored dispatch's own per-projection token
    /// thresholds; `A16_ONLY` forces the pre-existing W8A16 path on every
    /// projection (P2-03, GitHub #85) so a test can compare the two routes
    /// on identical inputs.
    pub const IGNIS_PREFILL_COMPUTE_POLICY_ENGINE_DEFAULT: i32 = 0;
    pub const IGNIS_PREFILL_COMPUTE_POLICY_A16_ONLY: i32 = 1;

    // GitHub #711: the program's stats, laid out where the CPU suite pins them.
    pub use crate::step_abi::{IgnisProgramStats, IGNIS_MIXED_FALLBACK_REASONS, IGNIS_ROUND_MIXES, IGNIS_ROUND_SHAPES_MAX};
    pub use crate::step_abi::IgnisLaunchWait;
    pub use crate::step_abi::IgnisPrefillGraphStats;

    unsafe extern "C" {
        pub fn ignis_prefill(
            model: *mut IgnisModel,
            token_ids: *const i32,
            num_tokens: u64,
            start_position: u64,
            skip_layers: i32,
            sampling: *const IgnisSamplingParams,
            out_token_id: *mut i32,
            out_logits: *mut f32,
        ) -> i32;

        pub fn ignis_decode(
            model: *mut IgnisModel,
            token_ids: *const i32,
            batch_size: u64,
            skip_layers: i32,
            sampling: *const IgnisSamplingParams,
            out_token_ids: *mut i32,
            out_logits: *mut f32,
        ) -> i32;

        pub fn ignis_step_last_error() -> *const c_char;

        pub fn ignis_program_prefill(
            model: *mut IgnisModel,
            pool: *mut IgnisSeqPool,
            seq: *mut IgnisSeq,
            token_ids: *const i32,
            num_tokens: u64,
            start_position: u64,
            sampling: *const IgnisSamplingParams,
            options: *const IgnisPrefillOptions,
            out_logits: *mut f32,
        ) -> i32;

        pub fn ignis_program_decode(
            model: *mut IgnisModel,
            pool: *mut IgnisSeqPool,
            sequences: *const *mut IgnisSeq,
            batch_size: u64,
            sampling: *const IgnisSamplingParams,
            out_token_ids: *mut i32,
            options: *const IgnisDecodeOptions,
        ) -> i32;

        /// GitHub #820: a Flash-Next round whose n-gram rows the host gives
        /// when the round asks for them (`ignis_step.h`).
        pub fn ignis_program_decode_deferred(
            model: *mut IgnisModel,
            pool: *mut IgnisSeqPool,
            sequences: *const *mut IgnisSeq,
            batch_size: u64,
            sampling: *const IgnisSamplingParams,
            out_token_ids: *mut i32,
            options: *const IgnisDecodeOptions,
            rows: *const IgnisNgramRowsSource,
        ) -> i32;

        /// GitHub #837: a Flash-Next span whose n-gram rows the host gives
        /// when its first chunk asks for them (`ignis_step.h`).
        pub fn ignis_program_prefill_deferred(
            model: *mut IgnisModel,
            pool: *mut IgnisSeqPool,
            seq: *mut IgnisSeq,
            token_ids: *const i32,
            num_tokens: u64,
            start_position: u64,
            sampling: *const IgnisSamplingParams,
            options: *const IgnisPrefillOptions,
            out_logits: *mut f32,
            rows: *const IgnisNgramRowsSource,
        ) -> i32;

        /// GitHub #820: where a Flash-Next load's n-gram rows come from, and
        /// what its round graphs hold (`ignis_step.h`).
        pub fn ignis_flash_next_ngram_rows_in_ram(model: *mut IgnisModel, in_ram: i32) -> i32;
        pub fn ignis_flash_next_round_graphs(model: *const IgnisModel, out_flags: *mut u32) -> i32;
        /// GitHub #940: the routed experts' prefill route a Flash-Next
        /// program load chose (`ignis_step.h`).
        pub fn ignis_flash_next_moe_prefill_route(model: *const IgnisModel, out_route: *mut u32) -> i32;
        /// GitHub #944: the activations a Flash-Next program load's prompt
        /// chunks feed their 8-bit pieces (`ignis_step.h`).
        pub fn ignis_flash_next_prompt_routes(
            model: *const IgnisModel,
            out_dense: *mut u32,
            out_shared: *mut u32,
            out_hc: *mut u32,
        ) -> i32;
        /// GitHub #878: a Flash-Next program load's prompt chunk graphs
        /// (`ignis_step.h`).
        pub fn ignis_flash_next_prefill_graphs(model: *mut IgnisModel, on: i32, out: *mut IgnisPrefillGraphStats) -> i32;

        /// GitHub #586: a repair of `seq`'s pending token (`ignis_step.h`).
        pub fn ignis_program_repair(
            model: *mut IgnisModel,
            pool: *mut IgnisSeqPool,
            seq: *mut IgnisSeq,
            sampling: *const IgnisSamplingParams,
            permitted_mask: *const u64,
            permitted_mask_words: u64,
            out_token_id: *mut i32,
        ) -> i32;

        pub fn ignis_program_stats(
            model: *const IgnisModel,
            pool: *const IgnisSeqPool,
            out_stats: *mut IgnisProgramStats,
        ) -> i32;

        pub fn ignis_program_gpu_worked(model: *const IgnisModel) -> u64;

        pub fn ignis_program_launch_wait(model: *const IgnisModel, out: *mut IgnisLaunchWait);

        pub fn ignis_decode_graph_capture(
            model: *mut IgnisModel,
            pool: *mut IgnisSeqPool,
            out_capture_micros: *mut u64,
            out_ready_mask: *mut u32,
        ) -> i32;

        pub fn ignis_decode_graph_last_error() -> *const c_char;

        pub fn ignis_decode_graph_fail_mixed_capture(model: *mut IgnisModel, extended_lanes: u32, base_lanes: u32) -> i32;

        pub fn ignis_media_encode(
            model: *mut IgnisModel,
            input: *const IgnisMediaEncodeInput,
            out_embedding: *mut *mut IgnisMediaEmbedding,
        ) -> i32;

        pub fn ignis_media_embedding_columns(embedding: *const IgnisMediaEmbedding) -> u32;

        pub fn ignis_media_embedding_read(
            embedding: *const IgnisMediaEmbedding,
            out: *mut u16,
            out_bytes: u64,
        ) -> i32;

        pub fn ignis_media_embedding_place(
            model: *mut IgnisModel,
            columns: *const u16,
            columns_bytes: u64,
            out_embedding: *mut *mut IgnisMediaEmbedding,
        ) -> i32;

        pub fn ignis_media_embedding_release(embedding: *mut IgnisMediaEmbedding);

        pub fn ignis_media_last_error() -> *const c_char;
    }
}

/// Greedy sampling: bit-identical to argmax by the vendored sampler's own
/// contract (P3-03, GitHub #99), regardless of the (unread) fields below.
const GREEDY: ffi::IgnisSamplingParams = ffi::IgnisSamplingParams {
    size: std::mem::size_of::<ffi::IgnisSamplingParams>() as u32,
    greedy: 1,
    temperature: 0.0,
    top_k: 0,
    top_p: 1.0,
    presence_penalty: 0.0,
    frequency_penalty: 0.0,
    seed: 0,
    remaining_tokens: 0,
    stop_id_count: 0,
    stop_ids: std::ptr::null(),
    // GitHub #242: an unconstrained draw, which is what every caller of
    // this constant wants — the constraint is a decode-round parameter.
    permitted_count: 0,
    permitted_ids: std::ptr::null(),
    reasoning_close_id: -1,
    permitted_temperature: 1.0,
    measured_token: -1,
    out_measured_share: std::ptr::null_mut(),
};

/// A sequence's real sampling parameters for one program-layer call (P3-03,
/// GitHub #99) -- temperature, top-k (an ignis extension over the
/// OpenAI-compatible surface), top-p, presence/frequency penalties and a
/// seed. `top_k <= 0` or `>= 20` keeps the vendored sampler's own top-20
/// cap; `top_p >= 1.0` disables it. RNG is counter-based (keyed by `seed`
/// and the sequence's own logical position, not by which lane of a decode
/// round it occupies), so what a sequence generates depends only on its own
/// seed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: u64,
}

impl SamplingParams {
    /// `temperature <= 0` selects the leaf's greedy (argmax) branch, so
    /// every other field here is unread.
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 0,
        }
    }

    pub(crate) fn to_ffi(self) -> ffi::IgnisSamplingParams {
        ffi::IgnisSamplingParams {
            size: std::mem::size_of::<ffi::IgnisSamplingParams>() as u32,
            greedy: 0,
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            presence_penalty: self.presence_penalty,
            frequency_penalty: self.frequency_penalty,
            seed: self.seed,
            remaining_tokens: 0,
            stop_id_count: 0,
            stop_ids: std::ptr::null(),
            // GitHub #242: the permitted set rides the decode job, not the
            // sampling parameters a request carries — `step::decode_*`
            // fills it per round.
            permitted_count: 0,
            permitted_ids: std::ptr::null(),
            // GitHub #315: a lane's redirect rides `Redirect`, beside its
            // stop ids, not the sampling parameters a request carries.
            reasoning_close_id: -1,
            // GitHub #1004: and a set's temperature rides the set
            // (`LaneDraw`).
            permitted_temperature: 1.0,
            // GitHub #1001: and so does its measured token.
            measured_token: -1,
            out_measured_share: std::ptr::null_mut(),
        }
    }
}

/// One lane's inputs to a verify round (P5-04, GitHub #153): its sampling
/// settings, its remaining generation budget, its stop ids and the drafts
/// proposed for it -- the internal seam a fake drafter fills in tests and
/// the DFlash2 drafter fills from P5-05 on.
///
/// `remaining_tokens` counts the anchor this round emits, so the round
/// proposes at most `remaining_tokens - 1` drafts; 0 means no budget.
/// `drafts` holds at most the load's window; an empty slice proposes nothing
/// and the lane runs at extent 0, one committed token. The committed run is
/// cut at the first id in `stop_ids`, inclusive -- or, with the lane's
/// `reasoning_close` set (GitHub #315, ADR 0048), before an accepted draft
/// that is one, with `</think>` pending in its place.
#[derive(Debug, Clone, Copy)]
pub struct VerifyLane<'a> {
    pub sampling: SamplingParams,
    pub remaining_tokens: u32,
    pub stop_ids: &'a [i32],
    pub drafts: &'a [i32],
    /// `</think>` while the lane's reasoning block is open, -1 otherwise
    /// ([`Redirect::close_id`]).
    pub reasoning_close: i32,
}

impl<'a> VerifyLane<'a> {
    /// A greedy lane with no budget, no stop ids, no redirect and these
    /// drafts.
    pub fn greedy(drafts: &'a [i32]) -> Self {
        VerifyLane {
            sampling: SamplingParams::greedy(),
            remaining_tokens: 0,
            stop_ids: &[],
            drafts,
            reasoning_close: -1,
        }
    }
}

/// One draw's **reasoning redirect** (GitHub #315, ADR 0048): the lane's stop
/// ids, and the `</think>` id a stop id drawn while the lane's reasoning
/// block is open becomes. [`Redirect::NONE`] draws as the leaf always has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Redirect<'a> {
    /// The ids that end the lane's turn (its EOS).
    pub stop_ids: &'a [i32],
    /// `</think>` while the block is open as far as the caller knows, -1
    /// otherwise.
    pub close_id: i32,
}

impl Redirect<'_> {
    /// No redirect: the draw stands, whatever it is.
    pub const NONE: Redirect<'static> = Redirect {
        stop_ids: &[],
        close_id: -1,
    };

    /// `params` with this redirect armed. The ABI reads the stop ids'
    /// pointer only beside a nonzero count.
    fn arm(self, params: ffi::IgnisSamplingParams) -> ffi::IgnisSamplingParams {
        ffi::IgnisSamplingParams {
            stop_id_count: self.stop_ids.len() as u32,
            stop_ids: if self.stop_ids.is_empty() {
                std::ptr::null()
            } else {
                self.stop_ids.as_ptr()
            },
            reasoning_close_id: self.close_id,
            ..params
        }
    }
}

/// How one sequence's successor is drawn, by a prefill or a plain round:
/// under its sampling parameters, restricted to its permitted set (GitHub
/// #242; empty draws freely) and redirected by its [`Redirect`] (GitHub
/// #315).
#[derive(Debug, Clone, Copy)]
pub struct LaneDraw<'a> {
    pub sampling: SamplingParams,
    pub permitted: &'a [i32],
    pub redirect: Redirect<'a>,
    /// The temperature the probability the draw reports within `permitted`
    /// is read at (GitHub #1004), never the draw's own: 1 is the model's
    /// share, as the leaf always computed it.
    pub permitted_temperature: f32,
    /// The **measured token** (GitHub #1001): a constrained decode's "no
    /// value", whose share of `permitted` and itself a prefill's draw
    /// reports beside its own ([`SpanDraw::measured`]), whether or not
    /// `permitted` names it. Only a prefill's draw with a set reads it; a
    /// round refuses one.
    pub measured: Option<i32>,
}

impl LaneDraw<'_> {
    /// A free draw under `sampling`: no set, no redirect.
    pub fn free(sampling: SamplingParams) -> LaneDraw<'static> {
        LaneDraw {
            sampling,
            permitted: &[],
            redirect: Redirect::NONE,
            permitted_temperature: 1.0,
            measured: None,
        }
    }

    /// A round's lane: a measured token is refused, since only a prefill's
    /// draw reads one.
    fn to_ffi(self, what: &str) -> Result<ffi::IgnisSamplingParams, String> {
        if self.measured.is_some() {
            return Err(format!("{what}: a measured token is read by a prefill's draw alone"));
        }
        self.params(what)
    }

    fn params(self, what: &str) -> Result<ffi::IgnisSamplingParams, String> {
        Ok(ffi::IgnisSamplingParams {
            permitted_temperature: self.permitted_temperature,
            ..self.redirect.arm(permitted_params(what, self.sampling, self.permitted)?)
        })
    }

    /// A prefill's draw (GitHub #1001): its measured token, when it has one
    /// and a set, is armed to write its share into `share`, which the leaf
    /// fills during the call. Whether it was armed.
    fn to_prefill_ffi(self, what: &str, share: &mut f32) -> Result<(ffi::IgnisSamplingParams, bool), String> {
        let measured = self.measured.filter(|_| !self.permitted.is_empty());
        let params = self.params(what)?;
        Ok(match measured {
            None => (params, false),
            Some(token) => (ffi::IgnisSamplingParams { measured_token: token, out_measured_share: share, ..params }, true),
        })
    }
}

/// What a prefill's own draw reports (GitHub #242, #315): the token itself
/// is the sequence's pending one, which the next round emits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpanDraw {
    /// The draw's probability within its permitted set, 0 without one.
    pub probability: f32,
    /// The share its measured token held (GitHub #1001,
    /// [`LaneDraw::measured`]), `None` when it measured none.
    pub measured: Option<f32>,
    /// Whether the leaf redirected it: the pending token is the redirect's
    /// `</think>` in place of a stop id the span drew.
    pub redirected: bool,
}

/// One lane's result from a plain round ([`decode_program_round`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoundDraw {
    /// The token the round emitted: the one the previous call drew.
    pub token: i32,
    /// The probability of the token this round **drew** within the lane's
    /// permitted set, 0 without one -- it belongs to the token the next
    /// round emits.
    pub probability: f32,
    /// Whether this round's draw was redirected: the next round emits the
    /// redirect's `</think>` first.
    pub redirected: bool,
}

/// Device footprint and most-recent-step telemetry from the real program.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProgramStats {
    pub vram_bytes: u64,
    pub last_step_micros: u64,
    pub kernel_count: u64,
    /// `cudaGraphLaunch` calls the most recent [`decode_program_batch`] /
    /// [`decode_program_batch_sampled`] call made (P3-05, GitHub #102): 1 if
    /// it replayed a captured decode graph, 0 if it ran the eager per-lane
    /// loop.
    pub graph_launches: u64,
    /// Bit `w - 1` set when a decode graph for exact batch width `w`
    /// (1..=8) is captured and replayable (P3-05, GitHub #102) -- see
    /// [`capture_decode_graphs`].
    pub decode_graph_ready_mask: u32,
    /// The same for the verify graphs at the load's draft window (P5-04,
    /// GitHub #153): captured by [`capture_decode_graphs`] on a load with a
    /// window, 0 without one.
    pub verify_graph_ready_mask: u32,
    /// Entry `w - 1`: the node count of the 27B's decode graph for exact
    /// batch width `w`, as captured (GitHub #572: a route that takes another's
    /// place in a round leaves it as it was); 0 for a width with no graph and
    /// on Flash-Next, which captures its own.
    pub decode_graph_nodes: [u32; 8],
    /// The same for the verify graphs.
    pub verify_graph_nodes: [u32; 8],
    /// Entry `w - 1`: how many of the nodes of the decode graph for width `w`
    /// are copies (GitHub #677: a copy-free round copies neither a residual
    /// nor a GDN layer's q, k and v, `kernel/src/decode_graph_copies.h`); 0
    /// where [`ProgramStats::decode_graph_nodes`] is.
    pub decode_graph_copy_nodes: [u32; 8],
    /// GitHub #676: the verify rounds of this load that returned with their
    /// fold in flight -- the commit's device work still on the stream, every
    /// later leaf call ordered behind it. Only a DFlash2 load's rounds do,
    /// from its first [`capture_decode_graphs`] on, unless that capture read
    /// `IGNIS_DEFER_VERIFY=0`; 0 on every other load.
    pub verify_folds_in_flight: u64,
    /// GitHub #676: bit `w - 1` set when the DFlash2 drafter's append after a
    /// verify round's commit replays a graph captured by
    /// [`capture_decode_graphs`] at exact width `w`; 0 under
    /// `IGNIS_DEFER_VERIFY=0` and on every other load.
    pub drafter_append_graph_ready_mask: u32,
    /// The same for the verify graphs (GitHub #680: a copy-free verify round
    /// copies no residual; its drafter's copies stay); 0 where
    /// [`ProgramStats::verify_graph_nodes`] is.
    pub verify_graph_copy_nodes: [u32; 8],
    /// GitHub #681: where the 27B's GDN layers run their gating in the decode
    /// and verify rounds, as the latest [`capture_decode_graphs`] decided it
    /// from the card and `IGNIS_GDN_GATING` (`kernel/src/gdn_gating_home.h`):
    /// 0 on the round's chain, as before (also before a load's first capture
    /// and on Flash-Next), 1 on a branch of the graph beside the input
    /// projection.
    pub gdn_gating: u32,
    /// GitHub #686 (spec #684): how many of [`ProgramStats::round_shapes`]
    /// the load built: 1 on a 27B load with a draft window (its base shape),
    /// GitHub #687 2 on a DFlash2 load past 7 drafts (and its extended
    /// shape), 0 on one without and on Flash-Next, which keeps its own verify
    /// round.
    pub round_shape_count: u32,
    /// Each round shape's verify round, the base shape first; the entries
    /// past [`ProgramStats::round_shape_count`] are zero. See
    /// [`ProgramStats::shapes`].
    pub round_shapes: [RoundShapeStats; ffi::IGNIS_ROUND_SHAPES_MAX],
    /// GitHub #713 (spec #711): entry `m` the node count of mix `m`'s verify
    /// graph and of its drafter append graph, the mixes in the order
    /// (1,1)..(1,6), (2,1)..(2,4), (3,1), (3,2) of `w` extended lanes beside `n`
    /// base lanes, as the latest [`capture_decode_graphs`] made them where it
    /// asked for them (the shape policy `mixed`, or `IGNIS_MIXED_ROUNDS=1`;
    /// GitHub #714: every mix the load holds); 0 for a mix with no graph.
    pub mixed_verify_graph_nodes: [u32; ffi::IGNIS_ROUND_MIXES],
    pub mixed_append_graph_nodes: [u32; ffi::IGNIS_ROUND_MIXES],
    /// GitHub #714 (spec #711): whether the latest [`capture_decode_graphs`]
    /// asked for the mixed graphs (the shape policy `mixed`, or
    /// `IGNIS_MIXED_ROUNDS=1`).
    pub mixed_graphs_asked: bool,
    /// Bit `m` set for a mix whose graphs that capture tried and could not
    /// make: the mix has neither its verify nor its append graph.
    pub mixed_graph_failed_mask: u32,
    /// Entry `m` the device memory mix `m`'s graphs took, the free memory
    /// before its capture less after it; 0 for a mix with no graph. A capture
    /// after another in one process may read less, where the driver reuses
    /// what the earlier graphs left it.
    pub mixed_graph_bytes: [u64; ffi::IGNIS_ROUND_MIXES],
    /// The rounds at a mix with no graph, after a capture that asked for
    /// them, that ran at the uniform round shape `aggregate` would choose,
    /// by [`MixedFallback`].
    pub mixed_fallback_rounds: [u64; ffi::IGNIS_MIXED_FALLBACK_REASONS],
    /// GitHub #718 (spec #711): entry `m` the root nodes and the memset nodes
    /// of mix `m`'s verify graph and of its drafter append graph, as the
    /// latest [`capture_decode_graphs`] made them: one root and no memset
    /// node each under the mixed graph's build (`IGNIS_MIXED_GRAPH_BUILD`
    /// unset or `1`), on every KV cache format (GitHub #711: a BF16 cache's
    /// attention workspace zeroed by a kernel); 0 for a mix with no graph.
    pub mixed_verify_graph_roots: [u32; ffi::IGNIS_ROUND_MIXES],
    pub mixed_verify_graph_memset_nodes: [u32; ffi::IGNIS_ROUND_MIXES],
    pub mixed_append_graph_roots: [u32; ffi::IGNIS_ROUND_MIXES],
    pub mixed_append_graph_memset_nodes: [u32; ffi::IGNIS_ROUND_MIXES],
    /// GitHub #719 (spec #711): entry `m` the mixed rounds mix `m` has run on
    /// the load, from its graph or eagerly (the seam's forced rounds); a round
    /// at a mix with no graph that ran at the uniform choice is in
    /// [`ProgramStats::mixed_fallback_rounds`], not here.
    pub mixed_rounds: [u64; ffi::IGNIS_ROUND_MIXES],
}

/// GitHub #714 (spec #711): why a round at a mix ran at the uniform choice,
/// the index of [`ProgramStats::mixed_fallback_rounds`]
/// (`enum ignis_mixed_fallback`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixedFallback {
    /// The capture tried the mix's graphs and failed.
    CaptureFailed = 0,
    /// The capture made no graph of the mix: the load's lanes or its pool's
    /// GDN slots do not hold it.
    NotCaptured = 1,
}

impl ProgramStats {
    /// The round shapes the load built, the base shape first.
    pub fn shapes(&self) -> &[RoundShapeStats] {
        &self.round_shapes[..(self.round_shape_count as usize).min(self.round_shapes.len())]
    }
}

/// GitHub #686 (spec #684): one round shape's verify round in
/// [`ProgramStats`]: the fields of its own that [`ProgramStats`] reports for
/// the base shape, the shape a load with one shape runs every verify round at.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RoundShapeStats {
    /// The shape's draft window: a round at it is `window + 1` columns a lane.
    pub window: u32,
    /// Bit `w - 1` set when the shape's verify graph for exact width `w` is
    /// captured and replayable.
    pub verify_graph_ready_mask: u32,
    /// The shape's own device buffers: its verify substrate and its drafter
    /// round buffers. GitHub #687: an extended shape holds the base shape's
    /// and none of its own, so 0.
    pub vram_bytes: u64,
    /// Entry `w - 1`: the node count of the shape's verify graph for width
    /// `w`, and how many of them are copies; 0 for a width with no graph.
    pub verify_graph_nodes: [u32; 8],
    pub verify_graph_copy_nodes: [u32; 8],
    /// Bit `w - 1` set when the drafter's append after a round at the shape
    /// replays a graph at exact width `w`.
    pub drafter_append_graph_ready_mask: u32,
    /// The rounds at the shape that returned with their fold in flight.
    pub verify_folds_in_flight: u64,
    /// GitHub #687: the most lanes a round at the shape runs, the widths its
    /// graphs are captured at (`1..=lanes`; a clear bit of
    /// [`RoundShapeStats::verify_graph_ready_mask`] among them is a width
    /// whose capture failed, whose rounds run eagerly).
    pub lanes: u32,
    /// GitHub #687: the verify rounds run at the shape, and how many of them
    /// ran eagerly, with no graph.
    pub verify_rounds: u64,
    pub eager_verify_rounds: u64,
    /// GitHub #712: entry `w - 1` the node count of the drafter's append
    /// graph after a round at the shape at width `w`; 0 for a width with no
    /// append graph.
    pub drafter_append_graph_nodes: [u32; 8],
}

impl RoundShapeStats {
    /// GitHub #687: the widths `1..=lanes` the shape serves whose verify graph
    /// was not captured, so whose rounds run eagerly: none on a capture that
    /// reached every width.
    pub fn widths_without_a_graph(&self) -> Vec<u32> {
        Self::widths_outside(self.verify_graph_ready_mask, self.lanes)
    }

    /// The same for the drafter's append after a round at the shape
    /// ([`RoundShapeStats::drafter_append_graph_ready_mask`]): every width
    /// on a load that captures no append graph at all.
    pub fn widths_without_an_append_graph(&self) -> Vec<u32> {
        Self::widths_outside(self.drafter_append_graph_ready_mask, self.lanes)
    }

    fn widths_outside(mask: u32, lanes: u32) -> Vec<u32> {
        (1..=lanes.min(8)).filter(|&width| mask & (1 << (width - 1)) == 0).collect()
    }
}

/// The result of [`capture_decode_graphs`]: how long capture took and which
/// exact batch widths (1..=8, bit `w - 1`) ended up with a replayable graph.
/// A width whose bit is clear always falls back to the eager per-lane loop
/// (P3-05, GitHub #102, ADR 0019: a capture failure degrades performance and
/// never refuses service) -- [`last_decode_graph_error`] names the most
/// recent one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecodeGraphCapture {
    pub capture_micros: u64,
    pub ready_mask: u32,
}

impl DecodeGraphCapture {
    /// Whether exact batch width `width` (1..=8) has a replayable graph.
    pub fn is_ready(&self, width: u32) -> bool {
        (1..=8).contains(&width) && (self.ready_mask & (1 << (width - 1))) != 0
    }

    /// How many of the 8 exact widths captured successfully.
    pub fn ready_count(&self) -> u32 {
        self.ready_mask.count_ones()
    }
}

fn last_error() -> String {
    let message = unsafe { CStr::from_ptr(ffi::ignis_step_last_error()) };
    message.to_string_lossy().into_owned()
}

/// The message from the most recent width whose capture failed inside the
/// latest [`capture_decode_graphs`] call (P3-05, GitHub #102) -- its own
/// channel, separate from the program-layer error [`last_error`] reads.
pub fn last_decode_graph_error() -> String {
    let message = unsafe { CStr::from_ptr(ffi::ignis_decode_graph_last_error()) };
    message.to_string_lossy().into_owned()
}

/// GitHub #714 (spec #711) -- test-only, the seam a test fails one mix's
/// capture by: the next [`capture_decode_graphs`] that asks for the mixed
/// graphs fails the mix of `extended_lanes` beside `base_lanes` where it
/// would capture it, as a capture CUDA refused would, and then forgets it.
/// A pair that is no mix clears the fault.
pub fn fail_mixed_capture(model: &Model, extended_lanes: u32, base_lanes: u32) -> Result<(), String> {
    let rc = unsafe { ffi::ignis_decode_graph_fail_mixed_capture(model.handle(), extended_lanes, base_lanes) };
    if rc != 0 {
        return Err(last_decode_graph_error());
    }
    Ok(())
}

/// Captures one CUDA graph per exact decode batch width 1..=8 (P3-05,
/// GitHub #102, ADR 0019). Call after `pool` is created and before any
/// concurrent [`decode_program_batch`] / [`decode_program_batch_sampled`]
/// call -- capture is not thread-safe with replay. Every width is attempted
/// independently: a capture failure never fails this call (the leaf never
/// fails model availability over one), and [`DecodeGraphCapture::ready_mask`]
/// reports which widths actually got a graph -- a width whose bit is clear
/// always runs the eager per-lane loop, exactly as it did before this call.
/// The one `Err` is a measurement switch read at capture with a value it
/// does not know (`IGNIS_ROUND_TIMING`, GitHub #674;
/// `IGNIS_DECODE_GRAPH_COPIES`, GitHub #677, #680; `IGNIS_DEFER_VERIFY`, GitHub
/// #676; `IGNIS_GDN_GATING`, GitHub #681; `IGNIS_EXTENDED_ATTENTION` on a
/// load with an extended round shape, GitHub #688, and `IGNIS_EXTENDED_ONE_PASS`
/// on the same loads, GitHub #778), named in the message.
///
/// Called again on the same load and pool, it replaces every graph the
/// earlier call captured: how a test flips such a switch in one process
/// (`crates/core/tests/round_identity_gpu.rs`).
pub fn capture_decode_graphs(model: &Model, pool: &SeqPool) -> Result<DecodeGraphCapture, String> {
    let mut capture_micros: u64 = 0;
    let mut ready_mask: u32 = 0;
    let rc = unsafe {
        ffi::ignis_decode_graph_capture(
            model.handle(),
            pool.handle(),
            &mut capture_micros,
            &mut ready_mask,
        )
    };
    if rc != 0 {
        // The capture's own channel, where the leaf says why it refused.
        return Err(last_decode_graph_error());
    }
    Ok(DecodeGraphCapture {
        capture_micros,
        ready_mask,
    })
}

/// GitHub #820: tells a Flash-Next load whether every n-gram row its rounds
/// read comes from RAM (its table holds the whole of it,
/// [`crate::ngram_table::NgramTable::is_whole`]), before
/// [`capture_decode_graphs`]: such a load's round graphs leave the n-gram
/// gate out and stage their rows before the launch, since the gate pays only
/// where rows are read from disk. A load never told holds the gate.
pub fn flash_next_ngram_rows_in_ram(model: &Model, in_ram: bool) -> Result<(), String> {
    let rc = unsafe { ffi::ignis_flash_next_ngram_rows_in_ram(model.handle(), i32::from(in_ram)) };
    if rc != 0 {
        return Err(last_error());
    }
    Ok(())
}

/// What a Flash-Next load's round graphs hold, as its latest
/// [`capture_decode_graphs`] made them (GitHub #820).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RoundGraphs {
    /// The plain rounds' graphs hold the n-gram gate.
    pub gate: bool,
    /// And hand their draws back through mapped memory.
    pub hand_back: bool,
    /// A verify round's passes hold the gate.
    pub verify_gate: bool,
    /// And its pass and commit hand back.
    pub verify_hand_back: bool,
}

pub fn flash_next_round_graphs(model: &Model) -> Result<RoundGraphs, String> {
    let mut flags = 0u32;
    let rc = unsafe { ffi::ignis_flash_next_round_graphs(model.handle(), &mut flags) };
    if rc != 0 {
        return Err(last_error());
    }
    // The bits of ignis_step.h's IGNIS_ROUND_GRAPHS_*.
    Ok(RoundGraphs {
        gate: flags & 1 != 0,
        hand_back: flags & 2 != 0,
        verify_gate: flags & 4 != 0,
        verify_hand_back: flags & 8 != 0,
    })
}

/// GitHub #940: the prefill route a Flash-Next program load's routed experts
/// read a prompt chunk with, `crate::moe::PREFILL_*` (`ignis_step.h`).
pub fn flash_next_moe_prefill_route(model: &Model) -> Result<u32, String> {
    let mut route = 0u32;
    let rc = unsafe { ffi::ignis_flash_next_moe_prefill_route(model.handle(), &mut route) };
    if rc != 0 {
        return Err(last_error());
    }
    Ok(route)
}

/// GitHub #944: the activations a Flash-Next program load's prompt chunks
/// feed their dense FP8 matrices, the shared expert and the hyper-connection
/// mixes, as the leaf decided them from the load's options, the measurement
/// switches and the card: `bf16`, `fp8` or `int8` each, in that order.
pub fn flash_next_prompt_routes(model: &Model) -> Result<[&'static str; 3], String> {
    let (mut dense, mut shared, mut hc) = (0u32, 0u32, 0u32);
    let rc = unsafe { ffi::ignis_flash_next_prompt_routes(model.handle(), &mut dense, &mut shared, &mut hc) };
    if rc != 0 {
        return Err(last_error());
    }
    let name = |code: u32| match code {
        1 => Ok("fp8"),
        2 => Ok("int8"),
        0 => Ok("bf16"),
        other => Err(format!("ignis_flash_next_prompt_routes: unknown route {other}")),
    };
    Ok([name(dense)?, name(shared)?, name(hc)?])
}

/// What a Flash-Next program load's prompt chunk graphs did since the load
/// (GitHub #878, `kernel/src/flash_next/prefill_graph.h`): a chunk with no
/// media, no rope delta and no drafter taps runs its forward as one graph
/// from a kept exec of its shape, the one readied for it while the card ran
/// the chunk before it (GitHub #951) or one its capture updates in place.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PrefillGraphs {
    /// Whether the load's chunks of those shapes run as graphs.
    pub on: bool,
    /// The shapes kept, one exec each.
    pub slots: u32,
    /// Chunks whose forward ran as a graph, and (GitHub #951) eagerly: not
    /// of a graphed shape, their graph failed, or the graphs are off.
    pub graphed: u64,
    pub eager: u64,
    /// Execs instantiated, and updated in place from a chunk's capture.
    pub instantiated: u64,
    pub updated: u64,
    /// Chunks whose graph failed and that ran eagerly, after which the
    /// load's chunks run eagerly; and why the first one failed.
    pub failed: u64,
    pub off_reason: String,
    /// The device memory the kept execs take (GitHub #951: estimated, their
    /// nodes at the most a node took), and the most the execs took of the
    /// card: what the driver took for them, which it keeps for later execs,
    /// or the kept ones' at once if more.
    pub exec_bytes: u64,
    pub peak_exec_bytes: u64,
    /// The host's time capturing, updating and instantiating, before a
    /// chunk's launch.
    pub capture: std::time::Duration,
    pub update: std::time::Duration,
    pub instantiate: std::time::Duration,
    /// GitHub #951: chunks launched from an exec readied ahead, with no
    /// capture of their own; execs readied that the next call did not
    /// launch; and the host's time readying them, beside the card's work.
    pub ahead: u64,
    pub ahead_missed: u64,
    pub ahead_time: std::time::Duration,
    /// Checking: chunks whose own capture was held to the exec readied for
    /// them, and those that differed from it.
    pub ahead_checked: u64,
    pub ahead_mismatched: u64,
}

/// How [`flash_next_prefill_graphs`] leaves the graphs after reading them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillGraphsSwitch {
    /// As they are.
    Leave,
    /// On (forgetting a failure), or off.
    On(bool),
    /// GitHub #951, a test's: on, each exec readied ahead held to the
    /// chunk's own capture, node for node.
    Checking,
    /// GitHub #961, a test's: on, each graph's launch returning only once
    /// the card has run it, as a launch under a profiler may wait.
    LaunchWaits,
}

impl From<Option<bool>> for PrefillGraphsSwitch {
    fn from(on: Option<bool>) -> Self {
        on.map_or(Self::Leave, Self::On)
    }
}

/// [`PrefillGraphs`] of `model`, then the switch: `Some(true)` turns the
/// graphs on (forgetting a failure), `Some(false)` off, `None` leaves them,
/// [`PrefillGraphsSwitch::Checking`] turns them on checking. The 27B is
/// refused.
pub fn flash_next_prefill_graphs(model: &Model, on: impl Into<PrefillGraphsSwitch>) -> Result<PrefillGraphs, String> {
    let mut out = ffi::IgnisPrefillGraphStats::default();
    let switch = match on.into() {
        PrefillGraphsSwitch::Leave => -1,
        PrefillGraphsSwitch::On(on) => i32::from(on),
        PrefillGraphsSwitch::Checking => 2,
        PrefillGraphsSwitch::LaunchWaits => 3,
    };
    let rc = unsafe { ffi::ignis_flash_next_prefill_graphs(model.handle(), switch, &mut out) };
    if rc != 0 {
        return Err(last_error());
    }
    let reason = out.off_reason.iter().position(|&b| b == 0).map_or(&out.off_reason[..], |end| &out.off_reason[..end]);
    let ns = std::time::Duration::from_nanos;
    Ok(PrefillGraphs {
        on: out.on != 0,
        slots: out.slots,
        graphed: out.graphed,
        eager: out.eager,
        instantiated: out.instantiated,
        updated: out.updated,
        failed: out.failed,
        off_reason: String::from_utf8_lossy(reason).into_owned(),
        exec_bytes: out.exec_bytes,
        peak_exec_bytes: out.peak_exec_bytes,
        capture: ns(out.capture_nanos),
        update: ns(out.update_nanos),
        instantiate: ns(out.instantiate_nanos),
        ahead: out.ahead,
        ahead_missed: out.ahead_missed,
        ahead_time: ns(out.ahead_nanos),
        ahead_checked: out.ahead_checked,
        ahead_mismatched: out.ahead_mismatched,
    })
}

/// Runs the degenerate program (GitHub #54) over a token span for one
/// sequence: embedding -> final RMSNorm -> output head -> argmax, with
/// every decoder layer skipped. Returns the last position's argmax token
/// id. `out_logits`, if `Some`, is filled with that position's full
/// vocab-length logits (promoted from the leaf's BF16 storage) -- the
/// caller sizes it to the model's vocab (`ModelConfig::qwen38_27b().vocab`).
///
/// Test-only (`skip_layers` is hardcoded here): no production caller exists
/// until P1-21 / P1-22 (#57 / #58) land the GQA/GDN layer bodies.
pub fn prefill_degenerate(
    model: &Model,
    token_ids: &[i32],
    start_position: u64,
    out_logits: Option<&mut [f32]>,
) -> Result<i32, String> {
    let mut out_token_id: i32 = -1;
    let logits_ptr = match out_logits {
        Some(buf) => buf.as_mut_ptr(),
        None => std::ptr::null_mut(),
    };
    let rc = unsafe {
        ffi::ignis_prefill(
            model.handle(),
            token_ids.as_ptr(),
            token_ids.len() as u64,
            start_position,
            1, // skip_layers: test-only (GitHub #54)
            &GREEDY,
            &mut out_token_id,
            logits_ptr,
        )
    };
    if rc != 0 {
        return Err(last_error());
    }
    Ok(out_token_id)
}

/// Runs the degenerate program (GitHub #54) once per token id in
/// `token_ids` (batch decode: one id per sequence, no cross-token state --
/// the leaf's `ignis_decode`). Returns one argmax token id per input.
/// `out_logits`, if `Some`, must be exactly `token_ids.len() * vocab`
/// entries long; sequence `i`'s logits land at `out_logits[i * vocab ..
/// (i + 1) * vocab]`.
///
/// Test-only (`skip_layers` is hardcoded here): see [`prefill_degenerate`].
pub fn decode_degenerate_batch(
    model: &Model,
    token_ids: &[i32],
    out_logits: Option<&mut [f32]>,
) -> Result<Vec<i32>, String> {
    let mut out_token_ids = vec![-1i32; token_ids.len()];
    let logits_ptr = match out_logits {
        Some(buf) => buf.as_mut_ptr(),
        None => std::ptr::null_mut(),
    };
    let rc = unsafe {
        ffi::ignis_decode(
            model.handle(),
            token_ids.as_ptr(),
            token_ids.len() as u64,
            1, // skip_layers: test-only (GitHub #54)
            &GREEDY,
            out_token_ids.as_mut_ptr(),
            logits_ptr,
        )
    };
    if rc != 0 {
        return Err(last_error());
    }
    Ok(out_token_ids)
}

/// Which internal path [`prefill_program_with_route`] takes over a span's
/// chunks (`enum ignis_prefill_route`, ADR 0016, P2-02, GitHub #84).
/// [`prefill_program`] always uses [`PrefillRoute::Chunked`] (`NULL`
/// options, the production default); [`PrefillRoute::PerToken`] is
/// test-only, the self-oracle for the chunk loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillRoute {
    Chunked,
    PerToken,
}

/// The compute policy passed through the prefill options (`enum
/// ignis_prefill_compute_policy`, ADR 0016, P2-03, GitHub #85).
///
/// [`ComputePolicy::EngineDefault`] (the production default, what `NULL`
/// options select) leaves the route decision to the vendored dispatch's
/// own per-projection token thresholds -- no engine-introduced threshold.
/// [`ComputePolicy::A16Only`] forces the pre-existing W8A16 path on every
/// projection, so a test can compare both routes on identical inputs and
/// confirm the A4 route's divisors are the only thing that changed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputePolicy {
    EngineDefault,
    A16Only,
}

impl PrefillRoute {
    fn to_options(self, policy: ComputePolicy) -> ffi::IgnisPrefillOptions {
        let route = match self {
            PrefillRoute::Chunked => ffi::IGNIS_PREFILL_ROUTE_CHUNKED,
            PrefillRoute::PerToken => ffi::IGNIS_PREFILL_ROUTE_PER_TOKEN,
        };
        let compute_policy = match policy {
            ComputePolicy::EngineDefault => {
                ffi::IGNIS_PREFILL_COMPUTE_POLICY_ENGINE_DEFAULT
            }
            ComputePolicy::A16Only => ffi::IGNIS_PREFILL_COMPUTE_POLICY_A16_ONLY,
        };
        ffi::IgnisPrefillOptions {
            size: std::mem::size_of::<ffi::IgnisPrefillOptions>() as u32,
            route,
            compute_policy,
            mrope_positions: std::ptr::null(),
            rope_delta: 0,
            media_column_count: 0,
            media: std::ptr::null(),
            media_scatter_indices: std::ptr::null(),
            media_first_column: 0,
            out_permitted_prob: std::ptr::null_mut(),
            attention_gqa_ordinal: -1,
            attention_query_head: 0,
            attention_key_begin: 0,
            attention_key_count: 0,
            out_attention_scores: std::ptr::null_mut(),
            out_attention_read: std::ptr::null_mut(),
            attention_set_count: 0,
            attention_set_gqa_ordinals: std::ptr::null(),
            attention_set_query_heads: std::ptr::null(),
            attention_excluded_count: 0,
            attention_excluded: std::ptr::null(),
            out_attention_set_argmax: std::ptr::null_mut(),
            attention_grid_cols: 0,
            out_attention_set_peak: std::ptr::null_mut(),
            out_attention_set_neighbours: std::ptr::null_mut(),
            out_span_logits: std::ptr::null_mut(),
            out_attention_set_rows: std::ptr::null_mut(),
            ngram_rows: std::ptr::null(),
            out_reasoning_redirected: std::ptr::null_mut(),
            drafter_floor: 0,
            next_prompt_token: -1,
            keeps_draw: 0,
            keeps_scores: 0,
            out_span_hidden: std::ptr::null_mut(),
            mrope_previous: std::ptr::null(),
            next_span_tokens: 0,
        }
    }
}

/// The C field's value for a span's next prompt token (GitHub #519): the id,
/// or -1 on the prompt's last span. An id past `i32` names no vocabulary
/// entry; it is refused here rather than wrapped into one.
fn next_prompt_token_field(what: &str, next_prompt_token: Option<TokenId>) -> Result<i32, String> {
    match next_prompt_token {
        None => Ok(-1),
        Some(token) => {
            i32::try_from(token).map_err(|_| format!("{what}: next prompt token {token} is no vocabulary id"))
        }
    }
}

/// Prefill one span through the complete 64-layer program, via the
/// production chunked route (`NULL` options -- ADR 0016, P2-02, GitHub
/// #84): the leaf cuts the span into `ignis_model_load`'s
/// `prefill_chunk_tokens`-wide chunks internally, the caller never needs to
/// know the chunk width. The sequence's KV pages, GDN slot, conv taps and
/// position land exactly where the per-token route would have left them.
///
/// `out_logits`, if `Some`, is filled with the span's *last* position's full
/// vocab-length logits (promoted from the leaf's BF16 storage) -- the same
/// position whose argmax becomes the successor the next
/// [`decode_program_batch`] round emits. Debug-only (GitHub #72: confirming
/// a near-tie argmax flip on the canary suite needs the real logits, not
/// just the winning id); the caller sizes the buffer to the model's vocab
/// (`ModelConfig::qwen38_27b().vocab`).
pub fn prefill_program(
    model: &Model,
    pool: &SeqPool,
    sequence: &mut Seq<'_>,
    token_ids: &[i32],
    start_position: u64,
    out_logits: Option<&mut [f32]>,
) -> Result<(), String> {
    let logits_ptr = match out_logits {
        Some(buf) => buf.as_mut_ptr(),
        None => std::ptr::null_mut(),
    };
    // NULL options: the production defaults (chunked route, engine default
    // compute policy) -- ADR 0016 keeps this call site exactly as simple as
    // it was before the options struct existed.
    let rc = unsafe {
        ffi::ignis_program_prefill(
            model.handle(),
            pool.handle(),
            sequence.handle(),
            token_ids.as_ptr(),
            token_ids.len() as u64,
            start_position,
            &GREEDY,
            std::ptr::null(),
            logits_ptr,
        )
    };
    if rc != 0 {
        return Err(last_error());
    }
    Ok(())
}

/// [`prefill_program`], with real sampling parameters (P3-03, GitHub #99)
/// instead of the hardcoded greedy default: the span's last position's
/// successor -- what [`decode_program_batch_sampled`] will first emit for
/// this sequence -- is drawn under `sampling` instead of forced to argmax.
pub fn prefill_program_sampled(
    model: &Model,
    pool: &SeqPool,
    sequence: &mut Seq<'_>,
    token_ids: &[i32],
    start_position: u64,
    sampling: SamplingParams,
    out_logits: Option<&mut [f32]>,
) -> Result<(), String> {
    prefill_program_draw(model, pool, sequence, token_ids, start_position, 0, None, false, false, LaneDraw::free(sampling), out_logits)
        .map(|_| ())
}

/// Prefill `token_ids` on the production route and draw the span's
/// successor as `draw` says: under its sampling parameters, restricted to
/// its permitted set and redirected by its [`Redirect`] (GitHub #315). What
/// [`prefill_program_sampled`] and [`prefill_program_permitted`] each do
/// half of.
///
/// `drafter_floor` (GitHub #506) is the first absolute position whose
/// feature taps a later drafter window reads: on a load with the DFlash2
/// drafter the span taps from the later of its own last 2048 positions and
/// this, and a span wholly below it taps nothing while the drafter's
/// frontier still moves to the span's end. 0 is the span rule alone, what
/// every other prefill entry point passes.
///
/// `next_prompt_token` (GitHub #519) is the prompt token right after the
/// span, or `None` on the prompt's last span. With a token the span draws
/// nothing: no output head, no sample, and the sequence is left with no
/// pending token. `draw` must then be a free one and `out_logits` `None`,
/// which only the prompt's last span reads; the leaf refuses either.
///
/// `keeps_draw` (GitHub #520) makes a span with a next token draw anyway: a
/// prefix image or a prompt checkpoint retains the state after it and
/// carries the draw as its pending token.
///
/// `keeps_scores` (GitHub #287) keeps the draw's scores for
/// [`repair_program`]: a request held to a grammar's. Without it a repair of
/// the draw is refused, and the prefill makes no copy for one.
#[allow(clippy::too_many_arguments)]
pub fn prefill_program_draw(
    model: &Model,
    pool: &SeqPool,
    sequence: &mut Seq<'_>,
    token_ids: &[i32],
    start_position: u64,
    drafter_floor: u64,
    next_prompt_token: Option<TokenId>,
    keeps_draw: bool,
    keeps_scores: bool,
    draw: LaneDraw<'_>,
    out_logits: Option<&mut [f32]>,
) -> Result<SpanDraw, String> {
    let mut share = f32::NAN;
    let (params, measures) = draw.to_prefill_ffi("prefill_program_draw", &mut share)?;
    let mut probability = 0f32;
    let mut redirected = 0i32;
    let options = ffi::IgnisPrefillOptions {
        out_permitted_prob: &mut probability,
        out_reasoning_redirected: &mut redirected,
        drafter_floor,
        next_prompt_token: next_prompt_token_field("prefill_program_draw", next_prompt_token)?,
        keeps_draw: i32::from(keeps_draw),
        keeps_scores: i32::from(keeps_scores),
        ..PrefillRoute::Chunked.to_options(ComputePolicy::EngineDefault)
    };
    let logits_ptr = match out_logits {
        Some(buf) => buf.as_mut_ptr(),
        None => std::ptr::null_mut(),
    };
    let rc = unsafe {
        ffi::ignis_program_prefill(
            model.handle(),
            pool.handle(),
            sequence.handle(),
            token_ids.as_ptr(),
            token_ids.len() as u64,
            start_position,
            &params,
            &options,
            logits_ptr,
        )
    };
    if rc != 0 {
        return Err(last_error());
    }
    Ok(SpanDraw {
        probability,
        measured: crate::step_abi::measured_share(measures, share),
        redirected: redirected == 1,
    })
}

/// [`prefill_program`], with the route selectable (ADR 0016, P2-02, GitHub
/// #84). Test-only entry point: [`PrefillRoute::PerToken`] exists so the
/// chunked route has a self-oracle (the same prompt prefilled both ways
/// must agree) that needs no reference engine. The compute policy stays
/// [`ComputePolicy::EngineDefault`]; use [`prefill_program_with_policy`]
/// to force [`ComputePolicy::A16Only`] as well (P2-03, GitHub #85).
pub fn prefill_program_with_route(
    model: &Model,
    pool: &SeqPool,
    sequence: &mut Seq<'_>,
    token_ids: &[i32],
    start_position: u64,
    route: PrefillRoute,
    out_logits: Option<&mut [f32]>,
) -> Result<(), String> {
    prefill_program_with_policy(
        model,
        pool,
        sequence,
        token_ids,
        start_position,
        route,
        ComputePolicy::EngineDefault,
        out_logits,
    )
}

/// [`prefill_program`], with both the route and the compute policy
/// selectable (ADR 0016, P2-03, GitHub #85). Test-only entry point:
/// [`ComputePolicy::A16Only`] forces the pre-existing W8A16 path on every
/// projection -- the pre-#85 behaviour -- so a test can compare the two
/// routes on identical inputs and pin down that the A4 route's divisors
/// are the only difference.
pub fn prefill_program_with_policy(
    model: &Model,
    pool: &SeqPool,
    sequence: &mut Seq<'_>,
    token_ids: &[i32],
    start_position: u64,
    route: PrefillRoute,
    policy: ComputePolicy,
    out_logits: Option<&mut [f32]>,
) -> Result<(), String> {
    let logits_ptr = match out_logits {
        Some(buf) => buf.as_mut_ptr(),
        None => std::ptr::null_mut(),
    };
    let options = route.to_options(policy);
    let rc = unsafe {
        ffi::ignis_program_prefill(
            model.handle(),
            pool.handle(),
            sequence.handle(),
            token_ids.as_ptr(),
            token_ids.len() as u64,
            start_position,
            &GREEDY,
            &options,
            logits_ptr,
        )
    };
    if rc != 0 {
        return Err(last_error());
    }
    Ok(())
}

/// [`prefill_program`], also reading the BF16 logits of **every** position
/// of the span into `out_span_logits` (row-major `[token_ids.len()][vocab]`,
/// row `i` the distribution after `token_ids[i]`), for measuring the
/// engine's distribution against a reference one (the KLD against the BF16
/// checkpoint, 2026-09-24). Chunked route, engine default policy -- the
/// numerics a served prompt gets. No serving path calls it.
pub fn prefill_program_span_logits(
    model: &Model,
    pool: &SeqPool,
    sequence: &mut Seq<'_>,
    token_ids: &[i32],
    start_position: u64,
    out_span_logits: &mut [u16],
) -> Result<(), String> {
    let vocab = crate::compute::ModelConfig::qwen38_27b().vocab as usize;
    if out_span_logits.len() != token_ids.len() * vocab {
        return Err(format!(
            "prefill_program_span_logits: {} logits for {} tokens of {vocab} columns",
            out_span_logits.len(),
            token_ids.len()
        ));
    }
    let options = ffi::IgnisPrefillOptions {
        out_span_logits: out_span_logits.as_mut_ptr(),
        ..PrefillRoute::Chunked.to_options(ComputePolicy::EngineDefault)
    };
    let rc = unsafe {
        ffi::ignis_program_prefill(
            model.handle(),
            pool.handle(),
            sequence.handle(),
            token_ids.as_ptr(),
            token_ids.len() as u64,
            start_position,
            &GREEDY,
            &options,
            std::ptr::null_mut(),
        )
    };
    if rc != 0 {
        return Err(last_error());
    }
    Ok(())
}

/// GitHub #620: [`prefill_program_draw`]'s span on a load with the 27B's MTP
/// head, also reading the target's post-final-norm hidden of **every**
/// position of the span into `out_span_hidden` (row-major
/// `[token_ids.len()][hidden]`, BF16 bits): what the head's rows are built
/// from, for the double-precision check of its state. `next_prompt_token` is
/// [`prefill_program_draw`]'s; the span draws when it is `None`, greedily,
/// and then `out_logits`, if `Some`, receives the draw's logits as
/// [`prefill_program`]'s do. Chunked route, engine default policy. A
/// measurement beside the program: no serving path calls it.
pub fn prefill_program_span_hidden(
    model: &Model,
    pool: &SeqPool,
    sequence: &mut Seq<'_>,
    token_ids: &[i32],
    start_position: u64,
    next_prompt_token: Option<TokenId>,
    out_span_hidden: &mut [u16],
    out_logits: Option<&mut [f32]>,
) -> Result<(), String> {
    span_hidden_prefill(
        "prefill_program_span_hidden",
        model,
        pool,
        sequence,
        token_ids,
        start_position,
        next_prompt_token,
        None,
        out_span_hidden,
        out_logits,
    )
}

/// GitHub #624: [`prefill_program_span_hidden`] over a span of a multimodal
/// prompt, as [`prefill_program_multimodal`] takes it (`span`: its axes, its
/// media columns and the axes before it): the hiddens the head's rows at an
/// image's positions are built from. A measurement beside the program.
#[allow(clippy::too_many_arguments)]
pub fn prefill_program_multimodal_span_hidden(
    model: &Model,
    pool: &SeqPool,
    sequence: &mut Seq<'_>,
    token_ids: &[i32],
    start_position: u64,
    next_prompt_token: Option<TokenId>,
    span: MultimodalPrefill<'_>,
    out_span_hidden: &mut [u16],
    out_logits: Option<&mut [f32]>,
) -> Result<(), String> {
    span_hidden_prefill(
        "prefill_program_multimodal_span_hidden",
        model,
        pool,
        sequence,
        token_ids,
        start_position,
        next_prompt_token,
        Some(span),
        out_span_hidden,
        out_logits,
    )
}

#[allow(clippy::too_many_arguments)]
fn span_hidden_prefill(
    what: &str,
    model: &Model,
    pool: &SeqPool,
    sequence: &mut Seq<'_>,
    token_ids: &[i32],
    start_position: u64,
    next_prompt_token: Option<TokenId>,
    span: Option<MultimodalPrefill<'_>>,
    out_span_hidden: &mut [u16],
    out_logits: Option<&mut [f32]>,
) -> Result<(), String> {
    let hidden = crate::compute::ModelConfig::qwen38_27b().hidden as usize;
    if out_span_hidden.len() != token_ids.len() * hidden {
        return Err(format!(
            "{what}: {} hidden values for {} tokens of {hidden}",
            out_span_hidden.len(),
            token_ids.len()
        ));
    }
    let mut options = ffi::IgnisPrefillOptions {
        out_span_hidden: out_span_hidden.as_mut_ptr(),
        next_prompt_token: next_prompt_token_field(what, next_prompt_token)?,
        ..PrefillRoute::Chunked.to_options(ComputePolicy::EngineDefault)
    };
    if let Some(span) = span {
        arm_multimodal(what, &mut options, span, token_ids.len())?;
    }
    let logits = match out_logits {
        Some(row) => row.as_mut_ptr(),
        None => std::ptr::null_mut(),
    };
    let rc = unsafe {
        ffi::ignis_program_prefill(
            model.handle(),
            pool.handle(),
            sequence.handle(),
            token_ids.as_ptr(),
            token_ids.len() as u64,
            start_position,
            &GREEDY,
            &options,
            logits,
        )
    };
    if rc != 0 {
        return Err(last_error());
    }
    Ok(())
}

/// GitHub #302: one span of a Flash-Next sequence, its last position's
/// successor drawn under `sampling` (restricted to `permitted` when it is
/// not empty), with the span's n-gram table rows (`ngram_rows`:
/// `[token_ids.len()][heads][row bytes]`, as `NgramTable::begin(..).finish(..)` stages
/// them) and, with `out_span_logits`, the BF16 logits of every position
/// (`[token_ids.len()][vocab]`, as [`prefill_program_span_logits`]); with
/// `out_logits`, the last position's logits as floats; `redirect` is the
/// draw's reasoning redirect (GitHub #315). Returns the drawn token's
/// probability within its permitted set (0 without one) and whether it was
/// redirected.
///
/// `next_prompt_token` and `keeps_draw` are [`prefill_program_draw`]'s
/// (GitHub #519, #520). On an MTP load the head's entry at the span's last
/// position is built from the next prompt token, or from the draw on the
/// prompt's last span.
///
/// `span` (GitHub #557), on a load with vision, is a span of a multimodal
/// prompt, as [`prefill_program_multimodal`]'s: rotated at its three-axis
/// positions, its placeholder rows taking the media columns, its rope delta
/// the sequence's for every later round. The n-gram rows still hash the
/// placeholders' ids. `None` is a text span.
#[allow(clippy::too_many_arguments)]
pub fn prefill_flash_next(
    model: &Model,
    pool: &SeqPool,
    sequence: &mut Seq<'_>,
    token_ids: &[i32],
    start_position: u64,
    next_prompt_token: Option<TokenId>,
    keeps_draw: bool,
    sampling: SamplingParams,
    permitted: &[i32],
    redirect: Redirect<'_>,
    ngram_rows: &[u8],
    span: Option<MultimodalPrefill<'_>>,
    out_span_logits: Option<&mut [u16]>,
    out_logits: Option<&mut [f32]>,
) -> Result<SpanDraw, String> {
    if ngram_rows.len() != token_ids.len() * model.ngram_token_bytes() {
        return Err(format!(
            "prefill_flash_next: {} n-gram row bytes for {} tokens of {} bytes",
            ngram_rows.len(),
            token_ids.len(),
            model.ngram_token_bytes()
        ));
    }
    let rows = SpanRows::Staged(ngram_rows);
    prefill_span_call(
        model,
        pool,
        sequence,
        token_ids,
        start_position,
        next_prompt_token,
        keeps_draw,
        false,
        0,
        0,
        LaneDraw { sampling, permitted, redirect, permitted_temperature: 1.0, measured: None },
        rows,
        span,
        out_span_logits,
        out_logits,
        None,
    )
    .map(|(drawn, _)| drawn)
}

/// GitHub #837: [`prefill_flash_next`], the span's n-gram rows written by
/// `fill` (`[token_ids.len()][heads][row bytes]`, all of them, once) when its
/// first chunk asks for them (`ignis_program_prefill_deferred`): at the
/// n-gram layer, after the launches before it, so the host gathers them while
/// the card runs the embedding and the layers before that layer. A fill that
/// fails fails the span, its error first; the layers before the n-gram layer
/// have run, so the sequence is not usable past it, as after any failed
/// chunk. `fill` is `Send`: a chunk that runs as a graph may have it run on
/// the driver's thread, while this one launches the graph (GitHub #961).
///
/// `next_span` (GitHub #951) is the tokens of the sequence's next span if
/// the caller sends it next, or 0 (`ignis_prefill_options::next_span_tokens`):
/// a hint the program readies that span's prompt chunk graph by.
///
/// `drafter_floor` is [`prefill_program_draw`]'s (GitHub #506): on a load with
/// a DFlash2 drafter the first position a later window of it reads, 0 the
/// span rule alone. A chunk below it keeps nothing for the drafter, so it may
/// run as a graph (GitHub #974).
///
/// `keeps_scores` (GitHub #1006) is [`prefill_program_draw`]'s: the prompt's
/// last span of a request held to a grammar keeps its draw's scores for
/// [`repair_program`]; `false` makes no copy.
#[allow(clippy::too_many_arguments)]
pub fn prefill_flash_next_deferred(
    model: &Model,
    pool: &SeqPool,
    sequence: &mut Seq<'_>,
    token_ids: &[i32],
    start_position: u64,
    next_prompt_token: Option<TokenId>,
    keeps_draw: bool,
    keeps_scores: bool,
    next_span: u32,
    drafter_floor: u64,
    draw: LaneDraw<'_>,
    fill: &mut (dyn FnMut(&mut [u8]) -> Result<(), String> + Send),
    span: Option<MultimodalPrefill<'_>>,
    out_span_logits: Option<&mut [u16]>,
    out_logits: Option<&mut [f32]>,
) -> Result<SpanDraw, String> {
    let mut state = crate::step_abi::RowsFill::new(fill);
    let source = state.source();
    let drawn = prefill_span_call(
        model,
        pool,
        sequence,
        token_ids,
        start_position,
        next_prompt_token,
        keeps_draw,
        keeps_scores,
        next_span,
        drafter_floor,
        draw,
        SpanRows::Deferred(&source),
        span,
        out_span_logits,
        out_logits,
        None,
    )
    .map(|(drawn, _)| drawn);
    rows_first(&mut state, drawn)
}

/// GitHub #1020 (ADR 0038, ADR 0041): [`prefill_flash_next_deferred`] with an
/// attention readout, on Qwen4-35B-A3B's program -- the prompt's last span of a
/// head `point` or a `locate`, which a readout's question is: read at the
/// span's last position, from the scores its attention computed, in the shape
/// the 27B's readout has ([`prefill_program_attention`],
/// [`prefill_program_multimodal`]). Past 2,051 visible keys a key the row's
/// indexer did not list carries no mass: `-inf` in the pointing head's row and
/// a set's rows, never a set's peak, `-inf` as a neighbour (`NaN` off the
/// grid). Returns the span's draw and whether the leaf read the readout:
/// `false` leaves its slots unwritten and the prefill standing, and the
/// question fails above. A readout the program can never make (Flash-Next's
/// program, a head it does not have, a set without its buffers) is refused
/// before any device work.
///
/// `drafter_floor`, `next_prompt_token` and `keeps_draw` are
/// [`prefill_flash_next_deferred`]'s: a readout is the prompt's last span's,
/// so the program refuses one with a next token.
#[allow(clippy::too_many_arguments)]
pub fn prefill_flash_next_attention(
    model: &Model,
    pool: &SeqPool,
    sequence: &mut Seq<'_>,
    token_ids: &[i32],
    start_position: u64,
    drafter_floor: u64,
    next_prompt_token: Option<TokenId>,
    keeps_draw: bool,
    draw: LaneDraw<'_>,
    fill: &mut (dyn FnMut(&mut [u8]) -> Result<(), String> + Send),
    span: Option<MultimodalPrefill<'_>>,
    out_logits: Option<&mut [f32]>,
    attention: AttentionReadout<'_>,
) -> Result<(SpanDraw, bool), String> {
    let mut state = crate::step_abi::RowsFill::new(fill);
    let source = state.source();
    let drawn = prefill_span_call(
        model,
        pool,
        sequence,
        token_ids,
        start_position,
        next_prompt_token,
        keeps_draw,
        // A readout's question is never held to a grammar.
        false,
        // Nothing of its prompt follows its span, which draws: no next span's graph to ready.
        0,
        drafter_floor,
        draw,
        SpanRows::Deferred(&source),
        span,
        None,
        out_logits,
        Some(attention),
    );
    rows_first(&mut state, drawn)
}

/// Where a Flash-Next span's n-gram rows come from: the caller's staged
/// block, or (GitHub #837) a source its first chunk asks.
enum SpanRows<'a> {
    Staged(&'a [u8]),
    Deferred(&'a ffi::IgnisNgramRowsSource),
}

/// [`prefill_flash_next`]'s call, its rows staged or deferred.
#[allow(clippy::too_many_arguments)]
fn prefill_span_call(
    model: &Model,
    pool: &SeqPool,
    sequence: &mut Seq<'_>,
    token_ids: &[i32],
    start_position: u64,
    next_prompt_token: Option<TokenId>,
    keeps_draw: bool,
    keeps_scores: bool,
    next_span: u32,
    drafter_floor: u64,
    draw: LaneDraw<'_>,
    rows: SpanRows<'_>,
    span: Option<MultimodalPrefill<'_>>,
    out_span_logits: Option<&mut [u16]>,
    out_logits: Option<&mut [f32]>,
    attention: Option<AttentionReadout<'_>>,
) -> Result<(SpanDraw, bool), String> {
    // Exact lengths: the leaf reads and writes these buffers by the span's
    // own count, never by the slices' (no over-read or over-write in C).
    let vocab = model.vocab();
    if token_ids.is_empty() {
        return Err("prefill_flash_next: an empty span".to_string());
    }
    if let Some(rows) = &out_span_logits {
        if rows.len() != token_ids.len() * vocab {
            return Err(format!(
                "prefill_flash_next: {} span logits for {} tokens of {vocab} columns",
                rows.len(),
                token_ids.len()
            ));
        }
    }
    if let Some(row) = &out_logits {
        if row.len() < vocab {
            return Err(format!("prefill_flash_next: a logits row of {} for {vocab} columns", row.len()));
        }
    }
    let mut probability = 0.0f32;
    let mut redirected = 0i32;
    let span_logits = match out_span_logits {
        Some(rows) => rows.as_mut_ptr(),
        None => std::ptr::null_mut(),
    };
    let (ngram_rows, source) = match rows {
        SpanRows::Staged(rows) => (rows.as_ptr(), None),
        SpanRows::Deferred(source) => (std::ptr::null(), Some(source)),
    };
    let mut options = ffi::IgnisPrefillOptions {
        out_span_logits: span_logits,
        out_permitted_prob: &mut probability,
        ngram_rows,
        out_reasoning_redirected: &mut redirected,
        next_prompt_token: next_prompt_token_field("prefill_flash_next", next_prompt_token)?,
        keeps_draw: i32::from(keeps_draw),
        keeps_scores: i32::from(keeps_scores),
        next_span_tokens: next_span,
        drafter_floor,
        ..PrefillRoute::Chunked.to_options(ComputePolicy::EngineDefault)
    };
    if let Some(span) = span {
        arm_multimodal("prefill_flash_next", &mut options, span, token_ids.len())?;
    }
    // GitHub #1020: the attention readout, armed as on the 27B's program.
    let mut read = 0i32;
    let mut slots = SetSlots::default();
    let attention_set = arm_attention("prefill_flash_next", &mut options, attention, &mut slots, &mut read)?;
    let mut share = f32::NAN;
    let (params, measures) = draw.to_prefill_ffi("prefill_flash_next", &mut share)?;
    let logits = match out_logits {
        Some(row) => row.as_mut_ptr(),
        None => std::ptr::null_mut(),
    };
    let rc = unsafe {
        match source {
            None => ffi::ignis_program_prefill(
                model.handle(),
                pool.handle(),
                sequence.handle(),
                token_ids.as_ptr(),
                token_ids.len() as u64,
                start_position,
                &params,
                &options,
                logits,
            ),
            Some(source) => ffi::ignis_program_prefill_deferred(
                model.handle(),
                pool.handle(),
                sequence.handle(),
                token_ids.as_ptr(),
                token_ids.len() as u64,
                start_position,
                &params,
                &options,
                logits,
                source,
            ),
        }
    };
    if rc != 0 {
        return Err(last_error());
    }
    hand_back_argmax(attention_set, &slots);
    let drawn = SpanDraw {
        probability,
        measured: crate::step_abi::measured_share(measures, share),
        redirected: redirected == 1,
    };
    Ok((drawn, read == 1))
}

/// GitHub #302: one Flash-Next decode round, each lane drawn under its own
/// sampling parameters and permitted set (`lanes`, parallel to
/// `sequences`), with each lane's n-gram table rows for the token it
/// consumes (`ngram_rows`: `[sequences.len()][heads][row bytes]`, its pending token's
/// rows). Returns each lane's emitted token and its probability within its
/// permitted set (0 without one).
///
/// `out_logits` (GitHub #329 item 5), if `Some`, receives every lane's BF16
/// logits row, `[sequences.len()][vocab]` exactly: a measurement's copy of
/// the round's logits, refused with a permitted set.
pub fn decode_flash_next(
    model: &Model,
    pool: &SeqPool,
    sequences: &mut [&mut Seq<'_>],
    lanes: &[(SamplingParams, &[i32])],
    ngram_rows: &[u8],
    out_logits: Option<&mut [u16]>,
) -> Result<Vec<(i32, f32)>, String> {
    let out_logits = out_logits_ptr(out_logits, sequences.len(), model.vocab(), "decode_flash_next")?;
    let lanes: Vec<LaneDraw<'_>> = lanes
        .iter()
        .map(|&(sampling, permitted)| LaneDraw {
            permitted,
            ..LaneDraw::free(sampling)
        })
        .collect();
    Ok(program_round(model, pool, sequences, &lanes, Some(ngram_rows), out_logits, &[], None)?
        .into_iter()
        .map(|drawn| (drawn.token, drawn.probability))
        .collect())
}

/// GitHub #872: [`decode_flash_next`], **teacher-forced**, every lane
/// greedy: each lane emits its pending token and takes `forced[i]` as its
/// successor in place of its draw, so the round after it consumes the text's
/// next token whatever the target picked. The measurement seam of the KLD
/// gate's writing route; no serving path calls it. The leaf refuses it on a
/// load with a drafter or a draft vocabulary, whose round makes its head
/// entry or window from the draw.
pub fn decode_flash_next_forced(
    model: &Model,
    pool: &SeqPool,
    sequences: &mut [&mut Seq<'_>],
    ngram_rows: &[u8],
    forced: &[i32],
    out_logits: Option<&mut [u16]>,
) -> Result<(), String> {
    if forced.len() != sequences.len() {
        return Err(format!("decode_flash_next_forced: {} forced successors for {} sequences", forced.len(), sequences.len()));
    }
    let out_logits = out_logits_ptr(out_logits, sequences.len(), model.vocab(), "decode_flash_next_forced")?;
    let lanes = vec![LaneDraw::free(SamplingParams::greedy()); sequences.len()];
    program_round(model, pool, sequences, &lanes, Some(ngram_rows), out_logits, forced, None).map(|_| ())
}

/// The pointer the leaf writes `rows` rows of `vocab` columns through, from
/// a caller's `out_logits` of exactly that length (the leaf never reads the
/// slice's own length); null for `None`.
fn out_logits_ptr(out_logits: Option<&mut [u16]>, rows: usize, vocab: usize, what: &str) -> Result<*mut u16, String> {
    match out_logits {
        None => Ok(std::ptr::null_mut()),
        Some(logits) if logits.len() == rows * vocab => Ok(logits.as_mut_ptr()),
        Some(logits) => Err(format!("{what}: {} logits for {rows} rows of {vocab} columns", logits.len())),
    }
}

/// One plain round -- one token a lane, no drafts -- over `sequences`, each
/// lane's successor drawn as its [`LaneDraw`] says (`lanes` parallel to
/// `sequences`): the round every other plain entry point here is a view of.
/// `ngram_rows` is a Flash-Next load's (`[sequences.len()][heads][row bytes]`, each
/// lane's pending token's rows, [`decode_flash_next`]) and `None` on the
/// 27B. Returns, per lane, the token it emitted, its draw's probability
/// within its permitted set and whether its draw was redirected (GitHub
/// #315).
pub fn decode_program_round(
    model: &Model,
    pool: &SeqPool,
    sequences: &mut [&mut Seq<'_>],
    lanes: &[LaneDraw<'_>],
    ngram_rows: Option<&[u8]>,
) -> Result<Vec<RoundDraw>, String> {
    program_round(model, pool, sequences, lanes, ngram_rows, std::ptr::null_mut(), &[], None)
}

/// GitHub #820: [`decode_program_round`] on a Flash-Next load, its lanes'
/// n-gram rows written by `fill` when the round asks for them
/// (`ignis_program_decode_deferred`): after the graph's launch on a load
/// whose round graphs hold the n-gram gate, the graph waiting for them on
/// the card for as long as the fill takes; before the round's staging
/// otherwise. A fill that fails fails the round, its error first.
pub fn decode_program_round_deferred(
    model: &Model,
    pool: &SeqPool,
    sequences: &mut [&mut Seq<'_>],
    lanes: &[LaneDraw<'_>],
    fill: &mut dyn FnMut(&mut [u8]) -> Result<(), String>,
) -> Result<Vec<RoundDraw>, String> {
    let mut state = crate::step_abi::RowsFill::new(fill);
    let source = state.source();
    let drawn = program_round(model, pool, sequences, lanes, None, std::ptr::null_mut(), &[], Some(&source));
    rows_first(&mut state, drawn)
}

/// A deferred round's error with its fill's first, which the leaf cannot
/// carry back.
fn rows_first<T>(state: &mut crate::step_abi::RowsFill<'_>, result: Result<T, String>) -> Result<T, String> {
    result.map_err(|error| match state.error.take() {
        Some(rows) => format!("the n-gram rows: {rows}; {error}"),
        None => error,
    })
}

/// [`decode_program_round`], its logits copied through `out_logits` (null:
/// none; else [`out_logits_ptr`]'s, sized for these lanes), each lane's
/// successor `forced`'s when it is not empty ([`decode_flash_next_forced`]),
/// its n-gram rows from `source` when given ([`decode_program_round_deferred`]).
#[allow(clippy::too_many_arguments)]
fn program_round(
    model: &Model,
    pool: &SeqPool,
    sequences: &mut [&mut Seq<'_>],
    lanes: &[LaneDraw<'_>],
    ngram_rows: Option<&[u8]>,
    out_logits: *mut u16,
    forced: &[i32],
    source: Option<&ffi::IgnisNgramRowsSource>,
) -> Result<Vec<RoundDraw>, String> {
    if lanes.len() != sequences.len() {
        return Err(format!("decode_program_round: {} lanes for {} sequences", lanes.len(), sequences.len()));
    }
    if !forced.is_empty() && forced.len() != sequences.len() {
        return Err(format!("decode_program_round: {} forced successors for {} sequences", forced.len(), sequences.len()));
    }
    if let Some(rows) = ngram_rows {
        if rows.len() != sequences.len() * model.ngram_token_bytes() {
            return Err(format!(
                "decode_program_round: {} n-gram row bytes for {} lanes of {} bytes",
                rows.len(),
                sequences.len(),
                model.ngram_token_bytes()
            ));
        }
    }
    let mut handles: Vec<*mut IgnisSeq> = sequences.iter_mut().map(|seq| seq.handle()).collect();
    // The id slices are the caller's and stay borrowed for the call, which
    // is exactly the lifetime the ABI asks for.
    let params = lanes
        .iter()
        .enumerate()
        .map(|(index, lane)| lane.to_ffi(&format!("decode_program_round: lane {index}")))
        .collect::<Result<Vec<_>, _>>()?;
    let mut probabilities = vec![0.0f32; handles.len()];
    let mut redirected = vec![0i32; handles.len()];
    let options = ffi::IgnisDecodeOptions {
        size: std::mem::size_of::<ffi::IgnisDecodeOptions>() as u32,
        speculative_window: 0,
        drafts: std::ptr::null(),
        draft_counts: std::ptr::null(),
        out_committed_counts: std::ptr::null_mut(),
        out_extents: std::ptr::null_mut(),
        out_permitted_probs: probabilities.as_mut_ptr(),
        ngram_rows: ngram_rows.map_or(std::ptr::null(), <[u8]>::as_ptr),
        out_drafts: std::ptr::null_mut(),
        out_reasoning_redirected: redirected.as_mut_ptr(),
        out_logits,
        forced_tokens: if forced.is_empty() { std::ptr::null() } else { forced.as_ptr() },
        host_cut_lanes: std::ptr::null(),
        host_cut: None,
        host_cut_context: std::ptr::null_mut(),
        forced_drafts: std::ptr::null(),
        forced_shape_window: 0,
        out_lane_shapes: std::ptr::null_mut(),
        out_shape_asks: std::ptr::null_mut(),
        forced_lane_shapes: std::ptr::null(),
        out_draft_chances: std::ptr::null_mut(),
    };
    let mut tokens = vec![-1; handles.len()];
    let rc = unsafe { decode_call(model, pool, &mut handles, &params, &mut tokens, &options, source) };
    if rc != 0 {
        return Err(last_error());
    }
    Ok(tokens
        .into_iter()
        .zip(probabilities)
        .zip(redirected)
        .map(|((token, probability), redirected)| RoundDraw {
            token,
            probability,
            redirected: redirected == 1,
        })
        .collect())
}

/// `ignis_program_decode`, or with `source` its deferred form.
///
/// # Safety
///
/// As the leaf's calls: `handles`, `params` and `tokens` sized for one
/// batch, `options` and `source` alive for the call.
unsafe fn decode_call(
    model: &Model,
    pool: &SeqPool,
    handles: &mut [*mut IgnisSeq],
    params: &[ffi::IgnisSamplingParams],
    tokens: &mut [i32],
    options: &ffi::IgnisDecodeOptions,
    source: Option<&ffi::IgnisNgramRowsSource>,
) -> i32 {
    let (model, pool, batch) = (model.handle(), pool.handle(), handles.len() as u64);
    unsafe {
        match source {
            None => ffi::ignis_program_decode(model, pool, handles.as_mut_ptr(), batch, params.as_ptr(), tokens.as_mut_ptr(), options),
            Some(source) => ffi::ignis_program_decode_deferred(
                model,
                pool,
                handles.as_mut_ptr(),
                batch,
                params.as_ptr(),
                tokens.as_mut_ptr(),
                options,
                source,
            ),
        }
    }
}

/// Emit one greedy token for each sequence and prepare the following round.
pub fn decode_program_batch(
    model: &Model,
    pool: &SeqPool,
    sequences: &mut [&mut Seq<'_>],
) -> Result<Vec<i32>, String> {
    let mut handles: Vec<*mut IgnisSeq> = sequences.iter_mut().map(|seq| seq.handle()).collect();
    // ignis_program_decode reads one ignis_sampling_params per sequence
    // (P3-03, GitHub #99) -- an array parallel to `handles`, not one shared
    // struct.
    let params = vec![GREEDY; handles.len()];
    let mut tokens = vec![-1; handles.len()];
    let rc = unsafe {
        ffi::ignis_program_decode(
            model.handle(),
            pool.handle(),
            handles.as_mut_ptr(),
            handles.len() as u64,
            params.as_ptr(),
            tokens.as_mut_ptr(),
            std::ptr::null(),
        )
    };
    if rc != 0 {
        return Err(last_error());
    }
    Ok(tokens)
}

/// [`decode_program_batch`], with one real [`SamplingParams`] per sequence
/// (P3-03, GitHub #99): `sampling[i]` draws sequence `i`'s successor, so
/// lanes sharing this round may carry independent temperatures, seeds and
/// penalty histories. `sampling.len()` must equal `sequences.len()` and must
/// not exceed the load's decode lanes (GitHub #336; at most the leaf's
/// `IGNIS_DECODE_MAX_BATCH`, 8, `ignis_step.h`).
pub fn decode_program_batch_sampled(
    model: &Model,
    pool: &SeqPool,
    sequences: &mut [&mut Seq<'_>],
    sampling: &[SamplingParams],
) -> Result<Vec<i32>, String> {
    if sampling.len() != sequences.len() {
        return Err(format!(
            "decode_program_batch_sampled: {} sampling params for {} sequences",
            sampling.len(),
            sequences.len()
        ));
    }
    let lanes: Vec<LaneDraw<'_>> = sampling.iter().map(|&p| LaneDraw::free(p)).collect();
    Ok(decode_program_round(model, pool, sequences, &lanes, None)?
        .into_iter()
        .map(|drawn| drawn.token)
        .collect())
}

/// Prefill `token_ids` and draw the span's successor from `permitted`
/// alone (P6-06, GitHub #242, ADR 0034), returning that draw's probability
/// within the set.
///
/// **This is where a constrained run starts.** `ignis_program_decode`
/// returns the successor the *previous* call made ready, so the first token
/// of a K-token run is the one this prefill draws; the rounds after it carry
/// the sets for tokens 2..K. A run that constrained only its decode rounds
/// would commit one free token in the middle of its own forced text.
///
/// The successor itself is not returned here — it is the sequence's pending
/// token, which the next round emits. What comes back is its **probability
/// within the permitted set**, which the round that emits it has no way to
/// recompute: by then the sequence has moved on.
///
/// `out_logits` is [`prefill_program_sampled`]'s, unchanged in meaning. A
/// call may ask for both — the readout observes the prefill and the
/// constraint decides its draw — although nothing in the engine does: a
/// decision reads a position and a program generates from one.
/// The sampling parameters of a lane restricted to `permitted` (P6-06,
/// GitHub #242), or the refusal a set the leaf cannot honour earns.
///
/// One function rather than the same six lines at each of the three entry
/// points that take a set: the cap check, the null-vs-pointer rule and the
/// count all have to agree with `ignis_step.h`, and three copies of a rule
/// is three places for it to stop agreeing. `what` names the caller so the
/// message still says which entry point refused.
///
/// The set is **refused, never truncated**: a constraint silently narrowed
/// is a wrong answer that looks like a right one.
fn permitted_params(
    what: &str,
    sampling: SamplingParams,
    permitted: &[i32],
) -> Result<ffi::IgnisSamplingParams, String> {
    if permitted.len() > ffi::MAX_PERMITTED_TOKENS {
        return Err(format!(
            "{what}: {} ids, past the leaf's {} (a set is refused, never truncated)",
            permitted.len(),
            ffi::MAX_PERMITTED_TOKENS
        ));
    }
    Ok(ffi::IgnisSamplingParams {
        permitted_count: permitted.len() as u32,
        // The ABI reads the pointer only when the count is nonzero, and a
        // dangling one beside a zero count is the kind of thing that works
        // until it does not.
        permitted_ids: match permitted.is_empty() {
            true => std::ptr::null(),
            false => permitted.as_ptr(),
        },
        ..sampling.to_ffi()
    })
}

pub fn prefill_program_permitted(
    model: &Model,
    pool: &SeqPool,
    sequence: &mut Seq<'_>,
    token_ids: &[i32],
    start_position: u64,
    sampling: SamplingParams,
    permitted: &[i32],
    out_logits: Option<&mut [f32]>,
) -> Result<f32, String> {
    if permitted.len() > ffi::MAX_PERMITTED_TOKENS {
        return Err(format!(
            "prefill_program_permitted: {} ids, past the leaf's {} (a set is refused, never truncated)",
            permitted.len(),
            ffi::MAX_PERMITTED_TOKENS
        ));
    }
    let draw = LaneDraw {
        permitted,
        ..LaneDraw::free(sampling)
    };
    prefill_program_draw(model, pool, sequence, token_ids, start_position, 0, None, false, false, draw, out_logits)
        .map(|drawn| drawn.probability)
}

/// One lane of a **constrained** decode round (P6-06, GitHub #242).
pub struct PermittedLane<'a> {
    /// The lane's sampling parameters, unchanged in meaning: the constraint
    /// composes with them rather than replacing them.
    pub sampling: SamplingParams,
    /// The ids this lane may commit, or empty for an ordinary draw. At most
    /// [`ffi::MAX_PERMITTED_TOKENS`]; the leaf refuses a larger set rather
    /// than truncating it.
    pub permitted: &'a [i32],
}

/// [`decode_program_batch_sampled`] with a **permitted token set** per lane
/// (P6-06, GitHub #242, ADR 0034).
///
/// Returns each lane's committed token and, beside it, how much of that
/// lane's permitted set the token held — the model's own confidence in what
/// it just committed, computed on the device from at most 32 logits. A lane
/// that declared no set commits as it always has and reports 0.
///
/// This is the only entry point that honours a set: the single-sequence
/// paths and the verify round refuse one, because a constraint silently
/// dropped is a wrong answer that looks like a right one.
pub fn decode_program_batch_permitted(
    model: &Model,
    pool: &SeqPool,
    sequences: &mut [&mut Seq<'_>],
    lanes: &[PermittedLane<'_>],
) -> Result<(Vec<i32>, Vec<f32>), String> {
    if lanes.len() != sequences.len() {
        return Err(format!(
            "decode_program_batch_permitted: {} lanes for {} sequences",
            lanes.len(),
            sequences.len()
        ));
    }

    let lanes: Vec<LaneDraw<'_>> = lanes
        .iter()
        .map(|lane| LaneDraw {
            permitted: lane.permitted,
            ..LaneDraw::free(lane.sampling)
        })
        .collect();
    Ok(decode_program_round(model, pool, sequences, &lanes, None)?
        .into_iter()
        .map(|drawn| (drawn.token, drawn.probability))
        .unzip())
}

/// **Repair** `sequence`'s pending token (GitHub #586, spec #287): its
/// position is drawn again from the scores the call that drew it kept -- its
/// last prefill span's draw or its last plain round's -- restricted to
/// `permitted`, under `sampling`, and the result replaces it. Returns the
/// repaired token, which the next round consumes as if it had been drawn.
///
/// Greedy takes the mask's argmax over the kept scores; a temperature draws
/// from them restricted to the mask with a random stream of its own. The
/// draw's penalty count is taken back and the repaired token's counted, so
/// the position counts once. Refused, with the sequence as it was, when the
/// draw kept no scores (a verify round's, a redirected one, the per-token
/// route's, a restored or claimed sequence's) or a later round or prefill
/// draw has written over them. On the Flash-Next program (Qwen4-35B-A3B's,
/// GitHub #1006) a verify round keeps its scores only for a lane whose run
/// the host cut (#994), as on the 27B. The mask must be built for the
/// model's vocabulary (248,320 columns on the 27B).
pub fn repair_program(
    model: &Model,
    pool: &SeqPool,
    sequence: &mut Seq<'_>,
    sampling: SamplingParams,
    permitted: &crate::constrained::PermittedMask,
) -> Result<i32, String> {
    let params = sampling.to_ffi();
    let words = permitted.words();
    let mut token = -1;
    let rc = unsafe {
        ffi::ignis_program_repair(
            model.handle(),
            pool.handle(),
            sequence.handle(),
            &params,
            words.as_ptr(),
            words.len() as u64,
            &mut token,
        )
    };
    if rc != 0 {
        return Err(last_error());
    }
    Ok(token)
}

/// One verify round over `sequences` at the load's draft `window` (P5-04,
/// GitHub #153, spec 05): every lane's anchor and drafts are verified in one
/// traversal, the vendored accept kernel licenses the accepted prefix, the
/// leaf cuts each run at the lane's first stop id and commits it -- KV
/// frontier, GDN slot and conv taps (the ReplaySSM fold), pending token.
/// Returns, per lane in order, the committed run: the anchor followed by the
/// accepted drafts (1..=window+1 tokens, fewer after a cut). A lane whose
/// budget or context leaves no room for drafts, or whose `drafts` is empty,
/// runs at extent 0 and commits its anchor alone -- today's round.
///
/// `window` must be the window the model was loaded with
/// ([`crate::Speculation::draft_tokens`]); the leaf rejects any other, naming
/// both. `lanes.len()` must equal `sequences.len()` and each lane's `drafts`
/// must not exceed `window`.
pub fn decode_program_verify(
    model: &Model,
    pool: &SeqPool,
    sequences: &mut [&mut Seq<'_>],
    lanes: &[VerifyLane<'_>],
    window: u32,
) -> Result<Vec<Vec<i32>>, String> {
    Ok(decode_program_verify_runs(model, pool, sequences, lanes, window)?
        .into_iter()
        .map(|run| run.tokens)
        .collect())
}

/// One lane's run through a verify round (GitHub #712: `crate::verify_run`,
/// where the round's outputs are read on CPU).
pub use crate::verify_run::LaneVerifyRun;

/// [`decode_program_verify`], reporting each lane's extent with its run.
///
/// On a load with the DFlash2 drafter ([`crate::SpeculativeBackend::Dflash2`])
/// the leaf proposes every lane's drafts from the lane's own window, so every
/// lane's `drafts` must be empty; the leaf refuses a proposal it would
/// otherwise ignore.
pub fn decode_program_verify_runs(
    model: &Model,
    pool: &SeqPool,
    sequences: &mut [&mut Seq<'_>],
    lanes: &[VerifyLane<'_>],
    window: u32,
) -> Result<Vec<LaneVerifyRun>, String> {
    verify_round(model, pool, sequences, lanes, window, window, std::ptr::null(), std::ptr::null_mut(), ForcedOptions::NONE, None, None)
}

/// GitHub #713 (spec #711, test-only): [`decode_program_verify_runs`] with
/// each lane's round shape forced, `extended[i]` the extended shape for lane
/// `i` and the base shape otherwise, whatever `IGNIS_ROUND_SHAPE`, the shape
/// rule or the shape policy would choose: lanes of both shapes run one mixed
/// round, every lane of one shape that uniform round. The seam the mixed
/// round's tests force each round's mix by, so one load runs any mix with no
/// reload and no capture. No serving path calls it; the leaf refuses it on a
/// load of one shape, and a mixed round where the load cannot hold it
/// (`kernel/include/ignis_step.h`, `forced_lane_shapes`). Each run is in the
/// caller's order, its [`LaneVerifyRun::extended`] its lane's shape.
pub fn decode_program_verify_mixed(
    model: &Model,
    pool: &SeqPool,
    sequences: &mut [&mut Seq<'_>],
    lanes: &[VerifyLane<'_>],
    window: u32,
    extended: &[bool],
) -> Result<Vec<LaneVerifyRun>, String> {
    let shapes = lane_shape_flags(extended, sequences.len(), "decode_program_verify_mixed")?;
    let forced = ForcedOptions { lane_shapes: shapes.as_ptr(), ..ForcedOptions::NONE };
    verify_round(model, pool, sequences, lanes, window, window, std::ptr::null(), std::ptr::null_mut(), forced, None, None)
}

/// GitHub #713: a forced mix's flags as the decode options carry them, one a
/// lane, refused unless there is one for each of `lanes` lanes.
fn lane_shape_flags(extended: &[bool], lanes: usize, what: &str) -> Result<Vec<u8>, String> {
    if extended.len() != lanes {
        return Err(format!("{what}: {} lane shapes for {lanes} sequences", extended.len()));
    }
    Ok(extended.iter().map(|&lane| u8::from(lane)).collect())
}

/// [`decode_program_verify_runs`] with a **verify commit whose cut the host
/// decides** (GitHub #590, spec #287, ADR 0089) on every lane `host_cut_lanes`
/// marks. After the pass, before anything is committed, `cut(lane, run)` sees
/// that lane's run -- its anchor, then the drafts the target accepted -- and
/// returns how many of its tokens the commit keeps, `1..=run.len()`. The
/// draft after them waits as the lane's pending token (the round's correction
/// or bonus token when the run is kept whole), and keeps the scores of the
/// column it was drawn at, so [`repair_program`] draws it again from them as
/// it does a plain round's draw. A stop id or the reasoning redirect still
/// cut where they fall: the host only ever shortens a run.
///
/// A check-first caller keeps each run up to its grammar's first **miss**
/// and repairs the miss, which then waits. Every lane the host does not cut
/// runs the round it always did, and the round replays its verify graph as
/// it would without the host. `cut` runs on this thread, inside the leaf's
/// call; a keep outside the range, or a panic in `cut`, fails the round with
/// every lane as it was (the panic resumes here). A 27B load with a draft
/// window takes it here; the Flash-Next program's verify round takes it
/// through [`decode_flash_next_verify_cut`] (GitHub #994).
pub fn decode_program_verify_cut(
    model: &Model,
    pool: &SeqPool,
    sequences: &mut [&mut Seq<'_>],
    lanes: &[VerifyLane<'_>],
    window: u32,
    host_cut_lanes: &[bool],
    cut: &mut dyn FnMut(usize, &[i32]) -> usize,
) -> Result<Vec<LaneVerifyRun>, String> {
    verify_cut_round(model, pool, sequences, lanes, window, ForcedOptions::NONE, host_cut_lanes, cut, "decode_program_verify_cut")
}

/// GitHub #716 (spec #711, test-only): [`decode_program_verify_cut`] at the
/// round shapes [`decode_program_verify_mixed`] forces, so that a mixed round
/// carries lanes held to a grammar in either group: `cut(lane, run)` sees each
/// marked lane's run at its own shape's window, `lane` the caller's index
/// whatever the lane's row in the round, and each kept pending token keeps the
/// scores of its own group's column, which [`repair_program`] draws again from.
/// No serving path calls it.
#[allow(clippy::too_many_arguments)]
pub fn decode_program_verify_mixed_cut(
    model: &Model,
    pool: &SeqPool,
    sequences: &mut [&mut Seq<'_>],
    lanes: &[VerifyLane<'_>],
    window: u32,
    extended: &[bool],
    host_cut_lanes: &[bool],
    cut: &mut dyn FnMut(usize, &[i32]) -> usize,
) -> Result<Vec<LaneVerifyRun>, String> {
    let shapes = lane_shape_flags(extended, sequences.len(), "decode_program_verify_mixed_cut")?;
    let forced = ForcedOptions { lane_shapes: shapes.as_ptr(), ..ForcedOptions::NONE };
    verify_cut_round(model, pool, sequences, lanes, window, forced, host_cut_lanes, cut, "decode_program_verify_mixed_cut")
}

/// GitHub #590: a verify round, at the shapes `forced` names (GitHub #716),
/// whose cut the host decides on every lane `host_cut_lanes` marks; a panic in
/// `cut` resumes once the leaf has returned. `what` names the caller.
#[allow(clippy::too_many_arguments)]
fn verify_cut_round(
    model: &Model,
    pool: &SeqPool,
    sequences: &mut [&mut Seq<'_>],
    lanes: &[VerifyLane<'_>],
    window: u32,
    forced: ForcedOptions,
    host_cut_lanes: &[bool],
    cut: &mut dyn FnMut(usize, &[i32]) -> usize,
    what: &str,
) -> Result<Vec<LaneVerifyRun>, String> {
    if host_cut_lanes.len() != sequences.len() {
        return Err(format!(
            "{what}: {} host-cut flags for {} sequences",
            host_cut_lanes.len(),
            sequences.len()
        ));
    }
    let flags: Vec<u8> = host_cut_lanes.iter().map(|&cut| u8::from(cut)).collect();
    let mut context = HostCutContext { cut, panic: None };
    let runs = verify_round(
        model,
        pool,
        sequences,
        lanes,
        window,
        window,
        std::ptr::null(),
        std::ptr::null_mut(),
        forced,
        Some((&flags, &mut context)),
        None,
    );
    if let Some(payload) = context.panic.take() {
        std::panic::resume_unwind(payload);
    }
    runs
}

/// GitHub #590: what the leaf's host-cut callback reaches -- the caller's
/// cut, and a panic it raised, which must not unwind through the leaf and is
/// resumed once the leaf has returned.
struct HostCutContext<'a> {
    cut: &'a mut dyn FnMut(usize, &[i32]) -> usize,
    panic: Option<Box<dyn std::any::Any + Send>>,
}

/// GitHub #590: `ignis_decode_options::host_cut`, calling the
/// [`HostCutContext`] the options carry.
unsafe extern "C" fn host_cut_trampoline(
    context: *mut std::ffi::c_void,
    lane: u64,
    run: *const i32,
    run_count: i32,
) -> i32 {
    // SAFETY: the leaf hands back the context `decode_program_verify_cut`
    // put in the options, alive for the call, on the calling thread.
    let context = unsafe { &mut *(context as *mut HostCutContext<'_>) };
    if context.panic.is_some() || run.is_null() || run_count < 1 {
        return -1;
    }
    // SAFETY: the leaf's run is `run_count` tokens, alive for this call.
    let run = unsafe { std::slice::from_raw_parts(run, run_count as usize) };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (context.cut)(lane as usize, run))) {
        Ok(keep) => i32::try_from(keep).unwrap_or(-1),
        Err(payload) => {
            context.panic = Some(payload);
            -1
        }
    }
}

/// [`decode_program_verify_runs`], **teacher-forced** (GitHub #267): the
/// measurement seam that replays a recorded turn through real verify rounds.
/// No serving path calls it.
///
/// `forced[i]` is lane `i`'s recorded text after its anchor, `window + 1`
/// tokens (pad past the recording's end with `-1`, which no draft equals).
/// The round's pass is the ordinary one -- on a DFlash2 load the drafter
/// proposes from the lane's window -- but the lane accepts the leading drafts
/// its recorded text agrees with (at most its extent) and takes the recorded
/// token after them as the correction, so the committed run is the
/// recording's, and the sequence stands where a round that sampled that text
/// would have left it. The recorded token after the run becomes the pending
/// anchor, so the leaf refuses one outside the vocabulary: the `-1` pad is
/// taken only after a run that ends at a stop id, and leaves the sequence
/// with no pending token until a prefill gives it one -- a recording that
/// ends without a stop must carry the token after it. Under the fixed draft
/// every lane must be greedy: the round draws nothing. A Flash-Next load
/// forces through [`decode_flash_next_verify_forced`] instead (GitHub #872).
///
/// GitHub #577: under the sampled draft (ADR 0090) a lane that samples may be
/// forced too, as the lane that sampled: its drafter drafts each recorded
/// token that is one of its column's candidates, and the round takes it with
/// the probability a live round under the rule takes the token it emits,
/// min(p, q) / p ([`crate::sampled_draft::forced_verdict`]) -- exactly the live
/// round's verdict where the lane's own draws emit the recorded token, so a
/// recording of the lane's own rounds is forced back into them. Its run is
/// the recorded tokens taken, then the recorded token after them. Such a round
/// runs eagerly, and refuses before its pass a recording whose run could stop
/// at a successor outside the vocabulary (a pad that follows no stop).
pub fn decode_program_verify_forced(
    model: &Model,
    pool: &SeqPool,
    sequences: &mut [&mut Seq<'_>],
    lanes: &[VerifyLane<'_>],
    window: u32,
    forced: &[&[i32]],
) -> Result<Vec<LaneVerifyRun>, String> {
    decode_program_verify_forced_with(model, pool, sequences, lanes, window, forced, TeacherForcing::default())
}

/// GitHub #692 (spec #684, test-only): what a teacher-forced round
/// ([`decode_program_verify_forced_with`]) is asked beside its recording --
/// the numerical-class test's seam, which runs one load's rounds at either
/// round shape and offers them a text as their drafts. The default asks
/// nothing: the round of [`decode_program_verify_forced`].
#[derive(Debug, Clone, Copy, Default)]
pub struct TeacherForcing<'a> {
    /// The window of the round shape the round runs at: the load's draft
    /// window, or on a DFlash2 load past
    /// [`crate::speculation::BASE_SHAPE_DRAFT_TOKENS`] drafts the base shape's,
    /// whatever `IGNIS_ROUND_SHAPE` or a rule would choose. The leaf refuses a
    /// window no shape of the load has, and a round of more lanes than the
    /// shape runs. `None`: the shape is chosen as any round's.
    pub shape_window: Option<u32>,
    /// Each lane's drafts, `window` of them (the load's window: a round at a
    /// shape of `k` drafts reads each lane's first `k`), which the round
    /// verifies in place of the drafter's: its columns hold them, and the
    /// recording's verdict takes their leading agreement with the recording,
    /// every one where they are the recording's. A DFlash2 load's, every
    /// lane greedy; such a round runs eagerly. `None`: the drafter's.
    pub drafts: Option<&'a [&'a [i32]]>,
    /// GitHub #713: each lane's round shape, as
    /// [`decode_program_verify_mixed`] forces it, so that the round's lanes of
    /// both shapes run one mixed round, each lane's recording and drafts read
    /// at its own shape's window. `None`: the shape is chosen as any round's,
    /// or by [`TeacherForcing::shape_window`], which a forced mix refuses.
    pub lane_shapes: Option<&'a [bool]>,
}

/// [`decode_program_verify_forced`], asked `forcing` (GitHub #692): the
/// round at the shape it names, verifying the drafts it names. Test-only, as
/// that round is: no serving path calls it.
pub fn decode_program_verify_forced_with(
    model: &Model,
    pool: &SeqPool,
    sequences: &mut [&mut Seq<'_>],
    lanes: &[VerifyLane<'_>],
    window: u32,
    forced: &[&[i32]],
    forcing: TeacherForcing<'_>,
) -> Result<Vec<LaneVerifyRun>, String> {
    if forced.len() != sequences.len() {
        return Err(format!(
            "decode_program_verify_forced: {} forced runs for {} sequences",
            forced.len(),
            sequences.len()
        ));
    }
    let columns = window as usize + 1;
    if let Some(index) = forced.iter().position(|run| run.len() != columns) {
        return Err(format!(
            "decode_program_verify_forced: lane {index} forces {} tokens, not window + 1 = {columns}",
            forced[index].len()
        ));
    }
    let flat: Vec<i32> = forced.iter().flat_map(|run| run.iter().copied()).collect();
    let mut drafts = Vec::new();
    if let Some(forced_drafts) = forcing.drafts {
        if forced_drafts.len() != sequences.len() {
            return Err(format!(
                "decode_program_verify_forced: {} forced draft rows for {} sequences",
                forced_drafts.len(),
                sequences.len()
            ));
        }
        if let Some(index) = forced_drafts.iter().position(|row| row.len() != window as usize) {
            return Err(format!(
                "decode_program_verify_forced: lane {index} forces {} drafts, not the window {window}",
                forced_drafts[index].len()
            ));
        }
        drafts = forced_drafts.iter().flat_map(|row| row.iter().copied()).collect();
    }
    let shapes = match forcing.lane_shapes {
        Some(extended) => lane_shape_flags(extended, sequences.len(), "decode_program_verify_forced")?,
        None => Vec::new(),
    };
    let options = ForcedOptions {
        tokens: flat.as_ptr(),
        drafts: if forcing.drafts.is_some() { drafts.as_ptr() } else { std::ptr::null() },
        shape_window: forcing.shape_window.unwrap_or(0),
        lane_shapes: if forcing.lane_shapes.is_some() { shapes.as_ptr() } else { std::ptr::null() },
    };
    verify_round(model, pool, sequences, lanes, window, window, std::ptr::null(), std::ptr::null_mut(), options, None, None)
}

/// A teacher-forced round's inputs as the decode options carry them
/// (`forced_tokens`, and GitHub #692's `forced_drafts` and
/// `forced_shape_window`), and GitHub #713's forced lane shapes, which a live
/// round rides too: all null on every round no test forces.
#[derive(Clone, Copy)]
struct ForcedOptions {
    tokens: *const i32,
    drafts: *const i32,
    shape_window: u32,
    lane_shapes: *const u8,
}

impl ForcedOptions {
    const NONE: Self =
        Self { tokens: std::ptr::null(), drafts: std::ptr::null(), shape_window: 0, lane_shapes: std::ptr::null() };
}

/// GitHub #307 (spec flash-next/07): one Flash-Next verify round at the
/// width's `window` ([`crate::speculation::flash_next_window`]), each lane's
/// drafts its own (a test's fake drafter; empty: extent 0), with every
/// lane's n-gram table rows for its `window + 1` columns -- the anchor, its
/// drafts, then anything (the anchor again) up to the window --
/// `[lanes][window + 1][heads][row bytes]`, hashed on the lane's context as if the
/// columns were committed in order. `drafted` is the width's window: the
/// drafts each lane's next round is handed (its run's `next_drafts`), the
/// round's `window` itself but on a DFlash2 load (GitHub #829), whose round
/// may verify fewer.
///
/// `out_logits` (GitHub #329 item 5), if `Some`, receives every column's BF16
/// logits row, `[lanes][window + 1][vocab]` exactly, as the accept read
/// them: a measurement's copy of the round's logits.
pub fn decode_flash_next_verify(
    model: &Model,
    pool: &SeqPool,
    sequences: &mut [&mut Seq<'_>],
    lanes: &[VerifyLane<'_>],
    window: u32,
    drafted: u32,
    ngram_rows: &[u8],
    out_logits: Option<&mut [u16]>,
) -> Result<Vec<LaneVerifyRun>, String> {
    let columns = window as usize + 1;
    if ngram_rows.len() != sequences.len() * columns * model.ngram_token_bytes() {
        return Err(format!(
            "decode_flash_next_verify: {} n-gram row bytes for {} lanes of {columns} columns of {} bytes",
            ngram_rows.len(),
            sequences.len(),
            model.ngram_token_bytes()
        ));
    }
    let out_logits =
        out_logits_ptr(out_logits, sequences.len() * columns, model.vocab(), "decode_flash_next_verify")?;
    verify_round(model, pool, sequences, lanes, window, drafted, ngram_rows.as_ptr(), out_logits, ForcedOptions::NONE, None, None)
}

/// GitHub #872: [`decode_flash_next_verify`], **teacher-forced** as
/// [`decode_program_verify_forced`] is on the 27B, every lane greedy:
/// `forced[i]` is lane `i`'s text after its anchor, `window + 1` tokens. The
/// pass runs unchanged, then each lane accepts the leading drafts its text
/// agrees with and takes the text's token after them as the correction, so
/// the run committed is the text's and its next token is the lane's pending
/// one. The measurement seam of the KLD gate's writing route; no serving path
/// calls it. The leaf refuses it on a load with a drafter or a draft
/// vocabulary (a verify-only load's round is the one it forces).
#[allow(clippy::too_many_arguments)]
pub fn decode_flash_next_verify_forced(
    model: &Model,
    pool: &SeqPool,
    sequences: &mut [&mut Seq<'_>],
    lanes: &[VerifyLane<'_>],
    window: u32,
    ngram_rows: &[u8],
    forced: &[&[i32]],
    out_logits: Option<&mut [u16]>,
) -> Result<Vec<LaneVerifyRun>, String> {
    let columns = window as usize + 1;
    if forced.len() != sequences.len() {
        return Err(format!("decode_flash_next_verify_forced: {} forced runs for {} sequences", forced.len(), sequences.len()));
    }
    if let Some(index) = forced.iter().position(|run| run.len() != columns) {
        return Err(format!(
            "decode_flash_next_verify_forced: lane {index} forces {} tokens, not window + 1 = {columns}",
            forced[index].len()
        ));
    }
    if ngram_rows.len() != sequences.len() * columns * model.ngram_token_bytes() {
        return Err(format!(
            "decode_flash_next_verify_forced: {} n-gram row bytes for {} lanes of {columns} columns of {} bytes",
            ngram_rows.len(),
            sequences.len(),
            model.ngram_token_bytes()
        ));
    }
    let out_logits =
        out_logits_ptr(out_logits, sequences.len() * columns, model.vocab(), "decode_flash_next_verify_forced")?;
    let flat: Vec<i32> = forced.iter().flat_map(|run| run.iter().copied()).collect();
    let options = ForcedOptions { tokens: flat.as_ptr(), ..ForcedOptions::NONE };
    verify_round(model, pool, sequences, lanes, window, window, ngram_rows.as_ptr(), out_logits, options, None, None)
}

/// GitHub #820: [`decode_flash_next_verify`] with every column's n-gram rows
/// written by `fill` when the round asks for them
/// (`ignis_program_decode_deferred`): after the pass's launch on a load whose
/// verify graphs hold the n-gram gate, the pass waiting for them on the card
/// for as long as the fill takes; before the round's staging otherwise. A
/// fill that fails fails the round, its error first.
pub fn decode_flash_next_verify_deferred(
    model: &Model,
    pool: &SeqPool,
    sequences: &mut [&mut Seq<'_>],
    lanes: &[VerifyLane<'_>],
    window: u32,
    drafted: u32,
    fill: &mut dyn FnMut(&mut [u8]) -> Result<(), String>,
) -> Result<Vec<LaneVerifyRun>, String> {
    let mut state = crate::step_abi::RowsFill::new(fill);
    let source = state.source();
    let runs = verify_round(
        model,
        pool,
        sequences,
        lanes,
        window,
        drafted,
        std::ptr::null(),
        std::ptr::null_mut(),
        ForcedOptions::NONE,
        None,
        Some(&source),
    );
    rows_first(&mut state, runs)
}

/// GitHub #994 (spec #997): [`decode_flash_next_verify`] with a **verify
/// commit whose cut the host decides** on every lane `host_cut_lanes` marks,
/// as [`decode_program_verify_cut`] is on the 27B: after the pass `cut(lane,
/// run)` sees that lane's run -- its anchor, then the drafts the target
/// accepted -- and returns how many of its tokens the commit keeps,
/// `1..=run.len()`; the draft after them waits as the lane's pending token,
/// with the scores of the column it was drawn at kept for [`repair_program`].
/// Every lane the host does not cut runs the round it always did, its graph
/// replayed. Qwen4-35B-A3B's program takes it on a load with either drafter;
/// a keep outside the range, or a panic in `cut`, fails the round (the panic
/// resumes here). `out_logits` is [`decode_flash_next_verify`]'s.
#[allow(clippy::too_many_arguments)]
pub fn decode_flash_next_verify_cut(
    model: &Model,
    pool: &SeqPool,
    sequences: &mut [&mut Seq<'_>],
    lanes: &[VerifyLane<'_>],
    window: u32,
    drafted: u32,
    ngram_rows: &[u8],
    out_logits: Option<&mut [u16]>,
    host_cut_lanes: &[bool],
    cut: &mut dyn FnMut(usize, &[i32]) -> usize,
) -> Result<Vec<LaneVerifyRun>, String> {
    let columns = window as usize + 1;
    if ngram_rows.len() != sequences.len() * columns * model.ngram_token_bytes() {
        return Err(format!(
            "decode_flash_next_verify_cut: {} n-gram row bytes for {} lanes of {columns} columns of {} bytes",
            ngram_rows.len(),
            sequences.len(),
            model.ngram_token_bytes()
        ));
    }
    let out_logits =
        out_logits_ptr(out_logits, sequences.len() * columns, model.vocab(), "decode_flash_next_verify_cut")?;
    let lanes_of = sequences.len();
    cut_by_host(host_cut_lanes, lanes_of, cut, "decode_flash_next_verify_cut", |host_cut| {
        verify_round(
            model,
            pool,
            sequences,
            lanes,
            window,
            drafted,
            ngram_rows.as_ptr(),
            out_logits,
            ForcedOptions::NONE,
            Some(host_cut),
            None,
        )
    })
}

/// GitHub #994: [`decode_flash_next_verify_deferred`] with the host's cut of
/// [`decode_flash_next_verify_cut`]: the serving leaf's round with a lane held
/// to a grammar.
#[allow(clippy::too_many_arguments)]
pub fn decode_flash_next_verify_deferred_cut(
    model: &Model,
    pool: &SeqPool,
    sequences: &mut [&mut Seq<'_>],
    lanes: &[VerifyLane<'_>],
    window: u32,
    drafted: u32,
    fill: &mut dyn FnMut(&mut [u8]) -> Result<(), String>,
    host_cut_lanes: &[bool],
    cut: &mut dyn FnMut(usize, &[i32]) -> usize,
) -> Result<Vec<LaneVerifyRun>, String> {
    let mut state = crate::step_abi::RowsFill::new(fill);
    let source = state.source();
    let lanes_of = sequences.len();
    let runs = cut_by_host(host_cut_lanes, lanes_of, cut, "decode_flash_next_verify_deferred_cut", |host_cut| {
        verify_round(
            model,
            pool,
            sequences,
            lanes,
            window,
            drafted,
            std::ptr::null(),
            std::ptr::null_mut(),
            ForcedOptions::NONE,
            Some(host_cut),
            Some(&source),
        )
    });
    rows_first(&mut state, runs)
}

/// GitHub #994: `round` with the host's cut of every lane `host_cut_lanes`
/// marks (one flag a lane of `lanes`) in its options; a panic in `cut`
/// resumes once the leaf has returned. `what` names the caller.
fn cut_by_host<T>(
    host_cut_lanes: &[bool],
    lanes: usize,
    cut: &mut dyn FnMut(usize, &[i32]) -> usize,
    what: &str,
    round: impl FnOnce((&[u8], &mut HostCutContext<'_>)) -> Result<T, String>,
) -> Result<T, String> {
    if host_cut_lanes.len() != lanes {
        return Err(format!("{what}: {} host-cut flags for {lanes} sequences", host_cut_lanes.len()));
    }
    let flags: Vec<u8> = host_cut_lanes.iter().map(|&cut| u8::from(cut)).collect();
    let mut context = HostCutContext { cut, panic: None };
    let result = round((&flags, &mut context));
    if let Some(payload) = context.panic.take() {
        std::panic::resume_unwind(payload);
    }
    result
}

fn verify_round(
    model: &Model,
    pool: &SeqPool,
    sequences: &mut [&mut Seq<'_>],
    lanes: &[VerifyLane<'_>],
    window: u32,
    drafted: u32,
    ngram_rows: *const u8,
    out_logits: *mut u16,
    forced: ForcedOptions,
    host_cut: Option<(&[u8], &mut HostCutContext<'_>)>,
    source: Option<&ffi::IgnisNgramRowsSource>,
) -> Result<Vec<LaneVerifyRun>, String> {
    if lanes.len() != sequences.len() {
        return Err(format!(
            "decode_program_verify: {} lanes for {} sequences",
            lanes.len(),
            sequences.len()
        ));
    }
    if window == 0 {
        return Err(
            "decode_program_verify: window 0 is today's round, not a verify round -- use decode_program_batch_sampled"
                .to_string(),
        );
    }
    let width = window as usize;
    for (index, lane) in lanes.iter().enumerate() {
        if lane.drafts.len() > width {
            return Err(format!(
                "decode_program_verify: lane {index} proposes {} drafts for a window of {window}",
                lane.drafts.len()
            ));
        }
    }
    let mut handles: Vec<*mut IgnisSeq> = sequences.iter_mut().map(|seq| seq.handle()).collect();
    let params: Vec<ffi::IgnisSamplingParams> = lanes
        .iter()
        .map(|lane| {
            let redirect = Redirect {
                stop_ids: lane.stop_ids,
                close_id: lane.reasoning_close,
            };
            redirect.arm(ffi::IgnisSamplingParams {
                remaining_tokens: lane.remaining_tokens,
                ..lane.sampling.to_ffi()
            })
        })
        .collect();
    // Row-major `[batch][window]`, each lane's proposals first, the rest
    // unread past its count.
    let mut drafts = vec![0i32; handles.len() * width];
    let mut draft_counts = vec![0u32; handles.len()];
    for (index, lane) in lanes.iter().enumerate() {
        drafts[index * width..index * width + lane.drafts.len()].copy_from_slice(lane.drafts);
        draft_counts[index] = lane.drafts.len() as u32;
    }
    let mut tokens = vec![-1i32; handles.len() * (width + 1)];
    let mut committed = vec![0i32; handles.len()];
    let mut extents = vec![0u32; handles.len()];
    // GitHub #829: the next round's drafts, and their stated chances, at the
    // width's window `drafted`.
    if drafted < window {
        return Err(format!("decode_program_verify: the next drafts' window {drafted} is narrower than the round's {window}"));
    }
    let mut next_drafts = vec![-1i32; handles.len() * drafted as usize];
    let mut next_chances = vec![0.0f32; handles.len() * drafted as usize];
    let mut redirected = vec![0i32; handles.len()];
    // GitHub #712: each lane's shape; a round that writes none (Flash-Next's)
    // leaves every lane at the base shape.
    let mut lane_shapes = vec![0u32; handles.len()];
    let mut shape_asks = 0u32;
    // No proposal on any lane is a null seam: every lane at extent 0 under a
    // caller-fed load, the drafter's own proposals under DFlash2.
    let proposes = lanes.iter().any(|lane| !lane.drafts.is_empty());
    let options = ffi::IgnisDecodeOptions {
        size: std::mem::size_of::<ffi::IgnisDecodeOptions>() as u32,
        speculative_window: window,
        drafts: if proposes { drafts.as_ptr() } else { std::ptr::null() },
        draft_counts: if proposes { draft_counts.as_ptr() } else { std::ptr::null() },
        out_committed_counts: committed.as_mut_ptr(),
        out_extents: extents.as_mut_ptr(),
        // GitHub #242: a verify round refuses a permitted set outright, so
        // there is no probability for it to report.
        out_permitted_probs: std::ptr::null_mut(),
        ngram_rows,
        out_drafts: next_drafts.as_mut_ptr(),
        out_reasoning_redirected: redirected.as_mut_ptr(),
        out_logits,
        forced_tokens: forced.tokens,
        // GitHub #590: none on every round no lane of which the host cuts.
        host_cut_lanes: host_cut.as_ref().map_or(std::ptr::null(), |(flags, _)| flags.as_ptr()),
        host_cut: host_cut.as_ref().map(|_| host_cut_trampoline as unsafe extern "C" fn(_, _, _, _) -> _),
        host_cut_context: host_cut.map_or(std::ptr::null_mut(), |(_, context)| {
            context as *mut HostCutContext<'_> as *mut std::ffi::c_void
        }),
        forced_drafts: forced.drafts,
        forced_shape_window: forced.shape_window,
        out_lane_shapes: lane_shapes.as_mut_ptr(),
        out_shape_asks: &mut shape_asks,
        forced_lane_shapes: forced.lane_shapes,
        out_draft_chances: next_chances.as_mut_ptr(),
    };
    let rc = unsafe { decode_call(model, pool, &mut handles, &params, &mut tokens, &options, source) };
    if rc != 0 {
        return Err(last_error());
    }
    Ok(crate::verify_run::RoundOutputs {
        window: width,
        drafted: drafted as usize,
        tokens: &tokens,
        committed: &committed,
        extents: &extents,
        next_drafts: &next_drafts,
        next_chances: &next_chances,
        redirected: &redirected,
        lane_shapes: &lane_shapes,
        shape_asks,
    }
    .runs())
}

/// A media item's device-resident encoder output (GitHub #178): the
/// `[hidden, columns]` merged columns the media encode step wrote into the
/// load's vision reservation. The reservation holds one at a time, so an
/// embedding is dropped (released) as soon as its last placeholder column is
/// prefilled.
pub struct MediaEmbedding<'m> {
    handle: *mut ffi::IgnisMediaEmbedding,
    _model: PhantomData<&'m Model>,
}

// The handle is a plain leaf-owned record; like `Seq`, it is driven from the
// single scheduler thread.
unsafe impl Send for MediaEmbedding<'_> {}

impl MediaEmbedding<'_> {
    /// The embedding's merged columns.
    pub fn columns(&self) -> u32 {
        unsafe { ffi::ignis_media_embedding_columns(self.handle) }
    }

    /// The embedding's `[hidden, columns]` BF16 bits, in column order, read
    /// back from wherever the load's vision residency put the pool (GitHub
    /// #414): what two loads' embeddings are compared by, byte for byte.
    /// `hidden` is the model's ([`crate::compute::ModelConfig::hidden`]).
    pub fn read_bits(&self, hidden: u64) -> Result<Vec<u16>, String> {
        let mut out = vec![0u16; self.columns() as usize * hidden as usize];
        let rc = unsafe {
            ffi::ignis_media_embedding_read(self.handle, out.as_mut_ptr(), (out.len() * 2) as u64)
        };
        if rc != 0 {
            return Err(media_last_error());
        }
        Ok(out)
    }

    /// Detach the embedding from its model's borrow.
    ///
    /// # Safety
    ///
    /// The model must outlive the returned embedding.
    pub unsafe fn into_static(self) -> MediaEmbedding<'static> {
        let handle = self.handle;
        std::mem::forget(self);
        MediaEmbedding {
            handle,
            _model: PhantomData,
        }
    }
}

impl<'m> MediaEmbedding<'m> {
    /// [`MediaEmbedding::read_bits`]' inverse (GitHub #557): `columns` --
    /// BF16 bits, `[count][hidden]` at the model's hidden width, which the
    /// leaf holds them to -- placed in the load's embedding pool as an
    /// embedding, where an encode would write the tower's: what lets a test
    /// drive a multimodal prefill with columns it knows on a load whose tower
    /// is not bound. The error carries the leaf's code beside its message,
    /// [`MEDIA_ENCODE_POOL_FULL`] as an encode's.
    ///
    /// Test-only, as `FlashNextEngine::decode_standing` is: its one caller is
    /// `FlashNextEngine::place_media`, which integration tests outside the
    /// crate call. No serving path places columns.
    #[doc(hidden)]
    pub fn place(model: &'m Model, columns: &[u16]) -> Result<Self, (i32, String)> {
        let mut handle = std::ptr::null_mut();
        let bytes = std::mem::size_of_val(columns) as u64;
        let rc = unsafe { ffi::ignis_media_embedding_place(model.handle(), columns.as_ptr(), bytes, &mut handle) };
        if rc != 0 {
            return Err((rc, media_last_error()));
        }
        Ok(MediaEmbedding {
            handle,
            _model: PhantomData,
        })
    }
}

impl Drop for MediaEmbedding<'_> {
    fn drop(&mut self) {
        unsafe { ffi::ignis_media_embedding_release(self.handle) }
    }
}

fn media_last_error() -> String {
    let message = unsafe { CStr::from_ptr(ffi::ignis_media_last_error()) };
    message.to_string_lossy().into_owned()
}

pub use crate::vision::MEDIA_ENCODE_POOL_FULL;

/// Run the media encode step (GitHub #178) over one item: its row-major BF16
/// patch rows on `grid` and the encoder control
/// ([`crate::vision::vision_item_control`]) computed for that grid.
///
/// The error carries the leaf's return code beside its message, because
/// [`MEDIA_ENCODE_POOL_FULL`] is the one a caller acts on rather than
/// reports (GitHub #243).
pub fn encode_media<'m>(
    model: &'m Model,
    grid: Grid,
    patches: &[u16],
    control: &VisionItemControl,
) -> Result<MediaEmbedding<'m>, (i32, String)> {
    let raw = grid.raw_patches() as usize;
    if patches.len() != raw * ignis_artifact::vision::PATCH_FEATURES {
        return Err((
            -1,
            format!(
                "encode_media: {} patch values for a {}x{}x{} grid",
                patches.len(),
                grid.t,
                grid.h,
                grid.w
            ),
        ));
    }
    if control.patches as usize != raw
        || control.position_ids.len() != 2 * raw
        || control.position_table_indices.len() != 4 * raw
        || control.position_table_weights.len() != 4 * raw
        || control.cu_seqlens.len() != grid.t as usize + 1
    {
        return Err((
            -1,
            "encode_media: the control does not describe the grid".to_string(),
        ));
    }
    let input = ffi::IgnisMediaEncodeInput {
        size: std::mem::size_of::<ffi::IgnisMediaEncodeInput>() as u32,
        grid_t: grid.t,
        grid_h: grid.h,
        grid_w: grid.w,
        patches: patches.as_ptr(),
        position_ids: control.position_ids.as_ptr(),
        cu_seqlens: control.cu_seqlens.as_ptr(),
        position_table_indices: control.position_table_indices.as_ptr(),
        position_table_weights: control.position_table_weights.as_ptr(),
    };
    let mut handle = std::ptr::null_mut();
    let rc = unsafe { ffi::ignis_media_encode(model.handle(), &input, &mut handle) };
    if rc != 0 {
        return Err((rc, media_last_error()));
    }
    Ok(MediaEmbedding {
        handle,
        _model: PhantomData,
    })
}

/// One span of a multimodal prompt for [`prefill_program_multimodal`]
/// (GitHub #178).
#[derive(Clone, Copy)]
pub struct MultimodalPrefill<'a> {
    /// Axis-major `[3, tokens]` positions the span rotates at.
    pub positions: &'a [i32],
    /// The prompt's rope delta, which every later decode round applies.
    pub rope_delta: i32,
    /// The media columns the span's placeholders take, if it covers any.
    pub media: Option<SpanMediaColumns<'a>>,
    /// GitHub #624: the axes the position before the span rotated at (the
    /// prompt's positions one column before the span), for a span that
    /// continues a sequence: a load with the 27B's MTP head refuses such a
    /// span without them, and every other load leaves them unread.
    pub previous: Option<&'a [i32; 3]>,
}

/// One **attention readout** a span asks for (GitHub #260, ADR 0038): what
/// to read, and where the scores go — one slot per key of the query's span,
/// and one per head of its head set (GitHub #263, ADR 0038), with the four
/// neighbours of an image's set (GitHub #264) or the rows of a set read in
/// rows (GitHub #275, ADR 0041).
pub struct AttentionReadout<'a> {
    pub query: &'a crate::pointing::AttentionQuery,
    pub scores: &'a mut [f32],
    /// `query.set`'s heads' argmax key indices; empty when it names no set.
    pub set_argmax: &'a mut [u32],
    /// Each head's score at its own argmax (GitHub #264); empty with no set.
    pub set_peak: &'a mut [f32],
    /// Four scores a head: the argmax's left, right, up and down neighbours
    /// in the image grid, `NaN` for one off it (GitHub #264). Empty for a
    /// set read in rows.
    pub set_neighbours: &'a mut [f32],
    /// Every head's row, `[heads][key_count]` (GitHub #275); empty unless the
    /// set is read in rows.
    pub set_rows: &'a mut [f32],
}

/// A media item's columns placed over a span's placeholder rows.
#[derive(Clone, Copy)]
pub struct SpanMediaColumns<'a> {
    pub embedding: &'a MediaEmbedding<'a>,
    /// The embedding column of the first placeholder.
    pub first_column: u32,
    /// Span-relative placeholder positions, strictly increasing.
    pub scatter_indices: &'a [i32],
}

/// [`prefill_program_sampled`] over a span of a multimodal prompt (GitHub
/// #178): the chunked route, rotated at the span's three-axis positions, with
/// the media columns scattered over its placeholder rows. The sequence keeps
/// the span's rope delta for every later decode round.
///
/// `permitted` is [`prefill_program_permitted`]'s, and is here because the
/// evidence a **program** is put to is normally an image: spec 06's `point`
/// is a screenshot and a question, and a constrained run wired only to the
/// text path could not answer one. Empty for an ordinary prefill, and the
/// returned probability is then 0.
///
/// `attention` is the **attention readout** (GitHub #260), read at the span's
/// last position; `None` asks for none and costs nothing. The returned flag
/// is whether the leaf could read the keys it names — `false` (and `false`
/// for no readout) leaves the scores unwritten and the prefill standing.
///
/// `redirect` is the draw's reasoning redirect (GitHub #315): a chat turn
/// about an image starts inside its reasoning as a text one does.
///
/// `drafter_floor` is [`prefill_program_draw`]'s (GitHub #506): an image's
/// span taps the drafter's window by the same rule as a text one. So are
/// `next_prompt_token` and `keeps_draw` (GitHub #519, #520): an image's
/// intermediate span draws nothing either, unless an image retains it. So is
/// `keeps_scores` (GitHub #287): a request about an image may be held to a
/// grammar.
#[allow(clippy::too_many_arguments)]
pub fn prefill_program_multimodal(
    model: &Model,
    pool: &SeqPool,
    sequence: &mut Seq<'_>,
    token_ids: &[i32],
    start_position: u64,
    drafter_floor: u64,
    next_prompt_token: Option<TokenId>,
    keeps_draw: bool,
    keeps_scores: bool,
    draw: LaneDraw<'_>,
    span: MultimodalPrefill<'_>,
    out_logits: Option<&mut [f32]>,
    attention: Option<AttentionReadout<'_>>,
) -> Result<(SpanDraw, bool), String> {
    prefill_program_reading(
        "prefill_program_multimodal",
        model,
        pool,
        sequence,
        token_ids,
        start_position,
        drafter_floor,
        next_prompt_token,
        keeps_draw,
        keeps_scores,
        draw,
        Some(span),
        out_logits,
        attention,
    )
}

/// [`prefill_program_permitted`] over a **text** span with an attention
/// readout (GitHub #275, ADR 0041): a `locate` reads a text state's keys the
/// way a head `point` reads an image's ([`prefill_program_multimodal`]),
/// on the chunked route. `permitted` empty is an ordinary prefill.
///
/// Returns the permitted draw's probability (0 with no set) and whether it
/// was redirected (GitHub #315), and whether the leaf could read the keys
/// the readout names. `drafter_floor`, `next_prompt_token` and `keeps_draw`
/// are [`prefill_program_draw`]'s: a readout is the prompt's last span's, so
/// the leaf refuses one with a next token.
#[allow(clippy::too_many_arguments)]
pub fn prefill_program_attention(
    model: &Model,
    pool: &SeqPool,
    sequence: &mut Seq<'_>,
    token_ids: &[i32],
    start_position: u64,
    drafter_floor: u64,
    next_prompt_token: Option<TokenId>,
    keeps_draw: bool,
    draw: LaneDraw<'_>,
    out_logits: Option<&mut [f32]>,
    attention: AttentionReadout<'_>,
) -> Result<(SpanDraw, bool), String> {
    prefill_program_reading(
        "prefill_program_attention",
        model,
        pool,
        sequence,
        token_ids,
        start_position,
        drafter_floor,
        next_prompt_token,
        keeps_draw,
        // A readout's question is never held to a grammar.
        false,
        draw,
        None,
        out_logits,
        Some(attention),
    )
}

/// A span of a multimodal prompt in `options` (GitHub #178; GitHub #557
/// shares it with Flash-Next's prefill): its axis-major `[3, tokens]`
/// positions, its rope delta and its media columns. The positions must be
/// the span's own, three per token: the leaf reads them by the span's count.
fn arm_multimodal(
    what: &str,
    options: &mut ffi::IgnisPrefillOptions,
    span: MultimodalPrefill<'_>,
    tokens: usize,
) -> Result<(), String> {
    if span.positions.len() != 3 * tokens {
        return Err(format!("{what}: {} positions for {} tokens", span.positions.len(), tokens));
    }
    let (media, scatter, count, first_column) = match span.media {
        Some(columns) => (
            columns.embedding.handle as *const ffi::IgnisMediaEmbedding,
            columns.scatter_indices.as_ptr(),
            columns.scatter_indices.len() as u32,
            columns.first_column,
        ),
        None => (std::ptr::null(), std::ptr::null(), 0, 0),
    };
    options.mrope_positions = span.positions.as_ptr();
    options.rope_delta = span.rope_delta;
    options.media_column_count = count;
    options.media = media;
    options.media_scatter_indices = scatter;
    options.media_first_column = first_column;
    options.mrope_previous = span.previous.map_or(std::ptr::null(), |axes| axes.as_ptr());
    Ok(())
}

/// GitHub #263: a readout's head set as the ABI's i32s -- its heads' layers
/// and query heads, its excluded keys, and the argmax slots the leaf writes --
/// built only for a readout that names one; every other prefill passes empty
/// vectors, which allocate nothing.
#[derive(Default)]
struct SetSlots {
    ordinals: Vec<i32>,
    heads: Vec<i32>,
    excluded: Vec<i32>,
    argmax: Vec<i32>,
}

impl SetSlots {
    fn of(query: &crate::pointing::AttentionQuery) -> Self {
        let Some(set) = query.set.as_ref() else {
            return Self::default();
        };
        Self {
            ordinals: set.heads.iter().map(|h| h.gqa_ordinal as i32).collect(),
            heads: set.heads.iter().map(|h| h.query_head as i32).collect(),
            excluded: set.excluded().iter().map(|&key| key as i32).collect(),
            argmax: vec![-1; set.heads.len()],
        }
    }
}

/// `attention`, if any, armed in `options` (GitHub #260, #263, #264, #275),
/// on either program (GitHub #1020): its layer, head and span, its score
/// slots and `read`, and its head set through `slots`, with the peaks and the
/// neighbours of an image's set or the rows of a set read in rows. `slots`
/// and `read` must outlive the prefill call the options go to. Returns where
/// the set's argmax goes, for [`hand_back_argmax`] after that call; `None`
/// with no readout, which arms nothing and allocates nothing.
fn arm_attention<'r>(
    what: &str,
    options: &mut ffi::IgnisPrefillOptions,
    attention: Option<AttentionReadout<'r>>,
    slots: &mut SetSlots,
    read: &mut i32,
) -> Result<Option<&'r mut [u32]>, String> {
    use crate::pointing::SetRead;
    let Some(readout) = attention else {
        return Ok(None);
    };
    *slots = SetSlots::of(readout.query);
    if readout.scores.len() != readout.query.key_count as usize {
        return Err(format!(
            "{what}: {} score slots for an attention readout of {} keys",
            readout.scores.len(),
            readout.query.key_count
        ));
    }
    options.attention_gqa_ordinal = readout.query.head.gqa_ordinal as i32;
    options.attention_query_head = readout.query.head.query_head as i32;
    options.attention_key_begin = i64::from(readout.query.key_begin);
    options.attention_key_count = i64::from(readout.query.key_count);
    options.out_attention_scores = readout.scores.as_mut_ptr();
    options.out_attention_read = read;
    let named = readout.query.set.as_ref().map_or(0, |set| set.heads.len());
    let (neighbours, rows) = match readout.query.set.as_ref().map(|set| &set.read) {
        Some(SetRead::Rows) => (0, named * readout.query.key_count as usize),
        _ => (4 * named, 0),
    };
    if readout.set_argmax.len() != named
        || readout.set_peak.len() != named
        || readout.set_neighbours.len() != neighbours
        || readout.set_rows.len() != rows
    {
        return Err(format!(
            "{what}: {} argmax, {} peak, {} neighbour and {} row slots for a head set of {named} heads, which \
             needs {named}, {named}, {neighbours} and {rows}",
            readout.set_argmax.len(),
            readout.set_peak.len(),
            readout.set_neighbours.len(),
            readout.set_rows.len()
        ));
    }
    if let Some(set) = &readout.query.set {
        options.attention_set_count = set.heads.len() as u32;
        options.attention_set_gqa_ordinals = slots.ordinals.as_ptr();
        options.attention_set_query_heads = slots.heads.as_ptr();
        options.attention_excluded_count = slots.excluded.len() as u32;
        options.attention_excluded = if slots.excluded.is_empty() { std::ptr::null() } else { slots.excluded.as_ptr() };
        options.out_attention_set_argmax = slots.argmax.as_mut_ptr();
        options.out_attention_set_peak = readout.set_peak.as_mut_ptr();
        match &set.read {
            SetRead::Peaks { grid_cols, .. } => {
                options.attention_grid_cols = *grid_cols;
                options.out_attention_set_neighbours = readout.set_neighbours.as_mut_ptr();
            }
            // GitHub #275: a text span is no grid — no columns, no
            // neighbours — and every head's row comes back instead.
            SetRead::Rows => options.out_attention_set_rows = readout.set_rows.as_mut_ptr(),
        }
    }
    Ok(Some(readout.set_argmax))
}

/// The set's argmax the leaf wrote into `slots`, into the readout's own
/// slots ([`arm_attention`]); nothing for a prefill without a readout.
fn hand_back_argmax(argmax: Option<&mut [u32]>, slots: &SetSlots) {
    if let Some(argmax) = argmax {
        for (slot, &key) in argmax.iter_mut().zip(&slots.argmax) {
            *slot = key as u32;
        }
    }
}

/// The one prefill both readout entry points share: a text span (`span`
/// `None`) or a multimodal one, with the attention readout armed from
/// `attention` when it names one.
#[allow(clippy::too_many_arguments)]
fn prefill_program_reading(
    what: &str,
    model: &Model,
    pool: &SeqPool,
    sequence: &mut Seq<'_>,
    token_ids: &[i32],
    start_position: u64,
    drafter_floor: u64,
    next_prompt_token: Option<TokenId>,
    keeps_draw: bool,
    keeps_scores: bool,
    draw: LaneDraw<'_>,
    span: Option<MultimodalPrefill<'_>>,
    out_logits: Option<&mut [f32]>,
    attention: Option<AttentionReadout<'_>>,
) -> Result<(SpanDraw, bool), String> {
    let mut share = f32::NAN;
    let (params, measures) = draw.to_prefill_ffi(what, &mut share)?;
    let mut probability = 0f32;
    let mut redirected = 0i32;
    let mut read = 0i32;
    let mut options = ffi::IgnisPrefillOptions {
        out_permitted_prob: &mut probability,
        out_reasoning_redirected: &mut redirected,
        drafter_floor,
        next_prompt_token: next_prompt_token_field(what, next_prompt_token)?,
        keeps_draw: i32::from(keeps_draw),
        keeps_scores: i32::from(keeps_scores),
        ..PrefillRoute::Chunked.to_options(ComputePolicy::EngineDefault)
    };
    if let Some(span) = span {
        arm_multimodal(what, &mut options, span, token_ids.len())?;
    }
    let mut slots = SetSlots::default();
    let attention_set = arm_attention(what, &mut options, attention, &mut slots, &mut read)?;
    let logits_ptr = match out_logits {
        Some(buf) => buf.as_mut_ptr(),
        None => std::ptr::null_mut(),
    };
    let rc = unsafe {
        ffi::ignis_program_prefill(
            model.handle(),
            pool.handle(),
            sequence.handle(),
            token_ids.as_ptr(),
            token_ids.len() as u64,
            start_position,
            &params,
            &options,
            logits_ptr,
        )
    };
    if rc != 0 {
        return Err(last_error());
    }
    hand_back_argmax(attention_set, &slots);
    let drawn = SpanDraw {
        probability,
        measured: crate::step_abi::measured_share(measures, share),
        redirected: redirected == 1,
    };
    Ok((drawn, read == 1))
}

/// How long the GPU has worked on the load's prompts and rounds, by its own
/// clock and with no tracer (GitHub #811): Flash-Next's program under
/// `IGNIS_ROUND_TIMING=1` ([`crate::chain_timing`]), from its last graph
/// capture; zero on any other load and without the switch.
pub fn gpu_worked(model: &Model) -> std::time::Duration {
    std::time::Duration::from_nanos(unsafe { ffi::ignis_program_gpu_worked(model.handle()) })
}

/// The rounds' graph launches and the time around them, by kind (GitHub
/// #836), from the same capture, under the same switch
/// ([`crate::chain_timing::Launches`]).
pub fn launch_waited(model: &Model) -> crate::chain_timing::LaunchWait {
    let mut out = ffi::IgnisLaunchWait::default();
    unsafe { ffi::ignis_program_launch_wait(model.handle(), &mut out) };
    let ns = std::time::Duration::from_nanos;
    std::array::from_fn(|k| crate::chain_timing::Launches {
        n: out.launches[k],
        card: ns(out.card_nanos[k]),
        staged: ns(out.staged_nanos[k]),
        copies: ns(out.copies_nanos[k]),
        call: ns(out.call_nanos[k]),
        flush: ns(out.flush_nanos[k]),
        worked: ns(out.worked_nanos[k]),
    })
}

/// Read full-program telemetry without exposing a device pointer or stream.
pub fn program_stats(model: &Model, pool: &SeqPool) -> Result<ProgramStats, String> {
    let mut stats = ffi::IgnisProgramStats::default();
    let rc = unsafe { ffi::ignis_program_stats(model.handle(), pool.handle(), &mut stats) };
    if rc != 0 {
        return Err(last_error());
    }
    Ok(ProgramStats {
        vram_bytes: stats.vram_bytes,
        last_step_micros: stats.last_step_micros,
        kernel_count: stats.kernel_count,
        graph_launches: stats.graph_launches,
        decode_graph_ready_mask: stats.decode_graph_ready_mask,
        verify_graph_ready_mask: stats.verify_graph_ready_mask,
        decode_graph_nodes: stats.decode_graph_nodes,
        verify_graph_nodes: stats.verify_graph_nodes,
        decode_graph_copy_nodes: stats.decode_graph_copy_nodes,
        verify_folds_in_flight: stats.verify_folds_in_flight,
        drafter_append_graph_ready_mask: stats.drafter_append_graph_ready_mask,
        verify_graph_copy_nodes: stats.verify_graph_copy_nodes,
        gdn_gating: stats.gdn_gating,
        round_shape_count: stats.round_shapes,
        round_shapes: stats.shapes.map(|shape| RoundShapeStats {
            window: shape.window,
            verify_graph_ready_mask: shape.verify_graph_ready_mask,
            vram_bytes: shape.vram_bytes,
            verify_graph_nodes: shape.verify_graph_nodes,
            verify_graph_copy_nodes: shape.verify_graph_copy_nodes,
            drafter_append_graph_ready_mask: shape.drafter_append_graph_ready_mask,
            verify_folds_in_flight: shape.verify_folds_in_flight,
            lanes: shape.lanes,
            verify_rounds: shape.verify_rounds,
            eager_verify_rounds: shape.eager_verify_rounds,
            drafter_append_graph_nodes: shape.drafter_append_graph_nodes,
        }),
        mixed_verify_graph_nodes: stats.mixed_verify_graph_nodes,
        mixed_append_graph_nodes: stats.mixed_append_graph_nodes,
        mixed_graphs_asked: stats.mixed_graphs_asked != 0,
        mixed_graph_failed_mask: stats.mixed_graph_failed_mask,
        mixed_graph_bytes: stats.mixed_graph_bytes,
        mixed_fallback_rounds: stats.mixed_fallback_rounds,
        mixed_verify_graph_roots: stats.mixed_verify_graph_roots,
        mixed_verify_graph_memset_nodes: stats.mixed_verify_graph_memset_nodes,
        mixed_append_graph_roots: stats.mixed_append_graph_roots,
        mixed_append_graph_memset_nodes: stats.mixed_append_graph_memset_nodes,
        mixed_rounds: stats.mixed_rounds,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// GitHub #329 item 5: the leaf writes exactly `rows` rows of the
    /// vocabulary through `out_logits`, so a slice of any other length is
    /// refused by name before the round runs; none is a null pointer.
    #[test]
    fn out_logits_of_the_wrong_length_are_refused_before_the_round() {
        assert!(out_logits_ptr(None, 3, 10, "round").expect("none asks for nothing").is_null());
        let mut exact = vec![0u16; 30];
        let start = exact.as_mut_ptr();
        assert_eq!(out_logits_ptr(Some(&mut exact), 3, 10, "round"), Ok(start));
        for len in [0, 29, 31, 40] {
            let mut wrong = vec![0u16; len];
            let err = out_logits_ptr(Some(&mut wrong), 3, 10, "decode_flash_next").unwrap_err();
            assert_eq!(err, format!("decode_flash_next: {len} logits for 3 rows of 10 columns"));
        }
    }
}
