//! The Flash-Next step leaf (spec flash-next/04, GitHub #302): the
//! [`StepLeaf`] a server serving Qwen3.8-Flash-Next runs on, beside
//! [`crate::CudaLeaf`] for the 27B.
//!
//! What it adds to a step is the n-gram embedding's host half: each
//! sequence carries its hashing context ([`NgramContext`]), and every
//! prefill span stages its tokens' table rows (`NgramTable`, the hot rows in
//! RAM and the rest read from the file) before the leaf runs. A decode round
//! sends its rows' reads before it calls the leaf and gathers them when the
//! round asks for them (GitHub #820): after the graph's launch when the
//! round's graphs hold the n-gram gate, which they do where rows are read
//! from disk; with the whole table in RAM the graphs hold no gate and the
//! round gathers its rows before the call. The model borrows the leaf's expert residency, so
//! the leaf outlives every model it loads -- [`crate::Model`] holds the leaf
//! by `Arc` and releases its model first.
//!
//! Prompt reuse (spec flash-next/05, GitHub #303) is ADR 0029's, on the
//! pool's Flash-Next sections: shared prefixes and checkpoints in retained
//! slots, and snapshot blobs in a KV-RAM arena this leaf owns (no
//! process-wide arena: the model instance frees it). What the pool's state
//! does not hold is the n-gram hashing context, so it travels beside it: a
//! prefix and a checkpoint keep the context at their end, and every blob
//! carries it in a block before the pool's own bytes.
//!
//! A span of a multimodal prompt (GitHub #557, ADR 0087) runs on a load
//! with vision: its three-axis positions, its rope delta and the media
//! columns over its placeholders. The media encode is the vision
//! companion's tower, opened at load beside the artifact and held to it; an
//! item encodes into the load's embedding pool in the prefill scratch, as
//! the 27B's does in its own scratch.
//!
//! The attention readout (GitHub #1020, ADR 0038, ADR 0041) is read on
//! Qwen4-35B-A3B's loads, as the 27B's leaf reads it; Flash-Next's program
//! refuses one (spec flash-next/04, GitHub #561).

use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use ignis_artifact::flash_next::{self, FlashNextGeometry, FlashNextPlan};
use ignis_artifact::{Device, Reader};
use ignis_core::chain_timing::{self, Part};
use ignis_core::compute::{ModelConfig, ModelFamily};
use ignis_core::flash_next::{build_residency, DeviceWeights, EngineOptions};
use ignis_core::flash_next_counters::{FlashNextCounterSource, PrefillGraphCounters};
use ignis_core::model_load::{self, Model as CoreModel};
use ignis_core::ngram::NgramContext;
use ignis_core::ngram_table::{GatherGate, NgramTable, PendingRows};
use ignis_core::residency::device::{DeviceResidency, LendDesc};
use ignis_core::residency::{LendSchedule, ResidencyMirror};
use ignis_core::seq::{ArenaBuffer, HostArena, PinnedAllocError, Seq, SeqCheckpoint, SeqPool, SeqPrefix, Window};
use ignis_core::speculation::{flash_next_window_within, DraftLength, Proposed, SpeculativeBackend};
use ignis_core::step;
use ignis_core::types::{DecodeParams, SpecCounters, TokenId};
use ignis_core::{ArtifactHash, BlobIdentity};

use crate::cuda_leaf::{close_id, encode_into_pool, redirect_stop_ids, step_readout, step_redirect};
use crate::{
    AttentionRead, DecodeLane, DrawRedirect, LaneRun, MultimodalSpan, ReservedBytes, RuntimeStats, SpanDrawn,
    StepLeaf, TransferWindow,
};

/// The block before the pool's bytes in a Flash-Next blob: the n-gram
/// context's token count and tokens, then (GitHub #816) the count and ids of
/// the drafts the sequence's next verify round takes, `u32` little-endian,
/// zero-padded to the pool's own 256-byte section alignment so its blob stays
/// aligned in the arena. Part of the blob layout the identity's version names
/// (`kIgnisSeqSnapshotFormatVersionFlashNext`): changing it bumps that.
const CONTEXT_BLOCK_BYTES: usize = 256;

fn leaf_error(context: &str, message: String) -> i32 {
    // hotpath-lint-allow: failure-only path, as CudaLeaf's own (GitHub #80).
    tracing::error!(name: "ignis.runtime.leaf_error", context, error = %message, "flash-next leaf error");
    -1
}

/// One phase of [`FlashNextLeaf::open`] (`docs/findings/2026-10-09-flash-next-expert-pool-parallel-read.md`):
/// `"bind"`, `"device_weights"`, `"vision"` (GitHub #557), `"residency"`,
/// `"mtp"` and `"ngram"` run in that order on the opening thread. An earlier attempt ran `"residency"`
/// concurrently with the rest on a second thread; it measured slower (the
/// finding's "overlapped load, NO-GO"), so every phase is sequential.
fn log_load_phase(phase: &'static str, elapsed: std::time::Duration) {
    // hotpath-lint-allow: one line per model load, not the request hot path.
    tracing::info!(
        name: "ignis.runtime.flash_next_load_phase",
        phase,
        duration_ms = elapsed.as_millis() as i64,
        "flash-next load phase"
    );
}

fn sampling_params(params: DecodeParams) -> step::SamplingParams {
    step::SamplingParams {
        temperature: params.temperature,
        top_k: params.top_k,
        top_p: params.top_p,
        presence_penalty: params.presence_penalty,
        frequency_penalty: params.frequency_penalty,
        seed: params.seed,
    }
}

/// A loaded Flash-Next model and its sequence pool.
pub struct FlashNextModel {
    model: CoreModel,
    pool: SeqPool,
    /// GitHub #878: whether the load said its prompt chunk graphs went off.
    prefill_graphs_off_said: std::sync::atomic::AtomicBool,
}

/// One sequence: its pool state and its n-gram hashing context, which
/// moves with it.
pub struct FlashNextSequence {
    seq: Seq<'static>,
    context: NgramContext,
    /// Spec flash-next/07: the MTP head's drafts for this sequence's next
    /// verify round, made at the end of its last one; empty after anything
    /// else moved it (a prefill, a one-token round), so that round runs at
    /// extent 0 and drafts again. GitHub #816: a DFlash2 load's ride the
    /// sequence's blob, so a sequence moved and brought back verifies the
    /// drafts it would have; an MTP load's do not, and that round runs at
    /// extent 0.
    drafts: Vec<u32>,
    /// GitHub #951: the tokens of this sequence's next span as the scheduler
    /// named it for its next prefill ([`StepLeaf::next_span`]), taken by that
    /// prefill; 0 for none.
    next_span: u32,
}

impl FlashNextSequence {
    /// Test-only: the drafts this sequence's next verify round takes.
    #[doc(hidden)]
    pub fn pending_drafts(&self) -> &[u32] {
        &self.drafts
    }
}

/// A shared prefix and the n-gram context at its end, which a claimant
/// hashes its first tokens from.
pub struct FlashNextPrefix {
    prefix: SeqPrefix<'static>,
    context: NgramContext,
}

/// A prompt checkpoint and the n-gram context at its opener.
pub struct FlashNextCheckpoint {
    checkpoint: SeqCheckpoint<'static>,
    context: NgramContext,
}

/// The leaf: the bound artifact, its device weights, the expert residency,
/// the n-gram table and the KV-RAM arena. Field order is drop order (the
/// device last).
pub struct FlashNextLeaf {
    /// Where residency's mirror and the n-gram table's counts are read
    /// (GitHub #301, #302): host memory only, so it may outlive the leaf.
    counters: Arc<FlashNextCounterSource>,
    arena: Option<Arc<HostArena>>,
    /// The blob layout version of the model's pool, read once it exists.
    layout_version: OnceLock<u32>,
    residency: DeviceResidency,
    table: NgramTable,
    plan: FlashNextPlan,
    geometry: FlashNextGeometry,
    config: ModelConfig,
    options: EngineOptions,
    /// The artifact's content hash, read at open. The leaf keeps no
    /// `Reader`: its map of the whole 71.8 GB file made every n-gram row
    /// read wait in NTFS for the one before it (~0.15 ms a read).
    artifact_hash: ArtifactHash,
    /// An MTP load's head (spec flash-next/07), its companion pinned to this
    /// artifact at open; the model points into it.
    mtp: Option<ignis_core::flash_next_mtp::MtpHead>,
    /// A vision load's tower (GitHub #557), its companion pinned to this
    /// artifact at open; the model points into it.
    tower: Option<ignis_core::flash_next_vision::Tower>,
    /// A DFlash2 load's drafter (GitHub #815), its part or its container held
    /// to this artifact at open; the model points into it, and the pool keeps
    /// its window.
    dflash2: Option<ignis_core::flash_next_dflash2::Dflash2Drafter>,
    /// GitHub #870: that drafter's file's content hash, part of the blob
    /// identity: a rebuilt file is a new drafter. `None` with no DFlash2 drafter.
    dflash2_hash: Option<ArtifactHash>,
    /// When the staging ring is lent to the expert cache and handed back
    /// (`vram.expert_lend`): `None` on a load that lends nothing. Under the
    /// engine's one lock, as every step.
    lending: Option<Mutex<LendSchedule>>,
    /// The weight arena and the device, freed together (`DeviceWeights`).
    weights: DeviceWeights,
}

// Raw FFI handles with no synchronization of their own: sound for the same
// reason as CudaLeaf's -- every `Compute` call runs under the engine's single
// `Mutex`, one step at a time.
unsafe impl Send for FlashNextModel {}
unsafe impl Sync for FlashNextModel {}
unsafe impl Send for FlashNextLeaf {}
unsafe impl Sync for FlashNextLeaf {}

impl FlashNextLeaf {
    /// Bind and place the artifact at `path`, build the expert residency
    /// (the expert cache split into its eight K-class pools by resid's plan,
    /// the pinned pool filled from the file), open the n-gram table and pin
    /// the KV-RAM arena (`options.kv_ram_arena_bytes`, none for 0).
    ///
    /// Sequential, every phase logged
    /// (`docs/findings/2026-10-09-flash-next-expert-pool-parallel-read.md`,
    /// "Follow-up: an overlapped load (NO-GO)"): running the residency build
    /// concurrently with device weight placement measured *slower* on the
    /// real artifact -- both stretched to the slower one's length, most
    /// likely the CUDA driver's lock serializing the pinned host alloc
    /// against the weights' device copies, or the two sharing the same
    /// drive's expert-pool and non-expert-weight reads.
    pub fn open(path: &Path, options: EngineOptions) -> Result<Self, String> {
        // #710: the opening's own line under the GPU profile, the experts and
        // the n-gram table above all; [`Self::load_model`]'s names the load.
        let span = ignis_artifact::load_span();
        let reader = Reader::open(path).map_err(|e| format!("open {}: {e:?}", path.display()))?;
        let geometry = FlashNextGeometry::of(&reader).map_err(|e| e.to_string())?;
        let family = ModelFamily::of_flash_next_program(&reader.identity().model_id)?;
        let config = ModelConfig::flash_next_to_load(family, &geometry)?;
        let options = options.normalized().for_model(&config);
        let start = Instant::now();
        let plan = flash_next::bind_as(&reader, family.model_id(), &geometry)
            .map_err(|e| format!("bind the {} artifact: {e:?}", family.name()))?;
        log_load_phase("bind", start.elapsed());

        let start = Instant::now();
        let mut weights = DeviceWeights::place(&reader, &plan)?;
        // GitHub #881: Qwen4-35B-A3B's dense matrices in six bits, rewritten once here.
        if options.dense_six_bit {
            weights.rewrite_six_bit(&plan, &geometry)?;
        }
        log_load_phase("device_weights", start.elapsed());

        // GitHub #557: a vision load's tower, its companion held to this
        // artifact before any byte of it is read; placed before the residency
        // phase, whose peak the host plan charges it to (`vision_tower`).
        let start = Instant::now();
        let tower = ignis_core::flash_next_vision::Tower::for_load(options.vision, path, &reader, config.hidden)?;
        log_load_phase("vision", start.elapsed());

        // A device-only residency's layer buffers are gone when this
        // returns, and every host-plan line but the expert pool is allocated
        // after it: the plan charges them to this phase alone (`load_staging`).
        let start = Instant::now();
        let mut residency = build_residency(path, &plan, &options)?;
        log_load_phase("residency", start.elapsed());

        // Before the first step, and so before any graph captures one: the
        // last layer of every step writes the totals into host memory.
        let mirror = Arc::new(ResidencyMirror::new());
        residency.mirror(Arc::clone(&mirror))?;
        let ngram = config.ngram.ok_or("the Flash-Next topology has no n-gram embedding")?;
        let artifact_hash = ArtifactHash::from_bytes(reader.content_hash());

        let start = Instant::now();
        let mtp = match options.pool_backend() {
            Some(SpeculativeBackend::Mtp) => Some(ignis_core::flash_next_mtp::MtpHead::load(path, &reader, &geometry)?),
            Some(SpeculativeBackend::Dflash2 | SpeculativeBackend::VerifyOnly) | None => None,
        };
        log_load_phase("mtp", start.elapsed());

        // GitHub #815: a DFlash2 load's drafter, the model's own, held to this
        // artifact before any byte of it is read: a model with none, or a
        // drafter missing or another model's, is refused by name.
        let start = Instant::now();
        let dflash2 = match options.pool_backend() {
            Some(SpeculativeBackend::Dflash2) => {
                Some(ignis_core::flash_next_dflash2::Dflash2Drafter::load(path, &reader, &geometry)?)
            }
            Some(SpeculativeBackend::Mtp | SpeculativeBackend::VerifyOnly) | None => None,
        };
        log_load_phase("dflash2", start.elapsed());
        let dflash2_hash = dflash2.as_ref().map(|drafter| ArtifactHash::from_bytes(drafter.content_hash()));

        let start = Instant::now();
        let table = NgramTable::from_cached_artifact(
            path, reader, &plan, ngram, options.ngram, &options.ngram_cache,
        )?;
        log_load_phase("ngram", start.elapsed());

        let counters = Arc::new(FlashNextCounterSource::new(mirror, residency.classes(), residency.desc().capacity, table.counts()));
        let arena = match options.kv_ram_arena_bytes {
            0 => None,
            bytes => Some(HostArena::create(bytes)?),
        };
        // A load whose residency was cut lent slots lends them (none on a
        // device-only load, which has no ring).
        let lending = options
            .lend
            .filter(|_| residency.desc().lend != LendDesc::OFF)
            .map(|l| Mutex::new(LendSchedule::new(l.after_rounds)));
        if let Some(span) = span {
            let artifact = path.file_name().map_or_else(String::new, |name| name.to_string_lossy().into_owned());
            span.finish(&[("step", "open".to_owned()), ("artifact", artifact)]);
        }
        Ok(Self {
            counters,
            arena,
            layout_version: OnceLock::new(),
            residency,
            table,
            plan,
            geometry,
            config,
            options,
            artifact_hash,
            mtp,
            tower,
            dflash2,
            dflash2_hash,
            lending,
            weights,
        })
    }

    /// Before a prefill or an image encode: the lent staging ring back to the
    /// residency, so the prefill stages into it and the encode writes it as
    /// with no lending (`ignis_residency_hand_back`, synchronous, on the model's
    /// stream: after the last round by construction). A failed hand-back
    /// leaves the schedule lent, and the device refuses the prefill step and
    /// the encode's ring take until one has run. GitHub #934: the solo read's
    /// loan stays lent, so a prompt read at the chunk while lanes write keeps
    /// it; the program takes it for a span wider than the chunk alone and
    /// lends it again when the span ends (`program.cu`'s `take_solo_loan`).
    fn hand_back(&self, model: &FlashNextModel) -> Result<(), i32> {
        let Some(schedule) = &self.lending else { return Ok(()) };
        let stream = model.model.stream();
        chain_timing::lap(Part::Scheduler);
        schedule
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .prefill_with(|| self.residency.hand_back(stream))
            .map_err(|e| leaf_error("expert cache hand-back", e))?;
        chain_timing::lap(Part::ExpertCache);
        Ok(())
    }

    /// Before a decode round (a verify round too): the staging ring lent to
    /// the expert cache once the schedule's quiet rounds have run, on the
    /// model's stream. A failed lend counts as lent, as the device may hold
    /// lent slots after it: the next prefill or encode hands back.
    fn lend_before_round(&self, model: &FlashNextModel) -> Result<(), i32> {
        let Some(schedule) = &self.lending else { return Ok(()) };
        let stream = model.model.stream();
        chain_timing::lap(Part::Scheduler);
        schedule
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .round_with(|| self.residency.lend(stream))
            .map_err(|e| leaf_error("expert cache lend", e))?;
        chain_timing::lap(Part::ExpertCache);
        Ok(())
    }

    /// GitHub #951: what the load's prompt chunk graphs did, stored after
    /// each span for the server's counters (`kernel/src/flash_next/prefill_graph.h`).
    /// GitHub #878: a prompt chunk whose graph failed ran eagerly, and so do
    /// the load's later chunks: said once, after the span it happened in,
    /// with why.
    fn note_prefill_graphs(&self, model: &FlashNextModel) {
        use std::sync::atomic::Ordering;
        let Ok(graphs) = step::flash_next_prefill_graphs(&model.model, step::PrefillGraphsSwitch::Leave) else { return };
        let nanos = |took: std::time::Duration| u64::try_from(took.as_nanos()).unwrap_or(u64::MAX);
        self.counters.prefill_graphs().store(&PrefillGraphCounters {
            graphed: graphs.graphed,
            eager: graphs.eager,
            failed: graphs.failed,
            instantiated: graphs.instantiated,
            updated: graphs.updated,
            capture_nanos: nanos(graphs.capture),
            update_nanos: nanos(graphs.update),
            instantiate_nanos: nanos(graphs.instantiate),
            ahead: graphs.ahead,
            ahead_missed: graphs.ahead_missed,
            ahead_nanos: nanos(graphs.ahead_time),
            exec_bytes: graphs.exec_bytes,
            peak_exec_bytes: graphs.peak_exec_bytes,
        });
        if graphs.failed == 0 || model.prefill_graphs_off_said.load(Ordering::Relaxed) {
            return;
        }
        model.prefill_graphs_off_said.store(true, Ordering::Relaxed);
        // hotpath-lint-allow: once per load, after the span whose chunk's graph failed.
        tracing::warn!(
            name: "ignis.runtime.prefill_graphs_off",
            reason = %graphs.off_reason,
            "a prompt chunk's graph failed and the chunk ran eagerly; the load's later chunks run eagerly too"
        );
    }

    /// GitHub #811: the model thread's clock after a call that ran on the GPU
    /// ([`chain_timing`]), how long the GPU has worked, and of it how long it
    /// waited for the rounds' launches (GitHub #836).
    fn ran_on_the_gpu(model: &FlashNextModel) {
        if chain_timing::on() {
            chain_timing::lap(Part::Round);
            chain_timing::gpu_worked(step::gpu_worked(&model.model));
            chain_timing::launch_waited(step::launch_waited(&model.model));
        }
    }

    /// Test-only (spec #781, `tests/flash_next_lend_gpu.rs`; no serving path
    /// calls it): a prefill of `tokens` at the sequence's position with no
    /// hand-back before it, past the lend schedule, which hands back before
    /// every prefill. While the ring is lent the device refuses it; the
    /// device's error.
    #[doc(hidden)]
    pub fn prefill_without_hand_back_test_only(
        &self,
        model: &FlashNextModel,
        sequence: &mut FlashNextSequence,
        tokens: &[TokenId],
    ) -> Result<(), String> {
        let start = sequence.seq.stats().position as u32;
        self.run_prefill_span(model, sequence, tokens, start, 0, None, false, false, DecodeParams::default(), &[], None, None, None, None)
            .map(|_| ())
            .map_err(|(_, e)| e)
    }

    /// Test-only, as [`Self::prefill_without_hand_back_test_only`]: the
    /// staging ring taken as an image encode takes it, with no hand-back
    /// before it. While the ring is lent the device refuses it; the device's
    /// error.
    #[doc(hidden)]
    pub fn take_ring_without_hand_back_test_only(&self, model: &FlashNextModel) -> Result<(), String> {
        self.residency.take_ring(model.model.stream())
    }

    /// Where this load's counters are read, on any thread, with no call into
    /// the leaf: the steps do nothing for it.
    pub fn counter_source(&self) -> Arc<FlashNextCounterSource> {
        Arc::clone(&self.counters)
    }

    /// The gate a prefill's n-gram gather raises, which KV-disk's IO threads
    /// wait on (spec vram-budget/03): the table's reads go first.
    pub fn prefill_gate(&self) -> GatherGate {
        self.table.prefill_gate()
    }

    /// The decode lanes the load serves: the scheduler's resident lanes.
    pub fn decode_lanes(&self) -> u32 {
        self.options.decode_lanes
    }

    pub fn options(&self) -> &EngineOptions {
        &self.options
    }

    pub fn ngram_table(&self) -> &NgramTable {
        &self.table
    }

    /// The KV-RAM arena's capacity and the bytes its blobs hold; (0, 0)
    /// without one.
    pub fn kv_ram_arena_stats(&self) -> (u64, u64) {
        self.arena.as_ref().map_or((0, 0), |arena| arena.stats())
    }

    /// A verify round at `window` (spec flash-next/07): each lane's drafts
    /// the head made at the end of its last round (none after anything else
    /// moved it: extent 0), every column's n-gram rows hashed on the lane's
    /// context as if its anchor and drafts were committed in order, and each
    /// lane's context moved past its committed run. GitHub #829: `drafted` is
    /// the width's window, the drafts its next round is handed, of which a
    /// DFlash2 lane keeps those its draft length chooses.
    ///
    /// GitHub #994 (spec #997): with `cut`, the commit of every
    /// [`DecodeLane::checked`] lane is the host's to cut (`StepLeaf::decode_cut`),
    /// and its pending draft keeps the scores of its column for a repair; every
    /// other lane's round is the one it is without.
    fn verify(
        &self,
        model: &FlashNextModel,
        sequences: &mut [&mut FlashNextSequence],
        lanes: &[DecodeLane<'_>],
        window: u32,
        drafted: u32,
        cut: Option<&mut dyn FnMut(usize, &[TokenId]) -> usize>,
    ) -> Result<Vec<LaneRun>, i32> {
        let columns = window as usize + 1;
        let mut drafts: Vec<Vec<i32>> = Vec::with_capacity(sequences.len());
        let mut column_tokens: Vec<Vec<u32>> = Vec::with_capacity(sequences.len());
        for sequence in sequences.iter() {
            let anchor = sequence
                .seq
                .pending_token()
                .ok_or(())
                .map_err(|()| leaf_error("decode", "a lane was not prefilled".to_string()))? as u32;
            let proposed: Vec<u32> = sequence.drafts.iter().take(window as usize).copied().collect();
            let mut tokens = vec![anchor];
            tokens.extend_from_slice(&proposed);
            tokens.resize(columns, anchor);
            drafts.push(proposed.iter().map(|&t| t as i32).collect());
            column_tokens.push(tokens);
        }
        // GitHub #820: every column's rows, their reads sent now and gathered
        // when the round asks for them (Self::rows_when_asked), or before the
        // call with the whole table in RAM (Self::rows_now).
        let pending = {
            let mut scratch: Vec<NgramContext> = sequences.iter().map(|s| s.context.clone()).collect();
            let mut batch: Vec<(&mut NgramContext, &[u32])> =
                scratch.iter_mut().zip(&column_tokens).map(|(c, t)| (c, &t[..])).collect();
            self.rows_sent(&mut batch)?
        };
        let stop_ids: Vec<Vec<i32>> =
            lanes.iter().map(|lane| lane.stop_ids.iter().map(|&id| id as i32).collect()).collect();
        let verify: Vec<step::VerifyLane<'_>> = lanes
            .iter()
            .zip(&stop_ids)
            .zip(&drafts)
            .map(|((lane, stops), proposed)| step::VerifyLane {
                sampling: sampling_params(lane.params),
                remaining_tokens: lane.remaining_tokens,
                stop_ids: stops,
                drafts: proposed,
                reasoning_close: close_id(lane.reasoning_close),
            })
            .collect();
        let mut seqs: Vec<&mut Seq<'static>> = sequences.iter_mut().map(|s| &mut s.seq).collect();
        chain_timing::lap(Part::Scheduler);
        // GitHub #994: the checked lanes' commits are the host's to cut.
        let checked: Vec<bool> = lanes.iter().map(|lane| lane.checked).collect();
        let mut ids: Vec<TokenId> = Vec::new();
        let mut host_cut = cut.map(|cut| {
            move |lane: usize, run: &[i32]| -> usize {
                ids.clear();
                ids.extend(run.iter().map(|&id| id as TokenId));
                cut(lane, &ids)
            }
        });
        let runs = match (self.table.is_whole(), host_cut.as_mut()) {
            (true, None) => {
                let rows = Self::rows_now(pending, seqs.len() * columns * self.table.token_bytes())?;
                step::decode_flash_next_verify(&model.model, &model.pool, &mut seqs, &verify, window, drafted, &rows, None)
            }
            (true, Some(host_cut)) => {
                let rows = Self::rows_now(pending, seqs.len() * columns * self.table.token_bytes())?;
                step::decode_flash_next_verify_cut(
                    &model.model,
                    &model.pool,
                    &mut seqs,
                    &verify,
                    window,
                    drafted,
                    &rows,
                    None,
                    &checked,
                    host_cut,
                )
            }
            (false, None) => {
                let mut fill = Self::rows_when_asked(pending);
                step::decode_flash_next_verify_deferred(&model.model, &model.pool, &mut seqs, &verify, window, drafted, &mut fill)
            }
            (false, Some(host_cut)) => {
                let mut fill = Self::rows_when_asked(pending);
                step::decode_flash_next_verify_deferred_cut(
                    &model.model,
                    &model.pool,
                    &mut seqs,
                    &verify,
                    window,
                    drafted,
                    &mut fill,
                    &checked,
                    host_cut,
                )
            }
        }
        .map_err(|e| leaf_error("decode", e))?;
        Self::ran_on_the_gpu(model);
        let context_tokens = self.table.new_context().recent().len();
        let draft_length = self.options.speculation.map(|s| s.draft_length()).unwrap_or(DraftLength::new(0));
        // GitHub #829, #834: the drafts that pay, of each lane's block, allotted across the
        // round's lanes: the lane's next round verifies them, and a moved lane carries them.
        let proposed: Vec<Proposed<'_>> = runs
            .iter()
            .zip(&verify)
            .map(|(run, lane)| Proposed {
                drafts: run.next_drafts.len(),
                chances: &run.next_chances,
                drawn: lane.sampling.temperature > 0.0,
            })
            .collect();
        let keeps = draft_length.allot(&proposed);
        drop(proposed);
        let mut out = Vec::with_capacity(runs.len());
        for ((sequence, run), keep) in sequences.iter_mut().zip(runs).zip(keeps) {
            let committed: Vec<u32> = run.tokens.iter().map(|&t| t as u32).collect();
            let mut history = sequence.context.recent().to_vec();
            history.extend_from_slice(&committed);
            sequence.context = NgramContext::from_recent(self.table.hasher(), &history[history.len() - context_tokens..])
                .map_err(|e| leaf_error("n-gram context", e))?;
            sequence.drafts = run.next_drafts[..keep].iter().map(|&t| t as u32).collect();
            // Committed drafts: the run past its anchor, which a stop cut may
            // leave shorter than what the target accepted.
            let accepted = (committed.len() as u32).saturating_sub(1).min(run.extent);
            out.push(LaneRun {
                tokens: committed,
                spec: Some(SpecCounters::round(run.extent, accepted)),
                drawn_probability: None,
                redirected: run.redirected,
            });
        }
        Ok(out)
    }

    /// One round of `lanes` (GitHub #994: [`StepLeaf::decode`], and with
    /// `cut` [`StepLeaf::decode_cut`]). Spec flash-next/07: a speculative load
    /// verifies at its width's window, unless a lane is constrained (a draft
    /// knows nothing of a set), a lane is checked with no host cut, or a lane
    /// has no room for the positions the round writes; then the round is a
    /// plain step for every lane. A lane held to a grammar whose run the host
    /// cuts costs its neighbours nothing: they keep their drafts.
    fn decode_round(
        &self,
        model: &FlashNextModel,
        sequences: &mut [&mut FlashNextSequence],
        lanes: &[DecodeLane<'_>],
        cut: Option<&mut dyn FnMut(usize, &[TokenId]) -> usize>,
    ) -> Result<Vec<LaneRun>, i32> {
        // The staging ring lent before the round's launch (a verify round's too).
        self.lend_before_round(model)?;
        // GitHub #994: the host's cut, where a lane is checked.
        let cut = cut.filter(|_| lanes.iter().any(|lane| lane.checked));
        if let Some(speculation) = self.options.speculation {
            // GitHub #829: a DFlash2 round runs at its lanes' longest draft length, within the
            // width's window, which drafts its next round.
            let drafted = speculation.window(sequences.len() as u32);
            let longest = sequences.iter().map(|s| s.drafts.len()).max().unwrap_or(0);
            let window = speculation.draft_length().round_window(drafted, longest, sequences.len() as u32);
            let mtp = speculation.backend() == SpeculativeBackend::Mtp;
            // The kernel's room is the sequence's own token capacity as well as the
            // load's context: once the tightest lane is too near the end of either
            // for the window's writes, the round is a plain step, never a hard error
            // and never a narrower window, which the leaf refuses (GitHub #329).
            let room = sequences
                .iter()
                .map(|s| {
                    let stats = s.seq.stats();
                    stats.token_capacity.min(u64::from(self.options.max_context_tokens)).saturating_sub(stats.position)
                })
                .min()
                .unwrap_or(0);
            let window = flash_next_window_within(window, drafted, mtp, room);
            if window > 0 && lanes.iter().all(|lane| lane.permitted.is_empty() && (cut.is_some() || !lane.checked)) {
                return self.verify(model, sequences, lanes, window, drafted, cut);
            }
        }
        // Each lane's pending token, hashed on its own context: the rows the
        // round's n-gram embedding reads for the token it consumes.
        let pending: Vec<[u32; 1]> = sequences
            .iter()
            .map(|s| s.seq.pending_token().map(|t| [t as u32]).ok_or(()))
            .collect::<Result<_, ()>>()
            .map_err(|()| leaf_error("decode", "a lane was not prefilled".to_string()))?;
        // Each lane's context moves only once the round has run: on an error
        // every sequence is left as it was.
        let mut contexts: Vec<NgramContext> = sequences.iter().map(|s| s.context.clone()).collect();
        // GitHub #820: the rows' reads sent now, the rows gathered when the
        // round asks for them (Self::rows_when_asked), or before the call
        // with the whole table in RAM (Self::rows_now).
        let rows = {
            let mut batch: Vec<(&mut NgramContext, &[u32])> =
                contexts.iter_mut().zip(&pending).map(|(c, t)| (c, &t[..])).collect();
            self.rows_sent(&mut batch)?
        };
        let permitted: Vec<Vec<i32>> =
            lanes.iter().map(|lane| lane.permitted.iter().map(|&t| t as i32).collect()).collect();
        let stop_ids: Vec<Vec<i32>> =
            lanes.iter().map(|lane| lane.stop_ids.iter().map(|&t| t as i32).collect()).collect();
        // Each lane's draw under its sampling, its set and its reasoning
        // redirect (GitHub #315), which reads its stop ids.
        let draws: Vec<step::LaneDraw<'_>> = lanes
            .iter()
            .zip(&permitted)
            .zip(&stop_ids)
            .map(|((lane, ids), stops)| step::LaneDraw {
                sampling: sampling_params(lane.params),
                permitted: ids,
                redirect: step::Redirect {
                    stop_ids: stops,
                    close_id: close_id(lane.reasoning_close),
                },
                permitted_temperature: lane.params.permitted_temperature,
                measured: None,
            })
            .collect();
        let mut seqs: Vec<&mut Seq<'static>> = sequences.iter_mut().map(|s| &mut s.seq).collect();
        chain_timing::lap(Part::Scheduler);
        let drawn = if self.table.is_whole() {
            let rows = Self::rows_now(rows, seqs.len() * self.table.token_bytes())?;
            step::decode_program_round(&model.model, &model.pool, &mut seqs, &draws, Some(&rows))
        } else {
            let mut fill = Self::rows_when_asked(rows);
            step::decode_program_round_deferred(&model.model, &model.pool, &mut seqs, &draws, &mut fill)
        }
        .map_err(|e| leaf_error("decode", e))?;
        Self::ran_on_the_gpu(model);
        for (sequence, context) in sequences.iter_mut().zip(contexts) {
            sequence.context = context;
            sequence.drafts.clear();
        }
        Ok(drawn
            .into_iter()
            .zip(lanes)
            .map(|(drawn, lane)| LaneRun {
                redirected: drawn.redirected,
                ..LaneRun::drawn(drawn.token as TokenId, (!lane.permitted.is_empty()).then_some(drawn.probability))
            })
            .collect())
    }

    /// GitHub #820: a round's n-gram rows hashed and planned against the
    /// hot-row cache, and the reads of the rows it does not hold sent to the
    /// table's readers, before the round's staging: the disk works while the
    /// host stages and launches the round.
    fn rows_sent<'t>(&'t self, batch: &mut [(&mut NgramContext, &[u32])]) -> Result<PendingRows<'t>, i32> {
        chain_timing::lap(Part::Scheduler);
        let pending = self.table.begin_batch(batch).map_err(|e| leaf_error("n-gram rows", e))?;
        chain_timing::lap(Part::NgramMemory);
        Ok(pending)
    }

    /// The rows of a round on a load whose whole table is in RAM, gathered
    /// before the call: its graphs hold no n-gram gate (Self::load_model said
    /// so at capture), so the round stages them before its launch, as
    /// before the gate.
    fn rows_now(pending: PendingRows<'_>, bytes: usize) -> Result<Vec<u8>, i32> {
        let mut rows = vec![0u8; bytes];
        pending.finish(&mut rows).map_err(|e| leaf_error("n-gram rows", e))?;
        chain_timing::lap(Part::NgramMemory);
        Ok(rows)
    }

    /// The fill a deferred round calls for its rows (`step::decode_program_round_deferred`):
    /// the reads [`Self::rows_sent`] sent waited for and every row copied
    /// into the block the round reads -- after the graph's launch on a load
    /// whose round graphs hold the n-gram gate (part of the table in RAM), so
    /// the wait overlaps the card's first layers, which wait for the rows on
    /// the card for as long as the disk takes.
    fn rows_when_asked(pending: PendingRows<'_>) -> impl FnMut(&mut [u8]) -> Result<(), String> + '_ {
        let mut pending = Some(pending);
        move |out: &mut [u8]| {
            // The time since the call was the round's: its staging and its launch.
            chain_timing::lap(Part::Round);
            let rows = pending.take().ok_or("the round asked for its n-gram rows twice")?;
            rows.finish(out)?;
            chain_timing::lap(Part::NgramMemory);
            Ok(())
        }
    }

    /// One prefill span, a text one or (GitHub #557, `span`) one of a
    /// multimodal prompt, the staging ring handed back first: its n-gram
    /// rows gathered on the sequence's context when its first chunk asks for
    /// them (GitHub #837), the context moving only with a span that ran -- a
    /// failed one leaves it as it was.
    #[allow(clippy::too_many_arguments)]
    fn prefill_span(
        &self,
        model: &FlashNextModel,
        sequence: &mut FlashNextSequence,
        tokens: &[TokenId],
        start_position: u32,
        drafter_floor: u32,
        next_prompt_token: Option<TokenId>,
        keeps_draw: bool,
        keeps_scores: bool,
        params: DecodeParams,
        permitted: &[TokenId],
        redirect: Option<&mut DrawRedirect<'_>>,
        span: Option<step::MultimodalPrefill<'_>>,
        out_logits: Option<&mut [f32]>,
        attention: Option<&mut AttentionRead>,
    ) -> Result<SpanDrawn, i32> {
        self.hand_back(model)?;
        self.run_prefill_span(
            model,
            sequence,
            tokens,
            start_position,
            drafter_floor,
            next_prompt_token,
            keeps_draw,
            keeps_scores,
            params,
            permitted,
            redirect,
            span,
            out_logits,
            attention,
        )
        .map_err(|(context, e)| leaf_error(context, e))
    }

    /// [`Self::prefill_span`] with no hand-back before it; its error with
    /// what failed.
    #[allow(clippy::too_many_arguments)]
    fn run_prefill_span(
        &self,
        model: &FlashNextModel,
        sequence: &mut FlashNextSequence,
        tokens: &[TokenId],
        start_position: u32,
        drafter_floor: u32,
        next_prompt_token: Option<TokenId>,
        keeps_draw: bool,
        keeps_scores: bool,
        params: DecodeParams,
        permitted: &[TokenId],
        mut redirect: Option<&mut DrawRedirect<'_>>,
        span: Option<step::MultimodalPrefill<'_>>,
        out_logits: Option<&mut [f32]>,
        attention: Option<&mut AttentionRead>,
    ) -> Result<SpanDrawn, (&'static str, String)> {
        let mut context = sequence.context.clone();
        // GitHub #951: the next span the scheduler named for this prefill, taken.
        let next_span = std::mem::take(&mut sequence.next_span);
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let permitted: Vec<i32> = permitted.iter().map(|&t| t as i32).collect();
        let stop_ids = redirect_stop_ids(redirect.as_deref());
        chain_timing::lap(Part::Scheduler);
        // GitHub #837: the span's n-gram rows gathered when its first chunk
        // asks for them, at the n-gram layer: the host gathers while the card
        // runs the embedding and the layers before it.
        let mut fill = |out: &mut [u8]| {
            // The time since the call was the span's: its staging and launches.
            chain_timing::lap(Part::Round);
            self.table.stage(&mut context, tokens, out)?;
            chain_timing::lap(Part::NgramMemory);
            Ok(())
        };
        let draw = step::LaneDraw {
            sampling: sampling_params(params),
            permitted: &permitted,
            redirect: step_redirect(redirect.as_deref(), &stop_ids),
            permitted_temperature: params.permitted_temperature,
            // GitHub #1001: the "no value" its first step measures.
            measured: params.measured.map(|token| token as i32),
        };
        let drawn = match attention {
            // GitHub #1020 (ADR 0038, ADR 0041): a head `point`'s or a
            // `locate`'s last span reads its attention as the 27B's leaf does,
            // from the scores the program's attention computed.
            Some(attention) => {
                let (readout, read) = step_readout(attention);
                let (drawn, was_read) = step::prefill_flash_next_attention(
                    &model.model,
                    &model.pool,
                    &mut sequence.seq,
                    &ids,
                    u64::from(start_position),
                    u64::from(drafter_floor),
                    next_prompt_token,
                    keeps_draw,
                    draw,
                    &mut fill,
                    span,
                    out_logits,
                    readout,
                )
                .map_err(|e| ("prefill", e))?;
                *read = was_read;
                drawn
            }
            None => step::prefill_flash_next_deferred(
                &model.model,
                &model.pool,
                &mut sequence.seq,
                &ids,
                u64::from(start_position),
                // GitHub #519, #520: an intermediate span draws nothing unless an
                // image retains it; an MTP load's entry at its last position takes
                // the next prompt token.
                next_prompt_token,
                keeps_draw,
                // GitHub #1006: a held request's last span keeps its draw's scores for a repair.
                keeps_scores,
                next_span,
                // GitHub #974: a chunk below the floor keeps nothing for a DFlash2
                // drafter, so the program may run it as a graph.
                u64::from(drafter_floor),
                draw,
                &mut fill,
                span,
                None,
                out_logits,
            )
            .map_err(|e| ("prefill", e))?,
        };
        Self::ran_on_the_gpu(model);
        self.note_prefill_graphs(model);
        sequence.context = context;
        sequence.drafts.clear();
        if let Some(redirect) = redirect.as_deref_mut() {
            redirect.redirected = drawn.redirected;
        }
        Ok(SpanDrawn { probability: drawn.probability, measured: drawn.measured })
    }

    /// A blob's bytes: the context block, then the pool's `pool_bytes`.
    fn blob_bytes(pool_bytes: u64) -> u64 {
        CONTEXT_BLOCK_BYTES as u64 + pool_bytes
    }

    /// The drafts a blob of `sequence` carries (GitHub #816): its next
    /// round's on a DFlash2 load, whose drafter made them from the window the
    /// blob carries too; none on any other, whose blob is what it was.
    fn carried_drafts<'a>(&self, sequence: &'a FlashNextSequence) -> &'a [u32] {
        match self.dflash2 {
            Some(_) => &sequence.drafts,
            None => &[],
        }
    }

    /// Write `context` and `drafts` into the block at the head of `dst` and
    /// hand back the rest, where the pool's blob goes.
    fn write_context<'a>(context: &NgramContext, drafts: &[u32], dst: &'a mut [u8]) -> Result<&'a mut [u8], i32> {
        Self::write_block(context.recent(), drafts, dst)
    }

    /// [`Self::write_context`] of the context's last tokens `recent`: their
    /// count and ids, then the drafts' count and ids, the rest zeros.
    fn write_block<'a>(recent: &[u32], drafts: &[u32], dst: &'a mut [u8]) -> Result<&'a mut [u8], i32> {
        if dst.len() < CONTEXT_BLOCK_BYTES || 4 * (recent.len() + drafts.len() + 2) > CONTEXT_BLOCK_BYTES {
            return Err(leaf_error(
                "snapshot",
                format!(
                    "a {}-byte buffer holds no context block of {} tokens and {} drafts",
                    dst.len(),
                    recent.len(),
                    drafts.len()
                ),
            ));
        }
        let (block, rest) = dst.split_at_mut(CONTEXT_BLOCK_BYTES);
        block.fill(0);
        let words = std::iter::once(recent.len() as u32)
            .chain(recent.iter().copied())
            .chain(std::iter::once(drafts.len() as u32))
            .chain(drafts.iter().copied());
        for (word, value) in block.chunks_exact_mut(4).zip(words) {
            word.copy_from_slice(&value.to_le_bytes());
        }
        Ok(rest)
    }

    /// The block at the head of `src`, as [`Self::write_block`] wrote it:
    /// the context's last tokens, the drafts, and the pool's blob after it.
    fn read_block(src: &[u8]) -> Result<(Vec<u32>, Vec<u32>, &[u8]), String> {
        if src.len() < CONTEXT_BLOCK_BYTES {
            return Err(format!("a {}-byte blob has no context block", src.len()));
        }
        let (block, rest) = src.split_at(CONTEXT_BLOCK_BYTES);
        let word = |i: usize| u32::from_le_bytes(block[4 * i..4 * i + 4].try_into().expect("four bytes"));
        let count = word(0) as usize;
        if 4 * (count + 2) > CONTEXT_BLOCK_BYTES {
            return Err(format!("a context block of {count} tokens"));
        }
        let drafts = word(count + 1) as usize;
        if 4 * (count + drafts + 2) > CONTEXT_BLOCK_BYTES {
            return Err(format!("a context block of {count} tokens and {drafts} drafts"));
        }
        let recent = (1..=count).map(word).collect();
        let drafted = (count + 2..count + 2 + drafts).map(word).collect();
        Ok((recent, drafted, rest))
    }

    /// The part of a blob window that is the pool's: the window less the
    /// context block, in the pool blob's own offsets; `None` for a window
    /// inside the block.
    fn pool_window(window: TransferWindow) -> Option<Window> {
        let block = CONTEXT_BLOCK_BYTES as u64;
        let end = window.offset + window.bytes;
        if end <= block {
            return None;
        }
        let offset = window.offset.max(block);
        Some(Window { offset: offset - block, bytes: end - offset, blob_bytes: window.blob_bytes - block })
    }

    /// The context and the drafts in the block at the head of `src`, and
    /// the pool's blob after it.
    fn read_context<'a>(&self, src: &'a [u8]) -> Result<(NgramContext, Vec<u32>, &'a [u8]), String> {
        let (recent, drafts, rest) = Self::read_block(src)?;
        Ok((NgramContext::from_recent(self.table.hasher(), &recent)?, drafts, rest))
    }
}

impl StepLeaf for FlashNextLeaf {
    type Model = FlashNextModel;
    type Sequence = FlashNextSequence;
    type Prefix = FlashNextPrefix;
    type Checkpoint = FlashNextCheckpoint;
    type SnapshotBuf = ArenaBuffer;
    // GitHub #557: an embedding in the load's pool, the 27B's handle,
    // encoded by the vision companion's tower.
    type Media = step::MediaEmbedding<'static>;

    fn load_model(&self) -> Result<Self::Model, i32> {
        // #710: the load's line under the GPU profile: the leaf, the pool and
        // the graphs, with the load's configuration.
        let span = ignis_artifact::load_span();
        let o = &self.options;
        let model = model_load::load_flash_next(
            &self.plan,
            &self.geometry,
            self.weights.artifact(),
            o.load_shape(),
            &self.residency,
            self.mtp.as_ref(),
            self.tower.as_ref(),
            self.dflash2.as_ref().map(|drafter| drafter.leaf()),
        )
        .map_err(|e| leaf_error("model load", e))?;
        // GitHub #944: the activations its prompt chunks feed their 8-bit pieces, as the leaf decided
        // them from the options (`auto` among them), the measurement switches and the card.
        let [dense, shared_expert, hc_mixes] =
            step::flash_next_prompt_routes(&model).map_err(|e| leaf_error("prompt routes", e))?;
        // hotpath-lint-allow: model-load-time only, once per load (GitHub #80).
        tracing::info!(
            name: "ignis.runtime.prompt_routes",
            dense,
            shared_expert,
            hc_mixes,
            "prompt activations: dense matrices {dense}, shared expert {shared_expert}, hyper-connection mixes {hc_mixes}"
        );
        // GitHub #815: a DFlash2 load's lanes keep its drafter's window, at the sizes its file states.
        let drafter = self.dflash2.as_ref().map(|drafter| drafter.leaf().geometry());
        let pool = SeqPool::create_with_drafter(&self.config, &o.pool_budget(), o.pool_backend(), drafter)
            .map_err(|e| leaf_error("seq pool create", e))?;
        let _ = self.layout_version.set(pool.snapshot_format_version());
        if o.capture_graphs {
            // GitHub #820: the n-gram gate only where rows come from disk
            // (Self::decode, Self::verify).
            step::flash_next_ngram_rows_in_ram(&model, self.table.is_whole())
                .map_err(|e| leaf_error("graph capture", e))?;
            let capture = step::capture_decode_graphs(&model, &pool).map_err(|e| leaf_error("graph capture", e))?;
            // hotpath-lint-allow: model-load-time only, once per process start (GitHub #80).
            tracing::info!(
                name: "ignis.runtime.flash_next_graphs",
                ready = capture.ready_count(),
                lanes = o.decode_lanes,
                "flash-next round graphs"
            );
        }
        if let Some(span) = span {
            span.finish(&model_load::flash_next_load_fields(
                &self.plan.model_id,
                o,
                self.weights.artifact().stats(),
                self.mtp.is_some(),
                self.dflash2.is_some(),
            ));
        }
        Ok(FlashNextModel { model, pool, prefill_graphs_off_said: std::sync::atomic::AtomicBool::new(false) })
    }

    fn release_model(&self, _model: Self::Model) {}

    /// GitHub #557: the vision companion's tower encodes the item into the
    /// load's embedding pool, in the prefill scratch, as the 27B's leaf
    /// encodes in its own. A full pool is the caller's to act on (it
    /// releases an embedding and calls again), never a leaf error.
    fn encode_media(&self, model: &Self::Model, item: &ignis_core::vision::MediaItem) -> Result<Self::Media, i32> {
        // The encode may take the staging ring (ADR 0087): handed back first.
        self.hand_back(model)?;
        encode_into_pool(&model.model, item, leaf_error)
    }

    fn decode_lanes(&self) -> u32 {
        self.options.decode_lanes
    }

    fn stats(&self, model: &Self::Model) -> Result<RuntimeStats, i32> {
        let program =
            step::program_stats(&model.model, &model.pool).map_err(|e| leaf_error("program stats", e))?;
        let pool_stats = model.pool.stats();
        let reserved = model.model.stats().reserved;
        Ok(RuntimeStats {
            vram_bytes: program.vram_bytes,
            kv_page_tokens: 64,
            kv_page_bytes: pool_stats.kv_page_bytes,
            kv_page_count: pool_stats.kv_page_group_count,
            last_step_micros: program.last_step_micros,
            kernel_count: program.kernel_count,
            graph_launches: program.graph_launches,
            free_vram_bytes: self.weights.device().free_bytes().unwrap_or(0),
            reserved: ReservedBytes {
                workspace: reserved.workspace_bytes + reserved.activation_bytes,
                // GitHub #943: the INT8 copies of Qwen4-35B-A3B's hyper-connection mixes, as planned.
                trellis_dense: reserved.trellis_dense_bytes,
                sampling: reserved.sampling_bytes,
                decode_graph: reserved.decode_graph_bytes,
                lane_state: pool_stats.lane_state_bytes + pool_stats.indexer_bytes + pool_stats.ngram_conv_bytes,
                retained_slots: pool_stats.retained_state_bytes,
                hq_residual_window: pool_stats.hq_residual_bytes,
                kv_pool: pool_stats.kv_arena_bytes,
                ..ReservedBytes::default()
            },
            vision_item_max_tokens: model.model.vision_item_max_tokens(),
        })
    }

    fn vocab(&self, _model: &Self::Model) -> u32 {
        self.config.vocab as u32
    }

    fn allocate_sequence(&self, model: &Self::Model, context_tokens: u32) -> Result<Self::Sequence, i32> {
        let seq = model.pool.alloc(context_tokens).map_err(|e| leaf_error("seq alloc", e))?;
        // Safety: as CudaLeaf's -- `RuntimeCompute` releases every live
        // sequence before its `Arc<Model<L>>` (and so the pool) can drop.
        Ok(FlashNextSequence {
            seq: unsafe { seq.into_static() },
            context: self.table.new_context(),
            drafts: Vec::new(),
            next_span: 0,
        })
    }

    fn release_sequence(&self, _model: &Self::Model, _sequence: Self::Sequence) {}

    fn allocate_sequence_shared(
        &self,
        model: &Self::Model,
        context_tokens: u32,
        prefix: &Self::Prefix,
    ) -> Result<Self::Sequence, i32> {
        let seq = model
            .pool
            .alloc_shared(context_tokens, &prefix.prefix)
            .map_err(|e| leaf_error("shared sequence alloc", e))?;
        // Safety: as `allocate_sequence`'s.
        Ok(FlashNextSequence {
            seq: unsafe { seq.into_static() },
            context: prefix.context.clone(),
            drafts: Vec::new(),
            next_span: 0,
        })
    }

    fn publish_prefix(
        &self,
        _model: &Self::Model,
        sequence: &mut Self::Sequence,
        prefix_tokens: u32,
        retained_slot: u32,
    ) -> Result<Self::Prefix, i32> {
        // The publisher stands exactly at `prefix_tokens` (the pool refuses
        // anywhere else), so its context is the one at the prefix's end.
        let prefix = sequence
            .seq
            .publish_prefix(prefix_tokens, retained_slot)
            .map_err(|e| leaf_error("prefix publish", e.to_string()))?;
        Ok(FlashNextPrefix { prefix, context: sequence.context.clone() })
    }

    fn release_prefix(&self, _model: &Self::Model, _prefix: Self::Prefix) {}

    fn capture_checkpoint(
        &self,
        _model: &Self::Model,
        sequence: &mut Self::Sequence,
        opener_tokens: u32,
        retained_slot: u32,
    ) -> Result<Self::Checkpoint, i32> {
        let checkpoint = sequence
            .seq
            .capture_checkpoint(opener_tokens, retained_slot)
            .map_err(|e| leaf_error("checkpoint capture", e.to_string()))?;
        Ok(FlashNextCheckpoint { checkpoint, context: sequence.context.clone() })
    }

    fn checkpoint_lent_pages(&self, sequence: &Self::Sequence, checkpoint: &Self::Checkpoint) -> u32 {
        checkpoint.checkpoint.lent_by(&sequence.seq)
    }

    fn allocate_sequence_from_checkpoint(
        &self,
        model: &Self::Model,
        context_tokens: u32,
        checkpoint: &Self::Checkpoint,
    ) -> Result<(Self::Sequence, u64), i32> {
        let seq = model
            .pool
            .alloc_from_checkpoint(context_tokens, &checkpoint.checkpoint)
            .map_err(|e| leaf_error("checkpoint claim", e))?;
        // The leaf's own measure of the claim, as CudaLeaf reports it.
        let micros = checkpoint.checkpoint.stats().last_claim_micros;
        // Safety: as `allocate_sequence`'s.
        let sequence = FlashNextSequence {
            seq: unsafe { seq.into_static() },
            context: checkpoint.context.clone(),
            drafts: Vec::new(),
            next_span: 0,
        };
        Ok((sequence, micros.round().max(0.0) as u64))
    }

    fn checkpoint_snapshot_bytes(&self, _model: &Self::Model, checkpoint: &Self::Checkpoint) -> Result<u64, i32> {
        checkpoint
            .checkpoint
            .snapshot_bytes()
            .map(Self::blob_bytes)
            .map_err(|e| leaf_error("checkpoint snapshot size", e.to_string()))
    }

    fn checkpoint_snapshot_into(
        &self,
        _model: &Self::Model,
        checkpoint: &Self::Checkpoint,
        dst: &mut [u8],
    ) -> Result<(), i32> {
        // A checkpoint is taken after a prefill, which leaves no drafts.
        let rest = Self::write_context(&checkpoint.context, &[], dst)?;
        checkpoint.checkpoint.snapshot_into(rest).map_err(|e| leaf_error("checkpoint snapshot", e.to_string()))
    }

    fn prefix_snapshot_bytes(&self, _model: &Self::Model, prefix: &Self::Prefix) -> Result<u64, i32> {
        prefix
            .prefix
            .snapshot_bytes()
            .map(Self::blob_bytes)
            .map_err(|e| leaf_error("prefix snapshot size", e.to_string()))
    }

    fn prefix_snapshot_into(&self, _model: &Self::Model, prefix: &Self::Prefix, dst: &mut [u8]) -> Result<(), i32> {
        // A prefix is published after a prefill, which leaves no drafts.
        let rest = Self::write_context(&prefix.context, &[], dst)?;
        prefix.prefix.snapshot_into(rest).map_err(|e| leaf_error("prefix snapshot", e.to_string()))
    }

    /// ADR 0029's identity (spec flash-next/05): this artifact's content
    /// hash, the KV format, the Flash-Next pool's own layout version, and
    /// (GitHub #816) the drafter where it keeps a window in every slot,
    /// DFlash2's ([`BlobIdentity::of_flash_next_load`]). A 27B blob differs in
    /// the artifact and the version both.
    fn blob_identity(&self) -> BlobIdentity {
        BlobIdentity::of_flash_next_load(
            self.artifact_hash,
            self.options.kv_format,
            self.options.speculation,
            self.dflash2_hash,
            self.layout_version.get().copied().unwrap_or(0),
        )
    }

    fn next_span(&self, sequence: &mut Self::Sequence, tokens: u32) {
        sequence.next_span = tokens;
    }

    fn prefill(
        &self,
        model: &Self::Model,
        sequence: &mut Self::Sequence,
        tokens: &[TokenId],
        start_position: u32,
        drafter_floor: u32,
        next_prompt_token: Option<TokenId>,
        keeps_draw: bool,
        keeps_scores: bool,
        params: DecodeParams,
        permitted: &[TokenId],
        redirect: Option<&mut DrawRedirect<'_>>,
        out_logits: Option<&mut [f32]>,
        attention: Option<&mut AttentionRead>,
    ) -> Result<SpanDrawn, i32> {
        self.prefill_span(
            model,
            sequence,
            tokens,
            start_position,
            drafter_floor,
            next_prompt_token,
            keeps_draw,
            keeps_scores,
            params,
            permitted,
            redirect,
            None,
            out_logits,
            attention,
        )
    }

    /// GitHub #557: a span of a multimodal prompt, on a load with vision --
    /// its three-axis positions, its rope delta and the media columns over
    /// its placeholders (the n-gram rows hash the placeholders' ids, as the
    /// checkpoint's own does). GitHub #1020: an image's attention readout, on
    /// Qwen4-35B-A3B's loads.
    fn prefill_multimodal(
        &self,
        model: &Self::Model,
        sequence: &mut Self::Sequence,
        tokens: &[TokenId],
        start_position: u32,
        drafter_floor: u32,
        next_prompt_token: Option<TokenId>,
        keeps_draw: bool,
        keeps_scores: bool,
        params: DecodeParams,
        permitted: &[TokenId],
        redirect: Option<&mut DrawRedirect<'_>>,
        span: MultimodalSpan<'_, Self::Media>,
        out_logits: Option<&mut [f32]>,
        attention: Option<&mut AttentionRead>,
    ) -> Result<SpanDrawn, i32> {
        // Flash-Next's head builds its entry from the span's own next token
        // (GitHub #520), so it reads no axes before the span.
        let span = step::MultimodalPrefill {
            positions: span.positions,
            rope_delta: span.rope_delta,
            media: span.media.map(|media| step::SpanMediaColumns {
                embedding: media.embedding,
                first_column: media.first_column,
                scatter_indices: media.scatter_indices,
            }),
            previous: None,
        };
        self.prefill_span(
            model,
            sequence,
            tokens,
            start_position,
            drafter_floor,
            next_prompt_token,
            keeps_draw,
            keeps_scores,
            params,
            permitted,
            redirect,
            Some(span),
            out_logits,
            attention,
        )
    }

    fn pending_token(&self, sequence: &Self::Sequence) -> Option<TokenId> {
        sequence.seq.pending_token().map(|token| token as TokenId)
    }

    // GitHub #1006 (spec #997): the program keeps a prefill's and a plain
    // round's draw's scores, as the 27B's does, and (#994) a verify round's
    // for a lane whose run the host cut.
    fn repair(
        &self,
        model: &Self::Model,
        sequence: &mut Self::Sequence,
        params: DecodeParams,
        permitted: &ignis_core::constrained::PermittedMask,
    ) -> Result<TokenId, i32> {
        step::repair_program(&model.model, &model.pool, &mut sequence.seq, sampling_params(params), permitted)
            .map(|token| token as TokenId)
            .map_err(|e| leaf_error("repair", e))
    }

    fn decode(
        &self,
        model: &Self::Model,
        sequences: &mut [&mut Self::Sequence],
        lanes: &[DecodeLane<'_>],
    ) -> Result<Vec<LaneRun>, i32> {
        self.decode_round(model, sequences, lanes, None)
    }

    // GitHub #994 (spec #997): a checked lane keeps speculation, and the
    // verify commit takes the host's cut of its run, as on the 27B (#590).
    fn decode_cut(
        &self,
        model: &Self::Model,
        sequences: &mut [&mut Self::Sequence],
        lanes: &[DecodeLane<'_>],
        cut: &mut dyn FnMut(usize, &[TokenId]) -> usize,
    ) -> Result<Vec<LaneRun>, i32> {
        self.decode_round(model, sequences, lanes, Some(cut))
    }

    fn alloc_snapshot_buf(&self, bytes: u64) -> Result<Self::SnapshotBuf, i32> {
        let arena = self
            .arena
            .as_ref()
            .ok_or_else(|| leaf_error("snapshot alloc", "no KV-RAM arena (--reuse-kv-host-pool-bytes 0)".to_string()))?;
        arena.alloc(bytes).map_err(|e| match e {
            // A fragmented arena is a refusal, not a failure (GitHub #213).
            PinnedAllocError::NoRoom => ignis_core::seq::NO_HOST_ROOM,
            PinnedAllocError::Failed(message) => leaf_error("snapshot alloc", message),
        })
    }

    fn host_blob_fits(&self, bytes: u64) -> bool {
        self.arena.as_ref().is_some_and(|arena| arena.fits(bytes))
    }

    fn snapshot_bytes(&self, _model: &Self::Model, sequence: &Self::Sequence) -> Result<u64, i32> {
        sequence.seq.snapshot_bytes().map(Self::blob_bytes).map_err(|e| leaf_error("snapshot size", e.to_string()))
    }

    fn snapshot_into(&self, _model: &Self::Model, sequence: &Self::Sequence, dst: &mut [u8]) -> Result<(), i32> {
        let rest = Self::write_context(&sequence.context, self.carried_drafts(sequence), dst)?;
        sequence.seq.snapshot_into(rest).map_err(|e| leaf_error("snapshot", e.to_string()))
    }

    fn restore_sequence(&self, _model: &Self::Model, sequence: &mut Self::Sequence, src: &[u8]) -> Result<(), i32> {
        let (context, drafts, blob) = self.read_context(src).map_err(|e| leaf_error("restore", e))?;
        sequence.seq.restore(blob).map_err(|e| leaf_error("restore", e.to_string()))?;
        sequence.context = context;
        sequence.drafts = drafts;
        Ok(())
    }

    fn windowed_transfer(&self) -> bool {
        true
    }

    fn snapshot_window(
        &self,
        _model: &Self::Model,
        sequence: &Self::Sequence,
        window: TransferWindow,
        dst: &mut [u8],
    ) -> Result<(), i32> {
        // The context block is host memory: written here, now.
        let mut dst = dst;
        let block = CONTEXT_BLOCK_BYTES as u64;
        if window.offset < block {
            let mut bytes = [0u8; CONTEXT_BLOCK_BYTES];
            Self::write_context(&sequence.context, self.carried_drafts(sequence), &mut bytes)?;
            let take = ((window.offset + window.bytes).min(block) - window.offset) as usize;
            let (head, rest) = std::mem::take(&mut dst).split_at_mut(take);
            head.copy_from_slice(&bytes[window.offset as usize..][..take]);
            dst = rest;
        }
        let Some(pool) = Self::pool_window(window) else {
            return Ok(());
        };
        // SAFETY: the disk tier keeps `dst` alive and unread, and the
        // sequence unstepped, until a fence taken after this has passed.
        unsafe { sequence.seq.snapshot_window(pool, dst) }.map_err(|e| leaf_error("snapshot window", e.to_string()))
    }

    fn restore_window(
        &self,
        _model: &Self::Model,
        sequence: &mut Self::Sequence,
        window: TransferWindow,
        src: &[u8],
    ) -> Result<(), i32> {
        // The first window carries the whole context block (a window is far
        // larger than it): read, checked and taken before any pool byte
        // moves. The sequence refuses every step until its last window has
        // landed, so its context changing first is never seen.
        let mut src = src;
        if window.offset == 0 {
            let (context, drafts, rest) = self.read_context(src).map_err(|e| leaf_error("restore window", e))?;
            sequence.context = context;
            sequence.drafts = drafts;
            src = rest;
        } else if window.offset < CONTEXT_BLOCK_BYTES as u64 {
            return Err(leaf_error("restore window", format!("a window at {} splits the context block", window.offset)));
        }
        let Some(pool) = Self::pool_window(window) else {
            return Ok(());
        };
        // SAFETY: as `snapshot_window`, for `src` and the sequence.
        unsafe { sequence.seq.restore_window(pool, src) }.map_err(|e| leaf_error("restore window", e.to_string()))
    }

    fn transfer_fence(&self, model: &Self::Model) -> Result<u64, i32> {
        model.pool.fence().map_err(|e| leaf_error("transfer fence", e))
    }

    fn transfer_passed(&self, model: &Self::Model, fence: u64) -> Result<bool, i32> {
        model.pool.fence_passed(fence).map_err(|e| leaf_error("transfer fence", e))
    }

    fn transfer_wait(&self, model: &Self::Model, fence: u64) -> Result<(), i32> {
        model.pool.fence_wait(fence).map_err(|e| leaf_error("transfer fence", e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Spec vram-budget/03: a blob window less the context block is the
    /// pool's window at the pool blob's own offsets, so the pool's windows
    /// run in order from 0 and cover its blob exactly once.
    #[test]
    fn a_blob_window_maps_to_the_pool_window_past_the_context_block() {
        let blob_bytes = CONTEXT_BLOCK_BYTES as u64 + 10_000;
        let window = |offset, bytes| TransferWindow { offset, bytes, blob_bytes };
        let pool = |offset, bytes| Window { offset, bytes, blob_bytes: 10_000 };
        assert_eq!(FlashNextLeaf::pool_window(window(0, 4096)), Some(pool(0, 4096 - 256)));
        assert_eq!(FlashNextLeaf::pool_window(window(4096, 4096)), Some(pool(4096 - 256, 4096)));
        assert_eq!(FlashNextLeaf::pool_window(window(0, 256)), None, "the block alone");
        assert_eq!(FlashNextLeaf::pool_window(window(100, 200)), Some(pool(0, 44)));
        // Windows of any size tile the pool blob in order.
        for size in [300u64, 4096, 7000, blob_bytes] {
            let mut next = 0;
            let mut offset = 0;
            while offset < blob_bytes {
                let bytes = size.min(blob_bytes - offset);
                if let Some(p) = FlashNextLeaf::pool_window(window(offset, bytes)) {
                    assert_eq!(p.offset, next, "size {size}");
                    next += p.bytes;
                }
                offset += bytes;
            }
            assert_eq!(next, 10_000, "size {size}");
        }
    }

    /// GitHub #816: the block carries the n-gram context and, after it, the
    /// drafts the sequence's next verify round takes, so a moved sequence
    /// verifies the drafts it would have. With none its bytes are the
    /// context's alone, as before; a block that cannot hold them, or names
    /// more than it holds, is refused rather than cut or read past.
    #[test]
    fn the_block_carries_the_context_and_the_next_rounds_drafts() {
        let recent = [11u32, 12, 13];
        let drafts = [7u32, 8, 9, 10, 11, 12, 13];
        let mut blob = vec![0xEEu8; CONTEXT_BLOCK_BYTES + 8];
        let rest = FlashNextLeaf::write_block(&recent, &drafts, &mut blob).expect("it fits").len();
        assert_eq!(rest, 8, "the pool's bytes start past the block");
        let (got_recent, got_drafts, rest) = FlashNextLeaf::read_block(&blob).expect("it reads");
        assert_eq!((got_recent.as_slice(), got_drafts.as_slice(), rest.len()), (&recent[..], &drafts[..], 8));

        let mut bare = vec![0xEEu8; CONTEXT_BLOCK_BYTES];
        FlashNextLeaf::write_block(&recent, &[], &mut bare).expect("no drafts");
        let mut context_alone = vec![0u8; CONTEXT_BLOCK_BYTES];
        for (i, word) in [3u32, 11, 12, 13].into_iter().enumerate() {
            context_alone[4 * i..4 * i + 4].copy_from_slice(&word.to_le_bytes());
        }
        assert_eq!(bare, context_alone, "a block with no drafts is the context's alone");
        assert_eq!(FlashNextLeaf::read_block(&bare).expect("it reads").1, Vec::<u32>::new());

        assert!(FlashNextLeaf::write_block(&recent, &[1; 61], &mut blob).is_err(), "61 drafts and 3 tokens do not fit");
        FlashNextLeaf::write_block(&recent, &drafts, &mut blob).expect("it fits");
        blob[16..20].copy_from_slice(&60u32.to_le_bytes());
        let past = FlashNextLeaf::read_block(&blob).expect_err("a count past the block");
        assert!(past.contains("60 drafts"), "{past}");
    }
}
