//! The production step-ABI leaf (GitHub #61 / P1-25): a real GPU-backed
//! [`StepLeaf`] over the vendored full program (P1-23, `ignis_core::step`)
//! — the first backend `ignis-server` drives beyond `MockCompute`.
//!
//! [`CudaLeaf`] owns everything `ignis_model_load` needs to (re)build a
//! model handle on demand — the artifact reader, its device-materialized
//! weights, the bound-tensor handles — plus the CUDA device context they
//! were materialized on (kept alive: the device memory is not valid once
//! the context is destroyed). [`StepLeaf::load_model`] sizes the
//! sequence-state pool deterministically from [`CudaLeafConfig`]
//! (`slot_count` sequences of up to `max_context_tokens` each) rather than
//! from the VRAM left over after the weights land: an earlier attempt at
//! the latter (`Device::free_bytes` minus a fixed reserve, handed straight
//! to `ignis_paged_kv_page_budget`) OOM'd on the real 27B artifact — the
//! model's real post-load footprint (weights + the program's own
//! workspace) leaves far less headroom than a naive `total - weights`
//! guess, and a wrong guess fails as a hard `cudaMalloc` error, not a
//! graceful degradation. Auto-sizing from real free VRAM (the target
//! envelope README describes) needs the leaf to report its own workspace
//! footprint first — later work, not needed for a correct G1 server.

#![cfg(feature = "cuda")]

use ignis_artifact::{
    CudaDevice, Device, MaterializationPlan, MaterializedArtifact, ObjectHandle, Reader,
};
use ignis_core::model_load::{self, Model as CoreModel};
use ignis_core::seq::{
    HostPinnedPool, PinnedAllocError, PinnedBuffer, Seq, SeqCheckpoint, SeqPool, SeqPoolBudget,
    SeqPrefix, Window,
    snapshot_format_version,
};
use ignis_core::step;
use ignis_core::{
    ArtifactHash, BlobIdentity, DecodeParams, KvFormat, KvGeometry, KvPoolPlan, ModelConfig,
    N_DECODE_LANES, TokenId, plan_kv_pool_for_context,
};

use ignis_core::vision::MediaItem;

use crate::{
    AttentionRead, DecodeLane, DrawRedirect, LaneRun, MultimodalSpan, ReservedBytes, RuntimeStats, SpanDrawn,
    StepLeaf, TransferWindow,
};

/// Sizing knobs for the leaf's sequence-state pool and program scratch.
#[derive(Debug, Clone, Copy)]
pub struct CudaLeafConfig {
    /// The largest single sequence's KV reservation, in tokens (mirrors
    /// `ignis_core::SchedulerConfig::max_sequence_tokens`). Also the bound
    /// `ignis_model_load` sizes the GQA attention workspace reservation
    /// for (P2-01, GitHub #83) — must not be raised without also rebuilding
    /// the model handle.
    pub max_context_tokens: u32,
    /// The KV storage format this load runs on (ADR 0022, GitHub #122),
    /// fixed for the life of the model handle. It decides the pool's
    /// planes, so the same `kv_pool_bytes` buys 7.11x the tokens under
    /// hq-e8-2b as under BF16.
    pub kv_format: KvFormat,
    /// The paged-KV pool budget, in **bytes**: the pool every live sequence
    /// draws its pages from. Never in tokens — what this budget is worth in
    /// tokens is derived from `kv_format` and reported at load. Sized
    /// independently of `slot_count * max_context_tokens` — see
    /// [`CudaLeafConfig::default`].
    pub kv_pool_bytes: u64,
    /// The load's decode lanes (GitHub #336): the sequence pool's slots and
    /// the widest round the model serves, `1..=`[`N_DECODE_LANES`] -- the
    /// one number the pool and `ignis_model_load` are both sized by, so
    /// neither can promise a lane the other does not hold. Every round
    /// reservation the plan lays out follows it (sampling, the decode and
    /// verify rounds' buffers, the drafter's), as the lanes' state and the
    /// hq residual window always have.
    pub slot_count: u32,
    /// Retained slots the sequence pool holds past the lanes (GitHub #211,
    /// #215): a lane's mutable state each, reserved at load, where every
    /// published prefix's and captured checkpoint's image lives. Device ones
    /// (`--reuse-retained-device`) sit in the state arenas and host ones
    /// (`--reuse-retained-host`, GitHub #281) in one pinned host block; the device
    /// ones take the low indices. Both 0 reserves none, and then nothing can
    /// be published or captured.
    pub retained_device_slots: u32,
    pub retained_host_slots: u32,
    /// The prefill chunk width, in tokens: how wide a span the program's
    /// prefill scratch must serve (`--model-prefill-chunk`, GitHub #87) --
    /// since GitHub #489 the wider of it and the solo width, which the
    /// scheduler narrows from while a lane is decode-ready. A
    /// nonzero multiple of 128, validated by the server's config module
    /// before any loader work starts. `ignis_model_load` reserves the
    /// program scratch for a chunk of this width at load time (P2-01,
    /// GitHub #83), and the chunk loop that spends it landed with GitHub
    /// #84: prefill traverses a span one chunk at a time, synchronizing
    /// once per chunk, not once per token.
    pub prefill_chunk_tokens: u32,
    /// Speculative decoding, fixed for the life of the model handle (P5-02,
    /// GitHub #150). With it, the leaf binds the drafter's weights — which
    /// `handles` must then carry (`ignis_artifact::bind_model_scope_27b`) —
    /// and the sequence pool carries its per-slot window; `None` is today's
    /// load.
    pub speculation: Option<ignis_core::Speculation>,
    /// Vision, fixed for the life of the model handle (GitHub #177). With it,
    /// `handles` must carry the `vision/*` objects
    /// (`ignis_artifact::bind_model_scope_27b_with`) and the load reserves the
    /// encoder workspace (inside the prefill scratch, GitHub #212) and output
    /// transient before the pool is built; `None` is today's load.
    pub vision: Option<ignis_core::Vision>,
    /// The text rotary table this load runs on (`--model-rope-scaling`, GitHub
    /// #227): [`ignis_core::RopeScaling::NONE`] is the linear table the
    /// engine has always used, and a YaRN factor rescales the trained
    /// 262,144-position envelope so a longer context means something.
    /// Frozen for the life of the load, like the two above: a sequence's
    /// cached keys are rotated with it.
    pub rope_scaling: ignis_core::RopeScaling,
    /// The prompt attention's band-pass precision (`--model-prefill-attention`,
    /// GitHub #335): the 8-bit band by default, or the FP16-accumulate fallback. Fixed
    /// for the life of the load; Flash-Next's QSA ignores it.
    pub prefill_attention: ignis_core::PrefillAttention,
    /// The trellis prefill's route (`--model-prefill-linear`, GitHub #505):
    /// the fused prefill by default, or the dense one (GitHub #509), whose one
    /// buffer is the plan's `trellis_dense` line. Fixed for the life of the
    /// load; the NVFP4 body and Flash-Next take the fused default.
    pub prefill_linear: ignis_core::PrefillLinear,
}

impl Default for CudaLeafConfig {
    fn default() -> Self {
        Self {
            // The same defaults `ignis_server::config` falls back to
            // (`crate::{DEFAULT_MAX_CONTEXT, auto_kv_pool_bytes,
            // DEFAULT_PREFILL_CHUNK}`, defined once alongside this module
            // rather than restated here): `cuda_scheduler` always
            // overrides these fields from the operator's resolved
            // `EngineShape`, so this default only matters to a caller that
            // builds a leaf directly (the GPU layer/program tests) rather
            // than through the server.
            max_context_tokens: crate::DEFAULT_MAX_CONTEXT,
            // hq-e8-2b since GitHub #123 wired its attention routes: the
            // serving default ADR 0022 named, now that it can serve. A test
            // that wants the oracle format says `KvFormat::Bf16` rather than
            // inheriting it from here.
            kv_format: KvFormat::default(),
            kv_pool_bytes: crate::auto_kv_pool_bytes(
                KvFormat::default(),
                crate::DEFAULT_MAX_CONTEXT,
            ),
            slot_count: N_DECODE_LANES as u32,
            // The server's own defaults (GitHub #281).
            retained_device_slots: crate::DEFAULT_RETAINED_DEVICE_SLOTS,
            retained_host_slots: crate::DEFAULT_RETAINED_HOST_SLOTS,
            prefill_chunk_tokens: crate::DEFAULT_PREFILL_CHUNK,
            speculation: None,
            vision: None,
            rope_scaling: ignis_core::RopeScaling::NONE,
            prefill_attention: ignis_core::PrefillAttention::default(),
            prefill_linear: ignis_core::PrefillLinear::default(),
        }
    }
}

/// The production leaf: owns the CUDA device context, the device-
/// materialized artifact, and the bound-tensor handles `ignis_model_load`
/// reads on every (re)load.
pub struct CudaLeaf {
    // Read only for `RuntimeStats::free_vram_bytes` (GitHub #186), never to
    // size the KV pool — see the module doc; otherwise held purely so the
    // device context outlives `artifact` and every loaded model, since
    // dropping it would invalidate their device memory.
    device: CudaDevice,
    reader: Reader,
    artifact: MaterializedArtifact,
    handles: Vec<ObjectHandle>,
    config: CudaLeafConfig,
    /// The pinned KV-RAM arena every snapshot blob is placed in (GitHub
    /// #213), or `None` before [`CudaLeaf::with_kv_ram_arena`] pins one —
    /// which is what a leaf built for a test that never spills wants.
    ///
    /// Declared last on purpose: fields drop in declaration order, so this
    /// one goes after everything above it. What it must outlive is not in
    /// this struct at all but in `RuntimeCompute`'s snapshot maps, whose
    /// `Drop` frees them before it lets go of the model.
    host_pool: Option<HostPinnedPool>,
}

impl CudaLeaf {
    /// Build a leaf over an already device-materialized artifact
    /// (`ignis_artifact::materialize` against `bind_text_scope_27b`'s
    /// plan). The caller does the one-time device setup + weight upload;
    /// the leaf owns all of it from here so it can (re)load the model and
    /// size the sequence pool.
    pub fn new(
        device: CudaDevice,
        reader: Reader,
        artifact: MaterializedArtifact,
        handles: Vec<ObjectHandle>,
        config: CudaLeafConfig,
    ) -> Self {
        Self {
            device,
            reader,
            artifact,
            handles,
            config,
            host_pool: None,
        }
    }

    /// Pin `bytes` of KV-RAM as the one arena every snapshot blob is placed
    /// in (GitHub #213, ADR 0030), and hold it for as long as this leaf
    /// lives. `bytes` of 0 pins nothing and leaves the tier disabled.
    ///
    /// A load calls this before it serves anything: the pinning happens once
    /// here rather than per blob, which is what keeps `cudaHostAlloc` off the
    /// serving path and the process's shared GPU memory fixed on Windows.
    /// `Err` when the region cannot be pinned — the start is refused, since a
    /// leaf that cannot hold KV-RAM is not the engine the operator asked for.
    pub fn with_kv_ram_arena(mut self, bytes: u64) -> Result<Self, String> {
        self.host_pool = Some(HostPinnedPool::create(bytes)?);
        Ok(self)
    }
}

impl Drop for CudaLeaf {
    fn drop(&mut self) {
        // `artifact`'s weight arena has no `Drop` of its own — releasing it
        // needs the `Device` that produced it, so it must happen explicitly
        // here, before field auto-drop runs `device`'s own `Drop` (which
        // only tears down its load stream/event, never this allocation).
        // Without this, every load leaks its ~19 GB arena for the rest of
        // the process (the fault this fixes: multiple GPU tests in one
        // process accumulate one arena per `harness()` call). The token
        // embedding's mapped host table (ADR 0062) goes with it: an idle
        // unload or a switch gives its pinned RAM back.
        let _ = self.artifact.release_arena(&mut self.device);
    }
}

impl CudaLeafConfig {
    /// The paged KV this load's pool holds (GitHub #619): the 27B's
    /// attention layers and any the load's drafter adds
    /// (`ignis_core::seq::kv_geometry`, the rule the pool itself is built
    /// by). Every plan of the pool's pages and tokens reads it.
    pub fn kv_geometry(&self) -> KvGeometry {
        ignis_core::seq::kv_geometry(&ModelConfig::qwen38_27b(), self.speculation.map(|s| s.backend()))
    }

    /// What this config's byte budget buys under its format: the pool the
    /// leaf will build and the token capacity it holds.
    ///
    /// `Err` (a **load** failure, GitHub #122) when the budget cannot hold
    /// one `max_context_tokens` sequence, naming the budget, the format and
    /// the capacity it bought. The scheduler's admission accounting
    /// (`ignis_server::runtime::cuda_scheduler`) reads the page count from
    /// this same call, so the two can never drift.
    pub fn kv_pool_plan(&self) -> Result<KvPoolPlan, ignis_core::KvBudgetTooSmall> {
        plan_kv_pool_for_context(
            self.kv_format,
            self.kv_geometry(),
            self.kv_pool_bytes,
            self.max_context_tokens,
        )
    }

    /// The compatibility identity of state a load with these options
    /// produces, given the `artifact` it runs on and the blob
    /// `layout_version` its leaf writes (GitHub #189, ADR 0029).
    ///
    /// **This is where a load option becomes part of the identity or does
    /// not.** Two of this struct's eight fields do: `kv_format`, which
    /// decides what a KV page *is*, and `speculation`, whose presence and
    /// draft window decide whether the sequence pool carries the drafter's
    /// per-slot sections. The other six — `max_context_tokens`,
    /// `kv_pool_bytes`, `slot_count`, the retained slots,
    /// `prefill_chunk_tokens` and `vision` —
    /// decide how much work fits and how fast it goes, never what the bytes
    /// of a sequence mean, so state produced under one value must still be
    /// usable under another. `kv_pool_bytes` is the sharpest of them: it is
    /// the rest of a VRAM budget derived from the memory free at start, a
    /// number that differs from one start of the same server to the next, and
    /// an identity that moved with any of this would refuse every blob after
    /// a reboot for no reason at all.
    ///
    /// The operator's other flags — the bind address, the API key, the
    /// request timeout, `--reuse-prompt` — are not fields here at all: `ignis_server::runtime::cuda_scheduler` builds
    /// this struct out of an `EngineShape`, which never carried them.
    pub fn blob_identity(&self, artifact: ArtifactHash, layout_version: u32) -> BlobIdentity {
        BlobIdentity::of_load(artifact, self.kv_format, self.speculation, layout_version)
    }

    /// Every reservation a load with these options makes beside the weights
    /// and the KV pool, asked of the leaf before anything is on the device
    /// (GitHub #210). `plan` and
    /// `handles` are the binder's, not yet materialized.
    ///
    /// Pure in its options: asked again with another `slot_count` it gives
    /// that many lanes' lines, so a load can re-plan at fewer lanes before it
    /// allocates anything (GitHub #336).
    pub fn plan_reservations(
        &self,
        reader: &Reader,
        plan: &MaterializationPlan,
        handles: &[ObjectHandle],
    ) -> Result<PlannedReservations, String> {
        let model = model_load::plan_qwen38_27b_reservations_with_pool_slots(
            reader,
            plan,
            handles,
            self.prefill_chunk_tokens,
            self.max_context_tokens,
            self.kv_format,
            self.speculation,
            self.vision,
            self.rope_scaling,
            self.prefill_attention,
            self.prefill_linear,
            self.slot_count,
            self.retained_device_slots,
        )?;
        let pool = self.pool_plan(1)?;
        Ok(PlannedReservations {
            reserved: reserved_bytes(
                model,
                pool.lane_state_bytes,
                pool.retained_state_bytes,
                pool.hq_residual_bytes,
                0,
            ),
            retained_host_bytes: pool.retained_host_bytes,
        })
    }

    /// The device bytes a KV pool of `pages` pages occupies under these
    /// options, block tables included (GitHub #210).
    pub fn kv_pool_arena_bytes(&self, pages: u32) -> Result<u64, String> {
        self.pool_plan(pages).map(|plan| plan.kv_bytes)
    }

    fn pool_plan(&self, pages: u32) -> Result<ignis_core::seq::IgnisSeqPoolPlan, String> {
        SeqPool::plan(
            &ModelConfig::qwen38_27b(),
            &self.pool_budget(pages),
            self.speculation.map(|s| s.backend()),
        )
    }

    fn pool_budget(&self, pages: u32) -> SeqPoolBudget {
        SeqPoolBudget {
            kv_format: self.kv_format,
            kv_page_group_count: pages,
            max_context_tokens: self.max_context_tokens,
            slot_count: self.slot_count,
            retained_slot_count: self.retained_device_slots,
            retained_host_slot_count: self.retained_host_slots,
        }
    }
}

/// The plan lines of a model's reservations and its pool's (GitHub #210,
/// #211).
fn reserved_bytes(
    model: model_load::IgnisModelReservations,
    lane_state: u64,
    retained_slots: u64,
    hq_residual_window: u64,
    kv_pool: u64,
) -> ReservedBytes {
    ReservedBytes {
        workspace: model.workspace_bytes,
        trellis_workspace: model.trellis_workspace_bytes,
        trellis_dense: model.trellis_dense_bytes,
        tma_descriptors: model.tma_descriptor_bytes,
        media_embedding: model.media_embedding_bytes,
        sampling: model.sampling_bytes,
        decode_graph: model.decode_graph_bytes,
        verify_round: model.verify_round_bytes,
        drafter_round: model.drafter_round_bytes,
        mixed_graphs: model.mixed_graphs_bytes,
        lane_state,
        retained_slots,
        hq_residual_window,
        kv_pool,
    }
}

/// What a loaded model and its pool hold beside the weights, read off their
/// own buffers (GitHub #210): the lines a load checks against its VRAM plan
/// ([`ReservedBytes::check_planned`]). The leaf's stats report it, and the
/// replay examples' load, which holds the model and pool itself, reads it
/// here (GitHub #340).
pub fn loaded_reserved_bytes(model: &CoreModel, pool: &SeqPool) -> ReservedBytes {
    let pool_stats = pool.stats();
    reserved_bytes(
        model.stats().reserved,
        pool_stats.lane_state_bytes,
        pool_stats.retained_state_bytes,
        pool_stats.hq_residual_bytes,
        pool_stats.kv_arena_bytes,
    )
}

/// What [`CudaLeafConfig::plan_reservations`] found (GitHub #210).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedReservations {
    /// Every line but the KV pool's, which the VRAM plan sizes from the rest.
    pub reserved: ReservedBytes,
    /// The host retained slots' pinned block (GitHub #281): host memory,
    /// beside the VRAM plan rather than one of its lines.
    pub retained_host_bytes: u64,
}

/// The leaf's model handle: the loaded weights plus the sequence-state
/// pool sized for them. Both travel together — the step ABI takes the
/// pool and the model as separate parameters on every prefill/decode call.
pub struct CudaModel {
    model: CoreModel,
    pool: SeqPool,
}

// These wrap raw FFI pointers with no synchronization of their own. That is
// sound here because every `Compute` call the scheduler makes runs under
// `ignis-server::engine::Engine`'s single `Mutex` — never concurrently —
// matching `ignis_core::seq::SeqPool`'s own documented single-thread-driver
// contract.
unsafe impl Send for CudaModel {}
unsafe impl Sync for CudaModel {}
unsafe impl Send for CudaLeaf {}
unsafe impl Sync for CudaLeaf {}

/// Whether a load's decode-graph capture reached every width it serves
/// (GitHub #339): the capture attempts exact widths `1..=lanes` and no
/// wider (GitHub #336), so a 2-lane load is complete at 2 ready, not 8.
fn capture_complete(ready: u32, lanes: u32) -> bool {
    ready >= lanes
}

/// GitHub #687: the round shapes a capture left without a graph at a width
/// they serve, each as its draft window, the graph (`verify`, or
/// `drafter_append`: the DFlash2 drafter's append after the round's commit)
/// and those widths. A round of such a shape at such a width runs that part
/// eagerly: the same tokens, without the graph's gain (never a refusal of
/// service, ADR 0019), which the load says in a structured event rather than
/// leave to a silent fallback. The append's graphs are captured only where
/// the rounds defer their commit (a DFlash2 load, unless
/// `IGNIS_DEFER_VERIFY=0`), which the stats do not say, so a load is taken to
/// capture them when any of its shapes holds one: a capture that failed every
/// append of every shape is in the stats alone.
fn round_shapes_without_graphs(stats: &step::ProgramStats) -> Vec<(u32, &'static str, Vec<u32>)> {
    let appends = stats.shapes().iter().any(|shape| shape.drafter_append_graph_ready_mask != 0);
    stats
        .shapes()
        .iter()
        .flat_map(|shape| {
            let append = if appends { shape.widths_without_an_append_graph() } else { Vec::new() };
            [("verify", shape.widths_without_a_graph()), ("drafter_append", append)]
                .into_iter()
                .filter(|(_, widths)| !widths.is_empty())
                .map(|(graph, widths)| (shape.window, graph, widths))
        })
        .collect()
}

/// GitHub #714 (spec #711): the mixes whose graphs a capture that asked for
/// them could not make, each as `w+n` (`w` extended lanes beside `n` base
/// lanes), in the leaf's order. The grant never takes such a mix, stopping
/// short of it at the last mix the load holds (GitHub #711), and a round
/// forced at one runs at the uniform round shape `aggregate` would choose
/// (the same tokens a round of that shape commits, never a refusal), which
/// the load says in a structured event rather than leave to a silent
/// fallback; the program's stats count those rounds.
fn mixes_without_graphs(stats: &step::ProgramStats) -> Vec<String> {
    if !stats.mixed_graphs_asked {
        return Vec::new();
    }
    ignis_core::lane_lines::MIXES
        .iter()
        .enumerate()
        .filter(|&(at, _)| stats.mixed_graph_failed_mask >> at & 1 != 0)
        .map(|(_, (extended, base))| format!("{extended}+{base}"))
        .collect()
}

/// Log `message` (with `context`) and collapse it to the generic leaf
/// error code `StepLeaf` expects — `ignis_core`'s step/seq/model_load
/// wrappers already discarded the raw C return code in favor of a
/// descriptive string (`ignis_*_last_error`), so there is no real code
/// left to preserve here.
///
/// Goes through `tracing::error!` (GitHub #80), not a raw `eprintln!`: this
/// fires from `prefill`/`decode` on the leaf's own error path, and a raw
/// `eprintln!` is exactly the uncontrolled blocking console I/O spec §27
/// forbids on that path — `ignis-logging`'s bounded priority queue decouples
/// it from physical I/O the same as every other ERROR site. This is a
/// failure path only (never once per token/layer/kernel in the success
/// case, i.e. not the frequency spec §26 constrains), so it stays an ERROR
/// rather than needing further demotion.
fn leaf_error(context: &str, message: String) -> i32 {
    // hotpath-lint-allow: failure-only path (prefill/decode error return, see the doc comment above), reviewed exception (GitHub #80).
    tracing::error!(name: "ignis.runtime.leaf_error", context, error = %message, "step leaf error");
    -1
}

/// An [`AttentionRead`]'s buffers as the step ABI's readout, and the flag
/// the leaf's answer goes into.
pub(crate) fn step_readout(read: &mut AttentionRead) -> (step::AttentionReadout<'_>, &mut bool) {
    let AttentionRead { query, scores, set_argmax, set_peak, set_neighbours, set_rows, read } = read;
    (
        step::AttentionReadout {
            query,
            scores: scores.as_mut_slice(),
            set_argmax: set_argmax.as_mut_slice(),
            set_peak: set_peak.as_mut_slice(),
            set_neighbours: set_neighbours.as_mut_slice(),
            set_rows: set_rows.as_mut_slice(),
        },
        read,
    )
}

impl CudaLeaf {
    /// One decode round ([`StepLeaf::decode`]), with the host's cut of every
    /// checked lane's verified run when `cut` is given
    /// ([`StepLeaf::decode_cut`], GitHub #590).
    fn decode_round(
        &self,
        model: &<Self as StepLeaf>::Model,
        sequences: &mut [&mut <Self as StepLeaf>::Sequence],
        lanes: &[DecodeLane<'_>],
        cut: Option<&mut dyn FnMut(usize, &[TokenId]) -> usize>,
    ) -> Result<Vec<LaneRun>, i32> {
        // GitHub #336: the load's lanes, which the leaf refuses past too.
        if lanes.len() > self.config.slot_count as usize {
            return Err(leaf_error(
                "decode",
                format!(
                    "batch has {} sampling parameter sets; the load's decode lanes are {}",
                    lanes.len(),
                    self.config.slot_count
                ),
            ));
        }
        // GitHub #242: a **constrained** round, which is a different round
        // in two ways. It commits one token per lane — no drafts, because a
        // draft is proposed by a second model that knows nothing of a set,
        // and the leaf refuses a constrained lane in a verify round outright
        // rather than accepting one it cannot honour. And it takes the plain
        // path for the *whole batch*: a speculative load runs every round as
        // a verify round, so one `number` in flight would otherwise fail
        // every lane's round. The siblings lose that round's drafts, which
        // is a number's six rounds' worth and not a mode the engine stays
        // in.
        let stop_ids: Vec<Vec<i32>> = lanes
            .iter()
            .map(|lane| lane.stop_ids.iter().map(|&id| id as i32).collect())
            .collect();
        // GitHub #587: so does a lane whose draw the host checks -- unless
        // (GitHub #590) the host cuts its verified run, whose pending draft
        // then keeps the scores a repair reads. Such a lane costs its
        // neighbours nothing: they keep their drafts and the round its graph.
        let cut = cut.filter(|_| lanes.iter().any(|lane| lane.checked));
        let speculation = self.config.speculation.filter(|_| {
            lanes.iter().all(|lane| lane.permitted.is_empty() && (cut.is_some() || !lane.checked))
        });
        let Some(speculation) = speculation else {
            // One plain round, constrained lanes or none: each lane's draw
            // under its sampling, its set and its reasoning redirect (GitHub
            // #315), which reads the lane's stop ids.
            let permitted: Vec<Vec<i32>> = lanes
                .iter()
                .map(|lane| lane.permitted.iter().map(|&id| id as i32).collect())
                .collect();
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
            let drawn = step::decode_program_round(&model.model, &model.pool, sequences, &draws, None)
                .map_err(|e| leaf_error("decode", e))?;
            return Ok(drawn
                .into_iter()
                .zip(lanes)
                .map(|(drawn, lane)| LaneRun {
                    redirected: drawn.redirected,
                    ..LaneRun::drawn(drawn.token as TokenId, (!lane.permitted.is_empty()).then_some(drawn.probability))
                })
                .collect());
        };
        // P5-06 (GitHub #154, spec 05): a speculative load runs every round
        // as a verify round at the window it was loaded with. The DFlash2
        // drafter proposes inside the leaf (P5-05, GitHub #155), so no lane
        // passes drafts here; the leaf reports what each lane verified.
        let verify: Vec<step::VerifyLane<'_>> = lanes
            .iter()
            .zip(&stop_ids)
            .map(|(lane, stops)| step::VerifyLane {
                sampling: sampling_params(lane.params),
                remaining_tokens: lane.remaining_tokens,
                stop_ids: stops,
                drafts: &[],
                reasoning_close: close_id(lane.reasoning_close),
            })
            .collect();
        let runs = match cut {
            None => step::decode_program_verify_runs(
                &model.model,
                &model.pool,
                sequences,
                &verify,
                speculation.draft_tokens(),
            ),
            // GitHub #590: the checked lanes' commits are the host's to cut.
            Some(cut) => {
                let checked: Vec<bool> = lanes.iter().map(|lane| lane.checked).collect();
                let mut ids: Vec<TokenId> = Vec::new();
                let mut host_cut = |lane: usize, run: &[i32]| -> usize {
                    ids.clear();
                    ids.extend(run.iter().map(|&id| id as TokenId));
                    cut(lane, &ids)
                };
                step::decode_program_verify_cut(
                    &model.model,
                    &model.pool,
                    sequences,
                    &verify,
                    speculation.draft_tokens(),
                    &checked,
                    &mut host_cut,
                )
            }
        }
        .map_err(|e| leaf_error("decode", e))?;
        Ok(runs
            .into_iter()
            .map(|run| {
                // GitHub #689, #690, #712: the drafts it committed, at the lane's
                // own shape, in a round that split its lanes' asks or not.
                let spec = Some(run.counters());
                LaneRun {
                    tokens: run.tokens.into_iter().map(|id| id as TokenId).collect(),
                    spec,
                    drawn_probability: None,
                    redirected: run.redirected,
                }
            })
            .collect())
    }
}

impl StepLeaf for CudaLeaf {
    type Model = CudaModel;
    type Sequence = Seq<'static>;
    type Prefix = SeqPrefix<'static>;
    type Checkpoint = SeqCheckpoint<'static>;
    type SnapshotBuf = PinnedBuffer;
    type Media = step::MediaEmbedding<'static>;

    fn encode_media(&self, model: &Self::Model, item: &MediaItem) -> Result<Self::Media, i32> {
        encode_into_pool(&model.model, item, leaf_error)
    }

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
        mut redirect: Option<&mut DrawRedirect<'_>>,
        span: MultimodalSpan<'_, Self::Media>,
        out_logits: Option<&mut [f32]>,
        attention: Option<&mut AttentionRead>,
    ) -> Result<SpanDrawn, i32> {
        let token_ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let permitted_ids: Vec<i32> = permitted.iter().map(|&t| t as i32).collect();
        let stop_ids = redirect_stop_ids(redirect.as_deref());
        let (readout, read) = match attention {
            Some(read) => {
                let (readout, read) = step_readout(read);
                (Some(readout), Some(read))
            }
            None => (None, None),
        };
        let (drawn, was_read) = step::prefill_program_multimodal(
            &model.model,
            &model.pool,
            sequence,
            &token_ids,
            u64::from(start_position),
            u64::from(drafter_floor),
            next_prompt_token,
            keeps_draw,
            keeps_scores,
            step::LaneDraw {
                sampling: sampling_params(params),
                permitted: &permitted_ids,
                redirect: step_redirect(redirect.as_deref(), &stop_ids),
                permitted_temperature: params.permitted_temperature,
                // GitHub #1001: the "no value" its first step measures.
                measured: params.measured.map(|token| token as i32),
            },
            step::MultimodalPrefill {
                positions: span.positions,
                rope_delta: span.rope_delta,
                media: span.media.map(|media| step::SpanMediaColumns {
                    embedding: media.embedding,
                    first_column: media.first_column,
                    scatter_indices: media.scatter_indices,
                }),
                previous: span.previous.as_ref(),
            },
            out_logits,
            readout,
        )
        .map_err(|e| leaf_error("prefill", e))?;
        if let Some(read) = read {
            *read = was_read;
        }
        if let Some(redirect) = redirect.as_deref_mut() {
            redirect.redirected = drawn.redirected;
        }
        Ok(SpanDrawn { probability: drawn.probability, measured: drawn.measured })
    }

    fn load_model(&self) -> Result<Self::Model, i32> {
        // #710: under the GPU profile, the pool and the graphs' own line,
        // beside the leaf's, which names the load's configuration.
        let span = ignis_artifact::load_span();
        // P4-04 (GitHub #122): plan the pool before the weights go up. A
        // byte budget that cannot hold one configured context fails the
        // load here — naming the budget, the format and the capacity it
        // bought — rather than after a ~19 GB upload, or later still as an
        // admission promise the leaf can never honour.
        let plan = self
            .config
            .kv_pool_plan()
            .map_err(|e| leaf_error("kv pool plan", e.to_string()))?;
        // The format reaches the load itself (P4-05, GitHub #123), not just
        // the pool: the leaf sizes its attention workspace from it, and the
        // GQA layers refuse a pool built in the other one.
        // GitHub #177: the vision reservation is taken inside this load, so it
        // is on the device before the pool below is built.
        // GitHub #336: the model's rounds as wide as the pool's slots.
        let model = model_load::load_qwen38_27b_with_pool_slots(
            &self.reader,
            &self.artifact,
            &self.handles,
            self.config.prefill_chunk_tokens,
            self.config.max_context_tokens,
            self.config.kv_format,
            self.config.speculation,
            self.config.vision,
            self.config.rope_scaling,
            self.config.prefill_attention,
            self.config.prefill_linear,
            self.config.slot_count,
            self.config.retained_device_slots,
        )
        .map_err(|e| leaf_error("model load", e))?;
        // The review of spec #503: the prefill routes this load runs, the
        // gated delta net's among them, which no option names (the leaf decides
        // it from the card, or the measurement switch IGNIS_GDN_PREFILL does).
        // GitHub #651, #653: and the MLP gate and up product's, the epilogue
        // it runs, `quant` unless the measurement switch IGNIS_PREFILL_SWIGLU
        // names `fused` or `split`, `none` on the trellis body.
        // GitHub #652: and the layout its W4A4 products read their activations
        // in, `ktile` unless IGNIS_W4A4_ACTIVATION_LAYOUT=token, `none` where
        // the prefill runs no such product.
        // hotpath-lint-allow: model-load-time only (`load_model`, runs once per process start), not per-token/decode-round (GitHub #80).
        tracing::info!(
            name: "ignis.runtime.prefill_routes",
            prefill_linear = self.config.prefill_linear.as_str(),
            prefill_attention = self.config.prefill_attention.as_str(),
            gdn_prefill = model.gdn_prefill().as_str(),
            prefill_swiglu = model.prefill_swiglu().map_or("none", |route| route.as_str()),
            w4a4_activation_layout = model.w4a4_activation_layout().map_or("none", |layout| layout.as_str()),
            "prefill routes"
        );
        // GitHub #572 (spec #570): the attention route of the decode and
        // verify rounds, which no option names either (the leaf decides it
        // from the card, or the measurement switch IGNIS_HQ_DECODE_ATTENTION
        // names today's route): `ours` on a Blackwell card's hq-e8-2b load.
        // GitHub #627: and the MTP head's matrices, `ours` on an RTX 30 or
        // RTX 40 card (or under IGNIS_MTP_HEAD_LINEAR=ours), `none` without
        // the head.
        // hotpath-lint-allow: model-load-time only (`load_model`, runs once per process start), not per-token/decode-round (GitHub #80).
        tracing::info!(
            name: "ignis.runtime.decode_routes",
            hq_decode_attention = model.hq_decode_attention().as_str(),
            mtp_head_linear = model.mtp_head_linear().map_or("none", |route| route.as_str()),
            "decode routes"
        );
        let cfg = ModelConfig::qwen38_27b();
        // The pool holds the pages the byte budget bought under this load's
        // format, shared across the slots; `max_context_tokens` is the
        // per-sequence cap drawn against it.
        // `ignis_server::runtime::cuda_scheduler` reads the same plan, so
        // admission can never promise more pages than this pool holds.
        // P5-03 (GitHub #152): the drafter's window is per-sequence state,
        // so a speculative load's pool carries it for every slot.
        let pool = SeqPool::create_with_speculation(
            &cfg,
            &self.config.pool_budget(plan.page_count),
            self.config.speculation.map(|s| s.backend()),
        )
        .map_err(|e| leaf_error("seq pool create", e))?;
        // GitHub #122: report what the budget actually bought, read back
        // from the pool the leaf built rather than from the plan that asked
        // for it — a format change has to show up here as a number, not as
        // a surprise under load. Fires once per model load, the same
        // frequency class as `ignis.process.started`.
        let pool_stats = pool.stats();
        // hotpath-lint-allow: model-load-time only (`load_model`, runs once per process start), not per-token/decode-round (GitHub #80).
        tracing::info!(
            name: "ignis.runtime.kv_pool",
            kv_format = self.config.kv_format.as_str(),
            budget_bytes = self.config.kv_pool_bytes,
            pool_bytes = plan.pool_bytes,
            bytes_per_token = pool_stats.kv_bytes_per_token,
            page_count = pool_stats.kv_page_group_count,
            token_capacity = pool_stats.kv_token_capacity,
            max_context_tokens = self.config.max_context_tokens,
            // GitHub #177: what vision took before the pool (0 without it),
            // beside the capacity the pool holds after it.
            vision_max_tokens = self.config.vision.map_or(0, |v| v.max_tokens()),
            vision_reserved_bytes = model.stats().vision_reserved_bytes,
            // GitHub #227: `none`, or the YaRN spec the table was built
            // from -- the one place a long-context run can be checked
            // against what the operator meant to ask for.
            rope_scaling = %self.config.rope_scaling,
            "kv pool"
        );
        // P3-05 (GitHub #102, ADR 0019): capture the decode graphs once,
        // right after the pool exists and before any sequence is ever
        // allocated -- a per-width capture failure degrades that width to
        // the eager per-lane loop, never model load. `capture_decode_graphs`
        // itself never returns Err for that reason; only a null model/pool
        // (impossible here), a value of `IGNIS_ROUND_TIMING` other than
        // `0` or `1` (GitHub #674), of `IGNIS_DECODE_GRAPH_COPIES` other
        // than `1` or `wide` (GitHub #677, #680), of `IGNIS_DEFER_VERIFY`
        // other than `0` or `1` (GitHub #676), of `IGNIS_GDN_GATING` other
        // than `chain` or `branch` (GitHub #681) or, on a load with an
        // extended round shape, of `IGNIS_EXTENDED_ATTENTION` other than
        // `ours` or `vendored` (GitHub #688) or of `IGNIS_EXTENDED_ONE_PASS`
        // other than `1` or `0` (GitHub #778) would.
        //
        // Format-independent since P4-05 (GitHub #123): a capture set is one
        // per process either way, and the hq codec keeps fixed bytes per row
        // with a bounded, host-free escalation path, so the addresses a
        // width's graph bakes in are as stable under hq as under BF16 (ADR
        // 0022). #122's outright skip under hq is gone with the refusal it
        // existed to avoid eight copies of.
        let capture = step::capture_decode_graphs(&model, &pool)
            .map_err(|e| leaf_error("decode graph capture", e))?;
        // GitHub #572: each width's graph node count, so two loads (two
        // attention routes) can be held to the same rounds from their logs.
        let graphs = step::program_stats(&model, &pool)
            .map_err(|e| leaf_error("program stats", e))?;
        // Reported unconditionally (GitHub #102's acceptance: "startup cost
        // of capturing the graphs is measured and reported, not assumed")
        // -- not only when a width failed, so the common all-widths-ready case
        // still surfaces the number rather than computing and discarding it.
        // GitHub #80: structured, not a raw `eprintln!` -- this still fires
        // exactly once per model load (never per-token/decode-round), same
        // frequency class as `ignis.process.started`.
        // GitHub #687: and each round shape's window, lanes and verify graph
        // nodes, the base shape first (its nodes are `verify_nodes`).
        let round_shapes: Vec<(u32, u32, [u32; 8])> =
            graphs.shapes().iter().map(|shape| (shape.window, shape.lanes, shape.verify_graph_nodes)).collect();
        // hotpath-lint-allow: model-load-time only (`load_model`, runs once per process start), not per-token/decode-round (GitHub #80/#102).
        tracing::info!(
            name: "ignis.runtime.decode_graph_capture",
            ready = capture.ready_count(),
            capture_micros = capture.capture_micros,
            decode_nodes = ?graphs.decode_graph_nodes,
            verify_nodes = ?graphs.verify_graph_nodes,
            round_shapes = ?round_shapes,
            "decode graph capture"
        );
        for (window, graph, widths) in round_shapes_without_graphs(&graphs) {
            // hotpath-lint-allow: same model-load-time call as above.
            tracing::warn!(
                name: "ignis.runtime.verify_graph_capture_incomplete",
                window,
                graph,
                widths = ?widths,
                error = %step::last_decode_graph_error(),
                "verify graph capture: these widths of the round shape run this graph's part of their verify rounds eagerly"
            );
        }
        // GitHub #714: and each mix of extended and base lanes it could not capture.
        let mixes = mixes_without_graphs(&graphs);
        if !mixes.is_empty() {
            // hotpath-lint-allow: same model-load-time call as above.
            tracing::warn!(
                name: "ignis.runtime.mixed_graph_capture_incomplete",
                mixes = ?mixes,
                error = %step::last_decode_graph_error(),
                "mixed graph capture: the grant stops short of these mixes, at the last mix the load holds"
            );
        }
        if !capture_complete(capture.ready_count(), self.config.slot_count) {
            // hotpath-lint-allow: same model-load-time call as above, one line down.
            tracing::warn!(
                name: "ignis.runtime.decode_graph_capture_incomplete",
                error = %step::last_decode_graph_error(),
                "decode graph capture: not all widths ready"
            );
        }
        if let Some(span) = span {
            span.finish(&[
                ("step", "pool_graphs".to_owned()),
                ("artifact", self.reader.file_name()),
                ("kv_pool_bytes", self.config.kv_pool_bytes.to_string()),
                ("retained_host_slots", self.config.retained_host_slots.to_string()),
            ]);
        }
        Ok(CudaModel { model, pool })
    }

    fn release_model(&self, _model: Self::Model) {
        // `CudaModel`'s fields release themselves on drop (`ignis_model_free`,
        // `ignis_seq_pool_free`).
    }

    /// GitHub #336: the pool's slots, the widest round the model serves.
    fn decode_lanes(&self) -> u32 {
        self.config.slot_count
    }

    fn stats(&self, model: &Self::Model) -> Result<RuntimeStats, i32> {
        let program = step::program_stats(&model.model, &model.pool)
            .map_err(|e| leaf_error("program stats", e))?;
        let pool_stats = model.pool.stats();
        Ok(RuntimeStats {
            vram_bytes: program.vram_bytes,
            // The leaf's paged KV page size is fixed at 64 tokens
            // (`kernel/vendor/src/core/paged_kv_cache.h`'s
            // `kPagedKVPageSize`) — the ABI does not report it per call.
            kv_page_tokens: 64,
            kv_page_bytes: pool_stats.kv_page_bytes,
            kv_page_count: pool_stats.kv_page_group_count,
            last_step_micros: program.last_step_micros,
            kernel_count: program.kernel_count,
            // P3-05 (GitHub #102, ADR 0019): 1 when the most recent decode
            // round replayed a captured graph, 0 for every prefill step and
            // for a decode round whose exact width has no ready graph.
            graph_launches: program.graph_launches,
            // GitHub #186: what the device says is free right now. Read
            // rather than derived — the module doc above records what a
            // `total - weights` guess cost the last time one was made — and
            // 0 when the query fails rather than a number nobody measured.
            free_vram_bytes: self.device.free_bytes().unwrap_or(0),
            // GitHub #210: read off the model's and the pool's own buffers,
            // for the load to check against its VRAM plan.
            reserved: loaded_reserved_bytes(&model.model, &model.pool),
            vision_item_max_tokens: model.model.vision_item_max_tokens(),
        })
    }

    fn allocate_sequence(
        &self,
        model: &Self::Model,
        context_tokens: u32,
    ) -> Result<Self::Sequence, i32> {
        let seq = model
            .pool
            .alloc(context_tokens)
            .map_err(|e| leaf_error("sequence alloc", e))?;
        // Safety: `model.pool` outlives every sequence drawn from it —
        // `RuntimeCompute::drop` (`ignis-runtime/src/lib.rs`) releases all
        // live sequences before its `Arc<Model<L>>` (and so this pool) can
        // drop.
        Ok(unsafe { seq.into_static() })
    }

    fn release_sequence(&self, _model: &Self::Model, _sequence: Self::Sequence) {
        // Drops here: `Seq::drop` calls `ignis_seq_release`.
    }

    fn allocate_sequence_shared(
        &self,
        model: &Self::Model,
        context_tokens: u32,
        prefix: &Self::Prefix,
    ) -> Result<Self::Sequence, i32> {
        let seq = model
            .pool
            .alloc_shared(context_tokens, prefix)
            .map_err(|e| leaf_error("shared sequence alloc", e))?;
        // Safety: as in `allocate_sequence` — `model.pool` outlives every
        // sequence drawn from it.
        Ok(unsafe { seq.into_static() })
    }

    fn publish_prefix(
        &self,
        _model: &Self::Model,
        sequence: &mut Self::Sequence,
        prefix_tokens: u32,
        retained_slot: u32,
    ) -> Result<Self::Prefix, i32> {
        // A prefix borrows the pool, not the sequence — so publishing from a
        // `Seq<'static>` yields a `SeqPrefix<'static>` with no detaching
        // needed, and the publisher stays usable for its own tail.
        sequence
            .publish_prefix(prefix_tokens, retained_slot)
            .map_err(|e| leaf_error("prefix publish", e.to_string()))
    }

    fn capture_checkpoint(
        &self,
        _model: &Self::Model,
        sequence: &mut Self::Sequence,
        opener_tokens: u32,
        retained_slot: u32,
    ) -> Result<Self::Checkpoint, i32> {
        // A checkpoint borrows the pool, not the sequence — capturing from a
        // `Seq<'static>` yields a `SeqCheckpoint<'static>` with no detaching
        // needed, exactly as `publish_prefix` above does, and the capturing
        // sequence stays usable for the rest of its prompt and its decode.
        sequence
            .capture_checkpoint(opener_tokens, retained_slot)
            .map_err(|e| leaf_error("checkpoint capture", e.to_string()))
    }

    fn checkpoint_lent_pages(&self, sequence: &Self::Sequence, checkpoint: &Self::Checkpoint) -> u32 {
        checkpoint.lent_by(sequence)
    }

    fn allocate_sequence_from_checkpoint(
        &self,
        model: &Self::Model,
        context_tokens: u32,
        checkpoint: &Self::Checkpoint,
    ) -> Result<(Self::Sequence, u64), i32> {
        let sequence = model
            .pool
            .alloc_from_checkpoint(context_tokens, checkpoint)
            .map_err(|e| leaf_error("checkpoint claim", e))?;
        // Measured by the leaf during the claim, not timed around the call:
        // what a claimant pays is the point at which it can be stepped.
        let micros = checkpoint.stats().last_claim_micros;
        // Safety: as above — the pool outlives the sequences drawn from it.
        Ok((unsafe { sequence.into_static() }, micros.round().max(0.0) as u64))
    }

    fn release_checkpoint(&self, _model: &Self::Model, _checkpoint: Self::Checkpoint) {
        // `SeqCheckpoint`'s own `Drop` gives back its retained slot and its
        // tail page and lets go of the prefix under it
        // (`ignis_seq_checkpoint_release`).
    }

    fn checkpoint_snapshot_bytes(
        &self,
        _model: &Self::Model,
        checkpoint: &Self::Checkpoint,
    ) -> Result<u64, i32> {
        checkpoint
            .snapshot_bytes()
            .map_err(|e| leaf_error("checkpoint snapshot size", e.to_string()))
    }

    fn checkpoint_snapshot_into(
        &self,
        _model: &Self::Model,
        checkpoint: &Self::Checkpoint,
        dst: &mut [u8],
    ) -> Result<(), i32> {
        checkpoint
            .snapshot_into(dst)
            .map_err(|e| leaf_error("checkpoint snapshot", e.to_string()))
    }

    fn prefix_snapshot_bytes(&self, _model: &Self::Model, prefix: &Self::Prefix) -> Result<u64, i32> {
        prefix
            .snapshot_bytes()
            .map_err(|e| leaf_error("prefix snapshot size", e.to_string()))
    }

    fn prefix_snapshot_into(
        &self,
        _model: &Self::Model,
        prefix: &Self::Prefix,
        dst: &mut [u8],
    ) -> Result<(), i32> {
        prefix
            .snapshot_into(dst)
            .map_err(|e| leaf_error("prefix snapshot", e.to_string()))
    }

    /// GitHub #189: the four facts that decide whether retained state may be
    /// written into a sequence of this load, read from the load itself.
    ///
    /// Two of them exist nowhere else: the artifact's content hash comes from
    /// the container this leaf opened, and the blob layout version comes from
    /// the leaf's own state-section table (ADR 0024 keeps that table
    /// internal, so a version restated in Rust would not move when the table
    /// did). Which of the load's *options* join them is
    /// [`CudaLeafConfig::blob_identity`]'s decision, so that it can be put
    /// under test without a card.
    fn blob_identity(&self) -> BlobIdentity {
        self.config.blob_identity(
            ArtifactHash::from_bytes(self.reader.content_hash()),
            snapshot_format_version(),
        )
    }

    fn release_prefix(&self, _model: &Self::Model, _prefix: Self::Prefix) {
        // Drops here: `SeqPrefix::drop` calls `ignis_seq_prefix_release`,
        // which is one holder fewer — not a free.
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
        mut redirect: Option<&mut DrawRedirect<'_>>,
        out_logits: Option<&mut [f32]>,
        attention: Option<&mut AttentionRead>,
    ) -> Result<SpanDrawn, i32> {
        let token_ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let permitted_ids: Vec<i32> = permitted.iter().map(|&t| t as i32).collect();
        let stop_ids = redirect_stop_ids(redirect.as_deref());
        // The span's draw: sampled, restricted to a constrained run's set
        // (GitHub #242) and redirected inside an open reasoning block
        // (GitHub #315) -- every one of them the production route's.
        let draw = step::LaneDraw {
            sampling: sampling_params(params),
            permitted: &permitted_ids,
            redirect: step_redirect(redirect.as_deref(), &stop_ids),
            permitted_temperature: params.permitted_temperature,
            // GitHub #1001: the "no value" its first step measures.
            measured: params.measured.map(|token| token as i32),
        };
        // GitHub #275 (ADR 0041): a text span with an attention readout — a
        // `locate`'s last chunk — arms it on the chunked route, as an
        // image's span does.
        let drawn = match attention {
            Some(attention) => {
                let (readout, read) = step_readout(attention);
                let (drawn, was_read) = step::prefill_program_attention(
                    &model.model,
                    &model.pool,
                    sequence,
                    &token_ids,
                    u64::from(start_position),
                    u64::from(drafter_floor),
                    next_prompt_token,
                    keeps_draw,
                    draw,
                    out_logits,
                    readout,
                )
                .map_err(|e| leaf_error("prefill", e))?;
                *read = was_read;
                drawn
            }
            None => step::prefill_program_draw(
                &model.model,
                &model.pool,
                sequence,
                &token_ids,
                u64::from(start_position),
                u64::from(drafter_floor),
                next_prompt_token,
                keeps_draw,
                keeps_scores,
                draw,
                out_logits,
            )
            .map_err(|e| leaf_error("prefill", e))?,
        };
        if let Some(redirect) = redirect.as_deref_mut() {
            redirect.redirected = drawn.redirected;
        }
        Ok(SpanDrawn { probability: drawn.probability, measured: drawn.measured })
    }

    /// The output head's width — 248,320 columns, which is what the kernel
    /// writes into a readout buffer (GitHub #237). ignis is specialized for
    /// this one topology (`GLOSSARY.md`), so the number comes from the same
    /// `ModelConfig` the load itself is built from rather than being asked
    /// of the leaf.
    fn vocab(&self, _model: &Self::Model) -> u32 {
        ModelConfig::qwen38_27b().vocab as u32
    }

    fn pending_token(&self, sequence: &Self::Sequence) -> Option<TokenId> {
        sequence.pending_token().map(|token| token as TokenId)
    }

    // GitHub #586 (spec #287): the leaf's repair, under the request's own
    // sampler.
    fn repair(
        &self,
        model: &Self::Model,
        sequence: &mut Self::Sequence,
        params: DecodeParams,
        permitted: &ignis_core::constrained::PermittedMask,
    ) -> Result<TokenId, i32> {
        step::repair_program(&model.model, &model.pool, sequence, sampling_params(params), permitted)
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

    // GitHub #590 (spec #287): a checked lane keeps speculation, and the
    // leaf's verify commit takes the host's cut of its run.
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
        PinnedBuffer::new(bytes).map_err(|e| match e {
            // GitHub #213: a fragmented arena is a refusal, not a failure.
            // The scheduler probed with `host_blob_fits` before asking, so
            // reaching this means blobs changed hands in between — the caller
            // turns the spill away, and there is no error to report.
            PinnedAllocError::NoRoom => ignis_core::seq::NO_HOST_ROOM,
            PinnedAllocError::Failed(message) => leaf_error("snapshot alloc", message),
        })
    }

    fn host_blob_fits(&self, bytes: u64) -> bool {
        ignis_core::seq::host_blob_fits(bytes)
    }

    fn snapshot_bytes(&self, _model: &Self::Model, sequence: &Self::Sequence) -> Result<u64, i32> {
        sequence
            .snapshot_bytes()
            .map_err(|e| leaf_error("snapshot size", e.to_string()))
    }

    fn snapshot_into(
        &self,
        _model: &Self::Model,
        sequence: &Self::Sequence,
        dst: &mut [u8],
    ) -> Result<(), i32> {
        sequence
            .snapshot_into(dst)
            .map_err(|e| leaf_error("snapshot", e.to_string()))
    }

    fn restore_sequence(
        &self,
        _model: &Self::Model,
        sequence: &mut Self::Sequence,
        src: &[u8],
    ) -> Result<(), i32> {
        sequence
            .restore(src)
            .map_err(|e| leaf_error("restore", e.to_string()))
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
        // SAFETY: the disk tier keeps `dst` alive and unread, and the
        // sequence unstepped, until a fence taken after this has passed.
        unsafe { sequence.snapshot_window(seq_window(window), dst) }
            .map_err(|e| leaf_error("snapshot window", e.to_string()))
    }

    fn restore_window(
        &self,
        _model: &Self::Model,
        sequence: &mut Self::Sequence,
        window: TransferWindow,
        src: &[u8],
    ) -> Result<(), i32> {
        // SAFETY: as `snapshot_window`, for `src` and the sequence.
        unsafe { sequence.restore_window(seq_window(window), src) }
            .map_err(|e| leaf_error("restore window", e.to_string()))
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

/// `item` encoded by `model`'s vision tower into its embedding pool (GitHub
/// #178): both CUDA leaves' media encode, the 27B's and Flash-Next's (GitHub
/// #557). A refusal is reported through the leaf's own `leaf_error`.
pub(crate) fn encode_into_pool(
    model: &CoreModel,
    item: &MediaItem,
    leaf_error: fn(&str, String) -> i32,
) -> Result<step::MediaEmbedding<'static>, i32> {
    let control = ignis_core::vision::vision_item_control(item.grid);
    let embedding = step::encode_media(model, item.grid, &item.patches, &control)
        // GitHub #243: a full pool is not a leaf error — it is the leaf
        // telling the caller to release an embedding and call again, and
        // `RuntimeCompute` does exactly that. Logging it as an error
        // would put a line in the log for every cache miss under
        // pressure.
        .map_err(|(rc, message)| {
            if rc == step::MEDIA_ENCODE_POOL_FULL {
                rc
            } else {
                leaf_error("media encode", message)
            }
        })?;
    // Safety: as for sequences -- `RuntimeCompute` releases every live
    // embedding before its `Arc<Model<L>>` (and so this model) can drop.
    // Dropping the embedding releases it (`ignis_media_embedding_release`),
    // which the leaves' `release_media`, the trait's default, does.
    Ok(unsafe { embedding.into_static() })
}

/// A KV-disk window as the seq ABI's.
pub(crate) fn seq_window(window: TransferWindow) -> Window {
    Window {
        offset: window.offset,
        bytes: window.bytes,
        blob_bytes: window.blob_bytes,
    }
}

/// A lane's reasoning close as the step ABI's id: -1 for none (GitHub #315).
pub(crate) fn close_id(close: Option<TokenId>) -> i32 {
    close.map_or(-1, |id| id as i32)
}

/// A prefill's redirect's stop ids as the step ABI's, or none without one.
pub(crate) fn redirect_stop_ids(redirect: Option<&DrawRedirect<'_>>) -> Vec<i32> {
    redirect.map_or_else(Vec::new, |redirect| redirect.stop_ids.iter().map(|&id| id as i32).collect())
}

/// A prefill's redirect as the step ABI's, over `stop_ids` (its own, from
/// [`redirect_stop_ids`]).
pub(crate) fn step_redirect<'a>(redirect: Option<&DrawRedirect<'_>>, stop_ids: &'a [i32]) -> step::Redirect<'a> {
    match redirect {
        Some(redirect) => step::Redirect {
            stop_ids,
            close_id: redirect.close_id as i32,
        },
        None => step::Redirect::NONE,
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    // Pure arithmetic, no device — compiled (and run) whenever the `cuda`
    // feature is built, without needing the GPU profile (ADR 0006).

    /// A stand-in artifact hash and blob layout version — held fixed so the
    /// only thing varying below is the operator's load options.
    fn artifact() -> ArtifactHash {
        ArtifactHash::from_bytes([7; 32])
    }
    const LAYOUT: u32 = 2;

    #[test]
    fn the_capture_is_complete_at_the_loads_lanes_not_at_eight() {
        // GitHub #339: `rtx-16gb` loads 2 lanes and captures widths 1..=2;
        // 2 ready of 2 warned "not all widths ready" against a literal 8.
        assert!(capture_complete(2, 2));
        assert!(capture_complete(8, 8));
        assert!(capture_complete(1, 1));
        assert!(!capture_complete(1, 2));
        assert!(!capture_complete(7, 8));
        assert!(!capture_complete(0, 1));
    }

    /// GitHub #687: a capture that left a round shape without a verify graph
    /// at a width it serves is named, shape by shape and width by width, and
    /// one that reached every width of every shape names nothing: an extended
    /// shape of 4 lanes is complete at widths 1..=4, a base shape of 2 lanes
    /// at 1..=2. The same for the drafter's append after a round, on a load
    /// that captures it (some shape holds an append graph): a load with none,
    /// as under `IGNIS_DEFER_VERIFY=0` or with no drafter, names no append.
    #[test]
    fn the_capture_names_each_round_shapes_widths_without_a_graph() {
        let appending = |window, lanes, ready, append| step::RoundShapeStats {
            window,
            lanes,
            verify_graph_ready_mask: ready,
            drafter_append_graph_ready_mask: append,
            ..step::RoundShapeStats::default()
        };
        let shape = |window, lanes, ready| appending(window, lanes, ready, 0);
        let stats = |shapes: &[step::RoundShapeStats]| {
            let mut stats = step::ProgramStats { round_shape_count: shapes.len() as u32, ..step::ProgramStats::default() };
            stats.round_shapes[..shapes.len()].copy_from_slice(shapes);
            stats
        };
        assert!(round_shapes_without_graphs(&stats(&[])).is_empty(), "a load with no window");
        assert!(round_shapes_without_graphs(&stats(&[shape(7, 8, 0xff), shape(15, 4, 0x0f)])).is_empty());
        assert!(round_shapes_without_graphs(&stats(&[shape(7, 2, 0x03), shape(15, 2, 0x03)])).is_empty());
        assert_eq!(
            round_shapes_without_graphs(&stats(&[shape(7, 8, 0xff), shape(15, 4, 0b1011)])),
            vec![(15, "verify", vec![3])],
            "the extended shape's width 3"
        );
        assert_eq!(
            round_shapes_without_graphs(&stats(&[shape(7, 8, 0x7f), shape(12, 4, 0)])),
            vec![(7, "verify", vec![8]), (12, "verify", vec![1, 2, 3, 4])],
            "the base shape's width 8, and every width of the extended shape"
        );
        assert!(
            round_shapes_without_graphs(&stats(&[appending(7, 8, 0xff, 0xff), appending(15, 4, 0x0f, 0x0f)])).is_empty(),
            "every append graph captured"
        );
        assert_eq!(
            round_shapes_without_graphs(&stats(&[appending(7, 8, 0xff, 0xff), appending(15, 4, 0x0f, 0b0111)])),
            vec![(15, "drafter_append", vec![4])],
            "the extended shape's append at width 4"
        );
        assert_eq!(
            round_shapes_without_graphs(&stats(&[appending(7, 2, 0x03, 0x03), appending(15, 2, 0x01, 0)])),
            vec![(15, "verify", vec![2]), (15, "drafter_append", vec![1, 2])],
            "the extended shape's verify graph at width 2 and its every append"
        );
    }

    /// GitHub #714 (spec #711): a capture that asked for the mixed graphs and
    /// could not make some is named mix by mix, as `w+n`, in the leaf's
    /// order; one that made every mix it tried, or asked for none, names
    /// nothing.
    #[test]
    fn the_capture_names_each_mix_it_could_not_capture() {
        let stats = |asked, failed| step::ProgramStats {
            mixed_graphs_asked: asked,
            mixed_graph_failed_mask: failed,
            ..step::ProgramStats::default()
        };
        assert!(mixes_without_graphs(&stats(false, 0)).is_empty(), "no mixed graph asked");
        assert!(mixes_without_graphs(&stats(true, 0)).is_empty(), "every mix captured");
        assert_eq!(mixes_without_graphs(&stats(true, 1 << 6)), ["2+1"], "the seventh mix, two extended lanes beside one");
        assert_eq!(mixes_without_graphs(&stats(true, 1 | (1 << 11))), ["1+1", "3+2"]);
    }

    #[test]
    fn the_load_options_that_do_not_change_state_do_not_change_the_identity() {
        // GitHub #189, ADR 0029, on the struct production actually assembles
        // the identity from (`cuda_scheduler` builds one of these out of the
        // operator's `EngineShape`, and `CudaLeaf::blob_identity` reads it).
        // Every field varied here moves how much work fits or how fast it
        // goes; none of them changes what a sequence's bytes mean, so a blob
        // taken under one must still be usable under the other.
        let lean = CudaLeafConfig::default();
        let generous = CudaLeafConfig {
            max_context_tokens: lean.max_context_tokens / 2,
            kv_pool_bytes: lean.kv_pool_bytes * 2,
            // GitHub #336: the load's lanes, as a 16 GB card's two.
            slot_count: lean.slot_count / 4,
            prefill_chunk_tokens: 512,
            vision: Some(ignis_core::Vision::default()),
            ..lean
        };
        assert_ne!(
            (generous.max_context_tokens, generous.slot_count),
            (lean.max_context_tokens, lean.slot_count),
            "the two configs really do differ"
        );
        assert_eq!(
            lean.blob_identity(artifact(), LAYOUT),
            generous.blob_identity(artifact(), LAYOUT),
            "context, budget, concurrency, chunk width and vision stay out of it"
        );
    }

    #[test]
    fn the_load_options_that_change_state_do_change_the_identity() {
        let shape = CudaLeafConfig::default();
        let baseline = shape.blob_identity(artifact(), LAYOUT);

        let other_format = CudaLeafConfig {
            kv_format: match shape.kv_format {
                KvFormat::Bf16 => KvFormat::HqE8_2b,
                KvFormat::HqE8_2b => KvFormat::Bf16,
            },
            ..shape
        };
        assert_eq!(
            baseline
                .accepts(&other_format.blob_identity(artifact(), LAYOUT))
                .expect_err("another KV format")
                .field,
            ignis_core::IdentityField::KvFormat
        );

        let drafter = CudaLeafConfig {
            speculation: Some(
                ignis_core::Speculation::new(ignis_core::SpeculativeBackend::Dflash2, 4).unwrap(),
            ),
            ..shape
        };
        assert_eq!(
            baseline
                .accepts(&drafter.blob_identity(artifact(), LAYOUT))
                .expect_err("a drafter this load has not bound")
                .field,
            ignis_core::IdentityField::Drafter
        );
        // And the window at equal presence: a wider draft window is a
        // different per-slot section, not a different speed.
        let wider = CudaLeafConfig {
            speculation: Some(
                ignis_core::Speculation::new(ignis_core::SpeculativeBackend::Dflash2, 6).unwrap(),
            ),
            ..shape
        };
        assert_eq!(
            drafter
                .blob_identity(artifact(), LAYOUT)
                .accepts(&wider.blob_identity(artifact(), LAYOUT))
                .expect_err("another draft window")
                .field,
            ignis_core::IdentityField::Drafter
        );

        // GitHub #195 landed `--vision-enabled` and `--spec-backend dflash2` as independently
        // resolvable load options, so both can be present at once — and the
        // drafter half of the identity has to stay the drafter's, not a mode.
        let both = CudaLeafConfig {
            vision: Some(ignis_core::Vision::default()),
            ..drafter
        };
        assert_eq!(
            drafter.blob_identity(artifact(), LAYOUT),
            both.blob_identity(artifact(), LAYOUT),
            "vision rides beside the drafter without disturbing it"
        );

        // The artifact and the leaf's blob layout are the load's too.
        let elsewhere = ArtifactHash::from_bytes([9; 32]);
        assert_eq!(
            baseline
                .accepts(&shape.blob_identity(elsewhere, LAYOUT))
                .expect_err("another artifact")
                .field,
            ignis_core::IdentityField::Artifact
        );
        assert_eq!(
            baseline
                .accepts(&shape.blob_identity(artifact(), LAYOUT + 1))
                .expect_err("another blob layout")
                .field,
            ignis_core::IdentityField::LayoutVersion
        );
    }

    #[test]
    fn the_pool_plan_reports_whole_pages_of_the_configured_format() {
        let config = CudaLeafConfig::default();
        let plan = config.kv_pool_plan().expect("the auto default always fits");
        // hq-e8-2b since GitHub #123: the serving default ADR 0022 named.
        assert_eq!(plan.format, KvFormat::HqE8_2b);
        assert_eq!(
            u64::from(plan.page_count) * u64::from(ignis_core::KV_PAGE_TOKENS),
            plan.token_capacity
        );
        assert!(plan.pool_bytes <= config.kv_pool_bytes);
    }

    #[test]
    fn the_default_leaf_config_pool_can_hold_the_default_context() {
        // `cuda_scheduler` always overrides these fields from the operator's
        // `EngineShape` in production; this default is what a GPU test gets
        // when it builds a leaf directly, and it must not promise a context
        // the pool it also defaults to cannot serve.
        let config = CudaLeafConfig::default();
        let plan = config.kv_pool_plan().expect("the auto default always fits");
        assert!(plan.token_capacity >= u64::from(config.max_context_tokens));
        assert_eq!(config.max_context_tokens, crate::DEFAULT_MAX_CONTEXT);
        assert_eq!(config.prefill_chunk_tokens, crate::DEFAULT_PREFILL_CHUNK);
    }

    #[test]
    fn vision_leaves_the_derived_kv_capacity_as_it_is_today() {
        // GitHub #177: the vision reservation is taken beside the operator's
        // KV byte budget, not out of it -- the pool a load plans is the same
        // with or without vision, for every format.
        for format in [KvFormat::Bf16, KvFormat::HqE8_2b] {
            let plain = CudaLeafConfig {
                kv_format: format,
                ..CudaLeafConfig::default()
            };
            let with_vision = CudaLeafConfig {
                vision: Some(ignis_core::Vision::default()),
                ..plain
            };
            assert_eq!(
                with_vision.kv_pool_plan().expect("plan"),
                plain.kv_pool_plan().expect("plan"),
                "{format:?}"
            );
        }
    }

    /// GitHub #619: the pool a 27B load's KV budget buys is planned from the
    /// load's drafter, and no drafter the 27B accepts moves it: the same 16
    /// layers, pages and tokens under DFlash2, the verify substrate alone and
    /// no speculation, for every format.
    #[test]
    fn the_27bs_drafters_leave_the_kv_pool_as_it_is() {
        for format in [KvFormat::Bf16, KvFormat::HqE8_2b] {
            let plain = CudaLeafConfig {
                kv_format: format,
                ..CudaLeafConfig::default()
            };
            assert_eq!(plain.kv_geometry(), KvGeometry::qwen38_27b());
            for backend in [ignis_core::SpeculativeBackend::Dflash2, ignis_core::SpeculativeBackend::VerifyOnly] {
                let speculative = CudaLeafConfig {
                    speculation: Some(ignis_core::Speculation::new(backend, 7).expect("in range")),
                    ..plain
                };
                assert_eq!(speculative.kv_geometry(), KvGeometry::qwen38_27b(), "{backend:?}");
                assert_eq!(speculative.kv_pool_plan().expect("plan"), plain.kv_pool_plan().expect("plan"), "{backend:?}");
            }
        }
    }

    #[test]
    fn a_byte_budget_too_small_for_the_context_fails_the_load_naming_the_numbers() {
        // GitHub #122: the refusal happens in `load_model`, before the
        // weights go up — and the message has to name the budget, the
        // format and the capacity it bought. Both formats are asked, because
        // "the format" is whichever one is in force and the message is only
        // useful if it names that one.
        for format in [KvFormat::Bf16, KvFormat::HqE8_2b] {
            let config = CudaLeafConfig {
                kv_format: format,
                kv_pool_bytes: 1024 * 1024,
                ..CudaLeafConfig::default()
            };
            let err = config.kv_pool_plan().expect_err("1 MiB holds no full context");
            let message = err.to_string();
            assert!(message.contains("1048576"), "{message}");
            assert!(message.contains(format.as_str()), "{message}");
            assert!(
                message.contains(&crate::DEFAULT_MAX_CONTEXT.to_string()),
                "{message}"
            );
        }
    }

    #[test]
    fn the_same_budget_buys_more_tokens_under_hq_than_under_bf16() {
        // The load option is a real option: nothing but the format changes
        // between these two plans. Both are named, so neither arm depends on
        // which one `Default` currently is.
        let bf16 = CudaLeafConfig {
            kv_format: KvFormat::Bf16,
            ..CudaLeafConfig::default()
        };
        let hq = CudaLeafConfig {
            kv_format: KvFormat::HqE8_2b,
            ..CudaLeafConfig::default()
        };
        assert_eq!(bf16.kv_pool_bytes, hq.kv_pool_bytes);
        let bf16_capacity = bf16.kv_pool_plan().expect("bf16 plan").token_capacity;
        let hq_capacity = hq.kv_pool_plan().expect("hq plan").token_capacity;
        assert!(hq_capacity > 7 * bf16_capacity, "{hq_capacity} vs {bf16_capacity}");
    }

    #[test]
    fn leaf_error_emits_a_structured_event_and_returns_the_generic_code() {
        use std::sync::Arc;
        use tracing_subscriber::layer::SubscriberExt;

        let sink = Arc::new(ignis_logging::MemorySink::new());
        let subscriber = tracing_subscriber::registry().with(ignis_logging::JsonLayer::new(sink.clone()));
        let code = tracing::subscriber::with_default(subscriber, || {
            leaf_error("prefill", "device out of memory".to_owned())
        });

        assert_eq!(code, -1, "the generic leaf error code, regardless of context");
        let lines = sink.lines();
        assert_eq!(lines.len(), 1);
        let record: serde_json::Value = serde_json::from_str(&lines[0]).expect("valid json");
        assert_eq!(record["event_name"], "ignis.runtime.leaf_error");
        assert_eq!(record["severity_text"], "ERROR");
        assert_eq!(record["attributes"]["context"], "prefill");
        assert_eq!(record["attributes"]["error"], "device out of memory");
    }

    #[test]
    fn decode_params_map_every_sampling_field_without_changing_seed_bits() {
        let mapped = sampling_params(DecodeParams {
            max_tokens: Some(17),
            temperature: 1.25,
            top_p: 0.75,
            top_k: 13,
            presence_penalty: -0.5,
            frequency_penalty: 0.625,
            seed: u64::MAX,
            // Not a sampling field the leaf sees: `ignore_eos` is the
            // scheduler's own stop-condition switch, so `sampling_params`
            // below must not carry it into `step::SamplingParams`.
            ignore_eos: false,
            thinking_budget: None,
            starts_in_reasoning: false,
            question_reasoning: false,
            permitted_temperature: 1.0,
            measured: None,
        });

        assert_eq!(
            mapped,
            step::SamplingParams {
                temperature: 1.25,
                top_p: 0.75,
                top_k: 13,
                presence_penalty: -0.5,
                frequency_penalty: 0.625,
                seed: u64::MAX,
            }
        );
    }
}
