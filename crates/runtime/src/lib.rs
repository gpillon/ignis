//! Safe ownership of the step ABI and its [`ignis_core::Compute`] adapter.
//!
//! The runtime owns a loaded model, one opaque sequence per scheduler
//! request, integer error-code mapping, and the sequence-release lifecycle.
//! The C ABI adapter lands with P1-23; the small [`StepLeaf`] seam lets this
//! ownership logic be tested today against a CPU stub.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use ignis_core::vision::{MEDIA_ENCODE_POOL_FULL, MediaItem, Multimodal};
use ignis_core::{
    BlobIdentity, Compute, ComputeError, DecodeJob, DecodeOutcome, DecodeParams, FinishReason,
    N_DECODE_LANES, PrefillJob, PrefillOutcome, Readout, RepairJob, RequestId, RetainedAt, SpecCounters, PendingToken,
    TokenId,
};

mod disk_transfer;
pub mod kv_disk;
mod kv_ram_transfer;

pub use disk_transfer::StagingWindow;

#[cfg(feature = "cuda")]
mod cuda_leaf;
#[cfg(feature = "cuda")]
pub use cuda_leaf::{loaded_reserved_bytes, CudaLeaf, CudaLeafConfig, CudaModel, PlannedReservations};
#[cfg(feature = "cuda")]
mod flash_next_leaf;
#[cfg(feature = "cuda")]
pub use flash_next_leaf::{FlashNextCheckpoint, FlashNextLeaf, FlashNextModel, FlashNextPrefix, FlashNextSequence};

/// Tokens held by one physical KV page, in either format
/// (`kPagedKVPageSize`). Re-exported from `ignis-core` so the server's
/// scheduler accounting and the leaf name the same constant.
pub use ignis_core::KV_PAGE_TOKENS;

/// The default prefill chunk width, in tokens (spec
/// of GitHub #63): the reference's own
/// default, left alone — the chunk width is a knob this phase exposes,
/// not a number it tunes. Unconditional on the `cuda` feature: it is a
/// plain number, and both `ignis_server::config` (always compiled) and
/// [`CudaLeafConfig::default`] (`cuda` only) fall back to it, so it has to
/// live somewhere both can reach without one depending on the other.
pub const DEFAULT_PREFILL_CHUNK: u32 = 1024;

/// The prefill chunk width's alignment rule, in tokens: the reference's
/// own alignment, and a multiple of the 64-token chunk the vendored GDN
/// chunked kernels work in.
pub const PREFILL_CHUNK_ALIGNMENT: u32 = 128;

/// The default maximum per-sequence context, in tokens: a 32,768-token
/// prompt plus an 8,192-token generation budget. G2's largest cell is a
/// 32K prompt, so the default must admit one without editing code (spec
/// `02-real-prefill.md`, user story 22).
pub const DEFAULT_MAX_CONTEXT: u32 = 32_768 + 8_192;

/// Retained slots in VRAM by default (`--reuse-retained-device`, GitHub #281):
/// none -- the images live on the host unless a card has VRAM to spare.
/// Here, beside the other load defaults, so `ignis_server::config` and
/// [`CudaLeafConfig::default`] read one number.
pub const DEFAULT_RETAINED_DEVICE_SLOTS: u32 = 0;

/// Retained slots in the pinned host block by default (`--reuse-retained-host`,
/// GitHub #281): two per decode lane -- a chain link and a checkpoint for
/// each conversation a lane serves -- here at the 27B's default eight lanes,
/// none named. A load of fewer lanes keeps two per lane of its own (GitHub
/// #336, [`ignis_core::compute::ModelFamily::default_retained_host_slots`]).
pub const DEFAULT_RETAINED_HOST_SLOTS: u32 =
    ignis_core::compute::ModelFamily::Qwen38_27b.default_retained_host_slots(0);

/// The paged-KV pool's auto byte budget for a configured `max_context`
/// under `format` (P4-04, GitHub #122): [`ignis_core::DEFAULT_KV_POOL_BYTES`]
/// (4 GiB), raised if one configured context would not fit inside it.
///
/// Deliberately not `slot_count * max_context`: reserving a full
/// 40,960-token context for each of the eight decode lanes is ~20 GiB of
/// BF16 paged KV at this model's geometry, which does not fit next to
/// ~19 GB of weights. The pool is sized so one sequence can take the whole
/// 32K cell and the other lanes still have a working budget; a request the
/// free pool cannot cover is a scheduler admission decision, not a load
/// failure.
///
/// The budget is in bytes, and what it *buys* is derived from the format:
/// 4 GiB is 65,536 resident BF16 tokens and 465,984 hq-e8-2b ones. That is
/// why this replaced the former `kv_pool_tokens_for` — a token target is
/// exactly the thing that cannot be format-independent.
pub fn auto_kv_pool_bytes(format: ignis_core::KvFormat, max_context: u32) -> u64 {
    ignis_core::auto_kv_pool_bytes(format, ignis_core::KvGeometry::qwen38_27b(), max_context)
}

/// The CUDA context's device bytes (GitHub #210): the dedicated usage of a
/// process that has only run `ignis_device_create`, read from the WDDM
/// counter `\GPU Process Memory(pid_*)\Dedicated Usage` (Task Manager's
/// figure) on the RTX 5090, 2026-09-17.
///
/// The plan's `cuda_context` line where the context could not be measured
/// (GitHub #604, [`ContextCharge`]): every plan charged this figure before,
/// on every card and OS.
pub const CUDA_CONTEXT_BYTES: u64 = 452_595_712;

/// The VRAM plan's `cuda_context` line (GitHub #210, #604). The budget starts
/// from the free memory NVML reports before the context exists
/// (`CudaDevice::nvml_memory`), so the context is one more thing the process
/// holds inside it: what NVML's free memory fell by when the process made it
/// (`CudaDevice::context_reading`), on this card and this OS, or
/// [`CUDA_CONTEXT_BYTES`] where that reading failed or did not fall. A later
/// load in the same process reads NVML with the context held and adds
/// [`held_before_load`] back (GitHub #324).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextCharge {
    pub bytes: u64,
    pub source: ContextSource,
}

/// Where a plan's `cuda_context` line came from (GitHub #604).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContextSource {
    /// What NVML's free memory fell by when the process made the context.
    Measured,
    /// That reading failed or did not fall: [`CUDA_CONTEXT_BYTES`].
    Fallback,
}

impl ContextSource {
    /// What the plan events' `cuda_context_source` says.
    pub fn as_str(self) -> &'static str {
        match self {
            ContextSource::Measured => "measured",
            ContextSource::Fallback => "fallback",
        }
    }
}

impl ContextCharge {
    /// What a plan charges for a context NVML read as `reading`.
    pub fn of(reading: ignis_artifact::ContextReading) -> ContextCharge {
        match reading {
            ignis_artifact::ContextReading::Measured(bytes) => ContextCharge { bytes, source: ContextSource::Measured },
            ignis_artifact::ContextReading::Unreadable | ignis_artifact::ContextReading::NotLower { .. } => {
                ContextCharge { bytes: CUDA_CONTEXT_BYTES, source: ContextSource::Fallback }
            }
        }
    }
}

/// What a 27B load leaves on the device beside the CUDA context once it is
/// torn down (GitHub #324, #680): the plan charges it on a process's first 27B
/// load inside [`LOAD_RESIDUAL_BYTES`], and a later load adds it back. Read
/// from the same WDDM counter as [`CUDA_CONTEXT_BYTES`], on the RTX 5090 (driver
/// 610.88) on 2026-10-15, at the Makefile's 27B shape, when every decode and
/// verify graph still copied device to device: an idle-unloaded server that
/// had loaded the 27B held 536,489,984 B (the same to the byte at every
/// unload, an image model's in between included), one that had only loaded the
/// image model 452,595,712 B, the context alone: 83,894,272 B of state. Three
/// parts, the first told apart by a run under `CUDA_MODULE_LOADING=EAGER`,
/// which loads every module with the context (the image-only server then holds
/// 72 MiB more), the second by the measurement switch of #677 and #680:
/// - 6 MiB + 8 KiB is module code: CUDA loads the 27B's kernels lazily, on
///   their first launch, and keeps them. Under eager loading this part is gone.
/// - 24 MiB goes with the copy nodes of the decode and verify graphs: driver
///   state those device-to-device copies set up for the context, kept after
///   the teardown. On 2026-11-18, at `vram_reload_gpu`'s shape against a
///   context measured at 452,161,536 B, the process held 536,485,888 B after
///   the teardown under `IGNIS_DECODE_GRAPH_COPIES=1`, and with the copy-free
///   graphs of compute capability 12.x 511,320,064 B, exactly 24 MiB less
///   (513,417,216 B on another run).
/// - 50 MiB survives eager loading and is not identified: state the driver
///   sets up for this context on the 27B's first load and keeps for the
///   context's life. It is not the stack reservation (the stack limit stays at
///   its 1 KiB default, and a probe kernel with a 512 B frame grows nothing),
///   the stream-ordered or graph memory pools (both reserve 0 after the
///   teardown, and trimming them frees nothing), freed small allocations or
///   pinned host mappings (the driver hands both back).
///
/// The constant is the copy-free graphs' state: the 2026-10-15 figure less the
/// 24 MiB, derived, since the Makefile's shape was not read again; at
/// `vram_reload_gpu`'s shape it adds back 430,080 B less than the process held
/// at the lower reading. It is charged again on every card: where the graphs
/// still copy (every card but compute capability 12.x, the RTX 30 and 40
/// among them, and the measurement switch) the process holds 24 MiB more than
/// it, and a reload adds back and plans on that much less than the card has,
/// never more. The figure moves with the kernels a load runs:
/// `vram_reload_gpu`'s shape left 2 MiB less of it than the Makefile's on
/// 2026-10-15 and, with the copying graphs, as much to 4 KiB from #339 on;
/// the build before #324's vision patch 4 KiB less. It is eight lanes'
/// state, which a 27B plan charges again at any lanes: a load of fewer lanes
/// (GitHub #336) captures fewer graphs and leaves less,
/// [`QWEN27B_PROCESS_STATE_BYTES_BY_LANES`] (GitHub #700).
pub const QWEN27B_PROCESS_STATE_BYTES: u64 = 58_728_448;

/// What a 27B load at 1 to 8 decode lanes (`ignis_core::N_DECODE_LANES`)
/// leaves of [`QWEN27B_PROCESS_STATE_BYTES`] once torn down, by its lanes
/// (GitHub #700): a load of fewer lanes captures fewer decode and verify
/// graphs, and a reload where the driver reports no figure for the process
/// adds back its lanes' entry, never eight lanes' state. Each entry is no more
/// than a process was measured holding past its context after a teardown at
/// those lanes, the lowest across the artifacts the profiles load, on the RTX
/// 5090 under Windows (driver 610.88) by the WDDM counter
/// [`CUDA_CONTEXT_BYTES`] was read from, `vram_reload_lanes_gpu`'s cases;
/// in the runs whose context read 452,161,536 B, at `vram_reload_gpu`'s shape
/// (7 drafts) on the NVFP4 artifact the process held 460,988,416 B at one lane
/// (2026-11-20, GitHub #687, and 2026-12-03 alike), 467,279,872 at two and
/// 473,571,328 at three (#687, the three lanes' not read again) and
/// 479,862,784 at four (both days; #687's context read 452,030,464 B there),
/// and the 16 GB 27B under `rtx-16gb`, two lanes, 477,765,632 B (2026-12-03),
/// 10 MiB over the NVFP4 artifact's. Before #700 every reload added back eight
/// lanes': up to 49.9 MB more than the process held. The readings are not on
/// one line (6 MiB a lane from one to four, 32 MiB from four to eight), so it
/// is a table. Eight lanes is [`QWEN27B_PROCESS_STATE_BYTES`]. Five, six and
/// seven lanes were not measured and take four lanes' figure: a reload there
/// adds back less than the process holds and plans a few pages fewer than its
/// cold start, the safe side. It is a DFlash2 load's; a load without a
/// drafter, which was not measured, takes it too, and the MTP head's is
/// [`QWEN27B_MTP_PROCESS_STATE_BYTES`].
pub const QWEN27B_PROCESS_STATE_BYTES_BY_LANES: [u64; 8] = [
    8_826_880, 15_118_336, 21_409_792, 27_701_248, 27_701_248, 27_701_248, 27_701_248, QWEN27B_PROCESS_STATE_BYTES,
];

/// What a 27B load whose drafter is its MTP head (GitHub #620) leaves of
/// [`QWEN27B_PROCESS_STATE_BYTES`] once torn down, at any lanes (GitHub
/// #700), read as [`QWEN27B_PROCESS_STATE_BYTES_BY_LANES`] was on 2026-12-03 at one
/// lane, `rtx-12gb`'s: the process held 460,988,416 B on the NVFP4 artifact,
/// one lane of DFlash2's, and 467,279,872 B on the 12 GB 27B under
/// `rtx-12gb`. A load at more lanes was not measured and takes the one lane's
/// figure, adding back less than it holds, the safe side.
pub const QWEN27B_MTP_PROCESS_STATE_BYTES: u64 = 8_826_880;

/// What a 27B load with an extended round shape (GitHub #687: DFlash2 past
/// seven drafts) leaves on the device once torn down beyond what a 7-draft
/// load at its lanes leaves ([`QWEN27B_PROCESS_STATE_BYTES_BY_LANES`]), by the
/// extended shape's lanes, 1 to 4
/// (`ignis_core::EXTENDED_SHAPE_MAX_LANES`): driver state the context keeps
/// after the extended shape's verify and append graphs are gone, as it keeps
/// the base shape's. Read from the same WDDM counter on the RTX 5090 (driver
/// 610.88) on 2026-11-20 at `vram_reload_gpu`'s shape, as what one process
/// held after a 15-draft load's teardown less what it held after a 7-draft
/// load's at the same lanes: 2,101,248 B at one lane and 8,392,704 at two
/// (each twice), 16,781,312 at three, 20,975,616 at four, and at eight lanes,
/// whose extended shape has four, 18,878,464 at windows of 8 and 15 alike and
/// under `IGNIS_DECODE_GRAPH_COPIES=1` too (536,485,888 B, then 555,364,352).
/// Four lanes take the lower reading. A process whose first load was at 15
/// drafts held 534,388,736 B after its teardown (twice), 20,971,520 B over a
/// cold 7-draft load's 513,417,216 and 2 MiB over a 15-draft load after a
/// 7-draft one (532,295,680 B every time): its reload adds back 4,620,288 B
/// less than it holds, 2 MiB more than a 7-draft reload leaves, the safe
/// side. It is kept for the
/// context's life: a 7-draft load after a 15-draft one leaves the process
/// holding what the 15-draft load left. The widest, 77,606,912 B with
/// [`QWEN27B_PROCESS_STATE_BYTES`], is still under the 83,894,272 B of the
/// 27B's state that [`LOAD_RESIDUAL_BYTES`] was measured with, so a reload's
/// plan charges it again.
pub const QWEN27B_EXTENDED_SHAPE_STATE_BYTES: [u64; 4] = [2_101_248, 8_392_704, 16_781_312, 18_878_464];

/// A 27B load, as what it leaves on the device once torn down depends on it
/// (GitHub #687, #700, #714).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen27bLoad {
    /// Its decode lanes, 1 to 8.
    pub lanes: u32,
    /// Its speculation: its drafter and, past seven DFlash2 drafts, its
    /// extended round shape. `None` on a load without a drafter.
    pub speculation: Option<ignis_core::Speculation>,
    /// Its plan's `mixed_graphs` line, 0 on a load that captures none.
    pub mixed_graphs: u64,
}

/// The 27B's per-process state (GitHub #324, #700): what the process holds
/// beside its CUDA context once its 27B loads are torn down, and what a 27B
/// plan charges again for it. Both 0 until a 27B load has run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Qwen27bState {
    /// What the process holds, by the lanes and drafter of its loads: what a
    /// reload adds back where the driver reports no figure for the process.
    pub held_bytes: u64,
    /// What a 27B plan charges again for it, eight lanes' state at any lanes:
    /// the most a reload adds back.
    pub charged_bytes: u64,
}

/// What a 27B `load` leaves on the device beside the CUDA context once torn
/// down, and what a 27B plan charges again for it: its lanes' state
/// ([`QWEN27B_PROCESS_STATE_BYTES_BY_LANES`], the MTP head's
/// [`QWEN27B_MTP_PROCESS_STATE_BYTES`]) against eight lanes'
/// ([`QWEN27B_PROCESS_STATE_BYTES`]), both with its extended round shape's
/// [`QWEN27B_EXTENDED_SHAPE_STATE_BYTES`]. What it leaves is never more than
/// what the plan charges again.
///
/// GitHub #714 (spec #711): and its mixed rounds' graphs, the plan's
/// `mixed_graphs` line: the
/// driver keeps their pages for the context's life once they are gone, as it
/// keeps the round shapes' state. Read from the same WDDM counter on the RTX
/// 5090 (driver 610.88) on 2026-11-23 at `vram_reload_gpu`'s shape, the
/// twelve mixes of eight lanes: the teardown of a 15-draft load that captured
/// them with the mixed graph build left 69,210,112 B over the same load
/// without them, where the NVFP4 body's line is 69,206,016 B: a reload adds
/// back 4,096 B less than the graphs left, the safe side. Its plan charges
/// the line again, so the add-back stays within what the plan charges again.
pub fn qwen27b_state_after(load: Qwen27bLoad) -> Qwen27bState {
    let lanes = load.lanes.clamp(1, QWEN27B_PROCESS_STATE_BYTES_BY_LANES.len() as u32);
    let extended_bytes = load.speculation.and_then(|s| s.round_shapes(lanes).1).map_or(0, |shape| {
        let lanes = shape.lanes.clamp(1, QWEN27B_EXTENDED_SHAPE_STATE_BYTES.len() as u32);
        QWEN27B_EXTENDED_SHAPE_STATE_BYTES[lanes as usize - 1]
    });
    let lanes_state = match load.speculation.map(|s| s.backend()) {
        Some(ignis_core::SpeculativeBackend::Mtp) => QWEN27B_MTP_PROCESS_STATE_BYTES,
        Some(ignis_core::SpeculativeBackend::Dflash2 | ignis_core::SpeculativeBackend::VerifyOnly) | None => {
            QWEN27B_PROCESS_STATE_BYTES_BY_LANES[lanes as usize - 1]
        }
    };
    let charged_bytes = QWEN27B_PROCESS_STATE_BYTES + extended_bytes + load.mixed_graphs;
    Qwen27bState { held_bytes: (lanes_state + extended_bytes + load.mixed_graphs).min(charged_bytes), charged_bytes }
}

/// The 27B's per-process state one process holds: 0 until a 27B load has
/// run, then, figure by figure, the most any of its 27B loads left, since
/// the driver keeps the state for the context's life (GitHub #687): a load
/// of two lanes after one of eight leaves the process holding the eight
/// lanes' state.
struct Qwen27bRecord {
    held_bytes: std::sync::atomic::AtomicU64,
    charged_bytes: std::sync::atomic::AtomicU64,
}

impl Qwen27bRecord {
    const fn new() -> Self {
        Self { held_bytes: std::sync::atomic::AtomicU64::new(0), charged_bytes: std::sync::atomic::AtomicU64::new(0) }
    }

    fn note(&self, load: Qwen27bLoad) {
        let after = qwen27b_state_after(load);
        self.held_bytes.fetch_max(after.held_bytes, std::sync::atomic::Ordering::Relaxed);
        self.charged_bytes.fetch_max(after.charged_bytes, std::sync::atomic::Ordering::Relaxed);
    }

    fn state(&self) -> Qwen27bState {
        Qwen27bState {
            held_bytes: self.held_bytes.load(std::sync::atomic::Ordering::Relaxed),
            charged_bytes: self.charged_bytes.load(std::sync::atomic::Ordering::Relaxed),
        }
    }
}

/// This process's [`Qwen27bRecord`].
static QWEN27B_STATE: Qwen27bRecord = Qwen27bRecord::new();

/// Records that the 27B `load` ran in this process: from then on the process
/// holds what the widest of its 27B loads left ([`qwen27b_state_after`]),
/// whatever it loads next.
pub fn note_qwen27b_loaded(load: Qwen27bLoad) {
    QWEN27B_STATE.note(load);
}

/// Whether a 27B load has run in this process ([`note_qwen27b_loaded`]).
pub fn qwen27b_loaded() -> bool {
    qwen27b_state().charged_bytes != 0
}

/// The 27B's per-process state this process holds ([`note_qwen27b_loaded`]):
/// both figures 0 until a 27B load has run.
pub fn qwen27b_state() -> Qwen27bState {
    QWEN27B_STATE.state()
}

/// What a load adds back to the free memory NVML reads ([`held_before_load`]),
/// and where its figure came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProcessHeld {
    pub bytes: u64,
    pub source: HeldSource,
}

/// Where a load's add-back came from (GitHub #604).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeldSource {
    /// The process's first load: it reads before its context exists.
    Nothing,
    /// The driver's figure for this process, at most what the plan charges
    /// again.
    PerProcess,
    /// No figure for this process: what the plan charges again, of the 27B's
    /// state only what its loads left by their lanes and drafter (GitHub
    /// #700).
    ChargedAgain,
}

impl HeldSource {
    /// What the plan events' `process_held_source` says.
    pub fn as_str(self) -> &'static str {
        match self {
            HeldSource::Nothing => "none",
            HeldSource::PerProcess => "per_process",
            HeldSource::ChargedAgain => "charged_again",
        }
    }
}

/// The device bytes a `family` load's VRAM plan adds back to the free memory
/// NVML reads (GitHub #324, #604): what the process already holds, never more
/// than the plan's lines charge again for it. Nothing on the process's first
/// load, which reads before its `context` exists. Once it exists the plan
/// charges again the context, its `cuda_context` line, and on a 27B plan,
/// whose `residual` line charges it, the 27B's per-process state, eight
/// lanes' at any lanes (`qwen27b_state`'s `charged_bytes`, what
/// [`qwen27b_state`] reads: 0 before a 27B load has run, more once one with
/// an extended round shape has); Flash-Next's plan has no
/// residual line, and its own per-process state is not measured, so it
/// charges again the
/// context only. The add-back is `process_bytes`, the driver's own figure for
/// this process, where there is one, capped at what the plan charges again;
/// without one, what the plan charges again, of the 27B's state only what
/// the process's 27B loads left by their lanes and drafter (GitHub #700:
/// `held_bytes`). With a figure, a model switch or
/// the reload after an idle unload plans what its cold start planned, since
/// ADR 0030's budget starts from what was free before the process held
/// anything; without one it plans on no more than the memory actually free,
/// and a figure above the cap does too. A family's state the plan does not
/// charge is never added back, so a budget is never more than the card has.
pub fn held_before_load(
    family: ignis_core::compute::ModelFamily, context: Option<ContextCharge>, qwen27b_state: Qwen27bState,
    process_bytes: Option<u64>,
) -> ProcessHeld {
    let Some(context) = context else {
        return ProcessHeld { bytes: 0, source: HeldSource::Nothing };
    };
    let qwen27b_state =
        if family == ignis_core::compute::ModelFamily::Qwen38_27b { qwen27b_state } else { Qwen27bState::default() };
    let charged_again = context.bytes + qwen27b_state.charged_bytes;
    match process_bytes {
        Some(bytes) => ProcessHeld { bytes: bytes.min(charged_again), source: HeldSource::PerProcess },
        None => ProcessHeld {
            bytes: context.bytes + qwen27b_state.held_bytes.min(qwen27b_state.charged_bytes),
            source: HeldSource::ChargedAgain,
        },
    }
}

/// Where a load's VRAM plan starts (GitHub #210, #324, #604): the free memory
/// it plans from, and the two figures beside NVML's reading that the plan
/// events carry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanStart {
    /// NVML's free reading with `held` added back: the plan's
    /// `free_at_start_bytes`.
    pub free_at_start_bytes: u64,
    /// What the process already held, added back.
    pub held: ProcessHeld,
    /// The plan's `cuda_context` line.
    pub context: ContextCharge,
}

/// Reads where a `family` load's VRAM plan starts on device 0, and makes the
/// device it loads on (GitHub #210, #324, #604): NVML's free memory first,
/// before this load makes anything, with what the process already holds
/// added back ([`held_before_load`], the driver's per-process figure read
/// beside it); then the device, which on the process's first load makes the
/// CUDA context and measures it. A plan made before its context existed
/// would charge a context nothing measured, so every load starts here. A
/// context that could not be measured is charged at [`CUDA_CONTEXT_BYTES`],
/// and a WARN names it.
#[cfg(feature = "cuda")]
pub fn plan_start(family: ignis_core::compute::ModelFamily) -> Result<(PlanStart, ignis_artifact::CudaDevice), String> {
    use ignis_artifact::{ContextReading, CudaDevice};
    let (nvml_free_bytes, _) =
        CudaDevice::nvml_memory(0).map_err(|e| format!("VRAM budget: free memory is unreadable: {e}"))?;
    let context = CudaDevice::context_reading().map(ContextCharge::of);
    let process_bytes = context.and_then(|_| CudaDevice::nvml_process_bytes(0));
    let held = held_before_load(family, context, qwen27b_state(), process_bytes);
    let device = CudaDevice::create(0).map_err(|e| format!("CUDA device: {e}"))?;
    // This device made the context, or an earlier one did: it was measured then.
    let reading = CudaDevice::context_reading().unwrap_or(ContextReading::Unreadable);
    let context = ContextCharge::of(reading);
    if context.source == ContextSource::Fallback {
        // hotpath-lint-allow: one line per model load, and only where the context could not be measured.
        tracing::warn!(
            name: "ignis.runtime.cuda_context_fallback",
            cuda_context_bytes = context.bytes,
            reading = %reading,
            "the CUDA context could not be measured ({reading}): the VRAM plan charges it {} bytes, the RTX 5090's \
             figure under Windows",
            CUDA_CONTEXT_BYTES
        );
    }
    Ok((PlanStart { free_at_start_bytes: nvml_free_bytes + held.bytes, held, context }, device))
}

/// What a load holds beyond every reservation the VRAM plan names (GitHub
/// #210): allocator rounding, the decode graph captures, handles the kernel
/// creates lazily, and on a process's first 27B load its per-process state,
/// which a later load adds back ([`QWEN27B_PROCESS_STATE_BYTES`]). Measured on
/// the RTX 5090 on 2026-10-15 (GitHub #324) at the Makefile defaults (512K
/// hq-e8-2b, YaRN 2, DFlash2/7): the server's WDDM dedicated usage right after
/// load minus the context and every line the load allocates -- 123,684,272 B
/// on a cold start, 124,474,800 B on the reload after a switch to the image
/// model and back; the larger is the figure. The confirming cold start, with
/// it, held 29,530,902,528 B against 29,530,451,968 B planned. NVML's
/// free-memory delta does not measure it: it moves with every process on the
/// card (14 MB over the plan on 2026-10-14, 86 MB on this run). It was
/// 88,028,656 B on 2026-09-17, at 262K with `--vision-enabled`.
///
/// Measured at eight decode lanes, whose decode and verify graphs are
/// captured at every width up to eight, sixteen captures in all. A load of
/// fewer lanes (GitHub #336) captures fewer and charges the same figure: the
/// line over-reserves there -- conservative, never short -- until a load at
/// its own lanes is measured.
///
/// Measured with the copying decode and verify graphs, so the 27B's state in
/// it is the 2026-10-15 figure, 24 MiB above the constant a reload adds back
/// since the graphs of compute capability 12.x copy nothing (GitHub #680).
/// Left as it is: a cold start there likely over-reserves by about that much,
/// which is the safe side; the copy-free graphs' load was not measured.
pub const LOAD_RESIDUAL_BYTES: u64 = 124_474_800;

/// Device bytes a load holds beside its weights, line by line as the VRAM
/// plan lays them out (GitHub #210): planned before the load, read back off
/// the loaded model and pool after it, and compared.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReservedBytes {
    /// The scratch arena prefill chunks and media encode share (GitHub #212).
    pub workspace: u64,
    /// The 27B trellis body's workspace (GitHub #339); 0 on the NVFP4 body.
    pub trellis_workspace: u64,
    /// The dense prefill's one buffer (GitHub #509); 0 unless the load runs it.
    pub trellis_dense: u64,
    /// The W4A4 TMA products' descriptor slots (GitHub #650); 0 but on a
    /// Windows NVFP4 load whose prefill runs the route.
    pub tma_descriptors: u64,
    pub media_embedding: u64,
    pub sampling: u64,
    pub decode_graph: u64,
    pub verify_round: u64,
    pub drafter_round: u64,
    /// GitHub #714: the mixed rounds' graphs the load captures; the line the
    /// leaf planned, read back as it is (the driver holds the graphs).
    pub mixed_graphs: u64,
    /// Every lane's state in the sequence pool.
    pub lane_state: u64,
    /// The sequence pool's retained slots (GitHub #211).
    pub retained_slots: u64,
    /// The sequence pool's hq-e8-2b residual window, every slot's (GitHub
    /// #257); 0 on a BF16 load.
    pub hq_residual_window: u64,
    /// The KV pool's arena, planes and block tables.
    pub kv_pool: u64,
}

impl ReservedBytes {
    /// These lines, read back off a loaded model and its pool, against the
    /// ones its VRAM plan laid out (GitHub #210): `planned`, every line but
    /// the KV pool's, and `kv_pool_bytes`, the pool the plan sized from the
    /// rest. A load whose buffers are not its plan's is refused: the plan no
    /// longer describes what the process holds.
    pub fn check_planned(self, planned: ReservedBytes, kv_pool_bytes: u64) -> Result<(), String> {
        let planned = ReservedBytes { kv_pool: kv_pool_bytes, ..planned };
        if self == planned {
            return Ok(());
        }
        Err(format!("the load holds {self:?} beside its weights, not the {planned:?} its VRAM plan laid out"))
    }
}

/// The VRAM plan's lines for a load (GitHub #210): the weights' arena, the
/// CUDA context (its [`ContextCharge`], GitHub #604), what the leaf planned
/// beside them -- its retained slots included (GitHub #215) -- and the
/// measured residual, in plan order.
pub fn vram_lines(weights_bytes: u64, cuda_context_bytes: u64, reserved: ReservedBytes) -> ignis_core::VramLines {
    ignis_core::VramLines {
        weights: weights_bytes,
        cuda_context: cuda_context_bytes,
        workspace: reserved.workspace,
        trellis_workspace: reserved.trellis_workspace,
        trellis_dense: reserved.trellis_dense,
        tma_descriptors: reserved.tma_descriptors,
        media_embedding: reserved.media_embedding,
        sampling: reserved.sampling,
        decode_graph: reserved.decode_graph,
        verify_round: reserved.verify_round,
        drafter_round: reserved.drafter_round,
        mixed_graphs: reserved.mixed_graphs,
        // The draft length's graphs are the Flash-Next program's alone.
        draft_length_graphs: 0,
        // So are the prompt chunk graphs (GitHub #878): the 27B's chunks run eagerly.
        prefill_graphs: 0,
        lane_state: reserved.lane_state,
        retained_slots: reserved.retained_slots,
        hq_residual_window: reserved.hq_residual_window,
        residual: LOAD_RESIDUAL_BYTES,
    }
}

/// A failure returned by the step ABI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RuntimeError {
    /// The leaf's integer return code.
    Leaf(i32),
}

/// Counters and geometry reported by the step runtime.
///
/// The scheduler consumes the page geometry for admission accounting; the
/// timing and dispatch counters feed the server/bench telemetry once P1-23's
/// FFI leaf exposes them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RuntimeStats {
    /// Bytes retained by the leaf for the loaded model and live sequences.
    pub vram_bytes: u64,
    /// Tokens held by one physical KV page.
    pub kv_page_tokens: u32,
    /// Bytes in one physical KV page.
    pub kv_page_bytes: u64,
    /// Physical KV pages the pool actually holds (the leaf's own build, not
    /// a requested budget; `ignis_core::kv::verified_kv_pool` cross-checks
    /// this against the scheduler's capacity).
    pub kv_page_count: u32,
    /// Duration of the most recent leaf step.
    pub last_step_micros: u64,
    /// Kernels dispatched by the most recent leaf step.
    pub kernel_count: u64,
    /// CUDA graph launches by the most recent leaf step.
    pub graph_launches: u64,
    /// Device bytes still free (GitHub #186): what `cudaMemGetInfo` reports
    /// once the model, its KV pool and every other reservation have landed.
    /// `0` when the backend cannot say — a CPU-only leaf, or a device query
    /// that failed.
    pub free_vram_bytes: u64,
    /// What the loaded model and its pool hold beside the weights (GitHub
    /// #210); all zero for a leaf with no device.
    pub reserved: ReservedBytes,
    /// The most merged tokens one media item may hold on this load (GitHub
    /// #557): the item bound its encoder was sized for, which the processor
    /// it serves must not pass. 0 without vision.
    pub vision_item_max_tokens: u32,
}

impl From<RuntimeError> for ComputeError {
    fn from(value: RuntimeError) -> Self {
        match value {
            RuntimeError::Leaf(code) => Self::Kernel(code),
        }
    }
}

/// One lane's inputs to a decode round (P5-06, GitHub #154).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecodeLane<'a> {
    /// The lane's sampling parameters.
    pub params: DecodeParams,
    /// Tokens the lane may commit this round, `>= 1`: the anchor plus the
    /// drafts a verify round may accept.
    pub remaining_tokens: u32,
    /// The committed run is cut at the first of these, inclusive: the
    /// model's EOS, or none for a lane that decodes past it.
    pub stop_ids: &'a [TokenId],
    /// The ids this lane's **draw** is restricted to (GitHub #242), or
    /// empty for an ordinary round.
    ///
    /// It constrains the token the lane draws *this* round, which the leaf
    /// returns on the *next* one
    /// ([`ignis_core::scheduler::DecodeJob::permitted`]). A constrained lane
    /// commits exactly one token: the drafts a verify round would accept are
    /// proposed by a second model that knows nothing of a set, so a round
    /// with any constrained lane in it is run as a plain round.
    pub permitted: &'a [TokenId],
    /// The `</think>` a stop id the lane draws -- or a verify round accepts
    /// -- becomes while its reasoning block is open (GitHub #315, ADR 0048),
    /// or `None`. [`LaneRun::redirected`] says it happened.
    pub reasoning_close: Option<TokenId>,
    /// The host checks the draw this lane makes before the next round
    /// consumes it (GitHub #587, [`ignis_core::scheduler::DecodeJob::checked`]).
    /// Through [`StepLeaf::decode_cut`] a verify round keeps going and the
    /// host cuts this lane's run (GitHub #590); through [`StepLeaf::decode`]
    /// the round is a plain one, for the whole batch as for a permitted set,
    /// so the draw keeps the scores a repair reads.
    pub checked: bool,
}

/// One lane's committed run from a decode round (P5-06, GitHub #154).
///
/// `Eq` is deliberately absent since GitHub #242: `drawn_probability` is an
/// `f32`, and a run is compared for equality in tests and nowhere else.
#[derive(Debug, Clone, PartialEq)]
pub struct LaneRun {
    /// The committed tokens, in order.
    pub tokens: Vec<TokenId>,
    /// The round's speculative counters, when it was a verify round.
    pub spec: Option<SpecCounters>,
    /// The probability of the token this round **drew** within its
    /// [`DecodeLane::permitted`] set (GitHub #242), or `None` for an
    /// unconstrained lane.
    ///
    /// It belongs to the token the *next* round returns, not to anything in
    /// `tokens`. The leaf reports it here because by the time that token is
    /// emitted the sequence has moved past the position it was drawn at, and
    /// there is nothing left to recompute it from;
    /// [`RuntimeCompute`] is what holds it for the one round in between.
    pub drawn_probability: Option<f32>,
    /// The token this round drew for the next was a stop id the leaf turned
    /// into the lane's [`DecodeLane::reasoning_close`] (GitHub #315): the
    /// next round emits that `</think>` first.
    pub redirected: bool,
}

impl LaneRun {
    /// Today's round: one committed token.
    pub fn token(token: TokenId) -> Self {
        Self {
            tokens: vec![token],
            spec: None,
            drawn_probability: None,
            redirected: false,
        }
    }

    /// One committed token, and the probability of the one this round drew
    /// for the next (GitHub #242).
    pub fn drawn(token: TokenId, probability: Option<f32>) -> Self {
        Self {
            drawn_probability: probability,
            ..Self::token(token)
        }
    }
}

/// A prefill draw's **reasoning redirect** (GitHub #315, ADR 0048), in and
/// out: the `</think>` a stop id the span draws becomes, the stop ids, and --
/// set by the leaf -- whether it did. Passed only for the chunk whose draw the
/// request emits first (#518), in a request that starts inside its reasoning;
/// `None` asks for nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrawRedirect<'a> {
    pub close_id: TokenId,
    pub stop_ids: &'a [TokenId],
    /// The sequence's pending token is `close_id` in place of a stop id.
    pub redirected: bool,
}

/// One prefill span's multimodal inputs (GitHub #178).
#[derive(Debug, Clone, Copy)]
pub struct MultimodalSpan<'a, M> {
    /// Axis-major `[3, tokens]` rope positions of the span.
    pub positions: &'a [i32],
    /// The sequence's rope delta: every decode round after the prompt
    /// rotates at `position + rope_delta`.
    pub rope_delta: i32,
    /// The media embedding the span's placeholder columns take, if the span
    /// covers any.
    pub media: Option<SpanMedia<'a, M>>,
    /// GitHub #624: the axes the prompt position before the span rotated at
    /// ([`Multimodal::axes_before`]), none for a span from the prompt's start:
    /// the 27B's MTP head rotates its row there by them.
    pub previous: Option<[i32; 3]>,
}

/// The placeholder columns of one media item a prefill span covers.
#[derive(Debug, Clone, Copy)]
pub struct SpanMedia<'a, M> {
    /// The item's device-resident encoder output.
    pub embedding: &'a M,
    /// The embedding column the first covered placeholder takes.
    pub first_column: u32,
    /// Span-relative positions of the covered placeholders, ascending.
    pub scatter_indices: &'a [i32],
}

/// One **attention readout** a prefill span is asked for (GitHub #260, ADR
/// 0038) — an image's, or since GitHub #275 (ADR 0041) a text state's: what
/// to read in, the scores out, and whether the leaf could read them.
///
/// Allocated by [`RuntimeCompute`] only for a job that asked, with one score
/// slot per key of the query's span; every other span passes `None` and pays
/// nothing for it. The leaf sets `read` only when it wrote every score from
/// the keys the layer's attention itself read — a leaf that met a route or a
/// band it cannot read leaves it `false`, the prefill still succeeds, and the
/// question is failed above it rather than answered from anything else.
#[derive(Debug, Clone, PartialEq)]
pub struct AttentionRead {
    /// What to read: the layer, the query head, the span of keys, and the
    /// head set when it names one (GitHub #263).
    pub query: ignis_core::pointing::AttentionQuery,
    /// One pre-softmax score per key of the span, in order.
    pub scores: Vec<f32>,
    /// One argmax key index per head of the query's set, in the set's
    /// order; empty when it names none.
    pub set_argmax: Vec<u32>,
    /// Each head's score at its argmax, in the same order (GitHub #264).
    pub set_peak: Vec<f32>,
    /// Four scores per head, in the same order: the argmax's left, right, up
    /// and down neighbours in the image grid (GitHub #264). The leaf writes
    /// **NaN** for a neighbour off the grid, which [`AttentionRead::into_scores`]
    /// turns into the `None` the host rule reads. Empty for a set read in
    /// rows: a text span is no grid.
    pub set_neighbours: Vec<f32>,
    /// Every head's row, `[heads][key_count]` in the set's order, for a set
    /// read in rows (GitHub #275, ADR 0041); empty otherwise.
    pub set_rows: Vec<f32>,
    /// Whether the leaf wrote `scores`, `set_argmax` and the neighbours or
    /// rows from the keys every armed layer's attention read.
    pub read: bool,
}

impl AttentionRead {
    /// An unread readout for `query`, its scores, argmax and neighbours or
    /// rows zeroed.
    pub fn new(query: &ignis_core::pointing::AttentionQuery) -> Self {
        use ignis_core::pointing::SetRead;
        let (heads, rows) = match query.set.as_ref() {
            None => (0, false),
            Some(set) => (set.heads.len(), set.read == SetRead::Rows),
        };
        let count = query.key_count as usize;
        Self {
            scores: vec![0.0; count],
            set_argmax: vec![0; heads],
            set_peak: vec![0.0; heads],
            set_neighbours: vec![0.0; if rows { 0 } else { 4 * heads }],
            set_rows: vec![0.0; if rows { heads * count } else { 0 }],
            query: query.clone(),
            read: false,
        }
    }

    /// What crosses the `Compute` seam once the leaf has read: the scores,
    /// and the set's argmax and peaks when the query named a set, with the
    /// neighbours of an image's set or the rows of a set read in rows. A NaN
    /// neighbour is one off the grid — a peak on the image's border has no
    /// score beyond it.
    pub fn into_scores(self) -> ignis_core::pointing::AttentionScores {
        use ignis_core::pointing::SetRead;
        let read = self.query.set.as_ref().map(|set| set.read.clone());
        let peaks = matches!(read, Some(SetRead::Peaks { .. }));
        let rows = read == Some(SetRead::Rows);
        ignis_core::pointing::AttentionScores {
            set_argmax: read.is_some().then(|| self.set_argmax.into()),
            set_peak: read.is_some().then(|| self.set_peak.into()),
            set_neighbours: peaks.then(|| {
                self.set_neighbours
                    .into_iter()
                    .map(|score| score.is_finite().then_some(score))
                    .collect()
            }),
            set_rows: rows.then(|| self.set_rows.into()),
            scores: self.scores.into(),
        }
    }
}

/// One window of a blob a KV-disk transfer moves (spec vram-budget/03):
/// `bytes` bytes from `offset` of a `blob_bytes`-byte blob.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransferWindow {
    pub offset: u64,
    pub bytes: u64,
    pub blob_bytes: u64,
}

/// The window a live move onto the device keeps on the link (spec
/// vram-budget/03 AC 37, GitHub #309): a restore from KV-RAM, and the feed of
/// a restore from KV-disk. One such window is in flight at a time, and a new
/// one goes out at most once an advance, so this is the host-to-device
/// traffic a move adds to a decode round -- on Flash-Next, the direction its
/// expert misses are read in. Measured beside two decoding lanes (finding
/// 2026-10-08, live moves windowed): at this size the rounds' time outside
/// their expert stall did not move (10.5 against 10.6 ms), and a 1.13 GB
/// sequence comes back in ~1.3 s.
pub const MOVE_IN_WINDOW_BYTES: u64 = 16 << 20;

/// The window a live move off the device keeps on the link -- into KV-RAM
/// (GitHub #309), and a KV-disk spill's copies into its staging (#310) --
/// one in flight at a time, at most one new one an advance, against the
/// direction of Flash-Next's expert reads. Measured as
/// [`MOVE_IN_WINDOW_BYTES`] is: the other lanes' ITL p50 +3 to +13% over
/// five runs at this size (AC 37's starting bound is +10%), +11% at 16 MiB
/// and +37% at 64 MiB; a 1.13 GB sequence leaves in ~1.15 s.
pub const MOVE_OUT_WINDOW_BYTES: u64 = 12 << 20;

/// How much a live move puts on the link per advance, each way (GitHub
/// #309): the family's ([`TransferPace::for_family`]) unless a load names
/// another.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransferPace {
    /// Host to device: a restore from KV-RAM, and a KV-disk restore's feed.
    pub move_in_bytes: u64,
    /// Device to host: a move into KV-RAM, and a KV-disk spill's copies
    /// off the device.
    pub move_out_bytes: u64,
}

impl TransferPace {
    /// The smallest window a pace may name: one sector, so a KV-disk window
    /// is fed, or copied off the device, in slices the leaf's own blob layout
    /// never splits badly (the Flash-Next context block is 256 bytes).
    pub const MIN_WINDOW_BYTES: u64 = 4096;

    /// A move in one window each way: still off the model thread, but
    /// nothing held back for a decode round.
    pub const UNPACED: Self = Self {
        move_in_bytes: u64::MAX,
        move_out_bytes: u64::MAX,
    };

    /// `family`'s pace: [`MOVE_IN_WINDOW_BYTES`] and [`MOVE_OUT_WINDOW_BYTES`]
    /// on Flash-Next, whose experts stream over the link a move shares;
    /// [`Self::UNPACED`] on the 27B, whose decode rounds put nothing on it,
    /// and on the image model, which moves no KV.
    pub fn for_family(family: ignis_core::compute::ModelFamily) -> Self {
        match family {
            ignis_core::compute::ModelFamily::FlashNext => Self::default(),
            ignis_core::compute::ModelFamily::Qwen38_27b
            | ignis_core::compute::ModelFamily::QwenImage21
            | ignis_core::compute::ModelFamily::Nemotron3Diarization
            | ignis_core::compute::ModelFamily::Qwen4_35bA3b => {
                Self::UNPACED
            }
        }
    }

    /// The pace of a load of `family` whose experts stream from RAM or do not
    /// (`experts_stream`): [`Self::for_family`], but for Qwen4-35B-A3B, which
    /// keeps them all in VRAM on a card that holds them and else streams them
    /// over the link a move shares, as Flash-Next does.
    pub fn for_load(family: ignis_core::compute::ModelFamily, experts_stream: bool) -> Self {
        match family {
            ignis_core::compute::ModelFamily::Qwen4_35bA3b if experts_stream => Self::default(),
            _ => Self::for_family(family),
        }
    }

    /// `self` with each window at least [`Self::MIN_WINDOW_BYTES`].
    pub fn clamped(self) -> Self {
        Self {
            move_in_bytes: self.move_in_bytes.max(Self::MIN_WINDOW_BYTES),
            move_out_bytes: self.move_out_bytes.max(Self::MIN_WINDOW_BYTES),
        }
    }
}

impl Default for TransferPace {
    fn default() -> Self {
        Self {
            move_in_bytes: MOVE_IN_WINDOW_BYTES,
            move_out_bytes: MOVE_OUT_WINDOW_BYTES,
        }
    }
}

/// What a prefill span's own draw reports (GitHub #242, #1001).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SpanDrawn {
    /// The draw's probability within its permitted set, 0 without one.
    pub probability: f32,
    /// The share its measured token held ([`DecodeParams::measured`]): over
    /// the set and that token, at the span's permitted temperature. `None`
    /// when it measured none.
    pub measured: Option<f32>,
}

/// The replaceable step-ABI leaf seam.
///
/// The FFI implementation will map these calls to ADR 0009. Its opaque
/// handles stay inside the runtime; callers can only use the safe model and
/// compute adapter.
pub trait StepLeaf: Send + Sync + 'static {
    /// Opaque loaded-model handle.
    type Model: Send + Sync + 'static;
    /// Opaque device-resident sequence handle.
    type Sequence: Send + 'static;
    /// Opaque shared-prefix handle (P4-10, GitHub #126): leaf-owned KV pages
    /// several sequences address, plus the mutable state each claimant
    /// clones. Released when the scheduler's last claimant is gone.
    type Prefix: Send + 'static;
    /// Host-memory buffer a snapshot is captured into / restored from
    /// (P4-07, GitHub #125): pinned host memory in the production leaf
    /// (`CudaLeaf` — `ignis_core::seq::PinnedBuffer`, pinned being what
    /// makes the D2H/H2D crossing fast) and a plain `Vec<u8>` in a CPU-only
    /// stub, which never touches a real PCIe bus.
    type SnapshotBuf: AsRef<[u8]> + AsMut<[u8]> + Send + 'static;
    /// Opaque leaf-owned media embedding (GitHub #178): one media item's
    /// device-resident encoder output, live from its encode until the item's
    /// last placeholder is prefilled.
    type Media: Send + 'static;
    /// Opaque retained **prompt checkpoint** (GitHub #186, ADR 0029): one
    /// finished request's whole state at its generation opener, which a later
    /// request whose prompt extends it stands up on. Outlives the request
    /// that captured it — that is the point.
    type Checkpoint: Send + 'static;

    /// Load a model handle.
    fn load_model(&self) -> Result<Self::Model, i32>;
    /// Release a model handle.
    fn release_model(&self, model: Self::Model);
    /// The widest decode round this load serves: its decode lanes (GitHub
    /// #336), fixed for the load's life. The default is the most any load
    /// serves ([`N_DECODE_LANES`]); a leaf loaded at fewer says so, and the
    /// adapter refuses a wider round before the leaf is asked.
    fn decode_lanes(&self) -> u32 {
        N_DECODE_LANES as u32
    }
    /// Read the leaf's current geometry and step counters.
    fn stats(&self, model: &Self::Model) -> Result<RuntimeStats, i32>;
    /// Columns the loaded model's output head writes — the length a
    /// [`StepLeaf::prefill`] logits buffer must have (GitHub #237).
    ///
    /// The leaf's own number, and it is **not** 151,936: that is
    /// Qwen2/Qwen3's vocabulary, and this artifact's runs to
    /// 248,320 (its `<|image_pad|>` alone sits at id 248,056). So a readout
    /// buffer is nearer 970 KB than 607, and one sized from the
    /// wrong number would be a short write into the caller's memory.
    /// Required rather than defaulted for the same reason — every leaf
    /// knows this, and a default would be a wrong answer waiting to be
    /// believed.
    ///
    /// `model` is taken for symmetry with [`StepLeaf::stats`], not because
    /// today's leaf reads it: ignis is specialized for one topology
    /// (`GLOSSARY.md`), so `CudaLeaf` answers from its `ModelConfig` and
    /// ignores the handle.
    fn vocab(&self, model: &Self::Model) -> u32;
    /// Allocate one sequence with its full context reservation.
    fn allocate_sequence(
        &self,
        model: &Self::Model,
        context_tokens: u32,
    ) -> Result<Self::Sequence, i32>;
    /// Release a sequence allocation.
    fn release_sequence(&self, model: &Self::Model, sequence: Self::Sequence);
    /// Allocate one sequence that **claims `prefix`** (P4-10, GitHub #126):
    /// the prefix's KV pages are shared in place and its mutable state is
    /// cloned device-to-device, so the sequence starts where the publisher
    /// stood and prefills only its own tail. `context_tokens` is the whole
    /// reservation, the prefix included.
    fn allocate_sequence_shared(
        &self,
        model: &Self::Model,
        context_tokens: u32,
        prefix: &Self::Prefix,
    ) -> Result<Self::Sequence, i32>;
    /// Publish `sequence`'s first `prefix_tokens` tokens as a shared prefix,
    /// its mutable state in retained slot `retained_slot` (GitHub #215).
    /// Called at the chunk boundary that lands on `prefix_tokens`: the state
    /// a claimant clones is the state at the prefix's end.
    fn publish_prefix(
        &self,
        model: &Self::Model,
        sequence: &mut Self::Sequence,
        prefix_tokens: u32,
        retained_slot: u32,
    ) -> Result<Self::Prefix, i32>;
    /// Release the adapter's own handle on a prefix. Its pages return to the
    /// pool once every sequence holding it has gone too.
    fn release_prefix(&self, model: &Self::Model, prefix: Self::Prefix);

    // ── prompt checkpoints (GitHub #186, ADR 0029) ───────────────────────

    /// Capture `sequence`'s state at `opener_tokens` as a prompt checkpoint,
    /// its mutable state in retained slot `retained_slot` (GitHub #215).
    /// Called on the chunk boundary that lands on the generation opener, for
    /// the same reason [`StepLeaf::publish_prefix`] is called on its own: what
    /// a claimant receives is the state *there*. `sequence`'s state is left
    /// exactly as it was, including on failure — a capture is a bet, and a
    /// lost bet costs the request nothing. A successful one may lend the whole
    /// pages below the opener the sequence holds as its own to a pages-only
    /// link (GitHub #306), which takes them when the sequence is released.
    fn capture_checkpoint(
        &self,
        _model: &Self::Model,
        _sequence: &mut Self::Sequence,
        _opener_tokens: u32,
        _retained_slot: u32,
    ) -> Result<Self::Checkpoint, i32> {
        Err(-1)
    }
    /// The whole pages `sequence` lent to a pages-only link at the capture
    /// that took `checkpoint` (GitHub #306) -- the pages the checkpoint stands
    /// on past those the sequence shares -- or 0 for one standing on a prefix.
    /// What the scheduler checks the charge it moves against.
    fn checkpoint_lent_pages(
        &self,
        _sequence: &Self::Sequence,
        _checkpoint: &Self::Checkpoint,
    ) -> u32 {
        0
    }
    /// Allocate one sequence that **claims `checkpoint`**: the whole pages
    /// below the opener are shared in place, the mutable state and the
    /// partial tail page are copied device-to-device, and the sequence stands
    /// at the opener. Never consumes the checkpoint. Returns the wall time the
    /// copies took, in microseconds — the `restore_ms` of the request log.
    fn allocate_sequence_from_checkpoint(
        &self,
        _model: &Self::Model,
        _context_tokens: u32,
        _checkpoint: &Self::Checkpoint,
    ) -> Result<(Self::Sequence, u64), i32> {
        Err(-1)
    }
    /// Release the adapter's handle on a checkpoint: its images go, and the
    /// pages under it return to the pool once nothing else holds them.
    fn release_checkpoint(&self, _model: &Self::Model, _checkpoint: Self::Checkpoint) {}
    /// Bytes a checkpoint occupies after its shared pages are materialized
    /// into a whole-sequence host blob.
    fn checkpoint_snapshot_bytes(
        &self,
        _model: &Self::Model,
        _checkpoint: &Self::Checkpoint,
    ) -> Result<u64, i32> {
        Err(-1)
    }
    /// Materialize a checkpoint into a host snapshot buffer.
    fn checkpoint_snapshot_into(
        &self,
        _model: &Self::Model,
        _checkpoint: &Self::Checkpoint,
        _dst: &mut [u8],
    ) -> Result<(), i32> {
        Err(-1)
    }
    /// Bytes a prefix occupies as a materialized whole-sequence host blob
    /// (GitHub #190).
    fn prefix_snapshot_bytes(&self, _model: &Self::Model, _prefix: &Self::Prefix) -> Result<u64, i32> {
        Err(-1)
    }
    /// Materialize a prefix into a host snapshot buffer, leaving it claimable.
    fn prefix_snapshot_into(
        &self,
        _model: &Self::Model,
        _prefix: &Self::Prefix,
        _dst: &mut [u8],
    ) -> Result<(), i32> {
        Err(-1)
    }
    /// The compatibility identity of the state this leaf produces (GitHub
    /// #189, ADR 0029): the artifact it loaded, its KV format, the blob
    /// layout version its sequence pool writes, and the drafter bound at
    /// load. Two of the four are the leaf's alone to know — which artifact it
    /// opened, and what version its own state-section table is at — which is
    /// why the identity is read from here and never assembled above it.
    ///
    /// [`BlobIdentity::UNSET`] from a leaf that retains nothing: it has no
    /// blobs to hand anybody, and an identity that matches no real load is
    /// the right answer for one.
    fn blob_identity(&self) -> BlobIdentity {
        BlobIdentity::UNSET
    }
    /// GitHub #951: the tokens of `sequence`'s next span, as the scheduler
    /// names it for the prefill that follows ([`Compute::prefill_step_next`]):
    /// a hint that prefill takes, a leaf readying that span's work while the
    /// card runs its own (Flash-Next's prompt chunk graphs). 0 is none. By
    /// default unread.
    fn next_span(&self, _sequence: &mut Self::Sequence, _tokens: u32) {}

    /// Warm one sequence with a prefill span.
    ///
    /// `out_logits`, when `Some`, is filled with the span's **last**
    /// position's full logits — the readout path (GitHub #237, ADR 0034).
    /// It must be [`StepLeaf::vocab`] entries long. No token is sampled for
    /// it and the sequence is left exactly as a `None` call would leave it:
    /// a readout observes the prefill, it does not change it.
    ///
    /// `permitted`, when non-empty, restricts the draw this span makes
    /// (GitHub #242) — the request's first token (#518) — and
    /// the call reports its probability within that set. Empty is an
    /// ordinary prefill and reports 0.
    ///
    /// `attention` is the **attention readout** (GitHub #260) over a text
    /// span (GitHub #275, ADR 0041): a `locate` reads a text state's keys
    /// exactly as a head `point` reads an image's. Read at the span's last
    /// position; see [`AttentionRead`] for what the leaf owes it. `None`
    /// asks for none and costs nothing.
    ///
    /// `redirect` is the span's draw's reasoning redirect (GitHub #315); see
    /// [`DrawRedirect`]. `None` draws as the leaf always has.
    ///
    /// `drafter_floor` is the job's [`PrefillJob::drafter_floor`] (GitHub
    /// #506): the span taps the drafter's window from the later of its own
    /// last 2048 positions and this. A leaf without the drafter ignores it.
    ///
    /// `next_prompt_token` (GitHub #519) is the prompt token right after the
    /// span, `None` on the prompt's last span ([`PrefillJob::next_prompt_token`]).
    /// With a token nothing reads the span's draw: the leaf runs no output
    /// head and samples nothing, and leaves the sequence with no pending
    /// token, unless `keeps_draw`. Flash-Next's MTP head builds its entry at
    /// the span's last position from the token (GitHub #520), as from the
    /// span's own next ids. A span with a next token asks for no logits, no
    /// permitted set, no redirect and no readout, which only the prompt's
    /// last span carries.
    ///
    /// `keeps_draw` (GitHub #520) is true on a span whose state a prefix or a
    /// prompt checkpoint retains: it draws even with a next token, since the
    /// image carries the draw as its pending token, which a claimant matching
    /// the whole image emits as its first. The next token still feeds the MTP
    /// head's entry. Without a next token the span draws anyway.
    ///
    /// `keeps_scores` (GitHub #287) is the job's [`PrefillJob::checked`]: the
    /// span's draw keeps its scores for [`StepLeaf::repair`]. Without it the
    /// leaf keeps none and does no device work for them.
    ///
    /// GitHub #1001: `params.measured`, on a span with a permitted set, is
    /// the token whose share of the set and itself the draw also reports
    /// ([`SpanDrawn::measured`]).
    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<SpanDrawn, i32>;
    /// Encode one media item's patch rows into a device-resident embedding
    /// (the media encode step, GitHub #178). A leaf without vision refuses.
    fn encode_media(&self, _model: &Self::Model, _item: &MediaItem) -> Result<Self::Media, i32> {
        Err(-1)
    }
    /// Release a media embedding. By default it is dropped, which is the
    /// release for an embedding whose drop frees it (the CUDA leaves').
    fn release_media(&self, _model: &Self::Model, _media: Self::Media) {}
    /// [`StepLeaf::prefill`] over a span of a multimodal prompt: rotated at
    /// the span's three-axis positions, its placeholder columns taking the
    /// embedding's columns. A leaf without vision refuses.
    ///
    /// `out_logits` is [`StepLeaf::prefill`]'s, and is here for the same
    /// reason the text path has it: the evidence a decision is put to may
    /// be an image, and a readout wired only to the text path would return
    /// nothing at all for one rather than failing (GitHub #237).
    ///
    /// `attention` is the **attention readout** (GitHub #260), read at the
    /// span's last position; see [`AttentionRead`] for what the leaf owes
    /// it. The text path carries one too (GitHub #275). `redirect`,
    /// `drafter_floor`, `next_prompt_token`, `keeps_draw` and `keeps_scores`
    /// are [`StepLeaf::prefill`]'s.
    #[allow(clippy::too_many_arguments)]
    fn prefill_multimodal(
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
        _redirect: Option<&mut DrawRedirect<'_>>,
        _span: MultimodalSpan<'_, Self::Media>,
        _out_logits: Option<&mut [f32]>,
        _attention: Option<&mut AttentionRead>,
    ) -> Result<SpanDrawn, i32> {
        Err(-1)
    }
    /// The sequence's **pending token** (#518): what its last prefill span
    /// or decode round drew, the next round's anchor — or `None` for one
    /// with nothing drawn yet. A prompt's last job emits it.
    fn pending_token(&self, sequence: &Self::Sequence) -> Option<TokenId>;
    /// Decode one round over a batch of warmed sequences, `lanes` parallel
    /// to `sequences`. Returns each lane's committed run (P5-06, GitHub
    /// #154): at least one token, its anchor first, never more than its
    /// `remaining_tokens`, cut at its first stop id inclusive — one token on
    /// a load without speculation. On an error, the leaf must leave every
    /// input sequence unchanged so the scheduler can retry the round without
    /// corrupting token order.
    fn decode(
        &self,
        model: &Self::Model,
        sequences: &mut [&mut Self::Sequence],
        lanes: &[DecodeLane<'_>],
    ) -> Result<Vec<LaneRun>, i32>;
    /// [`StepLeaf::decode`] with a **verify commit whose cut the host
    /// decides** (GitHub #590, spec #287) on every [`DecodeLane::checked`]
    /// lane: a verify round's pass shows `cut(lane, run)` that lane's run --
    /// its anchor, then the drafts the target accepted -- and commits the
    /// `1..=run.len()` tokens it returns, the draft after them pending with
    /// the scores of its column kept for [`StepLeaf::repair`]. `lane` indexes
    /// `lanes`. Every other lane's round is unchanged. The default is a leaf
    /// with no host cut: [`StepLeaf::decode`], which runs a round with a
    /// checked lane plain; both real leaves cut (the Flash-Next program's
    /// from #994).
    fn decode_cut(
        &self,
        model: &Self::Model,
        sequences: &mut [&mut Self::Sequence],
        lanes: &[DecodeLane<'_>],
        _cut: &mut dyn FnMut(usize, &[TokenId]) -> usize,
    ) -> Result<Vec<LaneRun>, i32> {
        self.decode(model, sequences, lanes)
    }
    /// **Repair** `sequence`'s pending token (GitHub #586, spec #287): drawn
    /// again under `params` from the scores the call that drew it kept,
    /// restricted to `permitted`; the result replaces it and is returned.
    /// The leaf's contract is [`ignis_core::scheduler::Compute::repair`]'s;
    /// on a refusal `sequence` is left as it was. The default is a leaf that
    /// keeps no scores, which refuses.
    fn repair(
        &self,
        _model: &Self::Model,
        _sequence: &mut Self::Sequence,
        _params: DecodeParams,
        _permitted: &ignis_core::constrained::PermittedMask,
    ) -> Result<TokenId, i32> {
        Err(-1)
    }

    // ── state transfer (P4-07, GitHub #125, ADR 0024) ────────────────────

    /// Allocate a snapshot buffer of at least `bytes` (a span of the pinned
    /// KV-RAM arena in production, GitHub #213). `Err` with
    /// `ignis_core::seq::NO_HOST_ROOM` when the arena has no free span long
    /// enough, which [`StepLeaf::host_blob_fits`] is the way to ask first.
    fn alloc_snapshot_buf(&self, bytes: u64) -> Result<Self::SnapshotBuf, i32>;
    /// Whether [`StepLeaf::alloc_snapshot_buf`] would find room for `bytes`
    /// right now (GitHub #213).
    ///
    /// The host tier's byte ledger says whether the tier may hold the blob;
    /// this says whether the arena has anywhere to put it, which a full
    /// ledger's worth of free bytes scattered across holes does not. A
    /// backend whose buffers are ordinary allocations always fits.
    fn host_blob_fits(&self, bytes: u64) -> bool {
        let _ = bytes;
        true
    }
    /// Bytes a snapshot of `sequence` would need right now. `Err` with
    /// `ignis_core::seq::NOT_AT_BOUNDARY` while mid-chunk.
    fn snapshot_bytes(&self, model: &Self::Model, sequence: &Self::Sequence) -> Result<u64, i32>;
    /// Write `sequence`'s whole device state into `dst`, which must be at
    /// least [`StepLeaf::snapshot_bytes`] long. `sequence` is never
    /// modified.
    fn snapshot_into(
        &self,
        model: &Self::Model,
        sequence: &Self::Sequence,
        dst: &mut [u8],
    ) -> Result<(), i32>;
    /// Restore `sequence` (freshly drawn from [`StepLeaf::allocate_sequence`])
    /// from a blob [`StepLeaf::snapshot_into`] wrote. `Err` (e.g.
    /// `ignis_core::seq::BAD_SNAPSHOT`) leaves `sequence` untouched.
    fn restore_sequence(
        &self,
        model: &Self::Model,
        sequence: &mut Self::Sequence,
        src: &[u8],
    ) -> Result<(), i32>;

    // ── the windowed transfer (spec vram-budget/03, ADR 0045) ────────────
    //
    // KV-disk moves a blob a window at a time, its copies on the leaf's own
    // transfer stream, which the model's never waits on. The defaults are a
    // leaf with no such stream: it refuses a window, and its fences pass at
    // once.

    /// Whether this leaf has the transfer stream this section describes. A
    /// leaf that does moves live sequences through KV-RAM a window at a time
    /// too (GitHub #309); one that does not moves them in one call
    /// ([`StepLeaf::snapshot_into`], [`StepLeaf::restore_sequence`]).
    fn windowed_transfer(&self) -> bool {
        false
    }

    /// Issue `window` of [`StepLeaf::snapshot_into`]'s blob of `sequence`
    /// into `dst` (`window.bytes` long) on the transfer stream. Nothing waits
    /// for it: `dst` is the caller's to keep, and `sequence` unstepped, until
    /// a fence taken after it has passed.
    fn snapshot_window(
        &self,
        _model: &Self::Model,
        _sequence: &Self::Sequence,
        _window: TransferWindow,
        _dst: &mut [u8],
    ) -> Result<(), i32> {
        Err(-1)
    }

    /// Feed `window` of a blob into `sequence` (freshly drawn from
    /// [`StepLeaf::allocate_sequence`]): windows in order, the first at 0,
    /// the header checked before any byte moves. `src` is the caller's to
    /// keep until a fence taken after it has passed; the sequence refuses
    /// every step until its last window has been fed and fenced.
    fn restore_window(
        &self,
        _model: &Self::Model,
        _sequence: &mut Self::Sequence,
        _window: TransferWindow,
        _src: &[u8],
    ) -> Result<(), i32> {
        Err(-1)
    }

    /// A fence after every window issued so far.
    fn transfer_fence(&self, _model: &Self::Model) -> Result<u64, i32> {
        Ok(0)
    }

    /// Whether `fence` has passed. Never blocks.
    fn transfer_passed(&self, _model: &Self::Model, _fence: u64) -> Result<bool, i32> {
        Ok(true)
    }

    /// Block until `fence` has passed.
    fn transfer_wait(&self, _model: &Self::Model, _fence: u64) -> Result<(), i32> {
        Ok(())
    }
}

/// A loaded model whose leaf handle is released exactly once on drop.
pub struct Model<L: StepLeaf> {
    leaf: Arc<L>,
    handle: Option<L::Model>,
}

impl<L: StepLeaf> Model<L> {
    /// Load the leaf model behind a safe, owning handle.
    pub fn load(leaf: Arc<L>) -> Result<Self, RuntimeError> {
        let handle = leaf.load_model().map_err(RuntimeError::Leaf)?;
        Ok(Self {
            leaf,
            handle: Some(handle),
        })
    }

    fn handle(&self) -> &L::Model {
        self.handle
            .as_ref()
            .expect("a live model always owns its leaf handle")
    }

    /// Read the loaded model's leaf statistics through the safe wrapper.
    pub fn stats(&self) -> Result<RuntimeStats, RuntimeError> {
        self.leaf.stats(self.handle()).map_err(RuntimeError::Leaf)
    }
}

impl<L: StepLeaf> Drop for Model<L> {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            self.leaf.release_model(handle);
        }
    }
}

struct LiveSequence<S> {
    handle: S,
    /// The tokens its decode rounds committed, anchors included: what it
    /// emitted, once the first round has committed the anchor its prefill
    /// emitted (#518).
    generated: u32,
}

/// What decides an encoder run's output, and so what two requests have to
/// share to share its result (GitHub #243).
///
/// Deliberately *not* [`ignis_core::identity::MediaKey`], which also carries
/// where the item sits in the prompt. Two siblings of a fan-out ask different
/// questions about one picture; a question that comes before the image moves
/// its placeholders. The encoder sees neither — it sees these bytes at this
/// grid — so these two fields are the identity and the offset is not.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct MediaEmbeddingKey {
    digest: [u8; 32],
    grid: [u32; 3],
}

impl From<&MediaItem> for MediaEmbeddingKey {
    fn from(item: &MediaItem) -> Self {
        Self {
            digest: item.content_digest,
            grid: [item.grid.t, item.grid.h, item.grid.w],
        }
    }
}

/// One encoded item the cache holds (GitHub #243).
struct CachedMedia<M> {
    handle: M,
    /// Requests whose current prefill chunk covers this item. Zero is an
    /// entry nobody is using *right now* — which is not an entry to drop,
    /// it is the whole point: the next question about the same picture is
    /// the one that finds it.
    holders: usize,
    /// The cache clock when the last holder let go, for LRU among unheld
    /// entries. Meaningless while `holders > 0`.
    released_at: u64,
    /// The item's merged columns, for the resident-bytes fact (GitHub #216).
    columns: u64,
}

/// The media embedding cache (GitHub #243): encoded items, kept past the
/// request that encoded them.
///
/// The miss this closes is a fan-out — N questions over one image. It cannot
/// be closed by reference counting alone, because the siblings never overlap:
/// exactly one request holds multi-tick prefill progress at a time
/// (`ignis_core::concrete`), and the embedding is given up at its item's last
/// placeholder, before the sibling's first chunk runs. So an entry outliving
/// its last holder *is* the mechanism, not a tuning knob on top of one.
///
/// Bounded by the leaf's pool and nothing here: this side never counts bytes
/// or pages. It asks the leaf to encode, and a leaf that answers
/// [`MEDIA_ENCODE_POOL_FULL`] gets an unheld entry released and the same
/// question again ([`RuntimeCompute::encode_into`]). Policy here, bytes
/// there.
struct MediaCache<M> {
    entries: HashMap<MediaEmbeddingKey, CachedMedia<M>>,
    /// What each request is holding. At most one entry per request: a prefill
    /// chunk covers at most one media item.
    held: HashMap<RequestId, MediaEmbeddingKey>,
    clock: u64,
}

impl<M> MediaCache<M> {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            held: HashMap::new(),
            clock: 0,
        }
    }

    /// Entries a request is prefilling against right now.
    fn live(&self) -> usize {
        self.entries.values().filter(|e| e.holders > 0).count()
    }

    /// Take a hold on `key` for `request`, which must be in `entries`.
    fn acquire(&mut self, request: RequestId, key: MediaEmbeddingKey) {
        if self.held.get(&request) == Some(&key) {
            return;
        }
        self.release(request);
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.holders += 1;
            self.held.insert(request, key);
        }
    }

    /// Drop `request`'s hold, if it has one. The entry stays.
    fn release(&mut self, request: RequestId) {
        let Some(key) = self.held.remove(&request) else {
            return;
        };
        self.clock += 1;
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.holders = entry.holders.saturating_sub(1);
            if entry.holders == 0 {
                entry.released_at = self.clock;
            }
        }
    }

    /// Give up the least recently released unheld entry, or `None` when
    /// every entry is held.
    fn evict_lru(&mut self) -> Option<M> {
        let victim = self
            .entries
            .iter()
            .filter(|(_, e)| e.holders == 0)
            .min_by_key(|(_, e)| e.released_at)
            .map(|(key, _)| *key)?;
        self.entries.remove(&victim).map(|e| e.handle)
    }
}

/// A request evicted to the host tier (P4-07, GitHub #125): its snapshot
/// blob and the decode progress it resumes from, held here (not in
/// `ignis_core::host::HostTier`, which is pure CPU bookkeeping) because
/// only this side ever touches real device state.
struct EvictedSequence<B> {
    buf: B,
    generated: u32,
}

/// Scheduler adapter over a loaded step-ABI model.
///
/// A request gains a sequence on its first prefill. The map is private, so a
/// caller cannot decode without a sequence or forget its leaf release.
pub struct RuntimeCompute<L: StepLeaf> {
    model: Arc<Model<L>>,
    eos: TokenId,
    sequences: Mutex<HashMap<RequestId, LiveSequence<L::Sequence>>>,
    /// Shared prefixes (P4-10, GitHub #126), keyed by the request whose
    /// prefill published each. Separate from `sequences` on purpose: a
    /// prefix outlives its publisher, so its handle cannot hang off the
    /// publisher's sequence.
    ///
    /// Keyed by the head's length too: one request may publish its system
    /// block and then a chained head over it (#187 x #188), and a claimant of
    /// the block must be handed the block.
    prefixes: Mutex<HashMap<(RequestId, u32), L::Prefix>>,
    /// Retained prompt checkpoints (GitHub #186, ADR 0029), keyed by the
    /// request that captured each. That request is long finished; its id is
    /// never reused, so it stays a valid name for the bytes it left behind —
    /// the same identity `prefixes` above is keyed by, and for the same
    /// reason: the scheduler has to be able to name a device-resident thing
    /// in a job.
    checkpoints: Mutex<HashMap<RequestId, L::Checkpoint>>,
    /// Requests currently suspended in the host tier (P4-07, GitHub #125):
    /// their snapshot blob, held here until [`Compute::restore`] or
    /// [`Compute::discard_snapshot`] consumes it.
    evicted: Mutex<HashMap<RequestId, EvictedSequence<L::SnapshotBuf>>>,
    /// Materialized retained checkpoints in pinned KV-RAM. Unlike live
    /// evictions these are non-consuming: every matching request restores
    /// from the same immutable blob.
    retained: Mutex<HashMap<RequestId, L::SnapshotBuf>>,
    /// Materialized retained prefixes in pinned KV-RAM (GitHub #190), named
    /// as `prefixes` is. Non-consuming too: a prefix brought back onto the
    /// device keeps its blob, so giving it up again copies nothing.
    spilled_prefixes: Mutex<HashMap<(RequestId, u32), L::SnapshotBuf>>,
    /// Encoded media items (GitHub #178, cached across requests by GitHub
    /// #243): held from an item's first covered chunk until the leaf's pool
    /// needs the room, so the next question about the same picture does not
    /// run the tower again.
    media: Mutex<MediaCache<L::Media>>,
    /// KV-disk (spec vram-budget/03): the store, its staging and its
    /// transfers, or `None` on a load without the tier.
    disk: Mutex<Option<disk_transfer::DiskTier<L>>>,
    /// Live moves through KV-RAM a window at a time (GitHub #309).
    kv_ram: Mutex<kv_ram_transfer::KvRamMoves<L>>,
    /// The windows a live move keeps on the link, each way (GitHub #309).
    pace: TransferPace,
    /// The probability of the token a **constrained decode** request has drawn and not
    /// yet emitted (GitHub #242), per request.
    ///
    /// This is the one-round lag, held on this side of the `Compute` seam
    /// because this is the only side that can hold it. The leaf draws a
    /// token at the end of one call and returns it at the start of the
    /// next, and its probability within the permitted set is computed from
    /// at most 32 logits that exist only at the moment of the draw. By the
    /// round that emits the token those logits are gone, so the number is
    /// carried across here — one `f32` per program in flight — rather than
    /// recomputed or reported a round early
    /// ([`ignis_core::scheduler::DecodeJob::permitted`]).
    drawn: Mutex<HashMap<RequestId, f32>>,
}

impl<L: StepLeaf> RuntimeCompute<L> {
    /// Build an adapter for `model`; the server obtains `eos` from artifact
    /// generation defaults when it wires the real leaf.
    pub fn new(model: Arc<Model<L>>, eos: TokenId) -> Self {
        Self {
            model,
            eos,
            sequences: Mutex::new(HashMap::new()),
            prefixes: Mutex::new(HashMap::new()),
            checkpoints: Mutex::new(HashMap::new()),
            evicted: Mutex::new(HashMap::new()),
            retained: Mutex::new(HashMap::new()),
            spilled_prefixes: Mutex::new(HashMap::new()),
            media: Mutex::new(MediaCache::new()),
            disk: Mutex::new(None),
            kv_ram: Mutex::new(kv_ram_transfer::KvRamMoves::new()),
            pace: TransferPace::default(),
            drawn: Mutex::new(HashMap::new()),
        }
    }

    /// This adapter with live moves paced at `pace` (GitHub #309) instead of
    /// [`TransferPace::default`], each window at least
    /// [`TransferPace::MIN_WINDOW_BYTES`].
    pub fn with_transfer_pace(mut self, pace: TransferPace) -> Self {
        self.pace = pace.clamped();
        self
    }

    /// The pace live moves run at.
    pub fn transfer_pace(&self) -> TransferPace {
        self.pace
    }

    /// A fence after a window `issued` on the transfer stream -- taken even
    /// after a refusal, since some of the window's copies may have gone out
    /// before one failed, and nothing they touch may be let go before they
    /// have landed. The fence, when one was taken, and whether the window
    /// and its fence both went out.
    fn fence_window(&self, issued: Result<(), i32>) -> (Option<u64>, Result<(), i32>) {
        let fence = self.model.leaf.transfer_fence(self.model.handle());
        (fence.as_ref().ok().copied(), issued.and(fence.map(|_| ())))
    }

    /// This adapter with the KV-disk tier (spec vram-budget/03): `store`
    /// for its files, `staging` for the device windows crossing PCIe
    /// ([`kv_disk::STAGING_WINDOWS`] of [`kv_disk::WINDOW_BYTES`], pinned in
    /// serving).
    pub fn with_kv_disk(self, store: kv_disk::DiskStore, staging: Vec<StagingWindow>) -> Self {
        *self.disk.lock().unwrap() = Some(disk_transfer::DiskTier::new(store, staging));
        self
    }

    /// Media embeddings a request is prefilling against right now (the
    /// CPU-stub observation point for their lifetime, GitHub #178).
    ///
    /// Not the cache's size: since GitHub #243 an embedding outlives the
    /// request that encoded it, and this counts holders, not residents. A
    /// fan-out still brings it back to zero — see [`Self::cached_media`] for
    /// what is left behind. The two are separate observations, rather than
    /// this one redefined, so that an assertion of `live_media() == 0` keeps
    /// its meaning.
    pub fn live_media(&self) -> usize {
        self.media.lock().unwrap().live()
    }

    /// Encoded items the cache holds, held or not (GitHub #243).
    pub fn cached_media(&self) -> usize {
        self.media.lock().unwrap().entries.len()
    }

    /// The merged columns the cache's entries occupy (GitHub #243) — the
    /// shape of what it costs, in the one unit both sides of the seam agree
    /// on. The bytes are the leaf's: a column is `hidden x 2`.
    pub fn cached_media_columns(&self) -> u64 {
        self.media.lock().unwrap().entries.values().map(|e| e.columns).sum()
    }

    fn release_media_handle(&self, media: L::Media) {
        self.model.leaf.release_media(self.model.handle(), media);
    }

    /// Drop `request`'s hold on its embedding, if it has one.
    ///
    /// The embedding stays cached (GitHub #243). A request finishing,
    /// failing or being evicted is exactly the moment a sibling asking the
    /// next question about the same picture is about to want it.
    fn release_media_of(&self, request: RequestId) {
        self.media.lock().unwrap().release(request);
    }

    /// Encode `item` under `key`, making room by releasing unheld entries
    /// until the leaf's pool takes it (GitHub #243).
    ///
    /// The eviction policy is here and the bytes are the leaf's: it answers
    /// [`MEDIA_ENCODE_POOL_FULL`] and this decides what to give up. The loop
    /// terminates because the load floors the pool at one envelope-wide item
    /// and a chunk covers one item, so releasing every unheld entry leaves
    /// room for the one item being prefilled right now. It cannot spin: each
    /// turn removes an entry, and a turn with nothing left to remove returns
    /// the refusal.
    fn encode_into(
        &self,
        media: &mut MediaCache<L::Media>,
        item: &MediaItem,
        key: MediaEmbeddingKey,
    ) -> Result<(), i32> {
        loop {
            match self.model.leaf.encode_media(self.model.handle(), item) {
                Ok(handle) => {
                    media.entries.insert(
                        key,
                        CachedMedia {
                            handle,
                            holders: 0,
                            released_at: media.clock,
                            columns: item.grid.vision_tokens(),
                        },
                    );
                    return Ok(());
                }
                Err(MEDIA_ENCODE_POOL_FULL) => match media.evict_lru() {
                    Some(handle) => self.release_media_handle(handle),
                    None => return Err(MEDIA_ENCODE_POOL_FULL),
                },
                Err(code) => return Err(code),
            }
        }
    }

    /// One chunk of a multimodal prompt (GitHub #178): encode the media item
    /// the chunk covers unless the cache already holds it, prefill the span
    /// at its three-axis positions with the item's columns, and let the
    /// embedding go once the chunk covered its last placeholder.
    ///
    /// "Let go" is a hold, not a free, since GitHub #243: the entry stays in
    /// the cache for the next request that names the same picture, and only
    /// the leaf's pool running out takes it away.
    ///
    /// Returns the microseconds the encode took (GitHub #192), 0 when this
    /// chunk encoded nothing — which is now the common case in a fan-out, and
    /// exactly what acceptance 1 reads. The same clock read
    /// `ConcreteScheduler` takes around `evict`, and taken unconditionally,
    /// so this path never varies with what an operator turned on.
    fn prefill_multimodal_job(
        &self,
        sequence: &mut L::Sequence,
        media: &mut MediaCache<L::Media>,
        job: &PrefillJob,
        multimodal: &Multimodal,
        keeps_draw: bool,
        redirect: Option<&mut DrawRedirect<'_>>,
        out_logits: Option<&mut [f32]>,
        attention: Option<&mut AttentionRead>,
    ) -> Result<(u64, SpanDrawn), i32> {
        let (start, len) = (job.start_position, job.tokens.len() as u32);
        let chunk = multimodal.chunk_media(start, len);
        let mut encode_micros = 0;
        let mut held = None;
        if let Some(chunk) = &chunk {
            let item = &multimodal.media[chunk.item];
            let key = MediaEmbeddingKey::from(item);
            if !media.entries.contains_key(&key) {
                let _span = tracing::debug_span!(
                    "ignis.media.encode",
                    request_id = job.request,
                    item = chunk.item,
                    vision_tokens = item.grid.vision_tokens(),
                )
                .entered();
                let started = std::time::Instant::now();
                // A hold this request already has is not in the way: the
                // cache takes the new one only after dropping the old, and
                // an eviction inside the encode may need the old one's room.
                media.release(job.request);
                self.encode_into(media, item, key)?;
                encode_micros = started.elapsed().as_micros() as u64;
            }
            media.acquire(job.request, key);
            held = Some(key);
        }
        let positions = multimodal.span_positions(start as usize, len as usize);
        let span_media = chunk.as_ref().map(|chunk| SpanMedia {
            embedding: &media.entries[&held.expect("a covered chunk took a hold")].handle,
            first_column: chunk.first_column,
            scatter_indices: &chunk.scatter_indices,
        });
        let permitted = job.permitted.clone().unwrap_or_else(|| Vec::new().into());
        let drawn = self.model.leaf.prefill_multimodal(
            self.model.handle(),
            sequence,
            &job.tokens,
            start,
            job.drafter_floor,
            job.next_prompt_token,
            keeps_draw,
            job.checked,
            job.params,
            &permitted,
            redirect,
            MultimodalSpan {
                positions: &positions,
                rope_delta: multimodal.rope_delta,
                media: span_media,
                previous: multimodal.axes_before(start as usize),
            },
            out_logits,
            attention,
        )?;
        if chunk.is_some_and(|chunk| chunk.completes_item) {
            media.release(job.request);
        }
        Ok((encode_micros, drawn))
    }

    /// Number of live leaf sequences (the CPU-stub observation point).
    pub fn live_sequences(&self) -> usize {
        self.sequences.lock().unwrap().len()
    }

    /// Number of shared prefixes this adapter holds a handle on (P4-10,
    /// GitHub #126) — the CPU-stub observation point for prefix lifetime.
    pub fn live_prefixes(&self) -> usize {
        self.prefixes.lock().unwrap().len()
    }

    /// Number of retained prompt checkpoints this adapter holds a handle on
    /// (GitHub #186) — the CPU-stub observation point for checkpoint
    /// lifetime, and the count a leaked device image would show up in.
    pub fn live_checkpoints(&self) -> usize {
        self.checkpoints.lock().unwrap().len()
    }

    /// Number of non-consuming materialized checkpoint blobs in KV-RAM.
    pub fn retained_checkpoints(&self) -> usize {
        self.retained.lock().unwrap().len()
    }

    /// Number of retained prefix blobs in KV-RAM (GitHub #190).
    pub fn spilled_prefixes(&self) -> usize {
        self.spilled_prefixes.lock().unwrap().len()
    }

    /// Number of requests currently suspended in the host tier (the
    /// CPU-stub observation point for eviction round trips).
    pub fn evicted_sequences(&self) -> usize {
        self.evicted.lock().unwrap().len()
    }

    fn release_sequence(&self, sequence: L::Sequence) {
        self.model
            .leaf
            .release_sequence(self.model.handle(), sequence);
    }

    fn release_prefix_handle(&self, prefix: L::Prefix) {
        self.model.leaf.release_prefix(self.model.handle(), prefix);
    }
}

impl<L: StepLeaf> RuntimeCompute<L> {
    /// One decode round over `jobs` ([`Compute::decode_step`]), with the
    /// host's cut of every checked lane's verified run when `cut` is given
    /// ([`Compute::decode_step_cut`], GitHub #590). Without it the round is
    /// the one it always was.
    fn decode_round(
        &self,
        jobs: &[DecodeJob],
        cut: Option<&mut dyn FnMut(usize, &[PendingToken]) -> usize>,
    ) -> Result<Vec<DecodeOutcome>, ComputeError> {
        // The load's own lanes (GitHub #336), which the scheduler never
        // batches past and the leaf refuses past too.
        if jobs.len() > self.model.leaf.decode_lanes() as usize {
            return Err(ComputeError::Kernel(-1));
        }
        let mut sequences = self.sequences.lock().unwrap();
        let mut batch: Vec<(DecodeJob, LiveSequence<L::Sequence>)> = Vec::with_capacity(jobs.len());
        for job in jobs {
            let Some(sequence) = sequences.remove(&job.request) else {
                for (job, sequence) in batch {
                    sequences.insert(job.request, sequence);
                }
                return Err(ComputeError::Kernel(-1));
            };
            batch.push((job.clone(), sequence));
        }

        // `None` until filled below; every index is either already-finished
        // (a prior round's `max_tokens`, `Length`), gets a fresh run, or
        // finishes this round (EOS, `Stop`) — so every slot is set once.
        let mut outcomes: Vec<Option<DecodeOutcome>> = vec![None; jobs.len()];
        let mut active = vec![false; jobs.len()];
        for (index, (job, sequence)) in batch.iter().enumerate() {
            if job
                .params
                .max_tokens
                .is_some_and(|max| sequence.generated >= max)
            {
                outcomes[index] = Some(DecodeOutcome::finished(FinishReason::Length));
            } else {
                active[index] = true;
            }
        }
        // P5-06 (GitHub #154): the leaf cuts each lane's run at its budget
        // and at the EOS, so the sequence never commits past the text its
        // request emits.
        let eos = [self.eos];
        // GitHub #242: cloned out of `batch` before the lanes borrow it,
        // because the handles below take it mutably. An `Option<Arc>` clone
        // is a refcount bump for a constrained lane and nothing at all for
        // any other — an ordinary round allocates no more than it did before
        // this ticket, which is the bar for anything on this path.
        let permitted: Vec<Option<ignis_core::constrained::PermittedSet>> = batch
            .iter()
            .map(|(job, _)| job.permitted.clone())
            .collect();
        let decoded = {
            let lanes: Vec<DecodeLane<'_>> = batch
                .iter()
                .enumerate()
                .filter(|(index, _)| active[*index])
                .map(|(index, (job, sequence))| DecodeLane {
                    params: job.params,
                    // #518: an anchor the prefill emitted is committed but not
                    // counted in the request's remaining budget, and not yet
                    // in `generated`, which counts what rounds committed.
                    remaining_tokens: {
                        let remaining = job.remaining_tokens.saturating_add(u32::from(job.anchor_emitted));
                        job.params
                            .max_tokens
                            .map_or(remaining, |max| remaining.min(max.saturating_sub(sequence.generated)))
                            .max(1)
                    },
                    stop_ids: if job.params.ignore_eos { &[] } else { &eos },
                    permitted: permitted[index].as_deref().unwrap_or(&[]),
                    // GitHub #315: no stop id, nothing to redirect.
                    reasoning_close: job.reasoning_close.filter(|_| !job.params.ignore_eos),
                    checked: job.checked,
                })
                .collect();
            let mut handles: Vec<&mut L::Sequence> = batch
                .iter_mut()
                .enumerate()
                .filter(|(index, _)| active[*index])
                .map(|(_, (_, sequence))| &mut sequence.handle)
                .collect();
            // Every job was already capped: nothing for the leaf to run, and
            // it refuses an empty batch.
            if lanes.is_empty() {
                Ok(Vec::new())
            } else {
                match cut {
                    None => self.model.leaf.decode(self.model.handle(), &mut handles, &lanes),
                    // GitHub #590: the leaf shows a checked lane's run by its
                    // lane; the scheduler reads it by its job, each token as
                    // it checks a draw -- the lane's stop id as a stop.
                    Some(cut) => {
                        let job_of: Vec<usize> = (0..active.len()).filter(|&index| active[index]).collect();
                        let mut shown: Vec<PendingToken> = Vec::new();
                        let mut leaf_cut = |lane: usize, run: &[TokenId]| -> usize {
                            shown.clear();
                            shown.extend(run.iter().map(|&token| match lanes[lane].stop_ids.contains(&token) {
                                true => PendingToken::Stop,
                                false => PendingToken::Token(token),
                            }));
                            cut(job_of[lane], &shown)
                        };
                        self.model.leaf.decode_cut(self.model.handle(), &mut handles, &lanes, &mut leaf_cut)
                    }
                }
            }
        };
        let decoded = match decoded {
            Ok(runs)
                if runs.len() == active.iter().filter(|&&active| active).count()
                    && runs.iter().all(|run| !run.tokens.is_empty()) =>
            {
                runs
            }
            Ok(_) => {
                for (job, sequence) in batch {
                    sequences.insert(job.request, sequence);
                }
                return Err(ComputeError::Kernel(-1));
            }
            Err(code) => {
                for (job, sequence) in batch {
                    sequences.insert(job.request, sequence);
                }
                return Err(RuntimeError::Leaf(code).into());
            }
        };
        // GitHub #996: a round that emits its draw sends the leaf's pending
        // token. A leaf that names none for such a lane lost the draw: its
        // fault, reported with the batch put back as above, never a token
        // the reply silently goes without.
        let pending: Vec<Option<TokenId>> = batch
            .iter()
            .enumerate()
            .map(|(index, (job, sequence))| match active[index] && job.emits_draw {
                true => self.model.leaf.pending_token(&sequence.handle),
                false => None,
            })
            .collect();
        let lost = batch.iter().enumerate().any(|(index, (job, _))| active[index] && job.emits_draw && pending[index].is_none());
        if lost {
            for (job, sequence) in batch {
                sequences.insert(job.request, sequence);
            }
            return Err(ComputeError::Kernel(-1));
        }

        let mut decoded = decoded.into_iter();
        let mut released = Vec::new();
        // GitHub #242: taken once for the whole round rather than per lane.
        // The map is empty unless a constrained run is in flight, and this
        // is the decode path — one uncontended lock per round is a cost an
        // ordinary round can carry; eight of them would be a cost this
        // ticket added to every request the engine serves.
        let mut drawn_probabilities = self.drawn.lock().unwrap();
        for (index, (job, mut sequence)) in batch.into_iter().enumerate() {
            if !active[index] {
                released.push(sequence);
                continue;
            }
            let LaneRun {
                mut tokens,
                spec,
                drawn_probability,
                redirected,
            } = decoded.next().expect("decoded result length was checked");
            // GitHub #242 — the one-round lag, closed here. The round
            // returns the token drawn *last* time, so its probability is the
            // one held from then; what this round drew is held for the next.
            // A lane that drew unconstrained leaves nothing behind, so the
            // entry disappears on the round after a run's last set and
            // never outlives the request.
            let mut probabilities = match drawn_probabilities.is_empty() {
                true => Vec::new(),
                false => match drawn_probabilities.remove(&job.request) {
                    Some(probability) => vec![probability],
                    None => Vec::new(),
                },
            };
            // GitHub #996: a draw that leaves with its round takes its
            // probability with it.
            if let Some(probability) = drawn_probability.filter(|_| !job.emits_draw) {
                drawn_probabilities.insert(job.request, probability);
            }
            // A lane handed a set runs a plain round, one token. The round
            // after a run's last set carries none and may commit a
            // speculative run — every forced tool-call opening ends so
            // (GitHub #286), as the thinking budget's close does — and the
            // probability held is its first token's, the one drawn under
            // the set.
            debug_assert!(
                job.permitted.is_none() || tokens.len() <= 1,
                "a lane handed a permitted set commits one token"
            );
            // #518: the run's anchor left with the prefill; the sequence
            // committed it all the same.
            let anchor = u32::from(job.anchor_emitted);
            if job.anchor_emitted {
                tokens.remove(0);
            }
            // GitHub #996: a constrained decode's draw leaves with the round
            // that drew it, after the anchor, as a prompt's last job sends
            // its pending token (#518); the sequence commits it as the next
            // round's anchor, so `generated` does not count it yet.
            let committed = tokens.len() as u32;
            if let Some(token) = pending[index] {
                tokens.push(token);
                probabilities.extend(drawn_probability);
            }
            let eos_at = (!job.params.ignore_eos)
                .then(|| tokens.iter().position(|&token| token == self.eos))
                .flatten();
            let outcome = match eos_at {
                // The EOS itself is never emitted.
                Some(at) => {
                    tokens.truncate(at);
                    if job.emits_draw {
                        probabilities.truncate(at);
                    }
                    released.push(sequence);
                    DecodeOutcome::run_then_finished(tokens, FinishReason::Stop)
                }
                None => {
                    sequence.generated = sequence.generated.saturating_add(committed + anchor);
                    // GitHub #587: a checked lane's pending token, as the
                    // leaf holds it -- the EOS by name, which the next
                    // round would end the request on.
                    let pending = match job.checked {
                        true => self.model.leaf.pending_token(&sequence.handle).map(|token| {
                            match token == self.eos && !job.params.ignore_eos {
                                true => PendingToken::Stop,
                                false => PendingToken::Token(token),
                            }
                        }),
                        false => None,
                    };
                    sequences.insert(job.request, sequence);
                    DecodeOutcome { pending, ..DecodeOutcome::run(tokens) }
                }
            };
            outcomes[index] = Some(DecodeOutcome {
                spec,
                probabilities,
                // GitHub #315: the leaf's lag, which the scheduler holds -- the
                // redirected `</think>` is the next round's first token.
                reasoning_redirected: redirected,
                ..outcome
            });
        }
        drop(drawn_probabilities);
        drop(sequences);
        for sequence in released {
            self.release_sequence(sequence.handle);
        }
        Ok(outcomes
            .into_iter()
            .map(|o| o.expect("every job index is filled by one of the branches above"))
            .collect())
    }
}

impl<L: StepLeaf> Compute for RuntimeCompute<L> {
    fn prefill_step(&self, jobs: &[PrefillJob]) -> Result<Vec<PrefillOutcome>, ComputeError> {
        self.prefill_step_next(jobs, &[])
    }

    fn prefill_step_next(&self, jobs: &[PrefillJob], next_spans: &[u32]) -> Result<Vec<PrefillOutcome>, ComputeError> {
        let mut outcomes = PrefillOutcome::nothing_encoded(jobs.len());
        let mut sequences = self.sequences.lock().unwrap();
        let mut prefixes = self.prefixes.lock().unwrap();
        let mut checkpoints = self.checkpoints.lock().unwrap();
        let retained = self.retained.lock().unwrap();
        let mut media = self.media.lock().unwrap();
        // Requests whose chunk lands on the prefix they publish. Collected
        // here and published after every job has warmed, so a later job's
        // failure cannot leave a published prefix behind with no sequence
        // and no scheduler entry to release it. Deferring is safe because a
        // job only ever touches its own sequence: nothing else in this batch
        // can move the publisher's state off the boundary.
        let mut to_publish: Vec<(RequestId, RetainedAt)> = Vec::new();
        // GitHub #186: and the ones whose chunk lands on their generation
        // opener. Deferred for the same reason, and taken *after* the
        // publishes: a checkpoint stands on the shared prefix below it, which
        // for a page-aligned opener is published in this very call.
        let mut to_capture: Vec<(RequestId, RetainedAt, usize)> = Vec::new();
        // Core retries a failed *batch*, not only the job that failed, so any
        // failure below returns every sequence in the batch to zero state --
        // otherwise the retry would prefill an already-warmed span twice.
        // Only a job that builds its sequence is retried at all; a request
        // whose job was partway through its prompt ends instead (GitHub
        // #296, `PrefillJob::builds_its_sequence`).
        macro_rules! unwind {
            ($err:expr) => {{
                let released: Vec<_> = jobs
                    .iter()
                    .filter_map(|job| sequences.remove(&job.request))
                    .collect();
                let unpublished: Vec<_> = jobs
                    .iter()
                    .filter_map(|job| {
                        job.publish_prefix
                            .and_then(|publish| prefixes.remove(&(job.request, publish.tokens)))
                    })
                    .collect();
                // GitHub #178: every job in the batch gives its embedding
                // back. GitHub #243: gives back its *hold* — the encode
                // succeeded, the item has not changed, and the retry that
                // follows finds it in the cache instead of running the tower
                // a second time.
                for job in jobs {
                    media.release(job.request);
                }
                drop(media);
                drop(prefixes);
                drop(sequences);
                for sequence in released {
                    self.release_sequence(sequence.handle);
                }
                for prefix in unpublished {
                    self.release_prefix_handle(prefix);
                }
                return Err($err);
            }};
        }
        for (index, job) in jobs.iter().enumerate() {
            if !sequences.contains_key(&job.request) {
                // A claimant is allocated *against* the prefix: its leading
                // KV pages are the publisher's own, shared in place, and its
                // mutable state is cloned device-to-device (P4-10, GitHub
                // #126). Allocating it normally and then prefilling from
                // `start_position` would leave those leading pages zeroed —
                // the sequence would attend over history it does not have.
                // GitHub #186: a checkpoint claimant is the same idea one
                // step further — the whole pages below the generation opener
                // shared in place, the mutable state *and* the partial page
                // the opener ends inside copied, so the sequence stands at
                // the opener rather than at a page boundary.
                let allocated = match (&job.checkpoint, &job.shared_prefix) {
                    (Some(claim), _) if claim.source == ignis_core::checkpoint::ReuseSource::Device => {
                        match checkpoints.get(&claim.publisher) {
                            Some(checkpoint) => self
                                .model
                                .leaf
                                .allocate_sequence_from_checkpoint(
                                    self.model.handle(),
                                    job.context_tokens,
                                    checkpoint,
                                )
                                .map(|(handle, micros)| {
                                    outcomes[index].restore_micros = micros;
                                    handle
                                }),
                            None => Err(-1),
                        }
                    }
                    // GitHub #190: a KV-RAM claim restores the materialized
                    // blob into a fresh sequence, and leaves the blob in place.
                    (Some(claim), _) => match retained.get(&claim.publisher) {
                        Some(blob) => {
                            let started = std::time::Instant::now();
                            self.model
                                .leaf
                                .allocate_sequence(self.model.handle(), job.context_tokens)
                                .and_then(|mut handle| {
                                    match self.model.leaf.restore_sequence(
                                        self.model.handle(),
                                        &mut handle,
                                        blob.as_ref(),
                                    ) {
                                        Ok(()) => {
                                            outcomes[index].restore_micros =
                                                started.elapsed().as_micros() as u64;
                                            Ok(handle)
                                        }
                                        Err(code) => {
                                            self.model
                                                .leaf
                                                .release_sequence(self.model.handle(), handle);
                                            Err(code)
                                        }
                                    }
                                })
                        }
                        None => Err(-1),
                    },
                    (None, Some(claim)) => match prefixes.get(&(claim.publisher, claim.tokens)) {
                        Some(prefix) => self.model.leaf.allocate_sequence_shared(
                            self.model.handle(),
                            job.context_tokens,
                            prefix,
                        ),
                        // The scheduler holds a claim on an entry this
                        // adapter has no handle for. Nothing correct can be
                        // built from that, and prefilling the tail alone
                        // would answer from a hole, so it fails loudly.
                        None => Err(-1),
                    },
                    (None, None) => self
                        .model
                        .leaf
                        .allocate_sequence(self.model.handle(), job.context_tokens),
                };
                let handle = match allocated {
                    Ok(handle) => handle,
                    Err(code) => unwind!(RuntimeError::Leaf(code).into()),
                };
                sequences.insert(
                    job.request,
                    LiveSequence {
                        handle,
                        generated: 0,
                    },
                );
            }
            let sequence = sequences
                .get_mut(&job.request)
                .expect("sequence was inserted or already existed");
            // A full-prompt match carries no tail: the claim already put the
            // sequence where its prompt ends, with the pending token the
            // entry carried, so there is nothing left to warm. True of a
            // shared prefix, whose image is the publisher's state at the
            // prefix's end, and of a prompt checkpoint (GitHub #186), whose
            // progress section carries the pending token the capturing
            // sequence had at its opener.
            // GitHub #242: a constrained decode's first token's probability
            // within its set, drawn by the span below.
            let mut first_probability = None;
            if !job.tokens.is_empty() {
                // GitHub #237: the full-vocabulary buffer, allocated only
                // for a job that asked to read one out — every other job
                // pays nothing, not an allocation and not a gather. It is
                // one f32 per output-head column (248,320 of them on the
                // 27B) and it dies at the end of this iteration: what
                // crosses the `Compute` seam is the gather below.
                let mut logits = job
                    .readout
                    .as_ref()
                    .map(|_| vec![0f32; self.model.leaf.vocab(self.model.handle()) as usize]);
                // GitHub #260: the attention readout's score slots, likewise
                // only for a job that asked — one f32 per key of its span,
                // and (GitHub #275) a row per head of a set read in rows. A
                // text job reads one as an image job does.
                let mut attention = job.attention.as_ref().map(AttentionRead::new);
                // GitHub #315: the request's first token (#518), redirected
                // from the EOS while the request's reasoning block is open.
                // `ignore_eos` has no stop id, so nothing to redirect.
                let eos = [self.eos];
                let mut redirect = job
                    .reasoning_close
                    .filter(|_| !job.params.ignore_eos)
                    .map(|close_id| DrawRedirect {
                        close_id,
                        stop_ids: &eos,
                        redirected: false,
                    });
                // GitHub #519, #520: the leaf draws only where the draw is
                // read -- the prompt's last job, and a job whose state a
                // prefix or a prompt checkpoint retains: the image carries its
                // pending token, which a claimant matching the whole of it
                // emits as its first token (the empty-tail branch above). The
                // retained job still gets its next prompt token, which
                // Flash-Next's MTP entry at its last position is built from.
                let keeps_draw = job.keeps_draw();
                // GitHub #951: the span the scheduler names after this one.
                self.model.leaf.next_span(&mut sequence.handle, next_spans.get(index).copied().unwrap_or(0));
                let warmed = match &job.multimodal {
                    None => self
                        .model
                        .leaf
                        .prefill(
                            self.model.handle(),
                            &mut sequence.handle,
                            &job.tokens,
                            job.start_position,
                            job.drafter_floor,
                            job.next_prompt_token,
                            keeps_draw,
                            job.checked,
                            job.params,
                            // GitHub #242: the set this chunk's own draw is
                            // restricted to, borrowed and not cloned — every
                            // chunk that is not a constrained run's last
                            // passes an empty slice and allocates nothing.
                            job.permitted.as_deref().unwrap_or(&[]),
                            redirect.as_mut(),
                            logits.as_deref_mut(),
                            attention.as_mut(),
                        )
                        .map(|drawn| (0, drawn)),
                    Some(multimodal) => self.prefill_multimodal_job(
                        &mut sequence.handle,
                        &mut media,
                        job,
                        multimodal,
                        keeps_draw,
                        redirect.as_mut(),
                        logits.as_deref_mut(),
                        attention.as_mut(),
                    ),
                };
                outcomes[index].reasoning_redirected = redirect.is_some_and(|r| r.redirected);
                match warmed {
                    Ok((encode_micros, drawn)) => {
                        outcomes[index].encode_micros = encode_micros;
                        // The first token of a run's run was just drawn
                        // here, and this is the only place its probability
                        // exists: it leaves with the token (#518).
                        if job.permitted.is_some() {
                            first_probability = Some(drawn.probability);
                            // GitHub #1001: and so does its "no value"'s share.
                            outcomes[index].measured = drawn.measured;
                        }
                    }
                    Err(code) => unwind!(RuntimeError::Leaf(code).into()),
                }
                if let (Some(answers), Some(logits)) = (&job.readout, &logits) {
                    outcomes[index].readout = Some(Readout::gather(logits, answers));
                }
                // Only what the leaf says it read crosses the seam. An
                // unread readout leaves the outcome's `None`, the chunk
                // itself stands, and the scheduler fails the question.
                if let Some(read) = attention {
                    match read.read {
                        true => outcomes[index].attention = Some(read.into_scores()),
                        false => {
                            // hotpath-lint-allow: failure-only path (a head point the leaf could not read), reviewed exception (GitHub #260).
                            tracing::error!(
                                name: "ignis.runtime.attention_unread",
                                request_id = job.request,
                                start_position = job.start_position,
                                chunk_tokens = job.tokens.len(),
                                "the leaf could not read the keys this attention readout names"
                            );
                        }
                    }
                }
            } else if job.readout.is_some() || job.attention.is_some() {
                // A chunk with nothing to prefill runs no forward pass, so
                // there are no logits at this position to read — an exact
                // repeat of a decision, whose reuse claim covered its whole
                // prompt, is the way to get here (GitHub #238 trims such a
                // claim by one token for exactly this reason). Failing
                // loudly rather than returning `None`: a readout that
                // silently did not happen is a decision answered by
                // whatever the caller does with an absent answer.
                // hotpath-lint-allow: failure-only path (the batch returns `Err` on the next line), reviewed exception (GitHub #237).
                tracing::error!(
                    name: "ignis.runtime.readout_without_tokens",
                    request_id = job.request,
                    start_position = job.start_position,
                    "a readout job whose chunk carries no tokens runs no forward pass"
                );
                unwind!(RuntimeError::Leaf(ignis_core::scheduler::READOUT_WITHOUT_TOKENS).into());
            }
            // #518: the prompt's last job emits the sequence's pending token,
            // drawn by its span or carried by the claim a full-prompt match
            // stood on. An EOS ends the request unemitted, as in a round's run.
            if job.next_prompt_token.is_none() {
                match (self.model.leaf.pending_token(&sequence.handle), first_probability) {
                    (Some(token), _) if token == self.eos && !job.params.ignore_eos => {
                        outcomes[index].emitted = Some(DecodeOutcome::finished(FinishReason::Stop));
                    }
                    (Some(token), Some(probability)) => {
                        outcomes[index].emitted = Some(DecodeOutcome::constrained_run(vec![token], vec![probability]));
                    }
                    (Some(token), None) => outcomes[index].emitted = Some(DecodeOutcome::token(token)),
                    // A leaf that reports none emits nothing here: its first
                    // round returns the token, and the probability is held
                    // for that round.
                    (None, Some(probability)) => {
                        self.drawn.lock().unwrap().insert(job.request, probability);
                    }
                    (None, None) => {}
                }
            }
            if let Some(publish) = job.publish_prefix {
                to_publish.push((job.request, publish));
            }
            if let Some(capture) = job.capture_checkpoint {
                to_capture.push((job.request, capture, index));
            }
        }
        // The publisher stands exactly on its prefix now, and the next chunk
        // it is dealt would move it off -- which is why the boundary is the
        // scheduler's decision and the publish is the last thing this call
        // does with the sequence.
        for (request, publish) in to_publish {
            let sequence = sequences
                .get_mut(&request)
                .expect("the publishing request's sequence was built above");
            match self.model.leaf.publish_prefix(
                self.model.handle(),
                &mut sequence.handle,
                publish.tokens,
                publish.slot,
            ) {
                Ok(prefix) => {
                    prefixes.insert((request, publish.tokens), prefix);
                }
                Err(code) => unwind!(RuntimeError::Leaf(code).into()),
            }
        }
        // GitHub #186 — the prompt checkpoints, last of all, and **never a
        // reason to fail the batch**. A capture is a bet on a request that
        // may never come; the request that paid for the chunk gets its chunk
        // either way, and the scheduler is told what actually happened so its
        // ledger and the device cannot disagree about what exists. The leaf
        // leaves the sequence untouched on a refusal, so there is nothing to
        // unwind.
        for (request, capture, index) in to_capture {
            let sequence = sequences
                .get_mut(&request)
                .expect("the capturing request's sequence was built above");
            match self.model.leaf.capture_checkpoint(
                self.model.handle(),
                &mut sequence.handle,
                capture.tokens,
                capture.slot,
            ) {
                Ok(checkpoint) => {
                    outcomes[index].checkpoint_captured = true;
                    outcomes[index].checkpoint_lent_pages =
                        self.model.leaf.checkpoint_lent_pages(&sequence.handle, &checkpoint);
                    if let Some(stale) = checkpoints.insert(request, checkpoint) {
                        // Unreachable: the scheduler captures at most one
                        // checkpoint per request. Released rather than
                        // dropped silently if that ever stops being true.
                        drop(stale);
                    }
                }
                Err(_) => outcomes[index].checkpoint_captured = false,
            }
        }
        Ok(outcomes)
    }

    fn blob_identity(&self) -> BlobIdentity {
        self.model.leaf.blob_identity()
    }

    fn release_checkpoint(&self, publisher: RequestId) {
        let checkpoint = self.checkpoints.lock().unwrap().remove(&publisher);
        if let Some(checkpoint) = checkpoint {
            self.model
                .leaf
                .release_checkpoint(self.model.handle(), checkpoint);
        }
        self.retained.lock().unwrap().remove(&publisher);
    }

    fn checkpoint_snapshot_size(&self, publisher: RequestId) -> Result<u64, ComputeError> {
        let checkpoints = self.checkpoints.lock().unwrap();
        let checkpoint = checkpoints.get(&publisher).ok_or(ComputeError::Kernel(-1))?;
        self.model
            .leaf
            .checkpoint_snapshot_bytes(self.model.handle(), checkpoint)
            .map_err(|code| RuntimeError::Leaf(code).into())
    }

    fn spill_checkpoint(&self, publisher: RequestId) -> Result<u64, ComputeError> {
        let mut checkpoints = self.checkpoints.lock().unwrap();
        let checkpoint = checkpoints.get(&publisher).ok_or(ComputeError::Kernel(-1))?;
        // Every step before the release leaves the device image where it was,
        // so a failed spill is one the caller can still discard normally.
        let leaf = &self.model.leaf;
        let buf = leaf
            .checkpoint_snapshot_bytes(self.model.handle(), checkpoint)
            .and_then(|bytes| Ok((bytes, leaf.alloc_snapshot_buf(bytes)?)))
            .and_then(|(bytes, mut buf)| {
                leaf.checkpoint_snapshot_into(self.model.handle(), checkpoint, buf.as_mut())?;
                Ok((bytes, buf))
            });
        let (bytes, buf) = buf.map_err(RuntimeError::Leaf)?;
        let checkpoint = checkpoints.remove(&publisher).expect("looked up above");
        leaf.release_checkpoint(self.model.handle(), checkpoint);
        drop(checkpoints);
        self.retained.lock().unwrap().insert(publisher, buf);
        Ok(bytes)
    }

    fn prefix_snapshot_size(&self, publisher: RequestId, tokens: u32) -> Result<u64, ComputeError> {
        let prefixes = self.prefixes.lock().unwrap();
        let prefix = prefixes.get(&(publisher, tokens)).ok_or(ComputeError::Kernel(-1))?;
        self.model
            .leaf
            .prefix_snapshot_bytes(self.model.handle(), prefix)
            .map_err(|code| RuntimeError::Leaf(code).into())
    }

    fn spill_prefix(&self, publisher: RequestId, tokens: u32) -> Result<u64, ComputeError> {
        let prefixes = self.prefixes.lock().unwrap();
        let prefix = prefixes.get(&(publisher, tokens)).ok_or(ComputeError::Kernel(-1))?;
        let leaf = &self.model.leaf;
        let (bytes, buf) = leaf
            .prefix_snapshot_bytes(self.model.handle(), prefix)
            .and_then(|bytes| Ok((bytes, leaf.alloc_snapshot_buf(bytes)?)))
            .and_then(|(bytes, mut buf)| {
                leaf.prefix_snapshot_into(self.model.handle(), prefix, buf.as_mut())?;
                Ok((bytes, buf))
            })
            .map_err(RuntimeError::Leaf)?;
        drop(prefixes);
        self.spilled_prefixes.lock().unwrap().insert((publisher, tokens), buf);
        Ok(bytes)
    }

    fn restore_prefix(&self, publisher: RequestId, tokens: u32, slot: u32) -> Result<u64, ComputeError> {
        let key = (publisher, tokens);
        let spilled = self.spilled_prefixes.lock().unwrap();
        let blob = spilled.get(&key).ok_or(ComputeError::Kernel(-1))?;
        let mut prefixes = self.prefixes.lock().unwrap();
        if prefixes.contains_key(&key) {
            return Err(ComputeError::Kernel(-1));
        }
        let leaf = &self.model.leaf;
        let started = std::time::Instant::now();
        // A carrier sequence one page longer than the head, so publishing
        // leaves it a page of its own; it goes as soon as the prefix exists,
        // and the prefix keeps the pages.
        let mut carrier = leaf
            .allocate_sequence(self.model.handle(), tokens + KV_PAGE_TOKENS)
            .map_err(RuntimeError::Leaf)?;
        let published = leaf
            .restore_sequence(self.model.handle(), &mut carrier, blob.as_ref())
            .and_then(|()| leaf.publish_prefix(self.model.handle(), &mut carrier, tokens, slot));
        leaf.release_sequence(self.model.handle(), carrier);
        let prefix = published.map_err(RuntimeError::Leaf)?;
        prefixes.insert(key, prefix);
        Ok(started.elapsed().as_micros() as u64)
    }

    fn discard_spilled_prefix(&self, publisher: RequestId, tokens: u32) {
        self.spilled_prefixes.lock().unwrap().remove(&(publisher, tokens));
    }

    fn decode_step(&self, jobs: &[DecodeJob]) -> Result<Vec<DecodeOutcome>, ComputeError> {
        self.decode_round(jobs, None)
    }

    // GitHub #590 (spec #287): a checked lane keeps speculation, its verified
    // run cut where the scheduler's grammar says.
    fn decode_step_cut(
        &self,
        jobs: &[DecodeJob],
        cut: &mut ignis_core::scheduler::HostCut<'_>,
    ) -> Result<Vec<DecodeOutcome>, ComputeError> {
        self.decode_round(jobs, Some(cut))
    }

    // GitHub #586 (spec #287): the leaf repairs the request's own sequence.
    fn repair(&self, job: &RepairJob) -> Result<TokenId, ComputeError> {
        let mut sequences = self.sequences.lock().unwrap();
        let Some(sequence) = sequences.get_mut(&job.request) else {
            return Err(ComputeError::Kernel(-1));
        };
        let token = self
            .model
            .leaf
            .repair(self.model.handle(), &mut sequence.handle, job.params, &job.permitted)
            .map_err(RuntimeError::Leaf)?;
        drop(sequences);
        // GitHub #242: a probability held for the draw belongs to a token the
        // repair replaced; the token that is waiting now has none.
        self.drawn.lock().unwrap().remove(&job.request);
        Ok(token)
    }

    fn release(&self, request: RequestId) {
        // GitHub #178: a request completed or cancelled mid-item lets its
        // item's embedding go with its sequence. GitHub #243: lets its
        // *hold* go — the picture it was asked about is very often the
        // picture the next request is about.
        self.release_media_of(request);
        // GitHub #242: and a constrained decode cancelled mid-run leaves a draw nobody
        // will ever emit. One `f32`, but the id is never reused, so an entry
        // left here would be leaked for the life of the process.
        self.drawn.lock().unwrap().remove(&request);
        let sequence = self.sequences.lock().unwrap().remove(&request);
        if let Some(sequence) = sequence {
            self.release_sequence(sequence.handle);
        }
    }

    fn release_prefix(&self, publisher: RequestId, tokens: u32) {
        // Only this adapter's handle. The leaf's pages come back when every
        // sequence still holding the prefix has been released too, which is
        // what lets a publisher finish while its claimants keep serving.
        let prefix = self.prefixes.lock().unwrap().remove(&(publisher, tokens));
        if let Some(prefix) = prefix {
            self.release_prefix_handle(prefix);
        }
    }

    fn snapshot_size(&self, request: RequestId) -> Result<u64, ComputeError> {
        let sequences = self.sequences.lock().unwrap();
        let Some(live) = sequences.get(&request) else {
            return Err(ComputeError::Kernel(-1));
        };
        self.model
            .leaf
            .snapshot_bytes(self.model.handle(), &live.handle)
            .map_err(|code| RuntimeError::Leaf(code).into())
    }

    fn host_blob_fits(&self, bytes: u64) -> bool {
        self.model.leaf.host_blob_fits(bytes)
    }

    fn evict(&self, request: RequestId) -> Result<u64, ComputeError> {
        let mut sequences = self.sequences.lock().unwrap();
        let Some(live) = sequences.remove(&request) else {
            return Err(ComputeError::Kernel(-1));
        };
        let bytes = match self.model.leaf.snapshot_bytes(self.model.handle(), &live.handle) {
            Ok(bytes) => bytes,
            Err(code) => {
                sequences.insert(request, live);
                return Err(RuntimeError::Leaf(code).into());
            }
        };
        let mut buf = match self.model.leaf.alloc_snapshot_buf(bytes) {
            Ok(buf) => buf,
            Err(code) => {
                sequences.insert(request, live);
                return Err(RuntimeError::Leaf(code).into());
            }
        };
        if let Err(code) =
            self.model
                .leaf
                .snapshot_into(self.model.handle(), &live.handle, buf.as_mut())
        {
            sequences.insert(request, live);
            return Err(RuntimeError::Leaf(code).into());
        }
        drop(sequences);
        self.release_sequence(live.handle);
        // GitHub #194: vision state is not part of the blob. An item evicted
        // part-way gives its embedding back — the load reserves room for
        // one — and the chunk that continues it after restore encodes it
        // again.
        self.release_media_of(request);
        self.evicted.lock().unwrap().insert(
            request,
            EvictedSequence {
                buf,
                generated: live.generated,
            },
        );
        Ok(bytes)
    }

    fn restore(&self, request: RequestId, context_tokens: u32) -> Result<(), ComputeError> {
        let Some(evicted) = self.evicted.lock().unwrap().remove(&request) else {
            return Err(ComputeError::Kernel(-1));
        };
        let mut handle = match self
            .model
            .leaf
            .allocate_sequence(self.model.handle(), context_tokens)
        {
            Ok(handle) => handle,
            Err(code) => {
                self.evicted.lock().unwrap().insert(request, evicted);
                return Err(RuntimeError::Leaf(code).into());
            }
        };
        if let Err(code) =
            self.model
                .leaf
                .restore_sequence(self.model.handle(), &mut handle, evicted.buf.as_ref())
        {
            // A refused restore (e.g. a stale/foreign blob) leaves `handle`
            // untouched but unusable for this request — nothing to resume
            // into. Release it and surface the failure; the scheduler falls
            // back to discarding the (already-consumed) snapshot and
            // re-prefilling.
            self.model.leaf.release_sequence(self.model.handle(), handle);
            return Err(RuntimeError::Leaf(code).into());
        }
        self.sequences.lock().unwrap().insert(
            request,
            LiveSequence {
                handle,
                generated: evicted.generated,
            },
        );
        Ok(())
    }

    fn discard_snapshot(&self, request: RequestId) {
        // Dropping the entry frees its buffer (`PinnedBuffer::drop` calls
        // `ignis_host_pinned_free` in production).
        self.evicted.lock().unwrap().remove(&request);
    }

    // GitHub #309: a leaf with a transfer stream moves live sequences
    // through KV-RAM a window at a time; one without moves them in one call.

    fn kv_ram_move_out(&self, request: RequestId) -> Result<(u64, ignis_core::KvRamMove), ComputeError> {
        if !self.model.leaf.windowed_transfer() {
            return self.evict(request).map(|bytes| (bytes, ignis_core::KvRamMove::Done));
        }
        self.ram_move_out(request).map(|bytes| (bytes, ignis_core::KvRamMove::Started))
    }

    fn kv_ram_move_in(&self, request: RequestId, context_tokens: u32) -> Result<ignis_core::KvRamMove, ComputeError> {
        if !self.model.leaf.windowed_transfer() {
            return self.restore(request, context_tokens).map(|()| ignis_core::KvRamMove::Done);
        }
        self.ram_move_in(request, context_tokens).map(|()| ignis_core::KvRamMove::Started)
    }

    fn kv_ram_advance(&self) -> Vec<ignis_core::KvRamEvent> {
        self.ram_advance()
    }

    fn kv_ram_abandon(&self, request: RequestId) {
        self.ram_abandon(request);
    }

    fn disk_fits(&self, bytes: u64, freed_file_bytes: u64) -> bool {
        self.tier_fits(bytes, freed_file_bytes)
    }

    fn disk_spill(
        &self,
        blob: ignis_core::DiskBlob,
        from: ignis_core::DiskSource,
        meta: ignis_core::DiskBlobMeta,
    ) -> Result<u64, ComputeError> {
        self.tier_spill(blob, from, meta)
    }

    fn disk_restore(&self, blob: ignis_core::DiskBlob, into: ignis_core::DiskTarget) -> Result<(), ComputeError> {
        self.tier_restore(blob, into)
    }

    fn disk_advance(&self) -> Vec<ignis_core::DiskEvent> {
        self.tier_advance()
    }

    fn disk_discard(&self, blob: ignis_core::DiskBlob) {
        self.tier_discard(blob)
    }

    fn disk_abandon_restore(&self, request: RequestId) {
        self.tier_abandon_restore(request)
    }

    fn disk_withdraw(&self, blob: ignis_core::DiskBlob) {
        self.tier_withdraw(blob)
    }

    fn set_transfer_waker(&self, waker: ignis_core::TransferWaker) {
        if let Some(tier) = self.disk.lock().unwrap().as_ref() {
            tier.store.io.set_waker(waker);
        }
    }
}

impl<L: StepLeaf> Drop for RuntimeCompute<L> {
    fn drop(&mut self) {
        // The disk tier first: its transfers hold sequences, spans and
        // staging, and its threads and directory go with it. Then the moves
        // through KV-RAM, which hold sequences and spans too (GitHub #309).
        self.tier_shutdown();
        self.ram_shutdown();
        let media = std::mem::take(
            &mut self
                .media
                .get_mut()
                .expect("RuntimeCompute is not dropped while its media lock is held")
                .entries,
        );
        for (_, entry) in media {
            self.release_media_handle(entry.handle);
        }
        let sequences = std::mem::take(
            self.sequences
                .get_mut()
                .expect("RuntimeCompute is not dropped while its sequence lock is held"),
        );
        for (_, sequence) in sequences {
            self.release_sequence(sequence.handle);
        }
        // Checkpoints before prefixes, for the same reason prefixes come
        // after sequences: a checkpoint holds one reference to the prefix
        // under it (GitHub #186), so releasing it first leaves the prefix
        // loop below to drop the last holder rather than a middle one.
        let checkpoints = std::mem::take(
            self.checkpoints
                .get_mut()
                .expect("RuntimeCompute is not dropped while its checkpoint lock is held"),
        );
        for (_, checkpoint) in checkpoints {
            self.model
                .leaf
                .release_checkpoint(self.model.handle(), checkpoint);
        }
        // Every snapshot blob, freed here rather than left to the fields'
        // own drop. They own only host memory — there is no leaf device
        // handle left after a spill — but since GitHub #213 that memory is a
        // span of the leaf's KV-RAM arena, and `model` is this struct's
        // *first* field, so it would let go of the leaf (and the arena with
        // it) before any of these dropped. Freeing them while the leaf is
        // still here is what keeps that a return rather than a dangling one.
        self.evicted
            .get_mut()
            .expect("RuntimeCompute is not dropped while its evicted lock is held")
            .clear();
        self.retained
            .get_mut()
            .expect("RuntimeCompute is not dropped while its retained lock is held")
            .clear();
        self.spilled_prefixes
            .get_mut()
            .expect("RuntimeCompute is not dropped while its spilled-prefix lock is held")
            .clear();
        // Prefixes after sequences: a prefix's pages are released by its last
        // holder, and a live sequence is one.
        let prefixes = std::mem::take(
            self.prefixes
                .get_mut()
                .expect("RuntimeCompute is not dropped while its prefix lock is held"),
        );
        for (_, prefix) in prefixes {
            self.release_prefix_handle(prefix);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(base: u64) -> ReservedBytes {
        ReservedBytes {
            workspace: base + 1,
            trellis_workspace: base + 2,
            media_embedding: base + 3,
            sampling: base + 4,
            decode_graph: base + 5,
            verify_round: base + 6,
            drafter_round: base + 7,
            lane_state: base + 8,
            retained_slots: base + 9,
            hq_residual_window: base + 10,
            trellis_dense: base + 11,
            tma_descriptors: base + 12,
            mixed_graphs: base + 13,
            kv_pool: 0,
        }
    }

    /// GitHub #210, #340: the read-back check the server's 27B load and the
    /// replay examples' both run. The plan's lines carry no pool (the plan
    /// sizes it from the rest), so the pool is the plan's own figure.
    #[test]
    fn a_load_is_its_plan_line_by_line_or_refused() {
        let built = ReservedBytes { kv_pool: 1 << 30, ..lines(0) };
        assert_eq!(built.check_planned(lines(0), 1 << 30), Ok(()));
        let err = built.check_planned(lines(0), 1 << 29).expect_err("another pool");
        assert!(err.contains("its VRAM plan laid out"), "{err}");
        let err = ReservedBytes { verify_round: 0, ..built }.check_planned(lines(0), 1 << 30).expect_err("a missing line");
        assert!(err.contains("verify_round: 0"), "{err}");
    }

    /// A clock that moves only when the measurement pauses: NVML as these
    /// tests inject it answers at once, so a reading's time is the pauses
    /// before it.
    #[derive(Default)]
    struct TestClock {
        now: std::time::Duration,
    }

    impl ignis_artifact::MeasureClock for TestClock {
        fn elapsed(&self) -> std::time::Duration {
            self.now
        }
        fn pause(&mut self, pause: std::time::Duration) {
            self.now += pause;
        }
    }

    /// Readings in turn, the last one repeated, each counted: NVML as
    /// `nvml_memory_gpu`'s tests inject it, `None` a reading that failed.
    fn readings<'a>(values: &'a [Option<u64>], reads: &'a mut usize) -> impl FnMut() -> Option<u64> + 'a {
        move || {
            let value = values[(*reads).min(values.len() - 1)];
            *reads += 1;
            value
        }
    }

    const GIB: u64 = 1 << 30;
    /// What a context made through the driver API took on the RTX 5090
    /// under WSL (GitHub #604).
    const CONTEXT: u64 = 519_270_400;

    /// The plan's `cuda_context` line for the context `values` read after
    /// it was made, `before` free before, and the time the measurement took
    /// and the readings it made.
    fn charged(before: Option<u64>, values: &[Option<u64>]) -> (ContextCharge, std::time::Duration, usize) {
        let mut clock = TestClock::default();
        let mut reads = 0;
        let reading = ignis_artifact::measure_context(before, readings(values, &mut reads), &mut clock);
        (ContextCharge::of(reading), clock.now, reads)
    }

    #[test]
    fn a_context_counted_at_the_first_reading_is_measured_once_it_held_still() {
        let before = 20 * GIB;
        let (charge, took, reads) = charged(Some(before), &[Some(before - CONTEXT)]);
        assert_eq!(charge, ContextCharge { bytes: CONTEXT, source: ContextSource::Measured });
        // Read every 10 ms, and taken once it held for 250 ms: 26 readings,
        // long before the 2 s bound.
        assert_eq!((took, reads), (std::time::Duration::from_millis(250), 26));
    }

    #[test]
    fn a_context_counted_a_64_mib_piece_late_is_measured_whole() {
        // The finding 2026-10-31 (`nvml-counts-a-fresh-allocation-late`): NVML
        // counted the last 64 MiB piece of an allocation up to 63 ms late.
        let before = 20 * GIB;
        let early = Some(before - (CONTEXT - (64 << 20)));
        let values = [early, early, early, early, early, early, Some(before - CONTEXT)];
        let (charge, took, _) = charged(Some(before), &values);
        assert_eq!(charge, ContextCharge { bytes: CONTEXT, source: ContextSource::Measured });
        assert_eq!(took, std::time::Duration::from_millis(60 + 250), "it held still from the piece's reading on");
    }

    #[test]
    fn readings_that_never_hold_still_take_the_lowest_at_the_bound() {
        // Another process on the card moves the reading 2 MiB at every read:
        // the bound takes the largest difference, an over-charge, never short.
        let before = 20 * GIB;
        let values: Vec<Option<u64>> =
            (0..400).map(|i| Some(before - CONTEXT - if i % 2 == 1 { 2 << 20 } else { 0 })).collect();
        let (charge, took, _) = charged(Some(before), &values);
        assert_eq!(charge, ContextCharge { bytes: CONTEXT + (2 << 20), source: ContextSource::Measured });
        assert_eq!(took, std::time::Duration::from_secs(2));
    }

    #[test]
    fn an_unreadable_reading_falls_back_to_the_rtx_5090_figure() {
        let fallback = ContextCharge { bytes: CUDA_CONTEXT_BYTES, source: ContextSource::Fallback };
        let before = 20 * GIB;
        assert_eq!(charged(Some(before), &[None]).0, fallback, "unreadable after the context");
        assert_eq!(charged(Some(before), &[Some(before - CONTEXT), None]).0, fallback, "unreadable while it settles");
        assert_eq!(charged(None, &[Some(before - CONTEXT)]).0, fallback, "unreadable before the context");
        assert_eq!(fallback.source.as_str(), "fallback", "what the plan events' `cuda_context_source` says");
    }

    #[test]
    fn a_difference_of_zero_or_less_falls_back_to_the_rtx_5090_figure() {
        // Another process freed as much memory as the context took, or more,
        // inside the window.
        let fallback = ContextCharge { bytes: CUDA_CONTEXT_BYTES, source: ContextSource::Fallback };
        let before = 20 * GIB;
        assert_eq!(charged(Some(before), &[Some(before)]).0, fallback, "no difference");
        assert_eq!(charged(Some(before), &[Some(before + (64 << 20))]).0, fallback, "more free after than before");
    }

    /// A context NVML measured at `bytes`.
    fn measured(bytes: u64) -> Option<ContextCharge> {
        Some(ContextCharge { bytes, source: ContextSource::Measured })
    }

    const STATE: u64 = QWEN27B_PROCESS_STATE_BYTES;
    /// The 27B's state after a load at its default eight lanes.
    const EIGHT_LANES: Qwen27bState = Qwen27bState { held_bytes: STATE, charged_bytes: STATE };
    /// No 27B load has run.
    const NO_27B: Qwen27bState = Qwen27bState { held_bytes: 0, charged_bytes: 0 };
    /// What the RTX 5080 under Linux holds after a 27B teardown, NVML's
    /// per-process figure (the fork's finding, GitHub #604).
    const RTX5080_HELD: u64 = 299_892_736;

    #[test]
    fn a_per_process_figure_below_what_the_plan_charges_again_is_added_back_whole() {
        use ignis_core::compute::ModelFamily::Qwen38_27b;
        // A 27B reload whose plan charges a measured context and the 27B's
        // state again: 241,200,000 + 58,728,448 bytes, or at the constant
        // 511,324,160, both above what the 5080 holds.
        for context in [241_200_000, CUDA_CONTEXT_BYTES] {
            assert_eq!(
                held_before_load(Qwen38_27b, measured(context), EIGHT_LANES, Some(RTX5080_HELD)),
                ProcessHeld { bytes: RTX5080_HELD, source: HeldSource::PerProcess },
                "context {context}"
            );
        }
    }

    #[test]
    fn a_per_process_figure_above_what_the_plan_charges_again_is_capped() {
        use ignis_core::compute::ModelFamily::Qwen38_27b;
        assert_eq!(
            held_before_load(Qwen38_27b, measured(CONTEXT), EIGHT_LANES, Some(CONTEXT + STATE + (100 << 20))),
            ProcessHeld { bytes: 577_998_848, source: HeldSource::PerProcess },
            "the measured context and the 27B's state, no more"
        );
    }

    #[test]
    fn without_a_per_process_figure_what_the_plan_charges_again_is_added_back() {
        use ignis_core::compute::ModelFamily::Qwen38_27b;
        let charged_again = |bytes| ProcessHeld { bytes, source: HeldSource::ChargedAgain };
        assert_eq!(held_before_load(Qwen38_27b, measured(CONTEXT), EIGHT_LANES, None), charged_again(577_998_848));
        assert_eq!(
            held_before_load(Qwen38_27b, measured(CONTEXT), NO_27B, None),
            charged_again(CONTEXT),
            "no 27B has run"
        );
        let fallback = Some(ContextCharge { bytes: CUDA_CONTEXT_BYTES, source: ContextSource::Fallback });
        assert_eq!(
            held_before_load(Qwen38_27b, fallback, EIGHT_LANES, None),
            charged_again(511_324_160),
            "#324's two constants"
        );
        // A first load reads before its context exists: nothing is held.
        let nothing = ProcessHeld { bytes: 0, source: HeldSource::Nothing };
        assert_eq!(held_before_load(Qwen38_27b, None, NO_27B, Some(RTX5080_HELD)), nothing);
        assert_eq!(held_before_load(Qwen38_27b, None, EIGHT_LANES, None), nothing);
    }

    /// A 27B load at `lanes` lanes drafting with `backend` at `draft_tokens`.
    fn load(lanes: u32, backend: ignis_core::SpeculativeBackend, draft_tokens: u32) -> Qwen27bLoad {
        let speculation = ignis_core::Speculation::new(backend, draft_tokens).expect("a valid window");
        Qwen27bLoad { lanes, speculation: Some(speculation), mixed_graphs: 0 }
    }

    #[test]
    fn a_load_past_seven_drafts_leaves_its_extended_shapes_state_and_a_reload_adds_it_back() {
        use ignis_core::compute::ModelFamily::Qwen38_27b;
        use ignis_core::SpeculativeBackend::Dflash2;
        // GitHub #687: a load at seven drafts or fewer leaves the 27B's state,
        // one past seven that and its extended shape's, by that shape's lanes.
        let eight = qwen27b_state_after(load(8, Dflash2, 7));
        assert_eq!(eight, EIGHT_LANES);
        let one = qwen27b_state_after(load(1, Dflash2, 15));
        assert_eq!(one.held_bytes, qwen27b_state_after(load(1, Dflash2, 7)).held_bytes + 2_101_248);
        assert_eq!(one.charged_bytes, STATE + 2_101_248);
        let widest = Qwen27bState { held_bytes: 77_606_912, charged_bytes: 77_606_912 };
        assert_eq!(qwen27b_state_after(load(8, Dflash2, 15)), widest, "the extended shape of eight lanes, four lanes");
        let charged_again = |bytes| ProcessHeld { bytes, source: HeldSource::ChargedAgain };
        assert_eq!(held_before_load(Qwen38_27b, measured(CONTEXT), widest, None), charged_again(CONTEXT + 77_606_912));
        // The state is the context's for its life: a 7-draft load after a
        // 15-draft one leaves what the 15-draft load left.
        note_qwen27b_loaded(load(8, Dflash2, 15));
        note_qwen27b_loaded(load(8, Dflash2, 7));
        assert_eq!(qwen27b_state(), widest);
        assert!(qwen27b_loaded());
    }

    #[test]
    fn a_load_with_mixed_graphs_leaves_them_and_a_reload_adds_them_back() {
        use ignis_core::compute::ModelFamily::Qwen38_27b;
        use ignis_core::SpeculativeBackend::Dflash2;
        // GitHub #714: the driver keeps the mixed graphs' pages once the load
        // is torn down, so a reload adds back the plan's `mixed_graphs` line
        // beside the extended shape's state; its own plan charges the line
        // again. The twelve mixes at eight lanes, measured 67,112,960 B past
        // the same load without them, which the line holds to 4 KiB.
        let mixed = Qwen27bLoad { mixed_graphs: 67_108_864, ..load(8, Dflash2, 15) };
        let state = Qwen27bState { held_bytes: 144_715_776, charged_bytes: 144_715_776 };
        assert_eq!(qwen27b_state_after(mixed), state);
        assert_eq!(qwen27b_state_after(load(8, Dflash2, 15)).held_bytes, 77_606_912, "no mixed graph");
        let charged_again = |bytes| ProcessHeld { bytes, source: HeldSource::ChargedAgain };
        assert_eq!(held_before_load(Qwen38_27b, measured(CONTEXT), state, None), charged_again(CONTEXT + 144_715_776));
    }

    #[test]
    fn without_a_driver_figure_a_reload_adds_back_no_more_than_its_lanes_left() {
        use ignis_core::compute::ModelFamily::Qwen38_27b;
        use ignis_core::SpeculativeBackend::{Dflash2, Mtp};
        // GitHub #700: what the process held after the teardown, on the RTX
        // 5090 under Windows against a context of 452,161,536 B: on the NVFP4
        // artifact at one lane of DFlash2 460,988,416 B (2026-11-20 and
        // 2026-12-03 alike), at one lane of MTP as much, at three lanes of
        // DFlash2 473,571,328 B (2026-11-20), at four 479,862,784 B; the 16 GB 27B under `rtx-16gb` (two lanes)
        // 477,765,632 B, the 12 GB 27B under `rtx-12gb` (one lane of MTP)
        // 467,279,872 B. Before #700 each reload added back 510,889,984 B.
        const CONTEXT_5090: u64 = 452_161_536;
        for (load, held, case) in [
            (load(1, Dflash2, 7), 460_988_416, "one lane of DFlash2"),
            (load(1, Mtp, 7), 460_988_416, "one lane of MTP"),
            (load(3, Dflash2, 7), 473_571_328, "three lanes of DFlash2 (#687)"),
            (load(4, Dflash2, 7), 479_862_784, "four lanes of DFlash2"),
            (load(2, Dflash2, 7), 477_765_632, "the 16 GB 27B's two lanes"),
            (load(1, Mtp, 7), 467_279_872, "the 12 GB 27B's lane of MTP"),
        ] {
            let added_back = held_before_load(Qwen38_27b, measured(CONTEXT_5090), qwen27b_state_after(load), None);
            assert_eq!(added_back.source, HeldSource::ChargedAgain, "{case}");
            assert!(added_back.bytes <= held, "{case}: a reload adds back {} B, the process held {held} B", added_back.bytes);
        }
    }

    #[test]
    fn fewer_lanes_leave_less_and_the_plan_charges_eight_lanes_again() {
        use ignis_core::SpeculativeBackend::{Dflash2, Mtp};
        let after = |lanes, backend| qwen27b_state_after(load(lanes, backend, 7));
        assert_eq!(after(8, Dflash2).held_bytes, STATE, "eight lanes leave what every reload added back before #700");
        for lanes in 1..=8u32 {
            let entry = QWEN27B_PROCESS_STATE_BYTES_BY_LANES[lanes as usize - 1];
            assert_eq!(after(lanes, Dflash2).held_bytes, entry, "{lanes} lanes take their own lanes' entry");
        }
        for lanes in 1..8 {
            assert!(after(lanes, Dflash2).held_bytes <= after(lanes + 1, Dflash2).held_bytes, "{lanes} lanes");
        }
        assert!(after(1, Dflash2).held_bytes < after(4, Dflash2).held_bytes && after(4, Dflash2).held_bytes < STATE);
        for lanes in 5..=7 {
            assert_eq!(after(lanes, Dflash2), after(4, Dflash2), "{lanes} lanes were not measured: four lanes' figure");
        }
        assert_eq!(after(1, Mtp).held_bytes, QWEN27B_MTP_PROCESS_STATE_BYTES, "one lane of MTP takes the MTP entry");
        for lanes in 2..=8 {
            assert_eq!(after(lanes, Mtp), after(1, Mtp), "{lanes} lanes of MTP were not measured: one lane's figure");
        }
        for lanes in 1..=8 {
            for backend in [Dflash2, Mtp] {
                assert_eq!(after(lanes, backend).charged_bytes, STATE, "{lanes} lanes of {backend:?}");
            }
        }
        let no_drafter = qwen27b_state_after(Qwen27bLoad { lanes: 2, speculation: None, mixed_graphs: 0 });
        assert_eq!(no_drafter, after(2, Dflash2), "a load without a drafter takes DFlash2's lanes");
    }

    #[test]
    fn a_narrower_load_after_a_wider_one_leaves_the_wider_ones_state() {
        use ignis_core::SpeculativeBackend::{Dflash2, Mtp};
        let record = Qwen27bRecord::new();
        assert_eq!(record.state(), NO_27B, "no 27B load yet");
        record.note(load(2, Dflash2, 7));
        assert_eq!(record.state(), qwen27b_state_after(load(2, Dflash2, 7)), "a two-lane load alone");
        record.note(load(8, Dflash2, 7));
        record.note(load(2, Dflash2, 7));
        record.note(load(1, Mtp, 7));
        assert_eq!(record.state(), EIGHT_LANES, "the driver keeps eight lanes' state for the context's life");
    }

    #[test]
    fn a_driver_figure_above_a_narrow_loads_state_is_added_back_whole() {
        use ignis_core::compute::ModelFamily::Qwen38_27b;
        use ignis_core::SpeculativeBackend::Dflash2;
        // GitHub #604, #700: the RTX 5080 under Linux, at `rtx-16gb`'s two
        // lanes, reports what its process holds; the cap on that figure is
        // what the plan charges again, eight lanes' state at any lanes, so a
        // figure above two lanes' entry is added back whole, as before #700.
        let two_lanes = qwen27b_state_after(load(2, Dflash2, 7));
        let figure = CONTEXT + two_lanes.held_bytes + (20 << 20);
        assert!(figure < CONTEXT + STATE);
        assert_eq!(
            held_before_load(Qwen38_27b, measured(CONTEXT), two_lanes, Some(figure)),
            ProcessHeld { bytes: figure, source: HeldSource::PerProcess }
        );
    }

    #[test]
    fn without_a_driver_figure_a_reload_never_adds_back_more_than_its_plan_charges_again() {
        use ignis_core::compute::ModelFamily::Qwen38_27b;
        let past_the_plan = Qwen27bState { held_bytes: STATE + (8 << 20), charged_bytes: STATE };
        assert_eq!(
            held_before_load(Qwen38_27b, measured(CONTEXT), past_the_plan, None),
            ProcessHeld { bytes: CONTEXT + STATE, source: HeldSource::ChargedAgain }
        );
    }

    #[test]
    fn flash_next_after_a_27b_never_adds_back_the_27b_s_state() {
        use ignis_core::compute::ModelFamily::FlashNext;
        // The process holds the context and the 27B's state; Flash-Next's plan
        // has no residual line, so it charges again the context only.
        for (figure, source) in [(None, HeldSource::ChargedAgain), (Some(CONTEXT + STATE), HeldSource::PerProcess)] {
            assert_eq!(
                held_before_load(FlashNext, measured(CONTEXT), EIGHT_LANES, figure),
                ProcessHeld { bytes: CONTEXT, source }
            );
        }
    }

    #[test]
    fn a_27b_after_flash_next_never_adds_back_more_than_its_plan_charges_again() {
        use ignis_core::compute::ModelFamily::Qwen38_27b;
        // Whatever Flash-Next's own state is, the process's figure counts it
        // and no 27B line charges it.
        const FLASH_NEXT_STATE: u64 = 200 << 20;
        let per_process = |bytes| ProcessHeld { bytes, source: HeldSource::PerProcess };
        // Flash-Next first, then the 27B: no 27B state yet.
        assert_eq!(
            held_before_load(Qwen38_27b, measured(CONTEXT), NO_27B, Some(CONTEXT + FLASH_NEXT_STATE)),
            per_process(CONTEXT)
        );
        // The 27B, Flash-Next, then the 27B again.
        assert_eq!(
            held_before_load(Qwen38_27b, measured(CONTEXT), EIGHT_LANES, Some(CONTEXT + STATE + FLASH_NEXT_STATE)),
            per_process(577_998_848)
        );
    }
}
