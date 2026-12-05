//! The sequence handle step ABI (ADR 0009, GitHub #55, P1-19).
//!
//! A request owns real device state: KV pages from the leaf's paged KV pool
//! and a GDN slot (recurrent state + conv taps) from its linear-attention
//! state pool (`kernel/include/ignis_seq.h`). [`SeqPool`] builds both pools
//! once; [`SeqPool::alloc`] draws a zeroed [`Seq`] from them and
//! [`Drop`] returns it.
//!
//! A sequence can also leave the GPU and come back (P4-06, GitHub #124, ADR
//! 0024): [`Seq::snapshot`] returns an opaque blob of the size
//! [`Seq::snapshot_bytes`] reports, and [`Seq::restore`] validates that
//! blob's own header before writing any of it back. The layout inside the
//! blob is the leaf's alone — this side asks for a size, holds bytes it does
//! not interpret, and hands them back.
//!
//! Sibling requests that share a prompt head share its **pages** rather than
//! re-prefilling them (P4-10, GitHub #126): [`Seq::publish_prefix`] hands the
//! leading pages to a leaf-owned refcount, and [`SeqPool::alloc_shared`]
//! gives a claimant those same physical pages plus a device-to-device clone
//! of the mutable state. Neither direction crosses PCIe, which is what
//! separates it from the snapshot path above.
//!
//! A pool can hold **retained slots** past its lanes (GitHub #211, ADR 0030):
//! [`SeqPool::retained_store`] copies a lane's mutable state into one and
//! [`SeqPool::retained_load`] copies it back, device to device;
//! [`crate::RetainedSlots`] says which slot is free, and the scheduler's
//! [`crate::RetainedSlotLedger`] who holds it (GitHub #215). [`alloc_count`] reads the
//! leaf's count of what it allocates while serving.
//!
//! `Seq<'a>` borrows the [`SeqPool`] it came from: the borrow checker
//! rejects a pool drop while any sequence drawn from it is still alive,
//! which the flat C ABI cannot enforce on its own (the leaf's pools are
//! freed by `ignis_seq_pool_free` regardless of outstanding sequences).

#![cfg(feature = "cuda")]

use std::ffi::CStr;
use std::marker::PhantomData;
use std::os::raw::c_void;

use crate::compute::ModelConfig;
use crate::kv_format::KvFormat;
use crate::retained_slot::RetainedSlot;

pub(crate) mod ffi {
    use std::os::raw::{c_char, c_void};

    /// Opaque sequence-state pool handle (`kernel/include/ignis_seq.h`).
    #[repr(C)]
    pub struct IgnisSeqPool([u8; 1]);

    /// Opaque sequence handle.
    #[repr(C)]
    pub struct IgnisSeq([u8; 1]);

    /// Opaque owned KV-RAM arena (GitHub #303).
    #[repr(C)]
    pub struct IgnisHostArena([u8; 1]);

    /// Opaque shared-prefix handle (P4-10, GitHub #126).
    #[repr(C)]
    pub struct IgnisSeqPrefix([u8; 1]);

    /// Opaque `struct ignis_seq_checkpoint` (GitHub #186).
    #[repr(C)]
    pub struct IgnisSeqCheckpoint([u8; 1]);

    /// 1:1 with `struct ignis_seq_pool_spec`.
    #[repr(C)]
    pub struct IgnisSeqPoolSpec {
        pub num_kv_heads: u32,
        pub head_dim: u32,
        /// `enum ignis_kv_format` (GitHub #122): what the pool's planes
        /// store, fixed for the life of the load.
        pub kv_format: i32,
        pub kv_page_group_count: u32,
        pub max_context_tokens: u32,
        pub slot_count: u32,
        pub gdn_num_layers: u32,
        pub gdn_conv_channels: u32,
        pub gdn_value_heads: u32,
        pub gdn_head_dim: u32,
        /// The model's vocabulary size (P3-03, GitHub #99): sizes each
        /// slot's presence/frequency penalty count buffer (one int32 per
        /// vocab entry).
        pub vocab: u32,
        /// `enum ignis_speculative_backend` (P5-03, GitHub #152): 0 for a
        /// pool without a drafter; under DFlash2 every slot also owns the
        /// drafter's window (40 MiB).
        pub speculative_backend: i32,
        /// Device retained slots past the lanes (GitHub #211).
        pub retained_slot_count: u32,
        /// Host retained slots after them (GitHub #281): their images in one
        /// pinned host block reserved at pool create.
        pub retained_host_slot_count: u32,
        /// The attention layers the pool stores K/V for (GitHub #302): the
        /// topology's attention-layer count.
        pub kv_num_layers: u32,
        /// Flash-Next's indexer section (GitHub #302): one compressed key's
        /// BF16 elements and the tokens a block compresses; 0 and 0 for none.
        pub indexer_key_dim: u32,
        pub indexer_compress_tokens: u32,
        /// Flash-Next's n-gram conv state (GitHub #302): columns and
        /// channels per slot; 0 and 0 for none.
        pub ngram_conv_columns: u32,
        pub ngram_conv_channels: u32,
        /// GitHub #812: under DFlash2 the drafter whose window every slot
        /// keeps; null is Qwen3.8-27B's.
        pub dflash2: *const crate::dflash2_geometry::Dflash2Geometry,
    }

    /// 1:1 with `struct ignis_seq_pool_stats`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    pub struct IgnisSeqPoolStats {
        pub kv_page_group_count: u32,
        pub kv_entitled_pages: u32,
        pub kv_free_pages: u32,
        pub kv_page_bytes: u64,
        pub logical_page_capacity: u32,
        pub slot_count: u32,
        pub free_slot_count: u32,
        /// `enum ignis_kv_format` — the format the pool actually built
        /// with, read back rather than assumed.
        pub kv_format: i32,
        /// Bytes one sequence-token costs in that format.
        pub kv_bytes_per_token: u64,
        /// Resident sequence-tokens the pool holds — the derived capacity
        /// the byte budget bought (GitHub #122).
        pub kv_token_capacity: u64,
        /// The KV arena's device bytes, planes and block tables (GitHub #210).
        pub kv_arena_bytes: u64,
        /// Every lane's mutable state on the device (GitHub #210), the
        /// retained slots' excluded.
        pub lane_state_bytes: u64,
        /// The retained slots (GitHub #211): how many, one slot's state, and
        /// all of theirs.
        pub retained_slot_count: u32,
        pub slot_state_bytes: u64,
        pub retained_state_bytes: u64,
        /// The hq-e8-2b residual window of every slot (GitHub #257): its own
        /// plan line, in none of the three above. 0 on a BF16 pool.
        pub hq_residual_bytes: u64,
        /// The host retained slots (GitHub #281): how many, and their pinned
        /// block -- host memory, in none of the device lines above.
        pub retained_host_slot_count: u32,
        pub retained_host_bytes: u64,
        /// Flash-Next's sections (GitHub #302): the indexer's block keys
        /// and tails, and the n-gram conv state; 0 without them.
        pub indexer_bytes: u64,
        pub ngram_conv_bytes: u64,
    }

    /// 1:1 with `struct ignis_seq_pool_plan` (GitHub #210): what a pool
    /// built from a spec occupies, planned without building it.
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct IgnisSeqPoolPlan {
        pub kv_bytes: u64,
        pub lane_state_bytes: u64,
        /// One slot's state and every retained slot's (GitHub #211).
        pub slot_state_bytes: u64,
        pub retained_state_bytes: u64,
        /// The hq-e8-2b residual window of every slot (GitHub #257).
        pub hq_residual_bytes: u64,
        /// The host retained slots' pinned block (GitHub #281).
        pub retained_host_bytes: u64,
        /// Flash-Next's indexer and n-gram sections (GitHub #302).
        pub indexer_bytes: u64,
        pub ngram_conv_bytes: u64,
    }

    /// 1:1 with `struct ignis_alloc_count` (GitHub #211).
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct IgnisAllocCount {
        pub allocs: u64,
        pub frees: u64,
        pub alloc_bytes: u64,
    }

    /// 1:1 with `struct ignis_seq_stats`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    pub struct IgnisSeqStats {
        pub slot: i32,
        pub page_entitlement: u32,
        pub mapped_pages: u32,
        pub token_capacity: u64,
        /// How many of `mapped_pages` belong to a shared prefix rather than
        /// to this sequence (GitHub #126): 0 for a sequence that prefilled
        /// its own head.
        pub shared_pages: u32,
        /// The program-wide frontier (P5-04, GitHub #153): tokens consumed,
        /// prompt and every committed token included.
        pub position: u64,
    }

    /// 1:1 with `struct ignis_seq_prefix_stats`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    pub struct IgnisSeqPrefixStats {
        pub tokens: u32,
        pub pages: u32,
        pub refcount: u32,
        pub clone_image_bytes: u64,
        pub clone_count: u64,
        pub last_clone_micros: f64,
    }

    /// 1:1 with `struct ignis_seq_transfer` (spec vram-budget/03): one window
    /// of a blob, and the stream its copies go on.
    #[repr(C)]
    #[derive(Debug, Clone, Copy)]
    pub struct IgnisSeqTransfer {
        pub offset: u64,
        pub bytes: u64,
        pub blob_bytes: u64,
        pub stream: *mut c_void,
    }

    /// 1:1 with `struct ignis_seq_checkpoint_stats` (GitHub #186).
    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    pub struct IgnisSeqCheckpointStats {
        pub tokens: u32,
        pub pages: u32,
        pub image_bytes: u64,
        pub claim_count: u64,
        pub last_claim_micros: f64,
    }

    unsafe extern "C" {
        pub fn ignis_seq_pool_create(
            spec: *const IgnisSeqPoolSpec,
            out_pool: *mut *mut IgnisSeqPool,
        ) -> i32;

        pub fn ignis_seq_pool_stats(
            pool: *const IgnisSeqPool,
            out_stats: *mut IgnisSeqPoolStats,
        ) -> i32;

        pub fn ignis_seq_pool_plan(
            spec: *const IgnisSeqPoolSpec,
            out: *mut IgnisSeqPoolPlan,
        ) -> i32;

        pub fn ignis_seq_pool_free(pool: *mut IgnisSeqPool);

        pub fn ignis_seq_alloc(
            pool: *mut IgnisSeqPool,
            context_tokens: u32,
            out_seq: *mut *mut IgnisSeq,
        ) -> i32;

        pub fn ignis_seq_release(pool: *mut IgnisSeqPool, seq: *mut IgnisSeq);

        pub fn ignis_seq_stats(seq: *const IgnisSeq, out_stats: *mut IgnisSeqStats) -> i32;
        pub fn ignis_seq_pending_token(seq: *const IgnisSeq) -> i32;

        pub fn ignis_seq_snapshot_format_version() -> u32;
        pub fn ignis_seq_pool_snapshot_format_version(pool: *const IgnisSeqPool) -> u32;

        pub fn ignis_seq_snapshot_size(
            pool: *const IgnisSeqPool,
            seq: *const IgnisSeq,
            out_bytes: *mut u64,
        ) -> i32;

        pub fn ignis_seq_snapshot(
            pool: *const IgnisSeqPool,
            seq: *const IgnisSeq,
            dst: *mut c_void,
            dst_bytes: u64,
            window: *const IgnisSeqTransfer,
        ) -> i32;

        pub fn ignis_seq_restore(
            pool: *mut IgnisSeqPool,
            seq: *mut IgnisSeq,
            src: *const c_void,
            src_bytes: u64,
            window: *const IgnisSeqTransfer,
        ) -> i32;

        pub fn ignis_seq_pool_transfer_stream(pool: *const IgnisSeqPool) -> *mut c_void;
        pub fn ignis_seq_pool_fence(pool: *mut IgnisSeqPool, stream: *mut c_void, out_fence: *mut u64) -> i32;
        pub fn ignis_seq_pool_fence_query(pool: *mut IgnisSeqPool, fence: u64) -> i32;
        pub fn ignis_seq_pool_fence_wait(pool: *mut IgnisSeqPool, fence: u64) -> i32;

        pub fn ignis_seq_prefix_publish(
            pool: *mut IgnisSeqPool,
            seq: *mut IgnisSeq,
            prefix_tokens: u32,
            retained_slot: u32,
            out_prefix: *mut *mut IgnisSeqPrefix,
        ) -> i32;

        pub fn ignis_seq_alloc_shared(
            pool: *mut IgnisSeqPool,
            context_tokens: u32,
            prefix: *mut IgnisSeqPrefix,
            out_seq: *mut *mut IgnisSeq,
        ) -> i32;

        pub fn ignis_seq_prefix_release(pool: *mut IgnisSeqPool, prefix: *mut IgnisSeqPrefix);

        pub fn ignis_seq_prefix_stats(
            prefix: *const IgnisSeqPrefix,
            out_stats: *mut IgnisSeqPrefixStats,
        ) -> i32;

        pub fn ignis_seq_prefix_snapshot_size(
            pool: *const IgnisSeqPool,
            prefix: *const IgnisSeqPrefix,
            out_bytes: *mut u64,
        ) -> i32;

        pub fn ignis_seq_prefix_snapshot(
            pool: *const IgnisSeqPool,
            prefix: *const IgnisSeqPrefix,
            dst: *mut c_void,
            dst_bytes: u64,
            window: *const IgnisSeqTransfer,
        ) -> i32;

        pub fn ignis_seq_checkpoint_capture(
            pool: *mut IgnisSeqPool,
            seq: *mut IgnisSeq,
            opener_tokens: u32,
            retained_slot: u32,
            out_checkpoint: *mut *mut IgnisSeqCheckpoint,
        ) -> i32;

        pub fn ignis_seq_alloc_from_checkpoint(
            pool: *mut IgnisSeqPool,
            context_tokens: u32,
            checkpoint: *mut IgnisSeqCheckpoint,
            out_seq: *mut *mut IgnisSeq,
        ) -> i32;

        pub fn ignis_seq_checkpoint_release(
            pool: *mut IgnisSeqPool,
            checkpoint: *mut IgnisSeqCheckpoint,
        );

        pub fn ignis_seq_checkpoint_stats(
            checkpoint: *const IgnisSeqCheckpoint,
            out_stats: *mut IgnisSeqCheckpointStats,
        ) -> i32;

        pub fn ignis_seq_checkpoint_snapshot_size(
            pool: *const IgnisSeqPool,
            checkpoint: *const IgnisSeqCheckpoint,
            out_bytes: *mut u64,
        ) -> i32;

        pub fn ignis_seq_checkpoint_snapshot(
            pool: *const IgnisSeqPool,
            checkpoint: *const IgnisSeqCheckpoint,
            dst: *mut c_void,
            dst_bytes: u64,
            window: *const IgnisSeqTransfer,
        ) -> i32;

        pub fn ignis_seq_retained_store(
            pool: *mut IgnisSeqPool,
            seq: *const IgnisSeq,
            retained_slot: u32,
        ) -> i32;

        pub fn ignis_seq_retained_load(
            pool: *mut IgnisSeqPool,
            retained_slot: u32,
            seq: *mut IgnisSeq,
        ) -> i32;

        pub fn ignis_alloc_counts(kind: i32, out: *mut IgnisAllocCount) -> i32;

        pub fn ignis_seq_last_error() -> *const c_char;

        /// Pin the KV-RAM arena of `bytes` (GitHub #213), before any blob is
        /// allocated from it. `bytes` of 0 pins nothing and disables the
        /// tier. Returns 0, or -1 when the pinned allocation fails or an
        /// arena already exists (see `ignis_seq_last_error`).
        pub fn ignis_host_pinned_pool_create(bytes: u64) -> i32;

        /// Release the arena and its pinned memory. Every blob taken from it
        /// must already be freed. A no-op when no arena exists.
        pub fn ignis_host_pinned_pool_destroy();

        /// The arena's capacity and the bytes its live blobs hold, both 0
        /// when no arena exists. Returns 0; -1 on a null argument.
        pub fn ignis_host_pinned_pool_stats(
            out_capacity: *mut u64,
            out_used: *mut u64,
        ) -> i32;

        /// Whether a blob of `bytes` would find a free span right now;
        /// `out_fits` receives 0 or 1. Returns 0; -1 on a null `out_fits` or
        /// a `bytes` of 0.
        pub fn ignis_host_pinned_can_alloc(bytes: u64, out_fits: *mut i32) -> i32;

        /// Place `bytes` in the KV-RAM arena (P4-07, GitHub #125; the arena
        /// since GitHub #213): the host tier's snapshot transport. Returns 0
        /// and the host pointer in `out_ptr`,
        /// [`IGNIS_SEQ_ERR_NO_HOST_ROOM`](super::IGNIS_SEQ_ERR_NO_HOST_ROOM)
        /// when no free span is long enough, or -1 on a null `out_ptr`, a
        /// `bytes` of 0, or no arena at all (see `ignis_seq_last_error`).
        pub fn ignis_host_pinned_alloc(bytes: u64, out_ptr: *mut *mut c_void) -> i32;

        /// Return a region [`ignis_host_pinned_alloc`] gave out to the
        /// arena. NULL is a no-op.
        pub fn ignis_host_pinned_free(ptr: *mut c_void);

        /// An owned KV-RAM arena (GitHub #303): the process-wide arena's
        /// calls, for one arena its creator frees. `bytes` must be positive.
        pub fn ignis_host_arena_create(bytes: u64, out: *mut *mut IgnisHostArena) -> i32;
        pub fn ignis_host_arena_free(arena: *mut IgnisHostArena);
        pub fn ignis_host_arena_stats(
            arena: *mut IgnisHostArena,
            out_capacity: *mut u64,
            out_used: *mut u64,
        ) -> i32;
        pub fn ignis_host_arena_can_alloc(arena: *mut IgnisHostArena, bytes: u64, out_fits: *mut i32) -> i32;
        pub fn ignis_host_arena_alloc(arena: *mut IgnisHostArena, bytes: u64, out_ptr: *mut *mut c_void) -> i32;
        pub fn ignis_host_arena_release(arena: *mut IgnisHostArena, ptr: *mut c_void);
    }

    // Test-only diagnostic seam (`kernel/include/ignis_kv_capture.h`,
    // GitHub #119) -- not part of the public flat C ABI above, and gated
    // behind the non-default `kv-capture` feature (this crate's
    // Cargo.toml): the .cu file does compile into ignis_kernel.lib
    // regardless (kernel/CMakeLists.txt globs every kernel/src/*.cu), but
    // nothing in a production build ever references these symbols unless
    // this feature is on, and it never is in one. See
    // [`super::Seq::capture_kv_rows_for_test`].
    #[cfg(feature = "kv-capture")]
    unsafe extern "C" {
        pub fn ignis_kv_capture_rows(
            pool: *const IgnisSeqPool,
            seq: *const IgnisSeq,
            gqa_layer_ordinal: i32,
            role: i32,
            kv_head: i32,
            first_position: i32,
            row_count: i32,
            head_dim: i32,
            out_rows: *mut u16,
        ) -> i32;

        pub fn ignis_kv_capture_last_error() -> *const c_char;
    }
}

pub use ffi::{
    IgnisSeqCheckpointStats, IgnisSeqPoolPlan, IgnisSeqPoolStats, IgnisSeqPrefixStats, IgnisSeqStats,
};

/// `IGNIS_SEQ_ERR_NOT_IMPLEMENTED` (`kernel/include/ignis_seq.h`): the
/// leaf's return code for an entry point that is declared but not built
/// yet. No entry point returns it today — P4-06 (GitHub #124) implemented
/// the last two that did.
pub const NOT_IMPLEMENTED: i32 = -2;

/// `IGNIS_SEQ_ERR_NOT_AT_BOUNDARY`: the sequence is mid-chunk, so its state
/// sections are not consistent with one another and there is nothing
/// coherent to capture. The same call succeeds once the in-flight chunk
/// completes, which is what an evicting scheduler waits for.
pub const NOT_AT_BOUNDARY: i32 = -3;

/// `IGNIS_SEQ_ERR_SHARED_PREFIX`: a restore target claims a shared prefix
/// ([`SeqPrefix`]), so writing a standalone blob into it would overwrite
/// pages owned by the prefix. Snapshotting such a sequence is allowed since
/// #190: the shared pages are materialized into the blob.
pub const SHARED_PREFIX: i32 = -5;

/// `IGNIS_SEQ_ERR_BAD_SNAPSHOT`: the blob is not one this leaf can restore
/// (foreign buffer, stale format version, disagreeing size, or a geometry
/// the target does not match). The target sequence is left untouched, so
/// the right response is to discard the blob and re-prefill.
pub const BAD_SNAPSHOT: i32 = -4;

/// `IGNIS_SEQ_ERR_NO_HOST_ROOM` (GitHub #213): the KV-RAM arena holds no
/// free span long enough for the blob — it is full, or merely fragmented.
/// Nothing is wrong, so the right response is to give blobs back and try
/// again, or to turn the spill away; [`host_blob_fits`] is the probe that
/// asks before anything device-side happens.
///
/// The same value as [`crate::scheduler::NO_HOST_ROOM`], which is where the
/// CPU side of the engine names it — defined from it so the two cannot
/// drift.
pub const NO_HOST_ROOM: i32 = crate::scheduler::NO_HOST_ROOM;

/// The snapshot blob format version this leaf writes and accepts (ADR
/// 0024). A caller that persists blobs beyond one process records this
/// beside them: a blob written under a different version is refused, never
/// reinterpreted.
pub fn snapshot_format_version() -> u32 {
    unsafe { ffi::ignis_seq_snapshot_format_version() }
}

/// A refused or failed state transfer: the leaf's return code plus the
/// message it set.
///
/// The code is what a caller branches on — [`NOT_AT_BOUNDARY`] means "try
/// again after this chunk", [`BAD_SNAPSHOT`] means "discard this blob" —
/// while the message is what a log or a panic prints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeqTransferError {
    /// The leaf's return code: `-1`, [`NOT_AT_BOUNDARY`] or
    /// [`BAD_SNAPSHOT`].
    pub code: i32,
    /// `ignis_seq_last_error` at the moment of the failure.
    pub message: String,
}

impl SeqTransferError {
    /// The sequence was mid-chunk: retry once the chunk completes.
    pub fn is_not_at_boundary(&self) -> bool {
        self.code == NOT_AT_BOUNDARY
    }

    /// The blob was refused: discard it and re-prefill.
    pub fn is_bad_snapshot(&self) -> bool {
        self.code == BAD_SNAPSHOT
    }

    /// The restore target claims a shared prefix, so a standalone blob cannot
    /// overwrite it. Snapshotting a claimant itself is supported.
    pub fn is_shared_prefix(&self) -> bool {
        self.code == SHARED_PREFIX
    }
}

impl std::fmt::Display for SeqTransferError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} (rc {})", self.message, self.code)
    }
}

impl std::error::Error for SeqTransferError {}

fn transfer_error(code: i32) -> SeqTransferError {
    SeqTransferError {
        code,
        message: last_error(),
    }
}

fn last_error() -> String {
    let msg = unsafe { CStr::from_ptr(ffi::ignis_seq_last_error()) };
    msg.to_string_lossy().into_owned()
}

#[cfg(feature = "kv-capture")]
fn kv_capture_last_error() -> String {
    let msg = unsafe { CStr::from_ptr(ffi::ignis_kv_capture_last_error()) };
    msg.to_string_lossy().into_owned()
}

/// What a pool of `cfg` carries for a load's speculative backend (GitHub
/// #619): the backend the leaf's pool spec names, whose slot sections the
/// leaf lays out by it, the attention layers the drafter adds to the paged
/// KV, and how far behind its frontier a sequence still writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PoolDrafter {
    /// `enum ignis_speculative_backend`, as the pool spec names it (0: none).
    abi_code: i32,
    /// The attention layers the drafter adds to the paged KV.
    added_layers: u32,
    /// The positions behind its frontier a sequence still writes
    /// ([`holder_lag`]).
    holder_lag: u32,
}

/// What a pool of `cfg` carries for `speculative_backend`. Flash-Next's MTP
/// head keeps no drafter window: its state is one more attention layer of the
/// pool, its KV, indexer and hq window carried like the trunk's (GitHub
/// #307). The 27B's pool names the load's drafter as it is; its MTP head adds
/// one attention layer and writes one position behind its frontier, DFlash2
/// neither.
fn pool_drafter(cfg: &ModelConfig, speculative_backend: Option<crate::SpeculativeBackend>) -> PoolDrafter {
    match (cfg.family, speculative_backend) {
        (_, None) => PoolDrafter { abi_code: 0, added_layers: 0, holder_lag: 0 },
        (family, Some(crate::SpeculativeBackend::Mtp)) if family.runs_flash_next() => {
            PoolDrafter { abi_code: 0, added_layers: 1, holder_lag: 0 }
        }
        // GitHub #620: the 27B's MTP head names its backend, so its pool
        // carries the continuation hidden, and keeps its attention state in
        // one more attention layer, the pool's last. GitHub #622: it writes
        // its entry at a frontier's last position from the token after it.
        (_, Some(crate::SpeculativeBackend::Mtp)) => {
            PoolDrafter { abi_code: crate::SpeculativeBackend::Mtp.abi_code(), added_layers: 1, holder_lag: 1 }
        }
        (_, Some(backend)) => PoolDrafter { abi_code: backend.abi_code(), added_layers: 0, holder_lag: 0 },
    }
}

/// The paged KV a pool of `cfg` holds for a load with `speculative_backend`
/// (GitHub #619): the topology's attention layers and any the load's drafter
/// adds -- the geometry the pool's page bytes, and so the tokens a KV budget
/// buys, are planned against.
pub fn kv_geometry(cfg: &ModelConfig, speculative_backend: Option<crate::SpeculativeBackend>) -> crate::KvGeometry {
    let topology = cfg.kv_geometry();
    crate::KvGeometry {
        gqa_layers: topology.gqa_layers + pool_drafter(cfg, speculative_backend).added_layers,
        ..topology
    }
}

/// The KV pages a pool of `cfg` for `speculative_backend`, with `slot_count`
/// lanes and `retained_slots` retained slots (device and host), may hold
/// beyond what the scheduler's ledger charges (GitHub #622): what admission
/// keeps back from the pool's pages so the leaf never runs out of pages the
/// ledger thinks it has.
///
/// 0 but on a 27B pool built for its MTP head. There the head's entry at a
/// frontier's last position is written by whichever sequence continues from
/// it, so the page holding that position is never shared: a prefix keeps a
/// copy of its last page while its handle lives, a checkpoint keeps one even
/// for an opener on a page boundary, and every holder of a prefix -- its
/// publisher and each claimant -- or of a checkpoint on a page boundary maps
/// its own copy in place of a shared page. The ledger charges a prefix its
/// whole pages and each claimant the pages past them, as for any other pool.
/// So the leaf holds at most one page more per sequence (one holder copy
/// each, the prefix's own last page as charged covering one of them) and one
/// per retained slot (a prefix's or a checkpoint's copy, each with the image
/// a retained slot holds, and gone with it).
pub fn holder_page_reserve(
    cfg: &ModelConfig,
    speculative_backend: Option<crate::SpeculativeBackend>,
    slot_count: u32,
    retained_slots: u32,
) -> u32 {
    holder_lag(cfg, speculative_backend) * (slot_count + retained_slots)
}

/// How many positions behind its frontier a sequence of a pool of `cfg` for
/// `speculative_backend` still writes (GitHub #622, the leaf's
/// `ignis_seq_pool::holder_lag`): 1 on the 27B's MTP pool, whose head writes
/// its entry at a frontier's last position from the token after it, 0 on
/// every other -- the scheduler's
/// [`crate::SchedulerConfig::kv_holder_lag`].
pub fn holder_lag(cfg: &ModelConfig, speculative_backend: Option<crate::SpeculativeBackend>) -> u32 {
    pool_drafter(cfg, speculative_backend).holder_lag
}

/// The leaf's pool spec for `cfg`, `budget` and a speculative backend.
fn pool_spec(
    cfg: &ModelConfig,
    budget: &SeqPoolBudget,
    speculative_backend: Option<crate::SpeculativeBackend>,
    dflash2: Option<&crate::dflash2_geometry::Dflash2Geometry>,
) -> ffi::IgnisSeqPoolSpec {
    ffi::IgnisSeqPoolSpec {
        num_kv_heads: cfg.num_kv_heads as u32,
        head_dim: cfg.head_dim as u32,
        kv_format: budget.kv_format.abi_code(),
        kv_page_group_count: budget.kv_page_group_count,
        max_context_tokens: budget.max_context_tokens,
        slot_count: budget.slot_count,
        gdn_num_layers: cfg.gdn_num_layers as u32,
        gdn_conv_channels: cfg.gdn_conv_channels() as u32,
        gdn_value_heads: cfg.gdn_value_heads as u32,
        gdn_head_dim: cfg.gdn_head_dim as u32,
        vocab: cfg.vocab as u32,
        speculative_backend: pool_drafter(cfg, speculative_backend).abi_code,
        retained_slot_count: budget.retained_slot_count,
        retained_host_slot_count: budget.retained_host_slot_count,
        kv_num_layers: kv_geometry(cfg, speculative_backend).gqa_layers,
        indexer_key_dim: cfg.indexer.map_or(0, |i| (i.kv_heads * i.head_dim) as u32),
        indexer_compress_tokens: cfg.indexer.map_or(0, |i| i.compress_ratio as u32),
        ngram_conv_columns: cfg.ngram.map_or(0, |n| n.conv_state_tokens() as u32),
        ngram_conv_channels: cfg.ngram.map_or(0, |_| cfg.residual_width() as u32),
        // GitHub #812: Qwen3.8-27B's drafter where none is named; GitHub
        // #814: Qwen4-35B-A3B's, whose window is its own.
        dflash2: dflash2.map_or(std::ptr::null(), |d| d as *const _),
    }
}

/// The geometry a [`SeqPool`] is built from — everything
/// `ignis_seq_pool_create` needs beyond what [`ModelConfig`] already
/// carries.
pub struct SeqPoolBudget {
    /// The KV storage format the pool's planes hold (ADR 0022, GitHub
    /// #122). Fixed for the life of the load: it decides the planes, and so
    /// how many tokens the page count below is worth.
    pub kv_format: KvFormat,
    /// The physical KV page count this pool holds — what a byte budget
    /// bought under `kv_format` ([`crate::kv_format::plan_kv_pool`], whose
    /// arithmetic is the leaf's own `ignis_paged_kv_page_budget`).
    pub kv_page_group_count: u32,
    /// The largest single sequence's KV reservation, in tokens.
    pub max_context_tokens: u32,
    /// Max concurrent sequences (KV block-table rows == GDN lane slots).
    pub slot_count: u32,
    /// Device retained slots past the lanes (GitHub #211): a lane's mutable
    /// state each, no KV block-table row, never handed to a sequence.
    pub retained_slot_count: u32,
    /// Host retained slots after them (GitHub #281): the same images, in
    /// one pinned host block reserved at load.
    pub retained_host_slot_count: u32,
}

/// A device-resident pool of sequence state (paged KV pages + GDN slots).
///
/// Not `Send`/`Sync` (the default for a raw-pointer field): the leaf does
/// no internal locking, so `alloc`/`release` from more than one thread at a
/// time is not defined. A single scheduler thread drives it, matching every
/// other handle in this crate (`Model`, `CudaDevice`).
pub struct SeqPool {
    handle: *mut ffi::IgnisSeqPool,
}

impl SeqPool {
    /// Build the pool from a model's GDN geometry and a caller-sized
    /// budget (P1-19).
    pub fn create(cfg: &ModelConfig, budget: &SeqPoolBudget) -> Result<Self, String> {
        Self::create_with_speculation(cfg, budget, None)
    }

    /// [`SeqPool::create`] for a load with speculation (P5-03, GitHub #152):
    /// with `Some`, every slot also owns that backend's per-sequence drafter
    /// state — for DFlash2 its window — which
    /// snapshot, restore and prefix clone carry like the GDN slot. The
    /// backend must be the one the model was loaded with; the leaf refuses a
    /// prefill or decode that pairs them otherwise.
    pub fn create_with_speculation(
        cfg: &ModelConfig,
        budget: &SeqPoolBudget,
        speculative_backend: Option<crate::SpeculativeBackend>,
    ) -> Result<Self, String> {
        Self::create_with_drafter(cfg, budget, speculative_backend, None)
    }

    /// [`SeqPool::create_with_speculation`] whose DFlash2 window is the
    /// drafter `dflash2`'s (GitHub #814), or the 27B's where `None`.
    pub fn create_with_drafter(
        cfg: &ModelConfig,
        budget: &SeqPoolBudget,
        speculative_backend: Option<crate::SpeculativeBackend>,
        dflash2: Option<&crate::dflash2_geometry::Dflash2Geometry>,
    ) -> Result<Self, String> {
        let spec = pool_spec(cfg, budget, speculative_backend, dflash2);
        let mut handle: *mut ffi::IgnisSeqPool = std::ptr::null_mut();
        let rc = unsafe { ffi::ignis_seq_pool_create(&spec, &mut handle) };
        if rc != 0 || handle.is_null() {
            return Err(last_error());
        }
        Ok(Self { handle })
    }

    /// What [`SeqPool::create_with_speculation`] would build from the same
    /// arguments, planned without allocating (GitHub #210): the KV arena,
    /// every slot's state, and what one checkpoint capture costs. The load's
    /// VRAM plan sizes the KV pool from this before any pool exists.
    pub fn plan(
        cfg: &ModelConfig,
        budget: &SeqPoolBudget,
        speculative_backend: Option<crate::SpeculativeBackend>,
    ) -> Result<IgnisSeqPoolPlan, String> {
        Self::plan_with_drafter(cfg, budget, speculative_backend, None)
    }

    /// [`SeqPool::plan`] of [`SeqPool::create_with_drafter`]'s pool.
    pub fn plan_with_drafter(
        cfg: &ModelConfig,
        budget: &SeqPoolBudget,
        speculative_backend: Option<crate::SpeculativeBackend>,
        dflash2: Option<&crate::dflash2_geometry::Dflash2Geometry>,
    ) -> Result<IgnisSeqPoolPlan, String> {
        let spec = pool_spec(cfg, budget, speculative_backend, dflash2);
        let mut plan = IgnisSeqPoolPlan::default();
        let rc = unsafe { ffi::ignis_seq_pool_plan(&spec, &mut plan) };
        if rc != 0 {
            return Err(last_error());
        }
        Ok(plan)
    }

    /// The snapshot blob format version this pool writes and accepts: the
    /// 27B layout's [`snapshot_format_version`], or Flash-Next's own when
    /// the pool carries its indexer and n-gram sections (spec flash-next/05).
    /// A blob identity names this one, so a blob never crosses families.
    pub fn snapshot_format_version(&self) -> u32 {
        unsafe { ffi::ignis_seq_pool_snapshot_format_version(self.handle) }
    }

    /// Pool-wide geometry + live usage.
    pub fn stats(&self) -> IgnisSeqPoolStats {
        let mut stats = IgnisSeqPoolStats::default();
        let rc = unsafe { ffi::ignis_seq_pool_stats(self.handle, &mut stats) };
        assert_eq!(rc, 0, "ignis_seq_pool_stats: null handle (unreachable — SeqPool always holds one)");
        stats
    }

    /// Reserve a slot: KV pages for `context_tokens` plus its GDN state,
    /// zeroed before return. `Err` (the pool left unchanged) on a bad
    /// argument or exhaustion (no free slot, or not enough free KV pages).
    pub fn alloc(&self, context_tokens: u32) -> Result<Seq<'_>, String> {
        let mut handle: *mut ffi::IgnisSeq = std::ptr::null_mut();
        let rc = unsafe { ffi::ignis_seq_alloc(self.handle, context_tokens, &mut handle) };
        if rc != 0 || handle.is_null() {
            return Err(last_error());
        }
        Ok(Seq {
            handle,
            pool: self.handle,
            _pool: PhantomData,
        })
    }

    /// Reserve a slot that **claims `prefix`** (P4-10, GitHub #126): its
    /// leading pages are the prefix's own physical KV pages, shared rather
    /// than copied, and its mutable state is a device-to-device clone of the
    /// prefix's. The returned sequence stands exactly where the publisher
    /// stood, so it prefills only its tail.
    ///
    /// `context_tokens` is the whole reservation, prefix included, and must
    /// leave at least one page of its own to write into. `Err` (nothing
    /// allocated) on a bad argument or exhaustion.
    pub fn alloc_shared<'a>(
        &'a self,
        context_tokens: u32,
        prefix: &SeqPrefix<'a>,
    ) -> Result<Seq<'a>, String> {
        let mut handle: *mut ffi::IgnisSeq = std::ptr::null_mut();
        let rc = unsafe {
            ffi::ignis_seq_alloc_shared(self.handle, context_tokens, prefix.handle, &mut handle)
        };
        if rc != 0 || handle.is_null() {
            return Err(last_error());
        }
        Ok(Seq {
            handle,
            pool: self.handle,
            _pool: PhantomData,
        })
    }

    /// Reserve a slot that **claims `checkpoint`** (GitHub #186, ADR 0029):
    /// the whole pages below its generation opener are the shared prefix's
    /// own physical pages, the rest is a fresh zeroed reservation, the
    /// mutable state is a device-to-device clone of the checkpoint's image,
    /// and the partial page the opener ends inside is copied into the first
    /// page this sequence owns.
    ///
    /// The returned sequence stands exactly where the capturing one stood at
    /// its opener, so it prefills only from there on. A claim never consumes
    /// the checkpoint: N claimants all succeed, which is what makes a retry,
    /// a regenerate and two forks of one history all hit.
    ///
    /// `context_tokens` is the whole reservation, the shared pages included,
    /// and must leave at least one page of its own. `Err` (nothing
    /// allocated) on a bad argument or exhaustion.
    pub fn alloc_from_checkpoint<'a>(
        &'a self,
        context_tokens: u32,
        checkpoint: &SeqCheckpoint<'a>,
    ) -> Result<Seq<'a>, String> {
        let mut handle: *mut ffi::IgnisSeq = std::ptr::null_mut();
        let rc = unsafe {
            ffi::ignis_seq_alloc_from_checkpoint(
                self.handle,
                context_tokens,
                checkpoint.handle,
                &mut handle,
            )
        };
        if rc != 0 || handle.is_null() {
            return Err(last_error());
        }
        Ok(Seq {
            handle,
            pool: self.handle,
            _pool: PhantomData,
        })
    }

    /// Copy `seq`'s mutable state — GDN conv and recurrent state, penalty
    /// counts, the drafter's window — into retained slot
    /// `slot`, device to device (GitHub #211). `seq` is read, never changed;
    /// its progress and KV pages are not part of a retained slot.
    ///
    /// `Err` for a sequence not drawn from this pool, a slot past the pool's
    /// retained slots, or a sequence mid-chunk
    /// ([`NOT_AT_BOUNDARY`](SeqTransferError::is_not_at_boundary)).
    pub fn retained_store(&self, seq: &Seq<'_>, slot: &RetainedSlot) -> Result<(), SeqTransferError> {
        let rc = unsafe { ffi::ignis_seq_retained_store(self.handle, seq.handle, slot.index()) };
        if rc == 0 { Ok(()) } else { Err(transfer_error(rc)) }
    }

    /// Copy retained slot `slot`'s state into `seq`'s own, device to device
    /// (GitHub #211). The slot keeps it. Refuses as
    /// [`SeqPool::retained_store`] does.
    pub fn retained_load(&self, slot: &RetainedSlot, seq: &mut Seq<'_>) -> Result<(), SeqTransferError> {
        let rc = unsafe { ffi::ignis_seq_retained_load(self.handle, slot.index(), seq.handle) };
        if rc == 0 { Ok(()) } else { Err(transfer_error(rc)) }
    }

    /// The raw handle (for the GDN layer ABI, GitHub #58). `pub(crate)`: never
    /// exposed outside this crate (mirrors the handle's C-ABI opacity).
    pub(crate) fn handle(&self) -> *mut ffi::IgnisSeqPool {
        self.handle
    }

    /// A fence after every window issued on this pool's transfer stream so
    /// far (spec vram-budget/03).
    pub fn fence(&self) -> Result<u64, String> {
        let mut fence = 0;
        let rc = unsafe {
            ffi::ignis_seq_pool_fence(self.handle, ffi::ignis_seq_pool_transfer_stream(self.handle), &mut fence)
        };
        if rc == 0 { Ok(fence) } else { Err(last_error()) }
    }

    /// Whether `fence` has passed: every window before it landed. A passed
    /// fence is retired, and asking again is an error. Never blocks.
    pub fn fence_passed(&self, fence: u64) -> Result<bool, String> {
        match unsafe { ffi::ignis_seq_pool_fence_query(self.handle, fence) } {
            1 => Ok(true),
            0 => Ok(false),
            _ => Err(last_error()),
        }
    }

    /// Block until `fence` has passed, and retire it.
    pub fn fence_wait(&self, fence: u64) -> Result<(), String> {
        let rc = unsafe { ffi::ignis_seq_pool_fence_wait(self.handle, fence) };
        if rc == 0 { Ok(()) } else { Err(last_error()) }
    }
}

/// One window of a blob (spec vram-budget/03): `bytes` bytes from `offset`
/// of a `blob_bytes`-byte blob. Its copies go on the pool's transfer stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    pub offset: u64,
    pub bytes: u64,
    pub blob_bytes: u64,
}

impl Window {
    fn ffi(self, pool: *mut ffi::IgnisSeqPool) -> ffi::IgnisSeqTransfer {
        ffi::IgnisSeqTransfer {
            offset: self.offset,
            bytes: self.bytes,
            blob_bytes: self.blob_bytes,
            stream: unsafe { ffi::ignis_seq_pool_transfer_stream(pool) },
        }
    }
}

/// What the leaf allocates while serving, by what made it (GitHub #211,
/// `enum ignis_alloc_kind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AllocKind {
    /// A shared prefix's mutable-state image, per prefix publish. Nothing
    /// counts here since GitHub #215: the image lives in a retained slot.
    PrefixImage,
    /// A prompt checkpoint's mutable-state image, per checkpoint capture;
    /// zero since GitHub #215, as above.
    CheckpointImage,
    /// A prompt checkpoint's copy of its partial tail page; zero since GitHub
    /// #215, which takes a KV page of the pool instead.
    CheckpointTailPage,
    /// A pinned host region. Since GitHub #213 that is the KV-RAM arena
    /// itself, counted once at the load; the blobs placed inside it are not
    /// CUDA allocations and count nothing, so this reads zero over a request
    /// mix.
    KvRamArena,
    /// A device region from `ignis_device_alloc`.
    Device,
}

impl AllocKind {
    pub const ALL: [AllocKind; 5] = [
        AllocKind::PrefixImage,
        AllocKind::CheckpointImage,
        AllocKind::CheckpointTailPage,
        AllocKind::KvRamArena,
        AllocKind::Device,
    ];

    fn abi_code(self) -> i32 {
        match self {
            AllocKind::PrefixImage => 0,
            AllocKind::CheckpointImage => 1,
            AllocKind::CheckpointTailPage => 2,
            AllocKind::KvRamArena => 3,
            AllocKind::Device => 4,
        }
    }
}

/// Allocations and frees of one [`AllocKind`], counted by the leaf.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AllocCount {
    pub allocs: u64,
    pub frees: u64,
    /// Bytes of every counted allocation (a free is counted, not sized).
    pub alloc_bytes: u64,
}

impl AllocCount {
    /// What happened between `earlier` and this read.
    pub fn since(&self, earlier: &AllocCount) -> AllocCount {
        AllocCount {
            allocs: self.allocs - earlier.allocs,
            frees: self.frees - earlier.frees,
            alloc_bytes: self.alloc_bytes - earlier.alloc_bytes,
        }
    }
}

/// The leaf's counts of `kind` since the process started (GitHub #211).
/// Process-wide: a reader takes the difference of two reads.
pub fn alloc_count(kind: AllocKind) -> AllocCount {
    let mut out = ffi::IgnisAllocCount::default();
    let rc = unsafe { ffi::ignis_alloc_counts(kind.abi_code(), &mut out) };
    assert_eq!(rc, 0, "ignis_alloc_counts: every AllocKind is a kind the leaf counts");
    AllocCount {
        allocs: out.allocs,
        frees: out.frees,
        alloc_bytes: out.alloc_bytes,
    }
}

/// A captured **prompt checkpoint** (GitHub #186, ADR 0029): one reference
/// to the shared prefix holding the whole pages below a generation opener,
/// plus the mutable state at the opener in a retained slot and the partial
/// page the opener ends inside in a page of the pool (GitHub #215).
///
/// It outlives the request that captured it — that is the point: the next
/// turn of a conversation arrives long after. Dropping the handle gives back
/// the slot and the page and lets go of the prefix, whose pages return to the
/// pool only if nothing else is standing on them.
///
/// Borrows its [`SeqPool`] for the same reason [`Seq`] and [`SeqPrefix`] do:
/// the flat C ABI frees the pool regardless of what is still drawn from it.
#[derive(Debug)]
pub struct SeqCheckpoint<'a> {
    handle: *mut ffi::IgnisSeqCheckpoint,
    pool: *mut ffi::IgnisSeqPool,
    _pool: PhantomData<&'a SeqPool>,
}

impl SeqCheckpoint<'_> {
    /// The checkpoint's reach, what it costs, and what its claims have
    /// actually cost (ADR 0024 asks for the transfer to be measured rather
    /// than assumed).
    pub fn stats(&self) -> IgnisSeqCheckpointStats {
        let mut stats = IgnisSeqCheckpointStats::default();
        let rc = unsafe { ffi::ignis_seq_checkpoint_stats(self.handle, &mut stats) };
        assert_eq!(
            rc, 0,
            "ignis_seq_checkpoint_stats: null handle (unreachable — SeqCheckpoint always holds one)"
        );
        stats
    }

    /// The whole pages below the opener `sequence` -- the sequence that
    /// captured this checkpoint -- lent to a pages-only link (GitHub #306): the
    /// pages the checkpoint stands on past those the sequence shares, which a
    /// lender holds as its own until it is released. 0 for a checkpoint
    /// standing on a prefix.
    pub fn lent_by(&self, sequence: &Seq<'_>) -> u32 {
        self.stats().pages.saturating_sub(sequence.stats().shared_pages)
    }

    /// Bytes the checkpoint needs as a materialized whole-sequence blob in
    /// KV-RAM: shared prefix pages included, not referenced.
    pub fn snapshot_bytes(&self) -> Result<u64, SeqTransferError> {
        let mut bytes = 0;
        let rc = unsafe {
            ffi::ignis_seq_checkpoint_snapshot_size(self.pool, self.handle, &mut bytes)
        };
        if rc == 0 { Ok(bytes) } else { Err(transfer_error(rc)) }
    }

    /// Materialize this checkpoint into a host blob without consuming it.
    pub fn snapshot_into(&self, dst: &mut [u8]) -> Result<(), SeqTransferError> {
        let rc = unsafe {
            ffi::ignis_seq_checkpoint_snapshot(
                self.pool,
                self.handle,
                dst.as_mut_ptr().cast(),
                dst.len() as u64,
                std::ptr::null(),
            )
        };
        if rc == 0 { Ok(()) } else { Err(transfer_error(rc)) }
    }

    /// One window of [`SeqCheckpoint::snapshot_into`]'s blob into `dst`, its
    /// copies issued on the pool's transfer stream (spec vram-budget/03).
    ///
    /// # Safety
    /// `dst` is written after this returns: it must stay alive, and unread,
    /// until a fence taken after this call ([`SeqPool::fence`]) has passed.
    pub unsafe fn snapshot_window(&self, window: Window, dst: &mut [u8]) -> Result<(), SeqTransferError> {
        let transfer = window.ffi(self.pool);
        let rc = unsafe {
            ffi::ignis_seq_checkpoint_snapshot(self.pool, self.handle, dst.as_mut_ptr().cast(), dst.len() as u64, &transfer)
        };
        if rc == 0 { Ok(()) } else { Err(transfer_error(rc)) }
    }

    /// Detach the compile-time borrow tying this checkpoint to its pool,
    /// exactly as [`Seq::into_static`] and [`SeqPrefix::into_static`] do and
    /// for the same reason: a checkpoint outlives the stack frame — and the
    /// request — that captured it.
    ///
    /// # Safety
    /// The caller must keep the originating [`SeqPool`] alive (not dropped)
    /// for as long as the returned handle exists or is dropped.
    pub unsafe fn into_static(self) -> SeqCheckpoint<'static> {
        let handle = self.handle;
        let pool = self.pool;
        std::mem::forget(self);
        SeqCheckpoint {
            handle,
            pool,
            _pool: PhantomData,
        }
    }
}

impl Drop for SeqCheckpoint<'_> {
    fn drop(&mut self) {
        unsafe { ffi::ignis_seq_checkpoint_release(self.pool, self.handle) };
    }
}

// Moved into the scheduler adapter's `Mutex`-guarded checkpoint map, never
// shared by reference across threads — the same contract `Seq` carries.
unsafe impl Send for SeqCheckpoint<'_> {}

/// A published shared prefix: physical KV pages a leaf-owned refcount keeps
/// alive, plus the mutable state a claimant clones (P4-10, GitHub #126, ADR
/// 0024).
///
/// The pages are charged to the pool **once**, however many sequences claim
/// them, and come back when the last holder releases — this handle counts as
/// one holder and every sequence allocated against it as one more, so a
/// prefix outlives the request that published it. Dropping the handle
/// releases only the handle's own reference.
///
/// Borrows its [`SeqPool`] for the same reason [`Seq`] does: the flat C ABI
/// frees the pool regardless of what is still drawn from it.
#[derive(Debug)]
pub struct SeqPrefix<'a> {
    handle: *mut ffi::IgnisSeqPrefix,
    pool: *mut ffi::IgnisSeqPool,
    _pool: PhantomData<&'a SeqPool>,
}

impl SeqPrefix<'_> {
    /// The prefix's size, its live holders, and what its most recent clone
    /// actually cost (ADR 0024 asks for the clone to be measured rather than
    /// assumed).
    pub fn stats(&self) -> IgnisSeqPrefixStats {
        let mut stats = IgnisSeqPrefixStats::default();
        let rc = unsafe { ffi::ignis_seq_prefix_stats(self.handle, &mut stats) };
        assert_eq!(
            rc, 0,
            "ignis_seq_prefix_stats: null handle or a pages-only link (unreachable — SeqPrefix always holds a published one)"
        );
        stats
    }

    /// Bytes this prefix occupies as a materialized whole-sequence blob in
    /// KV-RAM: every page of its chain, its image and its progress (GitHub
    /// #190).
    pub fn snapshot_bytes(&self) -> Result<u64, SeqTransferError> {
        let mut bytes = 0;
        let rc = unsafe { ffi::ignis_seq_prefix_snapshot_size(self.pool, self.handle, &mut bytes) };
        if rc == 0 { Ok(bytes) } else { Err(transfer_error(rc)) }
    }

    /// Materialize this prefix into a host blob without consuming it — the
    /// blob its publisher would have written standing on it, which a fresh
    /// sequence restores and publishes again.
    pub fn snapshot_into(&self, dst: &mut [u8]) -> Result<(), SeqTransferError> {
        let rc = unsafe {
            ffi::ignis_seq_prefix_snapshot(
                self.pool,
                self.handle,
                dst.as_mut_ptr().cast(),
                dst.len() as u64,
                std::ptr::null(),
            )
        };
        if rc == 0 { Ok(()) } else { Err(transfer_error(rc)) }
    }

    /// One window of [`SeqPrefix::snapshot_into`]'s blob into `dst`, its
    /// copies issued on the pool's transfer stream (spec vram-budget/03).
    ///
    /// # Safety
    /// As [`SeqCheckpoint::snapshot_window`].
    pub unsafe fn snapshot_window(&self, window: Window, dst: &mut [u8]) -> Result<(), SeqTransferError> {
        let transfer = window.ffi(self.pool);
        let rc = unsafe {
            ffi::ignis_seq_prefix_snapshot(self.pool, self.handle, dst.as_mut_ptr().cast(), dst.len() as u64, &transfer)
        };
        if rc == 0 { Ok(()) } else { Err(transfer_error(rc)) }
    }

    /// Detach the compile-time borrow tying this prefix to its pool, exactly
    /// as [`Seq::into_static`] does and for the same reason: a prefix
    /// outlives the stack frame that published it.
    ///
    /// # Safety
    /// The caller must keep the originating [`SeqPool`] alive (not dropped)
    /// for as long as the returned handle exists or is dropped.
    pub unsafe fn into_static(self) -> SeqPrefix<'static> {
        let handle = self.handle;
        let pool = self.pool;
        std::mem::forget(self);
        SeqPrefix {
            handle,
            pool,
            _pool: PhantomData,
        }
    }
}

impl Drop for SeqPrefix<'_> {
    fn drop(&mut self) {
        unsafe { ffi::ignis_seq_prefix_release(self.pool, self.handle) };
    }
}

// Moved into the scheduler adapter's `Mutex`-guarded prefix map, never
// shared by reference across threads — the same contract `Seq` carries.
unsafe impl Send for SeqPrefix<'_> {}

impl Drop for SeqPool {
    fn drop(&mut self) {
        unsafe { ffi::ignis_seq_pool_free(self.handle) };
    }
}

/// A live sequence: one slot's KV allocation + GDN state, borrowed from the
/// [`SeqPool`] it was allocated from (the lifetime prevents the pool from
/// being dropped first).
pub struct Seq<'a> {
    handle: *mut ffi::IgnisSeq,
    pool: *mut ffi::IgnisSeqPool,
    _pool: PhantomData<&'a SeqPool>,
}

impl<'a> Seq<'a> {
    /// This sequence's slot, KV page entitlement/mapping and token
    /// capacity.
    pub fn stats(&self) -> IgnisSeqStats {
        let mut stats = IgnisSeqStats::default();
        let rc = unsafe { ffi::ignis_seq_stats(self.handle, &mut stats) };
        assert_eq!(rc, 0, "ignis_seq_stats: null handle (unreachable — Seq always holds one)");
        stats
    }

    /// The token this sequence's next decode round consumes and emits,
    /// or `None` before its prefill (GitHub #302: the host hashes its n-gram
    /// rows before the round).
    pub fn pending_token(&self) -> Option<i32> {
        let token = unsafe { ffi::ignis_seq_pending_token(self.handle) };
        (token >= 0).then_some(token)
    }

    /// Bytes a snapshot of this sequence costs **as it stands now** (ADR
    /// 0024): its written KV history, its GDN recurrent state and conv
    /// taps, its penalty-count row and its progress scalars, plus the
    /// blob's own header.
    ///
    /// It grows with the sequence, so a host tier sizes its buffer per
    /// snapshot rather than once per pool. `Err` with
    /// [`NOT_AT_BOUNDARY`](SeqTransferError::is_not_at_boundary) while the
    /// sequence is mid-chunk.
    pub fn snapshot_bytes(&self) -> Result<u64, SeqTransferError> {
        let mut bytes: u64 = 0;
        let rc = unsafe { ffi::ignis_seq_snapshot_size(self.pool, self.handle, &mut bytes) };
        if rc == 0 {
            Ok(bytes)
        } else {
            Err(transfer_error(rc))
        }
    }

    /// Write this sequence's whole device state into `dst` as an opaque
    /// blob, which must be at least [`Seq::snapshot_bytes`] long.
    ///
    /// A sequence that claims a shared prefix materializes those leading
    /// pages into the blob. The host image is self-contained and restores
    /// without the prefix handle (GitHub #190).
    ///
    /// Synchronous: it returns with every byte already in `dst`. Pinned
    /// host memory is faster and is what the host tier uses (GitHub #125),
    /// but any host slice works. A snapshot is taken only at a chunk
    /// boundary — mid-chunk the call is refused with [`NOT_AT_BOUNDARY`]
    /// rather than capturing state that would restore into a subtly wrong
    /// sequence.
    pub fn snapshot_into(&self, dst: &mut [u8]) -> Result<(), SeqTransferError> {
        let rc = unsafe {
            ffi::ignis_seq_snapshot(
                self.pool,
                self.handle,
                dst.as_mut_ptr() as *mut c_void,
                dst.len() as u64,
                std::ptr::null(),
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(transfer_error(rc))
        }
    }

    /// One window of [`Seq::snapshot_into`]'s blob into `dst`, its copies
    /// issued on the pool's transfer stream and not waited for (spec
    /// vram-budget/03). The windows of one blob, laid end to end, are the
    /// whole call's bytes. `window.blob_bytes` is the size the caller sized
    /// the transfer by; a sequence that has moved since is refused.
    ///
    /// # Safety
    /// `dst` is written after this returns: it must stay alive, and unread,
    /// until a fence taken after this call ([`SeqPool::fence`]) has passed.
    /// The sequence must not be stepped before then either.
    pub unsafe fn snapshot_window(&self, window: Window, dst: &mut [u8]) -> Result<(), SeqTransferError> {
        let transfer = window.ffi(self.pool);
        let rc = unsafe {
            ffi::ignis_seq_snapshot(self.pool, self.handle, dst.as_mut_ptr() as *mut c_void, dst.len() as u64, &transfer)
        };
        if rc == 0 { Ok(()) } else { Err(transfer_error(rc)) }
    }

    /// Feed one window of a blob into this sequence (spec vram-budget/03):
    /// windows in order, the first at 0, `src` holding exactly the window.
    /// The header and the section records are checked before any byte moves
    /// ([`BAD_SNAPSHOT`](SeqTransferError::is_bad_snapshot) ends the restore
    /// and leaves the sequence as it was); the progress scalars land with
    /// the last window. Until then the sequence refuses every step.
    ///
    /// # Safety
    /// `src` is read after this returns: it must stay alive, and unchanged,
    /// until a fence taken after this call ([`SeqPool::fence`]) has passed --
    /// and the sequence must not be stepped, nor released, before the last
    /// window's has.
    pub unsafe fn restore_window(&mut self, window: Window, src: &[u8]) -> Result<(), SeqTransferError> {
        let transfer = window.ffi(self.pool);
        let rc = unsafe {
            ffi::ignis_seq_restore(self.pool, self.handle, src.as_ptr() as *const c_void, src.len() as u64, &transfer)
        };
        if rc == 0 { Ok(()) } else { Err(transfer_error(rc)) }
    }

    /// [`Seq::snapshot_bytes`] then [`Seq::snapshot_into`] over a freshly
    /// allocated buffer — the convenience shape for a test or a caller that
    /// does not pool its host memory.
    pub fn snapshot(&self) -> Result<Vec<u8>, SeqTransferError> {
        let bytes = self.snapshot_bytes()?;
        let mut blob = vec![0u8; bytes as usize];
        self.snapshot_into(&mut blob)?;
        Ok(blob)
    }

    /// Restore this sequence from a blob [`Seq::snapshot`] produced, whose
    /// length must be exactly the blob's own recorded size.
    ///
    /// Whole-sequence, one call: partial restore is not offered, because
    /// GDN state cannot be recomputed without re-running the prefix a
    /// restore exists to avoid (ADR 0024). Every check runs before any byte
    /// is written, so a refusal
    /// ([`BAD_SNAPSHOT`](SeqTransferError::is_bad_snapshot)) leaves this
    /// sequence exactly as it was.
    pub fn restore(&mut self, src: &[u8]) -> Result<(), SeqTransferError> {
        let rc = unsafe {
            ffi::ignis_seq_restore(
                self.pool,
                self.handle,
                src.as_ptr() as *const c_void,
                src.len() as u64,
                std::ptr::null(),
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(transfer_error(rc))
        }
    }

    /// Publish this sequence's first `prefix_tokens` tokens of history as a
    /// shared prefix every sibling with the same prompt head can claim
    /// (P4-10, GitHub #126, ADR 0024).
    ///
    /// `prefix_tokens` must be a whole number of KV pages **and must be
    /// exactly where this sequence stands**: what a claimant receives is the
    /// mutable state at the prefix's end, which a sequence that has run past
    /// it no longer has. So this is called at the chunk boundary that lands
    /// on the prefix, not at the end of a prompt.
    ///
    /// The mutable state is captured into retained slot `retained_slot`
    /// (GitHub #215), which must hold no other prefix's or checkpoint's image;
    /// it is held until the returned handle is dropped.
    ///
    /// The sequence keeps serving and becomes a holder of its own prefix.
    /// `Err` with [`NOT_AT_BOUNDARY`](SeqTransferError::is_not_at_boundary)
    /// when it is mid-chunk or standing anywhere else; `-1` for a prefix that
    /// is not whole pages, a sequence that already claims one, or a
    /// reservation the prefix would consume entirely.
    /// The returned prefix borrows the **pool**, not this sequence: it
    /// outlives the request that published it (that is the point — a
    /// claimant may arrive long after), and the publisher keeps serving
    /// meanwhile.
    pub fn publish_prefix(
        &mut self,
        prefix_tokens: u32,
        retained_slot: u32,
    ) -> Result<SeqPrefix<'a>, SeqTransferError> {
        let mut handle: *mut ffi::IgnisSeqPrefix = std::ptr::null_mut();
        let rc = unsafe {
            ffi::ignis_seq_prefix_publish(
                self.pool,
                self.handle,
                prefix_tokens,
                retained_slot,
                &mut handle,
            )
        };
        if rc != 0 || handle.is_null() {
            return Err(transfer_error(if rc == 0 { -1 } else { rc }));
        }
        Ok(SeqPrefix {
            handle,
            pool: self.pool,
            _pool: PhantomData,
        })
    }

    /// Capture this sequence's state at `opener_tokens` as a **prompt
    /// checkpoint** (GitHub #186, ADR 0029), so a later request whose prompt
    /// extends this one's resumes there instead of prefilling it again.
    ///
    /// The sequence must stand exactly at `opener_tokens`, at a chunk
    /// boundary. The whole pages below the opener it holds as its own -- past
    /// whatever prefix it stands on -- are lent to a **pages-only link**
    /// chained over that prefix (GitHub #306, ADR 0029):
    /// no image, no handle, held by the sequence and the checkpoint, and the
    /// link's own once the sequence is released. The state
    /// goes into retained slot `retained_slot` (GitHub #215), which must hold
    /// no other image, and the page the opener ends inside into one page of the
    /// pool: nothing is allocated. The capture changes nothing about the
    /// sequence -- not its reservation, not its block-table row -- so it goes
    /// on prefilling and decoding as if it had not been asked, and a request
    /// cancelled after this keeps its checkpoint.
    ///
    /// The returned checkpoint borrows the **pool**, not this sequence: it
    /// outlives the request that captured it, which is the whole point.
    ///
    /// `Err` on an opener inside the first page of a sequence holding no
    /// shared prefix, or inside the pages it shares, a position that is not
    /// the opener ([`NOT_AT_BOUNDARY`]), or a device allocation failure.
    /// Nothing is allocated or changed on any failure: a refused capture
    /// costs the caller nothing, which is what lets it be treated as a bet.
    pub fn capture_checkpoint(
        &mut self,
        opener_tokens: u32,
        retained_slot: u32,
    ) -> Result<SeqCheckpoint<'a>, SeqTransferError> {
        let mut handle: *mut ffi::IgnisSeqCheckpoint = std::ptr::null_mut();
        let rc = unsafe {
            ffi::ignis_seq_checkpoint_capture(
                self.pool,
                self.handle,
                opener_tokens,
                retained_slot,
                &mut handle,
            )
        };
        if rc != 0 || handle.is_null() {
            return Err(transfer_error(if rc == 0 { -1 } else { rc }));
        }
        Ok(SeqCheckpoint {
            handle,
            pool: self.pool,
            _pool: PhantomData,
        })
    }

    /// The raw handle (for the GDN layer ABI, GitHub #58). `pub(crate)`: never
    /// exposed outside this crate (mirrors the handle's C-ABI opacity).
    pub(crate) fn handle(&self) -> *mut ffi::IgnisSeq {
        self.handle
    }

    /// Test-only diagnostic for the #119 hq-e8-2b fixture capture
    /// (`crates/core/tests/hq_kv_fixture_capture_gpu.rs`): reads back
    /// `row_count` consecutive (position, kv_head) rows of one GQA layer's
    /// K or V plane, starting at `first_position`, as their raw BF16 bit
    /// patterns (`kernel/include/ignis_kv_capture.h`).
    ///
    /// Gated behind the non-default `kv-capture` feature (never enabled in
    /// a production build, see this crate's `Cargo.toml`) -- that gate,
    /// not the `pub` visibility below, is what keeps this off the engine's
    /// forward-pass ABI. `pub` rather than `pub(crate)` only because it is
    /// exercised from an integration test in `crates/core/tests/` (outside
    /// this crate's privacy boundary); no production caller uses it, and
    /// it exists only so the committed fixture can be re-captured if the
    /// artifact or the capture prompt ever changes. `gqa_layer_ordinal` is
    /// `Seq`/`ignis_seq_internal.h`'s own 0..kIgnisGqaLayerCount-1 index,
    /// not an absolute backbone layer; `role` is 0 for K, 1 for V;
    /// `head_dim` must match the pool's actual geometry (the leaf
    /// validates it rather than trusting it silently).
    #[cfg(feature = "kv-capture")]
    pub fn capture_kv_rows_for_test(
        &self,
        gqa_layer_ordinal: i32,
        role: i32,
        kv_head: i32,
        first_position: i32,
        row_count: i32,
        head_dim: i32,
    ) -> Result<Vec<u16>, String> {
        let mut out = vec![0u16; (row_count.max(0) as usize) * (head_dim.max(0) as usize)];
        let rc = unsafe {
            ffi::ignis_kv_capture_rows(
                self.pool,
                self.handle,
                gqa_layer_ordinal,
                role,
                kv_head,
                first_position,
                row_count,
                head_dim,
                out.as_mut_ptr(),
            )
        };
        if rc == 0 {
            Ok(out)
        } else {
            Err(kv_capture_last_error())
        }
    }

    /// Detach the compile-time borrow tying this sequence to its pool
    /// (GitHub #61 / P1-25): the production leaf keeps a sequence alive for
    /// a whole request, well past the stack frame that called
    /// [`SeqPool::alloc`], so a lifetime parameter cannot express the
    /// relationship across the `ignis-runtime` crate boundary. The pool's C
    /// handle is a raw pointer either way — `into_static` only removes the
    /// Rust-side borrow-checker tie, not a real one.
    ///
    /// # Safety
    /// The caller must keep the originating [`SeqPool`] alive (not
    /// dropped) for as long as the returned handle exists or is dropped.
    pub unsafe fn into_static(self) -> Seq<'static> {
        let handle = self.handle;
        let pool = self.pool;
        std::mem::forget(self);
        Seq {
            handle,
            pool,
            _pool: PhantomData,
        }
    }
}

impl Drop for Seq<'_> {
    fn drop(&mut self) {
        unsafe { ffi::ignis_seq_release(self.pool, self.handle) };
    }
}

/// The KV-RAM arena (GitHub #213, ADR 0030): the one pinned region every
/// [`PinnedBuffer`] is placed in, held from the load to the end of the
/// process.
///
/// One `cudaHostAlloc` of `--reuse-kv-host-pool-bytes` and no other while serving,
/// which is what fixes the process's shared GPU memory on Windows. The arena
/// is process-wide in the leaf — there is one host tier — so this is a guard
/// over that global, not a handle to one of many.
///
/// **It must outlive every buffer taken from it.** A [`PinnedBuffer`] freed
/// after the guard drops has nowhere to return to; the leaf reports that on
/// stderr rather than corrupting a free list, but it is a bug in the drop
/// order of whatever holds them.
#[derive(Debug)]
pub struct HostPinnedPool {
    capacity_bytes: u64,
}

impl HostPinnedPool {
    /// Pin `bytes` for the tier. `bytes` of 0 pins nothing and leaves the
    /// tier disabled: [`PinnedBuffer::new`] then refuses every request, which
    /// is what a scheduler configured with a zero host budget never asks for.
    ///
    /// The error names the size and `--reuse-kv-host-pool-bytes`, because refusing
    /// the start is the only thing a caller can do with it.
    pub fn create(bytes: u64) -> Result<Self, String> {
        let rc = unsafe { ffi::ignis_host_pinned_pool_create(bytes) };
        if rc != 0 {
            // The leaf's message carries the cause — a host that would not
            // page-lock the region, or an arena already pinned. This adds
            // only what a caller needs to act on it: the size, and what sets
            // it.
            return Err(format!(
                "KV-RAM arena of {bytes} bytes: {} \
                 (--reuse-kv-host-pool-bytes sets this size; 0 disables the tier)",
                last_error()
            ));
        }
        Ok(Self {
            capacity_bytes: bytes,
        })
    }

    /// What [`Self::create`] was asked for. 0 means the tier is disabled.
    pub fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes
    }
}

impl Drop for HostPinnedPool {
    fn drop(&mut self) {
        // A disabled tier pinned nothing, and the arena is process-wide: a
        // zero-capacity guard that destroyed on drop would take down whatever
        // arena a later load pinned, under its live blobs.
        if self.capacity_bytes != 0 {
            unsafe { ffi::ignis_host_pinned_pool_destroy() };
        }
    }
}

/// The arena's capacity and the bytes its live blobs hold, both 0 when no
/// arena exists. `used` counts what the blobs asked for, not the padding
/// first-fit leaves between them — the same figure the host tier's own byte
/// ledger keeps, so a test can assert the two are equal.
pub fn host_pool_stats() -> (u64, u64) {
    let mut capacity = 0u64;
    let mut used = 0u64;
    let rc = unsafe { ffi::ignis_host_pinned_pool_stats(&mut capacity, &mut used) };
    assert_eq!(rc, 0, "ignis_host_pinned_pool_stats: neither argument is null");
    (capacity, used)
}

/// Whether a blob of `bytes` would find a free span in the arena right now
/// (GitHub #213).
///
/// The probe the scheduler asks before it spills or evicts: `false` both
/// when the arena is too full and when it is merely fragmented, which is the
/// same refusal either way. Asking first is what keeps a refused spill free
/// of device work — the alternative is to snapshot and then discover there
/// is nowhere to put it. `false` for a `bytes` of 0 and when the tier is
/// disabled, neither of which a caller reaches.
pub fn host_blob_fits(bytes: u64) -> bool {
    let mut fits = 0i32;
    let rc = unsafe { ffi::ignis_host_pinned_can_alloc(bytes, &mut fits) };
    rc == 0 && fits != 0
}

/// Why [`PinnedBuffer::new`] could not place a blob.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PinnedAllocError {
    /// The arena holds no free span long enough — full, or fragmented
    /// ([`NO_HOST_ROOM`]). Not a failure: the caller gives blobs back and
    /// asks again, or turns the spill away.
    NoRoom,
    /// Anything else, with the leaf's own message: no arena at all, or a
    /// request the ABI refuses.
    Failed(String),
}

impl std::fmt::Display for PinnedAllocError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoRoom => f.write_str("no free span in the KV-RAM arena"),
            Self::Failed(message) => f.write_str(message),
        }
    }
}

/// Pinned (page-locked) host memory (P4-07, GitHub #125): what
/// [`Seq::snapshot_into`] writes into and [`Seq::restore`] reads from when
/// the host tier evicts a sequence. Pinned rather than a plain `Vec<u8>` is
/// what makes the D2H capture and H2D restore run at pinned PCIe rates
/// (`ignis_seq.h`'s own doc comment on `ignis_seq_snapshot`).
///
/// Since GitHub #213 a buffer is a span of the [`HostPinnedPool`] rather than
/// an allocation of its own, so it costs no `cudaHostAlloc` — and must not
/// outlive that pool.
pub struct PinnedBuffer {
    ptr: *mut c_void,
    len: usize,
}

impl PinnedBuffer {
    /// Place `bytes` in the KV-RAM arena, zeroed by neither this call nor
    /// the leaf — a snapshot always overwrites every byte before it is read
    /// back, so zeroing would only cost time.
    pub fn new(bytes: u64) -> Result<Self, PinnedAllocError> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { ffi::ignis_host_pinned_alloc(bytes, &mut ptr) };
        if rc == NO_HOST_ROOM {
            return Err(PinnedAllocError::NoRoom);
        }
        if rc != 0 || ptr.is_null() {
            return Err(PinnedAllocError::Failed(last_error()));
        }
        Ok(Self {
            ptr,
            len: bytes as usize,
        })
    }
}

impl std::ops::Deref for PinnedBuffer {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        // Safety: `ptr` is a live `ignis_host_pinned_alloc` region of `len`
        // bytes for the lifetime of `self` (freed only in `Drop`).
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }
}

impl std::ops::DerefMut for PinnedBuffer {
    fn deref_mut(&mut self) -> &mut [u8] {
        // Safety: see `Deref` above; `&mut self` guarantees exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.len) }
    }
}

impl AsRef<[u8]> for PinnedBuffer {
    fn as_ref(&self) -> &[u8] {
        self
    }
}

impl AsMut<[u8]> for PinnedBuffer {
    fn as_mut(&mut self) -> &mut [u8] {
        self
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        unsafe { ffi::ignis_host_pinned_free(self.ptr) };
    }
}

// Not `Sync` (the default for a raw-pointer field), but `Send`: a buffer
// moves from the model thread (capture, at eviction) to itself again
// (restore) — never accessed from two threads at once, matching every other
// handle in this module.
unsafe impl Send for PinnedBuffer {}

/// A KV-RAM arena its owner holds (GitHub #303, spec flash-next/05): the
/// same first-fit pinned region as [`HostPinnedPool`], pinned once at load,
/// but owned by one model instance and freed when the last thing holding it
/// drops, rather than held by the process. Flash-Next's host tier lives in
/// one, so nothing of it outlives the model (spec flash-next/05's
/// no-singleton rule).
///
/// Shared by `Arc`: every [`ArenaBuffer`] taken from it holds the arena, so
/// a blob can never outlive the region it sits in, whatever order the maps
/// holding them drop in.
#[derive(Debug)]
pub struct HostArena {
    handle: *mut ffi::IgnisHostArena,
}

// The leaf's arena takes its own lock on every call, so it may be used and
// freed into from any thread.
unsafe impl Send for HostArena {}
unsafe impl Sync for HostArena {}

impl HostArena {
    /// Pin `bytes` (positive). The error names the size and the flag that
    /// sets it, as [`HostPinnedPool::create`]'s does.
    pub fn create(bytes: u64) -> Result<std::sync::Arc<Self>, String> {
        let mut handle = std::ptr::null_mut();
        let rc = unsafe { ffi::ignis_host_arena_create(bytes, &mut handle) };
        if rc != 0 || handle.is_null() {
            return Err(format!(
                "KV-RAM arena of {bytes} bytes: {} \
                 (--reuse-kv-host-pool-bytes sets this size; 0 disables the tier)",
                last_error()
            ));
        }
        Ok(std::sync::Arc::new(Self { handle }))
    }

    /// The arena's capacity and the bytes its live blobs hold (what they
    /// asked for, as [`host_pool_stats`] counts).
    pub fn stats(&self) -> (u64, u64) {
        let (mut capacity, mut used) = (0u64, 0u64);
        let rc = unsafe { ffi::ignis_host_arena_stats(self.handle, &mut capacity, &mut used) };
        assert_eq!(rc, 0, "ignis_host_arena_stats: no argument is null");
        (capacity, used)
    }

    /// Whether a blob of `bytes` would find a free span right now: `false`
    /// when the arena is full or fragmented, and for a `bytes` of 0.
    pub fn fits(&self, bytes: u64) -> bool {
        let mut fits = 0i32;
        let rc = unsafe { ffi::ignis_host_arena_can_alloc(self.handle, bytes, &mut fits) };
        rc == 0 && fits != 0
    }

    /// Place `bytes` in the arena, not zeroed (a snapshot overwrites every
    /// byte before it is read back).
    pub fn alloc(self: &std::sync::Arc<Self>, bytes: u64) -> Result<ArenaBuffer, PinnedAllocError> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { ffi::ignis_host_arena_alloc(self.handle, bytes, &mut ptr) };
        if rc == NO_HOST_ROOM {
            return Err(PinnedAllocError::NoRoom);
        }
        if rc != 0 || ptr.is_null() {
            return Err(PinnedAllocError::Failed(last_error()));
        }
        Ok(ArenaBuffer { arena: std::sync::Arc::clone(self), ptr, len: bytes as usize })
    }
}

impl Drop for HostArena {
    fn drop(&mut self) {
        unsafe { ffi::ignis_host_arena_free(self.handle) };
    }
}

/// A span of a [`HostArena`], released to it on drop. Holds the arena, so
/// the region outlives the buffer.
pub struct ArenaBuffer {
    arena: std::sync::Arc<HostArena>,
    ptr: *mut c_void,
    len: usize,
}

impl std::ops::Deref for ArenaBuffer {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        // Safety: `ptr` is a live span of `len` bytes of `arena`, which this
        // buffer keeps alive; released only in `Drop`.
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }
}

impl std::ops::DerefMut for ArenaBuffer {
    fn deref_mut(&mut self) -> &mut [u8] {
        // Safety: see `Deref` above; `&mut self` guarantees exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.len) }
    }
}

impl AsRef<[u8]> for ArenaBuffer {
    fn as_ref(&self) -> &[u8] {
        self
    }
}

impl AsMut<[u8]> for ArenaBuffer {
    fn as_mut(&mut self) -> &mut [u8] {
        self
    }
}

impl Drop for ArenaBuffer {
    fn drop(&mut self) {
        unsafe { ffi::ignis_host_arena_release(self.arena.handle, self.ptr) };
    }
}

// `Send` as `PinnedBuffer`: one owner at a time, and the arena it returns to
// takes its own lock.
unsafe impl Send for ArenaBuffer {}

// A `Seq` is moved into the scheduler's `Mutex`-guarded live-sequence map
// (never accessed from more than one thread at a time — the engine drives
// every `Compute` call under its own single-owner lock, mirroring
// `SeqPool`'s documented single-thread-driver contract above) but never
// shared by reference across threads, so only `Send` is asserted.
unsafe impl Send for Seq<'_> {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::ModelConfig;

    /// `struct ignis_seq_pool_spec` has no `size` field: both sides pin it
    /// (`kernel/include/ignis_seq.h` static_asserts the same 88 bytes).
    #[test]
    fn the_pool_spec_mirror_is_the_leafs_size() {
        assert_eq!(std::mem::size_of::<ffi::IgnisSeqPoolSpec>(), 88);
        assert_eq!(std::mem::offset_of!(ffi::IgnisSeqPoolSpec, dflash2), 80);
        assert_eq!(std::mem::offset_of!(ffi::IgnisSeqPoolSpec, kv_num_layers), 56);
        assert_eq!(std::mem::offset_of!(ffi::IgnisSeqPoolSpec, ngram_conv_channels), 72);
    }

    /// GitHub #302: a pool holds the K/V of the topology's attention layers.
    #[test]
    fn a_pool_stores_the_topologys_attention_layers() {
        let budget = SeqPoolBudget {
            kv_format: crate::KvFormat::HqE8_2b,
            kv_page_group_count: 8,
            max_context_tokens: 512,
            slot_count: 3,
            retained_slot_count: 0,
            retained_host_slot_count: 0,
        };
        assert_eq!(pool_spec(&ModelConfig::qwen38_27b(), &budget, None, None).kv_num_layers, 16);
        let flash = pool_spec(&ModelConfig::qwen38_flash_next(), &budget, None, None);
        assert_eq!((flash.kv_num_layers, flash.num_kv_heads, flash.head_dim), (12, 2, 256));
        // Spec flash-next/07: the MTP head's attention section, and no drafter window.
        let mtp = pool_spec(&ModelConfig::qwen38_flash_next(), &budget, Some(crate::SpeculativeBackend::Mtp), None);
        assert_eq!((mtp.kv_num_layers, mtp.speculative_backend), (13, 0));
        assert_eq!((flash.gdn_num_layers, flash.gdn_value_heads), (36, 48));
    }

    /// GitHub #619: a 27B pool names the load's drafter, whose slot sections
    /// the leaf lays out by it, and holds the target's 16 attention layers
    /// under every drafter but the MTP head, whose attention state is one
    /// more (GitHub #620); a Flash-Next pool keeps its own rule, its MTP head
    /// one more attention layer and no drafter named.
    #[test]
    fn a_pool_names_the_loads_drafter_and_its_attention_layers() {
        use crate::SpeculativeBackend::{Dflash2, Mtp, VerifyOnly};
        let budget = SeqPoolBudget {
            kv_format: crate::KvFormat::HqE8_2b,
            kv_page_group_count: 8,
            max_context_tokens: 512,
            slot_count: 3,
            retained_slot_count: 0,
            retained_host_slot_count: 0,
        };
        let spec = |cfg: &ModelConfig, backend| {
            let spec = pool_spec(cfg, &budget, backend, None);
            (spec.speculative_backend, spec.kv_num_layers)
        };
        let dense = ModelConfig::qwen38_27b();
        assert_eq!(spec(&dense, None), (0, 16));
        assert_eq!(spec(&dense, Some(Dflash2)), (1, 16));
        assert_eq!(spec(&dense, Some(VerifyOnly)), (2, 16));
        // A 27B pool asked for MTP names it and stores the head's layer last.
        assert_eq!(spec(&dense, Some(Mtp)), (3, 17));
        let flash = ModelConfig::qwen38_flash_next();
        assert_eq!(spec(&flash, None), (0, 12));
        assert_eq!(spec(&flash, Some(Mtp)), (0, 13));
        assert_eq!(spec(&flash, Some(VerifyOnly)), (2, 12));
        // GitHub #806: Qwen4-35B-A3B's pool holds its own 10 attention layers
        // by the same rule, and its head's beside them.
        let qwen4 = ModelConfig::flash_next_from(
            crate::compute::ModelFamily::Qwen4_35bA3b,
            &ignis_artifact::flash_next::FlashNextGeometry::qwen4_35b_a3b(),
        );
        assert_eq!((spec(&qwen4, None), spec(&qwen4, Some(Mtp))), ((0, 10), (0, 11)));
        // The geometry a load's KV pool is planned against is the one the pool
        // holds: the 27B's 16 layers of 4 KV heads of 256 under every drafter
        // but the MTP head, and its 17 under the head.
        for backend in [None, Some(Dflash2), Some(VerifyOnly)] {
            assert_eq!(kv_geometry(&dense, backend), crate::KvGeometry::qwen38_27b(), "{backend:?}");
        }
        assert_eq!(kv_geometry(&dense, Some(Mtp)), crate::KvGeometry { gqa_layers: 17, ..crate::KvGeometry::qwen38_27b() });
        for backend in [None, Some(Dflash2), Some(VerifyOnly), Some(Mtp)] {
            assert_eq!(kv_geometry(&dense, backend).gqa_layers, spec(&dense, backend).1, "{backend:?}");
            assert_eq!(kv_geometry(&flash, backend).gqa_layers, spec(&flash, backend).1, "{backend:?}");
        }
    }

    /// GitHub #622: only a 27B pool built for its MTP head holds pages past
    /// the scheduler's ledger, one a lane and one a retained slot at most;
    /// Flash-Next's head, whose prefix's last entry is its publisher's, holds
    /// none, and neither does any other drafter.
    #[test]
    fn only_the_27bs_mtp_pool_keeps_pages_back_for_its_holders_copies() {
        use crate::SpeculativeBackend::{Dflash2, Mtp, VerifyOnly};
        let dense = ModelConfig::qwen38_27b();
        assert_eq!(holder_page_reserve(&dense, Some(Mtp), 8, 10), 18);
        assert_eq!(holder_page_reserve(&dense, Some(Mtp), 1, 0), 1);
        assert_eq!(holder_lag(&dense, Some(Mtp)), 1);
        for backend in [None, Some(Dflash2), Some(VerifyOnly)] {
            assert_eq!(holder_page_reserve(&dense, backend, 8, 10), 0, "{backend:?}");
            assert_eq!(holder_lag(&dense, backend), 0, "{backend:?}");
        }
        let flash = ModelConfig::qwen38_flash_next();
        for backend in [None, Some(Mtp), Some(VerifyOnly)] {
            assert_eq!(holder_page_reserve(&flash, backend, 3, 4), 0, "{backend:?}");
            assert_eq!(holder_lag(&flash, backend), 0, "{backend:?}");
        }
    }

    /// GitHub #302: a Flash-Next pool carries the indexer's 128-wide keys of
    /// 4-token blocks and the n-gram conv's 9 columns of 4 x 2560; the 27B's
    /// carries neither.
    #[test]
    fn a_flash_next_pool_carries_the_indexer_and_ngram_sections() {
        let budget = SeqPoolBudget {
            kv_format: crate::KvFormat::HqE8_2b,
            kv_page_group_count: 8,
            max_context_tokens: 512,
            slot_count: 3,
            retained_slot_count: 0,
            retained_host_slot_count: 0,
        };
        let flash = pool_spec(&ModelConfig::qwen38_flash_next(), &budget, None, None);
        assert_eq!((flash.indexer_key_dim, flash.indexer_compress_tokens), (128, 4));
        assert_eq!((flash.ngram_conv_columns, flash.ngram_conv_channels), (9, 10_240));
        let dense = pool_spec(&ModelConfig::qwen38_27b(), &budget, None, None);
        assert_eq!((dense.indexer_key_dim, dense.indexer_compress_tokens), (0, 0));
        assert_eq!((dense.ngram_conv_columns, dense.ngram_conv_channels), (0, 0));
    }
}
