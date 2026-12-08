//! The KV-disk contention tests' volume (#897). `kv_disk_contention_gpu` and
//! `live_move_contention_gpu`'s KV-disk leg open a tier of [`TIER_BYTES`] in
//! their directory, and the tier leaves [`VOLUME_MARGIN_BYTES`] free on its
//! volume: it cuts its budget at open to the free space above the margin, and
//! turns away a write that would cross it. On a volume short of the two, the
//! spill a test counts on never happens and the test failed downstream ("a
//! spill lost work", "the run went idle first"). So each test asks first what
//! the GPU profile's preflight asks (`gpu-plan --environment`, #904), the tier
//! and the margin, and refuses a shorter volume by name before it loads.
//! Included via `#[path]` by the two tests; `server_cpu`'s `kv_disk_volume`
//! checks the arithmetic, the message, and that `mk/gpu-tests.txt` asks
//! [`TIER_BYTES`] for both files.

// Each binary uses a subset of it.
#![allow(dead_code)]

use std::path::Path;

use ignis_core::gpu_profile;
use ignis_runtime::kv_disk::VOLUME_MARGIN_BYTES;

/// The KV-disk tier both tests open, and what their `needs kv-disk` lines in
/// `mk/gpu-tests.txt` ask beside the margin.
pub const TIER_BYTES: u64 = 8 << 30;

fn gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / (1u64 << 30) as f64)
}

/// Why the volume of `dir`, with `free` bytes free, cannot host a tier of
/// `tier_bytes`: it has less than the tier and the margin the tier leaves free
/// on it, as the profile's preflight counts them. `None` when it can.
pub fn short_of(dir: &Path, free: u64, tier_bytes: u64) -> Option<String> {
    let asks = tier_bytes.saturating_add(VOLUME_MARGIN_BYTES);
    (free < asks).then(|| {
        format!(
            "the KV-disk test volume is short (#897): {} has {} free ({free} bytes), and a {} tier with the {} \
             margin the tier leaves free on its volume asks {} ({asks} bytes); free space there, or name a volume \
             with room in IGNIS_KV_DISK_TEST_DIR",
            dir.display(),
            gib(free),
            gib(tier_bytes),
            gib(VOLUME_MARGIN_BYTES),
            gib(asks),
        )
    })
}

/// Whether the test returns: its directory's volume, measured now, is
/// [`short_of`] a tier of `tier_bytes`, refused through
/// [`gpu_profile::skip_or_fail`] (a skip off the profile, a failure under it).
/// A volume that cannot be measured is not refused, as the profile does not:
/// the tier's open reads it too, and the load's error says so.
pub fn refuses(dir: &Path, tier_bytes: u64) -> bool {
    let Ok(free) = ignis_artifact::volume_free_bytes(dir) else {
        return false;
    };
    short_of(dir, free, tier_bytes).is_some_and(|reason| gpu_profile::skip_or_fail(&reason))
}
