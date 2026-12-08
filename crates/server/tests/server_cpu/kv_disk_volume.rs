//! The KV-disk contention tests' volume check (#897), on the CPU: a volume
//! short of the tier and the margin the tier leaves free on it is refused
//! before anything loads, naming the directory, the free space and the need,
//! and the GPU profile's preflight asks the same tier the tests open.

use std::path::Path;

use crate::kv_disk_volume_support as kv_disk_volume;

/// 8 GiB and the 10 GiB margin: what each of the two tests asks.
const EIGHTEEN_GIB: u64 = 19_327_352_832;

#[test]
fn a_volume_with_the_tier_and_its_margin_free_hosts_the_tier() {
    let dir = Path::new("kv-disk-gpu/contention");
    assert_eq!(kv_disk_volume::short_of(dir, EIGHTEEN_GIB, kv_disk_volume::TIER_BYTES), None, "exactly the need");
    assert_eq!(kv_disk_volume::short_of(dir, 70_000_000_000, kv_disk_volume::TIER_BYTES), None, "12-07's second volume");
}

#[test]
fn a_volume_a_byte_short_is_refused_naming_the_directory_its_free_space_and_the_need() {
    let dir = Path::new("kv-disk-gpu/contention");
    let reason = kv_disk_volume::short_of(dir, EIGHTEEN_GIB - 1, kv_disk_volume::TIER_BYTES).expect("a byte short");
    assert!(reason.contains(&dir.display().to_string()), "the directory: {reason}");
    assert!(reason.contains("19327352831 bytes"), "the free space: {reason}");
    assert!(reason.contains("19327352832 bytes"), "the need: {reason}");
}

#[test]
fn the_volume_of_12_07s_first_run_is_refused() {
    let dir = Path::new("kv-disk-gpu/contention-KvDisk");
    let reason = kv_disk_volume::short_of(dir, 11 << 30, kv_disk_volume::TIER_BYTES).expect("about 11 GiB free");
    assert!(reason.contains("11.00 GiB free"), "{reason}");
    assert!(reason.contains("asks 18.00 GiB"), "{reason}");
}

/// The check as the tests call it, off the profile: a volume no disk holds
/// enough of is measured and refused (a skip, `true`); a directory with no
/// volume to measure is not refused, as the profile does not refuse one.
#[test]
fn a_measured_volume_short_of_the_tier_is_refused_and_an_unmeasured_one_is_not() {
    assert!(kv_disk_volume::refuses(&std::env::temp_dir(), u64::MAX), "no volume holds u64::MAX bytes");
    assert!(!kv_disk_volume::refuses(Path::new("no-such-dir-897/kv-disk-gpu"), u64::MAX), "nothing to measure");
}

/// The profile's preflight (`gpu-plan --environment`, #904) asks each file's
/// `needs kv-disk` size of the volume before its lock: the tier the two tests
/// open, or a test the preflight let through refuses itself.
#[test]
fn the_manifest_asks_the_tier_the_contention_tests_open() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mk/gpu-tests.txt");
    let manifest = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display())).replace("\r\n", "\n");
    let size = format!("{}G", kv_disk_volume::TIER_BYTES >> 30);
    for file in ["crates/server/tests/kv_disk_contention_gpu.rs", "crates/server/tests/live_move_contention_gpu.rs"] {
        let asked: Vec<&str> = manifest
            .lines()
            .filter_map(|line| line.strip_prefix("needs kv-disk "))
            .filter(|rest| rest.split_whitespace().skip(1).any(|named| named == file))
            .filter_map(|rest| rest.split_whitespace().next())
            .collect();
        assert_eq!(asked, [size.as_str()], "mk/gpu-tests.txt's needs kv-disk line for {file}");
    }
}
