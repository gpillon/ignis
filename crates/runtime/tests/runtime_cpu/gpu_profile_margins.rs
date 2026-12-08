//! The GPU profile's margins (#904): before its lock the profile asks the
//! machine, for each test file of `mk/gpu-tests.txt` with a `needs` line, its
//! size and the need's `margin` line, so a margin there that drifts from the
//! library's own makes the profile pass a run the library then refuses, or
//! refuse one it would host. The manifest is read as text (`crates/gpu-plan`
//! parses it, and has no dependency to see these constants): each `margin`
//! line is the constant, in whole GiB.

use ignis_core::residency::DEFAULT_HOST_MARGIN_BYTES;
use ignis_runtime::kv_disk::VOLUME_MARGIN_BYTES;

#[test]
fn the_manifests_margins_are_the_librarys() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../mk/gpu-tests.txt");
    let manifest = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display())).replace("\r\n", "\n");
    let margins: Vec<&str> = manifest.lines().filter(|line| line.starts_with("margin ")).collect();
    for (need, bytes, why) in [
        ("host-ram", DEFAULT_HOST_MARGIN_BYTES, "the host plan's (ignis_core::residency::DEFAULT_HOST_MARGIN_BYTES)"),
        ("kv-disk", VOLUME_MARGIN_BYTES, "the KV-disk tier's on its volume (ignis_runtime::kv_disk::VOLUME_MARGIN_BYTES)"),
    ] {
        assert_eq!(bytes % (1 << 30), 0, "{why} is no whole GiB: give the manifest's line in bytes, and this test with it");
        let line = format!("margin {need} {}G", bytes >> 30);
        assert!(margins.contains(&line.as_str()), "mk/gpu-tests.txt has no line `{line}`, {why}: it has {margins:?}");
    }
}
