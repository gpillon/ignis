//! ignis-runtime's CPU-only integration tests in one executable (GitHub #895):
//! each file here was a test binary of its own, which linked the crate and
//! its dependencies once a file; as modules of this one they link once. A
//! new CPU-only test file goes here, with its `mod` line below. A GPU test
//! (`#[ignore]`d) and a test that needs a process of its own (a `tracing`
//! subscriber it installs or captures through, a signal it raises) stay a
//! file of their own in `tests/` (`docs/agents/testing.md`, "Where tests
//! live").

// The shared test support, compiled once for every module here, which
// reads it as `crate::<name>`.
#[path = "../byte_leaf/mod.rs"]
mod byte_leaf;

mod gpu_profile_margins;
mod kv_disk_transfers;
mod kv_ram_moves;
mod replay_shape;
mod runtime_compute;
