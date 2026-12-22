//! ignis-bench's CPU-only integration tests in one executable (GitHub #895):
//! each file here was a test binary of its own, which linked the crate and
//! its dependencies once a file; as modules of this one they link once. A
//! new CPU-only test file goes here, with its `mod` line below. A GPU test
//! (`#[ignore]`d) and a test that needs a process of its own (a `tracing`
//! subscriber it installs or captures through, a signal it raises) stay a
//! file of their own in `tests/` (`docs/agents/testing.md`, "Where tests
//! live").

// The shared test support, compiled once for every module here, which
// reads it as `crate::<name>`.
#[path = "../common/mod.rs"]
mod common;

mod decisions;
mod decisions_twins;
mod expert_cache;
mod flash_next_references_real;
mod flash_next_scorers;
mod g3_cell;
mod gate_report;
mod http_endpoint;
mod oracle_record_compare;
mod overtake;
mod qwen4;
mod qwen4_compare;
mod record_capture;
mod replay_fidelity;
mod replay_load;
mod report_from_json;
mod request_deadline;
mod small_card;
mod sse_reader;
mod structured;
mod text_bank;
mod ttft_cell;
mod ttft_image_real_frontend;
mod ttft_pool;
