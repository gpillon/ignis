//! ignis-artifact's CPU-only integration tests in one executable (GitHub #895):
//! each file here was a test binary of its own, which linked the crate and
//! its dependencies once a file; as modules of this one they link once. A
//! new CPU-only test file goes here, with its `mod` line below. A GPU test
//! (`#[ignore]`d) and a test that needs a process of its own (a `tracing`
//! subscriber it installs or captures through, a signal it raises) stay a
//! file of their own in `tests/` (`docs/agents/testing.md`, "Where tests
//! live").

mod chat_render;
mod cuda_runtime_dir;
mod flash_next_converter_fixture;
mod flash_next_geometry;
mod flash_next_mrope_positions;
mod generation_opener;
mod ignis_file;
mod kernel_build_switch;
mod nvfp4_27b;
mod one_tokenization;
mod qwen4_converter_fixture;
mod qwen4_dflash2;
mod qwen4_nvfp4_experts;
mod qwen_image;
mod real_frontend;
mod rmsnorm_weight_convention;
mod sidecar_verify;
mod system_block;
mod trellis_27b;
mod vision_processor;
