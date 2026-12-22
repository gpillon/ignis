//! `held_tools_http`'s suite a second time, over the mock engine with
//! Qwen4-35B-A3B's identity and call form (GitHub #1008). A file of its own
//! and not a block in `main.rs`: a `#[path]` inside an inline module is read
//! from a directory named after the module, which does not exist, and only
//! Windows resolves `..` through a missing directory.

fn held_family() -> ignis_core::compute::ModelFamily {
    ignis_core::compute::ModelFamily::Qwen4_35bA3b
}

#[path = "held_tools_http.rs"]
mod held_tools_http;
