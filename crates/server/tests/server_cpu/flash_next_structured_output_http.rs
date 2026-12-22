//! `structured_output_http`'s suite a third time, over the mock engine with
//! Flash-Next's identity (GitHub #994, #581): the program Qwen4-35B-A3B
//! serves it from is Flash-Next's, and its calls are written as the 27B's.
//! A file of its own and not a block in `main.rs`: a `#[path]` inside an
//! inline module is read from a directory named after the module, which
//! does not exist, and only Windows resolves `..` through a missing
//! directory.

fn structured_family() -> ignis_core::compute::ModelFamily {
    ignis_core::compute::ModelFamily::FlashNext
}

#[path = "structured_output_http.rs"]
mod structured_output_http;
