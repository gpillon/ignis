//! GitHub #267 / #577, structurally: the acceptance replay's measurement
//! seams -- the teacher-forced verify round and its forced verdict
//! (`step::decode_program_verify_forced`, the decode options'
//! `forced_tokens`) and the proposal readout (`dflash2_readout`) -- are
//! test-only. No serving path names them: not the runtime that drives the
//! leaf, not the server, not the bench's client, and in the core crate only
//! the modules that define them. The leaf forces a round only when the decode
//! options carry `forced_tokens`, which only the forced round's Rust entry
//! sets; its verify graphs are captured without a recording and refuse one
//! (kernel/src/decode_graph.cu). GitHub #620: the MTP head's proposal readout
//! (`mtp_readout`) and the span readout of the hiddens it reads
//! (`prefill_program_span_hidden`, the prefill options' `out_span_hidden`) are
//! the same kind of seam. GitHub #626: so is the head's chain readout
//! (`mtp_readout::chain`, the leaf's `ignis_mtp_readout_chain`), which the
//! `mtp_readout` name already holds. GitHub #692: so are a teacher-forced
//! round's named shape and drafts (`step::TeacherForcing`, the decode
//! options' `forced_shape_window` and `forced_drafts`, which the leaf reads
//! only beside `forced_tokens` and its verify graphs refuse) and the plain
//! round's logits readout (`dflash2_readout::plain_round_logits`). GitHub
//! #714: so is the seam that fails one mixed round's capture
//! (`step::fail_mixed_capture`, the leaf's
//! `ignis_decode_graph_fail_mixed_capture`). GitHub #716: so are the forced
//! mixes, live and with a host cut (`step::decode_program_verify_mixed` and
//! `decode_program_verify_mixed_cut`), and GitHub #713: the decode options'
//! `forced_lane_shapes`, which only they set. The replays that call the seams
//! are examples (`crates/runtime/examples/`), outside every directory scanned.
//! GitHub #814: the Flash-Next engine's DFlash2 readouts
//! (`flash_next/readout.rs`) define test-only entry points on the seam too.
//! GitHub #872: so do Flash-Next's forced rounds, plain and verify
//! (`step::decode_flash_next_forced`, `decode_flash_next_verify_forced`, the
//! decode options' `forced_tokens` on a Flash-Next load), and the walk the KLD
//! gate's writing route takes through them (`flash_next/writing.rs`). GitHub
//! #878: so does the prompt chunk graphs' test, its spans prefilled at a
//! sequence's frontier (`span_at`, `flash_next/prefill_graphs.rs`).

use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Every `.rs` file under `dir`, recursively.
fn rust_files(dir: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(dir) = pending.pop() {
        for entry in std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else if path.extension().is_some_and(|e| e == "rs") {
                files.push(path);
            }
        }
    }
    files
}

/// The seams' names, as code would call them.
const SEAMS: [&str; 20] = [
    "decode_program_verify_forced",
    "decode_flash_next_forced",
    "decode_flash_next_verify_forced",
    "forced_walk",
    "ForcedWalk",
    "dflash2_readout",
    "forced_tokens",
    "propose_sampled",
    "verify_logits",
    "mtp_readout",
    "prefill_program_span_hidden",
    "out_span_hidden",
    "TeacherForcing",
    "forced_drafts",
    "forced_shape_window",
    "plain_round_logits",
    "fail_mixed_capture",
    "decode_program_verify_mixed",
    "forced_lane_shapes",
    "span_at",
];

/// The core crate's files that define the seams, and its root, which
/// declares the readouts' modules.
const DEFINING: [&str; 5] = ["dflash2_readout.rs", "mtp_readout.rs", "step.rs", "step_abi.rs", "lib.rs"];

/// GitHub #814: the module, under the core crate's sources, of the Flash-Next
/// engine's test-only DFlash2 readouts, kept apart from its serving code;
/// GitHub #872: and of its writing route's forced walk; GitHub #878: and of
/// what its prompt chunk graphs' test drives.
const DEFINING_NESTED: [&str; 3] = ["flash_next/readout.rs", "flash_next/writing.rs", "flash_next/prefill_graphs.rs"];

#[test]
fn no_serving_path_names_the_forced_round_or_the_readout() {
    let root = repo_root();
    let mut scanned = 0;
    let mut offenders = Vec::new();
    for dir in ["crates/core/src", "crates/runtime/src", "crates/server/src", "crates/bench/src"] {
        for path in rust_files(&root.join(dir)) {
            let core = root.join("crates/core/src");
            let defining = dir == "crates/core/src"
                && (path.parent() == Some(&core) && DEFINING.iter().any(|name| path.file_name().is_some_and(|f| f == *name))
                    || DEFINING_NESTED.iter().any(|nested| path.strip_prefix(&core).is_ok_and(|rel| rel == Path::new(nested))));
            if defining {
                continue;
            }
            let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            scanned += 1;
            for (n, line) in text.lines().enumerate() {
                // Code, not the doc comments that point at the seams.
                let code = line.trim_start();
                if code.starts_with("//") {
                    continue;
                }
                if let Some(seam) = SEAMS.iter().find(|seam| code.contains(*seam)) {
                    offenders.push(format!("{}:{}: {seam}: {}", path.display(), n + 1, code));
                }
            }
        }
    }
    assert!(scanned > 100, "scanned only {scanned} files -- wrong root?");
    assert!(offenders.is_empty(), "a serving path names a test-only replay seam:\n{}", offenders.join("\n"));
}
