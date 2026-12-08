//! The quick tier's manifest, `mk/gpu-tests.txt`, against the tree (#892):
//! every file that holds an `#[ignore]`d test in a crate the GPU profile
//! sweeps is listed, with its tier and areas, or exempt with its reason, and
//! every line names a file, an area and a CTest prefix that exist, and a
//! narrowed file's env knobs are ones its source reads. A new GPU
//! test file cannot be forgotten by the quick tier: this fails until it is
//! listed.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use ignis_gpu_plan::{Tree, check, holds_an_ignored_test, parse};

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A file, as read on any checkout: a Windows one turns LF into CRLF.
fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())).replace("\r\n", "\n")
}

/// Every file under a directory, by its path from the repository's root,
/// build trees and dependencies aside.
fn walk(directory: &Path, relative: &str, files: &mut BTreeSet<String>) {
    let Ok(entries) = std::fs::read_dir(directory) else { return };
    for entry in entries {
        let entry = entry.expect("a directory entry");
        let name = entry.file_name().into_string().expect("a UTF-8 file name");
        let path = format!("{relative}/{name}");
        if entry.file_type().expect("a file type").is_dir() {
            if !(name.starts_with('.') || name == "target" || name == "node_modules" || path == "kernel/build") {
                walk(&entry.path(), &path, files);
            }
        } else {
            files.insert(path);
        }
    }
}

fn tree() -> Tree {
    let root = repo();
    let mut files = BTreeSet::new();
    walk(&root.join("crates"), "crates", &mut files);
    walk(&root.join("kernel"), "kernel", &mut files);
    // The profile sweeps every crate but ignis-speech, whose ignored tests
    // are CPU legs on the study disk: a test file is a `tests/*.rs` target, a
    // library's ignored tests sit in its `src/`.
    let sources: BTreeMap<String, String> = files
        .iter()
        .filter(|path| {
            let parts: Vec<&str> = path.split('/').collect();
            let test_target = parts.len() == 4 && parts[2] == "tests";
            let library = parts.len() >= 4 && parts[2] == "src";
            parts[0] == "crates" && parts[1] != "speech" && path.ends_with(".rs") && (test_target || library)
        })
        .map(|path| (path.clone(), read(&root.join(path))))
        .filter(|(_, source)| holds_an_ignored_test(source))
        .collect();
    let ignored = sources.keys().cloned().collect();
    Tree { files, ignored, ctest_cmake: read(&root.join("kernel/tests/CMakeLists.txt")), sources }
}

/// A GPU test stays a file of its own under a crate's `tests/` (#895): the
/// manifest lists it, and the profile runs it, as a test executable of its
/// own. One `#[ignore]`d inside a crate's CPU suite (`tests/<crate>_cpu/`,
/// the modules of one executable) would be neither listed nor run.
#[test]
fn no_cpu_suite_holds_an_ignored_test() {
    let root = repo();
    let mut files = BTreeSet::new();
    walk(&root.join("crates"), "crates", &mut files);
    let inside: Vec<&String> = files
        .iter()
        .filter(|path| {
            let parts: Vec<&str> = path.split('/').collect();
            parts.len() == 5 && parts[2] == "tests" && parts[3] == format!("{}_cpu", parts[1]) && path.ends_with(".rs")
        })
        .filter(|path| holds_an_ignored_test(&read(&root.join(path))))
        .collect();
    assert!(
        inside.is_empty(),
        "these modules of a CPU suite hold an #[ignore]d test: a GPU test (or another #[ignore]d one) is a file of its own \
         under the crate's tests/, listed in mk/gpu-tests.txt (docs/agents/testing.md, \"Where tests live\"):\n  {}",
        inside.iter().map(|path| path.as_str()).collect::<Vec<_>>().join("\n  ")
    );
}

#[test]
fn every_gpu_test_file_is_in_the_manifest_and_every_line_names_what_exists() {
    let manifest = parse(&read(&repo().join("mk/gpu-tests.txt"))).unwrap_or_else(|e| panic!("mk/gpu-tests.txt: {e}"));
    let problems = check(&manifest, &tree());
    assert!(
        problems.is_empty(),
        "mk/gpu-tests.txt does not hold the tree: list a new GPU test file with its tier and the areas it covers \
         (docs/agents/testing.md, \"The quick tier\"):\n  {}",
        problems.join("\n  ")
    );
}
