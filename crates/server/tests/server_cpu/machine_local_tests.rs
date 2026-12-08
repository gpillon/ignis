//! The machine-local test targets (GitHub #709): the CPU-only, not
//! `#[ignore]`d tests that read a fixture only the owner's machine holds (an
//! artifact, a tokenizer or chat template, routing traces, a Python venv: the
//! paths `local.mk` sets, `local.mk.example`). Where the fixture is absent they print a skip and return, and
//! a skip counts as green (`docs/agents/testing.md`, "The gate"), so on CI
//! they always skip. `make test-machine-local` runs them for real once per
//! release, from the one list `mk/machine-local-tests.txt` holds.
//!
//! The rule this test applies is mechanical: a test file under
//! `crates/*/tests/`, a target of its own or a module of a crate's CPU suite
//! (`tests/<crate>_cpu/`, #895), that is not `cuda`-gated and prints a skip is
//! either on the list or exempt through a line that names its reason (a
//! fixture CI provides, a CPU CI runners do not have, tests that are all
//! `#[ignore]`d), and every line names a file that exists. A listed file that
//! no longer prints a skip stays listed: a reworded message would otherwise
//! take it out of the release's run.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

const LIST: &str = "mk/machine-local-tests.txt";

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A file, as read on any checkout: a Windows one turns LF into CRLF.
fn read(path: &str) -> String {
    let path = repo().join(path);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display())).replace("\r\n", "\n")
}

/// Whether a target is compiled only with the `cuda` feature: an inner
/// `#![cfg(...)]` that names it, alone or inside `all(...)`. `cargo test`
/// never builds such a target. The feature is written escaped here, so this
/// file is no GPU change by the rule in `docs/agents/testing.md`, "Done
/// means", which reads it unescaped.
fn cuda_gated(source: &str) -> bool {
    source.lines().map(str::trim_start).any(|line| line.starts_with("#![cfg(") && line.contains("feature = \"cuda\""))
}

/// Whether a target prints a skip: a print macro (`print!`, `println!`,
/// `eprint!`, `eprintln!`) whose string starts with "skip", in any case
/// (`skip:`, `SKIP:`, `skipped:`), after any whitespace or line break.
fn prints_a_skip(source: &str) -> bool {
    source.match_indices("!(").any(|(at, _)| {
        let before = &source[..at];
        if !(before.ends_with("print") || before.ends_with("println")) {
            return false;
        }
        let argument = source[at + 2..].trim_start();
        argument.strip_prefix('"').is_some_and(|text| text.get(..4).is_some_and(|word| word.eq_ignore_ascii_case("skip")))
    })
}

/// Every test file under `crates/*/tests/`, by its path from the repo root:
/// a target of its own (`tests/<name>.rs`), or a module of a crate's CPU suite
/// (`tests/<crate>_cpu/<name>.rs`, the suite's `main.rs` aside).
fn targets() -> BTreeMap<String, String> {
    let mut targets = BTreeMap::new();
    let crates = repo().join("crates");
    for krate in std::fs::read_dir(&crates).expect("crates/") {
        let krate = krate.expect("a crate").file_name().into_string().expect("a UTF-8 crate name");
        let suite = format!("{krate}_cpu");
        for dir in [format!("crates/{krate}/tests"), format!("crates/{krate}/tests/{suite}")] {
            let Ok(files) = std::fs::read_dir(repo().join(&dir)) else { continue };
            for file in files {
                let name = file.expect("a test file").file_name().into_string().expect("a UTF-8 file name");
                if name.ends_with(".rs") && !(dir.ends_with(&suite) && name == "main.rs") {
                    let path = format!("{dir}/{name}");
                    targets.insert(path.clone(), read(&path));
                }
            }
        }
    }
    targets
}

/// The suite a file is a module of (`crates/<crate>/tests/<crate>_cpu/`), or
/// none for a target of its own.
fn suite(path: &str) -> Option<&str> {
    let parts: Vec<&str> = path.split('/').collect();
    (parts.len() == 5).then(|| parts[3])
}

/// The list's lines: a target's path, or `exempt <path>: <reason>`; blank
/// lines and `#` comments aside.
struct List {
    listed: Vec<String>,
    exempt: Vec<(String, String)>,
}

fn parse(text: &str) -> List {
    let mut list = List { listed: Vec::new(), exempt: Vec::new() };
    for line in text.lines().map(str::trim).filter(|line| !line.is_empty() && !line.starts_with('#')) {
        match line.strip_prefix("exempt ") {
            Some(rest) => {
                let (path, reason) = rest.split_once(':').unwrap_or_else(|| panic!("{LIST}: `{line}` names no reason after a colon"));
                list.exempt.push((path.trim().to_owned(), reason.trim().to_owned()));
            }
            None => list.listed.push(line.to_owned()),
        }
    }
    list
}

/// A target's name, as `cargo test --test <name>` selects it, or a suite
/// module's, which `mk/test-machine-local.sh` passes as the filter `<name>::`.
fn stem(path: &str) -> &str {
    path.rsplit('/').next().and_then(|file| file.strip_suffix(".rs")).expect("a .rs path")
}

#[test]
fn every_machine_local_target_is_listed_or_exempt_and_every_line_names_one() {
    let list = parse(&read(LIST));
    let targets = targets();
    let machine_local: BTreeSet<&str> =
        targets.iter().filter(|(_, source)| !cuda_gated(source) && prints_a_skip(source)).map(|(path, _)| path.as_str()).collect();

    let mut named = BTreeSet::new();
    for path in list.listed.iter().chain(list.exempt.iter().map(|(path, _)| path)) {
        assert!(named.insert(path.as_str()), "{LIST} names {path} twice");
        assert!(targets.contains_key(path), "{LIST} names {path}, which is not a test target any more");
    }
    for (path, reason) in &list.exempt {
        assert!(!reason.is_empty(), "{LIST} exempts {path} without a reason");
    }

    let unlisted: Vec<&str> = machine_local.iter().copied().filter(|path| !named.contains(path)).collect();
    assert!(
        unlisted.is_empty(),
        "these test targets print a skip and are not in {LIST}: add each one that skips on a fixture only the owner's machine \
         holds, and exempt with its reason one that skips for another cause:\n  {}",
        unlisted.join("\n  ")
    );
    // `--test <name>` selects that name in every crate, so a listed target's
    // name must be its own; and the filter `<name>::` a listed suite module
    // runs under applies in every suite the run selects, so it must select no
    // module that is not listed (`x_<name>::` holds `<name>::`).
    for path in &list.listed {
        let others: Vec<&String> = match suite(path) {
            None => targets.keys().filter(|other| *other != path && suite(other).is_none() && stem(other) == stem(path)).collect(),
            Some(_) => targets
                .keys()
                .filter(|other| {
                    suite(other).is_some() && !list.listed.contains(other) && format!("{}::", stem(other)).contains(&format!("{}::", stem(path)))
                })
                .collect(),
        };
        assert!(others.is_empty(), "the run of {path} runs {others:?} besides it");
    }
}

/// The two readings the rule rests on, on sources written here.
#[test]
fn the_rule_reads_skips_and_cuda_gates_as_written() {
    assert!(prints_a_skip("eprintln!(\"skip: {ARTIFACT} does not exist\");"));
    assert!(prints_a_skip("eprintln!(\"SKIP: this CPU lacks AVX2\");"));
    assert!(prints_a_skip("eprintln!(\"skipped: no Flash-Next artifact at {}\", path.display());"));
    assert!(prints_a_skip("println!(\n        \"skip: the reference checkout {} is not on this machine\",\n        r.display()\n    );"));
    assert!(!prints_a_skip("Outcome { skip: RetainedSkip::PublishNoSlot, .. }"), "a field named skip is no print");
    assert!(!prints_a_skip("eprintln!(\"{name}: skip the warm-up\");"), "a skip later in the text is no skip");
    assert!(!prints_a_skip("gpu_profile::skip_or_fail(\"no artifact\");"), "the GPU profile's helper decides for itself");

    assert!(cuda_gated("//! A GPU test.\n#![cfg(feature = \"cuda\")]\nuse x;"));
    assert!(cuda_gated("#![cfg(all(feature = \"cuda\", feature = \"attn-tap\"))]"));
    assert!(!cuda_gated("#![cfg(unix)]"));
    assert!(!cuda_gated("#[cfg(feature = \"cuda\")]\nfn on_the_card() {}"), "an item gated alone leaves the target in cargo test");

    let list = parse("# comment\n\ncrates/a/tests/x.rs\nexempt crates/b/tests/y.rs: skips only without AVX2\n");
    assert_eq!(list.listed, ["crates/a/tests/x.rs"]);
    assert_eq!(list.exempt, [("crates/b/tests/y.rs".to_owned(), "skips only without AVX2".to_owned())]);

    assert_eq!(suite("crates/a/tests/x.rs"), None);
    assert_eq!(suite("crates/a/tests/a_cpu/x.rs"), Some("a_cpu"));
    assert_eq!(stem("crates/a/tests/a_cpu/x.rs"), "x");
}
