//! No machine path in the sources (GitHub #894): a model directory, an
//! artifact or a fixture that a test, an example or a tool reads comes from
//! its environment variable alone, never from a default naming one machine's
//! disk. `make` exports the variables from the clone's `local.mk`
//! (`MACHINE_PATHS` in `mk/config.mk`, every one listed in
//! `local.mk.example`); a Rust test reads one with
//! `ignis_artifact::machine_path("IGNIS_...")`, which, unset, gives a path no
//! file has, so the test's own missing-fixture branch skips or fails as
//! `ignis_core::gpu_profile::skip_or_fail` decides.
//!
//! The rule is mechanical: every file git tracks under `crates/`, `kernel/`
//! and `tools/`, comments and documentation included, holds no absolute
//! drive-letter path (`F:/...`, `H:\...`) and no home directory
//! (`/home/<name>`, `/Users/<name>`), but the ones [`EXCLUSIONS`] names, each
//! a path no machine chose (an installer's default, a parser's input, a
//! record), each matched at its file and its text, and each still matching.
//! Files that are not UTF-8 text (weights, images) are not read, nor this
//! one, which spells every excluded path in its table, nor Markdown: a
//! README quotes the commands a recorded run was made with, its paths that
//! run's, and no test or tool reads it.
//!
//! Two lists are held whole beside it: every variable a source reads a
//! machine path from is in `MACHINE_PATHS` and `local.mk.example`, and
//! `mk/gpu-profile-paths.txt` names each one the GPU profile's tests read,
//! which both profile scripts check before they take the card.

use std::path::PathBuf;
use std::process::Command;

/// The trees the rule covers.
const SCANNED: [&str; 3] = ["crates", "kernel", "tools"];

/// This file: its table and its own examples are the paths it excludes.
const SELF: &str = "crates/server/tests/server_cpu/machine_paths.rs";

/// The fix, in one line, that every failure names.
const FIX: &str = "a path only this machine knows comes from its environment variable alone: \
    read it with ignis_artifact::machine_path(\"IGNIS_...\") (a tool: from the environment, or a required argument), \
    and list a new variable in local.mk.example and MACHINE_PATHS (mk/config.mk)";

/// Why a path no machine chose stays.
const INSTALLER: &str = "an installer's default location, which its own variable (CUDA_PATH) or the tool's flag overrides";
const INPUT: &str = "a placeholder a unit test parses or prints, never opened";
const RECORD: &str = "a record of where a committed fixture was captured, never read back";
const PATTERN: &str = "a prefix a check looks for, not a path";

/// The paths that stay: a file, the text at the match (a text that ends in a
/// letter, a digit or `_` matches only where the path's name ends there too),
/// and why.
const EXCLUSIONS: &[(&str, &str, &str)] = &[
    // The CUDA toolkit's, Nsight's, Visual Studio's and Git's installers.
    ("crates/artifact/build.rs", r"C:\Program Files\NVIDIA GPU Computing Toolkit", INSTALLER),
    ("crates/bench/src/qwen4_compare/servers.rs", "C:/Program Files/NVIDIA Corporation", INSTALLER),
    ("kernel/build.ps1", r"C:\Program Files\NVIDIA GPU Computing Toolkit", INSTALLER),
    ("tools/chat-render-fixtures/build.ps1", r"C:\Program Files (x86)\Microsoft Visual Studio", INSTALLER),
    ("tools/chat-render-fixtures/build.ps1", r"C:\Program Files\NVIDIA GPU Computing Toolkit", INSTALLER),
    ("tools/vision-fixtures/build.ps1", r"C:\Program Files (x86)\Microsoft Visual Studio", INSTALLER),
    ("tools/vision-fixtures/build.ps1", r"C:\Program Files\NVIDIA GPU Computing Toolkit", INSTALLER),
    ("tools/flash-next-converter/launch.ps1", "C:/Program Files/Git/bin/bash.exe", INSTALLER),
    // The configuration's parsers and their unit tests: a path is a string to split, join or print.
    ("crates/server/src/config/cli.rs", "C:/", INPUT),
    ("crates/server/src/config/cli.rs", "D:/", INPUT),
    ("crates/server/src/config/cli.rs", "E:/", INPUT),
    ("crates/server/src/config/file.rs", "C:/Users/u", INPUT),
    ("crates/server/src/config/file.rs", "/home/u", INPUT),
    ("crates/server/src/config/kind.rs", "C:/", INPUT),
    ("crates/server/src/config/kind.rs", "D:/", INPUT),
    ("crates/server/src/config/kind.rs", "F:/", INPUT),
    ("crates/server/src/config/source.rs", "D:/", INPUT),
    ("crates/server/src/config/source.rs", "F:/", INPUT),
    ("crates/server/src/config/tests.rs", "D:/", INPUT),
    ("crates/server/src/config/tests.rs", "F:/", INPUT),
    ("crates/server/src/config/tests.rs", r"F:\", INPUT),
    ("crates/server/src/config_http.rs", "F:/", INPUT),
    ("crates/server/src/download/catalog.rs", r"C:\", INPUT),
    ("crates/bench/src/small_card.rs", "C:/Users/someone", INPUT),
    ("crates/bench/tests/bench_cpu/small_card.rs", "C:/Users/someone", INPUT),
    ("crates/logging/src/record.rs", r"C:\Users\someone", INPUT),
    ("crates/logging/src/record.rs", "/home/user", INPUT),
    ("crates/logging/src/record.rs", r"C:\repo", INPUT),
    ("tools/humaneval-acceptance/test_acceptance.py", "C:/Users/u", INPUT),
    // Where a committed fixture was recorded, kept as its provenance.
    ("crates/core/tests/fixtures/flash_next/none_logits_2560.provenance.json", "F:/", RECORD),
    ("kernel/tests/fixtures/hq_kv_rows_27b.provenance.json", r"F:\", RECORD),
    ("kernel/tests/fixtures/hq_kv_rows_flash_next.provenance.json", "F:/", RECORD),
    // What a check refuses to find in its output.
    ("crates/bench/src/small_card.rs", r#"F:\\", "F:/""#, PATTERN),
    ("crates/bench/src/small_card.rs", r#"F:/", "C:\\""#, PATTERN),
    ("crates/bench/src/small_card.rs", r#"C:\\", "/home/""#, PATTERN),
    ("tools/27b-16gb-converter/test_local_quant.py", r#"H:/" not in"#, PATTERN),
];

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A file, as read on any checkout: a Windows one turns LF into CRLF.
fn read(path: &str) -> String {
    let path = repo().join(path);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display())).replace("\r\n", "\n")
}

/// The files git tracks under `dirs`, by their path from the repo root. Git
/// rather than a walk of the trees: `kernel/build/` holds the CMake cache,
/// which names this machine's compilers, and tools may hold a venv.
fn tracked(dirs: &[&str]) -> Vec<String> {
    let out = Command::new("git")
        .args(["-c", "core.fsmonitor=false", "ls-files", "-z", "--"])
        .args(dirs)
        .current_dir(repo())
        .output()
        .unwrap_or_else(|e| panic!("git ls-files (git must be on PATH for this check): {e}"));
    assert!(out.status.success(), "git ls-files: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).expect("UTF-8 paths").split('\0').filter(|path| !path.is_empty()).map(str::to_owned).collect()
}

fn word(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

/// Where a machine path starts in `line`, by byte: a drive letter, a colon
/// and a separator, not inside a word (`u:\b` in a regex, `d:\d`, are no
/// drive: the letter must be a capital one); or `/home/<name>` or
/// `/Users/<name>` that no drive letter starts.
fn machine_paths_in(line: &str) -> Vec<usize> {
    let bytes = line.as_bytes();
    let mut found = Vec::new();
    for at in 0..bytes.len() {
        let after_word = at > 0 && word(bytes[at - 1]);
        let drive = bytes[at].is_ascii_uppercase()
            && bytes.get(at + 1) == Some(&b':')
            && matches!(bytes.get(at + 2), Some(b'/' | b'\\'))
            && !after_word;
        let home = ["/home/", "/Users/"].iter().any(|root| {
            bytes[at..].starts_with(root.as_bytes()) && bytes.get(at + root.len()).is_some_and(|&b| word(b))
        }) && !(at >= 2 && bytes[at - 1] == b':' && bytes[at - 2].is_ascii_alphabetic());
        if drive || home {
            found.push(at);
        }
    }
    found
}

/// Whether the exclusion's `text` is what stands at `at` in `line`.
fn matches_at(line: &str, at: usize, text: &str) -> bool {
    let rest = &line[at..];
    if !rest.starts_with(text) {
        return false;
    }
    // `F:/a` must not let `F:/ai/...` through.
    !text.bytes().last().is_some_and(word) || !rest.as_bytes().get(text.len()).is_some_and(|&b| word(b))
}

/// The path's text at `at`, up to a quote, a space or a bracket, for the report.
fn token(line: &str, at: usize) -> &str {
    let rest = &line[at..];
    let end = rest.find(|c: char| c.is_whitespace() || "\"'`(),;[]{}<>|".contains(c)).unwrap_or(rest.len());
    &rest[..end]
}

#[test]
fn no_source_names_a_machine_path() {
    let mut used = vec![false; EXCLUSIONS.len()];
    let mut found = Vec::new();
    let files = tracked(&SCANNED);
    assert!(files.len() > 1000, "git lists {} files under {SCANNED:?}: not this repository's tree", files.len());
    for path in files.into_iter().filter(|path| path != SELF && !path.ends_with(".md")) {
        let Ok(text) = std::fs::read(repo().join(&path)) else { continue };
        let Ok(text) = String::from_utf8(text) else { continue };
        for (number, line) in text.lines().enumerate() {
            for at in machine_paths_in(line) {
                let excluded = EXCLUSIONS.iter().position(|(file, text, _)| *file == path && matches_at(line, at, text));
                match excluded {
                    Some(index) => used[index] = true,
                    None => found.push(format!("{path}:{}: {}", number + 1, token(line, at))),
                }
            }
        }
    }
    assert!(found.is_empty(), "{FIX}. These name a machine path:\n  {}", found.join("\n  "));
    let stale: Vec<String> =
        EXCLUSIONS.iter().zip(&used).filter(|(_, used)| !**used).map(|((file, text, _), _)| format!("{file}: {text}")).collect();
    assert!(stale.is_empty(), "these exclusions match nothing any more; take them out:\n  {}", stale.join("\n  "));
}

/// The rule's reading, on lines written here.
#[test]
fn the_rule_reads_drives_and_home_directories_as_written() {
    assert_eq!(machine_paths_in(r#"const A: &str = r"F:\ai\x.ninfer";"#), [18]);
    assert_eq!(machine_paths_in(r#"let a = "H:/qwen4/taps";"#), [9]);
    assert_eq!(machine_paths_in(r#""F:\\ai\\x""#), [1]);
    assert_eq!(machine_paths_in("    default=\"/home/someone/models\","), [13]);
    assert_eq!(machine_paths_in("C:/Users/someone/x"), [0], "one path, not two");
    assert!(machine_paths_in(r#"out.push_str("(?-u:\\b)")"#).is_empty(), "a regex is no drive");
    assert!(machine_paths_in(r"\d\d:\d\d").is_empty());
    assert!(machine_paths_in("https://example.com/a:b").is_empty());
    assert!(machine_paths_in("~/.cargo/registry").is_empty(), "a home directory not named is no machine's");
    assert_eq!(machine_paths_in("é F:/x"), [3], "a line with text of more than one byte a character");

    assert!(matches_at("x F:/a.ninfer y", 2, "F:/a"));
    assert!(!matches_at("x F:/ai/models y", 2, "F:/a"), "a text matches where the name ends");
    assert!(matches_at(r"C:\Program Files\NVIDIA\x", 0, r"C:\Program Files\"));
    assert_eq!(token(r#"p = "F:/ai/m x.ninfer";"#, 5), "F:/ai/m");
}

/// `MACHINE_PATHS`, as `mk/config.mk` lists it.
fn machine_paths() -> Vec<String> {
    let config = read("mk/config.mk");
    let start = config.find("\nMACHINE_PATHS := ").expect("mk/config.mk sets MACHINE_PATHS") + "\nMACHINE_PATHS := ".len();
    let mut names = Vec::new();
    for line in config[start..].lines() {
        names.extend(line.trim_end_matches('\\').split_whitespace().map(str::to_owned));
        if !line.trim_end().ends_with('\\') {
            break;
        }
    }
    names
}

/// The names `local.mk.example` lists, each as `# NAME ?= <placeholder>`.
fn listed_in_local_mk_example() -> Vec<String> {
    read("local.mk.example")
        .lines()
        .filter_map(|line| line.strip_prefix("# ")?.split_once(" ?= ").map(|(name, _)| name.to_owned()))
        .collect()
}

/// Every `IGNIS_...` name in `text` that follows `before` and is followed by `after`.
fn names_between(text: &str, before: &str, after: &str) -> Vec<String> {
    text.match_indices(before)
        .filter_map(|(at, _)| {
            let rest = &text[at + before.len()..];
            let name: String = rest.chars().take_while(|&c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_').collect();
            (name.starts_with("IGNIS_") && rest[name.len()..].starts_with(after)).then_some(name)
        })
        .collect()
}

/// Every variable a test, an example or a tool reads a machine path from --
/// through `machine_path`, the `<VAR unset>` path a lookup outside Rust gives
/// (a CUDA test, a Python one, a crate below `ignis-artifact`), or a tool's
/// `from_env` -- is one `make` exports and `local.mk.example` lists.
#[test]
fn every_variable_a_machine_path_comes_from_is_listed() {
    let exported = machine_paths();
    let listed = listed_in_local_mk_example();
    let mut read_from = std::collections::BTreeMap::<String, String>::new();
    for path in tracked(&SCANNED).into_iter().filter(|path| path != SELF && !path.ends_with(".md")) {
        let Ok(text) = std::fs::read(repo().join(&path)) else { continue };
        let Ok(text) = String::from_utf8(text) else { continue };
        let names = [("machine_path(\"", "\")"), ("<", " unset>"), ("from_env(\"", "\")")]
            .into_iter()
            .flat_map(|(before, after)| names_between(&text, before, after));
        for name in names {
            read_from.entry(name).or_insert_with(|| path.clone());
        }
    }
    assert!(read_from.contains_key("IGNIS_ARTIFACT_27B"), "the scan finds the 27B's variable: {read_from:?}");
    let missing: Vec<String> = read_from
        .iter()
        .filter(|(name, _)| !exported.contains(name) || !listed.contains(name))
        .map(|(name, path)| format!("{name} (read in {path}): MACHINE_PATHS {}, local.mk.example {}", exported.contains(name), listed.contains(name)))
        .collect();
    assert!(missing.is_empty(), "{FIX}. These are not listed:\n  {}", missing.join("\n  "));
}

/// The list of the machine paths the GPU profile's tests read, which both
/// profile scripts check before they take the card.
const PROFILE_PATHS: &str = "mk/gpu-profile-paths.txt";

/// The names [`PROFILE_PATHS`] lists, one a line, `#` starting a comment.
fn profile_paths() -> Vec<String> {
    read(PROFILE_PATHS)
        .lines()
        .map(|line| line.split('#').next().unwrap_or("").trim())
        .filter(|line| !line.is_empty())
        .map(str::to_owned)
        .collect()
}

/// The `#[ignore]`d test functions of a source: the `fn` after each `#[ignore`.
fn ignored_tests(source: &str) -> Vec<&str> {
    source
        .match_indices("#[ignore")
        .filter_map(|(at, _)| {
            let rest = &source[at..];
            let name = &rest[rest.find("fn ")? + 3..];
            Some(&name[..name.find(|c: char| !(c.is_alphanumeric() || c == '_'))?])
        })
        .collect()
}

/// What the GPU profile runs that may read a machine path: every cuda-gated
/// test target, every source with an `#[ignore]`d test the sweep does not
/// skip by name (`$NotGpuLegs`), outside `ignis-speech`, which the sweep
/// excludes; and the kernel leaf's tests (not their fixtures' recorders).
fn profile_sources() -> Vec<(String, String)> {
    let script = read("scripts/gpu-profile.ps1");
    let skipped = script.split("$NotGpuLegs = @(").nth(1).and_then(|rest| rest.split(')').next()).expect("gpu-profile.ps1 lists $NotGpuLegs");
    let cuda_gate = format!("feature = {:?}", "cuda");
    let mut sources = Vec::new();
    for path in tracked(&["crates", "kernel/tests"]) {
        let kernel = path.starts_with("kernel/tests/") && !path.starts_with("kernel/tests/fixtures/");
        if !(kernel || path.ends_with(".rs")) || path.starts_with("crates/speech/") || path == SELF {
            continue;
        }
        let Ok(source) = String::from_utf8(std::fs::read(repo().join(&path)).unwrap_or_default()) else { continue };
        let gated = path.contains("/tests/")
            && source.lines().map(str::trim_start).any(|line| line.starts_with("#![cfg(") && line.contains(&cuda_gate));
        let ignored = ignored_tests(&source);
        let swept = ignored.iter().any(|name| !skipped.contains(&format!("\"{name}\"")));
        if kernel || gated || swept {
            sources.push((path, source));
        }
    }
    sources
}

/// The profile's preflight names every machine path its tests read before it
/// takes the card: [`PROFILE_PATHS`] lists each such variable of
/// `MACHINE_PATHS`, and nothing else; both profile scripts read it.
#[test]
fn the_profile_checks_every_machine_path_its_tests_read() {
    let exported = machine_paths();
    let listed = profile_paths();
    let mut read_by = std::collections::BTreeMap::<String, String>::new();
    for (path, source) in profile_sources() {
        for name in &exported {
            let word_at = |at: usize| source.as_bytes().get(at).is_some_and(|&b| word(b));
            if source.match_indices(name.as_str()).any(|(at, _)| !(at > 0 && word_at(at - 1)) && !word_at(at + name.len())) {
                read_by.entry(name.clone()).or_insert_with(|| path.clone());
            }
        }
    }
    assert!(read_by.contains_key("IGNIS_ARTIFACT_27B"), "the scan finds the 27B's GPU tests: {read_by:?}");
    let unlisted: Vec<String> =
        read_by.iter().filter(|(name, _)| !listed.contains(name)).map(|(name, path)| format!("{name} (read in {path})")).collect();
    assert!(unlisted.is_empty(), "list these in {PROFILE_PATHS}, which the profile checks before it takes the card:\n  {}", unlisted.join("\n  "));
    let stale: Vec<&String> = listed.iter().filter(|name| !read_by.contains_key(*name) || !exported.contains(name)).collect();
    assert!(stale.is_empty(), "{PROFILE_PATHS} lists what no test the profile runs reads, or no MACHINE_PATHS name: {stale:?}");
    for script in ["scripts/gpu-profile.ps1", "scripts/gpu-profile.sh"] {
        assert!(read(script).contains(PROFILE_PATHS), "{script} checks no {PROFILE_PATHS}");
    }
}

#[test]
fn the_readings_of_names_and_tests_are_the_written_ones() {
    assert_eq!(names_between(r#"machine_path("IGNIS_A_1") machine_path(x) "<IGNIS_B unset>""#, "machine_path(\"", "\")"), ["IGNIS_A_1"]);
    assert_eq!(names_between(r#""<IGNIS_B unset>" <IGNIS_C set>"#, "<", " unset>"), ["IGNIS_B"]);
    assert_eq!(ignored_tests("#[test]\n#[ignore = \"gpu\"]\nfn a_gpu_test() {}\n#[test]\nfn not_ignored() {}"), ["a_gpu_test"]);
    assert_eq!(ignored_tests("#[tokio::test]\n#[ignore]\nasync fn an_async_one() {}"), ["an_async_one"]);
}
