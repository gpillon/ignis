//! The docs workflow runs on a change to every file its tests read (GitHub
//! #835): the site's tests under `docs/site/src` read files outside the site
//! by a `new URL("../..", import.meta.url)`, the root README among them
//! (release-pins.test.mjs), and a change to one that `docs.yml`'s paths do not
//! name starts no run, so the test that reads it does not see it.

use std::path::{Path, PathBuf};

use serde_yaml::{Mapping, Value};

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn get<'a>(map: &'a Mapping, key: &str) -> Option<&'a Value> {
    map.get(Value::String(key.to_owned()))
}

/// The `paths` of the workflow's `push` and `pull_request` triggers, each named.
fn trigger_paths() -> Vec<(&'static str, Vec<String>)> {
    let text = std::fs::read_to_string(repo().join(".github/workflows/docs.yml")).expect("docs.yml");
    let workflow: Value = serde_yaml::from_str(&text).expect("docs.yml is YAML");
    let workflow = workflow.as_mapping().expect("a workflow is a mapping");
    let on = get(workflow, "on").and_then(Value::as_mapping).expect("docs.yml has `on`");
    ["push", "pull_request"]
        .into_iter()
        .map(|trigger| {
            let paths = get(on, trigger)
                .and_then(Value::as_mapping)
                .and_then(|t| get(t, "paths"))
                .and_then(Value::as_sequence)
                .unwrap_or_else(|| panic!("docs.yml's `{trigger}` has paths"))
                .iter()
                .map(|p| p.as_str().expect("a path is a string").to_owned())
                .collect();
            (trigger, paths)
        })
        .collect()
}

/// Every `*.test.mjs` file under `dir`.
fn site_tests(dir: &Path, found: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("a readable directory") {
        let path = entry.expect("an entry").path();
        if path.is_dir() {
            if path.file_name().is_some_and(|name| name != "node_modules") {
                site_tests(&path, found);
            }
        } else if path.to_string_lossy().ends_with(".test.mjs") {
            found.push(path);
        }
    }
}

/// `rel` resolved against the repo-relative directory `base`, `/`-separated;
/// a directory keeps its trailing `/`.
fn resolve(base: &[String], rel: &str) -> String {
    let mut parts = base.to_vec();
    for segment in rel.split('/') {
        match segment {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            name => parts.push(name.to_owned()),
        }
    }
    let joined = parts.join("/");
    if rel.ends_with('/') { format!("{joined}/") } else { joined }
}

/// The repo-relative files and directories the site's tests read by
/// `new URL("<relative>", import.meta.url)`.
fn read_by_site_tests() -> Vec<String> {
    let root = repo();
    let mut tests = Vec::new();
    site_tests(&root.join("docs/site/src"), &mut tests);
    let mut read = Vec::new();
    for test in tests {
        let base: Vec<String> = test
            .parent()
            .expect("a test lives in a directory")
            .strip_prefix(&root)
            .expect("under the repo")
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect();
        let text = std::fs::read_to_string(&test).expect("a readable test");
        for (at, _) in text.match_indices("new URL(\"") {
            let rest = &text[at + "new URL(\"".len()..];
            let rel = &rest[..rest.find('"').expect("a closing quote")];
            if rel.starts_with('.') {
                read.push(resolve(&base, rel));
            }
        }
    }
    read.sort();
    read.dedup();
    read
}

/// Whether one of `paths` (an exact file, or `dir/**`) covers `target`.
fn covered(paths: &[String], target: &str) -> bool {
    paths.iter().any(|p| match p.strip_suffix("**") {
        Some(dir) => target.starts_with(dir),
        None => p == target,
    })
}

#[test]
fn the_site_tests_read_the_readme_and_the_guide() {
    let read = read_by_site_tests();
    assert!(read.iter().any(|r| r == "README.md"), "release-pins reads the README: {read:?}");
    assert!(read.iter().any(|r| r == "docs/user/"), "the guide is read: {read:?}");
}

#[test]
fn the_docs_workflow_runs_on_every_file_outside_the_site_that_its_tests_read() {
    let read = read_by_site_tests();
    for (trigger, paths) in trigger_paths() {
        for target in &read {
            assert!(
                covered(&paths, target),
                "docs.yml's `{trigger}` paths {paths:?} do not name `{target}`, which a site test reads"
            );
        }
    }
}
