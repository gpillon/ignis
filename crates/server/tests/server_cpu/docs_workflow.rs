//! The docs workflow runs on a change to every file its tests read (GitHub
//! #835): the site's tests under `docs/site/src` read files outside the site
//! by a `new URL("../..", import.meta.url)`, the root README among them
//! (release-pins.test.mjs), and a change to one that `docs.yml`'s paths do not
//! name starts no run, so the test that reads it does not see it. A run on a
//! tag deploys through a run on the default branch (GitHub #902).

use std::path::{Path, PathBuf};

use serde_yaml::{Mapping, Value};

use crate::ci_pipeline::evaluate;

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn get<'a>(map: &'a Mapping, key: &str) -> Option<&'a Value> {
    map.get(Value::String(key.to_owned()))
}

fn workflow() -> Mapping {
    let text = std::fs::read_to_string(repo().join(".github/workflows/docs.yml")).expect("docs.yml");
    serde_yaml::from_str(&text).expect("docs.yml is a YAML mapping")
}

fn mapping<'a>(map: &'a Mapping, key: &str) -> &'a Mapping {
    get(map, key).and_then(Value::as_mapping).unwrap_or_else(|| panic!("docs.yml has `{key}` as a mapping"))
}

fn text<'a>(map: &'a Mapping, key: &str) -> &'a str {
    get(map, key).and_then(Value::as_str).unwrap_or_else(|| panic!("docs.yml has `{key}` as text"))
}

/// The `paths` of the workflow's `push` and `pull_request` triggers, each named.
fn trigger_paths() -> Vec<(&'static str, Vec<String>)> {
    let workflow = workflow();
    let on = mapping(&workflow, "on");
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

/// GitHub #902: a run on a tag never deploys. deploy-pages names a deployment
/// by the run's commit, and when a run on a tag deployed a commit already
/// deployed, as a release edit's did while main sat on the tag's commit, Pages
/// went on serving the first artifact; a run on main deploying the same commit
/// replaced it. So a run on a tag that is to deploy dispatches the workflow on
/// the default branch with its tag, and that run checks the tag out and
/// deploys. Each condition is the workflow's own, evaluated for the run, a
/// fork's among them (GitHub #495).
#[test]
fn a_run_on_a_tag_deploys_through_a_dispatch_on_the_default_branch() {
    let workflow = workflow();
    let jobs = mapping(&workflow, "jobs");
    let build = mapping(jobs, "build");
    let steps = get(build, "steps").and_then(Value::as_sequence).expect("the build has steps");
    let steps: Vec<&Mapping> = steps.iter().filter_map(Value::as_mapping).collect();
    let uses = |action: &str| {
        let step = steps.iter().find(|step| get(step, "uses").and_then(Value::as_str).is_some_and(|uses| uses.starts_with(action)));
        *step.unwrap_or_else(|| panic!("the build uses {action}"))
    };
    let condition = |map: &Mapping, what: &str| get(map, "if").cloned().unwrap_or_else(|| panic!("{what} has a condition"));
    let upload = condition(uses("actions/upload-pages-artifact@"), "the upload");
    let deploy = condition(mapping(jobs, "deploy"), "the deployment");
    let redispatch = mapping(jobs, "redispatch");
    let dispatch = condition(redispatch, "the dispatch");

    for repository in ["gpillon/ignis", "a-fork/ignis"] {
        for ref_type in ["branch", "tag"] {
            for to_deploy in ["true", "false"] {
                let run = [
                    ("github.repository", repository),
                    ("github.ref_type", ref_type),
                    ("steps.target.outputs.deploy", to_deploy),
                    ("needs.build.outputs.deploy", to_deploy),
                ];
                let publishes = repository == "gpillon/ignis" && to_deploy == "true";
                let run_on = format!("{repository}, a run on a {ref_type}, deploy {to_deploy}");
                assert_eq!(evaluate(&upload, &run), publishes && ref_type == "branch", "the upload: {run_on}");
                assert_eq!(evaluate(&deploy, &run), publishes && ref_type == "branch", "the deployment: {run_on}");
                assert_eq!(evaluate(&dispatch, &run), publishes && ref_type == "tag", "the dispatch: {run_on}");
            }
        }
    }

    // The dispatch names the default branch and the tag the build read.
    assert_eq!(text(mapping(redispatch, "permissions"), "actions"), "write", "a dispatch needs `actions: write`");
    let step = get(redispatch, "steps").and_then(Value::as_sequence).and_then(|steps| steps.first());
    let step = step.and_then(Value::as_mapping).expect("the dispatch has a step");
    let command = text(step, "run");
    for part in ["gh workflow run docs.yml ", "--ref \"$BRANCH\"", "-f tag=\"$TAG\""] {
        assert!(command.contains(part), "the dispatch runs `{part}`: {command}");
    }
    let env = mapping(step, "env");
    assert_eq!(text(env, "BRANCH"), "${{ github.event.repository.default_branch }}");
    assert_eq!(text(env, "TAG"), "${{ needs.build.outputs.ref }}");
    assert_eq!(text(mapping(build, "outputs"), "ref"), "${{ steps.target.outputs.ref }}");

    // The dispatched run takes the tag as its input and checks it out.
    let dispatch_inputs = mapping(mapping(mapping(&workflow, "on"), "workflow_dispatch"), "inputs");
    assert!(get(dispatch_inputs, "tag").is_some(), "a dispatch takes a `tag`");
    let checkout = text(mapping(uses("actions/checkout@"), "with"), "ref");
    assert!(checkout.contains("|| inputs.tag ||"), "the build checks out a dispatch's `tag`: {checkout}");
}
