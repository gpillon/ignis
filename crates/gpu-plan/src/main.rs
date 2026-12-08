//! `gpu-plan`: the GPU profile's quick tier for this checkout's diff, or with
//! `--minimal` its minimal tier (#892). It reads the diff against a base and
//! `mk/gpu-tests.txt`, and prints the plan `scripts/gpu-profile.ps1 -Quick`
//! (`-Minimal`) runs ([`ignis_gpu_plan::render`]): `#` lines that say why each
//! test file runs, then `ctest none|all|<regex>`, one
//! `run <package> <binary>...` per package and one `narrow ...` per narrowed
//! file. It touches no GPU.
//!
//!   cargo run -q -p ignis-gpu-plan --bin gpu-plan -- [--minimal] [--base <ref>] [--head <ref>] [--skip a,b]...
//!
//! The diff is the merge base of `<ref>` (default `main`) and HEAD against
//! the working tree, renames as a deletion and an addition, and the untracked
//! files git does not ignore; with `--head`, the merge base against that
//! commit alone (what a branch would run, whatever is checked out). Exit codes: 0 the plan, 2 a usage error, a skip
//! that names no test file, or a manifest or git that cannot be read.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use ignis_gpu_plan::{Includes, includes_of, minimal, parse, render, select};

const USAGE: &str = "usage: gpu-plan [--minimal] [--base <ref>] [--head <ref>] [--skip <binary or test file>[,...]]...";

fn git(repo: &Path, args: &[&str]) -> Result<String, String> {
    let output = Command::new("git")
        .arg("-c")
        .arg("core.fsmonitor=false")
        .args(args)
        .current_dir(repo)
        .output()
        .map_err(|e| format!("git {}: {e}", args.join(" ")))?;
    if !output.status.success() {
        return Err(format!("git {}: {}", args.join(" "), String::from_utf8_lossy(&output.stderr).trim()));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// A file, as read on any checkout: a Windows one turns LF into CRLF.
fn read(path: &Path) -> Result<String, String> {
    std::fs::read_to_string(path).map(|text| text.replace("\r\n", "\n")).map_err(|e| format!("{}: {e}", path.display()))
}

fn plan(base: &str, head: Option<&str>, skips: &[String], minimal_tier: bool) -> Result<String, String> {
    let repo = PathBuf::from(git(Path::new("."), &["rev-parse", "--show-toplevel"])?.trim());
    let merge_base = git(&repo, &["merge-base", base, head.unwrap_or("HEAD")])?.trim().to_owned();
    let mut diff = vec!["diff", "--name-only", "--no-renames", &merge_base];
    diff.extend(head);
    let mut changed: Vec<String> = git(&repo, &diff)?.lines().map(str::to_owned).collect();
    if head.is_none() {
        changed.extend(git(&repo, &["ls-files", "--others", "--exclude-standard"])?.lines().map(str::to_owned));
    }
    changed.sort();
    changed.dedup();

    let manifest = parse(&read(&repo.join("mk/gpu-tests.txt"))?).map_err(|e| format!("mk/gpu-tests.txt: {e}"))?;
    let mut includes = Includes::new();
    for entry in &manifest.entries {
        if let Ok(source) = read(&repo.join(&entry.path)) {
            includes.insert(entry.path.clone(), includes_of(&entry.path, &source));
        }
    }
    let mut packages = BTreeMap::new();
    for krate in std::fs::read_dir(repo.join("crates")).map_err(|e| format!("crates/: {e}"))? {
        let krate = krate.map_err(|e| format!("crates/: {e}"))?.file_name().to_string_lossy().into_owned();
        let Ok(cargo) = read(&repo.join("crates").join(&krate).join("Cargo.toml")) else { continue };
        let name = cargo.lines().find_map(|line| line.strip_prefix("name = \"").and_then(|rest| rest.strip_suffix('"')));
        if let Some(name) = name {
            packages.insert(krate, name.to_owned());
        }
    }

    let changed: Vec<&str> = changed.iter().map(String::as_str).collect();
    let skips: Vec<&str> = skips.iter().map(String::as_str).collect();
    let plan = if minimal_tier { minimal(&manifest, &changed, &includes, &skips)? } else { select(&manifest, &changed, &includes, &skips)? };
    let short = &merge_base[..merge_base.len().min(12)];
    let head = head.unwrap_or("the working tree");
    Ok(format!("# base {base}, merge base {short}, against {head}: {} changed paths\n{}", changed.len(), render(&plan, &packages)))
}

fn main() -> ExitCode {
    let mut base = "main".to_owned();
    let mut head = None;
    let mut skips = Vec::new();
    let mut minimal_tier = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--minimal" {
            minimal_tier = true;
            continue;
        }
        match (arg.as_str(), args.next()) {
            ("--base", Some(value)) => base = value,
            ("--head", Some(value)) => head = Some(value),
            ("--skip", Some(value)) => skips.extend(value.split(',').map(str::trim).filter(|name| !name.is_empty()).map(str::to_owned)),
            _ => {
                eprintln!("{USAGE}");
                return ExitCode::from(2);
            }
        }
    }
    match plan(&base, head.as_deref(), &skips, minimal_tier) {
        Ok(text) => {
            print!("{text}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("gpu-plan: {e}");
            ExitCode::from(2)
        }
    }
}
