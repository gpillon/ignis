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
//!
//! With `--environment` (#904) it prints, in `#` lines, the needs of a run's
//! test files (the manifest's `needs` lines) against what this machine has
//! now ([`ignis_gpu_plan::environment`]): the tier's plan's files as above,
//! every test file of the manifest with `--all` (the whole profile), or the
//! files `--files` names (a `-Test` run's, absolute or from the root).
//! Exit codes: 0 the machine can host the run (or cannot be measured), 3 a
//! file asks more than it has, 2 as above.
//!
//!   cargo run -q -p ignis-gpu-plan --bin gpu-plan -- --environment [--all | --files a,b | <the tier's flags>]
//!
//! With `--sweep` (#906) it deletes the stale copies of the test and bin
//! executables in a target's `deps/` ([`ignis_gpu_plan::sweep`]), and prints
//! one line with the files removed and the bytes freed: with `--built`, the
//! copies a build did not report of the units it did (the file lists the
//! executables, rlibs and rmetas cargo reported, one a line; each `deps/`
//! they are in, the host's and the triple's, is swept on its own), or
//! with `--deps`, all but the newest copy of each unit. `--dry-run` names
//! each copy instead and deletes nothing. Exit codes: 0, 2 a usage error or a
//! directory that cannot be read; a copy that cannot be deleted is named.
//!
//!   cargo run -q -p ignis-gpu-plan --bin gpu-plan -- --sweep (--built <list> | --deps <dir>) [--dry-run]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use ignis_gpu_plan::sweep::{self, Keep};
use ignis_gpu_plan::{Includes, Manifest, Plan, environment, includes_of, minimal, parse, render, render_environment, select};

mod machine;

const USAGE: &str = "usage: gpu-plan [--environment [--all | --files <test file>[,...]]] [--minimal] [--base <ref>] [--head <ref>] [--skip <binary or test file>[,...]]...";
const SWEEP_USAGE: &str = "usage: gpu-plan --sweep (--built <list of executables> | --deps <dir>) [--dry-run]";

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

fn repo() -> Result<PathBuf, String> {
    Ok(PathBuf::from(git(Path::new("."), &["rev-parse", "--show-toplevel"])?.trim()))
}

fn manifest(repo: &Path) -> Result<Manifest, String> {
    parse(&read(&repo.join("mk/gpu-tests.txt"))?).map_err(|e| format!("mk/gpu-tests.txt: {e}"))
}

/// The tier's plan, with the `# base ...` line that heads it.
fn plan(base: &str, head: Option<&str>, skips: &[String], minimal_tier: bool) -> Result<(String, Plan, BTreeMap<String, String>), String> {
    let repo = repo()?;
    let merge_base = git(&repo, &["merge-base", base, head.unwrap_or("HEAD")])?.trim().to_owned();
    let mut diff = vec!["diff", "--name-only", "--no-renames", &merge_base];
    diff.extend(head);
    let mut changed: Vec<String> = git(&repo, &diff)?.lines().map(str::to_owned).collect();
    if head.is_none() {
        changed.extend(git(&repo, &["ls-files", "--others", "--exclude-standard"])?.lines().map(str::to_owned));
    }
    changed.sort();
    changed.dedup();

    let manifest = manifest(&repo)?;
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
    Ok((format!("# base {base}, merge base {short}, against {head}: {} changed paths\n", changed.len()), plan, packages))
}

/// Which test files a run's needs are checked for.
enum Files {
    /// The tier's plan's.
    Plan,
    /// Every test file of the manifest: the whole profile.
    All,
    /// These, absolute or from the repository's root.
    Named(Vec<String>),
}

/// A path as the manifest names it: from the repository's root, with `/`.
fn from_root(repo: &Path, path: &str) -> String {
    let root = repo.to_string_lossy().replace('\\', "/");
    let path = path.replace('\\', "/");
    match path.get(..root.len()) {
        Some(prefix) if prefix.eq_ignore_ascii_case(&root) => path[root.len()..].trim_start_matches('/').to_owned(),
        _ => path,
    }
}

/// The run's needs against the machine: the text, and whether it is short.
fn check_environment(files: Files, base: &str, head: Option<&str>, skips: &[String], minimal_tier: bool) -> Result<(String, bool), String> {
    let repo = repo()?;
    let manifest = manifest(&repo)?;
    let files: Vec<String> = match files {
        Files::Plan => plan(base, head, skips, minimal_tier)?.1.runs.into_iter().map(|run| run.path).collect(),
        Files::All => manifest.entries.iter().map(|entry| entry.path.clone()).collect(),
        Files::Named(files) => files.iter().map(|file| from_root(&repo, file)).collect(),
    };
    let files: Vec<&str> = files.iter().map(String::as_str).collect();
    let machine = machine::measure(&repo);
    let verdict = environment(&manifest, &files, &machine);
    Ok((render_environment(&verdict, &machine), verdict.short()))
}

/// `--sweep` (#906): the stale copies of the target's test and bin
/// executables, deleted or, with `--dry-run`, named.
fn sweep(args: &[String]) -> Result<(), String> {
    let mut built = None;
    let mut deps = None;
    let mut dry_run = false;
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        if arg == "--dry-run" {
            dry_run = true;
            continue;
        }
        match (arg.as_str(), args.next()) {
            ("--built", Some(value)) => built = Some(PathBuf::from(value)),
            ("--deps", Some(value)) => deps = Some(PathBuf::from(value)),
            _ => return Err(SWEEP_USAGE.to_owned()),
        }
    }
    let sweeps = match (built, deps) {
        (Some(list), None) => {
            let paths: Vec<PathBuf> =
                read(&list)?.lines().map(|line| line.trim_start_matches('\u{feff}').trim()).filter(|line| !line.is_empty()).map(PathBuf::from).collect();
            // Each deps/ the build's paths are in, on its own.
            let sweeps = sweep::plan_built(&paths, std::env::consts::EXE_SUFFIX).map_err(|e| e.to_string())?;
            if sweeps.is_empty() {
                println!("target sweep: the build reported nothing in a deps directory: nothing to sweep");
                return Ok(());
            }
            sweeps
        }
        (None, Some(dir)) => {
            let chosen = sweep::plan(&dir, std::env::consts::EXE_SUFFIX, Keep::Newest).map_err(|e| format!("{}: {e}", dir.display()))?;
            vec![(dir, chosen)]
        }
        _ => return Err(SWEEP_USAGE.to_owned()),
    };
    let shown: Vec<String> = sweeps
        .iter()
        .map(|(deps, _)| {
            let shown = deps.display().to_string();
            shown.strip_prefix(r"\\?\").unwrap_or(&shown).to_owned()
        })
        .collect();
    let shown = shown.join(", ");
    if dry_run {
        let mut total = sweep::Sweep::default();
        for (_, chosen) in &sweeps {
            for path in chosen.copies.iter().map(|files| &files[0]).chain(&chosen.incremental) {
                let path = path.display().to_string();
                println!("  {}", path.strip_prefix(r"\\?\").unwrap_or(&path));
            }
            total.copies.extend(chosen.copies.iter().cloned());
            total.incremental.extend(chosen.incremental.iter().cloned());
            total.bytes += chosen.bytes;
        }
        println!(
            "target sweep (dry run): would remove {} files of {} stale copies and {} incremental directories, {} ({})",
            total.files(),
            total.copies.len(),
            total.incremental.len(),
            sweep::gigabytes(total.bytes),
            shown
        );
        return Ok(());
    }
    let mut removed = sweep::Removed::default();
    for (_, chosen) in &sweeps {
        let one = sweep::remove(chosen);
        removed.files += one.files;
        removed.dirs += one.dirs;
        removed.bytes += one.bytes;
        removed.failed.extend(one.failed);
    }
    println!(
        "target sweep: removed {} files and {} incremental directories, {} freed ({})",
        removed.files,
        removed.dirs,
        sweep::gigabytes(removed.bytes),
        shown
    );
    if let Some((path, e)) = removed.failed.first() {
        println!("target sweep: {} stale copies or directories could not be deleted and stay, {} the first: {e}", removed.failed.len(), path.display());
    }
    Ok(())
}

fn main() -> ExitCode {
    let all: Vec<String> = std::env::args().skip(1).collect();
    if all.first().is_some_and(|arg| arg == "--sweep") {
        return match sweep(&all[1..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("gpu-plan: {e}");
                ExitCode::from(2)
            }
        };
    }
    let mut base = "main".to_owned();
    let mut head = None;
    let mut skips = Vec::new();
    let mut minimal_tier = false;
    let mut check = false;
    let mut files = Files::Plan;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--minimal" => minimal_tier = true,
            "--environment" => check = true,
            "--all" => files = Files::All,
            _ => match (arg.as_str(), args.next()) {
                ("--base", Some(value)) => base = value,
                ("--head", Some(value)) => head = Some(value),
                ("--skip", Some(value)) => skips.extend(value.split(',').map(str::trim).filter(|name| !name.is_empty()).map(str::to_owned)),
                ("--files", Some(value)) => files = Files::Named(value.split(',').map(str::trim).filter(|file| !file.is_empty()).map(str::to_owned).collect()),
                _ => {
                    eprintln!("{USAGE}");
                    return ExitCode::from(2);
                }
            },
        }
    }
    if !check && !matches!(files, Files::Plan) {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    }
    if check {
        return match check_environment(files, &base, head.as_deref(), &skips, minimal_tier) {
            Ok((text, short)) => {
                print!("{text}");
                if short { ExitCode::from(3) } else { ExitCode::SUCCESS }
            }
            Err(e) => {
                eprintln!("gpu-plan: {e}");
                ExitCode::from(2)
            }
        };
    }
    match plan(&base, head.as_deref(), &skips, minimal_tier) {
        Ok((header, plan, packages)) => {
            print!("{header}{}", render(&plan, &packages));
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("gpu-plan: {e}");
            ExitCode::from(2)
        }
    }
}
