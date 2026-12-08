//! The stale copies of the workspace's test and bin executables in a target's
//! `deps/` (#906). Cargo never deletes an old artifact: once the dependency
//! graph under a warm worktree changes (a `Cargo.lock` bump, a feature), every
//! test executable relinks under a new hash and the old
//! `deps/<stem>-<hash>.exe` stays, with its `.pdb`, beside the new one. A GPU
//! profile after `main` moved doubled a 150 GB target that way.
//!
//! [`plan`] chooses what to delete, a pure reading of the directory; [`remove`]
//! deletes it. A copy is an executable named `<stem>-<16 hex><EXE_SUFFIX>`, a
//! unit what cargo's fingerprint (`../.fingerprint/<package>-<hash>/`) says it
//! was built as: its package, its target's kind and name
//! (`test-integration-test-<name>`, `test-lib-<name>`, `bin-<name>`,
//! `test-bin-<name>`) and its features. Two units can share a stem: a bin and
//! its own test harness are both `<bin>-<hash>.exe`, two packages can each
//! have a test file of one name (`vision_residency_gpu` in ignis-core and
//! ignis-server), and the same test built with other features is a unit of
//! its own. So the copies are grouped by stem and unit, and in each group
//! one copy stays ([`Keep`]) and the others go. A copy whose fingerprint cannot
//! be read, and a group with no copy to keep, are left alone. Nothing else in
//! the directory is ever chosen: an rlib, an rmeta, a proc-macro's library or
//! an object file has no executable's name.
//!
//! The stale units' incremental directories go too. Rustc names each
//! `incremental/<crate>-<id>`, the id its crate's `StableCrateId` in base 36
//! (a hash of the crate name, cargo's `-C metadata` and the compiler's
//! version), which no file of cargo's names: it is not the unit's hash. What
//! ties the directory to its unit is time: the directory keeps the session of
//! its unit's last compile alone, named `s-<start>-<random>-...` with the
//! session's start in microseconds, and cargo stamps the unit's
//! `.fingerprint/<package>-<hash>/invoked.timestamp` as it starts that
//! compile, a fraction of a second before. So a directory's candidates are the
//! units of its crate's name whose last compile started up to
//! [`SESSION_AFTER`] before its session, and it goes only when it has
//! candidates and none is live; one with none (its unit's last compile failed
//! before its session began, or a fingerprint is gone) stays. A unit is live
//! when it is a build's (any artifact a build reported names its hash) or, in
//! a key no build reported, the last compiled of its key. A directory whose
//! unit a build just compiled has that unit for a candidate and stays.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// The files of a copy beside its executable, by extension, deleted with it:
/// the debug info (`.pdb`), the dep-info (`.d`) and the MSVC linker's export
/// file and import library (`.exp`, `.lib`). Each only with the copy's exact
/// `<stem>-<hash>`, which no other unit carries (an rlib is
/// `lib<stem>-<hash>.rlib`).
const SIDECARS: [&str; 4] = ["pdb", "d", "exp", "lib"];

/// How long after cargo starts a unit's compile rustc may open its incremental
/// session: measured at 0.05 to 0.4 s; more, and the directory has no
/// candidate and stays.
const SESSION_AFTER: Duration = Duration::from_secs(30);
/// The other way, for two clocks' rounding.
const SESSION_BEFORE: Duration = Duration::from_secs(2);

/// Which copy of a unit stays.
pub enum Keep<'a> {
    /// The executables a build reported (cargo's `executable` field), the
    /// copies it just built or found fresh. A bin's is the copy cargo placed
    /// beside `deps/` (`debug/<bin>.exe`), a hard link of its copy in `deps/`,
    /// which is found by its length and modification time. A group none of
    /// whose copies the build reported is not this build's, and stays whole.
    Built(&'a [PathBuf]),
    /// The newest copy of each group, by modification time (every copy of
    /// that time where several share it): the choice with no build to ask.
    Newest,
}

/// What [`plan`] chose: each stale copy's files, and their bytes.
#[derive(Debug, Default)]
pub struct Sweep {
    /// One entry per stale copy: its executable first, then its sidecars.
    pub copies: Vec<Vec<PathBuf>>,
    /// The stale units' incremental directories.
    pub incremental: Vec<PathBuf>,
    pub bytes: u64,
}

impl Sweep {
    pub fn files(&self) -> usize {
        self.copies.iter().map(Vec::len).sum()
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Unit {
    package: String,
    kind: String,
    features: String,
}

struct Copy {
    stem: String,
    hash: String,
    path: PathBuf,
    len: u64,
    modified: SystemTime,
    unit: Option<Unit>,
}

/// `<stem>-<16 lowercase hex><suffix>`, split into the stem and the hash.
fn copy_name<'a>(name: &'a str, exe_suffix: &str) -> Option<(&'a str, &'a str)> {
    let base = name.strip_suffix(exe_suffix)?;
    let (stem, hash) = base.rsplit_once('-')?;
    let hex = hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    (hex && !stem.is_empty() && !stem.contains('.')).then_some((stem, hash))
}

/// The raw text of a JSON string field, its escapes as written.
fn json_string(text: &str, key: &str) -> Option<String> {
    let start = text.find(&format!("\"{key}\":\""))? + key.len() + 4;
    let mut escaped = false;
    for (at, c) in text[start..].char_indices() {
        match c {
            '\\' if !escaped => escaped = true,
            '"' if !escaped => return Some(text[start..start + at].to_owned()),
            _ => escaped = false,
        }
    }
    None
}

/// Each fingerprint directory's hash, the unit its one `<kind>-<name>.json`
/// names and when cargo last started its compile (`invoked.timestamp`); a
/// hash two directories share, or a directory that is not as expected, has
/// none.
fn units(fingerprint: &Path) -> BTreeMap<String, Option<(Unit, Option<SystemTime>)>> {
    let mut units = BTreeMap::new();
    let Ok(entries) = fs::read_dir(fingerprint) else { return units };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some((package, hash)) = name.rsplit_once('-') else { continue };
        let jsons: Vec<PathBuf> = fs::read_dir(entry.path())
            .map(|files| {
                files.flatten().map(|file| file.path()).filter(|path| path.extension().is_some_and(|e| e == "json")).collect()
            })
            .unwrap_or_default();
        let unit = match jsons.as_slice() {
            [json] => fs::read_to_string(json).ok().and_then(|text| {
                let kind = json.file_stem()?.to_string_lossy().into_owned();
                let unit = Unit { package: package.to_owned(), kind, features: json_string(&text, "features")? };
                Some((unit, fs::metadata(entry.path().join("invoked.timestamp")).and_then(|meta| meta.modified()).ok()))
            }),
            _ => None,
        };
        units.entry(hash.to_owned()).and_modify(|seen| *seen = None).or_insert(unit);
    }
    units
}

/// The stale copies in `deps` (a target's `<profile>/deps`), each executable
/// named with `exe_suffix` (`std::env::consts::EXE_SUFFIX` for this host).
pub fn plan(deps: &Path, exe_suffix: &str, keep: Keep) -> io::Result<Sweep> {
    let parent = deps.parent().unwrap_or(deps);
    let units = units(&parent.join(".fingerprint"));
    let mut copies = Vec::new();
    let mut names = BTreeSet::new();
    for entry in fs::read_dir(deps)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        names.insert(name.clone());
        let Some((stem, hash)) = copy_name(&name, exe_suffix) else { continue };
        let meta = entry.metadata()?;
        if !meta.is_file() {
            continue;
        }
        copies.push(Copy {
            stem: stem.to_owned(),
            hash: hash.to_owned(),
            path: entry.path(),
            len: meta.len(),
            modified: meta.modified()?,
            unit: units.get(hash).cloned().flatten().map(|(unit, _)| unit),
        });
    }

    let mut kept = vec![false; copies.len()];
    // The hashes a build reported, any artifact's: the live units' (below).
    let mut built: BTreeSet<String> = BTreeSet::new();
    match keep {
        Keep::Built(paths) => {
            for path in paths {
                let name = path.file_name().map(|name| name.to_string_lossy().into_owned()).unwrap_or_default();
                let base = name.split_once('.').map_or(name.as_str(), |(base, _)| base);
                if let Some((_, hash)) = copy_name(base, "") {
                    built.insert(hash.to_owned());
                }
            }
            let deps = fs::canonicalize(deps)?;
            let parent = deps.parent().map(Path::to_path_buf);
            for path in paths {
                let (Some(dir), Some(name)) = (path.parent(), path.file_name()) else { continue };
                let Ok(dir) = fs::canonicalize(dir) else { continue };
                let name = name.to_string_lossy();
                if dir == deps {
                    for (at, copy) in copies.iter().enumerate() {
                        kept[at] |= copy.path.file_name().is_some_and(|n| n.to_string_lossy() == name);
                    }
                } else if Some(&dir) == parent.as_ref() {
                    // A bin, as cargo placed it: the copy in deps/ it links.
                    let Ok(meta) = fs::metadata(path) else { continue };
                    let Some(bin) = name.strip_suffix(exe_suffix) else { continue };
                    let stem = bin.replace('-', "_");
                    let modified = meta.modified().ok();
                    for (at, copy) in copies.iter().enumerate() {
                        kept[at] |= copy.stem == stem && copy.len == meta.len() && Some(copy.modified) == modified;
                    }
                }
            }
        }
        Keep::Newest => {
            let mut newest: BTreeMap<(&str, &Unit), SystemTime> = BTreeMap::new();
            for copy in &copies {
                let Some(unit) = &copy.unit else { continue };
                let time = newest.entry((&copy.stem, unit)).or_insert(copy.modified);
                *time = (*time).max(copy.modified);
            }
            for (at, copy) in copies.iter().enumerate() {
                kept[at] = copy.unit.as_ref().is_some_and(|unit| newest[&(copy.stem.as_str(), unit)] == copy.modified);
            }
        }
    }

    // A group stays whole unless one of its copies is kept.
    let mut held: BTreeSet<(&str, &Unit)> = BTreeSet::new();
    for (at, copy) in copies.iter().enumerate() {
        if let (true, Some(unit)) = (kept[at], &copy.unit) {
            held.insert((&copy.stem, unit));
        }
    }
    let mut sweep = Sweep::default();
    for (at, copy) in copies.iter().enumerate() {
        let Some(unit) = &copy.unit else { continue };
        if kept[at] || !held.contains(&(copy.stem.as_str(), unit)) {
            continue;
        }
        let mut files = vec![copy.path.clone()];
        sweep.bytes += copy.len;
        for extension in SIDECARS {
            let name = format!("{}-{}.{extension}", copy.stem, copy.hash);
            if names.contains(&name) {
                let path = deps.join(&name);
                sweep.bytes += fs::metadata(&path).map(|meta| meta.len()).unwrap_or(0);
                files.push(path);
            }
        }
        sweep.copies.push(files);
    }
    sweep.copies.sort();
    for (at, copy) in copies.iter().enumerate() {
        if kept[at] && !built.is_empty() {
            built.insert(copy.hash.clone());
        }
    }
    let (incremental, bytes) = stale_incremental(&parent.join("incremental"), &units, &built);
    sweep.incremental = incremental;
    sweep.bytes += bytes;
    Ok(sweep)
}

/// The stale copies of what a build reported (`paths`: the executables,
/// rlibs and rmetas cargo named), one [`Sweep`] per `deps/` they are in, by
/// its canonical path. Under `--target` cargo builds the host's units (build
/// scripts, proc-macros and their libraries) in `<target>/debug/deps` and the
/// rest in `<target>/<triple>/debug/deps`: each is planned on its own, with
/// the paths reported in it or, a bin's, beside it, so a unit reported in one
/// decides nothing in another. Every directory is planned before any is swept.
pub fn plan_built(paths: &[PathBuf], exe_suffix: &str) -> io::Result<Vec<(PathBuf, Sweep)>> {
    let mut groups: BTreeMap<PathBuf, Vec<PathBuf>> = BTreeMap::new();
    for path in paths {
        let Some(dir) = path.parent() else { continue };
        let deps = if dir.file_name().is_some_and(|name| name == "deps") { dir.to_path_buf() } else { dir.join("deps") };
        if let Ok(deps) = fs::canonicalize(deps) {
            groups.entry(deps).or_default().push(path.clone());
        }
    }
    groups
        .into_iter()
        .map(|(deps, paths)| {
            let sweep = plan(&deps, exe_suffix, Keep::Built(&paths)).map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", deps.display())))?;
            Ok((deps, sweep))
        })
        .collect()
}

/// A session's start, from its name `s-<start in base 36 microseconds>-...`.
fn session_start(name: &str) -> Option<SystemTime> {
    let start = name.strip_prefix("s-")?.split(['-', '.']).next()?;
    Some(UNIX_EPOCH + Duration::from_micros(u64::from_str_radix(start, 36).ok()?))
}

/// Whether a unit's target (`test-integration-test-<name>`, `lib-<name>`,
/// `bin-<name>`, ...) is a crate of this name. It may also take a target whose
/// name only ends so: a wider set of candidates keeps more, never less.
fn of_crate(kind: &str, krate: &str) -> bool {
    kind.replace('-', "_").ends_with(&format!("_{krate}"))
}

fn size(path: &Path) -> u64 {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_dir() => fs::read_dir(path).map(|entries| entries.flatten().map(|entry| size(&entry.path())).sum()).unwrap_or(0),
        Ok(meta) => meta.len(),
        Err(_) => 0,
    }
}

/// The incremental directories of stale units, and their bytes: see the
/// module's comment. `built`, the hashes a build reported (empty with no
/// build), are live, and so is the last compiled unit of each key none of
/// whose units a build reported.
fn stale_incremental(incremental: &Path, units: &BTreeMap<String, Option<(Unit, Option<SystemTime>)>>, built: &BTreeSet<String>) -> (Vec<PathBuf>, u64) {
    let known: Vec<(&String, &Unit, SystemTime)> =
        units.iter().filter_map(|(hash, unit)| match unit { Some((unit, Some(invoked))) => Some((hash, unit, *invoked)), _ => None }).collect();
    let mut reported: BTreeSet<&Unit> = BTreeSet::new();
    let mut newest: BTreeMap<&Unit, SystemTime> = BTreeMap::new();
    for (hash, unit, invoked) in &known {
        if built.contains(*hash) {
            reported.insert(unit);
        }
        let time = newest.entry(unit).or_insert(*invoked);
        *time = (*time).max(*invoked);
    }
    let live = |hash: &String, unit: &Unit, invoked: SystemTime| {
        if reported.contains(unit) { built.contains(hash) } else { newest[unit] == invoked }
    };
    let mut stale = Vec::new();
    let mut bytes = 0;
    let Ok(entries) = fs::read_dir(incremental) else { return (stale, bytes) };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some((krate, _)) = name.rsplit_once('-') else { continue };
        let Ok(sessions) = fs::read_dir(entry.path()) else { continue };
        let Some(session) = sessions.flatten().filter_map(|session| session_start(&session.file_name().to_string_lossy())).max() else { continue };
        let candidates: Vec<bool> = known
            .iter()
            .filter(|(_, unit, invoked)| of_crate(&unit.kind, krate) && session + SESSION_BEFORE >= *invoked && session <= *invoked + SESSION_AFTER)
            .map(|(hash, unit, invoked)| live(hash, unit, *invoked))
            .collect();
        if !candidates.is_empty() && !candidates.contains(&true) {
            bytes += size(&entry.path());
            stale.push(entry.path());
        }
    }
    stale.sort();
    (stale, bytes)
}

/// What [`remove`] did.
#[derive(Debug, Default)]
pub struct Removed {
    pub files: usize,
    /// The incremental directories deleted.
    pub dirs: usize,
    pub bytes: u64,
    /// The copies whose executable could not be deleted (a running one on
    /// Windows), each left whole, its sidecars too.
    pub failed: Vec<(PathBuf, io::Error)>,
}

/// Deletes each copy [`plan`] chose: its executable, then its sidecars. A
/// copy whose executable cannot be deleted is left whole and named.
pub fn remove(sweep: &Sweep) -> Removed {
    let mut removed = Removed::default();
    for files in &sweep.copies {
        for (at, file) in files.iter().enumerate() {
            let len = fs::metadata(file).map(|meta| meta.len()).unwrap_or(0);
            match fs::remove_file(file) {
                Ok(()) => {
                    removed.files += 1;
                    removed.bytes += len;
                }
                Err(e) if at == 0 => {
                    removed.failed.push((file.clone(), e));
                    break;
                }
                Err(_) => {}
            }
        }
    }
    for dir in &sweep.incremental {
        let bytes = size(dir);
        match fs::remove_dir_all(dir) {
            Ok(()) => {
                removed.dirs += 1;
                removed.bytes += bytes;
            }
            // What it removed before the failure is not counted.
            Err(e) => removed.failed.push((dir.clone(), e)),
        }
    }
    removed
}

/// Bytes as decimal gigabytes, one decimal.
pub fn gigabytes(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// A fake target: `<root>/debug/deps` and `<root>/debug/.fingerprint`.
    struct Target {
        root: PathBuf,
    }

    impl Target {
        fn new(name: &str) -> Target {
            let root = std::env::temp_dir().join(format!("ignis-sweep-{name}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&root);
            fs::create_dir_all(root.join("debug/deps")).unwrap();
            fs::create_dir_all(root.join("debug/.fingerprint")).unwrap();
            Target { root }
        }
        fn deps(&self) -> PathBuf {
            self.root.join("debug/deps")
        }
        /// A file of `len` bytes, `age` seconds old.
        fn file(&self, relative: &str, len: usize, age: u64) -> PathBuf {
            let path = self.root.join("debug").join(relative);
            fs::write(&path, vec![0u8; len]).unwrap();
            let time = SystemTime::now() - Duration::from_secs(age);
            fs::File::options().write(true).open(&path).unwrap().set_modified(time).unwrap();
            path
        }
        /// The fingerprint of a unit: `<package>-<hash>/<kind>.json`.
        fn unit(&self, package: &str, hash: &str, kind: &str, features: &str) {
            let dir = self.root.join("debug/.fingerprint").join(format!("{package}-{hash}"));
            fs::create_dir_all(&dir).unwrap();
            let features = features.replace('"', "\\\"");
            fs::write(dir.join(format!("{kind}.json")), format!("{{\"rustc\":1,\"features\":\"{features}\",\"target\":2}}")).unwrap();
            fs::write(dir.join(format!("dep-{kind}")), b"").unwrap();
        }
        /// A test executable's copy with its sidecars.
        fn copy(&self, stem: &str, hash: &str, kind: &str, features: &str, age: u64) -> PathBuf {
            self.unit(stem, hash, kind, features);
            for extension in ["pdb", "d"] {
                self.file(&format!("deps/{stem}-{hash}.{extension}"), 7, age);
            }
            self.file(&format!("deps/{stem}-{hash}.exe"), 100, age)
        }
        fn names(&self, sweep: &Sweep) -> Vec<String> {
            sweep.copies.iter().flatten().map(|path| path.file_name().unwrap().to_string_lossy().into_owned()).collect()
        }
    }

    impl Drop for Target {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    const OLD: &str = "00000000000000a1";
    const NEW: &str = "00000000000000b2";

    /// Two hashes of one test and an rlib: the build's copy stays, the other
    /// goes with its .pdb and .d, the rlib and the rmeta stay.
    #[test]
    fn the_copy_a_build_reported_stays_and_the_other_hash_goes_with_its_sidecars() {
        let target = Target::new("built");
        target.copy("round_identity_gpu", OLD, "test-integration-test-round_identity_gpu", "[\"cuda\"]", 600);
        let built = target.copy("round_identity_gpu", NEW, "test-integration-test-round_identity_gpu", "[\"cuda\"]", 900);
        target.unit("ignis-core", "00000000000000c3", "lib-ignis_core", "[]");
        target.file("deps/libignis_core-00000000000000c3.rlib", 50, 900);
        target.file("deps/libignis_core-00000000000000c3.rmeta", 5, 900);
        target.file("deps/libignis_core-00000000000000d4.rlib", 50, 900);

        let sweep = plan(&target.deps(), ".exe", Keep::Built(&[built])).unwrap();
        assert_eq!(
            target.names(&sweep),
            ["round_identity_gpu-00000000000000a1.exe", "round_identity_gpu-00000000000000a1.pdb", "round_identity_gpu-00000000000000a1.d"]
        );
        assert_eq!(sweep.bytes, 114);

        let removed = remove(&sweep);
        assert_eq!((removed.files, removed.bytes, removed.failed.len()), (3, 114, 0));
        let mut left: Vec<String> = fs::read_dir(target.deps()).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        left.sort();
        assert_eq!(
            left,
            [
                "libignis_core-00000000000000c3.rlib",
                "libignis_core-00000000000000c3.rmeta",
                "libignis_core-00000000000000d4.rlib",
                "round_identity_gpu-00000000000000b2.d",
                "round_identity_gpu-00000000000000b2.exe",
                "round_identity_gpu-00000000000000b2.pdb",
            ]
        );
    }

    /// The build's copy stays even when another copy of the unit is newer
    /// (a tier's build of the same test after it): the run executes its own.
    #[test]
    fn a_built_copy_older_than_another_stays() {
        let target = Target::new("older");
        let built = target.copy("decode_lanes_gpu", OLD, "test-integration-test-decode_lanes_gpu", "[\"cuda\"]", 9000);
        target.copy("decode_lanes_gpu", NEW, "test-integration-test-decode_lanes_gpu", "[\"cuda\"]", 60);
        let sweep = plan(&target.deps(), ".exe", Keep::Built(&[built])).unwrap();
        assert_eq!(target.names(&sweep)[0], "decode_lanes_gpu-00000000000000b2.exe");
        assert_eq!(sweep.copies.len(), 1);
    }

    /// A bin and its own test harness share the stem: the build reports the
    /// harness in deps/ and the bin beside it, and both of their copies in
    /// deps/ stay; the bin's old copy goes.
    #[test]
    fn a_bin_and_its_test_harness_share_the_stem_and_both_stay() {
        let target = Target::new("bin");
        let harness = target.copy("ignis_server", "000000000000000e", "test-bin-ignis-server", "[\"cuda\"]", 900);
        target.copy("ignis_server", OLD, "bin-ignis-server", "[\"cuda\"]", 9000);
        let bin = target.copy("ignis_server", NEW, "bin-ignis-server", "[\"cuda\"]", 300);
        // The bin as cargo placed it: a link of its copy, the same length and time.
        let placed = target.root.join("debug/ignis-server.exe");
        fs::copy(&bin, &placed).unwrap();
        fs::File::options().write(true).open(&placed).unwrap().set_modified(fs::metadata(&bin).unwrap().modified().unwrap()).unwrap();

        let sweep = plan(&target.deps(), ".exe", Keep::Built(&[harness, placed])).unwrap();
        assert_eq!(sweep.copies.len(), 1);
        assert_eq!(target.names(&sweep)[0], "ignis_server-00000000000000a1.exe");

        // With no build to ask, the newest of each unit: the same answer.
        let sweep = plan(&target.deps(), ".exe", Keep::Newest).unwrap();
        assert_eq!(sweep.copies.len(), 1);
        assert_eq!(target.names(&sweep)[0], "ignis_server-00000000000000a1.exe");
    }

    /// A stem the build did not report stays whole, and so does a copy whose
    /// fingerprint is gone; a unit of other features is a group of its own.
    /// (Each hash here is one unit's, as cargo's are: a hash two fingerprints
    /// share names no unit.)
    #[test]
    fn what_the_build_did_not_report_and_what_has_no_fingerprint_stay() {
        let target = Target::new("unreported");
        let built = target.copy("vram_plan_gpu", NEW, "test-integration-test-vram_plan_gpu", "[\"cuda\"]", 60);
        target.copy("vram_plan_gpu", "00000000000000f6", "test-integration-test-vram_plan_gpu", "[]", 30);
        target.copy("verify_cut_gpu", "00000000000000c1", "test-integration-test-verify_cut_gpu", "[\"cuda\"]", 9000);
        target.copy("verify_cut_gpu", "00000000000000c2", "test-integration-test-verify_cut_gpu", "[\"cuda\"]", 60);
        target.file("deps/trellis_gpu-0000000000000007.exe", 100, 9000);
        target.copy("trellis_gpu", "0000000000000008", "test-integration-test-trellis_gpu", "[\"cuda\"]", 60);

        let sweep = plan(&target.deps(), ".exe", Keep::Built(&[built])).unwrap();
        assert!(sweep.copies.is_empty(), "{:?}", target.names(&sweep));

        let sweep = plan(&target.deps(), ".exe", Keep::Newest).unwrap();
        assert_eq!(target.names(&sweep), ["verify_cut_gpu-00000000000000c1.exe", "verify_cut_gpu-00000000000000c1.pdb", "verify_cut_gpu-00000000000000c1.d"]);
    }

    /// On Linux an executable has no extension, and its copy is the binary
    /// and its .d alone.
    #[test]
    fn a_linux_copy_is_the_binary_and_its_dep_info() {
        let target = Target::new("linux");
        target.unit("t", OLD, "test-integration-test-t_gpu", "[]");
        target.unit("t", NEW, "test-integration-test-t_gpu", "[]");
        target.file(&format!("deps/t_gpu-{OLD}"), 100, 900);
        target.file(&format!("deps/t_gpu-{OLD}.d"), 7, 900);
        let built = target.file(&format!("deps/t_gpu-{NEW}"), 100, 60);
        target.file(&format!("deps/libt-{OLD}.so"), 9, 900);
        target.file(&format!("deps/t_gpu-{OLD}.t_gpu.abc.rcgu.o"), 9, 900);
        let sweep = plan(&target.deps(), "", Keep::Built(&[built])).unwrap();
        assert_eq!(target.names(&sweep), [format!("t_gpu-{OLD}"), format!("t_gpu-{OLD}.d")]);
        assert_eq!(sweep.bytes, 107);
    }

    fn base36(mut n: u64) -> String {
        let digits = b"0123456789abcdefghijklmnopqrstuvwxyz";
        let mut out = Vec::new();
        loop {
            out.push(digits[(n % 36) as usize]);
            n /= 36;
            if n == 0 {
                break;
            }
        }
        out.reverse();
        String::from_utf8(out).unwrap()
    }

    impl Target {
        /// A unit cargo last started compiling at `at`.
        fn compiled(&self, package: &str, hash: &str, kind: &str, at: SystemTime) {
            self.unit(package, hash, kind, "[\"cuda\"]");
            let stamp = self.root.join("debug/.fingerprint").join(format!("{package}-{hash}")).join("invoked.timestamp");
            fs::write(&stamp, b"").unwrap();
            fs::File::options().write(true).open(&stamp).unwrap().set_modified(at).unwrap();
        }
        /// An incremental directory whose one session started at `at`, 1000 bytes.
        fn session(&self, dir: &str, at: SystemTime) -> PathBuf {
            let micros = at.duration_since(UNIX_EPOCH).unwrap().as_micros() as u64;
            let crate_dir = self.root.join("debug/incremental").join(dir);
            let session = crate_dir.join(format!("s-{}-0b1xd9u-432xbaixkmqf9plvr83r3wpuk", base36(micros)));
            fs::create_dir_all(&session).unwrap();
            fs::write(session.join("dep-graph.bin"), vec![0u8; 1000]).unwrap();
            fs::write(crate_dir.join(format!("s-{}-0b1xd9u.lock", base36(micros))), b"").unwrap();
            crate_dir
        }
    }

    fn ago(seconds: f64) -> SystemTime {
        SystemTime::now() - Duration::from_secs_f64(seconds)
    }

    fn dir_names(sweep: &Sweep) -> Vec<String> {
        sweep.incremental.iter().map(|path| path.file_name().unwrap().to_string_lossy().into_owned()).collect()
    }

    /// The incremental directory of a unit whose key has a later compile goes;
    /// the directories of a crate's lib and its test harness, compiled
    /// together in an old build, both go; the new build's stay, and so does a
    /// directory no compile's time names.
    #[test]
    fn a_stale_units_incremental_directory_goes() {
        let target = Target::new("incremental");
        let (old, new) = (ago(9000.0), ago(600.0));
        target.compiled("ignis-core", OLD, "test-integration-test-round_identity_gpu", old);
        target.compiled("ignis-core", NEW, "test-integration-test-round_identity_gpu", new);
        target.compiled("ignis-core", "00000000000000c1", "lib-ignis_core", old);
        target.compiled("ignis-core", "00000000000000c2", "test-lib-ignis_core", old);
        target.compiled("ignis-core", "00000000000000c3", "lib-ignis_core", new);
        target.compiled("ignis-core", "00000000000000c4", "test-lib-ignis_core", new);
        target.session("round_identity_gpu-1753nl8hfono7", old + Duration::from_millis(300));
        target.session("round_identity_gpu-1myrm9r302fui", new + Duration::from_millis(300));
        target.session("ignis_core-0589y98wwd2or", old + Duration::from_millis(200));
        target.session("ignis_core-0tnumo8z37rkc", old + Duration::from_millis(250));
        target.session("ignis_core-2185eoo8n80iw", new + Duration::from_millis(200));
        target.session("ignis_core-2ymzvbnoe06hh", new + Duration::from_millis(250));
        target.session("ignis_core-3v2q42no9ytpa", ago(50000.0));
        target.file("deps/libignis_core-00000000000000c1.rlib", 50, 9000);

        let sweep = plan(&target.deps(), ".exe", Keep::Newest).unwrap();
        assert_eq!(dir_names(&sweep), ["ignis_core-0589y98wwd2or", "ignis_core-0tnumo8z37rkc", "round_identity_gpu-1753nl8hfono7"]);
        assert_eq!(sweep.bytes, 3000);
        let removed = remove(&sweep);
        assert_eq!((removed.dirs, removed.bytes, removed.failed.len()), (3, 3000, 0));
        let mut left: Vec<String> =
            fs::read_dir(target.root.join("debug/incremental")).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        left.sort();
        assert_eq!(left, ["ignis_core-2185eoo8n80iw", "ignis_core-2ymzvbnoe06hh", "ignis_core-3v2q42no9ytpa", "round_identity_gpu-1myrm9r302fui"]);
        assert!(target.root.join("debug/deps/libignis_core-00000000000000c1.rlib").exists());
    }

    /// A build's units are live whatever compiled later, a library's too (its
    /// rlib in the report): the other copy's directory goes, theirs stay.
    #[test]
    fn a_builds_units_keep_their_incremental_directories() {
        let target = Target::new("incremental-built");
        let (earlier, later) = (ago(9000.0), ago(600.0));
        target.compiled("ignis-core", OLD, "test-integration-test-decode_lanes_gpu", earlier);
        target.compiled("ignis-core", NEW, "test-integration-test-decode_lanes_gpu", later);
        target.compiled("ignis-core", "00000000000000c1", "lib-ignis_core", earlier);
        target.compiled("ignis-core", "00000000000000c2", "lib-ignis_core", later);
        let built = [target.file(&format!("deps/decode_lanes_gpu-{OLD}.exe"), 100, 9000), target.file("deps/libignis_core-00000000000000c1.rlib", 50, 9000)];
        target.session("decode_lanes_gpu-1753nl8hfono7", earlier + Duration::from_millis(300));
        target.session("decode_lanes_gpu-1myrm9r302fui", later + Duration::from_millis(300));
        target.session("ignis_core-0589y98wwd2or", earlier + Duration::from_millis(300));
        target.session("ignis_core-0tnumo8z37rkc", later + Duration::from_millis(300));

        let sweep = plan(&target.deps(), ".exe", Keep::Built(&built)).unwrap();
        assert_eq!(dir_names(&sweep), ["decode_lanes_gpu-1myrm9r302fui", "ignis_core-0tnumo8z37rkc"]);
        // With no build to ask, the later compiles are the live ones.
        let sweep = plan(&target.deps(), ".exe", Keep::Newest).unwrap();
        assert_eq!(dir_names(&sweep), ["decode_lanes_gpu-1753nl8hfono7", "ignis_core-0589y98wwd2or"]);
    }

    /// A build's report spans two `deps/`: `.cargo/config.toml` pins the
    /// triple, so cargo builds the host's units (build scripts, proc-macros
    /// and their libraries, an rlib here) in `debug/deps` and the rest in
    /// `<triple>/debug/deps`. Each is swept on its own with what was reported
    /// in it: the triple's old test and bin copies go; in the host's, a pair
    /// it did not report stays whole, and the triple's report, which names
    /// one of its hashes, decides nothing there (cargo's hashes never meet
    /// across the two; the test makes them, to see that): its key's last
    /// compile stays live and the other's incremental directory goes.
    #[test]
    fn a_report_across_two_deps_directories_sweeps_each_on_its_own() {
        let host = Target::new("two-host");
        let triple = Target::new("two-triple");
        let kind = "test-integration-test-round_identity_gpu";
        let test = triple.copy("round_identity_gpu", NEW, kind, "[\"cuda\"]", 60);
        triple.copy("round_identity_gpu", OLD, kind, "[\"cuda\"]", 9000);
        let bin = triple.copy("ignis_server", "00000000000000e2", "bin-ignis-server", "[\"cuda\"]", 300);
        triple.copy("ignis_server", "00000000000000e1", "bin-ignis-server", "[\"cuda\"]", 9000);
        let placed = triple.root.join("debug/ignis-server.exe");
        fs::copy(&bin, &placed).unwrap();
        fs::File::options().write(true).open(&placed).unwrap().set_modified(fs::metadata(&bin).unwrap().modified().unwrap()).unwrap();

        host.unit("helper", "00000000000000c3", "lib-helper", "[]");
        let rlib = host.file("deps/libhelper-00000000000000c3.rlib", 50, 60);
        let (earlier, later) = (ago(9000.0), ago(600.0));
        host.copy("round_identity_gpu", NEW, kind, "[\"cuda\"]", 9000);
        host.copy("round_identity_gpu", OLD, kind, "[\"cuda\"]", 600);
        host.compiled("round_identity_gpu", NEW, kind, earlier);
        host.compiled("round_identity_gpu", OLD, kind, later);
        host.session("round_identity_gpu-1753nl8hfono7", earlier + Duration::from_millis(300));
        host.session("round_identity_gpu-1myrm9r302fui", later + Duration::from_millis(300));

        let sweeps = plan_built(&[test, placed, rlib], ".exe").unwrap();
        let dirs: Vec<PathBuf> = sweeps.iter().map(|(deps, _)| deps.clone()).collect();
        assert_eq!(dirs, [fs::canonicalize(host.deps()).unwrap(), fs::canonicalize(triple.deps()).unwrap()]);
        assert!(sweeps[0].1.copies.is_empty(), "{:?}", host.names(&sweeps[0].1));
        assert_eq!(dir_names(&sweeps[0].1), ["round_identity_gpu-1753nl8hfono7"]);
        assert_eq!(
            triple.names(&sweeps[1].1),
            [
                "ignis_server-00000000000000e1.exe",
                "ignis_server-00000000000000e1.pdb",
                "ignis_server-00000000000000e1.d",
                "round_identity_gpu-00000000000000a1.exe",
                "round_identity_gpu-00000000000000a1.pdb",
                "round_identity_gpu-00000000000000a1.d",
            ]
        );
        assert!(sweeps[1].1.incremental.is_empty());

        for (_, sweep) in &sweeps {
            assert!(remove(sweep).failed.is_empty());
        }
        let left = |target: &Target| {
            let mut left: Vec<String> =
                fs::read_dir(target.deps()).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).filter(|name| name.ends_with(".exe") || name.ends_with(".rlib")).collect();
            left.sort();
            left
        };
        assert_eq!(left(&host), ["libhelper-00000000000000c3.rlib", "round_identity_gpu-00000000000000a1.exe", "round_identity_gpu-00000000000000b2.exe"]);
        assert_eq!(left(&triple), ["ignis_server-00000000000000e2.exe", "round_identity_gpu-00000000000000b2.exe"]);
    }

    /// Two packages' test files of one name are two units, both kept.
    #[test]
    fn two_packages_tests_of_one_name_are_two_units() {
        let target = Target::new("packages");
        for (package, hash, age) in [("ignis-core", OLD, 60), ("ignis-server", NEW, 30)] {
            target.unit(package, hash, "test-integration-test-vision_residency_gpu", "[\"cuda\"]");
            target.file(&format!("deps/vision_residency_gpu-{hash}.exe"), 100, age);
        }
        let sweep = plan(&target.deps(), ".exe", Keep::Newest).unwrap();
        assert!(sweep.copies.is_empty(), "{:?}", target.names(&sweep));
    }

    #[test]
    fn names_and_fields() {
        assert_eq!(session_start("s-hovmevry2z-0b1xd9u-432xbaixkmqf9plvr83r3wpuk"), Some(UNIX_EPOCH + Duration::from_micros(u64::from_str_radix("hovmevry2z", 36).unwrap())));
        assert_eq!(session_start("s-hovmevry2z-0b1xd9u.lock"), session_start("s-hovmevry2z-0b1xd9u-working"));
        assert_eq!(session_start("dep-graph.bin"), None);
        assert!(of_crate("test-integration-test-it_test", "it_test") && of_crate("bin-ignis-server", "ignis_server") && !of_crate("lib-ignis_core", "core_x"));
        assert_eq!(copy_name("a_b-0123456789abcdef.exe", ".exe"), Some(("a_b", "0123456789abcdef")));
        assert_eq!(copy_name("a_b-0123456789ABCDEF.exe", ".exe"), None);
        assert_eq!(copy_name("liba-0123456789abcdef.rlib", ".exe"), None);
        assert_eq!(copy_name("a-0123456789abcdef.d", ""), None);
        assert_eq!(copy_name("a-0123456789abcde", ""), None);
        assert_eq!(json_string(r#"{"features":"[\"cuda\"]","x":"y"}"#, "features").as_deref(), Some(r#"[\"cuda\"]"#));
        assert_eq!(gigabytes(111_000_000_000), "111.0 GB");
    }
}
