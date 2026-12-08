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

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// The files of a copy beside its executable, by extension, deleted with it:
/// the debug info (`.pdb`), the dep-info (`.d`) and the MSVC linker's export
/// file and import library (`.exp`, `.lib`). Each only with the copy's exact
/// `<stem>-<hash>`, which no other unit carries (an rlib is
/// `lib<stem>-<hash>.rlib`).
const SIDECARS: [&str; 4] = ["pdb", "d", "exp", "lib"];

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

/// Each fingerprint directory's hash and the unit its one `<kind>-<name>.json`
/// names; a hash two directories share, or a directory that is not as
/// expected, has none.
fn units(fingerprint: &Path) -> BTreeMap<String, Option<Unit>> {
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
                Some(Unit { package: package.to_owned(), kind, features: json_string(&text, "features")? })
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
            unit: units.get(hash).cloned().flatten(),
        });
    }

    let mut kept = vec![false; copies.len()];
    match keep {
        Keep::Built(paths) => {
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
    Ok(sweep)
}

/// What [`remove`] did.
#[derive(Debug, Default)]
pub struct Removed {
    pub files: usize,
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
        assert_eq!(copy_name("a_b-0123456789abcdef.exe", ".exe"), Some(("a_b", "0123456789abcdef")));
        assert_eq!(copy_name("a_b-0123456789ABCDEF.exe", ".exe"), None);
        assert_eq!(copy_name("liba-0123456789abcdef.rlib", ".exe"), None);
        assert_eq!(copy_name("a-0123456789abcdef.d", ""), None);
        assert_eq!(copy_name("a-0123456789abcde", ""), None);
        assert_eq!(json_string(r#"{"features":"[\"cuda\"]","x":"y"}"#, "features").as_deref(), Some(r#"[\"cuda\"]"#));
        assert_eq!(gigabytes(111_000_000_000), "111.0 GB");
    }
}
