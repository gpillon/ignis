//! The GPU test profile's quick and minimal tiers (#892): which GPU tests a
//! diff runs.
//!
//! `mk/gpu-tests.txt` lists every test file that holds `#[ignore]`d GPU
//! tests, each with its tier and the source areas it covers. [`select`] (the
//! quick tier) and [`minimal`] are the choice, pure functions of that
//! manifest, the paths a diff changed and the binaries to skip; `gpu-plan`
//! (src/main.rs) reads the diff and the files and prints the plan the profile
//! scripts run.

use std::collections::{BTreeMap, BTreeSet};

pub mod sweep;

/// A test file's tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    /// Runs in the quick tier when the diff touches one of its areas; a
    /// narrowed one ([`Entry::narrow`]) under its env.
    Quick,
    /// Runs in the full profile alone.
    Full,
    /// Runs in the quick tier whatever the diff: a model family's canary.
    Canary,
}

/// One test file of the manifest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub tier: Tier,
    /// Its path from the repository's root, `crates/<crate>/tests/<name>.rs`.
    pub path: String,
    pub areas: Vec<String>,
    /// A `narrow` line's env: the quick tier runs the file under it, the full
    /// profile without it.
    pub narrow: Option<Narrow>,
}

/// How the quick tier narrows an exhaustive test file: through env knobs the
/// file already reads, to one representative run of each code path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Narrow {
    /// The `K=V` pairs, in the manifest's order.
    pub env: Vec<(String, String)>,
    /// What the narrowing leaves out, for the plan's reader.
    pub leaves_out: String,
}

impl Narrow {
    /// The env as the plan prints it: `K=V` pairs, space-separated.
    pub fn env_line(&self) -> String {
        self.env.iter().map(|(key, value)| format!("{key}={value}")).collect::<Vec<_>>().join(" ")
    }
}

/// The manifest, `mk/gpu-tests.txt`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Manifest {
    /// Each area's globs, by name.
    pub areas: BTreeMap<String, Vec<String>>,
    pub entries: Vec<Entry>,
    pub exempt: Vec<(String, String)>,
    /// The paths a GPU test can depend on: one of them that no area claims
    /// runs every quick file.
    pub watch: Vec<String>,
    /// Watched paths no GPU test depends on.
    pub cpu: Vec<String>,
    /// The kernel leaf's op tests: a CTest name prefix, with the areas whose
    /// paths select it.
    pub ctest: Vec<(String, Vec<String>)>,
    /// Each `minimal` line: a test file and the areas it represents in the
    /// minimal tier.
    pub minimal: Vec<(String, Vec<String>)>,
    /// The CTest name prefixes the minimal tier runs for a kernel path no
    /// `ctest` line claims.
    pub smoke: Vec<String>,
    /// `minimal-budget`: the seconds the minimal tier gives the quick files
    /// the diff changes, and what an unmeasured one counts.
    pub budget: Option<u32>,
    pub unmeasured: Option<u32>,
    /// Each `measured` line: a test file's wall time on the card, in seconds.
    pub measured: Vec<(String, u32)>,
    /// Each file of a `needs` line (#904): the need, the bytes its tests
    /// hold of it, and the file.
    pub needs: Vec<(Need, u64, String)>,
    /// Each `margin` line: what the library leaves free beside a need.
    pub margins: BTreeMap<Need, u64>,
}

/// What a test file asks of the machine beside the card (#904), which the
/// profile checks before its lock: a test the machine cannot host fails
/// under the profile, for the machine and not the code.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Need {
    /// Available physical memory: the file loads a model through the
    /// server's load, whose host plan refuses a load that would leave less
    /// than its margin (`ignis_core::residency::plan_host`).
    HostRam,
    /// Free space on the KV-disk test volume, `IGNIS_KV_DISK_TEST_DIR`'s (the
    /// worktree's `.scratch/kv-disk-gpu` when unset): the file writes a
    /// KV-disk tier there, which leaves its margin free on the volume.
    KvDisk,
}

impl Need {
    pub const ALL: [Need; 2] = [Need::HostRam, Need::KvDisk];

    /// Its word in the manifest.
    pub fn word(self) -> &'static str {
        match self {
            Need::HostRam => "host-ram",
            Need::KvDisk => "kv-disk",
        }
    }

    fn parse(word: &str) -> Option<Need> {
        Need::ALL.into_iter().find(|need| need.word() == word)
    }

    /// What the machine holds of it, for the reader.
    fn what(self) -> &'static str {
        match self {
            Need::HostRam => "available host RAM",
            Need::KvDisk => "free space on the KV-disk test volume",
        }
    }
}

const GIB: u64 = 1 << 30;

/// `34.4G` (GiB, up to three decimals), `473M` (MiB) or a count of bytes.
fn size(word: &str) -> Result<u64, String> {
    let (number, unit) = match word.char_indices().last() {
        Some((at, 'G')) => (&word[..at], GIB),
        Some((at, 'M')) => (&word[..at], 1 << 20),
        _ => (word, 1),
    };
    let parsed = match number.split_once('.') {
        None => number.parse::<u64>().ok().and_then(|whole| whole.checked_mul(unit)),
        Some((whole, fraction)) if unit > 1 && (1..=3).contains(&fraction.len()) && fraction.bytes().all(|b| b.is_ascii_digit()) => {
            let scale = 10u64.pow(fraction.len() as u32);
            let fraction = fraction.parse::<u64>().ok().map(|fraction| fraction * unit / scale);
            whole.parse::<u64>().ok().and_then(|whole| whole.checked_mul(unit)).zip(fraction).and_then(|(whole, fraction)| whole.checked_add(fraction))
        }
        _ => None,
    };
    parsed.ok_or_else(|| format!("`{word}` is no size (like 34.4G, 473M or a count of bytes)"))
}

/// Bytes as the plan prints them: GiB with one decimal.
pub fn gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / GIB as f64)
}

/// The minimal tier's budget for the changed quick files, by default.
pub const DEFAULT_BUDGET_SECONDS: u32 = 15 * 60;
/// What a changed quick file with no `measured` line counts, by default.
pub const DEFAULT_UNMEASURED_SECONDS: u32 = 2 * 60;

/// The minimal tier's budget as a plan spent it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    pub seconds: u32,
    pub used: u32,
    /// What an unmeasured file counted.
    pub unmeasured: u32,
}

/// The tier a plan is for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Profile {
    /// [`select`]: the quick files the diff's areas touch.
    #[default]
    Quick,
    /// [`minimal`]: one representative file per touched area.
    Minimal,
}

/// Test file -> the globs of the support files it includes.
pub type Includes = BTreeMap<String, Vec<String>>;

/// Why a test file runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Why {
    /// The diff touches this area: the first changed path it claims.
    Area { area: String, path: String },
    /// The diff touches the file itself, or a support file it includes.
    Own { path: String },
    /// A canary, whatever the diff.
    Canary,
    /// The minimal tier: the representative of an area the diff touches, with
    /// the first changed path it claims (or a support file of one of the
    /// area's files).
    Represents { area: String, path: String },
    /// The diff touches a path a GPU test can depend on that no area claims,
    /// so every quick file runs: the first such path.
    Unclaimed { path: String },
}

/// One test file the quick tier runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Run {
    pub path: String,
    pub why: Why,
    /// The env a narrowed file runs under.
    pub narrow: Option<Narrow>,
}

/// Which of the kernel leaf's op tests (CTest) the quick tier runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ctest {
    /// The diff touches nothing under `kernel/` a GPU test depends on.
    None,
    /// Every one: the diff touches this path under `kernel/`, which no
    /// `ctest` line's areas claim.
    All { path: String },
    /// The tests whose names start with one of these, sorted.
    Prefixes(Vec<String>),
}

impl Manifest {
    /// The minimal tier's budget for the changed quick files, in seconds.
    pub fn budget_seconds(&self) -> u32 {
        self.budget.unwrap_or(DEFAULT_BUDGET_SECONDS)
    }

    /// What a changed quick file with no `measured` line counts, in seconds.
    pub fn unmeasured_seconds(&self) -> u32 {
        self.unmeasured.unwrap_or(DEFAULT_UNMEASURED_SECONDS)
    }

    /// A test file's measured seconds, or what an unmeasured one counts.
    fn seconds(&self, path: &str) -> u32 {
        self.measured.iter().find(|(measured, _)| measured == path).map_or(self.unmeasured_seconds(), |(_, seconds)| *seconds)
    }
}

/// `90s` or `15m`, in seconds.
fn duration(word: &str) -> Result<u32, String> {
    let parsed = match word.char_indices().last() {
        Some((at, 's')) => word[..at].parse::<u32>().ok(),
        Some((at, 'm')) => word[..at].parse::<u32>().ok().and_then(|minutes| minutes.checked_mul(60)),
        _ => None,
    };
    parsed.ok_or_else(|| format!("`{word}` is no duration (like 90s or 15m)"))
}

/// What a tier runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub profile: Profile,
    pub ctest: Ctest,
    /// The minimal tier: the first kernel path no `ctest` line claims, for
    /// which the smoke set runs.
    pub smoke: Option<String>,
    pub runs: Vec<Run>,
    /// The `full` test files the diff touches, which the quick tier leaves
    /// out: the full profile runs them.
    pub left_out: Vec<String>,
    /// The changed paths a GPU test can depend on that no area claims.
    pub unclaimed: Vec<String>,
    /// The test files the plan would run that a skip named.
    pub skipped: Vec<String>,
    /// The minimal tier: the narrowed files the diff touches, which run in the
    /// quick tier.
    pub quick_only: Vec<String>,
    /// The minimal tier: the changed quick files past its budget, with the
    /// seconds each counts, which run in the quick tier.
    pub over_budget: Vec<(String, u32)>,
    /// The minimal tier's budget, where the diff changes a quick file.
    pub budget: Option<Budget>,
}

/// Parse the manifest's text: one directive a line, blank lines and `#`
/// comments aside.
///
/// ```text
/// area <name> <glob>...          the paths an area claims
/// quick <test file> <area>...    runs when the diff touches one of its areas
/// narrow <test file> <area>... env K=V...: <what it leaves out>
///                                a quick file run under env knobs it reads;
///                                the full profile runs it whole
/// full <test file> <area>...     runs in the full profile alone
/// canary <test file> <area>...   runs in the quick tier whatever the diff
/// exempt <test file>: <reason>   holds no GPU test the profile runs
/// watch <glob>...                paths a GPU test can depend on
/// cpu <glob>...                  watched paths no GPU test depends on
/// ctest <name prefix> <area>...  the op tests (CTest) a kernel change in one of its areas runs
/// minimal <test file> <area>...  the minimal tier's representative of each of these areas
/// smoke <name prefix>...         the op tests the minimal tier runs for a kernel path no ctest line claims
/// minimal-budget <d> [unmeasured <d>]
///                                the minimal tier's time for the quick files the diff changes (15m), and
///                                what an unmeasured one counts (2m); a duration is `90s` or `15m`
/// measured <test file> <d>       a test file's wall time on the card
/// needs <need> <size> <test file>...
///                                what the files' tests hold of a need (#904): `host-ram`, of
///                                the available physical memory; `kv-disk`, of the KV-disk test
///                                volume; a size is like 34.4G, 473M or a count of bytes
/// margin <need> <size>           what the library leaves free beside the need
/// ```
pub fn parse(text: &str) -> Result<Manifest, String> {
    let mut manifest = Manifest::default();
    for (number, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let at = |what: String| format!("line {}: {what}: `{line}`", number + 1);
        let mut words = line.split_whitespace();
        let directive = words.next().unwrap_or("");
        match directive {
            "area" => {
                let name = words.next().ok_or_else(|| at("an area with no name".into()))?;
                let globs: Vec<String> = words.map(str::to_owned).collect();
                if globs.is_empty() {
                    return Err(at(format!("area {name} claims no path")));
                }
                if manifest.areas.insert(name.to_owned(), globs).is_some() {
                    return Err(at(format!("area {name} is defined twice")));
                }
            }
            "quick" | "full" | "canary" => {
                let tier = match directive {
                    "quick" => Tier::Quick,
                    "full" => Tier::Full,
                    _ => Tier::Canary,
                };
                let path = words.next().ok_or_else(|| at("a test file's line names no file".into()))?;
                manifest.entries.push(Entry { tier, path: path.to_owned(), areas: words.map(str::to_owned).collect(), narrow: None });
            }
            "narrow" => {
                let (head, leaves_out) = line.split_once(": ").ok_or_else(|| at("a narrow line says what the narrowing leaves out after a colon".into()))?;
                let mut words = head.split_whitespace().skip(1);
                let path = words.next().ok_or_else(|| at("a test file's line names no file".into()))?;
                let areas: Vec<String> = words.by_ref().take_while(|word| *word != "env").map(str::to_owned).collect();
                let mut env = Vec::new();
                for pair in words {
                    let (key, value) = pair
                        .split_once('=')
                        .filter(|(key, value)| !key.is_empty() && !value.is_empty() && key.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'))
                        .ok_or_else(|| at(format!("`{pair}` is no K=V")))?;
                    env.push((key.to_owned(), value.to_owned()));
                }
                if env.is_empty() {
                    return Err(at("a narrow line names no env: `env K=V...` after its areas".into()));
                }
                let narrow = Narrow { env, leaves_out: leaves_out.trim().to_owned() };
                manifest.entries.push(Entry { tier: Tier::Quick, path: path.to_owned(), areas, narrow: Some(narrow) });
            }
            "watch" | "cpu" => {
                let globs = if directive == "watch" { &mut manifest.watch } else { &mut manifest.cpu };
                globs.extend(words.map(str::to_owned));
            }
            "ctest" => {
                let prefix = words.next().ok_or_else(|| at("a ctest line names no prefix".into()))?;
                manifest.ctest.push((prefix.to_owned(), words.map(str::to_owned).collect()));
            }
            "minimal" => {
                let path = words.next().ok_or_else(|| at("a minimal line names no file".into()))?;
                manifest.minimal.push((path.to_owned(), words.map(str::to_owned).collect()));
            }
            "smoke" => manifest.smoke.extend(words.map(str::to_owned)),
            "minimal-budget" => {
                let form = || at("a minimal-budget line is `minimal-budget <duration> [unmeasured <duration>]`".into());
                let budget = words.next().ok_or_else(form)?;
                manifest.budget = Some(duration(budget).map_err(&at)?);
                match (words.next(), words.next(), words.next()) {
                    (None, _, _) => {}
                    (Some("unmeasured"), Some(unmeasured), None) => manifest.unmeasured = Some(duration(unmeasured).map_err(&at)?),
                    _ => return Err(form()),
                }
            }
            "measured" => {
                let (Some(path), Some(seconds), None) = (words.next(), words.next(), words.next()) else {
                    return Err(at("a measured line is `measured <test file> <duration>`".into()));
                };
                manifest.measured.push((path.to_owned(), duration(seconds).map_err(&at)?));
            }
            "needs" => {
                let form = || at("a needs line is `needs host-ram|kv-disk <size> <test file>...`".into());
                let need = words.next().and_then(Need::parse).ok_or_else(form)?;
                let bytes = size(words.next().ok_or_else(form)?).map_err(&at)?;
                let files: Vec<&str> = words.collect();
                if files.is_empty() {
                    return Err(form());
                }
                manifest.needs.extend(files.into_iter().map(|path| (need, bytes, path.to_owned())));
            }
            "margin" => {
                let (Some(need), Some(bytes), None) = (words.next().and_then(Need::parse), words.next(), words.next()) else {
                    return Err(at("a margin line is `margin host-ram|kv-disk <size>`".into()));
                };
                if manifest.margins.insert(need, size(bytes).map_err(&at)?).is_some() {
                    return Err(at(format!("the {} margin is given twice", need.word())));
                }
            }
            "exempt" => {
                let rest = line["exempt".len()..].trim();
                let (path, reason) = rest.split_once(':').ok_or_else(|| at("an exemption names no reason after a colon".into()))?;
                manifest.exempt.push((path.trim().to_owned(), reason.trim().to_owned()));
            }
            other => return Err(at(format!("`{other}` is no directive"))),
        }
    }
    Ok(manifest)
}

/// Whether a path matches a glob: `**` is any number of whole segments, `*`
/// any run of characters inside one, `?` one character.
pub fn glob_matches(glob: &str, path: &str) -> bool {
    fn segments(glob: &[&str], path: &[&str]) -> bool {
        match glob.split_first() {
            None => path.is_empty(),
            Some((&"**", rest)) => (0..=path.len()).any(|skip| segments(rest, &path[skip..])),
            Some((first, rest)) => path.split_first().is_some_and(|(segment, others)| {
                segment_matches(first.as_bytes(), segment.as_bytes()) && segments(rest, others)
            }),
        }
    }
    fn segment_matches(glob: &[u8], text: &[u8]) -> bool {
        match glob.split_first() {
            None => text.is_empty(),
            Some((b'*', rest)) => (0..=text.len()).any(|skip| segment_matches(rest, &text[skip..])),
            Some((b'?', rest)) => !text.is_empty() && segment_matches(rest, &text[1..]),
            Some((c, rest)) => text.first() == Some(c) && segment_matches(rest, &text[1..]),
        }
    }
    let glob: Vec<&str> = glob.split('/').collect();
    let path: Vec<&str> = path.split('/').collect();
    segments(&glob, &path)
}

impl Manifest {
    /// Whether an area claims a path.
    fn claimed(&self, path: &str) -> bool {
        self.areas.values().flatten().any(|glob| glob_matches(glob, path))
    }

    /// Whether a `cpu` glob matches a path.
    fn cpu(&self, path: &str) -> bool {
        self.cpu.iter().any(|glob| glob_matches(glob, path))
    }

    /// Whether a path is one a GPU test can depend on and no area claims.
    fn unclaimed(&self, path: &str) -> bool {
        self.watch.iter().any(|glob| glob_matches(glob, path)) && !self.cpu(path) && !self.claimed(path)
    }

    /// The op tests a diff runs: the prefixes of the `ctest` lines whose
    /// areas claim its paths under `kernel/`, every test for such a path
    /// none claims, none for a diff with no such path.
    fn ctest(&self, changed: &[&str]) -> Ctest {
        let mut prefixes = BTreeSet::new();
        for path in self.kernel_paths(changed) {
            let claiming = self.ctest_claiming(path);
            if claiming.is_empty() {
                return Ctest::All { path: path.to_owned() };
            }
            prefixes.extend(claiming);
        }
        if prefixes.is_empty() { Ctest::None } else { Ctest::Prefixes(prefixes.into_iter().collect()) }
    }

    /// The minimal tier's op tests: the quick tier's prefixes, and for a
    /// kernel path no `ctest` line claims the smoke set instead of every test,
    /// with the first such path.
    fn minimal_ctest(&self, changed: &[&str]) -> (Ctest, Option<String>) {
        let mut prefixes = BTreeSet::new();
        let mut smoke = None;
        for path in self.kernel_paths(changed) {
            let claiming = self.ctest_claiming(path);
            if claiming.is_empty() && smoke.is_none() {
                smoke = Some(path.to_owned());
                prefixes.extend(self.smoke.iter().cloned());
            }
            prefixes.extend(claiming);
        }
        (if prefixes.is_empty() { Ctest::None } else { Ctest::Prefixes(prefixes.into_iter().collect()) }, smoke)
    }

    /// The changed paths under `kernel/` a GPU test can depend on.
    fn kernel_paths<'a>(&self, changed: &[&'a str]) -> Vec<&'a str> {
        changed.iter().copied().filter(|path| path.starts_with("kernel/") && !self.cpu(path)).collect()
    }

    /// The prefixes of the `ctest` lines whose areas claim a path.
    fn ctest_claiming(&self, path: &str) -> Vec<String> {
        let claims = |areas: &Vec<String>| areas.iter().any(|area| self.areas.get(area).is_some_and(|globs| globs.iter().any(|glob| glob_matches(glob, path))));
        self.ctest.iter().filter(|(_, areas)| claims(areas)).map(|(prefix, _)| prefix.clone()).collect()
    }

    /// Why an entry is touched by the diff: the file itself or a support file
    /// it includes first, then the first of its areas that claims a path.
    fn touched(&self, entry: &Entry, changed: &[&str], includes: &Includes) -> Option<Why> {
        let own = includes.get(&entry.path).map(Vec::as_slice).unwrap_or(&[]);
        if let Some(path) = changed.iter().find(|path| **path == entry.path || own.iter().any(|glob| glob_matches(glob, path))) {
            return Some(Why::Own { path: (*path).to_owned() });
        }
        self.touched_area(entry, changed).map(|(area, path)| Why::Area { area, path })
    }

    /// The first of an entry's areas that claims a changed path, with that path.
    fn touched_area(&self, entry: &Entry, changed: &[&str]) -> Option<(String, String)> {
        entry.areas.iter().find_map(|area| {
            let globs = self.areas.get(area)?;
            changed.iter().find(|path| globs.iter().any(|glob| glob_matches(glob, path))).map(|path| (area.clone(), (*path).to_owned()))
        })
    }
}

/// The support files a test file includes, as globs from the repository's
/// root: each `#[path = "..."]` module (a `mod.rs` its whole directory, whose
/// files it may include in turn) and each `mod <name>;` with no such
/// attribute (`<name>.rs` and `<name>/`), resolved from the file's directory.
pub fn includes_of(path: &str, source: &str) -> Vec<String> {
    let directory = path.rsplit_once('/').map_or("", |(directory, _)| directory);
    let resolve = |relative: &str| {
        let mut parts: Vec<&str> = directory.split('/').filter(|part| !part.is_empty()).collect();
        for part in relative.split('/') {
            match part {
                "." | "" => {}
                ".." => {
                    parts.pop();
                }
                _ => parts.push(part),
            }
        }
        parts.join("/")
    };
    let mut includes = Vec::new();
    let mut attribute = false;
    for line in source.lines().map(str::trim) {
        if let Some(rest) = line.strip_prefix("#[path") {
            if let Some(relative) = rest.split('"').nth(1) {
                let file = resolve(relative);
                includes.push(match file.strip_suffix("/mod.rs") {
                    Some(module) => format!("{module}/**"),
                    None => file,
                });
                attribute = true;
            }
            continue;
        }
        let module = line.strip_prefix("pub ").unwrap_or(line).strip_prefix("mod ").and_then(|rest| rest.strip_suffix(';'));
        if let Some(name) = module {
            if !attribute {
                includes.push(resolve(&format!("{}.rs", name.trim())));
                includes.push(format!("{}/**", resolve(name.trim())));
            }
        }
        if !line.starts_with("#[") {
            attribute = false;
        }
    }
    includes
}

/// One CMake command: its name and its arguments, split on white space.
type Command = (String, Vec<String>);

/// The commands of a CMake file, comments dropped. An argument holds no
/// space (none of the test list's does), and a parenthesis inside one (a
/// generator expression's) is counted so the command ends at its own.
fn commands(cmake: &str) -> Vec<Command> {
    let text: String = cmake.lines().map(|line| line.split('#').next().unwrap_or("")).collect::<Vec<_>>().join("
");
    let mut commands = Vec::new();
    let mut rest = text.as_str();
    while let Some(open) = rest.find('(') {
        let name = rest[..open].split_whitespace().last().unwrap_or("").to_ascii_lowercase();
        let mut depth = 0;
        let mut close = rest.len();
        for (i, c) in rest[open..].char_indices() {
            match c {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        close = open + i;
                        break;
                    }
                }
                _ => {}
            }
        }
        let arguments = rest[open + 1..close].split_whitespace().map(str::to_owned).collect();
        commands.push((name, arguments));
        rest = rest.get(close + 1..).unwrap_or("");
    }
    commands
}

/// `${name}` replaced by each variable's value, its items joined with `;`.
fn substitute(argument: &str, variables: &BTreeMap<String, Vec<String>>) -> String {
    let mut out = argument.to_owned();
    for (name, value) in variables {
        out = out.replace(&format!("${{{name}}}"), &value.join(";"));
    }
    out
}

fn declare(commands: &[Command], variables: &mut BTreeMap<String, Vec<String>>, names: &mut BTreeSet<String>) {
    let mut i = 0;
    while i < commands.len() {
        let (name, arguments) = &commands[i];
        match name.as_str() {
            "set" if !arguments.is_empty() => {
                let value = arguments[1..].iter().map(|a| substitute(a, variables)).collect();
                variables.insert(arguments[0].clone(), value);
            }
            "add_test" if arguments.len() >= 2 && arguments[0] == "NAME" => {
                let test = substitute(&arguments[1], variables);
                if !test.contains("${") {
                    names.insert(test);
                }
            }
            "foreach" if !arguments.is_empty() => {
                let mut depth = 1;
                let mut end = i + 1;
                while end < commands.len() {
                    match commands[end].0.as_str() {
                        "foreach" => depth += 1,
                        "endforeach" => {
                            depth -= 1;
                            if depth == 0 {
                                break;
                            }
                        }
                        _ => {}
                    }
                    end += 1;
                }
                let items: Vec<String> = match arguments.get(1).map(String::as_str) {
                    Some("IN") if arguments.get(2).map(String::as_str) == Some("LISTS") => {
                        arguments[3..].iter().flat_map(|list| variables.get(list).cloned().unwrap_or_default()).collect()
                    }
                    Some("IN") => arguments.get(3..).unwrap_or_default().to_vec(),
                    _ => arguments[1..].to_vec(),
                };
                for item in items {
                    variables.insert(arguments[0].clone(), vec![item]);
                    declare(&commands[i + 1..end.min(commands.len())], variables, names);
                }
                i = end;
            }
            _ => {}
        }
        i += 1;
    }
}

/// The op tests (CTest's names) a `CMakeLists.txt` declares: each
/// `add_test(NAME <name>`, once per item inside a `foreach(<var> IN ITEMS
/// <item>...)` or `foreach(<var> IN LISTS <list>)`, with the `${<var>}` of
/// the loop and of a `set(<var> <value>)` before it replaced. Every branch
/// of an `if` counts, so a name a condition leaves out is still one.
pub fn ctest_names(cmake: &str) -> Vec<String> {
    let mut names = BTreeSet::new();
    declare(&commands(cmake), &mut BTreeMap::new(), &mut names);
    names.into_iter().collect()
}

/// What the manifest is checked against: the repository's files.
#[derive(Clone, Debug, Default)]
pub struct Tree {
    /// Every file under `crates/` and `kernel/`, from the repository's root.
    pub files: BTreeSet<String>,
    /// The files of the crates the GPU profile sweeps (every one but
    /// `ignis-speech`) that hold an `#[ignore]`d test ([`holds_an_ignored_test`]).
    pub ignored: BTreeSet<String>,
    /// `kernel/tests/CMakeLists.txt`, which names the op tests.
    pub ctest_cmake: String,
    /// The text of the files in `ignored`, by path: a narrowed file's env
    /// knobs are checked against it.
    pub sources: BTreeMap<String, String>,
}

/// Whether a Rust source holds an `#[ignore]`d test: a line that starts with
/// the attribute.
pub fn holds_an_ignored_test(source: &str) -> bool {
    source.lines().any(|line| line.trim_start().starts_with("#[ignore"))
}

/// The features other than `cuda` that a source's crate-level `#![cfg(...)]`
/// asks for (a `not(...)` gate aside): the profile builds `--features cuda`
/// alone, so a test file that names one is compiled out of its binaries.
fn features_the_profile_leaves_out(source: &str) -> Vec<&str> {
    let Some(gate) = source.lines().map(str::trim_start).find(|line| line.starts_with("#![cfg(")) else { return Vec::new() };
    if gate.contains("not(") {
        return Vec::new();
    }
    gate.split("feature = \"").skip(1).filter_map(|rest| rest.split('"').next()).filter(|feature| *feature != "cuda").collect()
}

/// What is wrong with the manifest against the tree, one sentence each: a
/// file that holds an `#[ignore]`d test and is not listed (a test file, or
/// exempt), a listed file that does not exist or is listed twice, a test file
/// with no area or one not defined, a test file the profile compiles out (a
/// feature its `#![cfg]` asks for), an area no line names or with a glob that
/// matches no file, a ctest prefix that is not a plain name or that no test of
/// `kernel/tests/CMakeLists.txt` starts with.
pub fn check(manifest: &Manifest, tree: &Tree) -> Vec<String> {
    let mut problems = Vec::new();
    let listed: Vec<&str> = manifest.entries.iter().map(|entry| entry.path.as_str()).chain(manifest.exempt.iter().map(|(path, _)| path.as_str())).collect();
    for path in &tree.ignored {
        if !listed.contains(&path.as_str()) {
            problems.push(format!("{path} holds an #[ignore]d test and is not in the manifest"));
        }
    }
    let mut seen = BTreeSet::new();
    for path in &listed {
        if !tree.files.contains(*path) {
            problems.push(format!("{path} is not a file"));
        }
        if !seen.insert(*path) {
            problems.push(format!("{path} is listed twice"));
        }
    }
    for (path, reason) in &manifest.exempt {
        if reason.is_empty() {
            problems.push(format!("{path} is exempt with no reason"));
        }
    }
    let mut named = BTreeSet::new();
    let lines = manifest.entries.iter().map(|entry| (entry.path.as_str(), &entry.areas)).chain(manifest.ctest.iter().map(|(prefix, areas)| (prefix.as_str(), areas)));
    for (line, areas) in lines {
        if areas.is_empty() {
            problems.push(format!("{line} names no area"));
        }
        for area in areas {
            named.insert(area.as_str());
            if !manifest.areas.contains_key(area) {
                problems.push(format!("{line} names the area {area}, which is not defined"));
            }
        }
    }
    for (area, globs) in &manifest.areas {
        if !named.contains(area.as_str()) {
            problems.push(format!("area {area} is named by no test file or ctest line"));
        }
        for glob in globs {
            if !tree.files.iter().any(|file| glob_matches(glob, file)) {
                problems.push(format!("area {area}: {glob} matches no file"));
            }
        }
    }
    for entry in &manifest.entries {
        let source = tree.sources.get(&entry.path).map_or("", String::as_str);
        for feature in features_the_profile_leaves_out(source) {
            problems.push(format!(
                "{} is built only under the {feature} feature, which the profile does not turn on: exempt, not a test file",
                entry.path
            ));
        }
        let Some(narrow) = &entry.narrow else { continue };
        for (key, _) in &narrow.env {
            if !source.contains(&format!("\"{key}\"")) {
                problems.push(format!("{} narrows with {key}, which its source never reads", entry.path));
            }
        }
    }
    for area in manifest.areas.keys() {
        match manifest.minimal.iter().filter(|(_, represented)| represented.contains(area)).count() {
            0 => problems.push(format!("area {area} has no minimal representative")),
            1 => {}
            n => problems.push(format!("area {area} has {n} minimal representatives")),
        }
    }
    for (path, represented) in &manifest.minimal {
        let entry = manifest.entries.iter().find(|entry| entry.path == *path && entry.narrow.is_none() && matches!(entry.tier, Tier::Quick | Tier::Canary));
        let Some(entry) = entry else {
            problems.push(format!("minimal {path} is not a quick or canary file of the manifest"));
            continue;
        };
        for area in represented.iter().filter(|area| !entry.areas.contains(area)) {
            problems.push(format!("minimal {path} represents {area}, which is not one of its areas"));
        }
    }
    let mut measured = BTreeSet::new();
    for (path, _) in &manifest.measured {
        if !manifest.entries.iter().any(|entry| entry.path == *path) {
            problems.push(format!("measured {path} is not a test file of the manifest"));
        }
        if !measured.insert(path.as_str()) {
            problems.push(format!("measured {path} is listed twice"));
        }
    }
    let mut needed = BTreeSet::new();
    for (need, _, path) in &manifest.needs {
        if !manifest.entries.iter().any(|entry| entry.path == *path) {
            problems.push(format!("needs {} {path} is not a test file of the manifest", need.word()));
        }
        if !needed.insert((*need, path.as_str())) {
            problems.push(format!("needs {} {path} is listed twice", need.word()));
        }
        if !manifest.margins.contains_key(need) {
            problems.push(format!("needs {} {path}: no margin {} line", need.word(), need.word()));
        }
    }
    // A test file that writes on the KV-disk test volume says how much, and
    // one that says so writes there.
    for entry in &manifest.entries {
        let reads = tree.sources.get(&entry.path).is_some_and(|source| source.contains("\"IGNIS_KV_DISK_TEST_DIR\""));
        match (reads, needed.contains(&(Need::KvDisk, entry.path.as_str()))) {
            (true, false) => problems.push(format!("{} reads IGNIS_KV_DISK_TEST_DIR and has no needs kv-disk line", entry.path)),
            (false, true) => problems.push(format!("needs kv-disk {}: its source never reads IGNIS_KV_DISK_TEST_DIR", entry.path)),
            _ => {}
        }
    }
    if manifest.smoke.is_empty() {
        problems.push("no smoke line: an unclaimed kernel path runs no op test in the minimal tier".to_owned());
    }
    let op_tests = ctest_names(&tree.ctest_cmake);
    let prefixes = manifest.ctest.iter().map(|(prefix, _)| ("ctest", prefix)).chain(manifest.smoke.iter().map(|prefix| ("smoke", prefix)));
    for (directive, prefix) in prefixes {
        if prefix.is_empty() || !prefix.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
            problems.push(format!("{directive} {prefix} is not a plain name prefix"));
        } else if !op_tests.iter().any(|name| name.starts_with(prefix.as_str())) {
            problems.push(format!("{directive} {prefix} names no test of kernel/tests/CMakeLists.txt"));
        }
    }
    problems
}

/// A test file's binary: its name, as `cargo test --test <name>` selects it.
pub fn binary(path: &str) -> &str {
    let file = path.rsplit('/').next().unwrap_or(path);
    file.strip_suffix(".rs").unwrap_or(file)
}

/// The quick tier's choice for a diff: the files it touches (`changed`, paths
/// from the repository's root), the support files each test file includes,
/// and the binaries a gate already ran in the same tree, each a test file's
/// binary name (every crate's file of that name) or its path. A skip that
/// names no test file of the manifest is an error.
pub fn select(manifest: &Manifest, changed: &[&str], includes: &Includes, skips: &[&str]) -> Result<Plan, String> {
    check_skips(manifest, skips)?;
    let unclaimed: Vec<String> = changed.iter().filter(|path| manifest.unclaimed(path)).map(|path| (*path).to_owned()).collect();
    let mut runs = Vec::new();
    let mut left_out = Vec::new();
    let mut skipped = Vec::new();
    for entry in &manifest.entries {
        let touched = manifest.touched(entry, changed, includes);
        let why = match entry.tier {
            Tier::Full => {
                if touched.is_some() {
                    left_out.push(entry.path.clone());
                }
                continue;
            }
            Tier::Canary => Some(Why::Canary),
            Tier::Quick => touched.or_else(|| unclaimed.first().map(|path| Why::Unclaimed { path: path.clone() })),
        };
        if why.is_some() && skips.iter().any(|skip| entry.path == *skip || binary(&entry.path) == *skip) {
            skipped.push(entry.path.clone());
        } else if let Some(why) = why {
            runs.push(Run { path: entry.path.clone(), why, narrow: entry.narrow.clone() });
        }
    }
    Ok(Plan {
        profile: Profile::Quick,
        ctest: manifest.ctest(changed),
        smoke: None,
        runs,
        left_out,
        unclaimed,
        skipped,
        quick_only: Vec::new(),
        over_budget: Vec::new(),
        budget: None,
    })
}

/// Every skip names a test file of the manifest, by its binary's name or its
/// path.
fn check_skips(manifest: &Manifest, skips: &[&str]) -> Result<(), String> {
    match skips.iter().find(|skip| !manifest.entries.iter().any(|entry| entry.path == **skip || binary(&entry.path) == **skip)) {
        Some(skip) => Err(format!("the skip `{skip}` names no test file of the manifest, by its binary's name or its path")),
        None => Ok(()),
    }
}

/// The minimal tier: the canaries; the `minimal` representative of each area
/// the diff touches (an area claiming a changed path, or an area of a file
/// whose support file changed), of every area for a changed path no area
/// claims; the quick files the diff changes themselves, shortest first while
/// their measured seconds stay within the budget, the rest named as left to
/// the quick tier; the op tests of the touched kernel areas, the smoke set for
/// a kernel path no `ctest` line claims. A narrowed or full file the diff
/// touches is left out and named.
pub fn minimal(manifest: &Manifest, changed: &[&str], includes: &Includes, skips: &[&str]) -> Result<Plan, String> {
    check_skips(manifest, skips)?;
    let unclaimed: Vec<String> = changed.iter().filter(|path| manifest.unclaimed(path)).map(|path| (*path).to_owned()).collect();
    let mut areas: BTreeMap<&str, Why> = BTreeMap::new();
    if let Some(path) = unclaimed.first() {
        for area in manifest.areas.keys() {
            areas.insert(area, Why::Unclaimed { path: path.clone() });
        }
    } else {
        for (area, globs) in &manifest.areas {
            if let Some(path) = changed.iter().find(|path| globs.iter().any(|glob| glob_matches(glob, path))) {
                areas.insert(area, Why::Represents { area: area.clone(), path: (*path).to_owned() });
            }
        }
        for entry in &manifest.entries {
            let own = includes.get(&entry.path).map(Vec::as_slice).unwrap_or(&[]);
            if let Some(path) = changed.iter().find(|path| **path != entry.path && own.iter().any(|glob| glob_matches(glob, path))) {
                for area in &entry.areas {
                    areas.entry(area).or_insert_with(|| Why::Represents { area: area.clone(), path: (*path).to_owned() });
                }
            }
        }
    }
    let mut runs = Vec::new();
    let mut left_out = Vec::new();
    let mut quick_only = Vec::new();
    let mut skipped = Vec::new();
    // The changed quick files no other rule runs: (seconds, manifest order, path).
    let mut changed_files = Vec::new();
    for (order, entry) in manifest.entries.iter().enumerate() {
        let represents = || {
            manifest
                .minimal
                .iter()
                .filter(|(path, _)| *path == entry.path)
                .flat_map(|(_, represented)| represented)
                .find_map(|area| areas.get(area.as_str()).cloned())
        };
        let (why, budgeted) = match (entry.tier, &entry.narrow) {
            (Tier::Canary, _) => (Some(Why::Canary), false),
            (Tier::Full, _) | (Tier::Quick, Some(_)) => {
                if manifest.touched(entry, changed, includes).is_some() {
                    if entry.tier == Tier::Full { left_out.push(entry.path.clone()) } else { quick_only.push(entry.path.clone()) }
                }
                continue;
            }
            (Tier::Quick, None) if changed.contains(&entry.path.as_str()) => (Some(Why::Own { path: entry.path.clone() }), represents().is_none()),
            (Tier::Quick, None) => (represents(), false),
        };
        let Some(why) = why else { continue };
        if skips.iter().any(|skip| entry.path == *skip || binary(&entry.path) == *skip) {
            skipped.push(entry.path.clone());
        } else if budgeted {
            changed_files.push((manifest.seconds(&entry.path), order, entry.path.clone()));
        } else {
            runs.push((order, Run { path: entry.path.clone(), why, narrow: None }));
        }
    }
    // The changed files shortest first while their sum stays within the
    // budget; the rest run in the quick tier.
    let budget = (!changed_files.is_empty()).then(|| Budget { seconds: manifest.budget_seconds(), used: 0, unmeasured: manifest.unmeasured_seconds() });
    let mut over_budget = Vec::new();
    let mut used = 0;
    changed_files.sort();
    for (seconds, order, path) in changed_files {
        if over_budget.is_empty() && used + seconds <= manifest.budget_seconds() {
            used += seconds;
            runs.push((order, Run { why: Why::Own { path: path.clone() }, path, narrow: None }));
        } else {
            over_budget.push((path, seconds));
        }
    }
    runs.sort_by_key(|(order, _)| *order);
    let runs = runs.into_iter().map(|(_, run)| run).collect();
    let (ctest, smoke) = manifest.minimal_ctest(changed);
    Ok(Plan {
        profile: Profile::Minimal,
        ctest,
        smoke,
        runs,
        left_out,
        unclaimed,
        skipped,
        quick_only,
        over_budget,
        budget: budget.map(|budget| Budget { used, ..budget }),
    })
}

/// What the machine holds now of each need (#904), `None` where it cannot be
/// measured: the load starts unplanned there, so the profile does not refuse.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Machine {
    pub available_ram: Option<u64>,
    pub kv_disk_free: Option<u64>,
    /// The directory whose volume `kv_disk_free` is of, for the reader.
    pub kv_disk_dir: String,
}

impl Machine {
    fn has(&self, need: Need) -> Option<u64> {
        match need {
            Need::HostRam => self.available_ram,
            Need::KvDisk => self.kv_disk_free,
        }
    }
}

/// One need the run's files have.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Checked {
    pub need: Need,
    /// The most one file asks: its size and the margin.
    pub asked: u64,
    pub margin: u64,
    pub has: Option<u64>,
    /// The files the machine cannot host now, each with what it asks.
    pub short: Vec<(String, u64)>,
}

/// The run's needs against the machine, one per need its files have.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Verdict {
    pub checked: Vec<Checked>,
}

impl Verdict {
    /// Whether a file of the run asks more than the machine has now.
    pub fn short(&self) -> bool {
        self.checked.iter().any(|checked| !checked.short.is_empty())
    }
}

/// The needs of the run's test files (`files`, paths from the repository's
/// root) against what the machine has (#904): a file asks its size and the
/// need's margin, and one that asks more than the machine has is short. The
/// files run one after another, so the run asks what its largest asks.
pub fn environment(manifest: &Manifest, files: &[&str], machine: &Machine) -> Verdict {
    let mut checked = Vec::new();
    for need in Need::ALL {
        let margin = manifest.margins.get(&need).copied().unwrap_or(0);
        let asks: Vec<(String, u64)> = manifest
            .needs
            .iter()
            .filter(|(kind, _, path)| *kind == need && files.contains(&path.as_str()))
            .map(|(_, bytes, path)| (path.clone(), bytes.saturating_add(margin)))
            .collect();
        let Some(asked) = asks.iter().map(|(_, asks)| *asks).max() else { continue };
        let has = machine.has(need);
        let short = match has {
            Some(has) => asks.into_iter().filter(|(_, asks)| *asks > has).collect(),
            None => Vec::new(),
        };
        checked.push(Checked { need, asked, margin, has, short });
    }
    Verdict { checked }
}

/// The verdict as the profile prints it, `#` lines.
pub fn render_environment(verdict: &Verdict, machine: &Machine) -> String {
    let mut text = String::from("# the machine for the run's tests (#904), before the lock:\n");
    if verdict.checked.is_empty() {
        text += "# no test file of the run declares a need (mk/gpu-tests.txt, needs)\n";
    }
    for checked in &verdict.checked {
        let what = match checked.need {
            Need::HostRam => checked.need.what().to_owned(),
            Need::KvDisk => format!("{} ({})", checked.need.what(), machine.kv_disk_dir),
        };
        let has = match checked.has {
            None => "cannot be measured here: not checked".to_owned(),
            Some(has) if checked.short.is_empty() => format!("{} is: met", gib(has)),
            Some(has) => format!("{} is: short", gib(has)),
        };
        text += &format!("# {what}: the run asks up to {}, the margin of {} included; {has}\n", gib(checked.asked), gib(checked.margin));
        for (path, asks) in &checked.short {
            let has = checked.has.unwrap_or(0);
            text += &format!("# short: {path} asks {}, {} more than the {} there is: it will fail\n", gib(*asks), gib(asks - has), gib(has));
        }
    }
    text
}

/// The plan as the profile scripts read it: `#` lines that say why, for the
/// reader, then `ctest none`, `ctest all` or `ctest <regex>` (a `ctest -R`
/// filter), then one `run <package> <binary>...` per package, the packages in
/// the order their first file appears, then one `narrow <package> <binary>
/// K=V...` per narrowed file, run on its own under that env. `packages` maps
/// a crate's directory under `crates/` to its package's name.
pub fn render(plan: &Plan, packages: &BTreeMap<String, String>) -> String {
    let tier = match plan.profile {
        Profile::Quick => "quick",
        Profile::Minimal => "minimal",
    };
    let mut text = format!("# the GPU profile's {tier} tier (#892): why each test file runs\n");
    for run in &plan.runs {
        let why = match &run.why {
            Why::Canary => "a canary".to_owned(),
            Why::Represents { area, path } => format!("area {area}'s representative ({path})"),
            Why::Area { area, path } => format!("area {area} ({path})"),
            Why::Own { path } => format!("its own file ({path})"),
            Why::Unclaimed { path } => format!("unclaimed ({path})"),
        };
        let narrowed = run.narrow.as_ref().map_or(String::new(), |narrow| format!(", narrowed to {}, leaving out {}", narrow.env_line(), narrow.leaves_out));
        text += &format!("# {}: {why}{narrowed}
", run.path);
    }
    for path in &plan.unclaimed {
        let every = match plan.profile {
            Profile::Quick => "every quick file runs",
            Profile::Minimal => "every area's representative runs",
        };
        text += &format!("# unclaimed, {every}: {path}\n");
    }
    for path in &plan.skipped {
        text += &format!("# skipped: {path}
");
    }
    for path in &plan.left_out {
        text += &format!("# left out, full only: {path}\n");
    }
    for path in &plan.quick_only {
        text += &format!("# left out, narrowed in the quick tier: {path}\n");
    }
    for (path, seconds) in &plan.over_budget {
        text += &format!("# left to quick (over minimal's budget): {path}, {seconds} s\n");
    }
    if let Some(Budget { seconds, used, unmeasured }) = plan.budget {
        text += &format!("# the changed test files: {used} s of minimal's {seconds} s budget (an unmeasured file counts {unmeasured} s)\n");
    }
    text += &match &plan.ctest {
        Ctest::None => "# ctest: no kernel change\nctest none\n".to_owned(),
        Ctest::All { path } => format!("# ctest: every op test, for {path}, which no ctest line claims
ctest all
"),
        Ctest::Prefixes(prefixes) => {
            let smoke = plan.smoke.as_ref().map_or(String::new(), |path| format!(", and the smoke set for {path}, which no ctest line claims"));
            format!("# ctest: the op tests of the touched areas{smoke}\nctest ^({})\n", prefixes.join("|"))
        }
    };
    let package_of = |path: &str| {
        let krate = path.split('/').nth(1).unwrap_or("");
        packages.get(krate).cloned().unwrap_or_else(|| krate.to_owned())
    };
    let mut order: Vec<String> = Vec::new();
    let mut binaries: BTreeMap<String, Vec<&str>> = BTreeMap::new();
    for run in plan.runs.iter().filter(|run| run.narrow.is_none()) {
        let package = package_of(&run.path);
        if !binaries.contains_key(&package) {
            order.push(package.clone());
        }
        binaries.entry(package).or_default().push(binary(&run.path));
    }
    for package in &order {
        text += &format!("run {package} {}
", binaries[package].join(" "));
    }
    for run in &plan.runs {
        if let Some(narrow) = &run.narrow {
            text += &format!("narrow {} {} {}
", package_of(&run.path), binary(&run.path), narrow.env_line());
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_op_tests_are_the_add_test_names_of_the_cmake_lists_its_foreach_loops_expanded() {
        let cmake = "add_test(NAME ignis_kernel_op_tests COMMAND ignis_kernel_op_tests)
set(ignis_vendored_op_tests
  rmsnorm
  # GitHub #177: a comment between the items.
  dflash2_topk_walk
)
foreach(op IN LISTS ignis_vendored_op_tests)
  set(target ignis_${op}_test)
  add_executable(${target} test_${op}.cpp)
  add_test(NAME ${target} COMMAND ${target})
endforeach()
foreach(q IN ITEMS q4 q5)
  set(target ignis_kernel_${q}_linear_tests)
  add_test(NAME ${target} COMMAND ${target})
endforeach()
if(IGNIS_SOMETHING)
  foreach(name IN ITEMS trellis_decode
      moe_block)
    target_compile_definitions(ignis_kernel_${name}_test PRIVATE A=$<IF:$<CONFIG:Debug>,1,0>)
    add_test(NAME ignis_kernel_${name}_test COMMAND ignis_kernel_${name}_test)
  endforeach()
endif()
";
        assert_eq!(
            ctest_names(cmake),
            [
                "ignis_dflash2_topk_walk_test",
                "ignis_kernel_moe_block_test",
                "ignis_kernel_op_tests",
                "ignis_kernel_q4_linear_tests",
                "ignis_kernel_q5_linear_tests",
                "ignis_kernel_trellis_decode_test",
                "ignis_rmsnorm_test",
            ]
        );
    }

    fn manifest(text: &str) -> Manifest {
        parse(text).unwrap_or_else(|e| panic!("{e}"))
    }

    fn ran(plan: &Plan) -> Vec<&str> {
        plan.runs.iter().map(|run| run.path.as_str()).collect()
    }

    #[test]
    fn a_quick_file_runs_when_the_diff_touches_one_of_its_areas() {
        let m = manifest(
            "area fn kernel/src/flash_next/** crates/core/src/flash_next/**\n\
             area image kernel/src/image/**\n\
             quick crates/core/tests/fn_gpu.rs fn\n\
             quick crates/core/tests/image_gpu.rs image\n",
        );
        let plan = select(&m, &["kernel/src/flash_next/qsa.cu"], &Includes::new(), &[]).unwrap();
        assert_eq!(ran(&plan), ["crates/core/tests/fn_gpu.rs"]);
        assert_eq!(plan.runs[0].why, Why::Area { area: "fn".into(), path: "kernel/src/flash_next/qsa.cu".into() });
    }

    #[test]
    fn a_canary_runs_whatever_the_diff_and_once_when_its_area_is_touched_too() {
        let m = manifest(
            "area server crates/server/src/**
             canary crates/server/tests/canary_gpu.rs server
             quick crates/server/tests/http_gpu.rs server
",
        );
        let plan = select(&m, &["docs/user/index.md"], &Includes::new(), &[]).unwrap();
        assert_eq!(ran(&plan), ["crates/server/tests/canary_gpu.rs"]);
        assert_eq!(plan.runs[0].why, Why::Canary);
        let plan = select(&m, &["crates/server/src/api.rs"], &Includes::new(), &[]).unwrap();
        assert_eq!(ran(&plan), ["crates/server/tests/canary_gpu.rs", "crates/server/tests/http_gpu.rs"]);
    }

    #[test]
    fn a_quick_file_runs_when_the_diff_touches_the_file_or_a_support_file_it_includes() {
        let m = manifest(
            "area kv crates/core/src/kv.rs
             quick crates/core/tests/a_gpu.rs kv
             quick crates/core/tests/b_gpu.rs kv
",
        );
        let includes = Includes::from([("crates/core/tests/b_gpu.rs".to_owned(), vec!["crates/core/tests/support/**".to_owned()])]);
        let plan = select(&m, &["crates/core/tests/a_gpu.rs"], &includes, &[]).unwrap();
        assert_eq!(ran(&plan), ["crates/core/tests/a_gpu.rs"]);
        assert_eq!(plan.runs[0].why, Why::Own { path: "crates/core/tests/a_gpu.rs".into() });
        let plan = select(&m, &["crates/core/tests/support/bf16.rs"], &includes, &[]).unwrap();
        assert_eq!(ran(&plan), ["crates/core/tests/b_gpu.rs"]);
        assert_eq!(plan.runs[0].why, Why::Own { path: "crates/core/tests/support/bf16.rs".into() });
    }

    #[test]
    fn a_full_file_the_diff_touches_is_left_out_and_named() {
        let m = manifest(
            "area rounds crates/core/src/step.rs
             full crates/core/tests/round_identity_gpu.rs rounds
             full crates/core/tests/other_gpu.rs rounds
",
        );
        let plan = select(&m, &["crates/core/src/step.rs", "crates/core/tests/other_gpu.rs"], &Includes::new(), &[]).unwrap();
        assert!(plan.runs.is_empty());
        assert_eq!(plan.left_out, ["crates/core/tests/round_identity_gpu.rs", "crates/core/tests/other_gpu.rs"]);
        let plan = select(&m, &["crates/server/src/api.rs"], &Includes::new(), &[]).unwrap();
        assert!(plan.left_out.is_empty());
    }

    #[test]
    fn a_watched_path_no_area_claims_runs_every_quick_file_and_an_unwatched_or_cpu_one_none() {
        let m = manifest(
            "watch kernel/** crates/*/src/**
             cpu crates/server/src/user_docs.rs
             area fn kernel/src/flash_next/**
             area image kernel/src/image/**
             quick crates/core/tests/fn_gpu.rs fn
             quick crates/core/tests/image_gpu.rs image
             full crates/core/tests/round_identity_gpu.rs fn
",
        );
        let plan = select(&m, &["docs/user/index.md", "web/src/App.tsx", "crates/server/src/user_docs.rs"], &Includes::new(), &[]).unwrap();
        assert!(plan.runs.is_empty(), "{plan:?}");
        assert!(plan.unclaimed.is_empty());
        let plan = select(&m, &["web/src/App.tsx", "crates/core/src/scheduler.rs"], &Includes::new(), &[]).unwrap();
        assert_eq!(ran(&plan), ["crates/core/tests/fn_gpu.rs", "crates/core/tests/image_gpu.rs"]);
        assert_eq!(plan.runs[0].why, Why::Unclaimed { path: "crates/core/src/scheduler.rs".into() });
        assert_eq!(plan.unclaimed, ["crates/core/src/scheduler.rs"]);
        assert!(plan.left_out.is_empty(), "a full file stays full: {plan:?}");
    }

    #[test]
    fn ctest_runs_none_without_a_kernel_change_the_prefixes_of_the_touched_areas_and_all_for_a_kernel_path_none_claims() {
        let m = manifest(
            "watch kernel/** crates/*/src/**
             cpu kernel/tests/bench_*
             area fn kernel/src/flash_next/** kernel/tests/test_flash_next_*
             area moe kernel/src/moe_*
             area image kernel/src/image/**
             area core crates/core/src/**
             ctest ignis_kernel_flash_next_ fn
             ctest ignis_kernel_moe_ fn moe
             quick crates/core/tests/fn_gpu.rs fn moe core
",
        );
        let ctest = |changed: &[&str]| select(&m, changed, &Includes::new(), &[]).unwrap().ctest;
        assert_eq!(ctest(&["crates/core/src/kv.rs", "docs/user/index.md"]), Ctest::None);
        assert_eq!(ctest(&["kernel/tests/bench_fp8_decode.cu"]), Ctest::None, "a path no GPU test depends on");
        assert_eq!(ctest(&["kernel/src/moe_decode.cu"]), Ctest::Prefixes(vec!["ignis_kernel_moe_".into()]));
        assert_eq!(
            ctest(&["kernel/tests/test_flash_next_hc.cu", "kernel/src/moe_decode.cu"]),
            Ctest::Prefixes(vec!["ignis_kernel_flash_next_".into(), "ignis_kernel_moe_".into()])
        );
        assert_eq!(ctest(&["kernel/src/moe_decode.cu", "kernel/src/image/vae_conv.cu"]), Ctest::All { path: "kernel/src/image/vae_conv.cu".into() }, "an area with no ctest line");
        assert_eq!(ctest(&["kernel/CMakeLists.txt"]), Ctest::All { path: "kernel/CMakeLists.txt".into() }, "a path no area claims");
    }

    #[test]
    fn a_skip_names_a_binary_or_a_test_file_and_a_name_that_is_neither_fails() {
        let m = manifest(
            "area core crates/core/src/**
             canary crates/server/tests/canary_gpu.rs core
             quick crates/core/tests/decode_lanes_gpu.rs core
             quick crates/runtime/tests/decode_lanes_gpu.rs core
             quick crates/core/tests/other_gpu.rs core
",
        );
        let changed = ["crates/core/src/kv.rs"];
        let plan = select(&m, &changed, &Includes::new(), &["decode_lanes_gpu", "canary_gpu"]).unwrap();
        assert_eq!(ran(&plan), ["crates/core/tests/other_gpu.rs"]);
        assert_eq!(plan.skipped, ["crates/server/tests/canary_gpu.rs", "crates/core/tests/decode_lanes_gpu.rs", "crates/runtime/tests/decode_lanes_gpu.rs"]);
        let plan = select(&m, &changed, &Includes::new(), &["crates/runtime/tests/decode_lanes_gpu.rs"]).unwrap();
        assert_eq!(ran(&plan), ["crates/server/tests/canary_gpu.rs", "crates/core/tests/decode_lanes_gpu.rs", "crates/core/tests/other_gpu.rs"]);
        let error = select(&m, &changed, &Includes::new(), &["decode_lane_gpu"]).unwrap_err();
        assert!(error.contains("decode_lane_gpu"), "{error}");
    }

    #[test]
    fn the_rendered_plan_is_one_cargo_run_per_package_and_ctests_regex_under_comments_that_say_why() {
        let m = manifest(
            "watch kernel/** crates/*/src/**
             area fn kernel/src/flash_next/** crates/core/src/flash_next/**
             area server crates/server/src/**
             ctest ignis_kernel_flash_next_ fn
             ctest ignis_kernel_moe_ fn
             canary crates/server/tests/hq_canary_gpu.rs server
             quick crates/core/tests/fn_a_gpu.rs fn
             quick crates/runtime/tests/fn_leaf_gpu.rs fn
             quick crates/core/tests/fn_b_gpu.rs fn
             full crates/core/tests/fn_slow_gpu.rs fn
",
        );
        let packages = BTreeMap::from([
            ("core".to_owned(), "ignis-core".to_owned()),
            ("runtime".to_owned(), "ignis-runtime".to_owned()),
            ("server".to_owned(), "ignis-server".to_owned()),
        ]);
        let plan = select(&m, &["kernel/src/flash_next/qsa.cu"], &Includes::new(), &["fn_b_gpu"]).unwrap();
        let text = render(&plan, &packages);
        let lines: Vec<&str> = text.lines().filter(|line| !line.starts_with('#')).collect();
        assert_eq!(
            lines,
            [
                "ctest ^(ignis_kernel_flash_next_|ignis_kernel_moe_)",
                "run ignis-server hq_canary_gpu",
                "run ignis-core fn_a_gpu",
                "run ignis-runtime fn_leaf_gpu",
            ]
        );
        for said in [
            "# crates/server/tests/hq_canary_gpu.rs: a canary",
            "# crates/core/tests/fn_a_gpu.rs: area fn (kernel/src/flash_next/qsa.cu)",
            "# skipped: crates/core/tests/fn_b_gpu.rs",
            "# left out, full only: crates/core/tests/fn_slow_gpu.rs",
        ] {
            assert!(text.lines().any(|line| line == said), "no line `{said}` in:
{text}");
        }
        let none = render(&select(&m, &["docs/user/index.md"], &Includes::new(), &[]).unwrap(), &packages);
        assert!(none.lines().any(|line| line == "ctest none"), "{none}");
        let all = render(&select(&m, &["kernel/CMakeLists.txt"], &Includes::new(), &[]).unwrap(), &packages);
        assert!(all.lines().any(|line| line == "ctest all"), "{all}");
        assert!(all.lines().any(|line| line == "# unclaimed, every quick file runs: kernel/CMakeLists.txt"), "{all}");
    }

    #[test]
    fn a_narrowed_file_runs_as_a_quick_one_under_its_env_and_says_what_the_narrowing_leaves_out() {
        let m = manifest(
            "watch crates/*/src/**\n\
             area rounds crates/core/src/verify_run.rs\n\
             area image crates/core/src/image.rs\n\
             narrow crates/core/tests/round_identity_gpu.rs rounds env IGNIS_ROUND_IDENTITY_LOADS=nvfp4-dflash2,trellis-12gb IGNIS_ROUND_IDENTITY_WEIGHTS=fp8: the bf16 weights, ten loads\n\
             quick crates/core/tests/image_gpu.rs image\n",
        );
        let packages = BTreeMap::from([("core".to_owned(), "ignis-core".to_owned())]);
        let env = "IGNIS_ROUND_IDENTITY_LOADS=nvfp4-dflash2,trellis-12gb IGNIS_ROUND_IDENTITY_WEIGHTS=fp8";

        let plan = select(&m, &["crates/core/src/image.rs"], &Includes::new(), &[]).unwrap();
        assert_eq!(ran(&plan), ["crates/core/tests/image_gpu.rs"]);
        let plan = select(&m, &["crates/core/src/verify_run.rs"], &Includes::new(), &[]).unwrap();
        assert_eq!(ran(&plan), ["crates/core/tests/round_identity_gpu.rs"]);
        assert!(plan.left_out.is_empty(), "a narrowed file runs, narrowed: {plan:?}");
        let text = render(&plan, &packages);
        let lines: Vec<&str> = text.lines().filter(|line| !line.starts_with('#')).collect();
        assert_eq!(lines, ["ctest none".to_owned(), format!("narrow ignis-core round_identity_gpu {env}")]);
        let said = format!(
            "# crates/core/tests/round_identity_gpu.rs: area rounds (crates/core/src/verify_run.rs), narrowed to {env}, leaving out the bf16 weights, ten loads"
        );
        assert!(text.lines().any(|line| line == said), "no line `{said}` in:\n{text}");

        let plan = select(&m, &["crates/core/src/step.rs"], &Includes::new(), &[]).unwrap();
        assert_eq!(ran(&plan), ["crates/core/tests/round_identity_gpu.rs", "crates/core/tests/image_gpu.rs"]);
        let text = render(&plan, &packages);
        let lines: Vec<&str> = text.lines().filter(|line| !line.starts_with('#')).collect();
        assert_eq!(lines, ["ctest none".to_owned(), "run ignis-core image_gpu".to_owned(), format!("narrow ignis-core round_identity_gpu {env}")]);

        for (line, error) in [
            ("narrow crates/core/tests/x_gpu.rs rounds: everything", "names no env"),
            ("narrow crates/core/tests/x_gpu.rs rounds env IGNIS_X=1", "what the narrowing leaves out"),
            ("narrow crates/core/tests/x_gpu.rs rounds env IGNIS_X: two loads", "`IGNIS_X` is no K=V"),
            ("narrow crates/core/tests/x_gpu.rs rounds env IGNIS_X=a b: two loads", "`b` is no K=V"),
        ] {
            let e = parse(line).unwrap_err();
            assert!(e.contains(error), "`{line}`: {e}");
        }
    }

    #[test]
    fn the_check_names_an_env_knob_a_narrowed_file_never_reads() {
        let tree = Tree {
            files: ["crates/core/tests/r_gpu.rs", "crates/core/src/kv.rs"].map(str::to_owned).into(),
            ignored: ["crates/core/tests/r_gpu.rs"].map(str::to_owned).into(),
            sources: BTreeMap::from([(
                "crates/core/tests/r_gpu.rs".to_owned(),
                "fn loads() -> String { std::env::var(\"IGNIS_R_LOADS\").unwrap_or_default() }".to_owned(),
            )]),
            ..Tree::default()
        };
        let narrows = |m: &Manifest| check(m, &tree).into_iter().filter(|problem| problem.contains(" narrows ")).collect::<Vec<_>>();
        let good = manifest("area kv crates/core/src/kv.rs\nnarrow crates/core/tests/r_gpu.rs kv env IGNIS_R_LOADS=a: b\n");
        assert_eq!(narrows(&good), Vec::<String>::new());
        let bad = manifest("area kv crates/core/src/kv.rs\nnarrow crates/core/tests/r_gpu.rs kv env IGNIS_R_LOADS=a IGNIS_R_LOAD=a: b\n");
        assert_eq!(narrows(&bad), ["crates/core/tests/r_gpu.rs narrows with IGNIS_R_LOAD, which its source never reads"]);
    }

    /// A manifest of three areas, a representative each, and a smoke set.
    fn minimal_manifest() -> Manifest {
        manifest(
            "watch kernel/** crates/*/src/**\n\
             cpu kernel/tests/bench_*\n\
             area fn kernel/src/flash_next/** crates/core/src/flash_next/**\n\
             area rounds kernel/src/decode_graph* crates/core/src/verify_run.rs\n\
             area image kernel/src/image/**\n\
             ctest ignis_kernel_flash_next_ fn\n\
             ctest ignis_kernel_decode_graph_ rounds\n\
             smoke ignis_kernel_op_tests ignis_kernel_seq_\n\
             canary crates/server/tests/hq_canary_gpu.rs rounds\n\
             quick crates/core/tests/fn_rep_gpu.rs fn\n\
             quick crates/core/tests/fn_other_gpu.rs fn\n\
             quick crates/core/tests/graph_rep_gpu.rs rounds fn\n\
             quick crates/core/tests/image_rep_gpu.rs image\n\
             narrow crates/core/tests/round_identity_gpu.rs rounds env IGNIS_ROUND_IDENTITY_LOADS=a: the other loads\n\
             full crates/core/tests/fn_slow_gpu.rs fn\n\
             minimal crates/core/tests/fn_rep_gpu.rs fn\n\
             minimal crates/core/tests/graph_rep_gpu.rs rounds\n\
             minimal crates/core/tests/image_rep_gpu.rs image\n",
        )
    }

    #[test]
    fn the_minimal_tier_runs_the_canaries_each_touched_areas_representative_and_the_quick_files_the_diff_changes() {
        let m = minimal_manifest();
        let includes = Includes::from([("crates/core/tests/image_rep_gpu.rs".to_owned(), vec!["crates/core/tests/support/**".to_owned()])]);
        let plan = minimal(&m, &["docs/user/index.md"], &includes, &[]).unwrap();
        assert_eq!(ran(&plan), ["crates/server/tests/hq_canary_gpu.rs"]);

        let changed = ["kernel/src/flash_next/qsa.cu", "crates/core/tests/fn_other_gpu.rs"];
        let plan = minimal(&m, &changed, &includes, &[]).unwrap();
        assert_eq!(ran(&plan), ["crates/server/tests/hq_canary_gpu.rs", "crates/core/tests/fn_rep_gpu.rs", "crates/core/tests/fn_other_gpu.rs"]);
        assert_eq!(plan.runs[1].why, Why::Represents { area: "fn".into(), path: "kernel/src/flash_next/qsa.cu".into() });
        assert_eq!(plan.runs[2].why, Why::Own { path: "crates/core/tests/fn_other_gpu.rs".into() });
        assert_eq!(plan.left_out, ["crates/core/tests/fn_slow_gpu.rs"], "a full file stays full");

        let plan = minimal(&m, &["crates/core/src/verify_run.rs"], &includes, &[]).unwrap();
        assert_eq!(ran(&plan), ["crates/server/tests/hq_canary_gpu.rs", "crates/core/tests/graph_rep_gpu.rs"]);
        assert_eq!(plan.quick_only, ["crates/core/tests/round_identity_gpu.rs"], "a narrowed file runs in quick alone");

        let plan = minimal(&m, &["crates/core/tests/support/bf16.rs"], &includes, &[]).unwrap();
        assert_eq!(ran(&plan), ["crates/server/tests/hq_canary_gpu.rs", "crates/core/tests/image_rep_gpu.rs"], "a support file runs its includers' areas' representatives");

        let plan = minimal(&m, &["crates/core/src/scheduler.rs"], &includes, &[]).unwrap();
        assert_eq!(
            ran(&plan),
            ["crates/server/tests/hq_canary_gpu.rs", "crates/core/tests/fn_rep_gpu.rs", "crates/core/tests/graph_rep_gpu.rs", "crates/core/tests/image_rep_gpu.rs"],
            "an unclaimed path runs every area's representative, not every quick file"
        );
        assert_eq!(plan.runs[3].why, Why::Unclaimed { path: "crates/core/src/scheduler.rs".into() });
    }

    #[test]
    fn the_minimal_tiers_op_tests_are_the_touched_areas_prefixes_and_the_smoke_set_for_a_kernel_path_none_claims() {
        let m = minimal_manifest();
        let plan = |changed: &[&str]| minimal(&m, changed, &Includes::new(), &[]).unwrap();
        assert_eq!(plan(&["crates/core/src/flash_next/moe.rs"]).ctest, Ctest::None);
        assert_eq!(plan(&["kernel/tests/bench_fp8.cu"]).ctest, Ctest::None);
        assert_eq!(plan(&["kernel/src/flash_next/qsa.cu"]).ctest, Ctest::Prefixes(vec!["ignis_kernel_flash_next_".into()]));
        let smoked = plan(&["kernel/src/decode_graph.cu", "kernel/src/step.cu"]);
        assert_eq!(
            smoked.ctest,
            Ctest::Prefixes(vec!["ignis_kernel_decode_graph_".into(), "ignis_kernel_op_tests".into(), "ignis_kernel_seq_".into()])
        );
        assert_eq!(smoked.smoke.as_deref(), Some("kernel/src/step.cu"));
        assert_eq!(plan(&["kernel/src/image/vae.cu"]).smoke.as_deref(), Some("kernel/src/image/vae.cu"), "an area with no ctest line");

        let packages = BTreeMap::from([("core".to_owned(), "ignis-core".to_owned()), ("server".to_owned(), "ignis-server".to_owned())]);
        let text = render(&smoked, &packages);
        let lines: Vec<&str> = text.lines().filter(|line| !line.starts_with('#')).collect();
        assert_eq!(
            lines,
            [
                "ctest ^(ignis_kernel_decode_graph_|ignis_kernel_op_tests|ignis_kernel_seq_)",
                "run ignis-server hq_canary_gpu",
                "run ignis-core fn_rep_gpu graph_rep_gpu image_rep_gpu",
            ]
        );
        for said in [
            "# the GPU profile's minimal tier (#892): why each test file runs",
            "# crates/core/tests/fn_rep_gpu.rs: unclaimed (kernel/src/step.cu)",
            "# unclaimed, every area's representative runs: kernel/src/step.cu",
            "# ctest: the op tests of the touched areas, and the smoke set for kernel/src/step.cu, which no ctest line claims",
        ] {
            assert!(text.lines().any(|line| line == said), "no line `{said}` in:\n{text}");
        }
        let text = render(&plan(&["crates/core/src/verify_run.rs"]), &packages);
        for said in [
            "# crates/core/tests/graph_rep_gpu.rs: area rounds's representative (crates/core/src/verify_run.rs)",
            "# left out, narrowed in the quick tier: crates/core/tests/round_identity_gpu.rs",
        ] {
            assert!(text.lines().any(|line| line == said), "no line `{said}` in:\n{text}");
        }
    }

    #[test]
    fn the_minimal_tier_runs_the_changed_quick_files_shortest_first_within_its_budget_and_leaves_the_rest_to_quick() {
        let m = manifest(
            "area core crates/core/src/kv.rs\n\
             canary crates/server/tests/canary_gpu.rs core\n\
             quick crates/core/tests/rep_gpu.rs core\n\
             quick crates/core/tests/long_gpu.rs core\n\
             quick crates/core/tests/short_gpu.rs core\n\
             quick crates/core/tests/unknown_gpu.rs core\n\
             quick crates/core/tests/middle_gpu.rs core\n\
             minimal crates/core/tests/rep_gpu.rs core\n\
             minimal-budget 5m unmeasured 2m\n\
             measured crates/core/tests/rep_gpu.rs 400s\n\
             measured crates/core/tests/long_gpu.rs 200s\n\
             measured crates/core/tests/short_gpu.rs 30s\n\
             measured crates/core/tests/middle_gpu.rs 90s\n",
        );
        let changed = [
            "crates/core/tests/rep_gpu.rs",
            "crates/core/tests/long_gpu.rs",
            "crates/core/tests/short_gpu.rs",
            "crates/core/tests/unknown_gpu.rs",
            "crates/core/tests/middle_gpu.rs",
            "crates/core/src/kv.rs",
        ];
        let plan = minimal(&m, &changed, &Includes::new(), &[]).unwrap();
        // 30 + 90 + 120 (unmeasured) = 240 s of 300; 200 more would pass it.
        assert_eq!(
            ran(&plan),
            ["crates/server/tests/canary_gpu.rs", "crates/core/tests/rep_gpu.rs", "crates/core/tests/short_gpu.rs", "crates/core/tests/unknown_gpu.rs", "crates/core/tests/middle_gpu.rs"],
            "the representative runs whatever its time, outside the budget"
        );
        assert_eq!(plan.over_budget, [("crates/core/tests/long_gpu.rs".to_owned(), 200)]);
        assert_eq!(plan.budget, Some(Budget { seconds: 300, used: 240, unmeasured: 120 }));
        let text = render(&plan, &BTreeMap::from([("core".to_owned(), "ignis-core".to_owned())]));
        for said in [
            "# left to quick (over minimal's budget): crates/core/tests/long_gpu.rs, 200 s",
            "# the changed test files: 240 s of minimal's 300 s budget (an unmeasured file counts 120 s)",
        ] {
            assert!(text.lines().any(|line| line == said), "no line `{said}` in:\n{text}");
        }

        let defaults = manifest("area core crates/core/src/kv.rs\nquick crates/core/tests/a_gpu.rs core\n");
        assert_eq!((defaults.budget_seconds(), defaults.unmeasured_seconds()), (900, 120), "15 min, an unmeasured file 2 min");
        for (line, error) in [
            ("minimal-budget 15", "`15` is no duration"),
            ("minimal-budget 15m unmeasured", "unmeasured <duration>"),
            ("measured crates/core/tests/a_gpu.rs ten", "`ten` is no duration"),
        ] {
            let e = parse(line).unwrap_err();
            assert!(e.contains(error), "`{line}`: {e}");
        }
        let tree = Tree {
            files: ["crates/core/tests/a_gpu.rs", "crates/core/src/kv.rs"].map(str::to_owned).into(),
            ignored: ["crates/core/tests/a_gpu.rs"].map(str::to_owned).into(),
            ..Tree::default()
        };
        let problems = check(
            &manifest("area core crates/core/src/kv.rs\nquick crates/core/tests/a_gpu.rs core\nmeasured crates/core/tests/gone_gpu.rs 5s\nmeasured crates/core/tests/a_gpu.rs 5s\nmeasured crates/core/tests/a_gpu.rs 6s\n"),
            &tree,
        );
        for expected in ["measured crates/core/tests/gone_gpu.rs is not a test file of the manifest", "measured crates/core/tests/a_gpu.rs is listed twice"] {
            assert!(problems.iter().any(|problem| problem == expected), "no problem `{expected}` in {problems:#?}");
        }
    }

    #[test]
    fn the_check_holds_every_area_to_one_minimal_representative_of_its_own_and_the_smoke_set_to_op_tests() {
        let tree = Tree {
            files: ["crates/core/tests/a_gpu.rs", "crates/core/tests/b_gpu.rs", "crates/core/tests/c_gpu.rs", "crates/core/src/kv.rs", "kernel/src/moe_decode.cu"]
                .map(str::to_owned)
                .into(),
            ignored: ["crates/core/tests/a_gpu.rs", "crates/core/tests/b_gpu.rs", "crates/core/tests/c_gpu.rs"].map(str::to_owned).into(),
            ctest_cmake: "add_test(NAME ignis_kernel_moe_decode_test COMMAND x)".to_owned(),
            ..Tree::default()
        };
        let lines = "area kv crates/core/src/kv.rs\n\
                     area moe kernel/src/moe_*\n\
                     area seq crates/core/src/kv.rs\n\
                     ctest ignis_kernel_moe_ moe\n\
                     quick crates/core/tests/a_gpu.rs kv moe\n\
                     quick crates/core/tests/b_gpu.rs kv seq\n\
                     full crates/core/tests/c_gpu.rs seq\n";
        let good = manifest(&format!("{lines}minimal crates/core/tests/a_gpu.rs kv moe\nminimal crates/core/tests/b_gpu.rs seq\nsmoke ignis_kernel_moe_decode_test\n"));
        assert_eq!(check(&good, &tree), Vec::<String>::new());
        let problems = check(
            &manifest(&format!(
                "{lines}minimal crates/core/tests/a_gpu.rs kv seq\nminimal crates/core/tests/b_gpu.rs kv\nminimal crates/core/tests/c_gpu.rs seq\nsmoke ignis_kernel_attention_\n"
            )),
            &tree,
        );
        for expected in [
            "area kv has 2 minimal representatives",
            "area moe has no minimal representative",
            "minimal crates/core/tests/a_gpu.rs represents seq, which is not one of its areas",
            "minimal crates/core/tests/c_gpu.rs is not a quick or canary file of the manifest",
            "smoke ignis_kernel_attention_ names no test of kernel/tests/CMakeLists.txt",
        ] {
            assert!(problems.iter().any(|problem| problem == expected), "no problem `{expected}` in {problems:#?}");
        }
        assert!(check(&manifest(lines), &tree).iter().any(|problem| problem == "no smoke line: an unclaimed kernel path runs no op test in the minimal tier"));
    }

    #[test]
    fn a_test_files_includes_are_its_path_attributes_and_mod_lines_a_mod_rs_the_whole_directory() {
        let source = "#![cfg(unix)]
                      #[path = \"support/mod.rs\"]
                      mod support;
                      #[path = \"support/switch.rs\"]
                      mod switch;
    #[path = \"../../speech/tests/common/mod.rs\"]
    mod speech_common;
                      mod common;
                      mod inline { }
";
        assert_eq!(
            includes_of("crates/server/tests/x_gpu.rs", source),
            [
                "crates/server/tests/support/**",
                "crates/server/tests/support/switch.rs",
                "crates/speech/tests/common/**",
                "crates/server/tests/common.rs",
                "crates/server/tests/common/**",
            ]
        );
    }

    #[test]
    fn the_check_names_an_unlisted_gpu_test_file_a_missing_one_and_every_loose_end_of_the_manifest() {
        let tree = Tree {
            files: ["crates/core/tests/a_gpu.rs", "crates/core/tests/b_gpu.rs", "crates/core/src/kv.rs", "crates/server/src/speech/cpu.rs", "kernel/src/moe_decode.cu"]
                .map(str::to_owned)
                .into(),
            ignored: ["crates/core/tests/a_gpu.rs", "crates/core/tests/b_gpu.rs", "crates/server/src/speech/cpu.rs"].map(str::to_owned).into(),
            ctest_cmake: "add_test(NAME ignis_kernel_moe_decode_test COMMAND x)".to_owned(),
            ..Tree::default()
        };
        let good = manifest(
            "watch kernel/** crates/*/src/**
             area kv crates/core/src/kv.rs
             area moe kernel/src/moe_*
             ctest ignis_kernel_moe_ moe
             quick crates/core/tests/a_gpu.rs kv moe
             minimal crates/core/tests/a_gpu.rs kv moe
             smoke ignis_kernel_moe_
             exempt crates/core/tests/b_gpu.rs: its legs touch no GPU
             exempt crates/server/src/speech/cpu.rs: a dictation on the CPU
",
        );
        assert_eq!(check(&good, &tree), Vec::<String>::new());

        let problems = check(
            &manifest(
                "area kv crates/core/src/kv.rs
                 area stale crates/core/src/gone/**
                 area unused kernel/src/moe_*
                 ctest ignis_kernel_attention_ kv
                 ctest ignis_kernel_m(o)e_ kv
                 quick crates/core/tests/a_gpu.rs kv stale
                 quick crates/core/tests/a_gpu.rs kv
                 full crates/core/tests/gone_gpu.rs kv
                 canary crates/core/tests/c_gpu.rs nowhere
                 quick crates/core/tests/d_gpu.rs
",
            ),
            &tree,
        );
        for expected in [
            "crates/core/tests/b_gpu.rs holds an #[ignore]d test and is not in the manifest",
            "crates/server/src/speech/cpu.rs holds an #[ignore]d test and is not in the manifest",
            "crates/core/tests/gone_gpu.rs is not a file",
            "crates/core/tests/a_gpu.rs is listed twice",
            "crates/core/tests/c_gpu.rs names the area nowhere, which is not defined",
            "crates/core/tests/d_gpu.rs names no area",
            "area stale: crates/core/src/gone/** matches no file",
            "area unused is named by no test file or ctest line",
            "ctest ignis_kernel_attention_ names no test of kernel/tests/CMakeLists.txt",
            "ctest ignis_kernel_m(o)e_ is not a plain name prefix",
        ] {
            assert!(problems.iter().any(|problem| problem == expected), "no problem `{expected}` in {problems:#?}");
        }
    }

    const NEEDS: &str = "area fn crates/core/src/flash_next.rs
         quick crates/server/tests/vision_gpu.rs fn
         quick crates/server/tests/tools_gpu.rs fn
         full crates/server/tests/kv_disk_gpu.rs fn
         quick crates/core/tests/other_gpu.rs fn
         needs host-ram 36.8G crates/server/tests/vision_gpu.rs
         needs host-ram 34.4G crates/server/tests/tools_gpu.rs crates/server/tests/kv_disk_gpu.rs
         needs kv-disk 8G crates/server/tests/kv_disk_gpu.rs
         margin host-ram 4G
         margin kv-disk 10G
";

    #[test]
    fn a_needs_line_gives_each_of_its_files_the_size_and_a_margin_line_the_margin() {
        let m = manifest(NEEDS);
        assert_eq!(
            m.needs,
            [
                (Need::HostRam, 36 * GIB + 8 * GIB / 10, "crates/server/tests/vision_gpu.rs".to_owned()),
                (Need::HostRam, 34 * GIB + 4 * GIB / 10, "crates/server/tests/tools_gpu.rs".to_owned()),
                (Need::HostRam, 34 * GIB + 4 * GIB / 10, "crates/server/tests/kv_disk_gpu.rs".to_owned()),
                (Need::KvDisk, 8 * GIB, "crates/server/tests/kv_disk_gpu.rs".to_owned()),
            ]
        );
        assert_eq!(m.margins, BTreeMap::from([(Need::HostRam, 4 * GIB), (Need::KvDisk, 10 * GIB)]));
        assert_eq!(size("473M"), Ok(473 << 20));
        assert_eq!(size("35646078976"), Ok(35_646_078_976));
        assert_eq!(size("0.125G"), Ok(GIB / 8));
        for bad in [
            "needs host-ram 4G",
            "needs swap 4G crates/a_gpu.rs",
            "needs host-ram 4T crates/a_gpu.rs",
            "needs host-ram 4.1234G crates/a_gpu.rs",
            "needs host-ram 4.5 crates/a_gpu.rs",
            "margin kv-disk",
            "margin kv-disk 1G 2G",
            "margin kv-disk 1G\nmargin kv-disk 2G",
        ] {
            assert!(parse(bad).is_err(), "`{bad}` parsed");
        }
    }

    fn machine(ram_gib: Option<f64>, disk_gib: Option<f64>) -> Machine {
        let bytes = |gib: f64| (gib * GIB as f64) as u64;
        Machine { available_ram: ram_gib.map(bytes), kv_disk_free: disk_gib.map(bytes), kv_disk_dir: "the test dir".to_owned() }
    }

    #[test]
    fn a_run_is_short_where_a_file_it_runs_asks_more_than_its_size_and_margin_the_machine_has() {
        let m = manifest(NEEDS);
        let run = ["crates/server/tests/vision_gpu.rs", "crates/server/tests/tools_gpu.rs", "crates/core/tests/other_gpu.rs"];
        // Tonight's machine: 32.8 GiB available, short for both loads.
        let verdict = environment(&m, &run, &machine(Some(32.8), Some(100.0)));
        assert!(verdict.short());
        assert_eq!(verdict.checked.len(), 1, "the run writes nothing on the KV-disk volume: {verdict:?}");
        let ram = &verdict.checked[0];
        assert_eq!((ram.need, ram.asked, ram.margin), (Need::HostRam, size("40.8G").unwrap(), 4 * GIB));
        let short: Vec<&str> = ram.short.iter().map(|(path, _)| path.as_str()).collect();
        assert_eq!(short, ["crates/server/tests/vision_gpu.rs", "crates/server/tests/tools_gpu.rs"]);
        let text = render_environment(&verdict, &machine(Some(32.8), Some(100.0)));
        assert!(text.contains("# available host RAM: the run asks up to 40.8 GiB, the margin of 4.0 GiB included; 32.8 GiB is: short\n"), "{text}");
        assert!(text.contains("# short: crates/server/tests/vision_gpu.rs asks 40.8 GiB, 8.0 GiB more than the 32.8 GiB there is: it will fail\n"), "{text}");
        // 39 GiB hosts the smaller load alone.
        let verdict = environment(&m, &run, &machine(Some(39.0), None));
        assert_eq!(verdict.checked[0].short, [("crates/server/tests/vision_gpu.rs".to_owned(), size("40.8G").unwrap())]);
        assert!(environment(&m, &run, &machine(Some(40.8), None)).checked[0].short.is_empty(), "exactly what it asks is enough");
    }

    #[test]
    fn the_kv_disk_volume_is_checked_only_for_a_run_that_writes_there_and_an_unmeasured_machine_is_never_short() {
        let m = manifest(NEEDS);
        let verdict = environment(&m, &["crates/server/tests/kv_disk_gpu.rs"], &machine(Some(64.0), Some(10.9)));
        assert!(verdict.short());
        let disk = verdict.checked.iter().find(|checked| checked.need == Need::KvDisk).expect("the disk is checked");
        assert_eq!(disk.short, [("crates/server/tests/kv_disk_gpu.rs".to_owned(), 18 * GIB)]);
        assert!(render_environment(&verdict, &machine(Some(64.0), Some(10.9))).contains("# free space on the KV-disk test volume (the test dir): the run asks up to 18.0 GiB"));
        assert!(!environment(&m, &["crates/server/tests/kv_disk_gpu.rs"], &machine(Some(64.0), Some(70.0))).short());
        let unmeasured = environment(&m, &["crates/server/tests/kv_disk_gpu.rs"], &machine(None, None));
        assert!(!unmeasured.short());
        assert!(render_environment(&unmeasured, &machine(None, None)).contains("cannot be measured here: not checked"));
        let none = environment(&m, &["crates/core/tests/other_gpu.rs"], &machine(Some(1.0), Some(1.0)));
        assert!(none.checked.is_empty() && !none.short());
        assert!(render_environment(&none, &machine(Some(1.0), Some(1.0))).contains("no test file of the run declares a need"));
    }

    #[test]
    fn the_check_holds_a_needs_line_to_a_test_file_a_margin_and_the_kv_disk_variable_its_source_reads() {
        let files = ["crates/server/tests/a_gpu.rs", "crates/server/tests/b_gpu.rs", "crates/server/tests/c_gpu.rs", "crates/core/src/kv.rs"];
        let tree = Tree {
            files: files.map(str::to_owned).into(),
            ignored: files[..3].iter().map(|path| (*path).to_owned()).collect(),
            ctest_cmake: "add_test(NAME ignis_kernel_kv_test COMMAND x)".to_owned(),
            sources: BTreeMap::from([
                ("crates/server/tests/a_gpu.rs".to_owned(), "std::env::var_os(\"IGNIS_KV_DISK_TEST_DIR\")".to_owned()),
                ("crates/server/tests/b_gpu.rs".to_owned(), "let blobs = std::env::var_os(\"IGNIS_KV_DISK_TEST_DIR\");".to_owned()),
                ("crates/server/tests/c_gpu.rs".to_owned(), String::new()),
            ]),
        };
        let problems = check(
            &manifest(
                "area kv crates/core/src/kv.rs
                 ctest ignis_kernel_kv_ kv
                 smoke ignis_kernel_kv_
                 quick crates/server/tests/a_gpu.rs kv
                 quick crates/server/tests/b_gpu.rs kv
                 quick crates/server/tests/c_gpu.rs kv
                 minimal crates/server/tests/a_gpu.rs kv
                 needs kv-disk 8G crates/server/tests/a_gpu.rs crates/server/tests/c_gpu.rs crates/server/tests/a_gpu.rs
                 needs host-ram 34G crates/server/tests/gone_gpu.rs
                 margin kv-disk 10G
",
            ),
            &tree,
        );
        assert_eq!(
            problems,
            [
                "needs kv-disk crates/server/tests/a_gpu.rs is listed twice",
                "needs host-ram crates/server/tests/gone_gpu.rs is not a test file of the manifest",
                "needs host-ram crates/server/tests/gone_gpu.rs: no margin host-ram line",
                "crates/server/tests/b_gpu.rs reads IGNIS_KV_DISK_TEST_DIR and has no needs kv-disk line",
                "needs kv-disk crates/server/tests/c_gpu.rs: its source never reads IGNIS_KV_DISK_TEST_DIR",
            ]
        );
    }

    /// GitHub #901: three attn-tap files were listed `full`, and the profile,
    /// built `--features cuda` alone, compiled them out: a tier that ran nothing.
    #[test]
    fn the_check_names_a_test_file_the_profile_compiles_out_for_a_feature_it_does_not_turn_on() {
        let files = ["crates/server/tests/tap_gpu.rs", "crates/server/tests/plain_gpu.rs", "crates/server/src/api.rs"];
        let tree = Tree {
            files: files.map(str::to_owned).into(),
            ignored: files[..2].iter().map(|path| (*path).to_owned()).collect(),
            ctest_cmake: "add_test(NAME ignis_kernel_moe_decode_test COMMAND x)".to_owned(),
            sources: [
                (files[0], "//! A tap.\n\n#![cfg(all(feature = \"cuda\", feature = \"attn-tap\"))]\n\n#[test]\n#[ignore]\nfn a() {}\n"),
                (files[1], "#![cfg(feature = \"cuda\")]\n\n#[test]\n#[ignore]\nfn b() {}\n"),
            ]
            .map(|(path, source)| (path.to_owned(), source.to_owned()))
            .into(),
        };
        let lines = "area serving crates/server/src/api.rs\n\
                     quick crates/server/tests/plain_gpu.rs serving\n\
                     minimal crates/server/tests/plain_gpu.rs serving\n\
                     smoke ignis_kernel_moe_\n";
        let exempt = manifest(&format!("{lines}exempt crates/server/tests/tap_gpu.rs: built under the attn-tap feature\n"));
        assert_eq!(check(&exempt, &tree), Vec::<String>::new());
        let full = manifest(&format!("{lines}full crates/server/tests/tap_gpu.rs serving\n"));
        assert_eq!(
            check(&full, &tree),
            ["crates/server/tests/tap_gpu.rs is built only under the attn-tap feature, which the profile does not turn on: exempt, not a test file"]
        );
    }
}
