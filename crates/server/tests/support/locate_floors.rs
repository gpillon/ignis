//! The floors a served `locate` on Qwen4-35B-A3B is held to on fresh
//! questions (GitHub #1012, #1022, #1028, #1029), the study's as proportions
//! (`tools/locate-sets/found_rules.py`), and the rule each is held by: its
//! rate of the questions it is judged on, rounded up, and not judged under
//! [`LEAST`] questions.
//!
//! `qwen4_locate_gpu.rs` holds the served files to them; the CPU suite's
//! `locate_floors.rs` holds the rule itself, where CI runs it. Included via
//! `#[path]`, like `locate.rs`.

// Each binary reads a different subset (the CPU check counts no logs).
#![allow(dead_code)]

/// Right on the long present questions: the pick names a target and a
/// segment is named.
pub const RIGHT_LOGS: f64 = 0.85;
pub const RIGHT_RECORDS: f64 = 0.90;
/// Right on the short states' present questions.
pub const SHORT_LOGS: f64 = 39.0 / 43.0;
pub const SHORT_RECORDS: f64 = 44.0 / 46.0;
/// `found` kept: a segment named where the pick names a target.
pub const KEPT: f64 = 0.95;
/// Absent questions flagged: no segment named. A log's were 60% and 65%
/// until GitHub #1029 raised them with its cuts.
pub const FLAGGED_REMOVED: f64 = 0.80;
pub const FLAGGED_AUTHORED: f64 = 0.75;
pub const FLAGGED_RECORDS: f64 = 0.90;
/// The trellis file's absent records flagged, by the bars GitHub #1028's
/// second registration wrote for that file ([`TRELLIS_RECORDS`]).
pub const FLAGGED_TRELLIS_RECORDS: f64 = 0.75;
/// A floor is judged on at least this many questions.
pub const LEAST: usize = 10;

/// The logs of GitHub #1029's fresh set the GPU test reads as a regression
/// check: the first this many in the file's order, its thirteen of 3,000
/// lines and seven of 10,500, the fewest at which every log floor held by at
/// least 3 answers on the saved answers of its verdict's run.
pub const REGRESSION_LOGS: usize = 20;

/// The records of a fresh set the GPU test reads as a regression check: its
/// first rounds of arrays and its first present short states, in the file's
/// order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecordsPart {
    pub rounds: usize,
    pub shorts: usize,
}

impl RecordsPart {
    /// The whole set.
    pub const ALL: Self = Self { rounds: usize::MAX, shorts: usize::MAX };

    /// The part `IGNIS_QWEN4_LOCATE_RECORDS` names: `all`, or
    /// `<rounds>,<short states>`.
    pub fn named(text: &str) -> Option<Self> {
        if text == "all" {
            return Some(Self::ALL);
        }
        let (rounds, shorts) = text.split_once(',')?;
        Some(Self { rounds: rounds.parse().ok()?, shorts: shorts.parse().ok()? })
    }
}

/// GitHub #1033's parts, the fewest rounds and then the fewest short states
/// at which every floor held by at least 3 answers on the saved answers of
/// the whole set's run (`tools/locate-sets/records_prefix.py`). The NVFP4
/// file's short states held by 3 there and by 2 on the whole set: that
/// floor's rate sits at its bar. The trellis file's is chosen with the floor
/// on its short states' picks among the others ([`TRELLIS_RECORDS`]).
pub const REGRESSION_NVFP4_RECORDS: RecordsPart = RecordsPart { rounds: 4, shorts: 460 };
pub const REGRESSION_TRELLIS_RECORDS: RecordsPart = RecordsPart { rounds: 3, shorts: 207 };

/// The log a long question is over, which its removed twin and its
/// written-absent questions share: `l10500-00` of `l10500-00-pool~removed`.
pub fn log_of(id: &str) -> &str {
    id.match_indices('-').nth(1).map_or(id, |(at, _)| &id[..at])
}

/// The first `n` logs `ids` ask over, in their order.
pub fn first_logs<'a>(ids: impl Iterator<Item = &'a str>, n: usize) -> Vec<&'a str> {
    let mut logs = Vec::new();
    for log in ids.map(log_of) {
        if logs.len() == n {
            break;
        }
        if !logs.contains(&log) {
            logs.push(log);
        }
    }
    logs
}

/// The round of arrays a long records question is in: `r00` of
/// `r00-j01000-tickets-03` (`qwen4_fresh_set.py`'s sets with rounds).
pub fn round_of(id: &str) -> &str {
    id.split('-').next().unwrap_or(id)
}

/// The first `n` rounds `ids` ask over, in their order.
pub fn first_rounds<'a>(ids: impl Iterator<Item = &'a str>, n: usize) -> Vec<&'a str> {
    let mut rounds = Vec::new();
    for round in ids.map(round_of) {
        if !rounds.contains(&round) {
            rounds.push(round);
        }
    }
    rounds.truncate(n);
    rounds
}

/// What a file's records are held to beside [`RIGHT_RECORDS`], where their
/// route reads `found`.
#[derive(Debug, Clone, Copy)]
pub struct RecordsBars {
    /// Whether [`SHORT_RECORDS`] is read on the short states' picks alone,
    /// before `found`, and not on the segments named.
    pub short_by_pick: bool,
    /// Whether [`KEPT`] is read over the short states' right picks with the
    /// long arrays', and not over the long arrays' alone.
    pub kept_with_short: bool,
    /// Absent questions flagged.
    pub flagged: f64,
}

/// GitHub #1012's floors, as GitHub #1022 held the NVFP4 file's records to.
pub const NVFP4_RECORDS: RecordsBars =
    RecordsBars { short_by_pick: false, kept_with_short: false, flagged: FLAGGED_RECORDS };
/// GitHub #1028's second registration, for the trellis file: what `found`
/// adds to picks already served; and beside them, no part of that verdict,
/// the floor on the short states' picks GitHub #1012 held this file to, which
/// `found kept`, counting right picks alone, does not see fall.
pub const TRELLIS_RECORDS: RecordsBars =
    RecordsBars { short_by_pick: true, kept_with_short: true, flagged: FLAGGED_TRELLIS_RECORDS };

/// What one records answer is counted by.
#[derive(Debug, Clone, Copy)]
pub struct RecordsRead {
    /// Over a short state, not a long array.
    pub short: bool,
    /// Its target is not in the array.
    pub absent: bool,
    /// The pick names a target.
    pub picked: bool,
    /// A segment is named.
    pub named: bool,
}

/// The records' floors on `reads`, each its name, tally and rate, by `bars`
/// where the route reads `found`; one with none is held to its picks: right,
/// and right on the short states.
pub fn records_floors(bars: RecordsBars, finds: bool, reads: &[RecordsRead]) -> Vec<(&'static str, Tally, f64)> {
    let tally = |counted: &dyn Fn(&RecordsRead) -> bool, hit: &dyn Fn(&RecordsRead) -> bool| {
        let mut tally = Tally::default();
        reads.iter().filter(|read| counted(read)).for_each(|read| tally.add(hit(read)));
        tally
    };
    let right = |read: &RecordsRead| read.picked && read.named;
    let mut floors = vec![("right", tally(&|read| !read.short && !read.absent, &right), RIGHT_RECORDS)];
    let short = |read: &RecordsRead| read.short && !read.absent;
    floors.push(if bars.short_by_pick {
        ("short states right by the pick", tally(&short, &|read| read.picked), SHORT_RECORDS)
    } else {
        ("short states right", tally(&short, &right), SHORT_RECORDS)
    });
    if finds {
        let (name, with_short) = if bars.kept_with_short { ("found kept, long and short", true) } else { ("found kept", false) };
        floors.push((name, tally(&|read| !read.absent && read.picked && (with_short || !read.short), &|read| read.named), KEPT));
        floors.push(("absent flagged", tally(&|read| !read.short && read.absent, &|read| !read.named), bars.flagged));
    }
    floors
}

/// The refusal of a part of a records set that leaves a floor under
/// [`LEAST`] questions, which would pass with nothing judged: `long` and
/// `absent` questions over its arrays and `short` over its short states,
/// every pick counted right.
pub fn refuse_unjudged(bars: RecordsBars, finds: bool, (long, absent, short): (usize, usize, usize)) -> Result<(), String> {
    let read = |short, absent| RecordsRead { short, absent, picked: !absent, named: !absent };
    let mut reads = vec![read(false, false); long];
    reads.extend(vec![read(false, true); absent]);
    reads.extend(vec![read(true, false); short]);
    let unjudged: Vec<String> = records_floors(bars, finds, &reads)
        .into_iter()
        .filter(|(_, tally, _)| tally.n < LEAST)
        .map(|(name, tally, _)| format!("{name} ({})", tally.n))
        .collect();
    if unjudged.is_empty() {
        return Ok(());
    }
    Err(format!("a floor is judged on at least {LEAST} questions, and this part leaves fewer to: {}", unjudged.join(", ")))
}

/// One floor's tally.
#[derive(Debug, Default)]
pub struct Tally {
    pub hits: usize,
    pub n: usize,
}

impl Tally {
    pub fn add(&mut self, hit: bool) {
        self.n += 1;
        self.hits += usize::from(hit);
    }

    /// Held, or not judged under [`LEAST`] questions.
    pub fn holds(&self, rate: f64) -> bool {
        self.n < LEAST || self.hits as f64 >= rate * self.n as f64 - 1e-9
    }

    /// Questions it held by (negative: missed by).
    pub fn held_by(&self, rate: f64) -> i64 {
        self.hits as i64 - (rate * self.n as f64 - 1e-9).ceil() as i64
    }
}
