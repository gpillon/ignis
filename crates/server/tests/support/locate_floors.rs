//! The floors a served `locate` on Qwen4-35B-A3B is held to on fresh
//! questions (GitHub #1012, #1022, #1029), the study's as proportions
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
/// A floor is judged on at least this many questions.
pub const LEAST: usize = 10;

/// The logs of GitHub #1029's fresh set the GPU test reads as a regression
/// check: the first this many in the file's order, its thirteen of 3,000
/// lines and seven of 10,500, the fewest at which every log floor held by at
/// least 3 answers on the saved answers of its verdict's run.
pub const REGRESSION_LOGS: usize = 20;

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

/// One floor's tally.
#[derive(Default)]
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
