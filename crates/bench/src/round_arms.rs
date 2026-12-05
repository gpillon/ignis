//! `ignis-bench round-arms` (GitHub #778): the 27B's decode rounds served,
//! one `ignis-server` executable against another, on one card.
//!
//! A scripted A/B in the measuring style of the served findings. An **arm** is
//! an executable and the `IGNIS_` switches it runs under:
//!
//! - **B**, the baseline (`--baseline`, a release build of the commit compared
//!   against);
//! - **N1**, this tree's release build (`--branch`) at its defaults;
//! - **N0**, the same executable under `IGNIS_EXTENDED_ONE_PASS=0`: an extended
//!   round attends in its chunk loop, one decode of the window a chunk.
//!
//! A **leg** is one server start of one arm: the server alone on the card, an
//! untimed warm-up, the batch's cells, then a hard stop. The legs run
//! mirrored (B N1 N0 N0 N1 B by default), so a drift of the card over a batch
//! falls on both sides, and the two B legs at the ends are the batch's control.
//! A **batch** is one load shape: 15 drafts, 7 drafts or no speculation. The
//! switch is read only where a load has the extended round shape (past 7
//! drafts), so N0 runs only in the 15-draft batch; the others run B N1 N1 B.
//!
//! Every leg pins its load: an empty config file (the user's own config file
//! is otherwise read), the FP8 exception weights, a context of 262,144 under
//! rope `none`, hq-e8-2b KV, the host pool at 8 GiB, the Playground off, idle
//! unload off, the loop guard off (`docs/agents/testing.md`), its own ports,
//! `IGNIS_ROUND_TIMING=1`, and no other `IGNIS_` variable (every one is taken
//! out of the server's environment). Before a leg, no build may run, no other
//! server may hold the card and both executables must still hash to what they
//! hashed at the batch's start; during it, a build process seen voids it.
//!
//! The cells are greedy, thinking off, streamed:
//!
//! - **conv**, **json**, **prose**: ignis's own short prompts (the #683 A/B's):
//!   a travel conversation and an 800-word story, 1,200 tokens each, and a
//!   JSON array of 40 fictional employees, up to 4,000;
//! - their **in-flight** forms, 2, 4 and 8 requests at once (15 drafts only),
//!   each lane its own variant of the prompt;
//! - **253k**: #470's gate prompt `253440A`, 253,440 tokens of word soup and a
//!   coding ask, up to 8,192 tokens; at 15 drafts also beside `253440B` (2
//!   lanes) and two more soups of the same rule (4 lanes, up to 4,096 tokens a
//!   lane, which is what lets four reservations fit the pool), each primed
//!   alone first so that every lane of a timed rep decodes from its retained
//!   prompt.
//!
//! The prompts file (`--prompts`) keeps the 4-lane cell's landed soups, and
//! may give the short cells' texts in place of ignis's own (its `short`
//! object, [`ShortText`]): per text the one-lane request's messages, each
//! in-flight lane's, the caps and, for a text that is not greedy, a sampling.
//! A sampled lane's seed comes from the base seed, the rep and the lane, so
//! each rep is a draw of its own and every arm draws the same ones: a sampled
//! one-lane cell's texts are held alike across arms, not within one. A prompts
//! file that does not parse voids the batch.
//!
//! A one-lane rep's rate is its request's tokens after the first over the time
//! from its first streamed chunk to its last; an in-flight rep's, the tokens
//! of its lanes over the time from the send to its last chunk; a long
//! multi-lane rep's, its lanes' tokens inside the window in which every lane
//! decodes, over that window. Rounds come from the server's
//! `ignis.request.done` lines, the shares of lane-rounds by shape from
//! `/metrics` deltas, and the GPU's round periods from the round timing lines
//! the server writes to its standard error while the rep runs.
//!
//! It prints a table and flags what looks wrong (N1 slower than B beyond the
//! spread, a one-lane text that differs between arms or within one): an error
//! detector, not a gate (ADR 0082). The spread is the served findings': the
//! larger of the arms' leg ranges and the change's 95% confidence interval.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::client::{Endpoint, HttpEndpoint, Request};
use crate::sampling::Sampling;
use crate::small_card::parse_prometheus;
use crate::time::{unix_now, utc_timestamp};
use crate::trace::RequestClass;

// ── Python's `random.Random(seed).choice`, for #470's word soup ──────────

/// The Mersenne Twister MT19937 as CPython's `random` module runs it: the
/// gate's soups were drawn there, and the prompt is reproduced byte for byte.
struct Mt19937 {
    state: [u32; 624],
    index: usize,
}

impl Mt19937 {
    fn init_genrand(seed: u32) -> Self {
        let mut state = [0u32; 624];
        state[0] = seed;
        for i in 1..624 {
            state[i] = 1_812_433_253u32.wrapping_mul(state[i - 1] ^ (state[i - 1] >> 30)).wrapping_add(i as u32);
        }
        Self { state, index: 624 }
    }

    /// `random.seed(n)` for `0 <= n < 2^32`: `init_by_array([n])`.
    fn seeded(seed: u32) -> Self {
        let key = [seed];
        let mut mt = Self::init_genrand(19_650_218);
        let s = &mut mt.state;
        let (mut i, mut j) = (1usize, 0usize);
        for _ in 0..624usize.max(key.len()) {
            s[i] = (s[i] ^ (s[i - 1] ^ (s[i - 1] >> 30)).wrapping_mul(1_664_525)).wrapping_add(key[j]).wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= 624 {
                s[0] = s[623];
                i = 1;
            }
            if j >= key.len() {
                j = 0;
            }
        }
        for _ in 0..623 {
            s[i] = (s[i] ^ (s[i - 1] ^ (s[i - 1] >> 30)).wrapping_mul(1_566_083_941)).wrapping_sub(i as u32);
            i += 1;
            if i >= 624 {
                s[0] = s[623];
                i = 1;
            }
        }
        s[0] = 0x8000_0000;
        mt
    }

    fn next_u32(&mut self) -> u32 {
        if self.index >= 624 {
            for i in 0..624 {
                let y = (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % 624] & 0x7fff_ffff);
                let mut v = self.state[(i + 397) % 624] ^ (y >> 1);
                if y & 1 != 0 {
                    v ^= 0x9908_b0df;
                }
                self.state[i] = v;
            }
            self.index = 0;
        }
        let mut y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// `random.Random._randbelow(n)` for `0 < n < 2^32`: the top
    /// `n.bit_length()` bits of a draw, drawn again while they reach `n`.
    fn below(&mut self, n: u32) -> u32 {
        let bits = 32 - n.leading_zeros();
        loop {
            let r = self.next_u32() >> (32 - bits);
            if r < n {
                return r;
            }
        }
    }
}

/// #470's soup words (`.scratch/449/gates/470/cells/cells.py`, the #340 cells).
pub const SOUP_WORDS: [&str; 35] = [
    "river", "stone", "ledger", "kernel", "window", "harbor", "signal", "copper", "meadow", "lantern", "orbit",
    "cipher", "garden", "vector", "thread", "anchor", "prism", "falcon", "summit", "glacier", "market", "engine",
    "silver", "timber", "compass", "beacon", "quartz", "canyon", "marble", "violet", "harvest", "ember", "tunnel",
    "archive", "ribbon",
];

/// The coding ask every soup prompt ends with.
pub const SOUP_ASK: &str = "Write a complete Python module `inventory.py`: a dataclass `Item` (sku, name, quantity, \
unit_price), a class `Inventory` with add, remove, restock, total_value, low_stock(threshold), to_json and from_json, \
full type hints and docstrings, then a `unittest.TestCase` covering every method. Reply with the code only.";

/// One soup prompt: its seed, how many words it draws and how many ` a`
/// fillers land it on its length.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Soup {
    pub seed: u32,
    pub words: usize,
    pub filler: usize,
}

/// The long cell's length: the gate's 253,440 tokens, which leaves 8,192 to
/// generate and a page inside a 262,144-token context.
pub const LONG_TOKENS: usize = 253_440;

/// #470's `253440A` and `253440B`, as `prompts.json` recorded them.
pub const SOUP_A: Soup = Soup { seed: 263_440, words: 133_944, filler: 0 };
pub const SOUP_B: Soup = Soup { seed: 273_440, words: 134_027, filler: 4 };

/// The seeds of the 4-lane cell's other two soups: the gate's rule (10,000
/// and 20,000 past the length for A and B) carried on.
pub const SOUP_SEEDS_CD: [u32; 2] = [283_440, 293_440];

/// The soup text: `n` words drawn from [`SOUP_WORDS`], a `(seed-i).` marker
/// after every 17th, then `filler` times ` a`.
pub fn soup_text(seed: u32, words: usize, filler: usize) -> String {
    let mut rng = Mt19937::seeded(seed);
    let mut out: Vec<String> = Vec::with_capacity(words + words / 17 + 1);
    for i in 0..words {
        out.push(SOUP_WORDS[rng.below(SOUP_WORDS.len() as u32) as usize].to_string());
        if i % 17 == 16 {
            out.push(format!("({seed}-{i})."));
        }
    }
    let mut text = out.join(" ");
    text.push_str(&" a".repeat(filler));
    text
}

/// The soup prompt's messages: the soup as a system block of reference notes,
/// then the ask.
pub fn soup_messages(soup: &Soup) -> Value {
    let system = format!("Background notes {} (reference only):\n{}", soup.seed, soup_text(soup.seed, soup.words, soup.filler));
    json!([{ "role": "system", "content": system }, { "role": "user", "content": SOUP_ASK }])
}

/// The gate's landing of a soup on `target` tokens (`cells.py`'s `exact`):
/// tokens a word from a 4,000-word sample, a bisection inside a narrow window,
/// then ` a` fillers. `count` is the rendered prompt's length (thinking off).
pub fn land_soup(target: usize, seed: u32, count: &mut dyn FnMut(&Soup) -> Result<usize, String>) -> Result<Soup, String> {
    let mut at = |words: usize, filler: usize| count(&Soup { seed, words, filler });
    let base = at(0, 0)?;
    let sample = at(4000, 0)?.saturating_sub(base).max(1);
    let guess = ((target.saturating_sub(base)) as f64 * 4000.0 / sample as f64) as usize;
    let (mut lo, mut hi) = (((guess as f64) * 0.97) as usize, ((guess as f64) * 1.03) as usize + 64);
    lo = lo.max(16);
    while at(hi, 0)? <= target {
        if hi > target.saturating_mul(100) {
            return Err(format!("seed {seed}: {hi} words still under {target} tokens"));
        }
        lo = hi;
        hi = ((hi as f64) * 1.05) as usize + 64;
    }
    while at(lo, 0)? > target {
        if lo <= 16 {
            return Err(format!("seed {seed}: 16 words already pass {target} tokens"));
        }
        hi = lo;
        lo = (((lo as f64) * 0.95) as usize).max(16);
    }
    while lo < hi {
        let mid = (lo + hi + 1) / 2;
        if at(mid, 0)? <= target {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let (mut filler, mut n) = (0usize, at(lo, 0)?);
    while n < target {
        filler += 1;
        n = at(lo, filler)?;
    }
    if n != target {
        return Err(format!("seed {seed}: cannot land on {target} tokens (words {lo}, filler {filler} -> {n})"));
    }
    Ok(Soup { seed, words: lo, filler })
}

// ── the short prompts (ignis's own, the #683 A/B's) ───────────────────────

const JSON_ASK: &str = "Write a JSON array of 40 objects describing fictional employees, each with the fields id, \
name, email, department, city, start_date and skills (a list of three strings). Output only the JSON.";
const CONV_SYSTEM: &str = "You are a helpful travel assistant.";
const CONV_TURNS: [&str; 3] = [
    "I am planning a week in Portugal in spring with my partner.",
    "Lovely choice. Do you prefer cities, coast, or countryside, and what is your budget?",
    "A mix of cities and coast, mid-range budget. Suggest a day-by-day itinerary with what to see, how to get around \
     and a rough cost per day.",
];
const PROSE_ASK: &str = "Write a short story of about 800 words about a lighthouse keeper who finds a message in a \
bottle that seems to be written in her own handwriting.";

/// What a cell asks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Text {
    Conv,
    Json,
    Prose,
    /// The 253,440-token soups.
    Long,
}

impl Text {
    pub fn max_tokens(self) -> u32 {
        match self {
            Text::Conv | Text::Prose => 1200,
            Text::Json => 4000,
            Text::Long => 8192,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Text::Conv => "conv",
            Text::Json => "json",
            Text::Prose => "prose",
            Text::Long => "253k",
        }
    }
}

/// A short prompt's messages. Variant 0 is the one-lane prompt; an in-flight
/// lane `k` (from 1) asks the same with its own last sentence, so no two lanes
/// of a rep share a text.
pub fn short_messages(text: Text, variant: usize) -> Value {
    let tag = |what: &str| if variant == 0 { String::new() } else { format!(" This is {what} number {variant}.") };
    match text {
        Text::Json => json!([{ "role": "user", "content": format!("{JSON_ASK}{}", tag("list")) }]),
        Text::Prose => json!([{ "role": "user", "content": format!("{PROSE_ASK}{}", tag("story")) }]),
        Text::Conv => json!([
            { "role": "system", "content": CONV_SYSTEM },
            { "role": "user", "content": CONV_TURNS[0] },
            { "role": "assistant", "content": CONV_TURNS[1] },
            { "role": "user", "content": format!("{}{}", CONV_TURNS[2], tag("trip plan")) },
        ]),
        Text::Long => panic!("the long cell's messages are a soup's"),
    }
}

// ── arms, batches, cells ──────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Arm {
    B,
    N1,
    N0,
}

impl Arm {
    pub fn name(self) -> &'static str {
        match self {
            Arm::B => "B",
            Arm::N1 => "N1",
            Arm::N0 => "N0",
        }
    }

    /// The `IGNIS_` switches the arm's server runs under, beside
    /// `IGNIS_ROUND_TIMING=1`.
    pub fn switches(self) -> &'static [(&'static str, &'static str)] {
        match self {
            Arm::N0 => &[("IGNIS_EXTENDED_ONE_PASS", "0")],
            Arm::B | Arm::N1 => &[],
        }
    }
}

/// `B,N1,N0,N0,N1,B`: the legs in order, at least one B and one N1.
pub fn parse_legs(raw: &str) -> Result<Vec<Arm>, String> {
    let legs = raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| match s {
            "B" => Ok(Arm::B),
            "N1" => Ok(Arm::N1),
            "N0" => Ok(Arm::N0),
            other => Err(format!("--legs: `{other}` is not an arm (B, N1 or N0)")),
        })
        .collect::<Result<Vec<_>, _>>()?;
    if !legs.contains(&Arm::B) || !legs.contains(&Arm::N1) {
        return Err(format!("--legs {raw}: a batch compares N1 with B, so it needs both"));
    }
    Ok(legs)
}

/// One load shape: the speculation the legs' servers load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Batch {
    Drafts15,
    Drafts7,
    Plain,
}

impl Batch {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "drafts15" => Ok(Batch::Drafts15),
            "drafts7" => Ok(Batch::Drafts7),
            "plain" => Ok(Batch::Plain),
            other => Err(format!("--batch {other}: one of drafts15, drafts7, plain")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Batch::Drafts15 => "drafts15",
            Batch::Drafts7 => "drafts7",
            Batch::Plain => "plain",
        }
    }

    pub fn spec_flags(self) -> &'static [&'static str] {
        match self {
            Batch::Drafts15 => &["--spec-backend", "dflash2", "--spec-draft-tokens", "15"],
            Batch::Drafts7 => &["--spec-backend", "dflash2", "--spec-draft-tokens", "7"],
            Batch::Plain => &["--spec-backend", "off"],
        }
    }

    /// Mirrored legs; N0 only where the load has an extended round shape.
    pub fn default_legs(self) -> Vec<Arm> {
        match self {
            Batch::Drafts15 => vec![Arm::B, Arm::N1, Arm::N0, Arm::N0, Arm::N1, Arm::B],
            Batch::Drafts7 | Batch::Plain => vec![Arm::B, Arm::N1, Arm::N1, Arm::B],
        }
    }

    /// The cells in the order a leg runs them.
    pub fn cells(self) -> Vec<Cell> {
        let mut cells: Vec<Cell> = [Text::Conv, Text::Json, Text::Prose].into_iter().map(|t| Cell::new(t, 1)).collect();
        if self == Batch::Drafts15 {
            for lanes in [2, 4, 8] {
                cells.extend([Text::Conv, Text::Json, Text::Prose].into_iter().map(|t| Cell::new(t, lanes)));
            }
        }
        cells.push(Cell::new(Text::Long, 1));
        if self == Batch::Drafts15 {
            cells.push(Cell::new(Text::Long, 2));
            cells.push(Cell::new(Text::Long, 4));
        }
        cells
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cell {
    pub name: String,
    pub text: Text,
    pub lanes: usize,
    /// The prompts file samples its text: a rep is a draw of its own.
    pub sampled: bool,
}

impl Cell {
    pub fn new(text: Text, lanes: usize) -> Self {
        let name = if lanes == 1 { text.name().to_string() } else { format!("{}-x{lanes}", text.name()) };
        Self { name, text, lanes, sampled: false }
    }

    /// What a lane may generate. A request reserves its prompt and its
    /// `max_tokens` whole, and the pool of a 262,144-token load holds about
    /// 1,038,000 tokens on the RTX 5090: four long lanes of 253,440 fit with
    /// 4,096 each, not with 8,192, and a fourth lane that waits for a page
    /// would not decode beside the other three.
    pub fn max_tokens(&self) -> u32 {
        match self.text {
            Text::Long if self.lanes >= 4 => 4096,
            text => text.max_tokens(),
        }
    }

    /// How a rep's rate is read (the module's opening documentation).
    pub fn rate_kind(&self) -> RateKind {
        match (self.lanes, self.text) {
            (1, _) => RateKind::Lane,
            (_, Text::Long) => RateKind::Window,
            _ => RateKind::Wall,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RateKind {
    /// One request: tokens after the first over its first chunk to its last.
    Lane,
    /// Requests in flight: every lane's tokens over the send to the last chunk.
    Wall,
    /// Long lanes at once: the tokens inside the window every lane decodes in.
    Window,
}

// ── what a rep records ────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LaneRecord {
    pub variant: usize,
    pub prompt_tokens: Option<u32>,
    pub cached_tokens: Option<u32>,
    pub tokens: u32,
    pub finish: Option<String>,
    /// ms from the rep's send.
    pub first_ms: f64,
    pub last_ms: f64,
    pub tok_s: Option<f64>,
    pub text_sha256: String,
    /// Streamed chunks, and those inside the rep's all-lanes window.
    pub chunks: usize,
    pub chunks_in_window: usize,
}

/// Lane-rounds by shape across a rep, from `/metrics`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Shapes {
    pub base: f64,
    pub extended: f64,
    pub mixed: f64,
}

impl Shapes {
    pub fn from_metrics(text: &str) -> Self {
        let mut shapes = Shapes::default();
        for s in parse_prometheus(text).into_iter().filter(|s| s.name == "ignis_speculative_shape_rounds_total") {
            match s.labels.get("shape").map(String::as_str) {
                Some("base") => shapes.base = s.value,
                Some("extended") => shapes.extended = s.value,
                Some("mixed") => shapes.mixed = s.value,
                _ => {}
            }
        }
        shapes
    }

    pub fn plus(self, other: Shapes) -> Shapes {
        Shapes { base: self.base + other.base, extended: self.extended + other.extended, mixed: self.mixed + other.mixed }
    }

    pub fn minus(self, before: Shapes) -> Shapes {
        Shapes { base: self.base - before.base, extended: self.extended - before.extended, mixed: self.mixed - before.mixed }
    }

    pub fn total(self) -> f64 {
        self.base + self.extended + self.mixed
    }
}

/// One `ignis leaf: round timing <kind> n <n>: period median <p> us mean <m>,
/// span median <s>, gap median <g>` line.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimingBlock {
    pub kind: String,
    pub n: usize,
    pub period_median_us: f64,
    pub period_mean_us: f64,
    pub span_median_us: f64,
    pub gap_median_us: f64,
}

pub fn parse_round_timing(line: &str) -> Option<TimingBlock> {
    let rest = line.split_once("ignis leaf: round timing ")?.1;
    let (kind, rest) = rest.split_once(" n ")?;
    let (n, rest) = rest.split_once(": period median ")?;
    let (period, rest) = rest.split_once(" us mean ")?;
    let (mean, rest) = rest.split_once(", span median ")?;
    let (span, gap) = rest.split_once(", gap median ")?;
    Some(TimingBlock {
        kind: kind.to_string(),
        n: n.trim().parse().ok()?,
        period_median_us: period.trim().parse().ok()?,
        period_mean_us: mean.trim().parse().ok()?,
        span_median_us: span.trim().parse().ok()?,
        gap_median_us: gap.trim().parse().ok()?,
    })
}

/// The fields of an `ignis.request.done` line a rep reads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Done {
    pub tokens: u64,
    pub rounds: Option<u64>,
    pub accepted: Option<u64>,
}

pub fn parse_done(line: &str) -> Option<Done> {
    let v: Value = serde_json::from_str(line.trim()).ok()?;
    if v.get("event_name")?.as_str()? != "ignis.request.done" {
        return None;
    }
    let a = v.get("attributes")?;
    Some(Done {
        tokens: a.get("tokens")?.as_u64()?,
        rounds: a.get("spec.rounds").and_then(Value::as_u64),
        accepted: a.get("spec.accepted").and_then(Value::as_u64),
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepRecord {
    pub batch: String,
    pub leg: usize,
    pub arm: Arm,
    pub cell: String,
    pub rep: usize,
    pub rate_kind: RateKind,
    pub lanes: Vec<LaneRecord>,
    pub wall_ms: f64,
    /// The time in which every lane decodes: from the last lane's first
    /// chunk to the first lane's last.
    pub window_ms: f64,
    /// The rep's rate by its [`RateKind`].
    pub rate_tok_s: Option<f64>,
    pub done_lines: usize,
    pub rounds: Option<u64>,
    pub accepted: Option<u64>,
    /// Each lane's decode span over its rounds (its tokens after the first
    /// with no speculation), averaged over the lanes.
    pub ms_per_round: Option<f64>,
    pub shapes: Option<Shapes>,
    pub timing: Vec<TimingBlock>,
}

/// A lane's outcome as the rep keeps it; `offset_ms` is when the lane was
/// sent, from the rep's start.
fn lane_record(variant: usize, offset_ms: f64, outcome: &crate::client::Outcome) -> LaneRecord {
    let first = offset_ms + outcome.ttft_ms;
    let last = offset_ms + outcome.token_times_ms.last().copied().unwrap_or(outcome.ttft_ms);
    let span_s = (last - first) / 1000.0;
    LaneRecord {
        variant,
        prompt_tokens: outcome.prompt_tokens,
        cached_tokens: outcome.cached_prompt_tokens,
        tokens: outcome.n_tokens,
        finish: outcome.finish_reason.as_ref().map(|f| match f {
            crate::client::FinishReason::Engine(reason) => reason.clone(),
            crate::client::FinishReason::Cancelled => "cancelled".to_string(),
        }),
        first_ms: first,
        last_ms: last,
        tok_s: (outcome.n_tokens > 1 && span_s > 0.0).then(|| (outcome.n_tokens - 1) as f64 / span_s),
        text_sha256: format!("{:x}", Sha256::digest(outcome.output.as_bytes())),
        chunks: outcome.token_times_ms.len(),
        chunks_in_window: 0,
    }
}

/// The rep's rate by its kind, and each lane's chunks inside the window in
/// which every lane decodes (`lane_times` the lanes' chunk times from the
/// rep's start).
pub fn rep_rate(kind: RateKind, lanes: &mut [LaneRecord], lane_times: &[Vec<f64>], wall_ms: f64) -> Option<f64> {
    let start = lanes.iter().map(|l| l.first_ms).fold(f64::MIN, f64::max);
    let end = lanes.iter().map(|l| l.last_ms).fold(f64::MAX, f64::min);
    for (lane, times) in lanes.iter_mut().zip(lane_times) {
        lane.chunks_in_window = times.iter().filter(|&&t| t > start && t <= end).count();
    }
    match kind {
        RateKind::Lane => lanes.first().and_then(|l| l.tok_s),
        RateKind::Wall => (wall_ms > 0.0).then(|| lanes.iter().map(|l| l.tokens as f64).sum::<f64>() / (wall_ms / 1000.0)),
        RateKind::Window => {
            if end <= start {
                return None;
            }
            // A chunk may carry more than one token: each lane's chunks in the
            // window count at its own tokens a chunk.
            let tokens: f64 = lanes
                .iter()
                .map(|l| if l.chunks == 0 { 0.0 } else { l.chunks_in_window as f64 * l.tokens as f64 / l.chunks as f64 })
                .sum();
            Some(tokens / ((end - start) / 1000.0))
        }
    }
}

/// From the last lane's first chunk to the first lane's last, 0 when the
/// lanes never decode together.
pub fn window_ms(lanes: &[LaneRecord]) -> f64 {
    let start = lanes.iter().map(|l| l.first_ms).fold(f64::MIN, f64::max);
    let end = lanes.iter().map(|l| l.last_ms).fold(f64::MAX, f64::min);
    (end - start).max(0.0)
}

/// Each lane's decode span over its rounds, averaged: `rounds` the rep's
/// done lines' sum (a speculative load), else each lane's tokens after the
/// first.
pub fn ms_per_round(lanes: &[LaneRecord], rounds: Option<u64>) -> Option<f64> {
    let span: f64 = lanes.iter().map(|l| l.last_ms - l.first_ms).sum();
    let rounds = match rounds {
        Some(r) => r as f64,
        None => lanes.iter().map(|l| l.tokens.saturating_sub(1) as f64).sum(),
    };
    (rounds > 0.0).then(|| span / rounds)
}

// ── the summary and its verdict ───────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ArmStat {
    pub n: usize,
    pub mean: f64,
    pub sd: Option<f64>,
    /// Each leg's mean, in leg order.
    pub legs: Vec<f64>,
}

impl ArmStat {
    /// `values` as (leg, value).
    pub fn of(values: &[(usize, f64)]) -> Option<Self> {
        if values.is_empty() {
            return None;
        }
        let n = values.len();
        let mean = values.iter().map(|v| v.1).sum::<f64>() / n as f64;
        let sd = (n > 1).then(|| (values.iter().map(|v| (v.1 - mean).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt());
        let mut by_leg: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
        for &(leg, v) in values {
            by_leg.entry(leg).or_default().push(v);
        }
        let legs = by_leg.values().map(|v| v.iter().sum::<f64>() / v.len() as f64).collect();
        Some(Self { n, mean, sd, legs })
    }

    pub(crate) fn leg_range(&self) -> f64 {
        let max = self.legs.iter().copied().fold(f64::MIN, f64::max);
        let min = self.legs.iter().copied().fold(f64::MAX, f64::min);
        max - min
    }
}

/// `new` against `base`, as fractions of `base`'s mean.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Comparison {
    pub change: f64,
    /// 1.96 pooled standard errors; `None` with one value on a side.
    pub ci: Option<f64>,
    /// The larger of the two arms' leg ranges.
    pub range: f64,
    /// The larger of the two.
    pub spread: f64,
    /// `new` slower than `base` by more than the spread.
    pub slower: bool,
}

pub fn compare(new: &ArmStat, base: &ArmStat) -> Comparison {
    let change = new.mean / base.mean - 1.0;
    let ci = match (new.sd, base.sd) {
        (Some(a), Some(b)) => Some(1.96 * (a * a / new.n as f64 + b * b / base.n as f64).sqrt() / base.mean),
        _ => None,
    };
    let range = new.leg_range().max(base.leg_range()) / base.mean;
    let spread = ci.unwrap_or(0.0).max(range);
    Comparison { change, ci, range, spread, slower: change < -spread }
}

#[derive(Debug, Clone, Serialize)]
pub struct ArmCell {
    pub arm: Arm,
    pub rate: Option<ArmStat>,
    pub ms_per_round: Option<f64>,
    pub extended_share: Option<f64>,
    pub mixed_share: Option<f64>,
    pub tokens: f64,
    /// The one-lane texts' sha256 (a greedy one-lane cell writes one).
    pub texts: BTreeSet<String>,
    /// The median of the period medians of the blocks each kind closed.
    pub periods_us: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CellSummary {
    pub cell: String,
    pub lanes: usize,
    pub rate_kind: RateKind,
    pub arms: Vec<ArmCell>,
    pub n1_vs_b: Option<Comparison>,
    pub n1_vs_n0: Option<Comparison>,
    /// B's last leg against its first.
    pub control: Option<f64>,
    pub flags: Vec<String>,
}

fn median(mut v: Vec<f64>) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Some(v[v.len() / 2])
}

fn mean(v: &[f64]) -> Option<f64> {
    (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
}

/// The batch's table: every cell's arms, N1 against B and against N0, and the
/// flags.
pub fn summarize(records: &[RepRecord], cells: &[Cell]) -> Vec<CellSummary> {
    let mut out = Vec::new();
    for cell in cells {
        let of_cell: Vec<&RepRecord> = records.iter().filter(|r| r.cell == cell.name).collect();
        if of_cell.is_empty() {
            continue;
        }
        let mut arms = Vec::new();
        for arm in [Arm::B, Arm::N0, Arm::N1] {
            let reps: Vec<&&RepRecord> = of_cell.iter().filter(|r| r.arm == arm).collect();
            if reps.is_empty() {
                continue;
            }
            let rates: Vec<(usize, f64)> = reps.iter().filter_map(|r| r.rate_tok_s.map(|v| (r.leg, v))).collect();
            let total = reps.iter().filter_map(|r| r.shapes).fold(Shapes::default(), Shapes::plus);
            let mut periods: BTreeMap<String, Vec<f64>> = BTreeMap::new();
            for block in reps.iter().flat_map(|r| &r.timing) {
                periods.entry(block.kind.clone()).or_default().push(block.period_median_us);
            }
            arms.push(ArmCell {
                arm,
                rate: ArmStat::of(&rates),
                ms_per_round: mean(&reps.iter().filter_map(|r| r.ms_per_round).collect::<Vec<_>>()),
                extended_share: (total.total() > 0.0).then(|| total.extended / total.total()),
                mixed_share: (total.total() > 0.0).then(|| total.mixed / total.total()),
                tokens: mean(&reps.iter().flat_map(|r| r.lanes.iter().map(|l| l.tokens as f64)).collect::<Vec<_>>()).unwrap_or(0.0),
                texts: if cell.lanes == 1 {
                    reps.iter().flat_map(|r| r.lanes.iter().map(|l| l.text_sha256.clone())).collect()
                } else {
                    BTreeSet::new()
                },
                periods_us: periods.into_iter().filter_map(|(k, v)| Some((k, median(v)?))).collect(),
            });
        }
        let get = |arm: Arm| arms.iter().find(|a| a.arm == arm);
        let stat = |arm: Arm| get(arm).and_then(|a| a.rate.as_ref());
        let n1_vs_b = stat(Arm::N1).zip(stat(Arm::B)).map(|(n, b)| compare(n, b));
        let n1_vs_n0 = stat(Arm::N1).zip(stat(Arm::N0)).map(|(n, b)| compare(n, b));
        let control = stat(Arm::B).filter(|b| b.legs.len() >= 2).map(|b| b.legs[b.legs.len() - 1] / b.legs[0] - 1.0);
        let mut flags = Vec::new();
        if let Some(c) = n1_vs_b.filter(|c| c.slower) {
            flags.push(format!("N1 slower than B by {:.2}%, past the spread {:.2}%", -100.0 * c.change, 100.0 * c.spread));
        }
        if cell.lanes == 1 {
            // A sampled cell draws a text a rep: its texts are held alike
            // across arms only.
            for a in arms.iter().filter(|_| !cell.sampled) {
                if a.texts.len() > 1 {
                    flags.push(format!("{} wrote {} texts", a.arm.name(), a.texts.len()));
                }
            }
            for (x, y) in [(Arm::N1, Arm::N0), (Arm::N1, Arm::B)] {
                if let (Some(a), Some(b)) = (get(x), get(y)) {
                    if a.texts != b.texts {
                        flags.push(format!("{} and {} wrote different texts", x.name(), y.name()));
                    }
                }
            }
        }
        for r in of_cell.iter().filter(|r| r.rate_kind == RateKind::Window) {
            let shortest = r.lanes.iter().map(|l| l.last_ms - l.first_ms).fold(f64::MAX, f64::min);
            if r.window_ms < 0.5 * shortest {
                flags.push(format!("leg {} rep {}: the lanes decoded together for {:.0} of {:.0} ms", r.leg, r.rep, r.window_ms, shortest));
            }
        }
        if let Some(missing) = of_cell.iter().find(|r| r.rate_tok_s.is_none()) {
            flags.push(format!("leg {} rep {}: no rate", missing.leg, missing.rep));
        }
        out.push(CellSummary { cell: cell.name.clone(), lanes: cell.lanes, rate_kind: cell.rate_kind(), arms, n1_vs_b, n1_vs_n0, control, flags });
    }
    out
}

fn pct(v: f64) -> String {
    format!("{:+.2}%", 100.0 * v)
}

/// The table, in Markdown.
pub fn render(batch: Batch, summary: &[CellSummary]) -> String {
    let mut s = format!(
        "## round-arms, {} \n\n| cell | arm | n | tok/s mean (sd) [legs] | ms a round | extended / mixed | tokens | GPU period (us) |\n|---|---|---|---|---|---|---|---|\n",
        batch.name()
    );
    for c in summary {
        for a in &c.arms {
            let rate = a.rate.as_ref().map_or("-".to_string(), |r| {
                let legs: Vec<String> = r.legs.iter().map(|v| format!("{v:.2}")).collect();
                format!("{:.2} ({}) [{}]", r.mean, r.sd.map_or("-".into(), |sd| format!("{sd:.2}")), legs.join(" / "))
            });
            let share = |v: Option<f64>| v.map_or("-".into(), |v| format!("{:.1}%", 100.0 * v));
            let periods: Vec<String> = a.periods_us.iter().map(|(k, v)| format!("{k} {v:.0}")).collect();
            s.push_str(&format!(
                "| {} ({}) | {} | {} | {} | {} | {} / {} | {:.0} | {} |\n",
                c.cell,
                match c.rate_kind {
                    RateKind::Lane => "lane",
                    RateKind::Wall => "aggregate",
                    RateKind::Window => "window",
                },
                a.arm.name(),
                a.rate.as_ref().map_or(0, |r| r.n),
                rate,
                a.ms_per_round.map_or("-".into(), |v| format!("{v:.2}")),
                share(a.extended_share),
                share(a.mixed_share),
                a.tokens,
                periods.join(", "),
            ));
        }
    }
    s.push_str("\n| cell | N1 vs B (spread) | N1 vs N0 (spread) | control B | text | flags |\n|---|---|---|---|---|---|\n");
    for c in summary {
        let cmp = |v: Option<Comparison>| v.map_or("-".into(), |c| format!("{} ({})", pct(c.change), pct(c.spread).trim_start_matches('+')));
        let text = if c.lanes == 1 {
            let all: BTreeSet<&String> = c.arms.iter().flat_map(|a| &a.texts).collect();
            format!("{} distinct", all.len())
        } else {
            "-".into()
        };
        s.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} |\n",
            c.cell,
            cmp(c.n1_vs_b),
            cmp(c.n1_vs_n0),
            c.control.map_or("-".into(), pct),
            text,
            if c.flags.is_empty() { "-".into() } else { c.flags.join("; ") }
        ));
    }
    s
}

// ── the run ───────────────────────────────────────────────────────────────

pub struct Options {
    pub baseline: PathBuf,
    pub branch: PathBuf,
    pub artifact: PathBuf,
    pub batch: Batch,
    pub legs: Vec<Arm>,
    pub reps: usize,
    pub out: PathBuf,
    /// The prompts file: the 4-lane cell's landed soups, kept across
    /// batches, and the short cells' texts when it gives them.
    pub prompts: PathBuf,
    /// Only these cells, by name (`None`: the batch's).
    pub cells: Option<Vec<String>>,
    pub port: u16,
    pub metrics_port: u16,
    pub ready_timeout: Duration,
    /// No streamed chunk on any lane for this long kills the server: a hang
    /// in the rounds gives no diagnostic of its own.
    pub stall: Duration,
}

/// The names of the processes that make a CPU not quiet.
const BUILD_PROCESSES: [&str; 10] =
    ["cargo.exe", "rustc.exe", "nvcc.exe", "cicc.exe", "ptxas.exe", "link.exe", "cl.exe", "cmake.exe", "ninja.exe", "msbuild.exe"];

/// The image names in `tasklist /FO CSV /NH`'s output, in lowercase.
fn process_names(tasklist: &str) -> impl Iterator<Item = String> + '_ {
    tasklist.lines().filter_map(|l| l.split(',').next()).map(|name| name.trim_matches('"').to_ascii_lowercase())
}

/// The build processes in `tasklist /FO CSV /NH`'s output.
pub fn build_processes(tasklist: &str) -> Vec<String> {
    process_names(tasklist).filter(|name| BUILD_PROCESSES.contains(&name.as_str())).collect()
}

/// The processes in `tasklist /FO CSV /NH`'s output that may hold the card:
/// a server, a ninfer process, a GPU test.
pub fn gpu_processes(tasklist: &str) -> Vec<String> {
    process_names(tasklist).filter(|n| n == "ignis-server.exe" || n.starts_with("ninfer") || n.contains("_gpu-")).collect()
}

/// This process's `IGNIS_` variables, whatever their case (Windows reads
/// `ignis_x` as `IGNIS_X`).
pub(crate) fn ignis_vars() -> Vec<(std::ffi::OsString, std::ffi::OsString)> {
    std::env::vars_os().filter(|(key, _)| key.to_string_lossy().to_ascii_uppercase().starts_with("IGNIS_")).collect()
}

/// A Windows tool by name, or from System32, which a PATH handed down
/// through make and sh does not always carry.
pub(crate) fn system_tool(name: &str) -> Command {
    let in_system32 = std::env::var_os("SystemRoot").map(|root| Path::new(&root).join("System32").join(format!("{name}.exe")));
    match in_system32.filter(|p| p.exists()) {
        Some(path) => Command::new(path),
        None => Command::new(name),
    }
}

pub(crate) fn tasklist() -> String {
    system_tool("tasklist")
        .args(["/FO", "CSV", "/NH"])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default()
}

fn gpu_memory_used_mib() -> Option<u64> {
    let out = system_tool("nvidia-smi").args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"]).output().ok()?;
    String::from_utf8_lossy(&out.stdout).lines().next()?.trim().parse().ok()
}

pub(crate) fn sha256_file(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(format!("{:x}", Sha256::digest(&bytes)))
}

pub(crate) fn port_free(port: u16) -> bool {
    TcpListener::bind(("127.0.0.1", port)).is_ok()
}

struct Log(Mutex<File>);

impl Log {
    fn line(&self, msg: &str) {
        let line = format!("{} {msg}", utc_timestamp(unix_now()));
        eprintln!("{line}");
        if let Ok(mut f) = self.0.lock() {
            let _ = writeln!(f, "{line}");
        }
    }
}

/// The bytes a file gained since `offset`, and its new length.
pub(crate) fn read_from(path: &Path, offset: u64) -> (String, u64) {
    let Ok(mut f) = File::open(path) else { return (String::new(), offset) };
    let len = f.metadata().map(|m| m.len()).unwrap_or(offset);
    if len <= offset || f.seek(SeekFrom::Start(offset)).is_err() {
        return (String::new(), offset);
    }
    let mut buf = Vec::new();
    let _ = f.read_to_end(&mut buf);
    // Only whole lines: a line still being written is read next time.
    let whole = buf.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
    (String::from_utf8_lossy(&buf[..whole]).into_owned(), offset + whole as u64)
}

/// The prompts file: the landed soups (A and B as recorded, C and D once
/// landed) and, when it gives them, the short cells' texts.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Prompts {
    #[serde(default)]
    pub cd: Vec<Soup>,
    /// `None`: ignis's own short prompts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub short: Option<ShortTexts>,
}

/// The short cells' texts a prompts file gives, one for each.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShortTexts {
    pub conv: ShortText,
    pub json: ShortText,
    pub prose: ShortText,
}

/// One short text as a prompts file gives it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShortText {
    /// The one-lane request's messages.
    pub messages: Value,
    /// In-flight lane `k` (from 1) sends `lanes[k - 1]`.
    #[serde(default)]
    pub lanes: Vec<Value>,
    pub max_tokens: u32,
    /// In flight; `None`: [`ShortText::max_tokens`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub in_flight_max_tokens: Option<u32>,
    /// `None`: greedy.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampling: Option<Sampling>,
}

impl Prompts {
    /// The text the prompts file gives for `text`, if any.
    pub fn short_text(&self, text: Text) -> Option<&ShortText> {
        let short = self.short.as_ref()?;
        match text {
            Text::Conv => Some(&short.conv),
            Text::Json => Some(&short.json),
            Text::Prose => Some(&short.prose),
            Text::Long => None,
        }
    }
}

/// A prompts file's text, refused when it does not parse or a message list
/// is not a non-empty array.
pub fn parse_prompts(text: &str) -> Result<Prompts, String> {
    let prompts: Prompts = serde_json::from_str(text).map_err(|e| e.to_string())?;
    for t in [Text::Conv, Text::Json, Text::Prose] {
        let Some(short) = prompts.short_text(t) else { continue };
        for messages in std::iter::once(&short.messages).chain(&short.lanes) {
            if !messages.as_array().is_some_and(|m| !m.is_empty()) {
                return Err(format!("short.{}: a message list is not a non-empty array", t.name()));
            }
        }
    }
    Ok(prompts)
}

/// The prompts file at `path`: none there is no soup landed and ignis's own
/// short prompts; one that does not parse is an error, never read as none.
pub fn read_prompts(path: &Path) -> Result<Prompts, String> {
    match fs::read_to_string(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Prompts::default()),
        Err(e) => Err(format!("{}: {e}", path.display())),
        Ok(text) => parse_prompts(&text).map_err(|e| format!("{}: {e}", path.display())),
    }
}

/// What a rep of a cell sends: each lane's variant and messages, the cap and
/// the sampling (`None`: greedy).
#[derive(Debug, Clone, PartialEq)]
pub struct CellRequest {
    pub bodies: Vec<(usize, Value)>,
    pub max_tokens: u32,
    pub sampling: Option<Sampling>,
}

/// A cell's request: a long cell's soups, a short cell's text from the
/// prompts file when it gives one, else ignis's own.
pub fn cell_request(cell: &Cell, prompts: &Prompts, soups: &[Soup]) -> Result<CellRequest, String> {
    let request = match (cell.text, prompts.short_text(cell.text)) {
        (Text::Long, _) => CellRequest {
            bodies: soups.iter().take(cell.lanes).enumerate().map(|(i, s)| (i, soup_messages(s))).collect(),
            max_tokens: cell.max_tokens(),
            sampling: None,
        },
        (_, Some(short)) => CellRequest {
            bodies: if cell.lanes == 1 {
                vec![(0, short.messages.clone())]
            } else {
                short.lanes.iter().take(cell.lanes).enumerate().map(|(i, m)| (i + 1, m.clone())).collect()
            },
            max_tokens: if cell.lanes == 1 { short.max_tokens } else { short.in_flight_max_tokens.unwrap_or(short.max_tokens) },
            sampling: short.sampling,
        },
        (text, None) => CellRequest {
            bodies: if cell.lanes == 1 {
                vec![(0, short_messages(text, 0))]
            } else {
                (1..=cell.lanes).map(|k| (k, short_messages(text, k))).collect()
            },
            max_tokens: cell.max_tokens(),
            sampling: None,
        },
    };
    if request.bodies.len() != cell.lanes {
        return Err(format!("cell {}: {} prompts for {} lanes", cell.name, request.bodies.len(), cell.lanes));
    }
    Ok(request)
}

/// One server start and what watches it.
struct Server {
    child: Arc<Mutex<Child>>,
    log: PathBuf,
    err: PathBuf,
    base: String,
    metrics: String,
}

impl Server {
    fn exited(&self) -> Option<String> {
        self.child.lock().ok()?.try_wait().ok().flatten().map(|s| s.to_string())
    }

    fn kill(&self) {
        if let Ok(mut c) = self.child.lock() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

/// A leg's activity, read by its watchdog.
struct Watch {
    start: Instant,
    last_ms: AtomicU64,
    inflight: AtomicUsize,
    stalled: AtomicBool,
    stop: AtomicBool,
}

impl Watch {
    fn touch(&self) {
        self.last_ms.store(self.start.elapsed().as_millis() as u64, Ordering::Relaxed);
    }
}

struct Leg<'a> {
    opts: &'a Options,
    log: &'a Log,
    index: usize,
    arm: Arm,
    dir: PathBuf,
    server: Server,
    watch: Arc<Watch>,
    log_offset: u64,
    err_offset: u64,
    model: String,
}

impl Leg<'_> {
    fn endpoint(&self, timeout: Duration) -> HttpEndpoint {
        HttpEndpoint::with_timeout(self.server.base.clone(), Some(timeout)).as_recorded(true)
    }

    fn metrics(&self) -> Option<String> {
        HttpEndpoint::with_timeout(self.server.metrics.clone(), Some(Duration::from_secs(30))).get_text("/metrics").ok()
    }

    fn tokenize(&self, messages: &Value) -> Result<usize, String> {
        let ep = HttpEndpoint::with_timeout(self.server.base.clone(), Some(Duration::from_secs(300)));
        let v = ep.post_json("/v1/tokenize", &json!({ "model": self.model, "messages": messages, "enable_thinking": false }))?;
        v.get("count").and_then(Value::as_u64).map(|c| c as usize).ok_or_else(|| "POST /v1/tokenize: no count".to_string())
    }

    /// Send `bodies` at once, each a request's messages; every lane's
    /// outcome or the first error. A sampled lane's seed comes from the
    /// base seed and its request id, `rep` and the lane's variant.
    fn send(
        &self,
        bodies: &[(usize, Value)],
        max_tokens: u32,
        timeout: Duration,
        sampling: Option<Sampling>,
        rep: usize,
    ) -> Result<(Vec<LaneRecord>, Vec<Vec<f64>>, f64), String> {
        let ep = self.endpoint(timeout).with_sampling(sampling);
        let start = Instant::now();
        let results: Vec<Result<(LaneRecord, Vec<f64>), String>> = std::thread::scope(|s| {
            let handles: Vec<_> = bodies
                .iter()
                .map(|(variant, messages)| {
                    let ep = &ep;
                    let watch = &self.watch;
                    s.spawn(move || {
                        let req = Request {
                            id: format!("{rep}-{variant}"),
                            class: RequestClass::Main,
                            prompt: json!({ "messages": messages }).to_string(),
                            max_tokens,
                            stream: true,
                            include_usage: true,
                            enable_thinking: Some(false),
                            images: Vec::new(),
                        };
                        watch.inflight.fetch_add(1, Ordering::SeqCst);
                        watch.touch();
                        let offset = start.elapsed().as_secs_f64() * 1000.0;
                        let outcome = ep.complete_observed_while(
                            &req,
                            &mut |_| {
                                watch.touch();
                                true
                            },
                            &[],
                        );
                        watch.inflight.fetch_sub(1, Ordering::SeqCst);
                        let outcome = outcome?;
                        let times = outcome.token_times_ms.iter().map(|t| t + offset).collect();
                        Ok((lane_record(*variant, offset, &outcome), times))
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("a lane's thread panicked".into()))).collect()
        });
        let wall = start.elapsed().as_secs_f64() * 1000.0;
        let mut lanes = Vec::new();
        let mut times = Vec::new();
        for r in results {
            let (lane, t) = r?;
            lanes.push(lane);
            times.push(t);
        }
        Ok((lanes, times, wall))
    }

    /// The new done lines and round timing blocks since the last read,
    /// waiting up to 10 s for `expected` done lines.
    fn read_logs(&mut self, expected: usize) -> (Vec<Done>, Vec<TimingBlock>) {
        let mut text = String::new();
        let waited = Instant::now();
        let done = loop {
            let (more, offset) = read_from(&self.server.log, self.log_offset);
            self.log_offset = offset;
            text.push_str(&more);
            let done = text.lines().filter_map(parse_done).collect::<Vec<_>>();
            if done.len() >= expected || waited.elapsed() > Duration::from_secs(10) {
                break done;
            }
            std::thread::sleep(Duration::from_millis(100));
        };
        let (err, offset) = read_from(&self.server.err, self.err_offset);
        self.err_offset = offset;
        (done, err.lines().filter_map(parse_round_timing).collect())
    }

    fn rep(&mut self, cell: &Cell, rep: usize, request: &CellRequest, spec: bool) -> Result<RepRecord, String> {
        let (_, offset) = read_from(&self.server.log, self.log_offset);
        self.log_offset = offset;
        let (_, offset) = read_from(&self.server.err, self.err_offset);
        self.err_offset = offset;
        let before = self.metrics().map(|m| Shapes::from_metrics(&m));
        let timeout = if cell.text == Text::Long { Duration::from_secs(1800) } else { Duration::from_secs(600) };
        let (mut lanes, times, wall) = self.send(&request.bodies, request.max_tokens, timeout, request.sampling, rep)?;
        let (done, timing) = self.read_logs(lanes.len());
        let mut after = self.metrics().map(|m| Shapes::from_metrics(&m));
        let waited = Instant::now();
        while spec && after.zip(before).is_some_and(|(a, b)| a.total() <= b.total()) && waited.elapsed() < Duration::from_secs(3) {
            std::thread::sleep(Duration::from_millis(100));
            after = self.metrics().map(|m| Shapes::from_metrics(&m));
        }
        let rounds = spec.then(|| done.iter().filter_map(|d| d.rounds).sum::<u64>());
        let accepted = spec.then(|| done.iter().filter_map(|d| d.accepted).sum::<u64>());
        let rate = rep_rate(cell.rate_kind(), &mut lanes, &times, wall);
        let window = window_ms(&lanes);
        let record = RepRecord {
            batch: self.opts.batch.name().to_string(),
            leg: self.index,
            arm: self.arm,
            cell: cell.name.clone(),
            rep,
            rate_kind: cell.rate_kind(),
            ms_per_round: ms_per_round(&lanes, rounds),
            lanes,
            wall_ms: wall,
            window_ms: window,
            rate_tok_s: rate,
            done_lines: done.len(),
            rounds,
            accepted,
            shapes: if spec { after.zip(before).map(|(a, b)| a.minus(b)) } else { None },
            timing,
        };
        Ok(record)
    }
}

fn spawn_server(opts: &Options, exe: &Path, arm: Arm, dir: &Path, config: &Path) -> Result<Server, String> {
    let log = dir.join("server.log");
    let err = dir.join("server.log.err");
    let mut args: Vec<String> = [
        "--config",
        &config.display().to_string(),
        "--server-bind",
        &format!("127.0.0.1:{}", opts.port),
        "--server-metrics-bind",
        &format!("127.0.0.1:{}", opts.metrics_port),
        "--model-artifact",
        &opts.artifact.display().to_string(),
        "--model-kv-format",
        "hq-e8-2b",
        "--model-exception-weights",
        "fp8",
        "--model-max-context",
        "262144",
        "--model-rope-scaling",
        "none",
        "--reuse-kv-host-pool-bytes",
        "8G",
        "--server-ui",
        "false",
        "--model-idle-unload",
        "0",
        "--model-loop-guard",
        "off",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    args.extend(opts.batch.spec_flags().iter().map(|s| s.to_string()));
    let mut cmd = Command::new(exe);
    cmd.args(&args).current_dir(dir).stdin(Stdio::null());
    for (key, _) in ignis_vars() {
        cmd.env_remove(&key);
    }
    let mut env = vec![("IGNIS_ROUND_TIMING", "1")];
    env.extend(arm.switches().iter().copied());
    for (k, v) in &env {
        cmd.env(k, v);
    }
    let envs: Vec<String> = env.iter().map(|(k, v)| format!("{k}={v}")).collect();
    fs::write(dir.join("command.txt"), format!("{} {}\nenv: {}\n", exe.display(), args.join(" "), envs.join(" ")))
        .map_err(|e| e.to_string())?;
    cmd.stdout(File::create(&log).map_err(|e| e.to_string())?);
    cmd.stderr(File::create(&err).map_err(|e| e.to_string())?);
    let child = cmd.spawn().map_err(|e| format!("start {}: {e}", exe.display()))?;
    Ok(Server {
        child: Arc::new(Mutex::new(child)),
        log,
        err,
        base: format!("http://127.0.0.1:{}", opts.port),
        metrics: format!("http://127.0.0.1:{}", opts.metrics_port),
    })
}

/// Waits for no build process, up to `limit`, logging what runs.
fn wait_quiet(log: &Log, limit: Duration) -> Result<(), String> {
    let started = Instant::now();
    loop {
        let builds = build_processes(&tasklist());
        if builds.is_empty() {
            return Ok(());
        }
        if started.elapsed() > limit {
            return Err(format!("a build still runs after {} s ({}): nothing timed", limit.as_secs(), builds.join(", ")));
        }
        log.line(&format!("waiting for a quiet CPU: {}", builds.join(", ")));
        std::thread::sleep(Duration::from_secs(30));
    }
}

/// Every leg of the batch, then its summary. An `Err` voids the batch: a
/// server that did not start, a request that failed or stalled, a check
/// before a leg that did not hold.
pub fn run(opts: &Options) -> Result<(Vec<RepRecord>, Vec<CellSummary>), String> {
    // Every path absolute: a server starts in its leg's directory.
    let absolute = |p: &Path| std::path::absolute(p).map_err(|e| format!("{}: {e}", p.display()));
    let opts = &Options {
        baseline: absolute(&opts.baseline)?,
        branch: absolute(&opts.branch)?,
        artifact: absolute(&opts.artifact)?,
        out: absolute(&opts.out)?,
        prompts: absolute(&opts.prompts)?,
        legs: opts.legs.clone(),
        cells: opts.cells.clone(),
        ..*opts
    };
    fs::create_dir_all(&opts.out).map_err(|e| format!("{}: {e}", opts.out.display()))?;
    let log = Log(Mutex::new(
        OpenOptions::new().create(true).append(true).open(opts.out.join("batch.log")).map_err(|e| e.to_string())?,
    ));
    let config = opts.out.join("empty.yaml");
    fs::write(&config, "").map_err(|e| e.to_string())?;
    let exe = |arm: Arm| if arm == Arm::B { &opts.baseline } else { &opts.branch };
    let hashes = [(Arm::B, sha256_file(&opts.baseline)?), (Arm::N1, sha256_file(&opts.branch)?)];
    fs::write(
        opts.out.join("exes.sha256"),
        format!("{}  {}\n{}  {}\n", hashes[0].1, opts.baseline.display(), hashes[1].1, opts.branch.display()),
    )
    .map_err(|e| e.to_string())?;
    let parent_env: Vec<String> =
        ignis_vars().into_iter().map(|(k, v)| format!("{}={}", k.to_string_lossy(), v.to_string_lossy())).collect();
    fs::write(opts.out.join("env-ignis.txt"), parent_env.join("\n")).map_err(|e| e.to_string())?;
    log.line(&format!(
        "batch {} legs {} reps {}; B {} N {}; this process's IGNIS_ variables (none reach a server): {}",
        opts.batch.name(),
        opts.legs.iter().map(|a| a.name()).collect::<Vec<_>>().join(" "),
        opts.reps,
        &hashes[0].1[..12],
        &hashes[1].1[..12],
        if parent_env.is_empty() { "none".to_string() } else { parent_env.iter().map(|e| e.split('=').next().unwrap_or("")).collect::<Vec<_>>().join(", ") }
    ));
    let mut prompts = read_prompts(&opts.prompts)?;
    let cells: Vec<Cell> = opts
        .batch
        .cells()
        .into_iter()
        .filter(|c| opts.cells.as_ref().map_or(true, |names| names.contains(&c.name)))
        .map(|c| Cell { sampled: prompts.short_text(c.text).is_some_and(|t| t.sampling.is_some()), ..c })
        .collect();
    let mut records = Vec::new();
    let client = opts.out.join("client.jsonl");
    for (index, &arm) in opts.legs.iter().enumerate() {
        let dir = opts.out.join(format!("{:02}-{}", index + 1, arm.name()));
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let reps = run_leg(opts, &log, index + 1, arm, exe(arm), &hashes, &dir, &config, &cells, &mut prompts)?;
        let mut f = OpenOptions::new().create(true).append(true).open(&client).map_err(|e| e.to_string())?;
        for r in &reps {
            let _ = writeln!(f, "{}", serde_json::to_string(r).unwrap_or_default());
        }
        records.extend(reps);
    }
    let summary = summarize(&records, &cells);
    fs::write(opts.out.join("summary.json"), serde_json::to_string_pretty(&summary).unwrap_or_default()).map_err(|e| e.to_string())?;
    fs::write(opts.out.join("summary.md"), render(opts.batch, &summary)).map_err(|e| e.to_string())?;
    Ok((records, summary))
}

#[allow(clippy::too_many_arguments)]
fn run_leg(
    opts: &Options,
    log: &Log,
    index: usize,
    arm: Arm,
    exe: &Path,
    hashes: &[(Arm, String); 2],
    dir: &Path,
    config: &Path,
    cells: &[Cell],
    prompts: &mut Prompts,
) -> Result<Vec<RepRecord>, String> {
    // The checks before the start.
    let want = if arm == Arm::B { &hashes[0].1 } else { &hashes[1].1 };
    if &sha256_file(exe)? != want {
        return Err(format!("leg {index}: {} changed since the batch started", exe.display()));
    }
    wait_quiet(log, Duration::from_secs(1800))?;
    let others = gpu_processes(&tasklist());
    if !others.is_empty() {
        return Err(format!("leg {index}: another GPU process runs ({}): nothing started", others.join(", ")));
    }
    let waited = Instant::now();
    while gpu_memory_used_mib().is_some_and(|m| m > 8192) || !port_free(opts.port) || !port_free(opts.metrics_port) {
        if waited.elapsed() > Duration::from_secs(60) {
            return Err(format!(
                "leg {index}: the card holds {:?} MiB or a port ({} / {}) is taken: nothing started",
                gpu_memory_used_mib(),
                opts.port,
                opts.metrics_port
            ));
        }
        std::thread::sleep(Duration::from_secs(2));
    }
    let smi = system_tool("nvidia-smi")
        .args([
            "--query-gpu=timestamp,power.draw,clocks.sm,clocks.mem,memory.used,temperature.gpu,utilization.gpu",
            "--format=csv",
            "-lms",
            "1000",
        ])
        .stdout(File::create(dir.join("gpu.csv")).map_err(|e| e.to_string())?)
        .stderr(Stdio::null())
        .spawn()
        .ok();
    let server = spawn_server(opts, exe, arm, dir, config)?;
    let watch = Arc::new(Watch {
        start: Instant::now(),
        last_ms: AtomicU64::new(0),
        inflight: AtomicUsize::new(0),
        stalled: AtomicBool::new(false),
        stop: AtomicBool::new(false),
    });
    let noisy = Arc::new(Mutex::new(Vec::<String>::new()));
    let watchdog = {
        let (watch, child, noisy, stall) = (watch.clone(), server.child.clone(), noisy.clone(), opts.stall);
        let builds_file = dir.join("builds.txt");
        std::thread::spawn(move || {
            let mut last_scan = Instant::now() - Duration::from_secs(60);
            while !watch.stop.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(500));
                let idle = (watch.start.elapsed().as_millis() as u64).saturating_sub(watch.last_ms.load(Ordering::Relaxed));
                if watch.inflight.load(Ordering::SeqCst) > 0 && idle > stall.as_millis() as u64 {
                    watch.stalled.store(true, Ordering::SeqCst);
                    if let Ok(mut c) = child.lock() {
                        let _ = c.kill();
                    }
                    return;
                }
                if last_scan.elapsed() >= Duration::from_secs(15) {
                    last_scan = Instant::now();
                    let builds = build_processes(&tasklist());
                    if !builds.is_empty() {
                        let line = format!("{} {}", utc_timestamp(unix_now()), builds.join(", "));
                        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&builds_file) {
                            let _ = writeln!(f, "{line}");
                        }
                        if let Ok(mut n) = noisy.lock() {
                            n.push(line);
                        }
                    }
                }
            }
        })
    };
    log.line(&format!("leg {index} {}: start ({})", arm.name(), exe.display()));
    let mut leg = Leg { opts, log, index, arm, dir: dir.to_path_buf(), server, watch: watch.clone(), log_offset: 0, err_offset: 0, model: String::new() };
    let result = drive_leg(&mut leg, cells, prompts);
    watch.stop.store(true, Ordering::SeqCst);
    leg.server.kill();
    let _ = watchdog.join();
    if let Some(mut smi) = smi {
        let _ = smi.kill();
        let _ = smi.wait();
    }
    let waited = Instant::now();
    while (!port_free(opts.port) || !port_free(opts.metrics_port)) && waited.elapsed() < Duration::from_secs(30) {
        std::thread::sleep(Duration::from_millis(500));
    }
    if watch.stalled.load(Ordering::SeqCst) {
        return Err(format!(
            "leg {index} {}: no chunk for {} s with a request in flight: the server was killed (a hang; its logs are in {})",
            arm.name(),
            opts.stall.as_secs(),
            leg.dir.display()
        ));
    }
    let records = result?;
    let noisy = noisy.lock().map(|n| n.clone()).unwrap_or_default();
    if !noisy.is_empty() {
        return Err(format!("leg {index} {}: a build ran during the leg ({}): the batch is void", arm.name(), noisy.join("; ")));
    }
    log.line(&format!("leg {index} {}: done, {} reps", arm.name(), records.len()));
    Ok(records)
}

fn drive_leg(leg: &mut Leg<'_>, cells: &[Cell], prompts: &mut Prompts) -> Result<Vec<RepRecord>, String> {
    // Ready: `/v1/models` answers, or the server exits, or the deadline.
    let probe = HttpEndpoint::with_timeout(leg.server.base.clone(), Some(Duration::from_secs(5)));
    let started = Instant::now();
    loop {
        if let Some(status) = leg.server.exited() {
            return Err(format!("leg {}: the server exited before it was ready ({status}; {})", leg.index, leg.server.err.display()));
        }
        if let Ok(models) = probe.list_models() {
            leg.model = models.first().cloned().unwrap_or_default();
            break;
        }
        if started.elapsed() > leg.opts.ready_timeout {
            return Err(format!("leg {}: not ready after {} s", leg.index, leg.opts.ready_timeout.as_secs()));
        }
        std::thread::sleep(Duration::from_millis(500));
    }
    let pages = leg.metrics().and_then(|m| {
        parse_prometheus(&m).into_iter().find(|s| s.name == "ignis_kv_pool_pages" && s.labels.is_empty()).map(|s| s.value as u64)
    });
    leg.log.line(&format!(
        "leg {} {}: ready in {:.1} s, model {}, {} KV pages",
        leg.index,
        leg.arm.name(),
        started.elapsed().as_secs_f64(),
        leg.model,
        pages.map_or("?".to_string(), |p| p.to_string())
    ));
    // The untimed warm-up: one lane, then two.
    let warm = |i: usize| {
        json!([{ "role": "user", "content": format!("{} This is warm-up list {i}.", JSON_ASK.replace("40 objects", "6 objects")) }])
    };
    leg.send(&[(0, warm(0))], 400, Duration::from_secs(600), None, 0)?;
    leg.send(&[(1, warm(1)), (2, warm(2))], 400, Duration::from_secs(600), None, 0)?;
    let spec = leg.opts.batch != Batch::Plain;
    let mut soups = vec![SOUP_A, SOUP_B];
    if cells.iter().any(|c| c.text == Text::Long) {
        for soup in [SOUP_A, SOUP_B] {
            let n = leg.tokenize(&soup_messages(&soup))?;
            if n != LONG_TOKENS {
                return Err(format!("soup {}: {n} tokens, not {LONG_TOKENS}: the prompt is not #470's", soup.seed));
            }
        }
    }
    if cells.iter().any(|c| c.text == Text::Long && c.lanes > 2) {
        if prompts.cd.len() < 2 {
            prompts.cd.clear();
            for seed in SOUP_SEEDS_CD {
                let soup = land_soup(LONG_TOKENS, seed, &mut |s| leg.tokenize(&soup_messages(s)))?;
                leg.log.line(&format!("landed soup {seed}: {} words, filler {}", soup.words, soup.filler));
                prompts.cd.push(soup);
            }
            fs::write(&leg.opts.prompts, serde_json::to_string_pretty(prompts).unwrap_or_default()).map_err(|e| e.to_string())?;
        }
        soups.extend(prompts.cd.iter().copied());
    }
    let mut records = Vec::new();
    for cell in cells {
        let request = cell_request(cell, prompts, &soups)?;
        for rep in 1..=leg.opts.reps {
            // A long rep of several lanes: each prompt alone first, so that
            // every lane of the timed rep decodes from its retained prompt.
            if cell.text == Text::Long && cell.lanes > 1 {
                for body in &request.bodies {
                    leg.send(std::slice::from_ref(body), 1, Duration::from_secs(1800), None, rep)?;
                }
            }
            let record = leg.rep(cell, rep, &request, spec)?;
            if cell.text == Text::Long {
                if let Some(l) = record.lanes.iter().find(|l| l.prompt_tokens != Some(LONG_TOKENS as u32)) {
                    return Err(format!("cell {} rep {rep}: a lane's prompt was {:?} tokens", cell.name, l.prompt_tokens));
                }
                if cell.lanes > 1 {
                    if let Some(l) = record.lanes.iter().find(|l| l.cached_tokens.unwrap_or(0) + 1024 < LONG_TOKENS as u32) {
                        return Err(format!(
                            "cell {} rep {rep}: lane {} reused {:?} tokens: it prefilled while the others decoded",
                            cell.name, l.variant, l.cached_tokens
                        ));
                    }
                }
            }
            leg.log.line(&format!(
                "leg {} {} {} rep {rep}: {} tok/s, {} ms a round, extended {}, tokens {}",
                leg.index,
                leg.arm.name(),
                cell.name,
                record.rate_tok_s.map_or("-".into(), |v| format!("{v:.2}")),
                record.ms_per_round.map_or("-".into(), |v| format!("{v:.2}")),
                record.shapes.filter(|s| s.total() > 0.0).map_or("-".into(), |s| format!("{:.1}%", 100.0 * s.extended / s.total())),
                record.lanes.iter().map(|l| l.tokens.to_string()).collect::<Vec<_>>().join("/"),
            ));
            records.push(record);
        }
    }
    Ok(records)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// CPython 3.12's `random.Random(263440).getrandbits(32)`, five times.
    #[test]
    fn the_twister_draws_what_cpython_draws() {
        let mut mt = Mt19937::seeded(263_440);
        let draws: Vec<u32> = (0..5).map(|_| mt.next_u32()).collect();
        assert_eq!(draws, [1_559_917_345, 221_819_548, 4_041_902_361, 520_912_990, 16_549_472]);
    }

    /// `soup(20, 263440, 0)` as CPython writes it, and the whole system block
    /// of #470's `253440A` and `253440B` by their sha256 (computed with the
    /// gate's own `soup` and `msgs` on CPython 3.12).
    #[test]
    fn the_soups_are_the_gates_byte_for_byte() {
        assert_eq!(
            soup_text(263_440, 20, 0),
            "timber kernel copper river garden garden glacier window canyon falcon canyon orbit cipher garden marble \
             tunnel harbor (263440-16). tunnel copper harbor"
        );
        for (soup, len, sha) in [
            (SOUP_A, 1_065_498, "505df510647f57d863645d9f901a25fad8df70335dc8f1611910646e9bcc4f9f"),
            (SOUP_B, 1_065_533, "d270b8392209d208c48ba93e5d70e1e17068fb91c67fa58c00e98285f7106fde"),
        ] {
            let messages = soup_messages(&soup);
            let system = messages[0]["content"].as_str().unwrap();
            assert_eq!(system.len(), len);
            assert_eq!(format!("{:x}", Sha256::digest(system.as_bytes())), sha, "soup {}", soup.seed);
            assert_eq!(messages[1]["content"], SOUP_ASK);
        }
    }

    /// The landing finds the words and the fillers that hit the target
    /// exactly, against a tokenizer that counts words, markers and fillers.
    #[test]
    fn a_soup_lands_on_its_target() {
        let mut calls = 0;
        let mut count = |s: &Soup| {
            calls += 1;
            Ok(37 + s.words * 2 + (s.words / 17) * 5 + s.filler)
        };
        let soup = land_soup(253_440, 283_440, &mut count).unwrap();
        assert_eq!(37 + soup.words * 2 + (soup.words / 17) * 5 + soup.filler, 253_440);
        assert!(soup.filler <= 6, "{soup:?}");
        assert!(calls < 60, "{calls} counts");
        let mut never = |_: &Soup| Ok(1usize << 40);
        assert!(land_soup(100, 1, &mut never).is_err());
    }

    #[test]
    fn the_short_prompts_differ_by_lane_and_the_one_lane_prompt_has_no_tag() {
        for text in [Text::Conv, Text::Json, Text::Prose] {
            let texts: BTreeSet<String> = (0..=8).map(|k| short_messages(text, k).to_string()).collect();
            assert_eq!(texts.len(), 9, "{text:?}");
            assert!(!short_messages(text, 0).to_string().contains("number"));
        }
        assert_eq!(short_messages(Text::Conv, 0).as_array().unwrap().len(), 4);
    }

    #[test]
    fn legs_and_batches_parse() {
        assert_eq!(parse_legs("B,N1,N0,N0,N1,B").unwrap(), Batch::Drafts15.default_legs());
        assert!(parse_legs("N1,N0").is_err());
        assert!(parse_legs("B,N2").is_err());
        assert_eq!(Batch::parse("drafts7").unwrap(), Batch::Drafts7);
        assert!(Batch::parse("drafts8").is_err());
        assert_eq!(Batch::Plain.default_legs(), vec![Arm::B, Arm::N1, Arm::N1, Arm::B]);
        let names: Vec<String> = Batch::Drafts15.cells().into_iter().map(|c| c.name).collect();
        assert_eq!(names.len(), 15);
        assert_eq!(names[..4], ["conv", "json", "prose", "conv-x2"]);
        assert_eq!(names[12..], ["253k", "253k-x2", "253k-x4"]);
        assert_eq!(Batch::Drafts7.cells().len(), 4);
        // Four long lanes fit the pool with 4,096 tokens each, not 8,192.
        let caps: Vec<u32> = Batch::Drafts15.cells().iter().map(Cell::max_tokens).collect();
        assert_eq!(caps[..3], [1200, 4000, 1200]);
        assert_eq!(caps[12..], [8192, 8192, 4096]);
        assert_eq!(Arm::N0.switches(), &[("IGNIS_EXTENDED_ONE_PASS", "0")]);
        assert!(Arm::N1.switches().is_empty());
    }

    #[test]
    fn the_round_timing_and_done_lines_parse() {
        let line = "ignis leaf: round timing verify extended n 256: period median 35210.4 us mean 35300.0, span median 34600.2, gap median 540.1";
        let b = parse_round_timing(line).unwrap();
        assert_eq!((b.kind.as_str(), b.n), ("verify extended", 256));
        assert_eq!((b.period_median_us, b.period_mean_us, b.span_median_us, b.gap_median_us), (35210.4, 35300.0, 34600.2, 540.1));
        assert_eq!(parse_round_timing("ignis leaf: round timing plain n 256: period median 11.0 us mean 12.0, span median 10.0, gap median 1.0").unwrap().kind, "plain");
        assert!(parse_round_timing("something else").is_none());
        let done = r#"{"event_name":"ignis.request.done","attributes":{"tokens":400,"spec.rounds":59,"spec.accepted":341}}"#;
        assert_eq!(parse_done(done), Some(Done { tokens: 400, rounds: Some(59), accepted: Some(341) }));
        let plain = r#"{"event_name":"ignis.request.done","attributes":{"tokens":12}}"#;
        assert_eq!(parse_done(plain), Some(Done { tokens: 12, rounds: None, accepted: None }));
        assert!(parse_done(r#"{"event_name":"ignis.request.ttft","attributes":{"tokens":1}}"#).is_none());
    }

    #[test]
    fn the_shapes_come_out_of_the_metrics() {
        let text = "# TYPE x counter\nignis_speculative_shape_rounds_total{shape=\"base\"} 40\n\
                    ignis_speculative_shape_rounds_total{shape=\"extended\"} 57\n\
                    ignis_speculative_shape_rounds_total{shape=\"mixed\"} 3\nignis_speculative_rounds_total 100\n";
        let s = Shapes::from_metrics(text);
        assert_eq!(s, Shapes { base: 40.0, extended: 57.0, mixed: 3.0 });
        assert_eq!(s.minus(Shapes { base: 10.0, extended: 7.0, mixed: 3.0 }).total(), 80.0);
        assert_eq!(s.plus(Shapes { base: 1.0, extended: 2.0, mixed: 3.0 }), Shapes { base: 41.0, extended: 59.0, mixed: 6.0 });
    }

    #[test]
    fn the_build_processes_are_found_in_tasklist() {
        let out = "\"System\",\"4\",\"Services\",\"0\",\"1 K\"\n\"rustc.exe\",\"88\",\"Console\",\"1\",\"9 K\"\n\"ignis-server.exe\",\"9\",\"Console\",\"1\",\"9 K\"\n\"LINK.EXE\",\"7\",\"Console\",\"1\",\"9 K\"\n";
        assert_eq!(build_processes(out), ["rustc.exe", "link.exe"]);
        let gpu = "\"ninfer-serve.exe\",\"5\",\"Console\",\"1\",\"9 K\"\n\"round_identity_gpu-0a1b.exe\",\"6\",\"Console\",\"1\",\"9 K\"\n";
        assert_eq!(gpu_processes(&format!("{out}{gpu}")), ["ignis-server.exe", "ninfer-serve.exe", "round_identity_gpu-0a1b.exe"]);
    }

    fn lane(first: f64, last: f64, tokens: u32, chunks: usize) -> LaneRecord {
        LaneRecord {
            variant: 0,
            prompt_tokens: None,
            cached_tokens: None,
            tokens,
            finish: None,
            first_ms: first,
            last_ms: last,
            tok_s: Some((tokens - 1) as f64 / ((last - first) / 1000.0)),
            text_sha256: String::new(),
            chunks,
            chunks_in_window: 0,
        }
    }

    /// Each rate by its kind: one lane's, the in-flight lanes' over the
    /// wall, and the window in which every lane decodes, at each lane's own
    /// tokens a chunk.
    #[test]
    fn a_rep_reads_its_rate_by_its_kind() {
        let mut one = vec![lane(1000.0, 3000.0, 401, 401)];
        assert_eq!(rep_rate(RateKind::Lane, &mut one, &[vec![]], 3000.0), Some(200.0));
        let mut two = vec![lane(100.0, 2100.0, 300, 300), lane(200.0, 1200.0, 100, 100)];
        assert_eq!(rep_rate(RateKind::Wall, &mut two, &[vec![], vec![]], 2000.0), Some(200.0));
        // Lane 0 streams a chunk every 10 ms from 100 ms, two tokens a chunk;
        // lane 1 one token a chunk every 20 ms from 200 ms: the window is
        // (200, 1200], 100 chunks of lane 0 (200 tokens), 50 of lane 1.
        let t0: Vec<f64> = (0..200).map(|i| 100.0 + 10.0 * i as f64).collect();
        let t1: Vec<f64> = (0..51).map(|i| 200.0 + 20.0 * i as f64).collect();
        let mut long = vec![lane(100.0, 2090.0, 400, 200), lane(200.0, 1200.0, 51, 51)];
        let rate = rep_rate(RateKind::Window, &mut long, &[t0, t1], 2100.0).unwrap();
        assert_eq!((long[0].chunks_in_window, long[1].chunks_in_window), (100, 50));
        assert!((rate - 250.0).abs() < 1e-9, "{rate}");
    }

    #[test]
    fn a_round_is_the_decode_span_over_the_rounds() {
        let lanes = vec![lane(0.0, 3000.0, 401, 401), lane(0.0, 1000.0, 101, 101)];
        assert_eq!(ms_per_round(&lanes, Some(200)), Some(20.0));
        assert_eq!(ms_per_round(&lanes, None), Some(8.0));
        assert_eq!(ms_per_round(&lanes, Some(0)), None);
    }

    #[test]
    fn the_spread_is_the_larger_of_the_leg_range_and_the_interval() {
        let b = ArmStat::of(&[(1, 100.0), (1, 100.5), (6, 99.5), (6, 100.0)]).unwrap();
        assert_eq!((b.mean, b.legs.as_slice()), (100.0, [100.25, 99.75].as_slice()));
        let n = ArmStat::of(&[(2, 98.0), (2, 98.5), (5, 98.0), (5, 97.5)]).unwrap();
        let c = compare(&n, &b);
        assert!((c.change + 0.02).abs() < 1e-12);
        assert!((c.range - 0.005).abs() < 1e-12);
        let ci = 1.96 * (2.0 * (0.5f64 / 3.0) / 4.0).sqrt() / 100.0;
        assert!((c.ci.unwrap() - ci).abs() < 1e-12 && c.spread == c.ci.unwrap());
        assert!(c.slower, "{c:?}");
        let near = ArmStat::of(&[(2, 99.75), (2, 100.25), (5, 100.0), (5, 99.5)]).unwrap();
        assert!(!compare(&near, &b).slower);
        // One value a side: the leg range alone.
        let one = ArmStat::of(&[(1, 100.0)]).unwrap();
        let c = compare(&ArmStat::of(&[(2, 90.0)]).unwrap(), &one);
        assert_eq!((c.ci, c.spread, c.slower), (None, 0.0, true));
    }

    fn rep(leg: usize, arm: Arm, cell: &str, rate: f64, sha: &str) -> RepRecord {
        let mut l = lane(0.0, 1000.0, 101, 101);
        l.text_sha256 = sha.to_string();
        RepRecord {
            batch: "drafts15".into(),
            leg,
            arm,
            cell: cell.into(),
            rep: 1,
            rate_kind: RateKind::Lane,
            lanes: vec![l],
            wall_ms: 1000.0,
            window_ms: 1000.0,
            rate_tok_s: Some(rate),
            done_lines: 1,
            rounds: Some(20),
            accepted: Some(80),
            ms_per_round: Some(50.0),
            shapes: Some(Shapes { base: 8.0, extended: 12.0, mixed: 0.0 }),
            timing: vec![],
        }
    }

    /// The summary flags N1 slower than B past the spread, and a one-lane
    /// text that differs between N1 and N0; a cell that holds passes clean.
    #[test]
    fn the_summary_flags_a_slower_n1_and_a_text_that_differs() {
        let cells = vec![Cell::new(Text::Long, 1), Cell::new(Text::Json, 1)];
        let mut records = Vec::new();
        for (leg, arm) in Batch::Drafts15.default_legs().into_iter().enumerate() {
            let (long, json) = match arm {
                Arm::B => (30.0, 800.0),
                Arm::N0 => (30.5, 800.5),
                Arm::N1 => (33.3, 800.2),
            };
            let sha = if arm == Arm::N0 { "other" } else { "same" };
            records.push(rep(leg + 1, arm, "253k", long, sha));
            records.push(rep(leg + 1, arm, "253k", long + 0.01, sha));
            records.push(rep(leg + 1, arm, "json", json, "j"));
            records.push(rep(leg + 1, arm, "json", json - 0.1, "j"));
        }
        let summary = summarize(&records, &cells);
        let long = &summary[0];
        assert!((long.n1_vs_b.unwrap().change - 0.11).abs() < 0.001);
        assert_eq!(long.arms.iter().map(|a| a.arm).collect::<Vec<_>>(), [Arm::B, Arm::N0, Arm::N1]);
        assert_eq!(long.arms[0].extended_share, Some(0.6));
        assert_eq!(long.flags, ["N1 and N0 wrote different texts"]);
        assert!(summary[1].flags.is_empty(), "{:?}", summary[1].flags);
        let mut slower = records.clone();
        for r in slower.iter_mut().filter(|r| r.arm == Arm::N1 && r.cell == "json") {
            r.rate_tok_s = Some(780.0);
        }
        assert!(summarize(&slower, &cells)[1].flags[0].starts_with("N1 slower than B by 2.49%"));
        assert!(render(Batch::Drafts15, &summary).contains("| 253k | +11.00%"));
    }

    /// A long rep whose lanes decoded together for less than half of the
    /// shortest lane is flagged: its window rate stands on a few rounds.
    #[test]
    fn a_long_rep_whose_lanes_barely_overlap_is_flagged() {
        let cells = vec![Cell::new(Text::Long, 4)];
        let mut together = rep(1, Arm::B, "253k-x4", 120.0, "a");
        together.rate_kind = RateKind::Window;
        together.lanes = vec![lane(1000.0, 21000.0, 2001, 2001), lane(1500.0, 20000.0, 1801, 1801)];
        together.window_ms = window_ms(&together.lanes);
        assert_eq!(together.window_ms, 18500.0);
        let mut apart = together.clone();
        apart.leg = 2;
        apart.arm = Arm::N1;
        apart.lanes = vec![lane(1000.0, 21000.0, 2001, 2001), lane(15000.0, 30000.0, 1801, 1801)];
        apart.window_ms = window_ms(&apart.lanes);
        let flags = &summarize(&[together, apart], &cells)[0].flags;
        assert_eq!(flags, &["leg 2 rep 1: the lanes decoded together for 6000 of 15000 ms"]);
    }

    fn user(content: &str) -> Value {
        json!([{ "role": "user", "content": content }])
    }

    /// A prompts file may give the short cells' texts: one lane sends the
    /// one-lane messages, in-flight lane k its own list, each at its cap and
    /// sampling. The soups' landing rewrites the file, and the texts survive
    /// it. Without them a cell sends ignis's own; a file that does not parse
    /// is refused, never read as no texts.
    #[test]
    fn a_prompts_file_may_give_the_short_texts() {
        let file = json!({ "cd": [], "short": {
            "conv": { "messages": user("Tell me about tides."), "lanes": [user("A. Tell me about tides."), user("B. Tell me about tides.")],
                      "max_tokens": 900, "sampling": { "temperature": 0.6, "top_p": 0.8, "top_k": 20, "base_seed": 7 } },
            "json": { "messages": user("Three primes as JSON."), "lanes": [user("A. Three primes as JSON."), user("B. Three primes as JSON.")],
                      "max_tokens": 8192, "in_flight_max_tokens": 4096 },
            "prose": { "messages": user("A poem about rain."), "max_tokens": 1200 }
        }});
        let prompts = parse_prompts(&file.to_string()).unwrap();
        let one = cell_request(&Cell::new(Text::Json, 1), &prompts, &[]).unwrap();
        assert_eq!(one, CellRequest { bodies: vec![(0, user("Three primes as JSON."))], max_tokens: 8192, sampling: None });
        let two = cell_request(&Cell::new(Text::Json, 2), &prompts, &[]).unwrap();
        assert_eq!(two.bodies, [(1, user("A. Three primes as JSON.")), (2, user("B. Three primes as JSON."))]);
        assert_eq!(two.max_tokens, 4096);
        let conv = cell_request(&Cell::new(Text::Conv, 2), &prompts, &[]).unwrap();
        assert_eq!((conv.max_tokens, conv.sampling.map(|s| (s.temperature, s.base_seed))), (900, Some((0.6, 7))));
        assert_eq!(cell_request(&Cell::new(Text::Prose, 2), &prompts, &[]).unwrap_err(), "cell prose-x2: 0 prompts for 2 lanes");
        let again = parse_prompts(&serde_json::to_string_pretty(&prompts).unwrap()).unwrap();
        assert_eq!(again.short, prompts.short);

        let own = cell_request(&Cell::new(Text::Json, 2), &Prompts::default(), &[]).unwrap();
        assert_eq!(own.bodies, [(1, short_messages(Text::Json, 1)), (2, short_messages(Text::Json, 2))]);
        assert_eq!((own.max_tokens, own.sampling), (4000, None));
        assert!(parse_prompts(r#"{"cd": []}"#).unwrap().short.is_none());

        assert!(parse_prompts("{not json").is_err());
        assert!(parse_prompts(r#"{"short": {"conv": {}}}"#).is_err());
        let mut empty = file.clone();
        empty["short"]["prose"]["messages"] = json!([]);
        assert_eq!(parse_prompts(&empty.to_string()).unwrap_err(), "short.prose: a message list is not a non-empty array");
        let missing = std::env::temp_dir().join(format!("ignis-bench-round-arms-none-{}.json", std::process::id()));
        assert!(read_prompts(&missing).unwrap().short.is_none());
    }

    /// A sampled one-lane cell draws a text a rep, the same draws in every
    /// arm: an arm's several texts pass, a draw that differs between arms is
    /// flagged. A greedy cell's several texts are flagged.
    #[test]
    fn a_sampled_cell_is_held_to_the_same_draws_in_every_arm() {
        let sampled = Cell { sampled: true, ..Cell::new(Text::Prose, 1) };
        let mut records = Vec::new();
        for (leg, arm) in [Arm::B, Arm::N1, Arm::N1, Arm::B].into_iter().enumerate() {
            records.push(rep(leg + 1, arm, "prose", 180.0, "draw-1"));
            records.push(RepRecord { rep: 2, ..rep(leg + 1, arm, "prose", 181.0, "draw-2") });
        }
        assert!(summarize(&records, &[sampled.clone()])[0].flags.is_empty());
        assert_eq!(summarize(&records, &[Cell::new(Text::Prose, 1)])[0].flags, ["B wrote 2 texts", "N1 wrote 2 texts"]);
        records[2].lanes[0].text_sha256 = "draw-3".into();
        assert_eq!(summarize(&records, &[sampled])[0].flags, ["N1 and B wrote different texts"]);
    }
}
