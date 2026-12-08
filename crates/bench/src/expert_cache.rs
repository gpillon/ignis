//! `ignis-bench expert-cache` (GitHub #787, spec #781): Flash-Next's expert
//! cache levers (`vram.expert_rebalance`, `vram.expert_lend`) off and on at a
//! 16 GB and a 32 GB load, and the verdict against #781's thresholds. An
//! error detector, not a gate (ADR 0082): it flags, it decides nothing.
//!
//! Each pass is a launch of its own ([`Launcher`]: `ignis-server`, or a
//! test's fake), its visits in the reverse order of the pass before
//! ([`plan`]). A visit switches its arm by `PATCH /v1/config` and the reload
//! it begins, reads the lever fields back from `GET /v1/config`, then runs
//! `small-card`'s cells (and, in the first pass, the greedy capture of the
//! canary suite) or, on the 32gb load, `g3`'s. A visit whose switch did not
//! reload after the launch's first, or reads back another arm, is void: its
//! cells would meet the caches the visit before filled, or measure another
//! arm. The [`Record`] keeps each visit's figures; [`verdict`] judges the
//! mean of each arm's passes, and [`compare`] two records' off arms (#781's
//! baseline against a build without the levers).

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::small_card::LEVER_KEYS;

/// The config section the levers and the lanes are patched and read in.
pub const FAMILY: &str = "qwen38flashnext";
/// The model every load serves.
pub const MODEL_ID: &str = "qwen3.8-flash-next";
/// #526's 16 GB budget, 14.672 GiB: the RTX 5070 Ti's free memory at start
/// less 512 MiB of headroom, as its reporter derived it.
pub const BUDGET_16GB_BYTES: u64 = 15_753_940_042;
/// The values of `vram.expert_lend_after_rounds` the 32gb load's on arm runs
/// at (#781: 0 and 16).
pub const LEND_AFTER_VALUES: [u32; 2] = [0, 16];

/// One command's load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Load {
    /// #526's settings at a 16 GB card's budget.
    #[serde(rename = "16gb")]
    Gb16,
    /// The `rtx5090` profile as users get it, MTP named on top at two drafts.
    #[serde(rename = "32gb")]
    Gb32,
}

impl Load {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "16gb" => Ok(Load::Gb16),
            "32gb" => Ok(Load::Gb32),
            other => Err(format!("--load {other}: one of 16gb, 32gb")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Load::Gb16 => "16gb",
            Load::Gb32 => "32gb",
        }
    }

    /// The load's own flags. None of them is a lever or the lanes the g3 leg
    /// patches: a flag outranks the config file a patch writes to.
    pub fn launch_args(self) -> Vec<String> {
        let args: &[&str] = match self {
            Load::Gb16 => &[
                "--profile",
                "none",
                "--model-max-context",
                "131072",
                "--model-prefill-chunk",
                "2048",
                "--model-prefill-chunk-solo",
                "2048",
                "--vram-kv-pool-bytes",
                "130Ktok",
                "--vram-allow-expert-cache-below-floor",
                "true",
                "--spec-decode-lanes",
                "1",
                "--spec-backend",
                "off",
            ],
            Load::Gb32 => &["--profile", "rtx5090", "--spec-backend", "mtp", "--spec-draft-tokens", "2"],
        };
        let mut out: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        if self == Load::Gb16 {
            out.extend(["--vram-budget-bytes".to_string(), BUDGET_16GB_BYTES.to_string()]);
        }
        out
    }

    /// Whether the load runs the g3 leg.
    pub fn runs_g3(self) -> bool {
        self == Load::Gb32
    }
}

/// An arm: the levers off, or on at their defaults with
/// `vram.expert_lend_after_rounds` at its default or at a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Arm {
    pub on: bool,
    /// `None`: the field's default (or, off, not named).
    pub lend_after_rounds: Option<u32>,
}

impl Arm {
    pub const OFF: Arm = Arm { on: false, lend_after_rounds: None };
    pub const ON: Arm = Arm { on: true, lend_after_rounds: None };

    pub fn on_after(rounds: u32) -> Arm {
        Arm { on: true, lend_after_rounds: Some(rounds) }
    }

    pub fn label(&self) -> String {
        match (self.on, self.lend_after_rounds) {
            (false, _) => "off".to_string(),
            (true, None) => "on".to_string(),
            (true, Some(n)) => format!("on, lend after {n}"),
        }
    }

    /// The `PATCH /v1/config` body that switches to this arm: the levers when
    /// the build has them (`levers`), and the decode lanes when the load runs
    /// a g3 leg (`Some(Some(n))` sets them, `Some(None)` gives them back to the
    /// profile). `None` when there is nothing to patch.
    pub fn patch(&self, levers: bool, lanes: Option<Option<u32>>) -> Option<Value> {
        let mut body = Map::new();
        if levers {
            let vram = if self.on {
                json!({ "expert_rebalance": null, "expert_lend": null, "expert_lend_after_rounds": self.lend_after_rounds })
            } else {
                json!({ "expert_rebalance": false, "expert_lend": false, "expert_lend_after_rounds": null })
            };
            body.insert("vram".into(), vram);
        }
        if let Some(lanes) = lanes {
            body.insert("spec".into(), json!({ FAMILY: { "decode_lanes": lanes } }));
        }
        (!body.is_empty()).then_some(Value::Object(body))
    }
}

/// Which cells a visit runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Leg {
    /// `small-card`, then, when the step says so, the greedy capture.
    SmallCard,
    /// `g3`, its lanes raised to what it sends at once.
    G3,
}

impl Leg {
    pub fn name(self) -> &'static str {
        match self {
            Leg::SmallCard => "small-card",
            Leg::G3 => "g3",
        }
    }
}

/// One visit of the plan: an arm switched, then a leg's cells.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Step {
    pub pass: usize,
    pub leg: Leg,
    pub arm: Arm,
    /// The greedy capture after small-card's cells: once per arm, in the
    /// first pass.
    pub capture: bool,
}

/// The run's launches, one per pass, each its visits in order: every
/// small-card arm, then every g3 arm, and the reverse order in an even pass,
/// so a drift over the run falls on both sides of each comparison.
pub fn plan(load: Load, passes: usize, off_only: bool, lend_after: &[u32]) -> Vec<Vec<Step>> {
    let on: Vec<Arm> = if off_only {
        Vec::new()
    } else if load.runs_g3() {
        lend_after.iter().map(|&n| Arm::on_after(n)).collect()
    } else {
        vec![Arm::ON]
    };
    let arms: Vec<Arm> = std::iter::once(Arm::OFF).chain(on).collect();
    let legs: &[Leg] = if load.runs_g3() { &[Leg::SmallCard, Leg::G3] } else { &[Leg::SmallCard] };
    (1..=passes)
        .map(|pass| {
            let mut steps: Vec<Step> = legs
                .iter()
                .flat_map(|&leg| arms.iter().map(move |&arm| Step { pass, leg, arm, capture: pass == 1 && leg == Leg::SmallCard }))
                .collect();
            if pass % 2 == 0 {
                steps.reverse();
            }
            steps
        })
        .collect()
}

// ── the record ───────────────────────────────────────────────────────────

/// The record's schema tag: bumped when a field changes meaning.
pub const SCHEMA: &str = "ignis-expert-cache/1";

/// #781's thresholds, each a flag of the command.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Thresholds {
    /// 16 GB decode bytes per token: on at most this times off.
    pub bytes_per_token_max: f64,
    /// 16 GB pooled decode: on at least this times off.
    pub decode_16gb_min: f64,
    /// 32 GB pooled decode: on at least this times off.
    pub decode_32gb_min: f64,
    /// `g3`'s inter-token latency p99: on at most this times off.
    pub itl_p99_max: f64,
    /// `g3`'s C=1 and C=4 speed: on at least this times off.
    pub g3_speed_min: f64,
    /// Time to first token: on within this many percent of off, either way.
    pub ttft_within_pct: f64,
}

impl Default for Thresholds {
    fn default() -> Self {
        Self {
            bytes_per_token_max: 0.85,
            decode_16gb_min: 1.08,
            decode_32gb_min: 0.97,
            itl_p99_max: 1.10,
            g3_speed_min: 0.97,
            ttft_within_pct: 3.0,
        }
    }
}

/// The baseline comparison's pooled decode: within this many percent either
/// way (#781: levers off against today's main).
pub const DEFAULT_BASELINE_DECODE_PCT: f64 = 3.0;

/// What a small-card run measured that the verdict reads.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct SmallCardFigures {
    /// Every decode sample's tokens over their decode time, the coding,
    /// agent and long sets pooled (#526's A/B reading).
    pub pooled_decode_tok_s: Option<f64>,
    /// Those samples' tokens.
    pub decode_tokens: u64,
    /// The expert bytes the three decode sets copied host-to-device, their
    /// decode phase; `None` when a set has no expert block.
    pub decode_bytes_moved: Option<u64>,
    /// `decode_bytes_moved` over `decode_tokens`.
    pub bytes_per_token: Option<f64>,
    /// Each time-to-first-token cell's median, by its prompt tokens.
    pub ttft_ms: std::collections::BTreeMap<u32, f64>,
    /// Every decode set's expert block carried the levers' series.
    pub levers_reported: bool,
}

/// What a g3 run measured that the verdict reads.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct G3Figures {
    pub c1_tok_s: Option<f64>,
    pub c4_tok_s: Option<f64>,
    pub itl_p99_ms: Option<f64>,
}

/// How a visit's arm came into force.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SwitchedBy {
    /// A `PATCH` answered 202 and the reloaded model served.
    Reload,
    /// The launch's own load: the first visit of a launch whose patch
    /// changed nothing a reload would.
    Launch,
}

/// One visit as run: its arm switched and read back, its cells' figures.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Visit {
    pub pass: usize,
    pub leg: Leg,
    pub arm: Arm,
    /// How the arm came into force; null when the switch failed.
    pub switched_by: Option<SwitchedBy>,
    /// The lever fields as `GET /v1/config` showed them after the switch,
    /// the loaded family's section first; empty on a build without them.
    pub levers: std::collections::BTreeMap<String, Value>,
    /// The decode lanes `GET /v1/models` reported after the switch.
    pub decode_lanes: Option<u64>,
    /// The VRAM plan's lines after the cells, in bytes.
    pub plan: Option<std::collections::BTreeMap<String, u64>>,
    /// The budget that plan was made for (`ignis_vram_budget_bytes`): each
    /// reload re-plans from the VRAM free at that moment, so it may move
    /// between two visits of one launch. Null on a record without it.
    #[serde(default)]
    pub budget_bytes: Option<u64>,
    pub small_card: Option<SmallCardFigures>,
    pub g3: Option<G3Figures>,
    /// Where its raw records are, under `--out`.
    pub dir: String,
    /// What voids it.
    pub errors: Vec<String>,
}

/// One arm's greedy capture: the canary suite's tokens.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArmCapture {
    pub arm: Arm,
    pub canaries: Vec<crate::equivalence::CanaryCapture>,
}

/// The run as `--out`'s `expert-cache.json` keeps it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Record {
    pub schema: String,
    pub load: Load,
    /// The off arm alone, against a build that may have no lever fields.
    pub off_only: bool,
    /// The `ignis-server` measured: its file name and the start of its sha256.
    pub server: String,
    /// The build's version, as its metrics report it.
    pub version: Option<String>,
    /// The flags `--server-arg` added to each launch, after the load's.
    pub server_args: Vec<String>,
    pub started_at: String,
    pub finished_at: String,
    pub passes: usize,
    pub thresholds: Thresholds,
    pub visits: Vec<Visit>,
    pub captures: Vec<ArmCapture>,
    /// What made the run void, beside its visits' errors.
    pub voids: Vec<String>,
}

impl Record {
    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self).map(|json| format!("{json}\n")).map_err(|e| e.to_string())
    }

    pub fn read(path: &std::path::Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let record: Record = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        if record.schema != SCHEMA {
            return Err(format!("{}: schema {}, not {SCHEMA}", path.display(), record.schema));
        }
        Ok(record)
    }

    /// Every void: the run's, then each visit's.
    pub fn all_voids(&self) -> Vec<String> {
        let visits = self.visits.iter().flat_map(|v| {
            v.errors.iter().map(move |e| format!("pass {} {} {}: {e}", v.pass, v.leg.name(), v.arm.label()))
        });
        self.voids.iter().cloned().chain(visits).collect()
    }

    /// The on arms run, in the order first visited.
    fn on_arms(&self) -> Vec<Arm> {
        let mut arms = Vec::new();
        for visit in &self.visits {
            if visit.arm.on && !arms.contains(&visit.arm) {
                arms.push(visit.arm);
            }
        }
        arms
    }

    /// The mean of `figure` over the visits of `leg` at `arm`; `None` when
    /// there is none or one lacks it.
    fn mean(&self, leg: Leg, arm: Arm, figure: impl Fn(&Visit) -> Option<f64>) -> Option<f64> {
        let values: Vec<Option<f64>> = self.visits.iter().filter(|v| v.leg == leg && v.arm == arm).map(figure).collect();
        if values.is_empty() || values.iter().any(Option::is_none) {
            return None;
        }
        Some(values.iter().flatten().sum::<f64>() / values.len() as f64)
    }

    fn capture(&self, arm: Arm) -> Option<&ArmCapture> {
        self.captures.iter().find(|c| c.arm == arm)
    }
}

/// The figures of a small-card record ([`crate::small_card::Report`]) and
/// what voids it: a failed decode request, a time-to-first-token cell not
/// measured or with a void sample.
pub fn small_card_figures(report: &crate::small_card::Report) -> (SmallCardFigures, Vec<String>) {
    let mut errors = Vec::new();
    let decode = &report.decode;
    let sets = [("coding", &decode.coding), ("agent", &decode.agent), ("long", &decode.long)];
    let (mut tokens, mut seconds, mut bytes, mut levers) = (0u64, 0f64, Some(0u64), true);
    for (name, set) in sets {
        let Some(set) = set else {
            errors.push(format!("decode {name}: not measured"));
            bytes = None;
            levers = false;
            continue;
        };
        errors.extend(set.errors.iter().map(|e| format!("decode {name}: {e}")));
        tokens += set.samples.iter().map(|s| u64::from(s.completion_tokens)).sum::<u64>();
        seconds += set.samples.iter().map(|s| s.decode_ms / 1000.0).sum::<f64>();
        bytes = bytes.zip(set.expert.as_ref()).map(|(sum, expert)| sum + expert.bytes_moved);
        levers &= set.expert.as_ref().is_some_and(|e| e.levers.is_some());
    }
    let mut ttft_ms = std::collections::BTreeMap::new();
    for cell in &report.ttft {
        match (&cell.error, cell.median_ttft_ms) {
            (Some(e), _) => errors.push(format!("ttft {}: {e}", cell.prompt_tokens)),
            (None, None) => errors.push(format!("ttft {}: no median", cell.prompt_tokens)),
            (None, Some(ms)) => {
                ttft_ms.insert(cell.prompt_tokens, ms);
            }
        }
    }
    let figures = SmallCardFigures {
        pooled_decode_tok_s: (seconds > 0.0).then(|| tokens as f64 / seconds),
        decode_tokens: tokens,
        bytes_per_token: bytes.filter(|_| tokens > 0).map(|b| b as f64 / tokens as f64),
        decode_bytes_moved: bytes,
        ttft_ms,
        levers_reported: levers,
    };
    (figures, errors)
}

/// The figures of a g3 record and what voids it: a cell that failed, a bad
/// or void sample, an inter-token-latency series that covers too few
/// prefills.
pub fn g3_figures(record: &crate::g3::Record) -> (G3Figures, Vec<String>) {
    let mut errors = Vec::new();
    let mut throughput = |name: &str, cell: &crate::g3::ThroughputCell| match &cell.error {
        Some(e) => {
            errors.push(format!("{name}: {e}"));
            None
        }
        None if !cell.bad_samples().is_empty() => {
            errors.push(format!("{name}: {} bad samples", cell.bad_samples().len()));
            None
        }
        None => Some(cell.aggregate_tok_s),
    };
    let c1_tok_s = throughput("C=1", &record.c1);
    let c4_tok_s = throughput("C=4", &record.c4);
    let itl = &record.itl;
    let itl_p99_ms = match &itl.error {
        Some(e) => {
            errors.push(format!("ITL: {e}"));
            None
        }
        None if !itl.all_cold() => {
            errors.push(format!("ITL: {} void prefillers", itl.void_prefillers().len()));
            None
        }
        None if !itl.covers_enough() => {
            errors.push(format!("ITL: the series covers {} prefills, too few", itl.prefillers_covered));
            None
        }
        None => itl.p99_ms,
    };
    (G3Figures { c1_tok_s, c4_tok_s, itl_p99_ms }, errors)
}

// ── the verdict ──────────────────────────────────────────────────────────

/// One line of the verdict's table.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Row {
    pub check: String,
    pub threshold: String,
    pub off: Option<f64>,
    pub on: Option<f64>,
    /// `tok/s`, `MB/token`, `ms`, or empty for an identity.
    pub unit: &'static str,
    /// `on / off`.
    pub ratio: Option<f64>,
    /// `None`: not measured.
    pub ok: Option<bool>,
    /// What an identity found, or why a row was not measured.
    pub detail: Option<String>,
}

impl Row {
    fn ratio(check: String, threshold: String, unit: &'static str, off: Option<f64>, on: Option<f64>, holds: impl Fn(f64) -> bool) -> Row {
        let ratio = off.zip(on).filter(|(off, _)| *off > 0.0).map(|(off, on)| on / off);
        Row { check, threshold, off, on, unit, ratio, ok: ratio.map(holds), detail: None }
    }

    /// An identity of the VRAM plan lines: a pass may carry the note of a
    /// budget that moved.
    fn plan(check: String, found: Result<Option<String>, String>) -> Row {
        let note = found.as_ref().ok().cloned().flatten();
        let mut row = Row::identity(check, found.map(|_| ()));
        row.detail = note.or(row.detail);
        row
    }

    fn identity(check: String, found: Result<(), String>) -> Row {
        let (ok, detail) = match found {
            Ok(()) => (Some(true), None),
            Err(why) if why.is_empty() => (None, Some("not measured".to_string())),
            Err(why) => (Some(false), Some(why)),
        };
        Row { check, threshold: "identical".into(), off: None, on: None, unit: "", ratio: None, ok, detail }
    }
}

/// The verdict of a run: the table, and on the 32gb load which
/// `vram.expert_lend_after_rounds` value wins.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Verdict {
    pub rows: Vec<Row>,
    /// The winning value, when one wins.
    pub winner: Option<u32>,
    /// What the winner rule says, in words; `None` when the run has no g3 leg.
    pub winner_line: Option<String>,
}

impl Verdict {
    /// The rows that do not hold, as flags.
    pub fn flags(&self) -> Vec<String> {
        self.rows
            .iter()
            .filter(|row| row.ok == Some(false))
            .map(|row| match &row.detail {
                Some(detail) => format!("{}: {detail}", row.check),
                None => format!(
                    "{}: on {} against off {} (x{:.3}), the threshold {}",
                    row.check,
                    value(row.on, row.unit),
                    value(row.off, row.unit),
                    row.ratio.unwrap_or(f64::NAN),
                    row.threshold
                ),
            })
            .collect()
    }
}

/// Whether two captures' canaries hold the same tokens: `Err` names the
/// first that differs and where, or (empty) says one is missing.
fn same_tokens(a: Option<&ArmCapture>, b: Option<&ArmCapture>) -> Result<(), String> {
    let (Some(a), Some(b)) = (a, b) else { return Err(String::new()) };
    for canary in &a.canaries {
        let Some(other) = b.canaries.iter().find(|c| c.id == canary.id) else {
            return Err(format!("canary {} is in one capture only", canary.id));
        };
        let n = canary.tokens.len().max(other.tokens.len());
        if let Some(at) = (0..n).find(|&i| canary.tokens.get(i) != other.tokens.get(i)) {
            return Err(format!("canary {} differs at token {at}", canary.id));
        }
    }
    if b.canaries.len() != a.canaries.len() {
        return Err("the captures hold different canaries".to_string());
    }
    Ok(())
}

/// A visit's plan as `same_plans` reads it: the visit's name, the plan's
/// lines and the budget the plan was made for.
type PlanOf<'a> = (String, Option<&'a std::collections::BTreeMap<String, u64>>, Option<u64>);

/// The one line a budget that moved lands on: the plan gives what the other
/// lines leave to the expert cache.
const BUDGET_LINE: &str = "expert_cache";

/// Whether every plan in `plans` is the plan of its budget. Each reload
/// re-plans from the VRAM free at that moment, so a budget may move between
/// two visits; equal budgets give identical lines, and a moved budget moves
/// `expert_cache` by the difference and nothing else. `Ok` carries a note
/// when a budget moved; `Err` names a line that differs, or (empty) says a
/// visit read none. A visit with no budget read is held to identical lines.
fn same_plans<'a>(plans: impl IntoIterator<Item = PlanOf<'a>>) -> Result<Option<String>, String> {
    let plans: Vec<PlanOf> = plans.into_iter().collect();
    if plans.is_empty() || plans.iter().any(|(_, plan, _)| plan.is_none()) {
        return Err(String::new());
    }
    let (first_name, first, first_budget) = (&plans[0].0, plans[0].1.unwrap(), plans[0].2);
    let mut note = None;
    for (name, plan, budget) in &plans[1..] {
        let plan = plan.unwrap();
        let moved = first_budget.zip(*budget).filter(|(a, b)| a != b).map(|(a, b)| i128::from(b) - i128::from(a));
        let explains = |line: &str| moved.filter(|_| line == BUDGET_LINE).unwrap_or(0);
        let lines: std::collections::BTreeSet<&String> = first.keys().chain(plan.keys()).collect();
        let differs = |line: &&String| {
            let (a, b) = (first.get(*line), plan.get(*line));
            match (a, b) {
                (Some(a), Some(b)) => i128::from(*a) + explains(line) != i128::from(*b),
                (a, b) => a != b,
            }
        };
        if let Some(line) = lines.into_iter().find(differs) {
            let budget_note = moved.map_or(String::new(), |by| format!("; the budget moved by {by} bytes, which {BUDGET_LINE} alone takes"));
            return Err(format!(
                "line {line}: {} at {first_name}, {} at {name}{budget_note}",
                first.get(line).map_or("absent".to_string(), |b| format!("{b} bytes")),
                plan.get(line).map_or("absent".to_string(), |b| format!("{b} bytes"))
            ));
        }
        if let Some(by) = moved {
            note.get_or_insert_with(|| format!("budget moved by {by} bytes between {first_name} and {name}, absorbed by {BUDGET_LINE}"));
        }
    }
    Ok(note)
}

fn visit_name(v: &Visit) -> String {
    format!("pass {} {}", v.pass, v.arm.label())
}

/// The verdict of `record` against its thresholds, each figure the mean of
/// its arm's passes.
pub fn verdict(record: &Record) -> Verdict {
    let t = &record.thresholds;
    let ons = record.on_arms();
    let several = ons.len() > 1;
    let named = |what: &str, arm: Arm| if several { format!("{what}, {}", arm.label()) } else { what.to_string() };
    let sc = |f: fn(&SmallCardFigures) -> Option<f64>| move |v: &Visit| v.small_card.as_ref().and_then(f);
    let mut rows = Vec::new();
    for &arm in &ons {
        rows.push(Row::identity(named("greedy tokens, on vs off", arm), same_tokens(record.capture(Arm::OFF), record.capture(arm))));
    }
    if !ons.is_empty() {
        for leg in [Leg::SmallCard, Leg::G3] {
            let plans = record.visits.iter().filter(|v| v.leg == leg).map(|v| (visit_name(v), v.plan.as_ref(), v.budget_bytes));
            if record.visits.iter().any(|v| v.leg == leg) {
                rows.push(Row::plan(format!("VRAM plan lines, on vs off ({})", leg.name()), same_plans(plans)));
            }
        }
    }
    let off = |figure: &dyn Fn(&Visit) -> Option<f64>| record.mean(Leg::SmallCard, Arm::OFF, figure);
    for &arm in &ons {
        let on = |figure: &dyn Fn(&Visit) -> Option<f64>| record.mean(Leg::SmallCard, arm, figure);
        if record.load == Load::Gb16 {
            let max = t.bytes_per_token_max;
            let bytes = sc(|f| f.bytes_per_token);
            rows.push(Row::ratio(named("16 GB decode bytes per token", arm), format!("on <= {max} x off"), "MB/token", off(&bytes), on(&bytes), |r| r <= max));
        }
        let (what, min) = match record.load {
            Load::Gb16 => ("16 GB pooled decode", t.decode_16gb_min),
            Load::Gb32 => ("32 GB pooled decode", t.decode_32gb_min),
        };
        let pooled = sc(|f| f.pooled_decode_tok_s);
        rows.push(Row::ratio(named(what, arm), format!("on >= {min} x off"), "tok/s", off(&pooled), on(&pooled), |r| r >= min));
    }
    let cells: std::collections::BTreeSet<u32> =
        record.visits.iter().filter_map(|v| v.small_card.as_ref()).flat_map(|f| f.ttft_ms.keys().copied()).collect();
    for cell in cells {
        for &arm in &ons {
            let ttft = move |v: &Visit| v.small_card.as_ref().and_then(|f| f.ttft_ms.get(&cell).copied());
            let pct = t.ttft_within_pct;
            let check = named(&format!("time to first token at {}K", cell / 1024), arm);
            rows.push(Row::ratio(check, format!("on within {pct}% of off"), "ms", off(&ttft), record.mean(Leg::SmallCard, arm, ttft), |r| (r - 1.0).abs() * 100.0 <= pct));
        }
    }
    let g3 = |f: fn(&G3Figures) -> Option<f64>| move |v: &Visit| v.g3.as_ref().and_then(f);
    let g3_ons: Vec<Arm> = ons.iter().copied().filter(|&arm| record.visits.iter().any(|v| v.leg == Leg::G3 && v.arm == arm)).collect();
    let mut candidates = Vec::new();
    for &arm in &g3_ons {
        let mean = |f: fn(&G3Figures) -> Option<f64>, arm: Arm| record.mean(Leg::G3, arm, g3(f));
        let max = t.itl_p99_max;
        let itl = Row::ratio(named("g3 inter-token latency p99", arm), format!("on <= {max} x off"), "ms", mean(|f| f.itl_p99_ms, Arm::OFF), mean(|f| f.itl_p99_ms, arm), |r| r <= max);
        let min = t.g3_speed_min;
        let c1 = Row::ratio(named("g3 C=1 speed", arm), format!("on >= {min} x off"), "tok/s", mean(|f| f.c1_tok_s, Arm::OFF), mean(|f| f.c1_tok_s, arm), |r| r >= min);
        let c4 = Row::ratio(named("g3 C=4 speed", arm), format!("on >= {min} x off"), "tok/s", mean(|f| f.c4_tok_s, Arm::OFF), mean(|f| f.c4_tok_s, arm), |r| r >= min);
        if let Some(value) = arm.lend_after_rounds {
            let pooled = record.mean(Leg::SmallCard, arm, sc(|f| f.pooled_decode_tok_s));
            candidates.push(Candidate { value, itl_p99_ms: itl.on, itl_ok: itl.ok, pooled_tok_s: pooled, c1_ok: c1.ok, c4_ok: c4.ok });
        }
        rows.extend([itl, c1, c4]);
    }
    let (winner, winner_line) = if candidates.is_empty() { (None, None) } else { lend_after_winner(&candidates) };
    Verdict { rows, winner, winner_line }
}

/// A `vram.expert_lend_after_rounds` value as the winner rule weighs it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    pub value: u32,
    /// Its g3 inter-token latency p99, the mean of its passes.
    pub itl_p99_ms: Option<f64>,
    /// Whether that p99 meets g3's threshold against off.
    pub itl_ok: Option<bool>,
    /// small-card's pooled decode at it, the tie's breaker.
    pub pooled_tok_s: Option<f64>,
    pub c1_ok: Option<bool>,
    pub c4_ok: Option<bool>,
}

/// #781's rule for `vram.expert_lend_after_rounds`: the value with the lower
/// g3 inter-token latency p99, and on a tie (an equal mean) the higher pooled
/// decode; none when no value meets g3's inter-token latency threshold, or a
/// value was not measured. The winner, and the rule's outcome in words.
pub fn lend_after_winner(candidates: &[Candidate]) -> (Option<u32>, Option<String>) {
    let verdicts = |c: &Candidate| {
        let word = |ok: Option<bool>| match ok {
            Some(true) => "meets",
            Some(false) => "misses",
            None => "not measured",
        };
        format!("C=1 {}, C=4 {}", word(c.c1_ok), word(c.c4_ok))
    };
    if let Some(c) = candidates.iter().find(|c| c.itl_p99_ms.is_none() || c.itl_ok.is_none()) {
        return (None, Some(format!("vram.expert_lend_after_rounds: no winner, the value {} has no g3 inter-token latency p99", c.value)));
    }
    let eligible: Vec<&Candidate> = candidates.iter().filter(|c| c.itl_ok == Some(true)).collect();
    if eligible.is_empty() {
        let values: Vec<String> = candidates.iter().map(|c| c.value.to_string()).collect();
        return (
            None,
            Some(format!(
                "vram.expert_lend_after_rounds: neither value meets g3's inter-token latency threshold ({}): #781 then specifies not lending while a prompt is in the middle of its prefill",
                values.join(", ")
            )),
        );
    }
    let p99 = |c: &&Candidate| c.itl_p99_ms.unwrap_or(f64::INFINITY);
    let best = eligible.iter().map(p99).fold(f64::INFINITY, f64::min);
    let tied: Vec<&&Candidate> = eligible.iter().filter(|c| p99(c) == best).collect();
    let winner = if tied.len() == 1 {
        tied[0]
    } else {
        match tied.iter().max_by(|a, b| a.pooled_tok_s.unwrap_or(f64::NEG_INFINITY).total_cmp(&b.pooled_tok_s.unwrap_or(f64::NEG_INFINITY))) {
            Some(c) if c.pooled_tok_s.is_some() => c,
            _ => return (None, Some("vram.expert_lend_after_rounds: a tie on g3's inter-token latency p99 with no pooled decode to break it".to_string())),
        }
    };
    let others: Vec<String> = candidates
        .iter()
        .filter(|c| c.value != winner.value)
        .map(|c| format!("{:.2} ms at {}{}", c.itl_p99_ms.unwrap_or(f64::NAN), c.value, if c.itl_ok == Some(true) { "" } else { ", past the threshold" }))
        .collect();
    let how = if tied.len() > 1 {
        format!("a tie on the inter-token latency p99, {:.2} ms, broken by its pooled decode {:.1} tok/s", best, winner.pooled_tok_s.unwrap_or(f64::NAN))
    } else {
        format!("its g3 inter-token latency p99 {:.2} ms against {}", best, others.join(", "))
    };
    (Some(winner.value), Some(format!("vram.expert_lend_after_rounds: {} wins, {how} ({})", winner.value, verdicts(winner))))
}

/// The baseline comparison (#781: levers off against today's main): the off
/// arms of two records of one load, `base` the build without the levers and
/// `new` the ported build. Pooled decode within `within_pct` either way, the
/// greedy tokens and the VRAM plan lines identical.
pub fn compare(base: &Record, new: &Record, within_pct: f64) -> Result<Vec<Row>, String> {
    if base.load != new.load {
        return Err(format!("the records are of two loads, {} and {}", base.load.name(), new.load.name()));
    }
    let pooled = |r: &Record| r.mean(Leg::SmallCard, Arm::OFF, |v| v.small_card.as_ref().and_then(|f| f.pooled_decode_tok_s));
    let mut rows = vec![Row::ratio(
        "pooled decode, off".into(),
        format!("new within {within_pct}% of base"),
        "tok/s",
        pooled(base),
        pooled(new),
        |r| (r - 1.0).abs() * 100.0 <= within_pct,
    )];
    rows.push(Row::identity("greedy tokens, off".into(), same_tokens(base.capture(Arm::OFF), new.capture(Arm::OFF))));
    for leg in [Leg::SmallCard, Leg::G3] {
        fn offs<'r>(r: &'r Record, leg: Leg, side: &str) -> Vec<PlanOf<'r>> {
            r.visits.iter().filter(|v| v.leg == leg && v.arm == Arm::OFF).map(|v| (format!("{side} pass {}", v.pass), v.plan.as_ref(), v.budget_bytes)).collect()
        }
        let (b, n) = (offs(base, leg, "base"), offs(new, leg, "new"));
        if !b.is_empty() || !n.is_empty() {
            rows.push(Row::plan(format!("VRAM plan lines, off ({})", leg.name()), same_plans(b.into_iter().chain(n))));
        }
    }
    Ok(rows)
}

/// `expert-cache compare`'s text and exit code: the rows, each record's
/// voids and the flags; 1 when either record is void or the two cannot be
/// compared, 2 when a row is flagged, 0 otherwise.
pub fn comparison(base: &Record, new: &Record, within_pct: f64) -> (String, u8) {
    let rows = match compare(base, new, within_pct) {
        Ok(rows) => rows,
        Err(refusal) => return (format!("VOID: {refusal}\n"), 1),
    };
    let mut out = format!(
        "expert-cache compare {}: the off arms, base {} ({}) against new {} ({})\n\n",
        base.load.name(),
        base.server,
        base.version.as_deref().unwrap_or("version unknown"),
        new.server,
        new.version.as_deref().unwrap_or("version unknown")
    );
    out.push_str(&render_rows(&rows, ["base", "new"]));
    let voids: Vec<String> = [("base", base), ("new", new)]
        .iter()
        .flat_map(|(side, record)| record.all_voids().into_iter().map(move |v| format!("{side}: {v}")))
        .collect();
    let flags: Vec<String> = rows
        .iter()
        .filter(|row| row.ok == Some(false))
        .map(|row| format!("{}: {}", row.check, row.detail.clone().unwrap_or_else(|| format!("x{:.3}, the threshold {}", row.ratio.unwrap_or(f64::NAN), row.threshold))))
        .collect();
    for void in &voids {
        out.push_str(&format!("VOID: {void}\n"));
    }
    for flag in &flags {
        out.push_str(&format!("FLAG: {flag}\n"));
    }
    if voids.is_empty() && flags.is_empty() {
        out.push_str("no flag\n");
    }
    let code = if !voids.is_empty() {
        1
    } else if !flags.is_empty() {
        2
    } else {
        0
    };
    (out, code)
}

// ── the table ────────────────────────────────────────────────────────────

fn value(v: Option<f64>, unit: &str) -> String {
    match (v, unit) {
        (None, _) => "-".to_string(),
        (Some(v), "MB/token") => format!("{:.1} MB/token", v / 1e6),
        (Some(v), "ms") => format!("{v:.2} ms"),
        (Some(v), unit) => format!("{v:.1} {unit}"),
    }
}

/// The table: one line a row, then the flags.
pub fn render_rows(rows: &[Row], columns: [&str; 2]) -> String {
    let mut out = format!("{:<52} {:<24} {:>18} {:>18} {:>8}  verdict\n", "check", "threshold", columns[0], columns[1], "ratio");
    for row in rows {
        let verdict = match row.ok {
            Some(true) => "ok".to_string(),
            Some(false) => "FLAG".to_string(),
            None => "not measured".to_string(),
        };
        let ratio = row.ratio.map_or("-".to_string(), |r| format!("{r:.3}"));
        let detail = row.detail.as_ref().map_or(String::new(), |d| format!("  ({d})"));
        out.push_str(&format!(
            "{:<52} {:<24} {:>18} {:>18} {:>8}  {verdict}{detail}\n",
            row.check,
            row.threshold,
            value(row.off, row.unit),
            value(row.on, row.unit),
            ratio
        ));
    }
    out
}

/// What the command prints: the run, the table, the winner, the lever fields
/// measured, the flags and the voids.
pub fn render(record: &Record, verdict: &Verdict) -> String {
    let mut out = format!(
        "expert-cache {}{}: {} pass{} (a launch each), each figure the mean of its arm's passes; {} ({})\n\n",
        record.load.name(),
        if record.off_only { ", the off arm alone" } else { "" },
        record.passes,
        if record.passes == 1 { "" } else { "es" },
        record.server,
        record.version.as_deref().unwrap_or("version unknown"),
    );
    if record.off_only {
        out.push_str("an off-only record: `ignis-bench expert-cache compare --base <its json> --new <the ported build's>` judges it\n");
    } else {
        out.push_str(&render_rows(&verdict.rows, ["off", "on"]));
    }
    if let Some(line) = &verdict.winner_line {
        out.push_str(&format!("\n{line}\n"));
    }
    out.push_str("\nlever fields measured (GET /v1/config):\n");
    let mut seen = Vec::new();
    for visit in &record.visits {
        if seen.contains(&visit.arm) {
            continue;
        }
        seen.push(visit.arm);
        let fields: Vec<String> = visit.levers.iter().map(|(k, v)| format!("{}={v}", k.trim_start_matches("vram."))).collect();
        let fields = if fields.is_empty() { "none (a build without the lever fields)".to_string() } else { fields.join(" ") };
        out.push_str(&format!("  {}: {fields}\n", visit.arm.label()));
    }
    for void in record.all_voids() {
        out.push_str(&format!("VOID: {void}\n"));
    }
    let flags = verdict.flags();
    for flag in &flags {
        out.push_str(&format!("FLAG: {flag}\n"));
    }
    if flags.is_empty() && record.all_voids().is_empty() {
        out.push_str("no flag\n");
    }
    out
}

/// The exit code: 1 void, 2 flagged, 0 ok.
pub fn exit_code(record: &Record, verdict: &Verdict) -> u8 {
    if !record.all_voids().is_empty() {
        1
    } else if !verdict.flags().is_empty() {
        2
    } else {
        0
    }
}

// ── the run ──────────────────────────────────────────────────────────────

/// small-card's cells as a visit runs them.
#[derive(Debug, Clone)]
pub struct SmallCardCells {
    /// The time-to-first-token cells, in prompt tokens.
    pub cells: Vec<u32>,
    pub samples: usize,
    pub decode_tokens: u32,
}

impl Default for SmallCardCells {
    fn default() -> Self {
        Self {
            cells: crate::small_card::DEFAULT_CELLS.to_vec(),
            samples: crate::small_card::DEFAULT_SAMPLES,
            decode_tokens: crate::small_card::DEFAULT_DECODE_TOKENS,
        }
    }
}

/// What a run measures and where it writes.
#[derive(Debug, Clone)]
pub struct Options {
    pub load: Load,
    /// Launches, each running every visit of its pass.
    pub passes: usize,
    /// The off arm alone (`--off-only`).
    pub off_only: bool,
    /// The on arm's `vram.expert_lend_after_rounds` values on the 32gb load.
    pub lend_after: Vec<u32>,
    pub thresholds: Thresholds,
    /// The record, and each visit's raw records under it.
    pub out: std::path::PathBuf,
    /// The server measured, as the record names it.
    pub server: String,
    /// The flags the launcher adds after the load's, as the record names them.
    pub server_args: Vec<String>,
    pub small_card: SmallCardCells,
    /// g3's cells; its label and session are each visit's.
    pub g3: crate::g3::G3Config,
    /// The greedy capture's output budget.
    pub capture_max_tokens: u32,
    /// How long a reload may take to serve again.
    pub reload_timeout: std::time::Duration,
}

/// A load that serves: its API and its metrics listener.
#[derive(Debug, Clone)]
pub struct Launched {
    pub base: String,
    pub metrics: String,
}

/// Starts a load and stops it: `ignis-server` ([`ServerLauncher`]), or a test's
/// fake. A start empties the config file the arms' patches write to.
pub trait Launcher {
    /// The load of `pass`, once it serves; its logs in `dir`.
    fn start(&mut self, pass: usize, dir: &std::path::Path) -> Result<Launched, String>;
    fn stop(&mut self);
}

/// What the cells read with: g3's prompt template, the capture's tokenizer
/// (the artifact's), small-card's card probe.
pub struct Tools<'a> {
    pub template: &'a dyn crate::ttft::PromptTemplate,
    pub tokenizer: &'a dyn crate::oracle::Tokenize,
    pub nvidia_smi: &'a dyn Fn() -> Result<String, String>,
}

const POLL: std::time::Duration = std::time::Duration::from_millis(200);

fn say(msg: &str) {
    eprintln!("{} expert-cache: {msg}", crate::time::utc_timestamp(crate::time::unix_now()));
}

/// The lever fields as `GET /v1/config` shows them, the loaded family's
/// section first.
fn read_levers(api: &crate::client::HttpEndpoint) -> Result<std::collections::BTreeMap<String, Value>, String> {
    let config = api.get_json("/v1/config")?;
    let view = crate::small_card::config_view(&config, None, FAMILY);
    Ok(LEVER_KEYS.iter().filter_map(|key| view.get(*key).map(|entry| (key.to_string(), entry.value.clone()))).collect())
}

/// Why the lever fields read back are not `arm`'s; `None` when they are, or
/// the build has none (the off arm alone runs on it).
fn not_the_arm(arm: Arm, levers: &std::collections::BTreeMap<String, Value>) -> Option<String> {
    if levers.is_empty() {
        return None;
    }
    let mut want = vec![("vram.expert_rebalance", json!(arm.on)), ("vram.expert_lend", json!(arm.on))];
    if let Some(n) = arm.lend_after_rounds {
        want.push(("vram.expert_lend_after_rounds", json!(n)));
    }
    let wrong: Vec<String> = want
        .into_iter()
        .filter(|(key, value)| levers.get(*key) != Some(value))
        .map(|(key, value)| format!("{key} {}, the {} arm needs {value}", levers.get(key).map_or("absent".to_string(), Value::to_string), arm.label()))
        .collect();
    (!wrong.is_empty()).then(|| format!("GET /v1/config after the switch shows {}", wrong.join("; ")))
}

/// Switch with `body`: `reload` once a `PATCH` answered 202 and the reloaded
/// model serves, `launch` for the first visit of a launch whose patch
/// changed nothing a reload would. Any other answer leaves the caches the
/// previous visit filled: an error.
fn switch(api: &crate::client::HttpEndpoint, body: Option<&Value>, first: bool, timeout: std::time::Duration) -> Result<SwitchedBy, String> {
    let status = match body {
        None => 200,
        Some(body) => api.patch_json("/v1/config", body).map_err(|e| format!("PATCH /v1/config {body}: {e}"))?.0,
    };
    if status != 202 {
        return if first {
            Ok(SwitchedBy::Launch)
        } else {
            Err(format!("PATCH /v1/config answered {status}, not a reload: the cells would meet the previous visit's caches"))
        };
    }
    let deadline = std::time::Instant::now() + timeout;
    loop {
        if let Ok(models) = api.get_json("/v1/models") {
            if models["status"] == "serving" {
                return match models.pointer("/last_switch/outcome").and_then(Value::as_str) {
                    Some("switched") => Ok(SwitchedBy::Reload),
                    Some(outcome) => Err(format!(
                        "the reload ended {outcome}: {}",
                        models.pointer("/last_switch/reason").and_then(Value::as_str).unwrap_or("no reason given")
                    )),
                    None => Err("the reload served again with no last_switch in GET /v1/models".to_string()),
                };
            }
        }
        if std::time::Instant::now() >= deadline {
            return Err(format!("the reload did not serve again within {} s", timeout.as_secs()));
        }
        std::thread::sleep(POLL);
    }
}

fn write_json(path: &std::path::Path, value: &impl Serialize) -> Result<(), String> {
    let json = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    std::fs::write(path, json + "\n").map_err(|e| format!("{}: {e}", path.display()))
}

/// The VRAM plan's lines at `metrics`' listener and the budget it was made
/// for; `None` when it reads no lines.
fn plan_at(metrics: &str) -> Option<(std::collections::BTreeMap<String, u64>, Option<u64>)> {
    let text = crate::client::HttpEndpoint::with_timeout(metrics, Some(std::time::Duration::from_secs(30))).get_text("/metrics").ok()?;
    let metrics = crate::small_card::Metrics::parse(&text);
    Some(metrics.vram_plan()).filter(|plan| !plan.is_empty()).map(|plan| (plan, metrics.vram_budget_bytes()))
}

/// What one visit needs beside its step.
struct Visiting<'a> {
    opts: &'a Options,
    tools: &'a Tools<'a>,
    api: &'a crate::client::HttpEndpoint,
    launched: &'a Launched,
    session: &'a str,
    /// The build shows the lever fields.
    levers: bool,
}

impl Visiting<'_> {
    fn visit(&self, step: &Step, first: bool, dir: &std::path::Path, rel: String, captures: &mut Vec<ArmCapture>, version: &mut Option<String>) -> Visit {
        let opts = self.opts;
        let mut visit = Visit {
            pass: step.pass,
            leg: step.leg,
            arm: step.arm,
            switched_by: None,
            levers: Default::default(),
            decode_lanes: None,
            plan: None,
            budget_bytes: None,
            small_card: None,
            g3: None,
            dir: rel,
            errors: Vec::new(),
        };
        if let Err(e) = std::fs::create_dir_all(dir) {
            visit.errors.push(format!("{}: {e}", dir.display()));
            return visit;
        }
        let lanes = opts.load.runs_g3().then(|| (step.leg == Leg::G3).then(|| crate::g3::lanes_needed(&opts.g3) as u32));
        let body = step.arm.patch(self.levers, lanes);
        say(&format!("pass {} {} {}: switch {}", step.pass, step.leg.name(), step.arm.label(), body.as_ref().map_or("(nothing to patch)".to_string(), Value::to_string)));
        match switch(self.api, body.as_ref(), first, opts.reload_timeout) {
            Ok(how) => visit.switched_by = Some(how),
            Err(e) => {
                visit.errors.push(e);
                return visit;
            }
        }
        match read_levers(self.api) {
            Ok(levers) => visit.levers = levers,
            Err(e) => {
                visit.errors.push(format!("GET /v1/config: {e}"));
                return visit;
            }
        }
        if let Some(why) = not_the_arm(step.arm, &visit.levers) {
            visit.errors.push(why);
            return visit;
        }
        visit.decode_lanes = self.api.get_json("/v1/models").ok().and_then(|m| m.pointer("/data/0/decode_lanes").and_then(Value::as_u64));
        match step.leg {
            Leg::SmallCard => self.small_card(step, dir, &mut visit, captures, version),
            Leg::G3 => self.g3(step, dir, &mut visit),
        }
        if visit.plan.is_none() {
            visit.errors.push("the metrics listener showed no VRAM plan lines: the plan's identity cannot be held".to_string());
        }
        visit
    }

    fn small_card(&self, step: &Step, dir: &std::path::Path, visit: &mut Visit, captures: &mut Vec<ArmCapture>, version: &mut Option<String>) {
        let cells = &self.opts.small_card;
        let report = crate::small_card::run(
            &crate::small_card::Options {
                endpoint: self.launched.base.clone(),
                metrics: crate::small_card::MetricsAt::Url(self.launched.metrics.clone()),
                cells: cells.cells.clone(),
                samples: cells.samples,
                decode_tokens: cells.decode_tokens,
            },
            self.tools.nvidia_smi,
        );
        if let Err(e) = write_json(&dir.join("small-card.json"), &report) {
            visit.errors.push(e);
        }
        let (figures, errors) = small_card_figures(&report);
        visit.errors.extend(errors);
        if !self.opts.off_only {
            if figures.decode_bytes_moved.is_none() {
                visit.errors.push("a decode set has no expert block: no bytes a token".to_string());
            } else if !figures.levers_reported {
                visit.errors.push("a decode set's expert block has no levers' series".to_string());
            }
        }
        visit.plan = report.plan.reserved_bytes_by_line.clone().filter(|plan| !plan.is_empty());
        visit.budget_bytes = report.plan.budget_bytes;
        if version.is_none() {
            version.clone_from(&report.server.version);
        }
        visit.small_card = Some(figures);
        if step.capture {
            let ep = crate::client::HttpEndpoint::new(&self.launched.base);
            let side = crate::equivalence::Side::SpecOff;
            match crate::equivalence::capture(&ep, self.tools.tokenizer, self.opts.capture_max_tokens, side, self.session) {
                Ok(capture) => {
                    let arm_capture = ArmCapture { arm: step.arm, canaries: capture.canaries };
                    if let Err(e) = write_json(&dir.join("capture.json"), &arm_capture) {
                        visit.errors.push(e);
                    }
                    captures.push(arm_capture);
                }
                Err(e) => visit.errors.push(format!("greedy capture: {e}")),
            }
        }
    }

    fn g3(&self, step: &Step, dir: &std::path::Path, visit: &mut Visit) {
        let cfg = crate::g3::G3Config {
            label: format!("expert-cache {} {}", self.opts.load.name(), step.arm.label()),
            session: self.session.to_string(),
            ..self.opts.g3.clone()
        };
        let ep = crate::client::HttpEndpoint::new(&self.launched.base);
        let record = crate::g3::measure(&ep, self.tools.template, MODEL_ID.to_string(), self.launched.base.clone(), &cfg);
        if let Err(e) = record.write(&dir.join("g3.json")) {
            visit.errors.push(e);
        }
        let (figures, errors) = g3_figures(&record);
        visit.errors.extend(errors);
        visit.g3 = Some(figures);
        (visit.plan, visit.budget_bytes) = plan_at(&self.launched.metrics).map_or((None, None), |(plan, budget)| (Some(plan), budget));
    }
}

/// A visit's directory under its pass's.
fn visit_dir(index: usize, step: &Step) -> String {
    let arm = match (step.arm.on, step.arm.lend_after_rounds) {
        (false, _) => "off".to_string(),
        (true, None) => "on".to_string(),
        (true, Some(n)) => format!("on-lend-after-{n}"),
    };
    format!("{:02}-{}-{arm}", index + 1, step.leg.name())
}

/// Run every pass: a launch, each visit's arm switched by a reload and read
/// back, its cells, then the load stopped. The record is written to
/// `<out>/expert-cache.json` after every visit and at the end.
pub fn run(opts: &Options, launcher: &mut dyn Launcher, tools: &Tools<'_>) -> Record {
    let session = crate::time::new_session_id();
    let mut record = Record {
        schema: SCHEMA.to_string(),
        load: opts.load,
        off_only: opts.off_only,
        server: opts.server.clone(),
        version: None,
        server_args: opts.server_args.clone(),
        started_at: crate::time::utc_timestamp(crate::time::unix_now()),
        finished_at: String::new(),
        passes: opts.passes,
        thresholds: opts.thresholds,
        visits: Vec::new(),
        captures: Vec::new(),
        voids: Vec::new(),
    };
    let path = opts.out.join("expert-cache.json");
    let save = |record: &Record| {
        if let Err(e) = record.to_json().and_then(|json| std::fs::write(&path, json).map_err(|e| format!("{}: {e}", path.display()))) {
            say(&format!("could not write the record: {e}"));
        }
    };
    if let Err(e) = std::fs::create_dir_all(&opts.out) {
        record.voids.push(format!("{}: {e}", opts.out.display()));
        return record;
    }
    'passes: for steps in plan(opts.load, opts.passes, opts.off_only, &opts.lend_after) {
        let Some(pass) = steps.first().map(|step| step.pass) else { continue };
        let pass_dir = opts.out.join(format!("pass-{pass}"));
        if let Err(e) = std::fs::create_dir_all(&pass_dir) {
            record.voids.push(format!("{}: {e}", pass_dir.display()));
            break;
        }
        say(&format!("pass {pass}: launch the {} load", opts.load.name()));
        let launched = match launcher.start(pass, &pass_dir) {
            Ok(launched) => launched,
            Err(e) => {
                record.voids.push(format!("pass {pass}: the load did not serve: {e}"));
                break;
            }
        };
        let api = crate::client::HttpEndpoint::with_timeout(&launched.base, Some(std::time::Duration::from_secs(60)));
        let levers = match read_levers(&api) {
            Ok(levers) => !levers.is_empty(),
            Err(e) => {
                record.voids.push(format!("pass {pass}: GET /v1/config: {e}"));
                launcher.stop();
                break;
            }
        };
        if !levers && !opts.off_only {
            record.voids.push(format!(
                "pass {pass}: GET /v1/config shows no lever fields: a build without the levers runs the off arm alone (--off-only)"
            ));
            launcher.stop();
            break 'passes;
        }
        let visiting = Visiting { opts, tools, api: &api, launched: &launched, session: &session, levers };
        for (index, step) in steps.iter().enumerate() {
            let rel = format!("pass-{pass}/{}", visit_dir(index, step));
            let visit = visiting.visit(step, index == 0, &opts.out.join(&rel), rel, &mut record.captures, &mut record.version);
            for e in &visit.errors {
                say(&format!("pass {pass} {} {}: VOID: {e}", step.leg.name(), step.arm.label()));
            }
            record.visits.push(visit);
            save(&record);
        }
        launcher.stop();
    }
    record.finished_at = crate::time::utc_timestamp(crate::time::unix_now());
    save(&record);
    record
}

// ── ignis-server ─────────────────────────────────────────────────────────

/// The server as the record names it: its file name and the start of its
/// sha256.
pub fn server_identity(exe: &std::path::Path) -> Result<String, String> {
    let sha = crate::round_arms::sha256_file(exe)?;
    let name = exe.file_name().map_or_else(|| exe.display().to_string(), |n| n.to_string_lossy().into_owned());
    Ok(format!("{name} sha256 {}", &sha[..12]))
}

/// `ignis-server` launched on the load, the real [`Launcher`]: its config
/// file emptied before each start, no `IGNIS_` variable handed down, its
/// logs in the pass's directory.
pub struct ServerLauncher {
    pub exe: std::path::PathBuf,
    pub artifact: std::path::PathBuf,
    /// The id the artifact is served under.
    pub model_id: &'static str,
    /// The flags of the load.
    pub load_args: Vec<String>,
    /// The config file the arms' patches write to.
    pub config: std::path::PathBuf,
    pub port: u16,
    pub metrics_port: u16,
    /// Added after the load's flags (`--server-arg`).
    pub extra: Vec<String>,
    pub ready_timeout: std::time::Duration,
    /// The `IGNIS_` variables the server is given, every other one taken out.
    pub env: Vec<(String, String)>,
    child: Option<std::process::Child>,
}

impl ServerLauncher {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        exe: std::path::PathBuf,
        artifact: std::path::PathBuf,
        load: Load,
        config: std::path::PathBuf,
        port: u16,
        metrics_port: u16,
        extra: Vec<String>,
        ready_timeout: std::time::Duration,
    ) -> Self {
        let mut launcher = Self::of_model(MODEL_ID, exe, artifact, config, port, metrics_port, extra, ready_timeout);
        launcher.load_args = load.launch_args();
        launcher
    }

    /// The launcher of another model's artifact, its load's flags to be set.
    #[allow(clippy::too_many_arguments)]
    pub fn of_model(
        model_id: &'static str,
        exe: std::path::PathBuf,
        artifact: std::path::PathBuf,
        config: std::path::PathBuf,
        port: u16,
        metrics_port: u16,
        extra: Vec<String>,
        ready_timeout: std::time::Duration,
    ) -> Self {
        Self { exe, artifact, model_id, load_args: Vec::new(), config, port, metrics_port, extra, ready_timeout, env: Vec::new(), child: None }
    }

    /// The command line: the config file, the listeners, the bench's own
    /// settings (no UI, no idle unload, no loop guard), the model, the load's
    /// flags, then `extra`.
    pub fn args(&self) -> Vec<String> {
        let mut args: Vec<String> = [
            "--config",
            &self.config.display().to_string(),
            "--server-bind",
            &format!("127.0.0.1:{}", self.port),
            "--server-metrics-bind",
            &format!("127.0.0.1:{}", self.metrics_port),
            "--server-ui",
            "false",
            "--model-idle-unload",
            "0",
            "--model-loop-guard",
            "off",
            "--model-id",
            self.model_id,
            "--model-artifact",
            &self.artifact.display().to_string(),
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        args.extend(self.load_args.iter().cloned());
        args.extend(self.extra.iter().cloned());
        args
    }

    fn base(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    fn ports_free(&self) -> bool {
        crate::round_arms::port_free(self.port) && crate::round_arms::port_free(self.metrics_port)
    }
}

impl Launcher for ServerLauncher {
    fn start(&mut self, _pass: usize, dir: &std::path::Path) -> Result<Launched, String> {
        use std::process::{Command, Stdio};
        let others = crate::round_arms::gpu_processes(&crate::round_arms::tasklist());
        if !others.is_empty() {
            return Err(format!("another GPU process runs ({}): nothing started", others.join(", ")));
        }
        let waited = std::time::Instant::now();
        while !self.ports_free() {
            if waited.elapsed() > std::time::Duration::from_secs(60) {
                return Err(format!("port {} or {} is taken: nothing started", self.port, self.metrics_port));
            }
            std::thread::sleep(std::time::Duration::from_secs(1));
        }
        std::fs::write(&self.config, "").map_err(|e| format!("{}: {e}", self.config.display()))?;
        let args = self.args();
        let mut cmd = Command::new(&self.exe);
        cmd.args(&args).current_dir(dir).stdin(Stdio::null());
        for (key, _) in crate::round_arms::ignis_vars() {
            cmd.env_remove(&key);
        }
        cmd.envs(self.env.iter().map(|(key, value)| (key, value)));
        let env: String = self.env.iter().map(|(key, value)| format!("{key}={value} ")).collect();
        std::fs::write(dir.join("command.txt"), format!("{env}{} {}\n", self.exe.display(), args.join(" "))).map_err(|e| e.to_string())?;
        let log = dir.join("server.log");
        cmd.stdout(std::fs::File::create(&log).map_err(|e| format!("{}: {e}", log.display()))?);
        cmd.stderr(std::fs::File::create(dir.join("server.log.err")).map_err(|e| e.to_string())?);
        self.child = Some(cmd.spawn().map_err(|e| format!("start {}: {e}", self.exe.display()))?);
        let probe = crate::client::HttpEndpoint::with_timeout(self.base(), Some(std::time::Duration::from_secs(5)));
        let started = std::time::Instant::now();
        loop {
            if let Ok(models) = probe.get_json("/v1/models") {
                if models["status"] == "serving" && models.pointer("/data/0/id").is_some() {
                    say(&format!("the load serves after {} s", started.elapsed().as_secs()));
                    return Ok(Launched { base: self.base(), metrics: format!("http://127.0.0.1:{}", self.metrics_port) });
                }
            }
            if let Some(status) = self.child.as_mut().and_then(|c| c.try_wait().ok().flatten()) {
                self.child = None;
                return Err(format!("the server exited ({status}) before it served: see {}", log.display()));
            }
            if started.elapsed() > self.ready_timeout {
                self.stop();
                return Err(format!("the load did not serve within {} s: see {}", self.ready_timeout.as_secs(), log.display()));
            }
            std::thread::sleep(std::time::Duration::from_secs(1));
        }
    }

    fn stop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        let waited = std::time::Instant::now();
        while !self.ports_free() && waited.elapsed() < std::time::Duration::from_secs(30) {
            std::thread::sleep(std::time::Duration::from_millis(500));
        }
    }
}

impl Drop for ServerLauncher {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
        args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(String::as_str)
    }

    #[test]
    fn the_16gb_load_is_526s_settings_at_a_16_gb_budget() {
        let args = Load::Gb16.launch_args();
        let want = [
            ("--profile", "none"),
            ("--vram-budget-bytes", "15753940042"),
            ("--model-max-context", "131072"),
            ("--model-prefill-chunk", "2048"),
            ("--model-prefill-chunk-solo", "2048"),
            ("--vram-kv-pool-bytes", "130Ktok"),
            ("--vram-allow-expert-cache-below-floor", "true"),
            ("--spec-decode-lanes", "1"),
            ("--spec-backend", "off"),
        ];
        for (name, value) in want {
            assert_eq!(flag(&args, name), Some(value), "{name}: {args:?}");
        }
        // 14.672 GiB
        assert_eq!((BUDGET_16GB_BYTES as f64 / (1u64 << 30) as f64 * 1000.0).round(), 14_672.0);
    }

    #[test]
    fn the_32gb_load_is_the_profile_with_mtp_at_two_drafts_and_no_lanes_named() {
        let args = Load::Gb32.launch_args();
        assert_eq!(flag(&args, "--profile"), Some("rtx5090"));
        assert_eq!(flag(&args, "--spec-backend"), Some("mtp"));
        assert_eq!(flag(&args, "--spec-draft-tokens"), Some("2"));
        assert!(args.iter().all(|a| !a.contains("lanes")), "the g3 leg patches the lanes: {args:?}");
    }

    #[test]
    fn a_launch_names_its_config_file_listeners_and_model_then_the_load_then_the_extra_flags() {
        let launcher = ServerLauncher::new(
            "ignis-server.exe".into(),
            "models/fn.ninfer".into(),
            Load::Gb16,
            "out/config.yaml".into(),
            18787,
            19787,
            vec!["--model-host-margin-bytes".into(), "1G".into()],
            std::time::Duration::from_secs(900),
        );
        let args = launcher.args();
        assert_eq!(flag(&args, "--config"), Some("out/config.yaml"));
        assert_eq!(flag(&args, "--server-bind"), Some("127.0.0.1:18787"));
        assert_eq!(flag(&args, "--server-metrics-bind"), Some("127.0.0.1:19787"));
        assert_eq!(flag(&args, "--model-id"), Some("qwen3.8-flash-next"));
        assert_eq!(flag(&args, "--model-artifact"), Some("models/fn.ninfer"));
        assert_eq!(flag(&args, "--model-idle-unload"), Some("0"));
        let load = Load::Gb16.launch_args();
        let at = args.iter().position(|a| a == "--profile").unwrap();
        assert_eq!(args[at..at + load.len()], load[..], "the load's flags, in order");
        assert_eq!(args[args.len() - 2..], ["--model-host-margin-bytes".to_string(), "1G".into()], "the extra flags last");
    }

    #[test]
    fn no_load_names_a_lever_on_its_command_line() {
        for load in [Load::Gb16, Load::Gb32] {
            assert!(load.launch_args().iter().all(|a| !a.contains("expert-lend") && !a.contains("expert-rebalance")), "{load:?}");
        }
    }

    #[test]
    fn off_turns_both_levers_off_and_on_gives_them_their_defaults() {
        assert_eq!(
            Arm::OFF.patch(true, None),
            Some(json!({ "vram": { "expert_rebalance": false, "expert_lend": false, "expert_lend_after_rounds": null } }))
        );
        assert_eq!(
            Arm::ON.patch(true, None),
            Some(json!({ "vram": { "expert_rebalance": null, "expert_lend": null, "expert_lend_after_rounds": null } }))
        );
        assert_eq!(Arm::on_after(16).patch(true, None).unwrap()["vram"]["expert_lend_after_rounds"], 16);
    }

    #[test]
    fn the_g3_leg_patches_the_familys_lanes_and_small_card_gives_them_back() {
        let g3 = Arm::OFF.patch(true, Some(Some(5))).unwrap();
        assert_eq!(g3["spec"], json!({ "qwen38flashnext": { "decode_lanes": 5 } }));
        let back = Arm::on_after(0).patch(true, Some(None)).unwrap();
        assert_eq!(back["spec"], json!({ "qwen38flashnext": { "decode_lanes": null } }));
    }

    #[test]
    fn a_build_without_levers_is_patched_only_for_its_lanes() {
        assert_eq!(Arm::OFF.patch(false, None), None, "nothing to patch");
        assert_eq!(Arm::OFF.patch(false, Some(Some(5))), Some(json!({ "spec": { "qwen38flashnext": { "decode_lanes": 5 } } })));
    }

    fn shape(steps: &[Step]) -> Vec<(Leg, String, bool)> {
        steps.iter().map(|s| (s.leg, s.arm.label(), s.capture)).collect()
    }

    #[test]
    fn the_16gb_plan_is_a_launch_a_pass_off_then_on_and_the_reverse() {
        let plan = plan(Load::Gb16, 2, false, &LEND_AFTER_VALUES);
        assert_eq!(plan.len(), 2, "one launch a pass");
        let sc = Leg::SmallCard;
        assert_eq!(shape(&plan[0]), vec![(sc, "off".into(), true), (sc, "on".into(), true)]);
        assert_eq!(shape(&plan[1]), vec![(sc, "on".into(), false), (sc, "off".into(), false)]);
        assert!(plan.iter().enumerate().all(|(i, steps)| steps.iter().all(|s| s.pass == i + 1)));
    }

    #[test]
    fn the_32gb_plan_runs_both_legs_at_off_and_each_lend_after_value() {
        let plan = plan(Load::Gb32, 2, false, &LEND_AFTER_VALUES);
        let (sc, g3) = (Leg::SmallCard, Leg::G3);
        let first = vec![
            (sc, "off".to_string(), true),
            (sc, "on, lend after 0".into(), true),
            (sc, "on, lend after 16".into(), true),
            (g3, "off".into(), false),
            (g3, "on, lend after 0".into(), false),
            (g3, "on, lend after 16".into(), false),
        ];
        assert_eq!(shape(&plan[0]), first);
        let second: Vec<_> = first.iter().rev().map(|(leg, arm, _)| (*leg, arm.clone(), false)).collect();
        assert_eq!(shape(&plan[1]), second);
    }

    #[test]
    fn the_off_only_plan_runs_the_off_arm_alone_a_launch_a_pass() {
        let plan16 = plan(Load::Gb16, 2, true, &LEND_AFTER_VALUES);
        assert_eq!(plan16.iter().map(|steps| shape(steps)).collect::<Vec<_>>(), vec![
            vec![(Leg::SmallCard, "off".to_string(), true)],
            vec![(Leg::SmallCard, "off".to_string(), false)],
        ]);
        let plan32 = plan(Load::Gb32, 1, true, &LEND_AFTER_VALUES);
        assert_eq!(shape(&plan32[0]), vec![(Leg::SmallCard, "off".to_string(), true), (Leg::G3, "off".to_string(), false)]);
    }

    // ── the verdict, on records made up here ──

    fn plan_lines(kv: u64) -> std::collections::BTreeMap<String, u64> {
        [("weights".to_string(), 9_000_000_000u64), ("kv_pool".to_string(), kv), ("prefill_staging".to_string(), 1_570_000_000)].into()
    }

    /// A small-card visit: pooled decode, bytes a token, the two TTFTs.
    fn sc(pass: usize, arm: Arm, pooled: f64, bytes: f64, ttft: [f64; 2]) -> Visit {
        Visit {
            pass,
            leg: Leg::SmallCard,
            arm,
            switched_by: Some(SwitchedBy::Reload),
            levers: Default::default(),
            decode_lanes: Some(1),
            plan: Some(plan_lines(4_000_000_000)),
            budget_bytes: Some(15_753_940_042),
            small_card: Some(SmallCardFigures {
                pooled_decode_tok_s: Some(pooled),
                decode_tokens: 1000,
                decode_bytes_moved: Some((bytes * 1000.0) as u64),
                bytes_per_token: Some(bytes),
                ttft_ms: [(8192, ttft[0]), (65536, ttft[1])].into(),
                levers_reported: true,
            }),
            g3: None,
            dir: String::new(),
            errors: Vec::new(),
        }
    }

    fn g3(pass: usize, arm: Arm, c1: f64, c4: f64, p99: f64) -> Visit {
        Visit {
            leg: Leg::G3,
            small_card: None,
            g3: Some(G3Figures { c1_tok_s: Some(c1), c4_tok_s: Some(c4), itl_p99_ms: Some(p99) }),
            decode_lanes: Some(5),
            ..sc(pass, arm, 0.0, 0.0, [0.0; 2])
        }
    }

    fn capture(arm: Arm, tokens: &[u32]) -> ArmCapture {
        ArmCapture {
            arm,
            canaries: vec![
                crate::equivalence::CanaryCapture { id: "a".into(), text: String::new(), tokens: vec![1, 2, 3] },
                crate::equivalence::CanaryCapture { id: "b".into(), text: String::new(), tokens: tokens.to_vec() },
            ],
        }
    }

    fn record(load: Load, visits: Vec<Visit>, captures: Vec<ArmCapture>) -> Record {
        Record {
            schema: SCHEMA.into(),
            load,
            off_only: false,
            server: "ignis-server.exe 0123456789ab".into(),
            version: Some("0.11.3".into()),
            server_args: Vec::new(),
            started_at: "2026-12-03T00:00:00Z".into(),
            finished_at: "2026-12-03T01:00:00Z".into(),
            passes: 2,
            thresholds: Thresholds::default(),
            visits,
            captures,
            voids: Vec::new(),
        }
    }

    /// #781's research figures at 16 GB: 53.6 against 61.1 tok/s, 199 against
    /// 161 MB a token; the TTFTs within a percent.
    fn good_16gb() -> Record {
        record(
            Load::Gb16,
            vec![
                sc(1, Arm::OFF, 53.0, 199e6, [740.0, 21_000.0]),
                sc(1, Arm::ON, 61.0, 160e6, [745.0, 21_100.0]),
                sc(2, Arm::ON, 61.2, 162e6, [742.0, 21_050.0]),
                sc(2, Arm::OFF, 54.2, 199e6, [738.0, 20_950.0]),
            ],
            vec![capture(Arm::OFF, &[4, 5]), capture(Arm::ON, &[4, 5])],
        )
    }

    fn row<'a>(verdict: &'a Verdict, check: &str) -> &'a Row {
        verdict.rows.iter().find(|r| r.check == check).unwrap_or_else(|| panic!("no row {check}: {:#?}", verdict.rows))
    }

    #[test]
    fn a_16gb_run_at_the_research_figures_flags_nothing() {
        let verdict = verdict(&good_16gb());
        let checks: Vec<&str> = verdict.rows.iter().map(|r| r.check.as_str()).collect();
        assert_eq!(checks, [
            "greedy tokens, on vs off",
            "VRAM plan lines, on vs off (small-card)",
            "16 GB decode bytes per token",
            "16 GB pooled decode",
            "time to first token at 8K",
            "time to first token at 64K",
        ]);
        assert!(verdict.rows.iter().all(|r| r.ok == Some(true)), "{:#?}", verdict.rows);
        assert!(verdict.flags().is_empty());
        assert_eq!(verdict.winner_line, None, "no g3 leg at 16 GB");
        let pooled = row(&verdict, "16 GB pooled decode");
        assert_eq!((pooled.off, pooled.on), (Some(53.6), Some(61.1)), "each arm's mean of its two passes");
        let bytes = row(&verdict, "16 GB decode bytes per token");
        assert!((bytes.ratio.unwrap() - 161.0 / 199.0).abs() < 1e-9);
    }

    #[test]
    fn the_verdict_judges_the_mean_of_the_two_passes() {
        // pass 1 alone would pass (63 / 54 = 1.17), pass 2 alone fail (55 / 54);
        // the means, 59 against 54, are x1.093: at least 1.08
        let mut run = good_16gb();
        for v in &mut run.visits {
            let f = v.small_card.as_mut().unwrap();
            f.pooled_decode_tok_s = Some(match (v.arm.on, v.pass) {
                (false, _) => 54.0,
                (true, 1) => 63.0,
                (true, _) => 55.0,
            });
        }
        assert_eq!(row(&verdict(&run), "16 GB pooled decode").ok, Some(true));
        // 58 against 54 is x1.074: flagged
        run.visits[2].small_card.as_mut().unwrap().pooled_decode_tok_s = Some(53.0);
        let v = verdict(&run);
        assert_eq!(row(&v, "16 GB pooled decode").ok, Some(false));
        assert_eq!(v.flags().len(), 1);
        assert!(v.flags()[0].starts_with("16 GB pooled decode: on 58.0 tok/s against off 54.0 tok/s"), "{:?}", v.flags());
    }

    #[test]
    fn bytes_a_token_past_085_times_off_is_flagged_and_the_threshold_is_the_records() {
        let mut run = good_16gb();
        for v in run.visits.iter_mut().filter(|v| v.arm.on) {
            v.small_card.as_mut().unwrap().bytes_per_token = Some(172e6);
        }
        assert_eq!(row(&verdict(&run), "16 GB decode bytes per token").ok, Some(false), "172 / 199 = 0.864");
        run.thresholds.bytes_per_token_max = 0.87;
        assert_eq!(row(&verdict(&run), "16 GB decode bytes per token").ok, Some(true), "a flag moves the threshold");
    }

    #[test]
    fn the_time_to_first_token_is_held_within_3_percent_either_way() {
        let mut run = good_16gb();
        let set = |run: &mut Record, ms: f64| {
            for v in run.visits.iter_mut().filter(|v| v.arm.on) {
                v.small_card.as_mut().unwrap().ttft_ms.insert(8192, ms);
            }
        };
        set(&mut run, 739.0 * 1.029);
        assert_eq!(row(&verdict(&run), "time to first token at 8K").ok, Some(true));
        set(&mut run, 739.0 * 0.965);
        assert_eq!(row(&verdict(&run), "time to first token at 8K").ok, Some(false), "faster by 3.5% is outside too");
    }

    #[test]
    fn a_greedy_token_or_a_plan_line_that_differs_is_flagged_by_name() {
        let mut run = good_16gb();
        run.captures[1] = capture(Arm::ON, &[4, 6]);
        run.visits[1].plan = Some(plan_lines(4_100_000_000));
        let flags = verdict(&run).flags();
        assert_eq!(flags.len(), 2, "{flags:?}");
        assert_eq!(flags[0], "greedy tokens, on vs off: canary b differs at token 1");
        assert!(flags[1].starts_with("VRAM plan lines, on vs off (small-card): line kv_pool: 4000000000 bytes at pass 1 off, 4100000000 bytes at pass 1 on"), "{flags:?}");
    }

    /// `plan_lines` with an expert cache, made for `budget`.
    fn replanned(visit: &mut Visit, budget: u64, expert_cache: u64) {
        let mut plan = plan_lines(4_000_000_000);
        plan.insert("expert_cache".into(), expert_cache);
        visit.plan = Some(plan);
        visit.budget_bytes = Some(budget);
    }

    #[test]
    fn equal_budgets_and_identical_lines_hold_with_no_note() {
        let mut run = good_16gb();
        for v in &mut run.visits {
            replanned(v, 30_443_679_744, 8_000_000_000);
        }
        let verdict = verdict(&run);
        let plan = row(&verdict, "VRAM plan lines, on vs off (small-card)");
        assert_eq!((plan.ok, plan.detail.as_deref()), (Some(true), None));
    }

    #[test]
    fn a_budget_that_moved_is_held_when_the_expert_cache_takes_the_difference_and_says_so() {
        let mut run = good_16gb();
        for v in &mut run.visits {
            replanned(v, 30_443_679_744, 8_000_000_000);
        }
        replanned(&mut run.visits[1], 30_431_096_832, 8_000_000_000 - 12_582_912);
        let verdict = verdict(&run);
        let plan = row(&verdict, "VRAM plan lines, on vs off (small-card)");
        assert_eq!(plan.ok, Some(true), "{plan:?}");
        assert_eq!(
            plan.detail.as_deref(),
            Some("budget moved by -12582912 bytes between pass 1 off and pass 1 on, absorbed by expert_cache")
        );
        assert!(verdict.flags().is_empty());
    }

    #[test]
    fn a_budget_that_moved_with_another_line_moved_too_is_flagged_by_that_line() {
        let mut run = good_16gb();
        for v in &mut run.visits {
            replanned(v, 30_443_679_744, 8_000_000_000);
        }
        replanned(&mut run.visits[1], 30_431_096_832, 8_000_000_000 - 12_582_912);
        run.visits[1].plan.as_mut().unwrap().insert("kv_pool".into(), 4_100_000_000);
        let flags = verdict(&run).flags();
        assert_eq!(flags.len(), 1, "{flags:?}");
        assert!(flags[0].starts_with("VRAM plan lines, on vs off (small-card): line kv_pool: 4000000000 bytes at pass 1 off, 4100000000 bytes at pass 1 on"), "{flags:?}");
        // and the expert cache moving by something else than the budget does
        let mut run = good_16gb();
        for v in &mut run.visits {
            replanned(v, 30_443_679_744, 8_000_000_000);
        }
        replanned(&mut run.visits[1], 30_431_096_832, 8_000_000_000 - 1);
        let flags = verdict(&run).flags();
        assert!(flags[0].starts_with("VRAM plan lines, on vs off (small-card): line expert_cache:"), "{flags:?}");
        assert!(flags[0].contains("the budget moved by -12582912 bytes"), "{flags:?}");
    }

    #[test]
    fn the_baseline_comparison_holds_a_moved_budget_the_same_way() {
        let (mut base, mut new) = (good_16gb(), good_16gb());
        for v in &mut base.visits {
            replanned(v, 30_443_679_744, 8_000_000_000);
        }
        for v in &mut new.visits {
            replanned(v, 30_431_096_832, 8_000_000_000 - 12_582_912);
        }
        let rows = compare(&base, &new, 3.0).unwrap();
        let plan = rows.iter().find(|r| r.check == "VRAM plan lines, off (small-card)").unwrap();
        assert_eq!(plan.ok, Some(true), "{plan:?}");
    }

    #[test]
    fn a_missing_capture_is_not_measured_not_a_flag() {
        let mut run = good_16gb();
        run.captures.pop();
        let v = verdict(&run);
        assert_eq!(row(&v, "greedy tokens, on vs off").ok, None);
        assert!(v.flags().is_empty());
    }

    /// The 32gb load: small-card at off and each value, g3 at the same.
    fn good_32gb(p99: [f64; 2], pooled: [f64; 2]) -> Record {
        let (on0, on16) = (Arm::on_after(0), Arm::on_after(16));
        let mut visits = Vec::new();
        for pass in [1, 2] {
            visits.push(sc(pass, Arm::OFF, 120.0, 0.0, [500.0, 9_000.0]));
            visits.push(sc(pass, on0, pooled[0], 0.0, [502.0, 9_010.0]));
            visits.push(sc(pass, on16, pooled[1], 0.0, [501.0, 9_005.0]));
            visits.push(g3(pass, Arm::OFF, 100.0, 300.0, 40.0));
            visits.push(g3(pass, on0, 101.0, 305.0, p99[0]));
            visits.push(g3(pass, on16, 100.5, 303.0, p99[1]));
        }
        let captures = vec![capture(Arm::OFF, &[4]), capture(on0, &[4]), capture(on16, &[4])];
        record(Load::Gb32, visits, captures)
    }

    #[test]
    fn the_32gb_run_has_rows_for_each_lend_after_value_and_both_legs() {
        let v = verdict(&good_32gb([41.0, 42.0], [124.0, 125.0]));
        for check in [
            "greedy tokens, on vs off, on, lend after 0",
            "greedy tokens, on vs off, on, lend after 16",
            "VRAM plan lines, on vs off (small-card)",
            "VRAM plan lines, on vs off (g3)",
            "32 GB pooled decode, on, lend after 0",
            "32 GB pooled decode, on, lend after 16",
            "time to first token at 64K, on, lend after 16",
            "g3 inter-token latency p99, on, lend after 0",
            "g3 C=1 speed, on, lend after 16",
            "g3 C=4 speed, on, lend after 0",
        ] {
            assert_eq!(row(&v, check).ok, Some(true), "{check}");
        }
        assert!(v.rows.iter().all(|r| !r.check.starts_with("16 GB")));
        assert!(v.flags().is_empty(), "{:?}", v.flags());
    }

    #[test]
    fn the_lower_inter_token_latency_p99_wins() {
        let v = verdict(&good_32gb([43.0, 41.5], [126.0, 124.0]));
        assert_eq!(v.winner, Some(16));
        let line = v.winner_line.unwrap();
        assert!(line.starts_with("vram.expert_lend_after_rounds: 16 wins, its g3 inter-token latency p99 41.50 ms against 43.00 ms at 0"), "{line}");
        assert!(line.ends_with("(C=1 meets, C=4 meets)"), "{line}");
    }

    #[test]
    fn a_tie_goes_to_the_higher_pooled_decode() {
        let v = verdict(&good_32gb([42.0, 42.0], [124.0, 125.5]));
        assert_eq!(v.winner, Some(16));
        assert!(v.winner_line.unwrap().contains("a tie on the inter-token latency p99, 42.00 ms, broken by its pooled decode 125.5 tok/s"));
    }

    #[test]
    fn a_value_past_the_threshold_cannot_win_and_neither_is_said() {
        // off 40 ms: 1.10 x off is 44 ms
        let v = verdict(&good_32gb([45.0, 43.0], [124.0, 124.0]));
        assert_eq!(v.winner, Some(16), "0 misses the threshold");
        let v = verdict(&good_32gb([45.0, 46.0], [124.0, 124.0]));
        assert_eq!(v.winner, None);
        let line = v.winner_line.clone().unwrap();
        assert!(line.contains("neither value meets g3's inter-token latency threshold (0, 16)"), "{line}");
        assert!(line.contains("not lending while a prompt is in the middle of its prefill"), "{line}");
        assert_eq!(v.flags().len(), 2, "both p99 rows flag: {:?}", v.flags());
    }

    #[test]
    fn an_off_only_record_has_no_rows_and_no_winner() {
        let mut run = good_16gb();
        run.off_only = true;
        run.visits.retain(|v| !v.arm.on);
        run.captures.retain(|c| !c.arm.on);
        let v = verdict(&run);
        assert!(v.rows.is_empty() && v.winner_line.is_none());
        assert!(render(&run, &v).contains("an off-only record"));
        assert_eq!(exit_code(&run, &v), 0);
    }

    #[test]
    fn the_baseline_compares_the_off_arms_of_two_records() {
        let base = good_16gb();
        let mut new = good_16gb();
        for v in new.visits.iter_mut().filter(|v| !v.arm.on) {
            v.small_card.as_mut().unwrap().pooled_decode_tok_s = Some(53.6 * 0.975);
        }
        let rows = compare(&base, &new, DEFAULT_BASELINE_DECODE_PCT).unwrap();
        let checks: Vec<&str> = rows.iter().map(|r| r.check.as_str()).collect();
        assert_eq!(checks, ["pooled decode, off", "greedy tokens, off", "VRAM plan lines, off (small-card)"]);
        assert!(rows.iter().all(|r| r.ok == Some(true)), "2.5% slower is within 3%: {rows:#?}");
        for v in new.visits.iter_mut().filter(|v| !v.arm.on) {
            v.small_card.as_mut().unwrap().pooled_decode_tok_s = Some(53.6 * 1.04);
        }
        new.captures[0] = capture(Arm::OFF, &[9, 5]);
        new.visits[0].plan = Some(plan_lines(1));
        let rows = compare(&base, &new, DEFAULT_BASELINE_DECODE_PCT).unwrap();
        assert!(rows.iter().all(|r| r.ok == Some(false)), "4% faster is outside, and both identities differ: {rows:#?}");
        let other = good_32gb([41.0, 42.0], [124.0, 125.0]);
        assert!(compare(&base, &other, 3.0).unwrap_err().contains("two loads"));
    }

    #[test]
    fn the_comparison_flags_with_2_and_a_void_or_another_load_with_1() {
        let base = good_16gb();
        let (text, code) = comparison(&base, &good_16gb(), 3.0);
        assert_eq!(code, 0, "{text}");
        assert!(text.ends_with("no flag\n"), "{text}");
        let mut new = good_16gb();
        new.captures[0] = capture(Arm::OFF, &[4, 6]);
        let (text, code) = comparison(&base, &new, 3.0);
        assert_eq!(code, 2);
        assert!(text.contains("FLAG: greedy tokens, off: canary b differs at token 1"), "{text}");
        new.voids.push("pass 2: the load did not serve".into());
        let (text, code) = comparison(&base, &new, 3.0);
        assert_eq!(code, 1);
        assert!(text.contains("VOID: new: pass 2: the load did not serve"), "{text}");
        assert_eq!(comparison(&base, &good_32gb([41.0, 42.0], [124.0, 125.0]), 3.0).1, 1);
    }

    #[test]
    fn a_void_outranks_a_flag_in_the_exit_code_and_the_table_says_both() {
        let mut run = good_16gb();
        run.visits[1].small_card.as_mut().unwrap().pooled_decode_tok_s = Some(50.0);
        let v = verdict(&run);
        assert_eq!(exit_code(&run, &v), 2);
        run.visits[3].errors.push("ttft 65536: a void sample".into());
        assert_eq!(exit_code(&run, &v), 1);
        let text = render(&run, &v);
        assert!(text.contains("VOID: pass 2 small-card off: ttft 65536: a void sample"), "{text}");
        assert!(text.contains("FLAG: 16 GB pooled decode"), "{text}");
        assert!(text.contains("16 GB decode bytes per token") && text.contains("199.0 MB/token"), "{text}");
    }

    #[test]
    fn a_record_round_trips_through_its_json() {
        let run = good_32gb([41.0, 42.0], [124.0, 125.0]);
        let json = run.to_json().unwrap();
        let back: Record = serde_json::from_str(&json).unwrap();
        assert_eq!(back, run);
        // How an arm came into force is spelled as the bench guide names it.
        let value: Value = serde_json::from_str(&json).unwrap();
        assert_eq!(value["visits"][0]["switched_by"], "reload");
        let launch = serde_json::to_value(Some(SwitchedBy::Launch)).unwrap();
        assert_eq!(launch, "launch");
        assert_eq!(serde_json::to_value(None::<SwitchedBy>).unwrap(), Value::Null, "a switch that failed");
    }
}
