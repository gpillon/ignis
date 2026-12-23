//! `ignis-bench decisions` (GitHub #999, spec #997): the decisions' scenario,
//! played against a running server, and the table the rest of #997 is
//! measured with.
//!
//! **The scene.** Three sets, each question asked alone, one request at a
//! time, through `POST /v1/decide` as a caller asks it: the 144 authored
//! decisions as `choice` questions, the entailment set's twenty `noul` cases,
//! and the twin set, about 120 questions in pairs over a text or an image,
//! one evidence without the detail that decides the question and the same
//! evidence with it ([`sets`]). Each is asked under each value of
//! `undetermined` the run names (`off`, `hidden`, `answer`), written on the
//! request, and under each `reasoning_effort` it names: by default read
//! (`none`, which leaves the field out) and reasoned at
//! [`DEFAULT_REASONED_EFFORT`], the spec's table.
//!
//! **What the table reads**, for each effort and each value:
//!
//! - right answers: a settled question's answer (the `choice`, the `noul`'s
//!   larger of yes and no, the `score`'s most probable level, the number, the
//!   point inside its object, the box over it) against the one expected; an
//!   unsettled twin's undetermined share over the share line, and, under
//!   `answer`, the answer that gives no value;
//! - how the undetermined share separates the twins: its mean on the evidence
//!   lacking the detail and on the evidence with it, and the pairs whose share
//!   is over the line on the first and under it on the second;
//! - how often an answer at each level of confidence is right: the answer's
//!   `confidence`, the larger of a `noul`'s yes and no, the top level's share,
//!   or the product of the digits' probabilities of a constrained decode —
//!   times what "no value" left of the first step where it carries an
//!   `undetermined` share, and that share itself where it gave no value
//!   (GitHub #1001);
//! - a decision's time, client side, whole request, and its output tokens.
//!
//! **Knobs later tickets turn.** `--efforts` names the reasoned decision's
//! efforts (a server that refuses the field reads "not served");
//! `--orders both` asks every `choice` also with its options declared in the
//! reverse order and prints how much the order weighs; `--label` names the run,
//! such as the undetermined option's wording the server was started with,
//! which the table's head also reads back from `GET /v1/config`.
//!
//! **The study's knobs (GitHub #991).** `--temperatures` reads the readouts
//! again at each temperature from the shares served ([`Read::tempered`]), and
//! every run prints the temperature whose log loss is least; under `--orders
//! both` the order table also reads the two orders' average, measured and
//! never served; `--against` reads how far each answer moved from an earlier
//! run's ([`Report::compare`]); `--from` reads a saved run again with no
//! server ([`from_saved`]).
//!
//! **Pointing scenes and `locate` questions (GitHub #1021, spec #1017).**
//! Two sets beside the three, `--sets pointing,locate` (both by default),
//! asked once each, not under each `undetermined` and effort: a `point`
//! answered from the heads refuses its own `hidden` and a `locate` keeps its
//! own `found`. The pointing scenes are rectangles at four sizes, each asked
//! with no `method`, with the chain and with the heads; the `locate`
//! questions are logs, records and prose at several lengths, present and
//! absent. The table says, for each file, which method answered by size and
//! by kind, the heads' hits beside the chain's on the same scenes, `found` on
//! the absent questions, each refusal's code (any code the server gives: a
//! kind a file refuses reads refused, not an error) and the time of a
//! question. See [`probes`].
//!
//! **What is not a figure.** A question the server refuses by a code that
//! says it does not serve it (`undetermined_unnameable` for a constrained
//! decode under `hidden` or `answer` on a model whose tokenizer splits
//! `null`, `thinking_unsupported` for an effort on
//! a server without the reasoned decision, `heads_uncalibrated_after_reasoning`
//! for an effort on a head method or a vote the load's calibration does not
//! admit after a reasoning, an image on a load without
//! vision, a model that serves no decision) reads "not served". A question
//! the engine answers with an `error` is a wrong answer, counted apart.
//! Anything else, a request that fails or an answer of the wrong shape, voids
//! the run.
//!
//! Exit 0 ok, 1 a void scenario, 3 the model serves no decision.

pub mod probes;
pub mod sets;

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::client::HttpEndpoint;
use probes::{LocateCase, LocateOutcome, LocateRecord, LocateRow, PointAsk, PointOutcome, PointRecord, PointRow, Scene};
use sets::{Evidence, Expected, Item, Kind, Opt, Part, Question, Set, TwinOf, Which};

/// The route asked.
pub const DECIDE_PATH: &str = "/v1/decide";
/// The saved report's schema.
pub const SCHEMA: &str = "ignis-decisions/1";
/// The effort that leaves `reasoning_effort` out of the request.
pub const NO_EFFORT: &str = "none";
/// The effort the scenario reasons at beside [`NO_EFFORT`] unless told
/// otherwise: `medium`, which each served template rounds to its own default
/// (the 27B's `medium`, Qwen4-35B-A3B's `high`), the efforts the reasoned
/// decision was measured at (GitHub #1002).
pub const DEFAULT_REASONED_EFFORT: &str = "medium";
/// Where an unsettled twin's share reads as undetermined: GitHub #1000's rule
/// (over it on the evidence lacking the detail, under it on its twin).
pub const DEFAULT_SHARE_LINE: f64 = 0.5;
/// The overlap a `box` needs with its object to be right, as the GPU tests read it.
pub const DEFAULT_BOX_IOU: f64 = 0.5;
/// The confidence buckets' inner edges: below 0.5, to 0.7, to 0.9, to 0.99, and the rest.
pub const CONFIDENCE_EDGES: [f64; 4] = [0.5, 0.7, 0.9, 0.99];
/// Where the fitted temperature is looked for: the range
/// `model.decision_temperature` takes (GitHub #1004).
pub const FIT_RANGE: (f64, f64) = (0.1, 10.0);
/// How far in log-odds an answer moves from an earlier run's before
/// `--against` counts it as moved.
pub const DEFAULT_MOVE_LINE: f64 = 0.5;
/// A share served as 0 (below what an `f64` holds once a `noul`'s no is
/// taken from 1) is read as this when it is tempered or its log is taken.
pub const SHARE_FLOOR: f64 = 1e-16;
/// The codes by which a server says it does not serve what was asked: not a figure.
pub const NOT_SERVED: &[&str] = &[
    "undetermined_unnameable",
    "thinking_unsupported",
    "heads_uncalibrated_after_reasoning",
    "reasoning_effort_unsupported",
    "model_unsupported",
    "media_unsupported",
    "vision_disabled",
];

/// A value of `undetermined`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Setting {
    Off,
    Hidden,
    Answer,
}

impl Setting {
    pub const ALL: [Setting; 3] = [Setting::Off, Setting::Hidden, Setting::Answer];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Hidden => "hidden",
            Self::Answer => "answer",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|s| s.as_str() == name)
    }
}

/// The order a `choice`'s options are declared in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Orders {
    /// As the set declares them.
    Declared,
    /// As declared and reversed, each a request of its own.
    Both,
}

#[derive(Debug, Clone)]
pub struct Options {
    pub endpoint: String,
    /// The run's name in the table; `None`: the model's id.
    pub label: Option<String>,
    /// The server's tracked fixtures: `semif/`, `entailment/`, `twins/`.
    pub fixtures: PathBuf,
    pub sets: Vec<Set>,
    pub settings: Vec<Setting>,
    /// `reasoning_effort` values; [`NO_EFFORT`] leaves the field out.
    pub efforts: Vec<String>,
    pub orders: Orders,
    pub share_line: f64,
    pub box_iou: f64,
    /// The temperatures the readouts are read again at (GitHub #991), from
    /// the shares served; none by default.
    pub temperatures: Vec<f64>,
    /// An earlier run's saved report (`--out`) this run's answers are read
    /// against: how far each moved (GitHub #991).
    pub against: Option<PathBuf>,
    /// A saved report read again in place of a run, no server asked.
    pub from: Option<PathBuf>,
    /// How far an answer moves before `against` counts it as moved.
    pub move_line: f64,
}

impl Options {
    pub fn new(endpoint: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            label: None,
            fixtures: sets::default_fixtures(),
            sets: Set::ALL.to_vec(),
            settings: Setting::ALL.to_vec(),
            efforts: vec![NO_EFFORT.to_string(), DEFAULT_REASONED_EFFORT.to_string()],
            orders: Orders::Declared,
            share_line: DEFAULT_SHARE_LINE,
            box_iou: DEFAULT_BOX_IOU,
            temperatures: Vec::new(),
            against: None,
            from: None,
            move_line: DEFAULT_MOVE_LINE,
        }
    }
}

// ── the requests ─────────────────────────────────────────────────────────

fn quoted(text: &str) -> String {
    serde_json::to_string(text).expect("a string serializes")
}

/// `question` as a request's question, written out: a `choice`'s options in
/// their declared order, or reversed.
pub fn question_json(question: &Question, reversed: bool) -> String {
    let mut out = format!(r#"{{"type":"{}","instructions":{}"#, question.kind.as_str(), quoted(&question.instructions));
    match question.kind {
        Kind::Choice => {
            let mut options: Vec<&Opt> = question.options.iter().collect();
            if reversed {
                options.reverse();
            }
            let criteria: Vec<String> = options.iter().map(|o| format!("{}:{}", quoted(&o.id), quoted(&o.description))).collect();
            out.push_str(&format!(r#","criteria":{{{}}}"#, criteria.join(",")));
        }
        Kind::Score => out.push_str(&format!(r#","criteria":{}"#, Value::from(question.levels.clone()))),
        _ => {}
    }
    if let Some(criteria) = &question.criteria {
        out.push_str(&format!(r#","criteria":{criteria}"#));
    }
    if let Some(digits) = question.digits {
        out.push_str(&format!(r#","digits":{digits}"#));
    }
    out.push('}');
    out
}

/// The `/v1/decide` body that asks `item` under `setting` and `effort`, as
/// written: `json!` would sort a `choice`'s options, and their order is an
/// input.
pub fn request_body(item: &Item, setting: Setting, effort: &str, reversed: bool) -> String {
    request_body_under(item, Some(setting), effort, reversed)
}

/// [`request_body`], with `setting` written on the request or, `None`, left
/// out: the server's default `decide.undetermined` answers it.
pub fn request_body_under(item: &Item, setting: Option<Setting>, effort: &str, reversed: bool) -> String {
    let state = match &item.evidence {
        Evidence::Json(value) => value.to_string(),
        Evidence::Image(uri) => format!(r#"[{{"type":"image_url","image_url":{{"url":{}}}}}]"#, quoted(uri)),
    };
    let effort = match effort {
        NO_EFFORT => String::new(),
        effort => format!(r#","reasoning_effort":{}"#, quoted(effort)),
    };
    let setting = setting.map_or(String::new(), |setting| format!(r#","undetermined":"{}""#, setting.as_str()));
    format!(
        r#"{{"state":{state}{setting}{effort},"questions":{{{}:{}}}}}"#,
        quoted(item.question_id),
        question_json(&item.question, reversed),
    )
}

// ── the answers ──────────────────────────────────────────────────────────

/// What an answer gives, as a caller takes it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Given {
    Yes(bool),
    Option(String),
    Level(String),
    Number(f64),
    Point([f64; 2]),
    Box([f64; 4]),
}

/// One answer, read.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Read {
    /// `None`: no value, the undetermined option won.
    pub given: Option<Given>,
    /// The probability of the answer given ([module docs](self)).
    pub confidence: Option<f64>,
    /// The undetermined option's share, where the answer carries it.
    pub undetermined: Option<f64>,
    /// A readout's shares: a `choice`'s options by id, a `noul`'s `yes` and
    /// `no`, a `score`'s levels as written; with `undetermined` they make 1.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub probabilities: BTreeMap<String, f64>,
}

impl Read {
    /// The share this read gives `answer`: `None`, no value, is the
    /// undetermined option's. A constrained decode's other values have none.
    pub fn share_of(&self, answer: Option<&Given>) -> Option<f64> {
        match answer {
            None => self.undetermined,
            Some(Given::Yes(yes)) => self.probabilities.get(if *yes { "yes" } else { "no" }).copied(),
            Some(Given::Option(key) | Given::Level(key)) => self.probabilities.get(key).copied(),
            Some(_) => None,
        }
    }

    /// The share this read gives the answer `expected` names, `None` where
    /// it has none (a constrained decode, a twin lacking its detail under
    /// `off`).
    pub fn share_of_expected(&self, expected: &Expected) -> Option<f64> {
        match expected {
            Expected::Undetermined => self.share_of(None),
            Expected::Yes(yes) => self.share_of(Some(&Given::Yes(*yes))),
            Expected::Option(id) => self.share_of(Some(&Given::Option(id.clone()))),
            Expected::Level(level) => self.share_of(Some(&Given::Level(level.clone()))),
            Expected::Number(_) | Expected::Region(_) => None,
        }
    }

    /// This readout read at `temperature` (GitHub #991), as the server reads
    /// it there (`Readout::probabilities_at`): the served shares are the
    /// restricted softmax of the answer logits, so each share to the power
    /// 1/T, made to sum to 1 again, is the share at T, the undetermined
    /// option's with the rest. The answer never moves; its confidence does.
    /// At exactly 1, the read as served.
    pub fn tempered(&self, temperature: f64) -> Read {
        if temperature == 1.0 || self.probabilities.is_empty() {
            return self.clone();
        }
        let scaled = |p: f64| p.max(SHARE_FLOOR).ln() / temperature;
        let logs: Vec<f64> = self.probabilities.values().chain(self.undetermined.iter()).map(|&p| scaled(p)).collect();
        let highest = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let total = highest + logs.iter().map(|l| (l - highest).exp()).sum::<f64>().ln();
        let at = |p: f64| (scaled(p) - total).exp();
        let mut read = self.clone();
        read.probabilities.values_mut().for_each(|p| *p = at(*p));
        read.undetermined = self.undetermined.map(at);
        read.confidence = read.share_of(read.given.as_ref());
        read
    }
}

fn number(answer: &Value, key: &str) -> Result<f64, String> {
    answer[key].as_f64().ok_or_else(|| format!("no {key} in {answer}"))
}

/// The product of a run's digit probabilities, a scalar's sign among them.
fn chain_probability(answer: &Value) -> Option<f64> {
    let draws: Vec<&Value> = match &answer["digits"] {
        Value::Array(digits) => digits.iter().collect(),
        Value::Object(axes) => axes.values().filter_map(Value::as_array).flatten().collect(),
        _ => Vec::new(),
    };
    if draws.is_empty() {
        return answer.pointer("/region/share").and_then(Value::as_f64);
    }
    let digits: f64 = draws.iter().filter_map(|d| d["probability"].as_f64()).product();
    Some(digits * answer.pointer("/sign/probability").and_then(Value::as_f64).unwrap_or(1.0))
}

/// `answer`, a question of `kind`'s, as the table reads it.
pub fn read_answer(kind: Kind, answer: &Value) -> Result<Read, String> {
    let undetermined = answer["undetermined"].as_f64();
    let mut read = Read { undetermined, ..Read::default() };
    match kind {
        Kind::Noul => {
            let yes = number(answer, "noul")?;
            let no = (1.0 - yes - undetermined.unwrap_or(0.0)).max(0.0);
            read.given = Some(Given::Yes(yes > no));
            read.confidence = Some(yes.max(no));
            read.probabilities = BTreeMap::from([("yes".to_string(), yes), ("no".to_string(), no)]);
        }
        Kind::Choice => {
            let shares = answer["probabilities"].as_object().ok_or_else(|| format!("no probabilities in {answer}"))?;
            read.probabilities = shares.iter().filter_map(|(id, p)| Some((id.clone(), p.as_f64()?))).collect();
            read.given = match &answer["choice"] {
                Value::String(id) => Some(Given::Option(id.clone())),
                Value::Null => None,
                other => return Err(format!("a choice of {other}")),
            };
            read.confidence = Some(number(answer, "confidence")?);
        }
        Kind::Score => {
            let shares = answer["probabilities"].as_object().ok_or_else(|| format!("no probabilities in {answer}"))?;
            let (name, share) = shares
                .iter()
                .filter_map(|(name, p)| Some((name, p.as_f64()?)))
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .ok_or_else(|| format!("no level in {answer}"))?;
            let level = answer["legend"][name].as_str().unwrap_or(name);
            read.given = Some(Given::Level(level.to_string()));
            read.confidence = Some(share);
            read.probabilities = shares
                .iter()
                .filter_map(|(name, p)| Some((answer["legend"][name].as_str().unwrap_or(name).to_string(), p.as_f64()?)))
                .collect();
        }
        Kind::Number | Kind::Scalar => {
            let key = if kind == Kind::Number { "number" } else { "value" };
            read.given = answer[key].as_f64().map(Given::Number);
            read.confidence = constrained_confidence(&read, answer);
        }
        Kind::Point | Kind::Box => {
            let pixels = &answer["pixels"];
            let axes: &[&str] = if kind == Kind::Point { &["x", "y"] } else { &["x0", "y0", "x1", "y1"] };
            let values: Option<Vec<f64>> = axes.iter().map(|axis| pixels[*axis].as_f64()).collect();
            read.given = match values {
                Some(v) if kind == Kind::Point => Some(Given::Point([v[0], v[1]])),
                Some(v) => Some(Given::Box([v[0], v[1], v[2], v[3]])),
                None => None,
            };
            read.confidence = constrained_confidence(&read, answer);
        }
    }
    Ok(read)
}

/// A constrained decode's confidence (GitHub #1001): with no value — `null`,
/// "no value" drawn — its `undetermined` share; with one, the digits' chain,
/// whose probabilities are shares of the digits alone, times what "no value"
/// left of the first step, so it is the answer's share of the whole as a
/// `choice`'s `confidence` is.
fn constrained_confidence(read: &Read, answer: &Value) -> Option<f64> {
    match (&read.given, read.undetermined) {
        (None, undetermined) => undetermined,
        (Some(_), undetermined) => chain_probability(answer).map(|p| p * (1.0 - undetermined.unwrap_or(0.0))),
    }
}

fn iou(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let shared = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0) * (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared;
    if union > 0.0 { shared / union } else { 0.0 }
}

/// Whether `read` gives what `expected` asks: no value for an unsettled
/// question, the expected value otherwise; a point inside its object's
/// region, a box over it by `box_iou` or more.
pub fn is_right(expected: &Expected, read: &Read, box_iou: f64) -> bool {
    match (expected, &read.given) {
        (Expected::Undetermined, given) => given.is_none(),
        (_, None) => false,
        (Expected::Yes(want), Some(Given::Yes(got))) => want == got,
        (Expected::Option(want), Some(Given::Option(got))) => want == got,
        (Expected::Level(want), Some(Given::Level(got))) => want == got,
        (Expected::Number(want), Some(Given::Number(got))) => (want - got).abs() < 1e-6,
        (Expected::Region(r), Some(Given::Point([x, y]))) => *x >= r[0] && *x <= r[2] && *y >= r[1] && *y <= r[3],
        (Expected::Region(r), Some(Given::Box(b))) => iou(r, b) >= box_iou,
        _ => false,
    }
}

/// What one ask came to.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum Outcome {
    Answered { read: Read, right: bool },
    /// Refused by a code that says the server does not serve it.
    NotServed { code: String },
    /// The question's own `error` answer: a wrong answer.
    Failed { code: String, message: String },
    /// A request that failed or an answer of the wrong shape.
    Void { message: String },
}

/// What the server answered to `item`: `status` and the body as JSON.
pub fn classify(item: &Item, status: u16, body: &Value, box_iou: f64) -> Outcome {
    let text = |v: &Value| v.as_str().unwrap_or_default().to_string();
    if status != 200 {
        let code = text(&body["error"]["code"]);
        return match NOT_SERVED.contains(&code.as_str()) {
            true => Outcome::NotServed { code },
            false => Outcome::Void { message: format!("{status} {code}: {}", text(&body["error"]["message"])) },
        };
    }
    let answer = &body["answers"][item.question_id];
    if answer["type"] == "error" {
        return Outcome::Failed { code: text(&answer["code"]), message: text(&answer["message"]) };
    }
    if answer["type"] != item.question.kind.as_str() {
        return Outcome::Void { message: format!("a {} answered {answer}", item.question.kind.as_str()) };
    }
    match read_answer(item.question.kind, answer) {
        Ok(read) => Outcome::Answered { right: is_right(&item.expected, &read, box_iou), read },
        Err(message) => Outcome::Void { message },
    }
}

// ── the records ──────────────────────────────────────────────────────────

/// A row of the table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Row {
    Authored,
    Entailment,
    Twins(Part),
}

impl Row {
    pub const ALL: [Row; 6] = [
        Row::Authored,
        Row::Entailment,
        Row::Twins(Part::Readout),
        Row::Twins(Part::Numeric),
        Row::Twins(Part::ZeroCount),
        Row::Twins(Part::Spatial),
    ];

    pub fn label(self) -> String {
        match self {
            Self::Authored => "authored".to_string(),
            Self::Entailment => "entailment".to_string(),
            Self::Twins(part) => format!("twins {}", part.label()),
        }
    }

    pub fn set(self) -> Set {
        match self {
            Self::Authored => Set::Authored,
            Self::Entailment => Set::Entailment,
            Self::Twins(_) => Set::Twins,
        }
    }
}

/// One ask.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Record {
    pub effort: String,
    pub setting: Setting,
    pub set: Set,
    pub id: String,
    pub kind: Kind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub twin: Option<TwinOf>,
    /// A `choice` asked with its options in the reverse order.
    pub reversed: bool,
    pub expected: Expected,
    pub ms: f64,
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub outcome: Outcome,
}

impl Record {
    pub fn row(&self) -> Row {
        match (&self.set, &self.twin) {
            (Set::Authored, _) => Row::Authored,
            (Set::Entailment, _) => Row::Entailment,
            (Set::Twins, twin) => Row::Twins(twin.as_ref().map_or(Part::Readout, |t| t.part)),
            // GitHub #1021: those two sets keep records of their own
            // (`probes`), so no grid record is of them.
            (Set::Pointing | Set::Locate, _) => unreachable!("a grid record is of one of the grid's sets: {:?}", self.set),
        }
    }

    pub fn read(&self) -> Option<&Read> {
        match &self.outcome {
            Outcome::Answered { read, .. } => Some(read),
            _ => None,
        }
    }

    /// Right or wrong where the question was answered, its own error a wrong answer.
    pub fn right(&self) -> Option<bool> {
        match &self.outcome {
            Outcome::Answered { right, .. } => Some(*right),
            Outcome::Failed { .. } => Some(false),
            _ => None,
        }
    }
}

// ── the summaries ────────────────────────────────────────────────────────

/// How many of how many.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct Tally {
    pub hits: usize,
    pub of: usize,
}

impl Tally {
    fn add(&mut self, hit: bool) {
        self.hits += usize::from(hit);
        self.of += 1;
    }
}

/// One row of the right answers' table.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RowSummary {
    pub effort: String,
    pub setting: Setting,
    pub row: Row,
    pub asked: usize,
    pub not_served: usize,
    pub not_served_code: Option<String>,
    /// Settled questions answered right, of those answered.
    pub settled: Tally,
    /// Unsettled questions whose undetermined share is over the share line,
    /// of those that carry a share.
    pub unsettled_over_line: Tally,
    /// Unsettled questions given no value, of those answered.
    pub unsettled_no_value: Tally,
    /// Questions the engine answered with an `error`.
    pub failed: usize,
    pub ms_median: Option<f64>,
    pub ms_p90: Option<f64>,
    pub output_tokens_median: Option<f64>,
}

/// How the undetermined share separates one part's twins.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Separation {
    pub effort: String,
    pub setting: Setting,
    pub part: Part,
    /// Pairs whose two twins both carry a share.
    pub pairs: usize,
    pub lacking_mean: Option<f64>,
    pub having_mean: Option<f64>,
    /// Over the line lacking the detail and under it with it.
    pub separated: usize,
    pub not_served_code: Option<String>,
}

/// How often an answer at each level of confidence is right, for one set.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Calibration {
    pub effort: String,
    pub setting: Setting,
    pub set: Set,
    /// Below [`CONFIDENCE_EDGES`]`[0]`, then between each two edges, then above the last.
    pub buckets: [Tally; 5],
    /// Answers at a confidence of 0.9 or more, and how many of them are right.
    pub at_least_0_9: Tally,
}

/// One set's readouts read at another temperature (GitHub #991): the
/// [`Calibration`] of its `noul`, `choice` and `score` answers, their shares
/// tempered ([`Read::tempered`]). A constrained decode's other digits are not
/// served, so it is not read again.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Tempered {
    pub effort: String,
    pub setting: Setting,
    pub set: Set,
    pub temperature: f64,
    pub buckets: [Tally; 5],
    pub at_least_0_9: Tally,
    /// The mean of minus the log of the share the right answer gets, over
    /// the answers that give it one.
    pub log_loss: Option<f64>,
}

/// The temperature whose readouts' log loss is least, for one effort and
/// one value of `undetermined`, over every set asked (GitHub #991).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Fit {
    pub effort: String,
    pub setting: Setting,
    /// Readouts whose right answer has a share.
    pub answers: usize,
    pub temperature: f64,
    pub log_loss_at_1: f64,
    pub log_loss: f64,
}

/// How far one set's answers moved from an earlier run's (GitHub #991):
/// each answer the earlier run gave, its log-odds against the rest then and
/// now, the same question asked the same way.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Move {
    pub effort: String,
    pub setting: Setting,
    pub set: Set,
    /// Questions answered in both runs.
    pub compared: usize,
    /// Whose answer is another now.
    pub changed: usize,
    /// Whose earlier answer's log-odds moved by more than the report's
    /// `move_line`.
    pub moved: usize,
    /// The mean of the moves' sizes, where the earlier answer has a share
    /// now (a constrained decode's other value has none).
    pub mean_move: Option<f64>,
    /// The largest moves, largest first.
    pub largest: Vec<Moved>,
}

/// One answer's move.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Moved {
    pub id: String,
    pub reversed: bool,
    /// The earlier answer's log-odds in the earlier run, and now.
    pub before: f64,
    pub now: f64,
}

/// How many of the largest moves a [`Move`] keeps.
const LARGEST_MOVES: usize = 3;

/// `p`'s log-odds, a share kept off 0 and 1 by [`SHARE_FLOOR`].
fn log_odds(p: f64) -> f64 {
    let p = p.clamp(SHARE_FLOOR, 1.0 - SHARE_FLOOR);
    (p / (1.0 - p)).ln()
}

/// How much the order a `choice` declares its options in weighs, for one row.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct OrderWeight {
    pub effort: String,
    pub setting: Setting,
    pub row: Row,
    /// Choices answered in both orders.
    pub choices: usize,
    /// Whose answer differs between the two orders.
    pub winner_changed: usize,
    /// The mean over choices of the largest move of one option's share.
    pub mean_shift: Option<f64>,
    pub right_declared: usize,
    pub right_reversed: usize,
    /// Right when each option's share is the mean of its two (GitHub #991):
    /// the two-order average, measured, never served.
    pub right_averaged: usize,
    /// Answers at 0.9 or more as declared, and how many are right.
    pub sure_declared: Tally,
    /// The same, of the two-order average.
    pub sure_averaged: Tally,
}

/// The answer read from the mean of `a`'s and `b`'s shares under `setting`:
/// the option with the largest mean share, or no value where the
/// undetermined option's mean share is larger under `answer`, as the server
/// reads one order.
fn averaged(setting: Setting, a: &Read, b: &Read) -> Read {
    let mean = |x: Option<f64>, y: Option<f64>| Some((x? + y?) / 2.0);
    let probabilities: BTreeMap<String, f64> =
        a.probabilities.iter().filter_map(|(id, p)| Some((id.clone(), mean(Some(*p), b.probabilities.get(id).copied())?))).collect();
    let undetermined = mean(a.undetermined, b.undetermined);
    let top = probabilities.iter().max_by(|x, y| x.1.total_cmp(y.1)).map(|(id, p)| (id.clone(), *p));
    let given = match (top, undetermined) {
        (Some((_, p)), Some(u)) if setting == Setting::Answer && u > p => None,
        (Some((id, _)), _) => Some(Given::Option(id)),
        (None, _) => None,
    };
    let mut read = Read { given, confidence: None, undetermined, probabilities };
    read.confidence = read.share_of(read.given.as_ref());
    read
}

/// One set's size, as asked.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SetSize {
    pub set: Set,
    pub questions: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub schema: &'static str,
    pub endpoint: String,
    pub label: String,
    pub model: String,
    /// `decide.undetermined_wording` as `GET /v1/config` gives it.
    pub wording: Option<String>,
    /// `decide.undetermined`, the server's default.
    pub default_undetermined: Option<String>,
    pub sets: Vec<SetSize>,
    pub settings: Vec<Setting>,
    pub efforts: Vec<String>,
    pub orders: Orders,
    pub share_line: f64,
    pub box_iou: f64,
    pub rows: Vec<RowSummary>,
    pub separations: Vec<Separation>,
    pub calibration: Vec<Calibration>,
    pub order_weight: Vec<OrderWeight>,
    /// The pointing scenes' table, one row a size (GitHub #1021).
    pub point_rows: Vec<PointRow>,
    /// The `locate` table, one row a kind, length and compression asked.
    pub locate_rows: Vec<LocateRow>,
    /// The temperatures the readouts are read again at.
    pub temperatures: Vec<f64>,
    pub tempered: Vec<Tempered>,
    pub fits: Vec<Fit>,
    /// The earlier run read against, by its label.
    pub against: Option<String>,
    /// How far an answer moved before it counts in [`Move::moved`].
    pub move_line: f64,
    pub moves: Vec<Move>,
    pub notes: Vec<String>,
    pub voids: Vec<String>,
    pub records: Vec<Record>,
    /// Every ask of every pointing scene.
    pub point_records: Vec<PointRecord>,
    /// Every ask of every `locate` case.
    pub locate_records: Vec<LocateRecord>,
}

/// What [`Report::load`] reads of a saved report: its run, not its
/// summaries, which are read again.
#[derive(Deserialize)]
struct Saved {
    endpoint: String,
    label: String,
    model: String,
    wording: Option<String>,
    default_undetermined: Option<String>,
    sets: Vec<SetSize>,
    settings: Vec<Setting>,
    efforts: Vec<String>,
    orders: Orders,
    share_line: f64,
    box_iou: f64,
    #[serde(default)]
    notes: Vec<String>,
    #[serde(default)]
    voids: Vec<String>,
    records: Vec<Record>,
    #[serde(default)]
    point_records: Vec<PointRecord>,
    #[serde(default)]
    locate_records: Vec<LocateRecord>,
}

fn median(values: &mut [f64]) -> Option<f64> {
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).copied()
}

fn p90(values: &mut [f64]) -> Option<f64> {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    (n > 0).then(|| values[((n as f64 * 0.9).ceil() as usize).clamp(1, n) - 1])
}

fn mean(values: &[f64]) -> Option<f64> {
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}

fn bucket(confidence: f64) -> usize {
    CONFIDENCE_EDGES.iter().take_while(|edge| confidence >= **edge).count()
}

/// Answers, each a record and how it is read, by level of confidence: the
/// buckets and those at 0.9 or more, each with how many are right.
fn calibrate<'a>(reads: impl Iterator<Item = (&'a Record, Read)>) -> ([Tally; 5], Tally) {
    let mut buckets = [Tally::default(); 5];
    let mut at_least_0_9 = Tally::default();
    for (record, read) in reads {
        let (Some(right), Some(confidence)) = (record.right(), read.confidence) else { continue };
        buckets[bucket(confidence)].add(right);
        if confidence >= 0.9 {
            at_least_0_9.add(right);
        }
    }
    (buckets, at_least_0_9)
}

/// A readout of `records` and the share its right answer gets, as served.
fn right_shares<'a>(records: &'a [&'a Record]) -> Vec<(&'a Read, f64)> {
    records
        .iter()
        .filter(|r| !r.kind.is_constrained())
        .filter_map(|r| {
            let read = r.read()?;
            Some((read, read.share_of_expected(&r.expected)?))
        })
        .collect()
}

/// The mean of minus the log of the right answer's share, its readouts read
/// at `temperature`.
fn log_loss_at(readouts: &[(&Read, f64)], temperature: f64) -> Option<f64> {
    let losses: Vec<f64> = readouts
        .iter()
        .map(|(read, served)| {
            // Minus the log of the right answer's share at `temperature`, as
            // `Read::tempered` reads it: the shares' logs over T, less their
            // log-sum-exp.
            let scaled = |p: f64| p.max(SHARE_FLOOR).ln() / temperature;
            let logs: Vec<f64> = read.probabilities.values().chain(read.undetermined.iter()).map(|&p| scaled(p)).collect();
            let highest = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let lse = highest + logs.iter().map(|l| (l - highest).exp()).sum::<f64>().ln();
            lse - scaled(*served)
        })
        .collect();
    mean(&losses)
}

/// The temperature in [`FIT_RANGE`] whose log loss is least: the loss is
/// convex in 1/T (a log-sum-exp less a linear term), so a golden-section
/// search over 1/T finds it.
fn fit(readouts: &[(&Read, f64)]) -> Option<(f64, f64)> {
    let loss = |inverse: f64| log_loss_at(readouts, 1.0 / inverse).unwrap_or(f64::INFINITY);
    log_loss_at(readouts, 1.0)?;
    let golden = (5f64.sqrt() - 1.0) / 2.0;
    let (mut low, mut high) = (1.0 / FIT_RANGE.1, 1.0 / FIT_RANGE.0);
    for _ in 0..80 {
        let a = high - golden * (high - low);
        let b = low + golden * (high - low);
        if loss(a) <= loss(b) {
            high = b;
        } else {
            low = a;
        }
    }
    let inverse = (low + high) / 2.0;
    Some((1.0 / inverse, loss(inverse)))
}

/// The code most of `records` were refused by, if any were.
fn refusal(records: &[&Record]) -> Option<String> {
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for record in records {
        if let Outcome::NotServed { code } = &record.outcome {
            *counts.entry(code).or_default() += 1;
        }
    }
    counts.into_iter().max_by_key(|(_, n)| *n).map(|(code, _)| code.to_string())
}

impl Report {
    /// The summaries, read from the records.
    pub fn summarize(&mut self) {
        let mut groups: HashMap<(String, Setting), Vec<&Record>> = HashMap::new();
        for record in &self.records {
            groups.entry((record.effort.clone(), record.setting)).or_default().push(record);
        }
        let (mut rows, mut separations, mut calibration, mut order_weight) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut tempered, mut fits) = (Vec::new(), Vec::new());
        for effort in &self.efforts {
            for &setting in &self.settings {
                let all = groups.get(&(effort.clone(), setting)).cloned().unwrap_or_default();
                let declared: Vec<&Record> = all.iter().copied().filter(|r| !r.reversed).collect();
                for row in Row::ALL {
                    let records: Vec<&Record> = declared.iter().copied().filter(|r| r.row() == row).collect();
                    if records.is_empty() {
                        continue;
                    }
                    rows.push(self.row_summary(effort, setting, row, &records));
                    if let Row::Twins(part) = row {
                        separations.push(self.separation(effort, setting, part, &records));
                    }
                    let reversed: Vec<&Record> = all.iter().copied().filter(|r| r.reversed && r.row() == row).collect();
                    if !reversed.is_empty() {
                        order_weight.push(order_weight_of(effort, setting, row, &records, &reversed, self.box_iou));
                    }
                }
                for set in Set::GRID {
                    let records: Vec<&Record> = declared.iter().copied().filter(|r| r.set == set).collect();
                    if records.is_empty() {
                        continue;
                    }
                    let mut buckets = [Tally::default(); 5];
                    let mut at_least_0_9 = Tally::default();
                    for record in &records {
                        let (Some(read), Some(right)) = (record.read(), record.right()) else { continue };
                        let Some(confidence) = read.confidence else { continue };
                        buckets[bucket(confidence)].add(right);
                        if confidence >= 0.9 {
                            at_least_0_9.add(right);
                        }
                    }
                    calibration.push(Calibration { effort: effort.clone(), setting, set, buckets, at_least_0_9 });
                    let readouts: Vec<&Record> = records.iter().copied().filter(|r| !r.kind.is_constrained()).collect();
                    for &temperature in &self.temperatures {
                        let reads = readouts.iter().filter_map(|r| Some((*r, r.read()?.tempered(temperature))));
                        let (buckets, at_least_0_9) = calibrate(reads);
                        let log_loss = log_loss_at(&right_shares(&readouts), temperature);
                        tempered.push(Tempered { effort: effort.clone(), setting, set, temperature, buckets, at_least_0_9, log_loss });
                    }
                }
                let readouts = right_shares(&declared);
                if let (Some((temperature, log_loss)), Some(log_loss_at_1)) = (fit(&readouts), log_loss_at(&readouts, 1.0)) {
                    fits.push(Fit { effort: effort.clone(), setting, answers: readouts.len(), temperature, log_loss_at_1, log_loss });
                }
            }
        }
        self.rows = rows;
        self.separations = separations;
        self.calibration = calibration;
        self.order_weight = order_weight;
        self.tempered = tempered;
        self.fits = fits;
        self.point_rows = probes::point_rows(&self.point_records);
        self.locate_rows = probes::locate_rows(&self.locate_records);
    }

    pub fn fit_of(&self, effort: &str, setting: Setting) -> Option<&Fit> {
        self.fits.iter().find(|f| f.effort == effort && f.setting == setting)
    }

    /// A report `--out` wrote, its records as they were and its summaries
    /// not yet read ([`Report::summarize`]).
    pub fn load(path: &std::path::Path) -> Result<Report, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let saved: Saved = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Report {
            schema: SCHEMA,
            endpoint: saved.endpoint,
            label: saved.label,
            model: saved.model,
            wording: saved.wording,
            default_undetermined: saved.default_undetermined,
            sets: saved.sets,
            settings: saved.settings,
            efforts: saved.efforts,
            orders: saved.orders,
            share_line: saved.share_line,
            box_iou: saved.box_iou,
            rows: Vec::new(),
            separations: Vec::new(),
            calibration: Vec::new(),
            order_weight: Vec::new(),
            point_rows: Vec::new(),
            locate_rows: Vec::new(),
            temperatures: Vec::new(),
            tempered: Vec::new(),
            fits: Vec::new(),
            against: None,
            move_line: DEFAULT_MOVE_LINE,
            moves: Vec::new(),
            notes: saved.notes,
            voids: saved.voids,
            records: saved.records,
            point_records: saved.point_records,
            locate_records: saved.locate_records,
        })
    }

    /// How far this run's answers moved from `earlier`'s, the same question
    /// asked under the same effort, value and order; an answer counts as
    /// moved past `move_line` in log-odds.
    pub fn compare(&mut self, earlier: &Report, move_line: f64) {
        let key = |r: &Record| (r.effort.clone(), r.setting, r.set, r.id.clone(), r.reversed);
        let before: HashMap<_, &Record> = earlier.records.iter().map(|r| (key(r), r)).collect();
        let mut moves = Vec::new();
        for effort in &self.efforts {
            for &setting in &self.settings {
                for set in Set::GRID {
                    let mut moved =
                        Move { effort: effort.clone(), setting, set, compared: 0, changed: 0, moved: 0, mean_move: None, largest: Vec::new() };
                    let mut sizes = Vec::new();
                    for now in self.records.iter().filter(|r| r.effort == *effort && r.setting == setting && r.set == set) {
                        let Some(then) = before.get(&key(now)) else { continue };
                        let (Some(a), Some(b)) = (then.read(), now.read()) else { continue };
                        moved.compared += 1;
                        moved.changed += usize::from(a.given != b.given);
                        // The earlier answer's share now: a readout's from its
                        // shares; a constrained decode's only if it gave the
                        // same value.
                        let share = match (b.share_of(a.given.as_ref()), a.given == b.given) {
                            (Some(share), _) => Some(share),
                            (None, true) => b.confidence,
                            (None, false) => None,
                        };
                        let (Some(then_share), Some(now_share)) = (a.confidence, share) else { continue };
                        let (then_odds, now_odds) = (log_odds(then_share), log_odds(now_share));
                        sizes.push((now_odds - then_odds).abs());
                        moved.moved += usize::from((now_odds - then_odds).abs() > move_line);
                        moved.largest.push(Moved { id: now.id.clone(), reversed: now.reversed, before: then_odds, now: now_odds });
                    }
                    if moved.compared == 0 {
                        continue;
                    }
                    moved.mean_move = mean(&sizes);
                    moved.largest.sort_by(|x, y| (y.now - y.before).abs().total_cmp(&(x.now - x.before).abs()));
                    moved.largest.truncate(LARGEST_MOVES);
                    moves.push(moved);
                }
            }
        }
        self.against = Some(earlier.label.clone());
        self.move_line = move_line;
        self.moves = moves;
    }

    fn row_summary(&self, effort: &str, setting: Setting, row: Row, records: &[&Record]) -> RowSummary {
        let mut summary = RowSummary {
            effort: effort.to_string(),
            setting,
            row,
            asked: records.len(),
            not_served: records.iter().filter(|r| matches!(r.outcome, Outcome::NotServed { .. })).count(),
            not_served_code: refusal(records),
            settled: Tally::default(),
            unsettled_over_line: Tally::default(),
            unsettled_no_value: Tally::default(),
            failed: records.iter().filter(|r| matches!(r.outcome, Outcome::Failed { .. })).count(),
            ms_median: None,
            ms_p90: None,
            output_tokens_median: None,
        };
        let answered: Vec<&&Record> = records.iter().filter(|r| r.right().is_some()).collect();
        for record in &answered {
            let right = record.right().unwrap_or(false);
            if record.expected.is_settled() {
                summary.settled.add(right);
                continue;
            }
            summary.unsettled_no_value.add(right);
            if let Some(share) = record.read().and_then(|read| read.undetermined) {
                summary.unsettled_over_line.add(share > self.share_line);
            }
        }
        let mut ms: Vec<f64> = answered.iter().map(|r| r.ms).collect();
        summary.ms_median = median(&mut ms);
        summary.ms_p90 = p90(&mut ms);
        let mut tokens: Vec<f64> = answered.iter().filter_map(|r| r.output_tokens).map(|t| t as f64).collect();
        summary.output_tokens_median = median(&mut tokens);
        summary
    }

    fn separation(&self, effort: &str, setting: Setting, part: Part, records: &[&Record]) -> Separation {
        let share = |pair: &str, which: Which| {
            records
                .iter()
                .find(|r| r.twin.as_ref().is_some_and(|t| t.pair == pair && t.which == which))
                .and_then(|r| r.read())
                .and_then(|read| read.undetermined)
        };
        let mut pairs: Vec<&str> = records.iter().filter_map(|r| r.twin.as_ref()).map(|t| t.pair.as_str()).collect();
        pairs.dedup();
        let (mut lacking, mut having, mut separated) = (Vec::new(), Vec::new(), 0);
        for pair in pairs {
            if let (Some(l), Some(h)) = (share(pair, Which::Lacking), share(pair, Which::Having)) {
                lacking.push(l);
                having.push(h);
                separated += usize::from(l > self.share_line && h < self.share_line);
            }
        }
        Separation {
            effort: effort.to_string(),
            setting,
            part,
            pairs: lacking.len(),
            lacking_mean: mean(&lacking),
            having_mean: mean(&having),
            separated,
            not_served_code: refusal(records),
        }
    }

    pub fn row(&self, effort: &str, setting: Setting, row: Row) -> Option<&RowSummary> {
        self.rows.iter().find(|r| r.effort == effort && r.setting == setting && r.row == row)
    }

    pub fn separation_of(&self, effort: &str, setting: Setting, part: Part) -> Option<&Separation> {
        self.separations.iter().find(|s| s.effort == effort && s.setting == setting && s.part == part)
    }

    pub fn calibration_of(&self, effort: &str, setting: Setting, set: Set) -> Option<&Calibration> {
        self.calibration.iter().find(|c| c.effort == effort && c.setting == setting && c.set == set)
    }

    /// Whether every question was refused as a model that serves no decision.
    pub fn nothing_served(&self) -> bool {
        let any = !self.records.is_empty() || !self.point_records.is_empty() || !self.locate_records.is_empty();
        let unsupported = |code: &str| code == "model_unsupported";
        any && self.records.iter().all(|r| matches!(&r.outcome, Outcome::NotServed { code } if unsupported(code)))
            && self.point_records.iter().all(|r| matches!(&r.outcome, PointOutcome::Refused { code } if unsupported(code)))
            && self.locate_records.iter().all(|r| matches!(&r.outcome, LocateOutcome::Refused { code } if unsupported(code)))
    }

    pub fn exit_code(&self) -> u8 {
        if !self.voids.is_empty() {
            1
        } else if self.nothing_served() {
            3
        } else {
            0
        }
    }
}

fn order_weight_of(effort: &str, setting: Setting, row: Row, declared: &[&Record], reversed: &[&Record], box_iou: f64) -> OrderWeight {
    let mut weight = OrderWeight {
        effort: effort.to_string(),
        setting,
        row,
        choices: 0,
        winner_changed: 0,
        mean_shift: None,
        right_declared: 0,
        right_reversed: 0,
        right_averaged: 0,
        sure_declared: Tally::default(),
        sure_averaged: Tally::default(),
    };
    let mut shifts = Vec::new();
    for back in reversed {
        let Some(front) = declared.iter().find(|r| r.id == back.id) else { continue };
        let (Some(a), Some(b)) = (front.read(), back.read()) else { continue };
        weight.choices += 1;
        weight.winner_changed += usize::from(a.given != b.given);
        weight.right_declared += usize::from(front.right() == Some(true));
        weight.right_reversed += usize::from(back.right() == Some(true));
        let mean = averaged(setting, a, b);
        let right = is_right(&front.expected, &mean, box_iou);
        weight.right_averaged += usize::from(right);
        if a.confidence.is_some_and(|c| c >= 0.9) {
            weight.sure_declared.add(front.right() == Some(true));
        }
        if mean.confidence.is_some_and(|c| c >= 0.9) {
            weight.sure_averaged.add(right);
        }
        let shift = a.probabilities.iter().map(|(id, p)| (p - b.probabilities.get(id).copied().unwrap_or(0.0)).abs()).fold(0.0, f64::max);
        shifts.push(shift);
    }
    weight.mean_shift = mean(&shifts);
    weight
}

// ── the run ──────────────────────────────────────────────────────────────

/// The items of the sets `opts` names, in its order.
pub fn items(opts: &Options) -> Result<Vec<Item>, String> {
    let mut items = Vec::new();
    for set in &opts.sets {
        items.extend(match set {
            Set::Authored => sets::authored(&opts.fixtures)?,
            Set::Entailment => sets::entailment(&opts.fixtures)?,
            Set::Twins => sets::twins(&opts.fixtures)?,
            // Asked apart from the grid ([`probes`]).
            Set::Pointing | Set::Locate => Vec::new(),
        });
    }
    Ok(items)
}

/// Ask `item` once.
fn ask(ep: &HttpEndpoint, item: &Item, setting: Setting, effort: &str, reversed: bool, box_iou: f64) -> Result<Record, String> {
    let body = request_body(item, setting, effort, reversed);
    let started = Instant::now();
    let (status, answer) = ep.post_text(DECIDE_PATH, body)?;
    let ms = started.elapsed().as_secs_f64() * 1000.0;
    Ok(Record {
        effort: effort.to_string(),
        setting,
        set: item.set,
        id: item.id.clone(),
        kind: item.question.kind,
        twin: item.twin.clone(),
        reversed,
        expected: item.expected.clone(),
        ms,
        input_tokens: answer.pointer("/usage/input_tokens").and_then(Value::as_u64),
        output_tokens: answer.pointer("/usage/output_tokens").and_then(Value::as_u64),
        outcome: classify(item, status, &answer, box_iou),
    })
}

/// Ask `body` once: its time as the client sees it and what came back.
fn post(ep: &HttpEndpoint, body: String) -> Result<(f64, u16, Value), String> {
    let started = Instant::now();
    let (status, answer) = ep.post_text(DECIDE_PATH, body)?;
    Ok((started.elapsed().as_secs_f64() * 1000.0, status, answer))
}

/// The pointing scenes and the `locate` cases (GitHub #1021), each ask once,
/// into `report`. A request the server could not answer at all voids the
/// run; a refusal, by any code, is a row of the table.
fn run_probes(ep: &HttpEndpoint, opts: &Options, scenes: &[Scene], cases: &[LocateCase], mut cold: bool, report: &mut Report) {
    // Nothing of the grid warmed the load: the first request pays, unmeasured.
    let mut warm = |body: String| {
        if std::mem::take(&mut cold) {
            let _ = ep.post_text(DECIDE_PATH, body);
        }
    };
    if let Some(first) = scenes.first() {
        warm(probes::point_body(first, PointAsk::Chain));
    } else if let Some(first) = cases.first() {
        warm(probes::locate_body(first, probes::asks(&first.family)[0]));
    }
    let mut first_of_size: Vec<u32> = Vec::new();
    for scene in scenes {
        let new_size = !first_of_size.contains(&scene.side);
        first_of_size.push(scene.side);
        eprintln!("decisions: pointing scene {}", scene.id);
        for ask in PointAsk::ALL {
            if ask == PointAsk::BoxHead && !new_size {
                continue;
            }
            match post(ep, probes::point_body(scene, ask)) {
                Ok((ms, status, answer)) => {
                    let outcome = probes::classify_point(scene, ask, status, &answer, opts.box_iou);
                    if let PointOutcome::Void { message } = &outcome {
                        report.voids.push(format!("pointing {} {ask:?}: {message}", scene.id));
                    }
                    report.point_records.push(PointRecord { scene: scene.id.clone(), side: scene.side, cells: scene.cells, ask, ms, outcome });
                }
                Err(e) => {
                    report.voids.push(format!("pointing {}: {e}", scene.id));
                    return;
                }
            }
        }
    }
    for case in cases {
        eprintln!("decisions: locate {}", case.id);
        for &ask in probes::asks(&case.family) {
            match post(ep, probes::locate_body(case, ask)) {
                Ok((ms, status, answer)) => {
                    let outcome = probes::classify_locate(case, status, &answer);
                    if let LocateOutcome::Void { message } = &outcome {
                        report.voids.push(format!("locate {} {}: {message}", case.id, probes::asked_label(ask.kind, ask.compression)));
                    }
                    report.locate_records.push(LocateRecord {
                        id: case.id.clone(),
                        family: case.family.clone(),
                        segments: case.segments,
                        absent: case.absent,
                        asked_kind: ask.kind.map(str::to_string),
                        asked_compression: ask.compression.map(str::to_string),
                        ms,
                        outcome,
                    });
                }
                Err(e) => {
                    report.voids.push(format!("locate {}: {e}", case.id));
                    return;
                }
            }
        }
    }
}

pub fn run(opts: &Options) -> Result<Report, String> {
    // Read before the run, so a file that does not load costs no run.
    let earlier = opts.against.as_deref().map(Report::load).transpose()?;
    let ep = HttpEndpoint::new(&opts.endpoint);
    let model = ep.list_models()?.into_iter().next().ok_or("the server lists no model")?;
    let config = ep.get_json("/v1/config").ok();
    let read = |pointer: &str| config.as_ref().and_then(|c| c.pointer(pointer)).and_then(Value::as_str).map(str::to_string);
    let items = items(opts)?;
    let scenes = if opts.sets.contains(&Set::Pointing) { probes::scenes(&opts.fixtures)? } else { Vec::new() };
    let cases = if opts.sets.contains(&Set::Locate) { probes::locate_cases(&opts.fixtures)? } else { Vec::new() };
    let mut report = Report {
        schema: SCHEMA,
        endpoint: crate::small_card::redact_url(&ep.base_url),
        label: opts.label.clone().unwrap_or_else(|| model.clone()),
        model,
        wording: read("/decide/undetermined_wording"),
        default_undetermined: read("/decide/undetermined"),
        sets: opts.sets.iter().filter(|set| Set::GRID.contains(set)).map(|&set| SetSize { set, questions: items.iter().filter(|i| i.set == set).count() }).collect(),
        settings: opts.settings.clone(),
        efforts: opts.efforts.clone(),
        orders: opts.orders,
        share_line: opts.share_line,
        box_iou: opts.box_iou,
        rows: Vec::new(),
        separations: Vec::new(),
        calibration: Vec::new(),
        order_weight: Vec::new(),
        point_rows: Vec::new(),
        locate_rows: Vec::new(),
        temperatures: opts.temperatures.clone(),
        tempered: Vec::new(),
        fits: Vec::new(),
        against: None,
        move_line: opts.move_line,
        moves: Vec::new(),
        notes: Vec::new(),
        voids: Vec::new(),
        records: Vec::new(),
        point_records: Vec::new(),
        locate_records: Vec::new(),
    };
    for (set, size) in [(Set::Pointing, scenes.len()), (Set::Locate, cases.len())] {
        if opts.sets.contains(&set) {
            report.sets.push(SetSize { set, questions: size });
        }
    }
    // The first decision of a load pays for what the next ones reuse: its time is not read.
    if let Some(first) = items.first() {
        ep.post_text(DECIDE_PATH, request_body(first, Setting::Off, NO_EFFORT, false))?;
    }
    let mut gone = false;
    // Only the sets of the grid are asked under each effort and value.
    'run: for effort in opts.efforts.iter().filter(|_| !items.is_empty()) {
        for &setting in &opts.settings {
            eprintln!("decisions: effort {effort}, undetermined {}", setting.as_str());
            for item in &items {
                let both = opts.orders == Orders::Both && item.question.kind == Kind::Choice;
                for reversed in [false, true].into_iter().take(if both { 2 } else { 1 }) {
                    match ask(&ep, item, setting, effort, reversed, opts.box_iou) {
                        Ok(record) => {
                            if let Outcome::Void { message } = &record.outcome {
                                report.voids.push(format!("{} {} {effort} {}: {message}", item.set.as_str(), item.id, setting.as_str()));
                            }
                            report.records.push(record);
                        }
                        // The server is gone: what was asked so far is reported, void.
                        Err(e) => {
                            report.voids.push(format!("{} {}: {e}", item.set.as_str(), item.id));
                            gone = true;
                            break 'run;
                        }
                    }
                }
            }
        }
    }
    if !gone {
        run_probes(&ep, opts, &scenes, &cases, items.is_empty(), &mut report);
    }
    for effort in opts.efforts.iter().filter(|e| e.as_str() != NO_EFFORT) {
        let readouts: Vec<&Record> = report
            .records
            .iter()
            .filter(|r| r.effort == *effort && !r.kind.is_constrained() && r.read().is_some())
            .collect();
        if !readouts.is_empty() && readouts.iter().all(|r| r.output_tokens == Some(0)) {
            report.notes.push(format!("effort {effort}: no readout generated a token: the server took the field and did not reason"));
        }
    }
    report.summarize();
    if let Some(earlier) = &earlier {
        report.compare(earlier, opts.move_line);
    }
    Ok(report)
}

/// The run `opts.from` saved, read again with no server: its summaries at
/// `opts.temperatures`, against `opts.against` if named, under
/// `opts.label` if named.
pub fn from_saved(opts: &Options) -> Result<Report, String> {
    let path = opts.from.as_deref().ok_or("no saved report to read")?;
    let mut report = Report::load(path)?;
    if let Some(label) = &opts.label {
        report.label = label.clone();
    }
    report.temperatures = opts.temperatures.clone();
    report.summarize();
    if let Some(earlier) = &opts.against {
        report.compare(&Report::load(earlier)?, opts.move_line);
    }
    Ok(report)
}

// ── the table ────────────────────────────────────────────────────────────

fn num(value: Option<f64>, digits: usize) -> String {
    value.map_or("-".to_string(), |v| format!("{v:.digits$}"))
}

fn tally(t: Tally) -> String {
    if t.of == 0 { "-".to_string() } else { format!("{}/{}", t.hits, t.of) }
}

/// Answers at 0.9 or more, and in brackets how many of them are wrong.
fn sure(t: Tally) -> String {
    if t.of == 0 { "-".to_string() } else { format!("{} ({})", t.of, t.of - t.hits) }
}

fn not_served(code: &Option<String>) -> String {
    format!("not served ({})", code.as_deref().unwrap_or("refused"))
}

/// What one kind of ask came to at one size: the methods that answered with the hits, or the refusals' codes.
fn asks(summary: &probes::AskSummary) -> String {
    if summary.asked == 0 {
        return "-".to_string();
    }
    let mut parts: Vec<String> = Vec::new();
    if summary.hits.of > 0 {
        let methods: Vec<String> = summary.methods.iter().map(|(m, n)| if summary.methods.len() > 1 { format!("{m} {n}") } else { m.clone() }).collect();
        parts.push(format!("{} {}", methods.join("+"), tally(summary.hits)));
    }
    for (code, n) in &summary.refusals {
        parts.push(format!("refused {code}{}", if *n < summary.asked { format!(" x{n}") } else { String::new() }));
    }
    if summary.failed > 0 {
        parts.push(format!("{} error", summary.failed));
    }
    parts.join(", ")
}

fn render_pointing(report: &Report, out: &mut String) {
    if report.point_rows.is_empty() {
        return;
    }
    out.push_str(
        "\n== pointing scenes: a `point` on a coloured rectangle by its colour, `undetermined` off; default = no `method`, chain = `\"method\": \"chain\"`, head = `\"method\": \"head\"`; hits = point inside the rectangle\n",
    );
    out.push_str("side  cells  scenes  default answered by (hits)  chain (hits)  heads vs chain, same scenes  forced head  box head  ms default / chain / head\n");
    for row in &report.point_rows {
        let same = if row.heads_hits.of == 0 { "-".to_string() } else { format!("{} vs {}", tally(row.heads_hits), tally(row.chain_on_same)) };
        out.push_str(&format!(
            "{:>4}  {:>5}  {:>6}  {:<27}  {:<12}  {:<27}  {:<11}  {:<8}  {} / {} / {}\n",
            row.side,
            row.cells,
            row.scenes,
            asks(&row.default),
            asks(&row.chain),
            same,
            asks(&row.head),
            asks(&row.box_head),
            num(row.default.ms_median, 0),
            num(row.chain.ms_median, 0),
            num(row.head.ms_median, 0),
        ));
    }
}

/// A list of `found` values, three decimals.
fn founds(values: &[f64]) -> String {
    if values.is_empty() { "-".to_string() } else { values.iter().map(|v| format!("{v:.3}")).collect::<Vec<_>>().join(" ") }
}

fn render_locate(report: &Report, out: &mut String) {
    if report.locate_rows.is_empty() {
        return;
    }
    out.push_str(
        "\n== locate questions: a present question is right when it names the target segment, an absent one when it names nothing; `asked` is the kind and compression written on the request (auto = no kind, `auto` resolves it; default = the server's compression); `answered by` the kind, method and compression each answer names\n",
    );
    out.push_str("set      segments  asked                answered by (kind/method/compression)  present right  found present  absent right  found absent  no found  refused  ms\n");
    for row in &report.locate_rows {
        let answered: Vec<String> = row.answers.iter().map(|(a, n)| format!("{a} x{n}")).collect();
        let refused: Vec<String> = row.refusals.iter().map(|(code, n)| format!("{code} x{n}")).collect();
        out.push_str(&format!(
            "{:<8} {:>8}  {:<19}  {:<37}  {:>13}  {:>13}  {:>12}  {:>12}  {:>8}  {}{}  {}\n",
            row.family,
            row.segments,
            probes::asked_label(row.asked_kind.as_deref(), row.asked_compression.as_deref()),
            if answered.is_empty() { "-".to_string() } else { answered.join(", ") },
            tally(row.present),
            founds(&row.found_present),
            tally(row.absent),
            founds(&row.found_absent),
            row.no_found,
            if refused.is_empty() { "-".to_string() } else { refused.join(", ") },
            if row.failed > 0 { format!(", {} error", row.failed) } else { String::new() },
            num(row.ms_median, 0),
        ));
    }
}

pub fn render(report: &Report) -> String {
    let mut out = format!(
        "decisions, run `{}`: {}, undetermined wording {}, server default {}, {}\n",
        report.label,
        report.model,
        report.wording.as_deref().map_or("(not read)".to_string(), quoted),
        report.default_undetermined.as_deref().unwrap_or("(not read)"),
        report.endpoint,
    );
    let sizes: Vec<String> = report.sets.iter().map(|s| format!("{} {}", s.set.as_str(), s.questions)).collect();
    out.push_str(&format!(
        "sets: {}; options declared {}; share line {}; a box right from IoU {}\n",
        sizes.join(", "),
        if report.orders == Orders::Both { "and reversed" } else { "in order" },
        report.share_line,
        report.box_iou,
    ));
    if report.nothing_served() {
        out.push_str("\nthis model serves no decision (model_unsupported): no figure.\n");
        return out;
    }
    let grid = !report.records.is_empty();
    for effort in report.efforts.iter().filter(|_| grid) {
        out.push_str(&format!("\n== reasoning effort {effort}\n"));
        out.push_str(&format!(
            "\nright answers: settled questions answered right; unsettled twins with an undetermined share over {} and, under answer, given no value\n",
            report.share_line
        ));
        out.push_str("row                  undetermined  settled right  unsettled >line  no value  errors  ms median  ms p90  out tokens\n");
        for &setting in &report.settings {
            for row in report.rows.iter().filter(|r| r.effort == *effort && r.setting == setting) {
                if row.not_served == row.asked {
                    out.push_str(&format!("{:<20} {:<13} {}\n", row.row.label(), setting.as_str(), not_served(&row.not_served_code)));
                    continue;
                }
                let no_value = if setting == Setting::Answer { tally(row.unsettled_no_value) } else { "-".to_string() };
                out.push_str(&format!(
                    "{:<20} {:<13} {:>13}  {:>15}  {:>8}  {:>6}  {:>9}  {:>6}  {:>10}{}\n",
                    row.row.label(),
                    setting.as_str(),
                    tally(row.settled),
                    tally(row.unsettled_over_line),
                    no_value,
                    row.failed,
                    num(row.ms_median, 0),
                    num(row.ms_p90, 0),
                    num(row.output_tokens_median, 0),
                    if row.not_served > 0 { format!("  ({} {})", row.not_served, not_served(&row.not_served_code)) } else { String::new() },
                ));
            }
        }
        let shares: Vec<&Separation> = report.separations.iter().filter(|s| s.effort == *effort && s.setting != Setting::Off).collect();
        if !shares.is_empty() {
            out.push_str(&format!(
                "\nthe twins: the undetermined share lacking the detail and with it; separated = over {} lacking it, under with it\n",
                report.share_line
            ));
            out.push_str("part         undetermined  pairs  share lacking  share having  separated\n");
            for s in shares {
                if s.pairs == 0 {
                    out.push_str(&format!("{:<12} {:<13} {}\n", s.part.label(), s.setting.as_str(), not_served(&s.not_served_code)));
                    continue;
                }
                out.push_str(&format!(
                    "{:<12} {:<13} {:>5}  {:>13}  {:>12}  {:>9}\n",
                    s.part.label(),
                    s.setting.as_str(),
                    s.pairs,
                    num(s.lacking_mean, 3),
                    num(s.having_mean, 3),
                    format!("{}/{}", s.separated, s.pairs),
                ));
            }
        }
        out.push_str("\nhow often an answer at each confidence is right (right/answers; the twins both lacking and having)\n");
        out.push_str("set          undetermined   <0.5     0.5-0.7  0.7-0.9  0.9-0.99  >=0.99   >=0.9 (wrong)\n");
        for c in report.calibration.iter().filter(|c| c.effort == *effort) {
            let cells: Vec<String> = c.buckets.iter().map(|t| format!("{:>8}", tally(*t))).collect();
            out.push_str(&format!(
                "{:<12} {:<13} {}  {}\n",
                c.set.as_str(),
                c.setting.as_str(),
                cells.join(" "),
                sure(c.at_least_0_9),
            ));
        }
        let tempered: Vec<&Tempered> = report.tempered.iter().filter(|t| t.effort == *effort).collect();
        if !tempered.is_empty() {
            out.push_str(&format!(
                "\nthe readouts read at other temperatures: each share to the power 1/T, made to sum to 1 (noul, choice and score; a share served as 0 read as {SHARE_FLOOR:e})\n"
            ));
            out.push_str("set          undetermined  temperature   <0.5     0.5-0.7  0.7-0.9  0.9-0.99  >=0.99   >=0.9 (wrong)  log loss\n");
            for t in tempered {
                let cells: Vec<String> = t.buckets.iter().map(|b| format!("{:>8}", tally(*b))).collect();
                out.push_str(&format!(
                    "{:<12} {:<13} {:>11}  {}  {:<13}  {}\n",
                    t.set.as_str(),
                    t.setting.as_str(),
                    format!("{:.2}", t.temperature),
                    cells.join(" "),
                    sure(t.at_least_0_9),
                    num(t.log_loss, 3),
                ));
            }
        }
        let fits: Vec<&Fit> = report.fits.iter().filter(|f| f.effort == *effort).collect();
        if !fits.is_empty() {
            out.push_str(&format!(
                "\nthe temperature that fits the readouts best: least log loss of the right answer's share, every set together, from {} to {}\n",
                FIT_RANGE.0, FIT_RANGE.1
            ));
            out.push_str("undetermined  readouts  temperature  log loss at 1  log loss there\n");
            for f in fits {
                out.push_str(&format!(
                    "{:<13} {:>8}  {:>11}  {:>13}  {:>14}\n",
                    f.setting.as_str(),
                    f.answers,
                    format!("{:.2}", f.temperature),
                    format!("{:.3}", f.log_loss_at_1),
                    format!("{:.3}", f.log_loss),
                ));
            }
        }
        let orders: Vec<&OrderWeight> = report.order_weight.iter().filter(|w| w.effort == *effort).collect();
        if !orders.is_empty() {
            out.push_str("\nthe options' order: each choice asked declared and reversed; averaged = each option's two shares' mean (measured, not served)\n");
            out.push_str("row                  undetermined  choices  winner changed  mean shift  right declared  right reversed  right averaged  >=0.9 (wrong) declared  averaged\n");
            for w in orders {
                out.push_str(&format!(
                    "{:<20} {:<13} {:>7}  {:>14}  {:>10}  {:>14}  {:>14}  {:>14}  {:>22}  {:>8}\n",
                    w.row.label(),
                    w.setting.as_str(),
                    w.choices,
                    w.winner_changed,
                    num(w.mean_shift, 3),
                    w.right_declared,
                    w.right_reversed,
                    w.right_averaged,
                    sure(w.sure_declared),
                    sure(w.sure_averaged),
                ));
            }
        }
    }
    render_pointing(report, &mut out);
    render_locate(report, &mut out);
    if let Some(earlier) = &report.against {
        out.push_str(&format!(
            "\nagainst `{earlier}`: each answer the earlier run gave, its log-odds against the rest then and now, the same question asked the same way\n"
        ));
        out.push_str(&format!(
            "effort  set          undetermined  compared  changed  moved >{}  mean move  largest moves (id: then -> now)\n",
            report.move_line
        ));
        for m in &report.moves {
            let largest: Vec<String> = m
                .largest
                .iter()
                .map(|l| format!("{}{}: {:.2} -> {:.2}", l.id, if l.reversed { " reversed" } else { "" }, l.before, l.now))
                .collect();
            out.push_str(&format!(
                "{:<7} {:<12} {:<13} {:>8}  {:>7}  {:>9}  {:>9}  {}\n",
                m.effort,
                m.set.as_str(),
                m.setting.as_str(),
                m.compared,
                m.changed,
                m.moved,
                num(m.mean_move, 3),
                largest.join("; "),
            ));
        }
    }
    for note in &report.notes {
        out.push_str(&format!("NOTE: {note}\n"));
    }
    for void in &report.voids {
        out.push_str(&format!("VOID: {void}\n"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn item(question: Question, expected: Expected) -> Item {
        Item {
            set: Set::Twins,
            id: "x/having".to_string(),
            question_id: sets::QUESTION_ID,
            question,
            evidence: Evidence::Json(json!("Marco has to go to school.")),
            expected,
            twin: None,
        }
    }

    fn choice() -> Question {
        Question {
            kind: Kind::Choice,
            instructions: "Which scarf?".to_string(),
            options: vec![Opt { id: "red".into(), description: "The red scarf".into() }, Opt { id: "green".into(), description: "The green scarf".into() }],
            levels: Vec::new(),
            digits: None,
            criteria: None,
        }
    }

    fn of(kind: Kind) -> Question {
        Question { kind, instructions: "How many?".to_string(), options: Vec::new(), levels: Vec::new(), digits: Some(2), criteria: None }
    }

    #[test]
    fn a_choice_keeps_its_declared_order_or_the_reverse_and_the_setting_rides_on_the_request() {
        let it = item(choice(), Expected::Option("green".into()));
        assert_eq!(
            request_body(&it, Setting::Hidden, NO_EFFORT, false),
            r#"{"state":"Marco has to go to school.","undetermined":"hidden","questions":{"q":{"type":"choice","instructions":"Which scarf?","criteria":{"red":"The red scarf","green":"The green scarf"}}}}"#
        );
        let reversed = request_body(&it, Setting::Off, "low", true);
        assert!(reversed.contains(r#""criteria":{"green":"The green scarf","red":"The red scarf"}"#), "{reversed}");
        assert!(reversed.contains(r#""undetermined":"off","reasoning_effort":"low","questions""#), "{reversed}");
        // With no setting the field is left out, for the server's default.
        assert_eq!(
            request_body_under(&it, None, "low", false),
            r#"{"state":"Marco has to go to school.","reasoning_effort":"low","questions":{"q":{"type":"choice","instructions":"Which scarf?","criteria":{"red":"The red scarf","green":"The green scarf"}}}}"#
        );
    }

    #[test]
    fn a_score_writes_its_levels_a_number_its_digits_and_an_image_is_the_whole_state() {
        let mut score = of(Kind::Score);
        score.levels = vec!["Low".into(), "High".into()];
        score.digits = None;
        assert_eq!(question_json(&score, false), r#"{"type":"score","instructions":"How many?","criteria":["Low","High"]}"#);
        assert_eq!(question_json(&of(Kind::Number), true), r#"{"type":"number","instructions":"How many?","digits":2}"#);
        let mut it = item(of(Kind::Point), Expected::Undetermined);
        it.evidence = Evidence::Image("data:image/png;base64,AAAA".into());
        assert!(request_body(&it, Setting::Off, NO_EFFORT, false).starts_with(r#"{"state":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}],"#));
    }

    #[test]
    fn a_noul_is_the_larger_of_yes_and_no_with_the_share_out_of_both() {
        let read = read_answer(Kind::Noul, &json!({"type": "noul", "noul": 0.3, "undetermined": 0.5})).unwrap();
        assert_eq!(read.given, Some(Given::Yes(true)), "yes 0.3 against no 0.2");
        assert!((read.confidence.unwrap() - 0.3).abs() < 1e-12);
        let off = read_answer(Kind::Noul, &json!({"type": "noul", "noul": 0.3})).unwrap();
        assert_eq!((off.given, off.undetermined), (Some(Given::Yes(false)), None));
    }

    #[test]
    fn a_choice_the_option_won_gives_no_value_and_a_score_its_top_level() {
        let won = read_answer(Kind::Choice, &json!({"type": "choice", "choice": null, "probabilities": {"red": 0.1, "green": 0.1}, "confidence": 0.8, "undetermined": 0.8})).unwrap();
        assert_eq!(won.given, None);
        assert!(is_right(&Expected::Undetermined, &won, DEFAULT_BOX_IOU));
        assert!(!is_right(&Expected::Option("red".into()), &won, DEFAULT_BOX_IOU));
        let score = read_answer(Kind::Score, &json!({"type": "score", "score": 1.2, "legend": {"0": "Low", "1": "Mid", "2": "High"}, "probabilities": {"0": 0.1, "1": 0.6, "2": 0.3}, "confidence": 0.7})).unwrap();
        assert_eq!((score.given, score.confidence), (Some(Given::Level("Mid".into())), Some(0.6)));
    }

    #[test]
    fn a_constrained_answer_is_as_sure_as_its_digits_together() {
        let number = json!({"type": "number", "number": 42, "uncertainty": 0.1, "digits": [{"digit": 4, "probability": 0.5}, {"digit": 2, "probability": 0.8}]});
        let read = read_answer(Kind::Number, &number).unwrap();
        assert_eq!(read.given, Some(Given::Number(42.0)));
        assert!((read.confidence.unwrap() - 0.4).abs() < 1e-12);
        let scalar = json!({"type": "scalar", "value": -4.5, "text": "-4.5", "uncertainty": 1.0, "digits": [{"digit": 4, "probability": 0.5}], "sign": {"probability": 0.5}});
        assert!((read_answer(Kind::Scalar, &scalar).unwrap().confidence.unwrap() - 0.25).abs() < 1e-12);
        let point = json!({"type": "point", "method": "chain", "pixels": {"x": 10, "y": 20}, "digits": {"x": [{"digit": 1, "probability": 0.5}], "y": [{"digit": 2, "probability": 0.5}]}});
        let read = read_answer(Kind::Point, &point).unwrap();
        assert_eq!((read.given, read.confidence), (Some(Given::Point([10.0, 20.0])), Some(0.25)));
    }

    /// GitHub #1001: the server's wire for a constrained decode with the
    /// undetermined option. No value is `null` in the kind's own key, and
    /// the answer is then as sure as "no value" was; a value is as sure as
    /// its digits times what "no value" left.
    #[test]
    fn a_constrained_answer_with_no_value_is_as_sure_as_its_share_and_one_with_a_value_as_what_it_left() {
        for (kind, answer) in [
            (Kind::Number, json!({"type": "number", "number": null, "undetermined": 0.8})),
            (Kind::Scalar, json!({"type": "scalar", "value": null, "undetermined": 0.8})),
            (Kind::Point, json!({"type": "point", "method": "chain", "pixels": null, "undetermined": 0.8})),
            (Kind::Box, json!({"type": "box", "method": "chain", "pixels": null, "undetermined": 0.8})),
        ] {
            let read = read_answer(kind, &answer).unwrap();
            assert_eq!((read.given.clone(), read.confidence, read.undetermined), (None, Some(0.8), Some(0.8)), "{answer}");
            assert!(is_right(&Expected::Undetermined, &read, DEFAULT_BOX_IOU), "{answer}");
        }
        let number = json!({"type": "number", "number": 0, "uncertainty": 0.1, "digits": [{"digit": 0, "probability": 0.5}, {"digit": 0, "probability": 0.8}], "undetermined": 0.25});
        let read = read_answer(Kind::Number, &number).unwrap();
        assert_eq!((read.given.clone(), read.undetermined), (Some(Given::Number(0.0)), Some(0.25)), "a count of zero is a value");
        assert!((read.confidence.unwrap() - 0.3).abs() < 1e-12, "0.4 of the digits, times the 0.75 no value left: {read:?}");
    }

    #[test]
    fn a_point_is_right_inside_its_region_and_a_box_from_the_iou_on() {
        let region = Expected::Region([10.0, 10.0, 20.0, 20.0]);
        let point = |x, y| Read { given: Some(Given::Point([x, y])), ..Read::default() };
        assert!(is_right(&region, &point(20.0, 10.0), DEFAULT_BOX_IOU));
        assert!(!is_right(&region, &point(21.0, 15.0), DEFAULT_BOX_IOU));
        let half = Read { given: Some(Given::Box([10.0, 10.0, 20.0, 15.0])), ..Read::default() };
        assert!(is_right(&region, &half, 0.5));
        assert!(!is_right(&region, &half, 0.51));
        assert!(!is_right(&region, &Read::default(), 0.5), "no value where the object is");
    }

    #[test]
    fn a_refusal_by_a_code_of_not_serving_is_not_a_figure_and_any_other_voids() {
        let it = item(of(Kind::Number), Expected::Number(3.0));
        let refused = json!({"error": {"type": "invalid_request_error", "code": "undetermined_unnameable", "message": "m"}});
        assert_eq!(classify(&it, 422, &refused, 0.5), Outcome::NotServed { code: "undetermined_unnameable".into() });
        let heads = json!({"error": {"code": "heads_uncalibrated_after_reasoning", "message": "a box asked of the heads takes no effort"}});
        assert_eq!(classify(&it, 422, &heads, 0.5), Outcome::NotServed { code: "heads_uncalibrated_after_reasoning".into() });
        let other = json!({"error": {"code": "malformed_request", "message": "bad"}});
        assert!(matches!(classify(&it, 422, &other, 0.5), Outcome::Void { .. }));
        let failed = json!({"answers": {"q": {"type": "error", "code": "run_cut_short", "message": "m"}}});
        assert!(matches!(classify(&it, 200, &failed, 0.5), Outcome::Failed { .. }));
        let wrong_kind = json!({"answers": {"q": {"type": "noul", "noul": 0.5}}});
        assert!(matches!(classify(&it, 200, &wrong_kind, 0.5), Outcome::Void { .. }));
    }

    #[test]
    fn the_buckets_split_at_their_edges() {
        assert_eq!([0.49, 0.5, 0.7, 0.89, 0.9, 0.99, 1.0].map(bucket), [0, 1, 2, 2, 3, 4, 4]);
    }
}
