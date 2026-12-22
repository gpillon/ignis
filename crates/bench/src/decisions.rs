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

pub mod sets;

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::time::Instant;

use serde::Serialize;
use serde_json::Value;

use crate::client::HttpEndpoint;
use sets::{Evidence, Expected, Item, Kind, Opt, Part, Question, Set, TwinOf, Which};

/// The route asked.
pub const DECIDE_PATH: &str = "/v1/decide";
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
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
#[derive(Debug, Clone, PartialEq, Serialize)]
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
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Read {
    /// `None`: no value, the undetermined option won.
    pub given: Option<Given>,
    /// The probability of the answer given ([module docs](self)).
    pub confidence: Option<f64>,
    /// The undetermined option's share, where the answer carries it.
    pub undetermined: Option<f64>,
    /// A `choice`'s options' shares, by id.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub probabilities: BTreeMap<String, f64>,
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
#[derive(Debug, Clone, PartialEq, Serialize)]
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
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Record {
    pub effort: String,
    pub setting: Setting,
    pub set: Set,
    pub id: String,
    pub kind: Kind,
    #[serde(skip_serializing_if = "Option::is_none")]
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
}

/// One set's size, as asked.
#[derive(Debug, Clone, PartialEq, Serialize)]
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
    pub notes: Vec<String>,
    pub voids: Vec<String>,
    pub records: Vec<Record>,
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
                        order_weight.push(order_weight_of(effort, setting, row, &records, &reversed));
                    }
                }
                for set in Set::ALL {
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
                }
            }
        }
        self.rows = rows;
        self.separations = separations;
        self.calibration = calibration;
        self.order_weight = order_weight;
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
        !self.records.is_empty() && self.records.iter().all(|r| matches!(&r.outcome, Outcome::NotServed { code } if code == "model_unsupported"))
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

fn order_weight_of(effort: &str, setting: Setting, row: Row, declared: &[&Record], reversed: &[&Record]) -> OrderWeight {
    let mut weight = OrderWeight {
        effort: effort.to_string(),
        setting,
        row,
        choices: 0,
        winner_changed: 0,
        mean_shift: None,
        right_declared: 0,
        right_reversed: 0,
    };
    let mut shifts = Vec::new();
    for back in reversed {
        let Some(front) = declared.iter().find(|r| r.id == back.id) else { continue };
        let (Some(a), Some(b)) = (front.read(), back.read()) else { continue };
        weight.choices += 1;
        weight.winner_changed += usize::from(a.given != b.given);
        weight.right_declared += usize::from(front.right() == Some(true));
        weight.right_reversed += usize::from(back.right() == Some(true));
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

pub fn run(opts: &Options) -> Result<Report, String> {
    let ep = HttpEndpoint::new(&opts.endpoint);
    let model = ep.list_models()?.into_iter().next().ok_or("the server lists no model")?;
    let config = ep.get_json("/v1/config").ok();
    let read = |pointer: &str| config.as_ref().and_then(|c| c.pointer(pointer)).and_then(Value::as_str).map(str::to_string);
    let items = items(opts)?;
    let mut report = Report {
        schema: "ignis-decisions/1",
        endpoint: crate::small_card::redact_url(&ep.base_url),
        label: opts.label.clone().unwrap_or_else(|| model.clone()),
        model,
        wording: read("/decide/undetermined_wording"),
        default_undetermined: read("/decide/undetermined"),
        sets: opts.sets.iter().map(|&set| SetSize { set, questions: items.iter().filter(|i| i.set == set).count() }).collect(),
        settings: opts.settings.clone(),
        efforts: opts.efforts.clone(),
        orders: opts.orders,
        share_line: opts.share_line,
        box_iou: opts.box_iou,
        rows: Vec::new(),
        separations: Vec::new(),
        calibration: Vec::new(),
        order_weight: Vec::new(),
        notes: Vec::new(),
        voids: Vec::new(),
        records: Vec::new(),
    };
    // The first decision of a load pays for what the next ones reuse: its time is not read.
    if let Some(first) = items.first() {
        ep.post_text(DECIDE_PATH, request_body(first, Setting::Off, NO_EFFORT, false))?;
    }
    'run: for effort in &opts.efforts {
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
                            break 'run;
                        }
                    }
                }
            }
        }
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
    Ok(report)
}

// ── the table ────────────────────────────────────────────────────────────

fn num(value: Option<f64>, digits: usize) -> String {
    value.map_or("-".to_string(), |v| format!("{v:.digits$}"))
}

fn tally(t: Tally) -> String {
    if t.of == 0 { "-".to_string() } else { format!("{}/{}", t.hits, t.of) }
}

fn not_served(code: &Option<String>) -> String {
    format!("not served ({})", code.as_deref().unwrap_or("refused"))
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
    for effort in &report.efforts {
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
                if c.at_least_0_9.of == 0 { "-".to_string() } else { format!("{} ({})", c.at_least_0_9.of, c.at_least_0_9.of - c.at_least_0_9.hits) },
            ));
        }
        let orders: Vec<&OrderWeight> = report.order_weight.iter().filter(|w| w.effort == *effort).collect();
        if !orders.is_empty() {
            out.push_str("\nthe options' order: each choice asked declared and reversed\n");
            out.push_str("row                  undetermined  choices  winner changed  mean shift  right declared  right reversed\n");
            for w in orders {
                out.push_str(&format!(
                    "{:<20} {:<13} {:>7}  {:>14}  {:>10}  {:>14}  {:>14}\n",
                    w.row.label(),
                    w.setting.as_str(),
                    w.choices,
                    w.winner_changed,
                    num(w.mean_shift, 3),
                    w.right_declared,
                    w.right_reversed,
                ));
            }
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
