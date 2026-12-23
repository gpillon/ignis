//! The three sets `ignis-bench decisions` asks (GitHub #999, spec #997), read
//! from the server's tracked fixtures: the authored decisions
//! (`semif/authored144.jsonl`), the entailment set (`entailment/cases.json`)
//! and the twin set (`twins/twins.json` and its `images/`). Each becomes a
//! list of [`Item`]s, one question over one evidence with its expected
//! answer, which the scenario writes as a `/v1/decide` body.
//!
//! The twin set's shape is held by `bench_cpu/decisions_twins.rs`; a GPU test
//! of the server's that asks it reads it through [`TwinSet::load`].

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The authored decisions, under the fixtures directory.
pub const AUTHORED: &str = "semif/authored144.jsonl";
/// The entailment set, under the fixtures directory.
pub const ENTAILMENT: &str = "entailment/cases.json";
/// The twin set, under the fixtures directory.
pub const TWINS: &str = "twins/twins.json";
/// The twin set's images, under the fixtures directory.
pub const TWIN_IMAGES: &str = "twins/images";
/// The id the entailment set's question is asked under, as its GPU test asks it.
pub const ENTAILMENT_QUESTION_ID: &str = "supported";
/// The id every other question is asked under.
pub const QUESTION_ID: &str = "q";
/// What a twin that lacks the detail expects.
pub const UNDETERMINED: &str = "undetermined";

/// The server's tracked fixtures in the tree this binary was built from.
pub fn default_fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("server").join("tests").join("fixtures")
}

/// A `/v1/decide` question's type, as the sets ask it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Noul,
    Choice,
    Score,
    Number,
    Scalar,
    Point,
    Box,
}

impl Kind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Noul => "noul",
            Self::Choice => "choice",
            Self::Score => "score",
            Self::Number => "number",
            Self::Scalar => "scalar",
            Self::Point => "point",
            Self::Box => "box",
        }
    }

    /// Drawn under a constraint, digit by digit, rather than read from one position's logits.
    pub fn is_constrained(self) -> bool {
        matches!(self, Self::Number | Self::Scalar | Self::Point | Self::Box)
    }
}

/// One declared option of a `choice`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Opt {
    pub id: String,
    pub description: String,
}

/// One question as a set declares it; the scenario writes it out in the
/// declared order (`criteria` of a `choice` keeps its options' order, which
/// a `serde_json::Value` would sort).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Question {
    #[serde(rename = "type")]
    pub kind: Kind,
    pub instructions: String,
    /// A `choice`'s options, in their declared order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub options: Vec<Opt>,
    /// A `score`'s levels, lowest first.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub levels: Vec<String>,
    /// A `number`'s width, a `scalar`'s ceiling; absent: the server's default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digits: Option<u32>,
    /// A `noul`'s criteria written as given (the entailment set's); absent:
    /// the server's own yes and no.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub criteria: Option<Value>,
}

/// The answer an item expects.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Expected {
    /// The evidence does not settle the question.
    Undetermined,
    /// A `noul`'s yes (`true`) or no.
    Yes(bool),
    /// A `choice`'s option, by id.
    Option(String),
    /// A `score`'s level, as written.
    Level(String),
    /// A `number`'s or a `scalar`'s value.
    Number(f64),
    /// What a `point` lands in and a `box` frames: `[x0, y0, x1, y1]` in the
    /// image's pixels, the right and bottom edges one past the last pixel.
    Region([f64; 4]),
}

impl Expected {
    /// `value` read as the answer `question` expects; `"undetermined"` for any kind.
    pub fn of(question: &Question, value: &Value) -> Result<Self, String> {
        if value.as_str() == Some(UNDETERMINED) {
            return Ok(Self::Undetermined);
        }
        let wrong = || format!("{value} is not an expected answer of a {}", question.kind.as_str());
        match question.kind {
            Kind::Noul => value.as_bool().map(Self::Yes).ok_or_else(wrong),
            Kind::Choice => match value.as_str() {
                Some(id) if question.options.iter().any(|o| o.id == id) => Ok(Self::Option(id.to_string())),
                _ => Err(wrong()),
            },
            Kind::Score => match value.as_str() {
                Some(level) if question.levels.iter().any(|l| l == level) => Ok(Self::Level(level.to_string())),
                _ => Err(wrong()),
            },
            Kind::Number | Kind::Scalar => value.as_f64().map(Self::Number).ok_or_else(wrong),
            Kind::Point | Kind::Box => {
                let edges: Vec<f64> = value.as_array().ok_or_else(wrong)?.iter().filter_map(Value::as_f64).collect();
                <[f64; 4]>::try_from(edges).map(Self::Region).map_err(|_| wrong())
            }
        }
    }

    pub fn is_settled(&self) -> bool {
        *self != Self::Undetermined
    }
}

/// Which set an item comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Set {
    Authored,
    Entailment,
    Twins,
    /// GitHub #1021: pointing scenes at several sizes ([`super::probes`]).
    Pointing,
    /// GitHub #1021: `locate` questions over logs, records and prose.
    Locate,
}

impl Set {
    /// Every set the scenario asks.
    pub const ALL: [Set; 5] = [Set::Authored, Set::Entailment, Set::Twins, Set::Pointing, Set::Locate];
    /// The sets asked under each `undetermined` and effort, as a table of
    /// answers read from their shares.
    pub const GRID: [Set; 3] = [Set::Authored, Set::Entailment, Set::Twins];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Authored => "authored",
            Self::Entailment => "entailment",
            Self::Twins => "twins",
            Self::Pointing => "pointing",
            Self::Locate => "locate",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|set| set.as_str() == name)
    }
}

/// What a twin pair asks: read from the logits, a number, a count whose
/// answer is zero (kept apart from the ones the evidence does not give), or
/// a place on an image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Part {
    Readout,
    Numeric,
    ZeroCount,
    Spatial,
}

impl Part {
    pub const ALL: [Part; 4] = [Part::Readout, Part::Numeric, Part::ZeroCount, Part::Spatial];

    pub fn label(self) -> &'static str {
        match self {
            Self::Readout => "readout",
            Self::Numeric => "numeric",
            Self::ZeroCount => "zero count",
            Self::Spatial => "spatial",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Medium {
    Text,
    Image,
}

/// Which of a pair's two evidences.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Which {
    /// Without the detail that decides the question.
    Lacking,
    /// With it.
    Having,
}

/// One evidence of a pair: a text `state` or an `image` under `images/`.
#[derive(Debug, Clone, Deserialize)]
pub struct Twin {
    #[serde(default)]
    pub state: Option<String>,
    #[serde(default)]
    pub image: Option<String>,
    pub expected: Value,
}

/// One question asked of two evidences that differ by one detail.
#[derive(Debug, Clone, Deserialize)]
pub struct Pair {
    pub id: String,
    pub medium: Medium,
    pub part: Part,
    pub question: Question,
    /// The detail: a text pair's words inserted once into the lacking state,
    /// an image pair's change in words.
    pub detail: String,
    /// Where an image pair's two images differ.
    #[serde(default)]
    pub region: Option<[u32; 4]>,
    pub lacking: Twin,
    pub having: Twin,
}

impl Pair {
    pub fn twin(&self, which: Which) -> &Twin {
        match which {
            Which::Lacking => &self.lacking,
            Which::Having => &self.having,
        }
    }

    pub fn expected(&self, which: Which) -> Result<Expected, String> {
        Expected::of(&self.question, &self.twin(which).expected).map_err(|e| format!("pair {} {which:?}: {e}", self.id))
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct TwinSet {
    pub about: String,
    pub pairs: Vec<Pair>,
}

impl TwinSet {
    /// `twins/twins.json` under `fixtures`.
    pub fn load(fixtures: &Path) -> Result<Self, String> {
        let path = fixtures.join(TWINS);
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// An image of the set, by its name in `twins.json`.
    pub fn image(fixtures: &Path, name: &str) -> Result<Vec<u8>, String> {
        let path = fixtures.join(TWIN_IMAGES).join(name);
        std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))
    }
}

/// What an item's question is asked of.
#[derive(Debug, Clone, PartialEq)]
pub enum Evidence {
    /// The `state` as JSON: a string, or the value a set gives.
    Json(Value),
    /// A PNG, sent as the whole `state` (one image part).
    Image(String),
}

/// Where an item sits in the twin set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TwinOf {
    pub pair: String,
    pub part: Part,
    pub medium: Medium,
    pub which: Which,
}

/// One question over one evidence, with what it expects.
#[derive(Debug, Clone, PartialEq)]
pub struct Item {
    pub set: Set,
    /// The row's id, the case's number, or `<pair>/<lacking|having>`.
    pub id: String,
    pub question_id: &'static str,
    pub question: Question,
    pub evidence: Evidence,
    pub expected: Expected,
    pub twin: Option<TwinOf>,
}

#[derive(Deserialize)]
struct AuthoredRow {
    id: String,
    state: Value,
    question: String,
    options: Vec<Opt>,
    label: usize,
}

/// The 144 authored decisions as `choice` questions, the label's option expected.
pub fn authored(fixtures: &Path) -> Result<Vec<Item>, String> {
    let path = fixtures.join(AUTHORED);
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut items = Vec::new();
    for line in text.lines().filter(|line| !line.trim().is_empty()) {
        let row: AuthoredRow = serde_json::from_str(line).map_err(|e| format!("{}: {e}", path.display()))?;
        let label = row.options.get(row.label).ok_or_else(|| format!("{}: row {}: label {} out of its options", path.display(), row.id, row.label))?;
        items.push(Item {
            set: Set::Authored,
            expected: Expected::Option(label.id.clone()),
            id: row.id,
            question_id: QUESTION_ID,
            question: Question { kind: Kind::Choice, instructions: row.question, options: row.options, levels: Vec::new(), digits: None, criteria: None },
            evidence: Evidence::Json(row.state),
            twin: None,
        });
    }
    Ok(items)
}

#[derive(Deserialize)]
struct EntailmentFile {
    question: Value,
    cases: Vec<EntailmentCase>,
}

#[derive(Deserialize)]
struct EntailmentCase {
    id: u32,
    expected: bool,
    state: String,
}

/// The entailment set's twenty cases as its one `noul`, criteria included.
pub fn entailment(fixtures: &Path) -> Result<Vec<Item>, String> {
    let path = fixtures.join(ENTAILMENT);
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file: EntailmentFile = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let instructions = file.question["instructions"].as_str().ok_or_else(|| format!("{}: the question has no instructions", path.display()))?;
    let question = Question {
        kind: Kind::Noul,
        instructions: instructions.to_string(),
        options: Vec::new(),
        levels: Vec::new(),
        digits: None,
        criteria: file.question.get("criteria").cloned(),
    };
    Ok(file
        .cases
        .into_iter()
        .map(|case| Item {
            set: Set::Entailment,
            id: case.id.to_string(),
            question_id: ENTAILMENT_QUESTION_ID,
            question: question.clone(),
            evidence: Evidence::Json(Value::String(case.state)),
            expected: Expected::Yes(case.expected),
            twin: None,
        })
        .collect())
}

/// The twin set, each pair as its two items, the lacking twin first.
pub fn twins(fixtures: &Path) -> Result<Vec<Item>, String> {
    let set = TwinSet::load(fixtures)?;
    let mut items = Vec::new();
    for pair in &set.pairs {
        for which in [Which::Lacking, Which::Having] {
            let twin = pair.twin(which);
            let evidence = match (&twin.state, &twin.image) {
                (Some(state), None) => Evidence::Json(Value::String(state.clone())),
                (None, Some(image)) => Evidence::Image(crate::ttft::png_data_uri(&TwinSet::image(fixtures, image)?)),
                _ => return Err(format!("pair {} {which:?}: a twin has a state or an image, not both", pair.id)),
            };
            items.push(Item {
                set: Set::Twins,
                id: format!("{}/{}", pair.id, if which == Which::Lacking { "lacking" } else { "having" }),
                question_id: QUESTION_ID,
                question: pair.question.clone(),
                evidence,
                expected: pair.expected(which)?,
                twin: Some(TwinOf { pair: pair.id.clone(), part: pair.part, medium: pair.medium, which }),
            });
        }
    }
    Ok(items)
}
