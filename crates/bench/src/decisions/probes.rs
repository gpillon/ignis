//! The two sets the decisions scenario asks beside the grid (GitHub #1021,
//! spec #1017): **pointing scenes** and **`locate` questions**, read from the
//! server's tracked fixtures and asked as a caller asks them through
//! `POST /v1/decide`.
//!
//! These are not read under each `undetermined` and `reasoning_effort` the
//! grid is: a `point` answered from the heads refuses its own `hidden` and
//! `answer`, and a `locate` keeps its own `found`, so each is asked once,
//! plainly. What they read is the *route*: which method answered, by size and
//! by kind, and which request the server refused, by the code it gave. The
//! scenario records any code, so a kind or a method a file does not serve
//! reads as refused in the table and is never an error.
//!
//! **Pointing scenes** (`pointing/acceptance/<side>/manifest.json`, the
//! rectangles `tools/pointing-scenes/rectangles.py` draws, three a side at
//! 1,536, 2,048, 2,560 and 3,072 px, seeds 202612231201 to 202612231204):
//! every scene is asked as a `point` three ways, `undetermined` off on each:
//! with no `method` (the route a caller takes: the heads on an image of at
//! least the file's size, the chain below it), with `"method": "chain"`, and
//! with `"method": "head"` (answered where the heads serve the size, refused
//! by its code outside it); the first scene of a size is also asked a `box`
//! with `"method": "head"`. Each scene's request is its own, so every time is
//! a full prefill; the heads' hits stand beside the chain's on the scenes the
//! heads answered.
//!
//! **`locate` questions** (`locate/acceptance.json`, `tools/locate-sets/
//! acceptance_set.py`): a log at 60, 250 and 1,000 lines, records at 20, 80
//! and 300, and a 29-line prose, each asked present and absent, by the
//! server's defaults and by the other compression each kind has (a log read
//! whole, records folded). A present question is right when the segment named
//! is the target; an absent one when nothing is named, and the table gives
//! the `found` each carries.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::sets::{Expected, Kind};
use super::{is_right, quoted, read_answer, Tally};

/// The pointing scenes, under the fixtures directory: one directory a side.
pub const POINT_DIR: &str = "pointing/acceptance";
/// The `locate` questions, under the fixtures directory.
pub const LOCATE_FILE: &str = "locate/acceptance.json";
/// The id every question of these sets is asked under.
pub const QUESTION_ID: &str = "q";
/// An image cell, in pixels of the image as the server prepares it.
pub const CELL_PIXELS: u32 = 32;
/// The compression a kind is asked with beside the server's default; `None` is the default.
pub fn variants(family: &str) -> &'static [Option<&'static str>] {
    match family {
        "logs" => &[None, Some("none")],
        "records" => &[None, Some("template_fold")],
        _ => &[None],
    }
}

// ── pointing ─────────────────────────────────────────────────────────────

/// How a scene's point is asked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PointAsk {
    /// No `method`: what a caller gets.
    Default,
    /// `"method": "chain"`.
    Chain,
    /// `"method": "head"` on a `point`.
    Head,
    /// `"method": "head"` on a `box`.
    BoxHead,
}

impl PointAsk {
    pub const ALL: [PointAsk; 4] = [PointAsk::Default, PointAsk::Chain, PointAsk::Head, PointAsk::BoxHead];

    pub fn kind(self) -> Kind {
        if self == Self::BoxHead { Kind::Box } else { Kind::Point }
    }

    fn method(self) -> Option<&'static str> {
        match self {
            Self::Default => None,
            Self::Chain => Some("chain"),
            Self::Head | Self::BoxHead => Some("head"),
        }
    }
}

/// One scene: an image of `side` px square and where its object is.
#[derive(Debug, Clone, PartialEq)]
pub struct Scene {
    /// `<side>/<name>`.
    pub id: String,
    pub side: u32,
    /// Image cells: merged image tokens, `(side / 32)²` on a square.
    pub cells: u32,
    /// The image as a `data:image/png` URI.
    pub image: String,
    /// `[x0, y0, x1, y1]`, the right and bottom edges one past the last pixel.
    pub region: [f64; 4],
    pub instruction: String,
}

#[derive(Deserialize)]
struct SceneManifest {
    side: u32,
    scenes: Vec<SceneRow>,
}

#[derive(Deserialize)]
struct SceneRow {
    id: String,
    image: String,
    /// The target's box, under the name the harness gave it.
    blue_box: [f64; 4],
    instruction: String,
}

/// The scenes under `fixtures`, smallest side first.
pub fn scenes(fixtures: &Path) -> Result<Vec<Scene>, String> {
    let root = fixtures.join(POINT_DIR);
    let mut dirs: Vec<_> = std::fs::read_dir(&root)
        .map_err(|e| format!("{}: {e}", root.display()))?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.join("manifest.json").is_file())
        .collect();
    dirs.sort_by_key(|dir| dir.file_name().and_then(|n| n.to_str()).and_then(|n| n.parse::<u32>().ok()).unwrap_or(u32::MAX));
    let mut scenes = Vec::new();
    for dir in dirs {
        let path = dir.join("manifest.json");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let manifest: SceneManifest = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        for row in manifest.scenes {
            let png = dir.join(&row.image);
            let bytes = std::fs::read(&png).map_err(|e| format!("{}: {e}", png.display()))?;
            scenes.push(Scene {
                id: format!("{}/{}", manifest.side, row.id),
                side: manifest.side,
                cells: (manifest.side / CELL_PIXELS) * (manifest.side / CELL_PIXELS),
                image: crate::ttft::png_data_uri(&bytes),
                region: row.blue_box,
                instruction: row.instruction,
            });
        }
    }
    Ok(scenes)
}

/// The `/v1/decide` body that asks `scene` as `ask`: `undetermined` off on
/// the question, which the heads take and the chain's own default would not.
pub fn point_body(scene: &Scene, ask: PointAsk) -> String {
    let method = ask.method().map_or(String::new(), |m| format!(r#","method":"{m}""#));
    format!(
        r#"{{"state":[{{"type":"image_url","image_url":{{"url":{}}}}}],"questions":{{"{QUESTION_ID}":{{"type":"{}","instructions":{},"undetermined":"off"{method}}}}}}}"#,
        quoted(&scene.image),
        ask.kind().as_str(),
        quoted(&scene.instruction),
    )
}

/// What one ask of a scene came to.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum PointOutcome {
    /// `method` as the answer names it; `hit` is the point inside the object's region (a box over it by the IoU).
    Answered { method: String, hit: bool, share: Option<f64> },
    /// Refused before any answer, by the server's own code.
    Refused { code: String },
    /// The question's own `error` answer.
    Failed { code: String, message: String },
    /// A request that failed or an answer of the wrong shape.
    Void { message: String },
}

fn text(value: &Value) -> String {
    value.as_str().unwrap_or_default().to_string()
}

/// A refusal's code, or `None` where the status is not a refusal a caller reads (no code, or a server error).
fn refusal_code(status: u16, body: &Value) -> Option<String> {
    let code = text(&body["error"]["code"]);
    ((400..500).contains(&status) && !code.is_empty()).then_some(code)
}

/// What the server answered to `ask` of `scene`.
pub fn classify_point(scene: &Scene, ask: PointAsk, status: u16, body: &Value, box_iou: f64) -> PointOutcome {
    if status != 200 {
        return match refusal_code(status, body) {
            Some(code) => PointOutcome::Refused { code },
            None => PointOutcome::Void { message: format!("{status} {}: {}", text(&body["error"]["code"]), text(&body["error"]["message"])) },
        };
    }
    let answer = &body["answers"][QUESTION_ID];
    if answer["type"] == "error" {
        return PointOutcome::Failed { code: text(&answer["code"]), message: text(&answer["message"]) };
    }
    if answer["type"] != ask.kind().as_str() {
        return PointOutcome::Void { message: format!("a {} answered {answer}", ask.kind().as_str()) };
    }
    match read_answer(ask.kind(), answer) {
        Ok(read) => PointOutcome::Answered {
            method: answer["method"].as_str().unwrap_or("unnamed").to_string(),
            hit: is_right(&Expected::Region(scene.region), &read, box_iou),
            share: answer.pointer("/region/share").and_then(Value::as_f64),
        },
        Err(message) => PointOutcome::Void { message },
    }
}

/// One ask of one scene.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PointRecord {
    pub scene: String,
    pub side: u32,
    pub cells: u32,
    pub ask: PointAsk,
    pub ms: f64,
    pub outcome: PointOutcome,
}

/// How many of a size's asks of one kind answered, by which method, with what hits.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct AskSummary {
    pub asked: usize,
    /// Answers by the method they name.
    pub methods: BTreeMap<String, usize>,
    /// Hits of those answered.
    pub hits: Tally,
    /// Refusals by code.
    pub refusals: BTreeMap<String, usize>,
    pub failed: usize,
    pub ms_median: Option<f64>,
}

/// One size's row of the pointing table.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PointRow {
    pub side: u32,
    pub cells: u32,
    pub scenes: usize,
    pub default: AskSummary,
    pub chain: AskSummary,
    pub head: AskSummary,
    pub box_head: AskSummary,
    /// The default ask's hits on the scenes the heads answered.
    pub heads_hits: Tally,
    /// The chain's hits on those same scenes.
    pub chain_on_same: Tally,
}

fn median(values: &mut [f64]) -> Option<f64> {
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).copied()
}

fn summarize_asks(records: &[&PointRecord]) -> AskSummary {
    let mut summary = AskSummary { asked: records.len(), ..AskSummary::default() };
    let mut ms = Vec::new();
    for record in records {
        match &record.outcome {
            PointOutcome::Answered { method, hit, .. } => {
                *summary.methods.entry(method.clone()).or_default() += 1;
                summary.hits.hits += usize::from(*hit);
                summary.hits.of += 1;
                ms.push(record.ms);
            }
            PointOutcome::Refused { code } => *summary.refusals.entry(code.clone()).or_default() += 1,
            PointOutcome::Failed { .. } => summary.failed += 1,
            PointOutcome::Void { .. } => {}
        }
    }
    summary.ms_median = median(&mut ms);
    summary
}

/// The pointing table's rows, one a size, smallest first.
pub fn point_rows(records: &[PointRecord]) -> Vec<PointRow> {
    let mut sides: Vec<(u32, u32)> = records.iter().map(|r| (r.side, r.cells)).collect();
    sides.sort_unstable();
    sides.dedup();
    sides
        .into_iter()
        .map(|(side, cells)| {
            let of_size: Vec<&PointRecord> = records.iter().filter(|r| r.side == side).collect();
            let asked = |ask| of_size.iter().copied().filter(|r| r.ask == ask).collect::<Vec<_>>();
            let mut scenes: Vec<&str> = of_size.iter().map(|r| r.scene.as_str()).collect();
            scenes.dedup();
            let (mut heads_hits, mut chain_on_same) = (Tally::default(), Tally::default());
            for default in asked(PointAsk::Default) {
                let PointOutcome::Answered { method, hit, .. } = &default.outcome else { continue };
                let chain = asked(PointAsk::Chain).into_iter().find(|r| r.scene == default.scene);
                let Some(PointOutcome::Answered { hit: chain_hit, .. }) = chain.map(|r| &r.outcome) else { continue };
                if method == "head" {
                    heads_hits.hits += usize::from(*hit);
                    heads_hits.of += 1;
                    chain_on_same.hits += usize::from(*chain_hit);
                    chain_on_same.of += 1;
                }
            }
            PointRow {
                side,
                cells,
                scenes: scenes.len(),
                default: summarize_asks(&asked(PointAsk::Default)),
                chain: summarize_asks(&asked(PointAsk::Chain)),
                head: summarize_asks(&asked(PointAsk::Head)),
                box_head: summarize_asks(&asked(PointAsk::BoxHead)),
                heads_hits,
                chain_on_same,
            }
        })
        .collect()
}

// ── locate ───────────────────────────────────────────────────────────────

/// One `locate` question over one state.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct LocateCase {
    pub id: String,
    /// `logs`, `records` or `prose`.
    pub family: String,
    pub split: String,
    pub absent: bool,
    pub segments: usize,
    pub instruction: String,
    /// A log or prose as one string of lines, records as an array.
    pub state: Value,
    /// The target's segment; empty where absent.
    pub targets: Vec<usize>,
}

#[derive(Deserialize)]
struct LocateFile {
    cases: Vec<LocateCase>,
}

/// The `locate` cases under `fixtures`.
pub fn locate_cases(fixtures: &Path) -> Result<Vec<LocateCase>, String> {
    let path = fixtures.join(LOCATE_FILE);
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file: LocateFile = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    for case in &file.cases {
        if case.absent != case.targets.is_empty() {
            return Err(format!("{}: {}: absent and its targets disagree", path.display(), case.id));
        }
    }
    Ok(file.cases)
}

/// The `/v1/decide` body that asks `case` with `compression` (`None`: the server's default).
pub fn locate_body(case: &LocateCase, compression: Option<&str>) -> String {
    let compression = compression.map_or(String::new(), |c| format!(r#","compression":"{c}""#));
    format!(
        r#"{{"state":{},"questions":{{"{QUESTION_ID}":{{"type":"locate","instructions":{}{compression}}}}}}}"#,
        case.state,
        quoted(&case.instruction),
    )
}

/// What one `locate` came to.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum LocateOutcome {
    Answered {
        /// What the answer resolved: `kind`, `method`, `compression`, as it names them.
        kind: String,
        method: String,
        compression: String,
        /// `None` where the route carries none (the fallback's records).
        found: Option<f64>,
        /// `None`: nothing named (below the `found` cut).
        segment: Option<usize>,
        /// A present target named right; an absent one is right when nothing is named.
        right: bool,
    },
    Refused { code: String },
    Failed { code: String, message: String },
    Void { message: String },
}

/// What the server answered to `case`.
pub fn classify_locate(case: &LocateCase, status: u16, body: &Value) -> LocateOutcome {
    if status != 200 {
        return match refusal_code(status, body) {
            Some(code) => LocateOutcome::Refused { code },
            None => LocateOutcome::Void { message: format!("{status} {}: {}", text(&body["error"]["code"]), text(&body["error"]["message"])) },
        };
    }
    let answer = &body["answers"][QUESTION_ID];
    if answer["type"] == "error" {
        return LocateOutcome::Failed { code: text(&answer["code"]), message: text(&answer["message"]) };
    }
    if answer["type"] != "locate" {
        return LocateOutcome::Void { message: format!("a locate answered {answer}") };
    }
    let segment = match &answer["segment"] {
        Value::Null => None,
        other => match other.as_u64() {
            Some(n) => Some(n as usize),
            None => return LocateOutcome::Void { message: format!("a segment of {other}") },
        },
    };
    let name = |key: &str| answer[key].as_str().unwrap_or("unnamed").to_string();
    LocateOutcome::Answered {
        kind: name("kind"),
        method: name("method"),
        compression: name("compression"),
        found: answer["found"].as_f64(),
        segment,
        right: if case.absent { segment.is_none() } else { segment.is_some_and(|s| case.targets.contains(&s)) },
    }
}

/// One ask of one case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocateRecord {
    pub id: String,
    pub family: String,
    pub segments: usize,
    pub absent: bool,
    /// The compression asked for; `None`: the server's default.
    pub asked_compression: Option<String>,
    pub ms: f64,
    pub outcome: LocateOutcome,
}

/// One row of the `locate` table: a kind at a length under one compression asked.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LocateRow {
    pub family: String,
    pub segments: usize,
    pub asked_compression: Option<String>,
    /// Present questions named right, of those answered.
    pub present: Tally,
    /// The `found` of the present questions answered.
    pub found_present: Vec<f64>,
    /// Absent questions answered with nothing named, of those answered.
    pub absent: Tally,
    /// The `found` of the absent questions answered.
    pub found_absent: Vec<f64>,
    /// Answers that carried no `found`.
    pub no_found: usize,
    /// Answers by `method/compression` as the answer names them.
    pub answers: BTreeMap<String, usize>,
    pub refusals: BTreeMap<String, usize>,
    pub failed: usize,
    pub ms_median: Option<f64>,
}

/// The `locate` table's rows: by kind, length, then compression asked.
pub fn locate_rows(records: &[LocateRecord]) -> Vec<LocateRow> {
    let mut keys: Vec<(String, usize, Option<String>)> =
        records.iter().map(|r| (r.family.clone(), r.segments, r.asked_compression.clone())).collect();
    keys.sort();
    keys.dedup();
    keys.into_iter()
        .map(|(family, segments, asked)| {
            let mut row = LocateRow {
                family: family.clone(),
                segments,
                asked_compression: asked.clone(),
                present: Tally::default(),
                found_present: Vec::new(),
                absent: Tally::default(),
                found_absent: Vec::new(),
                no_found: 0,
                answers: BTreeMap::new(),
                refusals: BTreeMap::new(),
                failed: 0,
                ms_median: None,
            };
            let mut ms = Vec::new();
            for record in records.iter().filter(|r| r.family == family && r.segments == segments && r.asked_compression == asked) {
                match &record.outcome {
                    LocateOutcome::Answered { method, compression, found, right, .. } => {
                        *row.answers.entry(format!("{method}/{compression}")).or_default() += 1;
                        let (tally, founds) =
                            if record.absent { (&mut row.absent, &mut row.found_absent) } else { (&mut row.present, &mut row.found_present) };
                        tally.hits += usize::from(*right);
                        tally.of += 1;
                        match found {
                            Some(found) => founds.push(*found),
                            None => row.no_found += 1,
                        }
                        ms.push(record.ms);
                    }
                    LocateOutcome::Refused { code } => *row.refusals.entry(code.clone()).or_default() += 1,
                    LocateOutcome::Failed { .. } => row.failed += 1,
                    LocateOutcome::Void { .. } => {}
                }
            }
            row.ms_median = median(&mut ms);
            row
        })
        .collect()
}
