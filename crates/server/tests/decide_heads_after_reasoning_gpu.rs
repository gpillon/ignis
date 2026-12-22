//! GitHub #1003: the 27B's attention heads **read after a reasoning** — a
//! measurement before a feature. The heads were chosen, and admitted, reading
//! at the answer's scaffold right after the question; whether they still
//! point after a hundred tokens of reasoning is what this measures, on the
//! scenes and the set they were admitted on, against the floors they were
//! admitted on, which the finding
//! (`docs/findings/2026-12-22-the-27b-heads-after-a-reasoning.md`) wrote
//! down before the first run.
//!
//! Each question is asked twice through `/v1/decide`, on one load of the
//! 27B's calibrated file (`IGNIS_ARTIFACT_27B`) in one build: as served
//! today, and with `reasoning_effort` [`EFFORT`], read at the last position
//! after the reasoning has closed and the answer's opening has been fed. The
//! load's calibration is made to admit its heads after a reasoning
//! (`point_after_reasoning`, `box_after_reasoning`, `vote_after_reasoning`)
//! whatever the table says, so the reasoned arm reads them.
//!
//! - **Points** (`IGNIS_HEADS_REASONING_SCENES`, a comma list of scene
//!   directories as `tools/pointing-scenes/` writes them): a `point` with no
//!   `method` — the head set's — inside its target, and its `extent`, which
//!   is the head `box` of the same pass (`head_answer_for`), at IoU 0.5 or
//!   more. `IGNIS_HEADS_REASONING_RANGE=<from>..<to>` asks a slice of each
//!   set, so a set at 4096 px can be asked in legs.
//! - **The vote** (`IGNIS_HEADS_REASONING_SET`, a `tools/locate-sets/`
//!   directory): each present question as a `locate` by `method: vote`,
//!   `compression: none`, right when its `segment` is a target; a question
//!   the vote refuses as too long is counted apart, as the vote's admission
//!   counted it.
//!
//! Every answer goes to `IGNIS_HEADS_REASONING_OUT` (a directory) as JSON,
//! with a summary that names each whole admission set's floors and whether
//! the reasoned arm holds them; nothing is asserted, as the verdict is the
//! finding's. The reasoning is sampled as a chat's is, from the seed the
//! server gives every request ([`SEED`]), so a run is a reading of one draw.
//!
//! A measurement run by hand, under the lock, built under the non-default
//! `measurement` feature, which no profile turns on:
//! `make gpu-run CMD='IGNIS_HEADS_REASONING_SCENES=<abs dir> IGNIS_HEADS_REASONING_OUT=<abs dir> cargo test -p ignis-server --features cuda,measurement --test decide_heads_after_reasoning_gpu -- --ignored --nocapture'`.
//! With neither variable set each test returns at once.
//! Machine-local: CI has neither the 27B's file nor a card.

#![cfg(all(feature = "cuda", feature = "measurement"))]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::{Body, to_bytes};
use axum::http::Request;
use serde::Deserialize;
use serde_json::{Value as JsonValue, json};
use tower::ServiceExt;

use ignis_artifact::machine_path;
use ignis_artifact::{FrontendSet, Reader};
use ignis_core::gpu_profile;
use ignis_server::Server;
use ignis_server::engine::Engine;
use ignis_server::media::{MediaAcquirer, MediaPolicy};
use ignis_server::runtime::{EngineShape, cuda_scheduler};
use ignis_server::telemetry::SystemClock;

fn artifact() -> PathBuf { machine_path("IGNIS_ARTIFACT_27B") }
const MODEL: &str = "qwen3.8-27b";

/// The effort every reasoned question is asked at: the 27B's template
/// default, the one the reasoned decision was measured at (GitHub #1002).
const EFFORT: &str = "medium";

/// The seed every reasoning is sampled from (`Server::with_seedless_seed`).
const SEED: u64 = 1003;

/// A set's floors, as its admission wrote them.
struct Floors {
    name: &'static str,
    point: usize,
    head_box: usize,
}

/// Spec 15's sets (`docs/findings/2026-09-23-the-sub-cell-reading-holds-through-decide.md`),
/// recognized whole by their source, side, seed and size.
fn floors_of(manifest: &Manifest, scenes: usize) -> Option<Floors> {
    let rectangles = manifest.source.as_deref().is_some_and(|s| s.starts_with("rectangles.py"));
    let floors = |name, point, head_box| Some(Floors { name, point, head_box });
    match (rectangles, manifest.side, manifest.seed?, scenes) {
        (false, 1024, 20_260_950, 240) => floors("F1", 225, 180),
        (false, 4096, 20_260_951, 240) => floors("F2", 230, 230),
        (true, 1024, 20_260_952, 120) => floors("F3", 108, 108),
        (true, 4096, 20_260_953, 60) => floors("F4", 54, 48),
        _ => None,
    }
}

/// The vote's floors on set F (`docs/findings/2026-09-27-locate-through-decide.md`):
/// set D's rates, `(hits, questions)` per family, met at that rate or above.
const VOTE_FLOORS: [(&str, usize, usize); 3] = [("logs", 41, 43), ("records", 43, 45), ("prose", 58, 67)];

#[derive(Deserialize)]
struct Manifest {
    side: u32,
    seed: Option<u64>,
    #[serde(default)]
    source: Option<String>,
    scenes: Vec<Scene>,
}

#[derive(Deserialize)]
struct Scene {
    id: String,
    image: String,
    blue_box: [i64; 4],
    instruction: String,
}

#[derive(Deserialize)]
struct LocateSet {
    seed: Option<u64>,
    questions: Vec<LocateQuestion>,
}

#[derive(Deserialize)]
struct LocateQuestion {
    id: String,
    family: String,
    absent: bool,
    /// As the set wrote it: a record's keys in their order.
    state: Box<serde_json::value::RawValue>,
    instruction: String,
    targets: Vec<usize>,
}

/// The 27B under the shape the heads were admitted under (vision, hq-e8-2b
/// with its residual window, the DFlash2 drafter at 7), every reasoning
/// sampled from [`SEED`], its calibration admitting its heads after a
/// reasoning. `None` when the profile says to skip.
struct Loaded {
    app: axum::Router,
    server: Server,
    driver: std::thread::JoinHandle<()>,
}

impl Loaded {
    fn close(self) {
        drop(self.app);
        drop(self.server);
        let _ = self.driver.join();
    }
}

fn load(path: &Path) -> Option<Loaded> {
    let shape = EngineShape {
        vision: Some(ignis_core::Vision::default()),
        speculation: Some(ignis_core::Speculation::new(ignis_core::SpeculativeBackend::Dflash2, 7).expect("dflash2-7")),
        ..EngineShape::default()
    };
    let reader = Reader::open(path).unwrap_or_else(|e| panic!("open artifact: {e}"));
    let frontend = FrontendSet::from_reader(&reader).unwrap_or_else(|e| panic!("frontend: {e}"));
    let eos = frontend.eos_token_id().expect("an eos token");
    let processor = frontend.vision_processor().unwrap_or_else(|e| panic!("vision processor: {e}"));
    let scheduler = match cuda_scheduler(path, MODEL.into(), eos, shape) {
        Ok((scheduler, _)) => scheduler,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("cuda_scheduler: {e}"));
            return None;
        }
    };
    let (engine, driver) = Engine::with_clock_and_driver(Box::new(scheduler), Arc::new(SystemClock));
    let acquirer =
        MediaAcquirer::new(Arc::new(processor.clone()), processor.options().clone(), MediaPolicy::new(false, 1 << 26));
    let provider = ignis_server::artifact_template::ArtifactTemplateProvider::new(frontend).with_vision(processor);
    let server = Server::new(engine, Box::new(provider))
        .with_media(Arc::new(acquirer))
        .with_request_timeout(Duration::from_secs(900))
        .with_seedless_seed(SEED);
    server.update_active(|model| {
        model.calibration = model.calibration.map(|calibration| ignis_core::pointing::Calibration {
            point_after_reasoning: true,
            box_after_reasoning: true,
            ..calibration
        });
        model.locate = model
            .locate
            .map(|calibration| ignis_core::locate::LocateCalibration { vote_after_reasoning: true, ..calibration });
    });
    let calibration = server.active().calibration.expect("the 27B's file is calibrated to point");
    assert!(calibration.set.is_some(), "with a head set");
    assert!(server.active().locate.is_some(), "and to locate");
    Some(Loaded { app: server.app(), server, driver })
}

/// One `/v1/decide` request: its status, its body and its wall time.
async fn decide(app: &axum::Router, body: String) -> (u16, JsonValue, f64) {
    let request = Request::builder()
        .method("POST")
        .uri("/v1/decide")
        .header("content-type", "application/json")
        .body(Body::from(body))
        .expect("a well-formed request");
    let started = Instant::now();
    let response = app.clone().oneshot(request).await.expect("the router answers");
    let status = response.status().as_u16();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.expect("a body");
    let ms = started.elapsed().as_secs_f64() * 1000.0;
    (status, serde_json::from_slice(&bytes).unwrap_or(JsonValue::Null), ms)
}

/// The reasoning fields of a request: none, or [`EFFORT`] with its text.
fn reasoning(reasoned: bool) -> String {
    match reasoned {
        true => format!(r#""reasoning_effort":"{EFFORT}","include_reasoning":true,"#),
        false => String::new(),
    }
}

fn data_uri(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::from("data:image/png;base64,");
    for chunk in bytes.chunks(3) {
        let n = chunk.iter().enumerate().fold(0u32, |n, (i, &b)| n | (b as u32) << (16 - 8 * i));
        for i in 0..4 {
            out.push(match i <= chunk.len() {
                true => ALPHABET[(n >> (18 - 6 * i) & 63) as usize] as char,
                false => '=',
            });
        }
    }
    out
}

fn iou(a: [f64; 4], b: [f64; 4]) -> f64 {
    let ix = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let iy = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = ix * iy;
    let area = |z: [f64; 4]| (z[2] - z[0]).max(0.0) * (z[3] - z[1]).max(0.0);
    if inter > 0.0 { inter / (area(a) + area(b) - inter) } else { 0.0 }
}

fn median(values: &[f64]) -> Option<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted.get(sorted.len() / 2).copied()
}

/// One arm's tally over a set.
#[derive(Default)]
struct Tally {
    asked: usize,
    inside: usize,
    boxed: usize,
    errors: usize,
    tokens: Vec<f64>,
    ms: Vec<f64>,
}

impl Tally {
    fn summary(&self) -> JsonValue {
        json!({
            "asked": self.asked,
            "inside": self.inside,
            "head_box_iou_ge_half": self.boxed,
            "errors": self.errors,
            "reasoning_tokens_mean": (!self.tokens.is_empty()).then(|| self.tokens.iter().sum::<f64>() / self.tokens.len() as f64),
            "reasoning_tokens_max": self.tokens.iter().copied().reduce(f64::max),
            "ms_median": median(&self.ms),
        })
    }
}

/// `IGNIS_HEADS_REASONING_RANGE`, or every scene.
fn range(len: usize) -> std::ops::Range<usize> {
    match std::env::var("IGNIS_HEADS_REASONING_RANGE") {
        Ok(text) => {
            let (from, to) = text.split_once("..").expect("a range is <from>..<to>");
            let from: usize = from.parse().expect("a start");
            let to: usize = to.parse().expect("an end");
            from.min(len)..to.min(len)
        }
        Err(_) => 0..len,
    }
}

fn out_dir() -> PathBuf {
    let out = std::env::var("IGNIS_HEADS_REASONING_OUT").map(PathBuf::from).unwrap_or_else(|_| std::env::temp_dir());
    std::fs::create_dir_all(&out).unwrap_or_else(|e| panic!("{}: {e}", out.display()));
    out
}

/// The admission scenes asked as served and after a reasoning: each scene's
/// `point` with no `method`, inside its target or not, and its extent's IoU.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "a measurement by hand (GitHub #1003): IGNIS_HEADS_REASONING_SCENES"]
async fn the_heads_point_after_a_reasoning_as_without() {
    let Ok(sets) = std::env::var("IGNIS_HEADS_REASONING_SCENES") else { return };
    let path = &artifact();
    if !path.exists() && gpu_profile::skip_or_fail(&format!("artifact absent: {}", path.display())) {
        return;
    }
    let Some(loaded) = load(path) else { return };
    for dir in sets.split(',').map(PathBuf::from) {
        let manifest: Manifest = serde_json::from_str(
            &std::fs::read_to_string(dir.join("manifest.json")).unwrap_or_else(|e| panic!("{}: {e}", dir.display())),
        )
        .unwrap_or_else(|e| panic!("parse the manifest: {e}"));
        let slice = range(manifest.scenes.len());
        let name = dir.file_name().and_then(|s| s.to_str()).unwrap_or("scenes").to_owned();
        let (mut plain, mut reasoned) = (Tally::default(), Tally::default());
        let mut rows = Vec::new();
        for (i, scene) in manifest.scenes[slice.clone()].iter().enumerate() {
            let bytes = std::fs::read(dir.join(&scene.image)).unwrap_or_else(|e| panic!("{}: {e}", scene.id));
            let uri = data_uri(&bytes);
            let instruction = serde_json::to_string(&scene.instruction).expect("a string");
            let b = scene.blue_box;
            let target = [b[0] as f64, b[1] as f64, b[2] as f64, b[3] as f64];
            let mut row = json!({"id": scene.id, "box": scene.blue_box});
            let mut line = format!("[{name} {}/{}] {}:", slice.start + i + 1, manifest.scenes.len(), scene.id);
            for (arm, tally) in [("plain", &mut plain), ("reasoned", &mut reasoned)] {
                let body = format!(
                    r#"{{"state":[{{"type":"image_url","image_url":{{"url":"{uri}"}}}}],"model":"{MODEL}",{}"questions":{{"q":{{"type":"point","instructions":{instruction}}}}}}}"#,
                    reasoning(arm == "reasoned")
                );
                let (status, response, ms) = decide(&loaded.app, body).await;
                assert_eq!(status, 200, "{}: {response}", scene.id);
                let answer = &response["answers"]["q"];
                tally.asked += 1;
                tally.ms.push(ms);
                if let Some(tokens) = response["usage"]["output_tokens_details"]["reasoning_tokens"].as_f64() {
                    tally.tokens.push(tokens);
                }
                if answer["type"] != "point" {
                    tally.errors += 1;
                    line.push_str(&format!(" {arm} {answer}"));
                    row[arm] = json!({"answer": answer, "ms": ms, "usage": response["usage"]});
                    continue;
                }
                assert_eq!(answer["method"], "head", "{}: the heads answer it: {answer}", scene.id);
                let (x, y) = (answer["pixels"]["x"].as_i64().expect("an x"), answer["pixels"]["y"].as_i64().expect("a y"));
                let inside = x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3];
                let e = |k: &str| answer["extent"][k].as_i64().expect("an extent corner") as f64;
                let boxed = iou([e("x0"), e("y0"), e("x1"), e("y1")], target);
                tally.inside += usize::from(inside);
                tally.boxed += usize::from(boxed >= 0.5);
                line.push_str(&format!(
                    " {arm} ({x},{y}) {} IoU {boxed:.2} {ms:.0} ms",
                    if inside { "in " } else { "OUT" }
                ));
                row[arm] = json!({"answer": answer, "inside": inside, "iou": boxed, "ms": ms, "usage": response["usage"]});
            }
            eprintln!("{line}");
            rows.push(row);
        }
        let whole = slice == (0..manifest.scenes.len());
        let floors = whole.then(|| floors_of(&manifest, manifest.scenes.len())).flatten();
        let verdict = floors.as_ref().map(|f| {
            json!({
                "set": f.name,
                "point_floor": f.point,
                "head_box_floor": f.head_box,
                "point_holds": reasoned.inside >= f.point,
                "head_box_holds": reasoned.boxed >= f.head_box,
                "plain_point_at_floor": plain.inside >= f.point,
                "plain_head_box_at_floor": plain.boxed >= f.head_box,
            })
        });
        let summary = json!({
            "set": name,
            "side": manifest.side,
            "seed": manifest.seed,
            "scenes": manifest.scenes.len(),
            "range": [slice.start, slice.end],
            "effort": EFFORT,
            "sampling_seed": SEED,
            "plain": plain.summary(),
            "reasoned": reasoned.summary(),
            "verdict": verdict,
        });
        eprintln!("summary: {summary}");
        let file = out_dir().join(format!("points-{name}-{}-{}.json", slice.start, slice.end));
        std::fs::write(&file, serde_json::to_vec_pretty(&json!({"summary": summary, "rows": rows})).unwrap())
            .unwrap_or_else(|e| panic!("write {}: {e}", file.display()));
        eprintln!("wrote {}", file.display());
    }
    loaded.close();
}

/// Set F asked of the vote as served and after a reasoning: each present
/// question's `segment`, a target or not.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "a measurement by hand (GitHub #1003): IGNIS_HEADS_REASONING_SET"]
async fn the_vote_finds_the_line_after_a_reasoning_as_without() {
    let Ok(dir) = std::env::var("IGNIS_HEADS_REASONING_SET").map(PathBuf::from) else { return };
    let path = &artifact();
    if !path.exists() && gpu_profile::skip_or_fail(&format!("artifact absent: {}", path.display())) {
        return;
    }
    let set: LocateSet = serde_json::from_str(
        &std::fs::read_to_string(dir.join("manifest.json")).unwrap_or_else(|e| panic!("{}: {e}", dir.display())),
    )
    .unwrap_or_else(|e| panic!("parse the set: {e}"));
    let Some(loaded) = load(path) else { return };
    let present: Vec<&LocateQuestion> = set.questions.iter().filter(|q| !q.absent).collect();
    let slice = range(present.len());
    let mut rows = Vec::new();
    // (family, arm) -> (served, right, too long, errors, reasoning tokens)
    let mut tallies: std::collections::BTreeMap<(String, &str), (usize, usize, usize, usize, Vec<f64>)> =
        std::collections::BTreeMap::new();
    for (i, question) in present[slice.clone()].iter().enumerate() {
        let instruction = serde_json::to_string(&question.instruction).expect("a string");
        let mut row = json!({"id": question.id, "family": question.family, "targets": question.targets});
        let mut line = format!("[{}/{}] {} {}:", slice.start + i + 1, present.len(), question.id, question.family);
        for arm in ["plain", "reasoned"] {
            let body = format!(
                r#"{{"state":{},"model":"{MODEL}",{}"questions":{{"q":{{"type":"locate","instructions":{instruction},"method":"vote","compression":"none"}}}}}}"#,
                question.state.get(),
                reasoning(arm == "reasoned")
            );
            let (status, response, ms) = decide(&loaded.app, body).await;
            let tally = tallies.entry((question.family.clone(), arm)).or_default();
            if status == 422 && response["error"]["code"] == "locate_too_long" {
                tally.2 += 1;
                line.push_str(&format!(" {arm} too long"));
                row[arm] = json!({"refused": "locate_too_long"});
                continue;
            }
            assert_eq!(status, 200, "{}: {response}", question.id);
            let answer = &response["answers"]["q"];
            if let Some(tokens) = response["usage"]["output_tokens_details"]["reasoning_tokens"].as_f64() {
                tally.4.push(tokens);
            }
            tally.0 += 1;
            let segment = answer["segment"].as_u64().map(|s| s as usize);
            let right = segment.is_some_and(|s| question.targets.contains(&s));
            tally.1 += usize::from(right);
            tally.3 += usize::from(answer["type"] != "locate");
            line.push_str(&format!(" {arm} {segment:?} {} {ms:.0} ms", if right { "right" } else { "WRONG" }));
            row[arm] = json!({"answer": answer, "right": right, "ms": ms, "usage": response["usage"]});
        }
        eprintln!("{line} targets {:?}", question.targets);
        rows.push(row);
    }
    let whole = slice == (0..present.len());
    let families: Vec<JsonValue> = VOTE_FLOORS
        .iter()
        .map(|&(family, hits, of)| {
            let arm = |arm: &str| {
                let (served, right, long, errors, tokens) =
                    tallies.get(&(family.to_owned(), arm)).cloned().unwrap_or_default();
                json!({
                    "served": served, "right": right, "too_long": long, "errors": errors,
                    "rate": (served > 0).then(|| right as f64 / served as f64),
                    "reasoning_tokens_mean": (!tokens.is_empty()).then(|| tokens.iter().sum::<f64>() / tokens.len() as f64),
                    "reasoning_tokens_max": tokens.iter().copied().reduce(f64::max),
                })
            };
            let (reasoned, plain) = (arm("reasoned"), arm("plain"));
            let floor = hits as f64 / of as f64;
            let at_floor = |summary: &JsonValue| summary["rate"].as_f64().is_some_and(|rate| rate >= floor);
            json!({
                "family": family,
                "floor": format!("{hits}/{of}"),
                "plain": plain,
                "reasoned": reasoned,
                "holds": whole.then(|| at_floor(&reasoned)),
                "plain_at_floor": whole.then(|| at_floor(&plain)),
            })
        })
        .collect();
    let summary = json!({
        "set": dir.file_name().and_then(|s| s.to_str()),
        "seed": set.seed,
        "present": present.len(),
        "range": [slice.start, slice.end],
        "effort": EFFORT,
        "sampling_seed": SEED,
        "families": families,
    });
    eprintln!("summary: {summary}");
    let file = out_dir().join(format!("vote-{}-{}.json", slice.start, slice.end));
    std::fs::write(&file, serde_json::to_vec_pretty(&json!({"summary": summary, "rows": rows})).unwrap())
        .unwrap_or_else(|e| panic!("write {}: {e}", file.display()));
    eprintln!("wrote {}", file.display());
    loaded.close();
}
