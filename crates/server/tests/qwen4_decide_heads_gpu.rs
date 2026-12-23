//! GitHub #1011: Qwen4-35B-A3B answers a `point` from its attention heads on
//! an image of at least its file's size, through `/v1/decide` on a load made
//! the way `main` makes one (`load::prepare_model` then `load::load_model`)
//! under `--profile rtx5090`, vision on, hq-e8-2b — the served readout of
//! GitHub #1020, read with the calibration GitHub #1018 recorded for the file
//! (`docs/findings/2026-12-23-qwen4-35b-a3bs-pointing-heads-by-image-size.md`).
//!
//! On each standard file, on scenes no study read — new seeds, made by the
//! makers the study's scenes were (`tools/pointing-scenes/scenes.py
//! --varied`, `rectangles.py`) — at one size above the file's served size and
//! one below it:
//!
//! - **Above**: each scene asked, in one request, a `point` with no `method`
//!   and the same `point` by `"method": "chain"` under `"undetermined":
//!   "off"` (the prompt the study's chain was read on, byte for byte the
//!   heads' own). Every answer with no `method` names `head`, and the heads
//!   are held to the study's floors and to the chain's count on the same
//!   scenes, by the study's rule: on each set at least its floor and at least
//!   the chain's count, and more than the chain over the two sets together.
//! - **Below**: each scene asked a `point` with no `method`, which the chain
//!   answers on every one; its count is printed, not floored (no bar was
//!   written for it). The heads asked by name there are refused
//!   (`image_outside_head_size`).
//! - A `box` is the chain's on every file: with no `method` it answers
//!   `chain` over an image the heads answer a `point` on, and asked of the
//!   heads it is refused (`pointing_head_unavailable`).
//!
//! **The bars, written before the first run** ([`SETS`], [`floor`]): the
//! 27B's admission floors read as rates, as the study read them at a size
//! between 1,024 px and 4,096 px — buttons 230 of 240, rectangles 216 of 240
//! for the head set's point — a count being the rate times the set's size,
//! rounded up. The fresh sets are 240 buttons and 240 rectangles above each
//! file's size, the study's own set size; 60 buttons below. A set that misses
//! its floor fails the test, and is a finding, not a bar to move.
//!
//! **The scenes** sit under `IGNIS_QWEN4_POINT_SCENES`, one directory a set
//! named as [`Set::dir`] says, made once by the commands [`Set::command`]
//! prints (seeds no earlier study used: #993's were 2026122201 to
//! 2026122214, #1018's 202612231801 to 202612231842). A set whose manifest
//! is not the one registered here — another side, seed, size or maker — is
//! refused rather than read.
//!
//! The files are the served containers the study calibrated: the NVFP4 file
//! in `IGNIS_QWEN4_NVFP4_DIR`, and the trellis file beside it.
//!
//! `IGNIS_POINT_OUT=<dir>` writes each set's answers as JSON. Machine-local:
//! CI has neither the files, the scenes nor a card. Explicit GPU profile
//! (ADR 0006): a missing file, scene set or GPU is a skip outside it, a
//! failure under it.

#![cfg(feature = "cuda")]

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use axum::body::{Body, to_bytes};
use axum::http::Request;
use ignis_artifact::packer::QWEN4_35B_A3B_NVFP4_ARTIFACT_FILE_NAME;
use ignis_core::compute::ModelFamily;
use ignis_core::gpu_profile;
use ignis_core::pointing::PointingHead;
use serde::Deserialize;
use serde_json::{Value as JsonValue, json};
use tower::ServiceExt;

#[path = "support/media.rs"]
mod media;

fn model() -> &'static str {
    ModelFamily::Qwen4_35bA3b.model_id()
}

fn scenes_root() -> PathBuf {
    ignis_artifact::machine_path("IGNIS_QWEN4_POINT_SCENES")
}

/// One pre-registered fresh set.
#[derive(Debug, Clone, Copy)]
struct Set {
    /// The study's name for it: `T` (trellis) or `N` (NVFP4), the side, `B`
    /// (buttons) or `R` (rectangles).
    name: &'static str,
    side: u32,
    seed: u64,
    scenes: usize,
    rectangles: bool,
}

impl Set {
    /// Its directory under `IGNIS_QWEN4_POINT_SCENES`.
    fn dir(&self) -> PathBuf {
        scenes_root().join(format!("1011-{}", self.name))
    }

    /// The command that makes it, run from the repository's root.
    fn command(&self) -> String {
        match self.rectangles {
            true => format!(
                "python tools/pointing-scenes/rectangles.py --side {} --seed {} --n {} --out <IGNIS_QWEN4_POINT_SCENES>/1011-{}",
                self.side, self.seed, self.scenes, self.name
            ),
            false => format!(
                "python tools/pointing-scenes/scenes.py --varied --side {} --seed {} --n {} --out <IGNIS_QWEN4_POINT_SCENES>/1011-{}",
                self.side, self.seed, self.scenes, self.name
            ),
        }
    }
}

/// One standard file, its calibration as GitHub #1018 recorded it, and its
/// sets: two above its size, one below.
struct File {
    name: &'static str,
    path: fn() -> PathBuf,
    head: PointingHead,
    served_cells: u32,
    above: [Set; 2],
    below: Set,
}

/// The served trellis file, the catalog's `qwen4_35b_a3b.ignis`: the
/// container the study calibrated and keyed, not the `.ninfer` source in
/// `IGNIS_QWEN4_DIR` it was converted from, whose content hash is another.
/// It is read beside the NVFP4 file, where the model's two served files sit.
const SERVED_TRELLIS_FILE_NAME: &str = "qwen4_35b_a3b.ignis";

fn trellis_path() -> PathBuf {
    ignis_core::flash_next::qwen4_nvfp4_dir().join(SERVED_TRELLIS_FILE_NAME)
}

fn nvfp4_path() -> PathBuf {
    ignis_core::flash_next::qwen4_nvfp4_dir().join(QWEN4_35B_A3B_NVFP4_ARTIFACT_FILE_NAME)
}

/// The sets, written before the first run. The trellis file is served from
/// 2,560 px (6,400 cells): above, 3,072 px (9,216 cells); below, 2,048 px
/// (4,096). The NVFP4 file from 2,048 px (4,096 cells): above, 2,560 px
/// (6,400); below, 1,536 px (2,304).
const SETS: [File; 2] = [
    File {
        name: "trellis",
        path: trellis_path,
        head: PointingHead { gqa_ordinal: 4, query_head: 4 },
        served_cells: 6_400,
        above: [
            Set { name: "T3072B", side: 3072, seed: 202_612_231_101, scenes: 240, rectangles: false },
            Set { name: "T3072R", side: 3072, seed: 202_612_231_102, scenes: 240, rectangles: true },
        ],
        below: Set { name: "T2048B", side: 2048, seed: 202_612_231_103, scenes: 60, rectangles: false },
    },
    File {
        name: "nvfp4",
        path: nvfp4_path,
        head: PointingHead { gqa_ordinal: 3, query_head: 3 },
        served_cells: 4_096,
        above: [
            Set { name: "N2560B", side: 2560, seed: 202_612_231_104, scenes: 240, rectangles: false },
            Set { name: "N2560R", side: 2560, seed: 202_612_231_105, scenes: 240, rectangles: true },
        ],
        below: Set { name: "N1536B", side: 1536, seed: 202_612_231_106, scenes: 60, rectangles: false },
    },
];

/// The floor a set of `scenes` is held to: the head set's point at a size
/// between 1,024 and 4,096 px, as GitHub #1018 read the 27B's admission
/// (buttons 230 of 240, rectangles 216 of 240), rounded up.
fn floor(rectangles: bool, scenes: usize) -> usize {
    let (inside, of) = match rectangles {
        true => (216, 240),
        false => (230, 240),
    };
    (inside * scenes).div_ceil(of)
}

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
    blue_box: [f64; 4],
    instruction: String,
}

/// `set`'s scenes, `None` where the profile allows a skip; a manifest that
/// is not the registered set's fails.
fn scenes(set: &Set) -> Option<Vec<Scene>> {
    let path = set.dir().join("manifest.json");
    let Ok(text) = std::fs::read_to_string(&path) else {
        gpu_profile::skip_or_fail(&format!("scenes absent: {}; make them with `{}`", path.display(), set.command()));
        return None;
    };
    let manifest: Manifest = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let rectangles = manifest.source.as_deref().is_some_and(|source| source.starts_with("rectangles.py"));
    assert_eq!(
        (manifest.side, manifest.seed, manifest.scenes.len(), rectangles),
        (set.side, Some(set.seed), set.scenes, set.rectangles),
        "{} is not the registered set {}: make it with `{}`",
        path.display(),
        set.name,
        set.command()
    );
    Some(manifest.scenes)
}

/// The model loaded; dropping it shuts it down, which releases the card.
struct Loaded {
    app: Option<axum::Router>,
    model: Option<ignis_server::ActiveModel>,
}

impl Drop for Loaded {
    fn drop(&mut self) {
        drop(self.app.take());
        if let Some(model) = self.model.take() {
            model.shut_down();
        }
    }
}

/// `main`'s load of `path` under `--profile rtx5090`, no config file read.
fn load(path: &Path) -> Option<(Loaded, Option<ignis_core::pointing::Calibration>)> {
    if !path.exists() && gpu_profile::skip_or_fail(&format!("artifact absent: {}", path.display())) {
        return None;
    }
    let args: Vec<String> =
        ["--profile", "rtx5090", "--reuse-retained-host", "0", "--model-idle-unload", "0", "--model-loop-guard", "off"]
            .map(String::from)
            .to_vec();
    let ignis_server::config::ConfigOutcome::Config(config) =
        ignis_server::config::resolve(&args, |_| None).expect("the options resolve")
    else {
        unreachable!("flags without --help are a config")
    };
    let config = ignis_server::config::Config { model: model().to_owned(), model_named: true, ..config };
    let loaded = match ignis_server::load::prepare_model(&config, path).and_then(ignis_server::load::load_model) {
        Ok(loaded) => loaded,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load {}: {e}", path.display()));
            return None;
        }
    };
    let server = ignis_server::Server::from_active(loaded.model.clone()).with_request_timeout(Duration::from_secs(180));
    let calibration = server.active().calibration;
    Some((Loaded { app: Some(server.app()), model: Some(loaded.model) }, calibration))
}

async fn decide(app: &axum::Router, body: String) -> (u16, JsonValue) {
    let request = Request::builder().method("POST").uri("/v1/decide").header("content-type", "application/json");
    let response = app.clone().oneshot(request.body(Body::from(body)).expect("a request")).await.expect("an answer");
    let status = response.status().as_u16();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.expect("a body");
    let text = String::from_utf8_lossy(&bytes).into_owned();
    (status, serde_json::from_str(&text).unwrap_or_else(|e| panic!("the response is JSON: {e}\n{text}")))
}

fn quoted(value: &str) -> String {
    serde_json::to_string(value).expect("a string serializes")
}

/// `questions` over `scene`'s image, the image the whole `state`.
fn body(set: &Set, scene: &Scene, questions: &str) -> String {
    let png = std::fs::read(set.dir().join(&scene.image)).unwrap_or_else(|e| panic!("{}: {e}", scene.image));
    format!(
        r#"{{"model":{},"state":[{{"type":"image_url","image_url":{{"url":{}}}}}],"questions":{{{questions}}}}}"#,
        quoted(model()),
        quoted(&media::data_uri(&png)),
    )
}

/// Whether `answer`'s point falls inside `scene`'s target, edges included
/// (the study's `inside`).
fn inside(answer: &JsonValue, scene: &Scene) -> bool {
    let (x, y) = (answer["pixels"]["x"].as_f64(), answer["pixels"]["y"].as_f64());
    let [left, top, right, bottom] = scene.blue_box;
    matches!((x, y), (Some(x), Some(y)) if x >= left && x <= right && y >= top && y <= bottom)
}

fn write_out(name: &str, rows: &[JsonValue]) {
    if let Ok(dir) = std::env::var("IGNIS_POINT_OUT") {
        let path = PathBuf::from(dir).join(format!("1011-{name}.json"));
        std::fs::write(&path, serde_json::to_vec_pretty(rows).expect("rows serialize")).expect("the answers are written");
    }
}

/// The heads' and the chain's counts on one set above the file's size.
struct Read {
    heads: usize,
    chain: usize,
}

async fn above(app: &axum::Router, file: &File, set: &Set, scenes: &[Scene]) -> Read {
    let started = Instant::now();
    let (mut heads, mut chain) = (0, 0);
    let mut rows = Vec::with_capacity(scenes.len());
    for scene in scenes {
        let instruction = quoted(&scene.instruction);
        let questions = format!(
            r#""heads":{{"type":"point","instructions":{instruction}}},"chain":{{"type":"point","instructions":{instruction},"method":"chain","undetermined":"off"}}"#
        );
        let (status, response) = decide(app, body(set, scene, &questions)).await;
        let (h, c) = (&response["answers"]["heads"], &response["answers"]["chain"]);
        assert_eq!(
            (status, h["method"].as_str(), c["method"].as_str()),
            (200, Some("head"), Some("chain")),
            "{} {} {}: {response}",
            file.name,
            set.name,
            scene.id
        );
        let (h_in, c_in) = (inside(h, scene), inside(c, scene));
        heads += usize::from(h_in);
        chain += usize::from(c_in);
        if !h_in {
            println!("{} {} {}: the heads miss: {} for {:?}, share {}", file.name, set.name, scene.id, h["pixels"], scene.blue_box, h["region"]["share"]);
        }
        rows.push(json!({"id": scene.id, "box": scene.blue_box, "heads": h, "chain": c, "heads_inside": h_in, "chain_inside": c_in}));
    }
    println!(
        "{} {} ({} scenes, {} px, {:.0} s): heads {heads} inside (floor {}), chain {chain}",
        file.name,
        set.name,
        scenes.len(),
        set.side,
        started.elapsed().as_secs_f64(),
        floor(set.rectangles, scenes.len()),
    );
    write_out(set.name, &rows);
    Read { heads, chain }
}

async fn below(app: &axum::Router, file: &File, set: &Set, scenes: &[Scene]) {
    let started = Instant::now();
    let mut chain = 0;
    let mut rows = Vec::with_capacity(scenes.len());
    for scene in scenes {
        let questions = format!(r#""q":{{"type":"point","instructions":{}}}"#, quoted(&scene.instruction));
        let (status, response) = decide(app, body(set, scene, &questions)).await;
        let answer = &response["answers"]["q"];
        assert_eq!((status, answer["method"].as_str()), (200, Some("chain")), "{} {} {}: {response}", file.name, set.name, scene.id);
        chain += usize::from(inside(answer, scene));
        rows.push(json!({"id": scene.id, "box": scene.blue_box, "chain": answer}));
    }
    println!(
        "{} {} ({} scenes, {} px, {:.0} s): every one the chain's, {chain} inside (reported, not floored)",
        file.name,
        set.name,
        scenes.len(),
        set.side,
        started.elapsed().as_secs_f64()
    );
    write_out(set.name, &rows);
    let scene = &scenes[0];
    let named = format!(r#""q":{{"type":"point","instructions":{},"method":"head"}}"#, quoted(&scene.instruction));
    let (status, response) = decide(app, body(set, scene, &named)).await;
    assert_eq!(
        (status, response["error"]["code"].as_str()),
        (422, Some("image_outside_head_size")),
        "{} {}: the heads by name under the file's size: {response}",
        file.name,
        set.name
    );
}

/// A `box` is the chain's: by default over an image the heads answer a
/// `point` on, and refused asked of the heads.
async fn boxes(app: &axum::Router, file: &File, set: &Set, scene: &Scene) {
    let question = format!(r#""b":{{"type":"box","instructions":{}}}"#, quoted(&scene.instruction));
    let (status, response) = decide(app, body(set, scene, &question)).await;
    assert_eq!((status, response["answers"]["b"]["method"].as_str()), (200, Some("chain")), "{}: {response}", file.name);
    let named = format!(r#""b":{{"type":"box","instructions":{},"method":"head"}}"#, quoted(&scene.instruction));
    let (status, response) = decide(app, body(set, scene, &named)).await;
    assert_eq!((status, response["error"]["code"].as_str()), (422, Some("pointing_head_unavailable")), "{}: {response}", file.name);
}

async fn holds(file: &File) {
    let Some(above_scenes) = file.above.iter().map(scenes).collect::<Option<Vec<_>>>() else {
        return;
    };
    let Some(below_scenes) = scenes(&file.below) else {
        return;
    };
    let Some((loaded, calibration)) = load(&(file.path)()) else {
        return;
    };
    let calibration = calibration.unwrap_or_else(|| panic!("{}: the file's content hash has no calibration", file.name));
    assert_eq!(calibration.head, file.head, "{}: the pointing head the study chose", file.name);
    assert_eq!(
        calibration.point_served.and_then(|served| served.default_cells),
        Some(file.served_cells),
        "{}: the size the study served",
        file.name
    );
    assert_eq!(calibration.box_served, None, "{}: no head box", file.name);
    let app = loaded.app.as_ref().expect("the app");
    let mut reads = Vec::new();
    for (set, scenes) in file.above.iter().zip(&above_scenes) {
        reads.push((set, scenes.len(), above(app, file, set, scenes).await));
    }
    boxes(app, file, &file.above[0], &above_scenes[0][0]).await;
    below(app, file, &file.below, &below_scenes).await;
    // The bars: each set at its floor and at the chain's count, and the two
    // sets together over the chain's.
    for (set, scenes, read) in &reads {
        assert!(
            read.heads >= floor(set.rectangles, *scenes),
            "MISS {} {}: the heads land inside {} of {scenes}, under the floor {}",
            file.name,
            set.name,
            read.heads,
            floor(set.rectangles, *scenes)
        );
        assert!(read.heads >= read.chain, "MISS {} {}: the heads {} under the chain's {}", file.name, set.name, read.heads, read.chain);
    }
    let (heads, chain): (usize, usize) = reads.iter().fold((0, 0), |(h, c), (_, _, read)| (h + read.heads, c + read.chain));
    assert!(heads > chain, "MISS {}: the heads {heads} over both sets, not over the chain's {chain}", file.name);
}

#[test]
#[ignore = "needs Qwen4-35B-A3B's trellis file, its fresh scenes and a GPU; run via the GPU profile (ADR 0006)"]
fn the_trellis_files_heads_hold_their_floors_above_its_size_and_the_chain_answers_below() {
    tokio::runtime::Runtime::new().expect("a runtime").block_on(holds(&SETS[0]));
}

#[test]
#[ignore = "needs Qwen4-35B-A3B's NVFP4 file, its fresh scenes and a GPU; run via the GPU profile (ADR 0006)"]
fn the_nvfp4_files_heads_hold_their_floors_above_its_size_and_the_chain_answers_below() {
    tokio::runtime::Runtime::new().expect("a runtime").block_on(holds(&SETS[1]));
}
