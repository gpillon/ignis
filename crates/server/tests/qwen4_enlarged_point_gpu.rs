//! GitHub #1023: Qwen4-35B-A3B's attention heads asked a `point` on a small
//! image **enlarged to its file's head size** — a study, not a served route.
//! The heads answer a `point` from 6,400 image cells (2,560 px square) on the
//! trellis file and from 4,096 cells (2,048 px) on the NVFP4 file (GitHub
//! #1018, served by #1011); below, the digit chain answers. This measures
//! whether a scene made at a smaller size, enlarged to the head size for the
//! `point` question alone, is answered by the heads as well as their floors
//! ask and better than the chain answers the same scene at its own size, and
//! what a question costs each way. The finding
//! (`docs/findings/2026-12-23-qwen4-35b-a3bs-pointing-heads-on-an-enlarged-image.md`)
//! wrote every bar, set and seed below before the first run.
//!
//! For every scene of a set, on one load of the file (`main`'s load under
//! `--profile rtx5090`, its calibration as recorded, unchanged):
//!
//! - **The enlarged heads**: the scene's PNG decoded and enlarged to the
//!   head size with the server's own image processor's resize (`enlarge`),
//!   sent as a lossless PNG — on the 32 px grid, so the processor resizes it
//!   no further — as the whole `state` of a request asking one `point` by
//!   `"method": "head"`; the answer's pixels mapped back to the scene's own
//!   by the scale (`native_point`) and judged against its target, edges
//!   included (`inside`).
//! - **The chain**: the scene's own PNG, the whole `state` of a request
//!   asking one `point` by `"method": "chain"` under `"undetermined":
//!   "off"`, the prompt #1018 read the chain on.
//!
//! Each request is timed from its built body to its parsed answer, through
//! the route in process: the body's parse and base64, the PNG's decode, the
//! processor, the vision encode, the prefill, and the heads' readout or the
//! chain's digits. The enlargement in the client is timed on its own: the
//! native PNG's decode and the resize, not the PNG encode a served
//! enlargement would not do.
//!
//! **The rule, written before the first run** (`floor`, `verdict`): a
//! file passes at a native size when the enlarged heads meet #1018's floors on
//! both sets of 240 (buttons 230, rectangles 216: the higher of the 27B's
//! 1,024 px and 4,096 px rates, at the head size the heads read, rounded up)
//! and **beat the chain**: at least the chain's count on each set, and more
//! over the two together. The sizes run largest first; a size where both sets
//! fall `CLEAR_MISS_SCENES` or more under their floors ends the file's
//! ladder, and the harness refuses a smaller size then, or before the larger
//! one's summary is written. Nothing is asserted on the verdict: it is the
//! finding's.
//!
//! **The scenes** sit under `IGNIS_QWEN4_POINT_SCENES`, one directory a set
//! named `1023-<set>`, made once by the commands [`Set::command`] prints
//! (seeds no earlier study or test read). A manifest that is not the
//! registered set's is refused rather than read. `IGNIS_ENLARGE_OUT=<dir>`
//! receives each set's answers and each size's summary as JSON. That
//! variable unset, a set or the file absent, or the load failing is a skip
//! outside the GPU profile and a failure under it (`gpu_profile::skip_or_fail`).
//!
//! The rule, the mapping, the median and the enlargement are
//! `support/qwen4_enlarged_point.rs`, which the server's CPU suite holds on CI
//! (`server_cpu/qwen4_enlarged_point.rs`); this file holds the registered
//! sets and files and the GPU legs. A study run by hand, under the lock,
//! built under the non-default `measurement` feature, which no profile turns
//! on; each size its own test and its own load:
//! `make gpu-run CMD='IGNIS_GPU_PROFILE=1 IGNIS_QWEN4_POINT_SCENES=<abs dir> IGNIS_ENLARGE_OUT=<abs dir> cargo test -p ignis-server --features cuda,measurement --test qwen4_enlarged_point_gpu trellis_rung_1 -- --ignored --nocapture --test-threads=1'`.
//! Machine-local: CI has neither the files, the scenes nor a card.

#![cfg(all(feature = "cuda", feature = "measurement"))]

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
#[path = "support/qwen4_enlarged_point.rs"]
mod enlarged_point;

use enlarged_point::{enlarge, inside, median_ms, native_point, verdict, Kind, Tally};

// ── the sets and the files, written before the first run ────────────────

/// The scenes in every set.
const SCENES: usize = 240;

/// One fresh set.
#[derive(Debug, Clone, Copy)]
struct Set {
    /// `T` (trellis) or `N` (NVFP4), the native side, `B` (buttons) or `R`
    /// (rectangles).
    name: &'static str,
    side: u32,
    seed: u64,
    kind: Kind,
}

impl Set {
    fn dir(&self) -> PathBuf {
        ignis_artifact::machine_path("IGNIS_QWEN4_POINT_SCENES").join(format!("1023-{}", self.name))
    }

    /// The command that makes it, run from the repository's root.
    fn command(&self) -> String {
        let maker = match self.kind {
            Kind::Rectangles => "rectangles.py",
            Kind::Buttons => "scenes.py --varied",
        };
        format!(
            "python tools/pointing-scenes/{maker} --side {} --seed {} --n {SCENES} --out <IGNIS_QWEN4_POINT_SCENES>/1023-{}",
            self.side, self.seed, self.name
        )
    }
}

/// One native size of a file: its two sets.
struct Rung {
    buttons: Set,
    rectangles: Set,
}

/// One standard file, its calibration as #1018 recorded it, its head size
/// and its native sizes, largest first.
struct File {
    name: &'static str,
    path: fn() -> PathBuf,
    head: PointingHead,
    head_cells: u32,
    head_side: u32,
    rungs: [Option<Rung>; 3],
}

/// The served trellis file, the catalog's `qwen4_35b_a3b.ignis`, beside the
/// NVFP4 file (not the `.ninfer` source in `IGNIS_QWEN4_DIR`, which no
/// calibration names).
fn trellis_path() -> PathBuf {
    ignis_core::flash_next::qwen4_nvfp4_dir().join("qwen4_35b_a3b.ignis")
}

fn nvfp4_path() -> PathBuf {
    ignis_core::flash_next::qwen4_nvfp4_dir().join(QWEN4_35B_A3B_NVFP4_ARTIFACT_FILE_NAME)
}

const fn set(name: &'static str, side: u32, seed: u64, kind: Kind) -> Set {
    Set { name, side, seed, kind }
}

const FILES: [File; 2] = [
    File {
        name: "trellis",
        path: trellis_path,
        head: PointingHead { gqa_ordinal: 4, query_head: 4 },
        head_cells: 6_400,
        head_side: 2_560,
        rungs: [
            Some(Rung { buttons: set("T2048B", 2048, 202_612_232_301, Kind::Buttons), rectangles: set("T2048R", 2048, 202_612_232_302, Kind::Rectangles) }),
            Some(Rung { buttons: set("T1536B", 1536, 202_612_232_303, Kind::Buttons), rectangles: set("T1536R", 1536, 202_612_232_304, Kind::Rectangles) }),
            Some(Rung { buttons: set("T1024B", 1024, 202_612_232_305, Kind::Buttons), rectangles: set("T1024R", 1024, 202_612_232_306, Kind::Rectangles) }),
        ],
    },
    File {
        name: "nvfp4",
        path: nvfp4_path,
        head: PointingHead { gqa_ordinal: 3, query_head: 3 },
        head_cells: 4_096,
        head_side: 2_048,
        rungs: [
            Some(Rung { buttons: set("N1536B", 1536, 202_612_232_307, Kind::Buttons), rectangles: set("N1536R", 1536, 202_612_232_308, Kind::Rectangles) }),
            Some(Rung { buttons: set("N1024B", 1024, 202_612_232_309, Kind::Buttons), rectangles: set("N1024R", 1024, 202_612_232_310, Kind::Rectangles) }),
            None,
        ],
    },
];

// ── the GPU legs ────────────────────────────────────────────────────────

fn out_dir() -> Option<PathBuf> {
    std::env::var_os("IGNIS_ENLARGE_OUT").filter(|dir| !dir.is_empty()).map(PathBuf::from)
}

fn summary_path(out: &Path, file: &File, side: u32) -> PathBuf {
    out.join(format!("1023-{}-{side}.json", file.name))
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
/// is not the registered set's is refused.
fn scenes(set: &Set) -> Option<Vec<Scene>> {
    let path = set.dir().join("manifest.json");
    let Ok(text) = std::fs::read_to_string(&path) else {
        gpu_profile::skip_or_fail(&format!("scenes absent: {}; make them with `{}`", path.display(), set.command()));
        return None;
    };
    let manifest: Manifest = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let kind = match manifest.source.as_deref().is_some_and(|source| source.starts_with("rectangles.py")) {
        true => Kind::Rectangles,
        false => Kind::Buttons,
    };
    assert_eq!(
        (manifest.side, manifest.seed, manifest.scenes.len(), kind),
        (set.side, Some(set.seed), SCENES, set.kind),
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

/// `main`'s load of `path` under `--profile rtx5090`, no config file read;
/// `None` where the profile allows a skip.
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
    let model = ModelFamily::Qwen4_35bA3b.model_id().to_owned();
    let config = ignis_server::config::Config { model, model_named: true, ..config };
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

/// One `point` over `png`, the whole `state`, with `fields` beside its
/// instruction; the status, the answer and the request's time.
async fn point(app: &axum::Router, png: &[u8], instruction: &str, fields: &str) -> (u16, JsonValue, Duration) {
    let quoted = |value: &str| serde_json::to_string(value).expect("a string serializes");
    let body = format!(
        r#"{{"model":{},"state":[{{"type":"image_url","image_url":{{"url":{}}}}}],"questions":{{"q":{{"type":"point","instructions":{}{fields}}}}}}}"#,
        quoted(ModelFamily::Qwen4_35bA3b.model_id()),
        quoted(&media::data_uri(png)),
        quoted(instruction),
    );
    let started = Instant::now();
    let request = Request::builder().method("POST").uri("/v1/decide").header("content-type", "application/json");
    let response = app.clone().oneshot(request.body(Body::from(body)).expect("a request")).await.expect("an answer");
    let status = response.status().as_u16();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.expect("a body");
    let text = String::from_utf8_lossy(&bytes).into_owned();
    let response: JsonValue = serde_json::from_str(&text).unwrap_or_else(|e| panic!("the response is JSON: {e}\n{text}"));
    (status, response, started.elapsed())
}

const HEADS: &str = r#","method":"head""#;
const CHAIN: &str = r#","method":"chain","undetermined":"off""#;

fn pixels(answer: &JsonValue) -> Option<(f64, f64)> {
    Some((answer["pixels"]["x"].as_f64()?, answer["pixels"]["y"].as_f64()?))
}

/// The times of one set's questions.
#[derive(Default)]
struct Times {
    heads: Vec<Duration>,
    chain: Vec<Duration>,
    enlarge: Vec<Duration>,
}

/// One set read both ways: its tally, its times.
async fn read(app: &axum::Router, file: &File, set: &Set, scenes: &[Scene], out: &Path) -> (Tally, Times) {
    let started = Instant::now();
    let mut tally = Tally { scenes: scenes.len(), kind: set.kind, heads: 0, chain: 0 };
    let mut times = Times::default();
    let mut rows = Vec::with_capacity(scenes.len());
    for scene in scenes {
        let native = std::fs::read(set.dir().join(&scene.image)).unwrap_or_else(|e| panic!("{}: {e}", scene.image));
        let (enlarged, enlarging) = enlarge(&native, file.head_side);
        let (h_status, h, h_time) = point(app, &enlarged, &scene.instruction, HEADS).await;
        let (c_status, c, c_time) = point(app, &native, &scene.instruction, CHAIN).await;
        let (h, c) = (&h["answers"]["q"], &c["answers"]["q"]);
        assert_eq!(
            (h_status, h["method"].as_str(), c_status, c["method"].as_str()),
            (200, Some("head"), 200, Some("chain")),
            "{} {} {}: heads {h}, chain {c}",
            file.name,
            set.name,
            scene.id
        );
        let mapped = pixels(h).map(|p| native_point(p, file.head_side, set.side));
        let (h_in, c_in) = (inside(mapped, scene.blue_box), inside(pixels(c), scene.blue_box));
        tally.heads += usize::from(h_in);
        tally.chain += usize::from(c_in);
        times.heads.push(h_time);
        times.chain.push(c_time);
        times.enlarge.push(enlarging);
        rows.push(json!({
            "id": scene.id, "box": scene.blue_box, "heads": h, "heads_native": mapped.map(|(x, y)| [x, y]),
            "chain": c, "heads_inside": h_in, "chain_inside": c_in,
            "heads_ms": h_time.as_secs_f64() * 1e3, "chain_ms": c_time.as_secs_f64() * 1e3,
            "enlarge_ms": enlarging.as_secs_f64() * 1e3, "enlarged_png_bytes": enlarged.len(), "native_png_bytes": native.len(),
        }));
    }
    println!(
        "{} {} ({} scenes, {} px enlarged to {} px, {:.0} s): enlarged heads {} inside (floor {}), chain {} on the native image; median ms: heads {:.0}, chain {:.0}, enlargement {:.0}",
        file.name,
        set.name,
        scenes.len(),
        set.side,
        file.head_side,
        started.elapsed().as_secs_f64(),
        tally.heads,
        tally.floor(),
        tally.chain,
        median_ms(&times.heads),
        median_ms(&times.chain),
        median_ms(&times.enlarge),
    );
    let path = out.join(format!("1023-{}.json", set.name));
    std::fs::write(&path, serde_json::to_vec_pretty(&rows).expect("rows serialize")).expect("the answers are written");
    (tally, times)
}

/// `file`'s rung `index` read once: refused before the larger size's
/// summary, and after a clear miss there.
async fn read_rung(file: &File, index: usize) {
    let Some(out) = out_dir() else {
        gpu_profile::skip_or_fail("IGNIS_ENLARGE_OUT unset: no directory for the answers and the summary");
        return;
    };
    let rung = file.rungs[index].as_ref().expect("a registered rung");
    let side = rung.buttons.side;
    if let Some(larger) = index.checked_sub(1).and_then(|i| file.rungs[i].as_ref()) {
        let path = summary_path(&out, file, larger.buttons.side);
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("{}: {e}: the sizes are read largest first", path.display()));
        let summary: JsonValue = serde_json::from_str(&text).expect("a summary");
        if summary["clear_miss"].as_bool().expect("the summary says whether it was a clear miss") {
            println!("{} {side} px: not read, the ladder ended at {} px on a clear miss", file.name, larger.buttons.side);
            return;
        }
    }
    let summary = summary_path(&out, file, side);
    assert!(!summary.exists(), "{}: this size was read already, and a set is read once", summary.display());
    let Some(buttons) = scenes(&rung.buttons) else { return };
    let Some(rectangles) = scenes(&rung.rectangles) else { return };
    let Some((loaded, calibration)) = load(&(file.path)()) else { return };
    let calibration = calibration.unwrap_or_else(|| panic!("{}: the file's content hash has no calibration", file.name));
    assert_eq!(calibration.head, file.head, "{}: the pointing head #1018 chose", file.name);
    assert_eq!(
        calibration.point_served.and_then(|served| served.default_cells),
        Some(file.head_cells),
        "{}: the head size #1018 served",
        file.name
    );
    let app = loaded.app.as_ref().expect("the app");
    // One question each way on a flat image, untimed and unjudged, so the
    // first scene's times hold no first-use costs.
    let (status, ..) = point(app, &media::shade(file.head_side, file.head_side, 200), "Where is the blue button?", HEADS).await;
    assert_eq!(status, 200, "{}: the warm-up heads question", file.name);
    let (status, ..) = point(app, &media::shade(side, side, 200), "Where is the blue button?", CHAIN).await;
    assert_eq!(status, 200, "{}: the warm-up chain question", file.name);
    let (b, b_times) = read(app, file, &rung.buttons, &buttons, &out).await;
    let (r, r_times) = read(app, file, &rung.rectangles, &rectangles, &out).await;
    let v = verdict(&b, &r);
    let every = |pick: fn(&Times) -> &Vec<Duration>| [pick(&b_times).as_slice(), pick(&r_times).as_slice()].concat();
    let (heads_ms, chain_ms, enlarge_ms) =
        (median_ms(&every(|t| &t.heads)), median_ms(&every(|t| &t.chain)), median_ms(&every(|t| &t.enlarge)));
    let set_json = |t: &Tally| json!({"scenes": t.scenes, "heads": t.heads, "chain": t.chain, "floor": t.floor()});
    let summary_json = json!({
        "file": file.name, "native_side": side, "enlarged_side": file.head_side,
        "buttons": set_json(&b), "rectangles": set_json(&r),
        "verdict": v.word(), "floors": v.floors, "beats_chain": v.beats, "clear_miss": v.clear_miss,
        "median_ms": {"heads_request": heads_ms, "chain_request": chain_ms, "enlargement": enlarge_ms},
    });
    std::fs::write(&summary, serde_json::to_vec_pretty(&summary_json).expect("a summary serializes")).expect("the summary is written");
    println!(
        "{} {side} px -> {} px: {}: buttons {} / {} (floor {}), rectangles {} / {} (floor {}); median ms over {} questions: enlarged heads {heads_ms:.0} (+ enlargement {enlarge_ms:.0}), chain {chain_ms:.0}{}",
        file.name,
        file.head_side,
        v.word(),
        b.heads,
        b.chain,
        b.floor(),
        r.heads,
        r.chain,
        r.floor(),
        b.scenes + r.scenes,
        if v.clear_miss { "; a clear miss: the ladder ends here" } else { "" },
    );
}

fn run(file: &File, index: usize) {
    tokio::runtime::Runtime::new().expect("a runtime").block_on(read_rung(file, index));
}

#[test]
#[ignore = "a study run by hand under the GPU lock: needs Qwen4-35B-A3B's trellis file, the sets and IGNIS_ENLARGE_OUT"]
fn trellis_rung_1_native_2048_px() {
    run(&FILES[0], 0);
}

#[test]
#[ignore = "a study run by hand under the GPU lock: needs Qwen4-35B-A3B's trellis file, the sets and IGNIS_ENLARGE_OUT"]
fn trellis_rung_2_native_1536_px() {
    run(&FILES[0], 1);
}

#[test]
#[ignore = "a study run by hand under the GPU lock: needs Qwen4-35B-A3B's trellis file, the sets and IGNIS_ENLARGE_OUT"]
fn trellis_rung_3_native_1024_px() {
    run(&FILES[0], 2);
}

#[test]
#[ignore = "a study run by hand under the GPU lock: needs Qwen4-35B-A3B's NVFP4 file, the sets and IGNIS_ENLARGE_OUT"]
fn nvfp4_rung_1_native_1536_px() {
    run(&FILES[1], 0);
}

#[test]
#[ignore = "a study run by hand under the GPU lock: needs Qwen4-35B-A3B's NVFP4 file, the sets and IGNIS_ENLARGE_OUT"]
fn nvfp4_rung_2_native_1024_px() {
    run(&FILES[1], 1);
}
