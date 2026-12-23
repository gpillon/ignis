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
//!   head size with the server's own image processor's resize ([`enlarge`]),
//!   sent as a lossless PNG — on the 32 px grid, so the processor resizes it
//!   no further — as the whole `state` of a request asking one `point` by
//!   `"method": "head"`; the answer's pixels mapped back to the scene's own
//!   by the scale ([`native_point`]) and judged against its target, edges
//!   included ([`inside`]).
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
//! **The rule, written before the first run** ([`floor`], [`verdict`]): a
//! file passes at a native size when the enlarged heads meet #1018's floors on
//! both sets of 240 (buttons 230, rectangles 216: the higher of the 27B's
//! 1,024 px and 4,096 px rates, at the head size the heads read, rounded up)
//! and **beat the chain**: at least the chain's count on each set, and more
//! over the two together. The sizes run largest first; a size where both sets
//! fall [`CLEAR_MISS_SCENES`] or more under their floors ends the file's
//! ladder, and the harness refuses a smaller size then, or before the larger
//! one's summary is written. Nothing is asserted on the verdict: it is the
//! finding's.
//!
//! **The scenes** sit under `IGNIS_QWEN4_POINT_SCENES`, one directory a set
//! named `1023-<set>`, made once by the commands [`Set::command`] prints
//! (seeds no earlier study or test read). A manifest that is not the
//! registered set's is refused rather than read. `IGNIS_ENLARGE_OUT=<dir>`
//! receives each set's answers and each size's summary as JSON; unset, each
//! GPU test returns at once.
//!
//! A study run by hand, under the lock, built under the non-default
//! `measurement` feature, which no profile turns on; one size a leg:
//! `make gpu-run CMD='IGNIS_GPU_PROFILE=1 IGNIS_QWEN4_POINT_SCENES=<abs dir> IGNIS_ENLARGE_OUT=<abs dir> ./target/x86_64-pc-windows-msvc/debug/deps/qwen4_enlarged_point_gpu-<hash>.exe trellis_rung_1 --ignored --nocapture --test-threads=1'`.
//! The tests that are not ignored hold the rule, the mapping and the
//! enlargement on the CPU. Machine-local: CI has neither the files, the
//! scenes nor a card.

#![cfg(all(feature = "cuda", feature = "measurement"))]

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use axum::body::{Body, to_bytes};
use axum::http::Request;
use ignis_artifact::packer::QWEN4_35B_A3B_NVFP4_ARTIFACT_FILE_NAME;
use ignis_core::compute::ModelFamily;
use ignis_core::pointing::PointingHead;
use serde::Deserialize;
use serde_json::{Value as JsonValue, json};
use tower::ServiceExt;

#[path = "support/media.rs"]
mod media;

// ── the rule, written before the first run ──────────────────────────────

/// The floor a set of `scenes` is held to: GitHub #1018's floor for the head
/// set's point at the size the heads read, the file's head size, between
/// 1,024 and 4,096 px — the higher of the 27B's two rates, buttons 230 of
/// 240 and rectangles 216 of 240 — rounded up.
fn floor(rectangles: bool, scenes: usize) -> usize {
    let (inside, of) = match rectangles {
        true => (216, 240),
        false => (230, 240),
    };
    (inside * scenes).div_ceil(of)
}

/// How far under its floor each set must fall for a size to be a clear miss,
/// which ends the file's ladder: 5% of a set of 240.
const CLEAR_MISS_SCENES: usize = 12;

/// One set's count: the enlarged heads' and the chain's points inside.
#[derive(Debug, Clone, Copy)]
struct Tally {
    scenes: usize,
    rectangles: bool,
    heads: usize,
    chain: usize,
}

impl Tally {
    fn floor(&self) -> usize {
        floor(self.rectangles, self.scenes)
    }
}

/// A native size's verdict, by the rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Verdict {
    /// Both sets at their floors.
    floors: bool,
    /// At least the chain's count on each set, and more over the two.
    beats: bool,
    /// Both sets [`CLEAR_MISS_SCENES`] or more under their floors.
    clear_miss: bool,
}

impl Verdict {
    fn pass(&self) -> bool {
        self.floors && self.beats
    }

    fn word(&self) -> &'static str {
        match (self.floors, self.beats) {
            (true, true) => "PASS",
            (false, true) => "MISS (floors)",
            (true, false) => "MISS (the chain)",
            (false, false) => "MISS (floors and the chain)",
        }
    }
}

fn verdict(buttons: &Tally, rectangles: &Tally) -> Verdict {
    let sets = [buttons, rectangles];
    let floors = sets.iter().all(|t| t.heads >= t.floor());
    let beats = sets.iter().all(|t| t.heads >= t.chain) && buttons.heads + rectangles.heads > buttons.chain + rectangles.chain;
    let clear_miss = sets.iter().all(|t| t.heads + CLEAR_MISS_SCENES <= t.floor());
    Verdict { floors, beats, clear_miss }
}

/// A point in the enlarged image's pixels, in the native image's: the scale
/// both sides share.
fn native_point((x, y): (f64, f64), enlarged: u32, native: u32) -> (f64, f64) {
    let scale = f64::from(native) / f64::from(enlarged);
    (x * scale, y * scale)
}

/// Whether `point` falls inside `target` (`[left, top, right, bottom]`),
/// edges included (#1018's and #1011's `inside`).
fn inside(point: Option<(f64, f64)>, [left, top, right, bottom]: [f64; 4]) -> bool {
    matches!(point, Some((x, y)) if x >= left && x <= right && y >= top && y <= bottom)
}

/// The median, in milliseconds; the mean of the middle two of an even count.
fn median_ms(times: &[Duration]) -> f64 {
    let mut ms: Vec<f64> = times.iter().map(|t| t.as_secs_f64() * 1e3).collect();
    ms.sort_by(f64::total_cmp);
    match ms.len() {
        0 => f64::NAN,
        n if n % 2 == 1 => ms[n / 2],
        n => (ms[n / 2 - 1] + ms[n / 2]) / 2.0,
    }
}

// ── the enlargement: the server's image processor's resize ──────────────

/// `png` decoded and enlarged to `side` x `side` with the resize the
/// server's image processor applies to an image off its grid
/// (`ignis_artifact::vision`'s `resize_bicubic`, the reference processor's
/// antialiased bicubic: Keys cubic convolution, a = -0.5, weights computed
/// in f64 and kept as f32, each channel accumulated in f32, a horizontal
/// pass into a u8 intermediate then a vertical one, rounded half to even),
/// restated here, as that function is not public; a test holds the two to
/// the same patches. Returns the enlarged PNG (8-bit RGB, lossless) and the
/// time of the decode and the resize.
fn enlarge(png: &[u8], side: u32) -> (Vec<u8>, Duration) {
    let started = Instant::now();
    let image = ignis_artifact::vision::decode_image(png, u64::MAX).unwrap_or_else(|e| panic!("a scene decodes: {e:?}"));
    let rgb = bicubic(&image.rgb, image.width as usize, image.height as usize, side as usize, side as usize);
    let resized = started.elapsed();
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, side, side);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        let mut writer = encoder.write_header().expect("a PNG header");
        writer.write_image_data(&rgb).expect("the PNG's pixels");
    }
    (out, resized)
}

/// Keys cubic convolution, a = -0.5.
fn cubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A
    } else {
        0.0
    }
}

/// Per output sample: its first input sample, and the range of its
/// normalized weights in `weights`.
struct Taps {
    starts: Vec<usize>,
    offsets: Vec<usize>,
    weights: Vec<f32>,
}

fn taps(input: usize, output: usize) -> Taps {
    let mut out = Taps { starts: vec![0; output], offsets: vec![0; output + 1], weights: Vec::new() };
    let scale = input as f64 / output as f64;
    let invscale = if scale >= 1.0 { 1.0 / scale } else { 1.0 };
    let support = 2.0 * if scale >= 1.0 { scale } else { 1.0 };
    for dst in 0..output {
        let center = scale * (dst as f64 + 0.5);
        let begin = ((center - support + 0.5) as i64).max(0);
        let size = ((center + support + 0.5) as i64).min(input as i64) - begin;
        out.starts[dst] = begin as usize;
        out.offsets[dst] = out.weights.len();
        let mut sum = 0.0f64;
        for j in 0..size {
            let weight = cubic(((j + begin) as f64 - center + 0.5) * invscale);
            out.weights.push(weight as f32);
            sum += weight;
        }
        let first = out.offsets[dst];
        for weight in &mut out.weights[first..] {
            *weight = (*weight as f64 / sum) as f32;
        }
    }
    out.offsets[output] = out.weights.len();
    out
}

fn to_u8(value: f32) -> u8 {
    (value as f64).round_ties_even().clamp(0.0, 255.0) as u8
}

/// The separable resize of an RGB8 frame `w` x `h` to `out_w` x `out_h`.
fn bicubic(rgb: &[u8], w: usize, h: usize, out_w: usize, out_h: usize) -> Vec<u8> {
    let (horizontal, vertical) = (taps(w, out_w), taps(h, out_h));
    let mut temp = vec![0u8; h * out_w * 3];
    for y in 0..h {
        for x in 0..out_w {
            let mut source = (y * w + horizontal.starts[x]) * 3;
            let mut value = [0.0f32; 3];
            for &weight in &horizontal.weights[horizontal.offsets[x]..horizontal.offsets[x + 1]] {
                for c in 0..3 {
                    value[c] += weight * rgb[source + c] as f32;
                }
                source += 3;
            }
            for c in 0..3 {
                temp[(y * out_w + x) * 3 + c] = to_u8(value[c]);
            }
        }
    }
    let mut out = vec![0u8; out_h * out_w * 3];
    for y in 0..out_h {
        for x in 0..out_w {
            let mut source = (vertical.starts[y] * out_w + x) * 3;
            let mut value = [0.0f32; 3];
            for &weight in &vertical.weights[vertical.offsets[y]..vertical.offsets[y + 1]] {
                for c in 0..3 {
                    value[c] += weight * temp[source + c] as f32;
                }
                source += out_w * 3;
            }
            for c in 0..3 {
                out[(y * out_w + x) * 3 + c] = to_u8(value[c]);
            }
        }
    }
    out
}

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
    rectangles: bool,
}

impl Set {
    fn dir(&self) -> PathBuf {
        ignis_artifact::machine_path("IGNIS_QWEN4_POINT_SCENES").join(format!("1023-{}", self.name))
    }

    /// The command that makes it, run from the repository's root.
    fn command(&self) -> String {
        let maker = match self.rectangles {
            true => "rectangles.py",
            false => "scenes.py --varied",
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

const fn set(name: &'static str, side: u32, seed: u64, rectangles: bool) -> Set {
    Set { name, side, seed, rectangles }
}

const FILES: [File; 2] = [
    File {
        name: "trellis",
        path: trellis_path,
        head: PointingHead { gqa_ordinal: 4, query_head: 4 },
        head_cells: 6_400,
        head_side: 2_560,
        rungs: [
            Some(Rung { buttons: set("T2048B", 2048, 202_612_232_301, false), rectangles: set("T2048R", 2048, 202_612_232_302, true) }),
            Some(Rung { buttons: set("T1536B", 1536, 202_612_232_303, false), rectangles: set("T1536R", 1536, 202_612_232_304, true) }),
            Some(Rung { buttons: set("T1024B", 1024, 202_612_232_305, false), rectangles: set("T1024R", 1024, 202_612_232_306, true) }),
        ],
    },
    File {
        name: "nvfp4",
        path: nvfp4_path,
        head: PointingHead { gqa_ordinal: 3, query_head: 3 },
        head_cells: 4_096,
        head_side: 2_048,
        rungs: [
            Some(Rung { buttons: set("N1536B", 1536, 202_612_232_307, false), rectangles: set("N1536R", 1536, 202_612_232_308, true) }),
            Some(Rung { buttons: set("N1024B", 1024, 202_612_232_309, false), rectangles: set("N1024R", 1024, 202_612_232_310, true) }),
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

/// `set`'s scenes; a manifest that is not the registered set's is refused.
fn scenes(set: &Set) -> Vec<Scene> {
    let path = set.dir().join("manifest.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{}: {e}; make the set with `{}`", path.display(), set.command()));
    let manifest: Manifest = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let rectangles = manifest.source.as_deref().is_some_and(|source| source.starts_with("rectangles.py"));
    assert_eq!(
        (manifest.side, manifest.seed, manifest.scenes.len(), rectangles),
        (set.side, Some(set.seed), SCENES, set.rectangles),
        "{} is not the registered set {}: make it with `{}`",
        path.display(),
        set.name,
        set.command()
    );
    manifest.scenes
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
fn load(path: &Path) -> (Loaded, Option<ignis_core::pointing::Calibration>) {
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
    let loaded = ignis_server::load::prepare_model(&config, path)
        .and_then(ignis_server::load::load_model)
        .unwrap_or_else(|e| panic!("load {}: {e}", path.display()));
    let server = ignis_server::Server::from_active(loaded.model.clone()).with_request_timeout(Duration::from_secs(180));
    let calibration = server.active().calibration;
    (Loaded { app: Some(server.app()), model: Some(loaded.model) }, calibration)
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
    let mut tally = Tally { scenes: scenes.len(), rectangles: set.rectangles, heads: 0, chain: 0 };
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

/// `rung` of `file` read once: refused before the larger size's summary, and
/// after a clear miss there.
async fn rung(file: &File, index: usize) {
    let Some(out) = out_dir() else {
        println!("IGNIS_ENLARGE_OUT unset: nothing read");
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
    let (buttons, rectangles) = (scenes(&rung.buttons), scenes(&rung.rectangles));
    let (loaded, calibration) = load(&(file.path)());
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
    tokio::runtime::Runtime::new().expect("a runtime").block_on(rung(file, index));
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

// ── the rule, the mapping and the enlargement, on the CPU ───────────────

fn tally(rectangles: bool, heads: usize, chain: usize) -> Tally {
    Tally { scenes: 240, rectangles, heads, chain }
}

#[test]
fn the_floors_are_the_studys_at_the_head_size() {
    assert_eq!((floor(false, 240), floor(true, 240)), (230, 216));
}

#[test]
fn a_size_passes_on_both_floors_and_over_the_chain() {
    // #1011's trellis figures at 3,072 px, and #1018's NVFP4 ones at 4,096 px:
    // level with the chain on one set, over it on the two together.
    assert_eq!(verdict(&tally(false, 231, 209), &tally(true, 239, 233)).word(), "PASS");
    assert_eq!(verdict(&tally(false, 235, 210), &tally(true, 240, 240)).word(), "PASS");
    assert!(verdict(&tally(false, 230, 229), &tally(true, 216, 216)).pass());
}

#[test]
fn a_size_misses_under_a_floor_or_level_with_the_chain() {
    // #1018's trellis file at 2,048 px: two buttons under the floor, over the chain.
    assert_eq!(verdict(&tally(false, 228, 216), &tally(true, 237, 237)).word(), "MISS (floors)");
    // Level with the chain over the two sets is not beating it.
    assert_eq!(verdict(&tally(false, 232, 232), &tally(true, 240, 240)).word(), "MISS (the chain)");
    // Under the chain on one set, over it on the two together.
    assert_eq!(verdict(&tally(false, 240, 230), &tally(true, 230, 235)).word(), "MISS (the chain)");
    assert_eq!(verdict(&tally(false, 200, 220), &tally(true, 210, 236)).word(), "MISS (floors and the chain)");
}

#[test]
fn a_clear_miss_is_both_sets_twelve_scenes_under_their_floors() {
    assert!(verdict(&tally(false, 218, 200), &tally(true, 204, 200)).clear_miss);
    assert!(!verdict(&tally(false, 219, 200), &tally(true, 204, 200)).clear_miss);
    assert!(!verdict(&tally(false, 218, 200), &tally(true, 205, 200)).clear_miss);
    // #1018's NVFP4 file at 1,536 px: thirteen buttons under, rectangles over.
    assert!(!verdict(&tally(false, 217, 209), &tally(true, 240, 237)).clear_miss);
}

#[test]
fn the_heads_point_maps_back_by_the_scale() {
    assert_eq!(native_point((1280.0, 640.0), 2560, 1024), (512.0, 256.0));
    assert_eq!(native_point((2560.0, 0.0), 2560, 2048), (2048.0, 0.0));
    assert_eq!(native_point((2047.0, 1024.0), 2048, 1536), (1535.25, 768.0));
}

#[test]
fn a_point_on_the_targets_edge_is_inside() {
    let target = [10.0, 20.0, 30.0, 40.0];
    assert!(inside(Some((10.0, 20.0)), target));
    assert!(inside(Some((30.0, 40.0)), target));
    assert!(!inside(Some((30.5, 40.0)), target));
    assert!(!inside(Some((20.0, 19.9)), target));
    assert!(!inside(None, target));
}

#[test]
fn the_median_of_an_even_count_is_the_middle_twos_mean() {
    let ms = |v: &[u64]| v.iter().map(|&m| Duration::from_millis(m)).collect::<Vec<_>>();
    assert_eq!(median_ms(&ms(&[3, 1, 2])), 2.0);
    assert_eq!(median_ms(&ms(&[4, 1, 3, 2])), 2.5);
}

/// A native RGB PNG `side` px square with edges the cubic overshoots: flat
/// blocks of opposite colours under a deterministic noise.
fn native_png(side: u32) -> Vec<u8> {
    let mut state = 0x2026_1223_u64;
    let mut rgb = Vec::with_capacity((side * side * 3) as usize);
    for y in 0..side {
        for x in 0..side {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let block = if (x / 37 + y / 53) % 2 == 0 { 250u8 } else { 5 };
            let noise = (state >> 59) as u8;
            rgb.extend([block.wrapping_add(noise), (x % 256) as u8, block ^ noise]);
        }
    }
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, side, side);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().expect("a PNG header");
        writer.write_image_data(&rgb).expect("the PNG's pixels");
    }
    out
}

/// The enlargement gives the image encoder the patches the server's own
/// processor gives when it resizes the native image to the same size (its
/// lower pixel bound raised to the head size's area): the same filter.
#[test]
fn the_enlargement_is_the_processors_own_resize() {
    for (native, head) in [(2048, 2560), (1536, 2560), (1024, 2560), (1536, 2048), (1024, 2048)] {
        let processor = media::processor(ignis_artifact::vision::ProcessorOptions {
            min_pixels: u64::from(head) * u64::from(head),
            max_pixels: 1 << 28,
            max_encoded_media_bytes: 1 << 30,
            max_decoded_pixels: 1 << 28,
            max_raw_patches: 1 << 24,
            max_vision_tokens: 1 << 20,
        });
        let png = native_png(native);
        let (enlarged, _) = enlarge(&png, head);
        let by_processor = processor.prepare_media(0, &png).expect("the processor resizes the native image");
        let by_enlargement = processor.prepare_media(0, &enlarged).expect("the processor takes the enlarged image");
        let cells = u64::from(head / 32) * u64::from(head / 32);
        assert_eq!(
            (by_processor.grid.vision_tokens(), by_enlargement.grid.vision_tokens()),
            (cells, cells),
            "{native} -> {head} px: both at the head size"
        );
        assert!(by_processor.patches == by_enlargement.patches, "{native} -> {head} px: the same patches");
    }
}
