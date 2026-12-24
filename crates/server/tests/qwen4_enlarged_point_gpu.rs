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

use ignis_core::gpu_profile;
use serde_json::{Value as JsonValue, json};

#[path = "support/qwen4_point_scenes.rs"]
mod point_scenes;

use point_scenes::rule::{enlarge, inside, median_ms, native_point, verdict, Kind, Tally};
use point_scenes::{body, decide, media, pixels, quoted, Scene, Set, NVFP4, TRELLIS};

// ── the sets and the files, written before the first run ────────────────

/// The scenes in every set.
const SCENES: usize = 240;

/// GitHub #1023's set `name`: `T` (trellis) or `N` (NVFP4), the native side,
/// `B` (buttons) or `R` (rectangles).
const fn set(name: &'static str, side: u32, seed: u64, kind: Kind) -> Set {
    Set { ticket: 1023, name, width: side, height: side, seed, scenes: SCENES, kind }
}

/// One native size of a file: its two sets.
struct Rung {
    buttons: Set,
    rectangles: Set,
}

/// One standard file, its head size in pixels and its native sizes, largest
/// first.
struct Ladder {
    file: point_scenes::File,
    head_side: u32,
    rungs: [Option<Rung>; 3],
}

const FILES: [Ladder; 2] = [
    Ladder {
        file: TRELLIS,
        head_side: 2_560,
        rungs: [
            Some(Rung { buttons: set("T2048B", 2048, 202_612_232_301, Kind::Buttons), rectangles: set("T2048R", 2048, 202_612_232_302, Kind::Rectangles) }),
            Some(Rung { buttons: set("T1536B", 1536, 202_612_232_303, Kind::Buttons), rectangles: set("T1536R", 1536, 202_612_232_304, Kind::Rectangles) }),
            Some(Rung { buttons: set("T1024B", 1024, 202_612_232_305, Kind::Buttons), rectangles: set("T1024R", 1024, 202_612_232_306, Kind::Rectangles) }),
        ],
    },
    Ladder {
        file: NVFP4,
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

fn summary_path(out: &Path, ladder: &Ladder, side: u32) -> PathBuf {
    out.join(format!("1023-{}-{side}.json", ladder.file.name))
}

/// One `point` over `png`, the whole `state`, with `fields` beside its
/// instruction; the status, the answer and the request's time.
async fn point(app: &axum::Router, png: &[u8], instruction: &str, fields: &str) -> (u16, JsonValue, Duration) {
    decide(app, body(png, &format!(r#""q":{{"type":"point","instructions":{}{fields}}}"#, quoted(instruction)))).await
}

const HEADS: &str = r#","method":"head""#;
const CHAIN: &str = r#","method":"chain","undetermined":"off""#;

/// The times of one set's questions.
#[derive(Default)]
struct Times {
    heads: Vec<Duration>,
    chain: Vec<Duration>,
    enlarge: Vec<Duration>,
}

/// One set read both ways: its tally, its times.
async fn read(app: &axum::Router, ladder: &Ladder, set: &Set, scenes: &[Scene], out: &Path) -> (Tally, Times) {
    let started = Instant::now();
    let mut tally = Tally { scenes: scenes.len(), kind: set.kind, heads: 0, chain: 0 };
    let mut times = Times::default();
    let mut rows = Vec::with_capacity(scenes.len());
    for scene in scenes {
        let native = set.png(scene);
        let (enlarged, enlarging) = enlarge(&native, ladder.head_side);
        let (h_status, h, h_time) = point(app, &enlarged, &scene.instruction, HEADS).await;
        let (c_status, c, c_time) = point(app, &native, &scene.instruction, CHAIN).await;
        let (h, c) = (&h["answers"]["q"], &c["answers"]["q"]);
        assert_eq!(
            (h_status, h["method"].as_str(), c_status, c["method"].as_str()),
            (200, Some("head"), 200, Some("chain")),
            "{} {} {}: heads {h}, chain {c}",
            ladder.file.name,
            set.name,
            scene.id
        );
        let mapped = pixels(h).map(|p| native_point(p, ladder.head_side, set.width));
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
        ladder.file.name,
        set.name,
        scenes.len(),
        set.width,
        ladder.head_side,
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

/// `ladder`'s rung `index` read once: refused before the larger size's
/// summary, and after a clear miss there.
async fn read_rung(ladder: &Ladder, index: usize) {
    let Some(out) = out_dir() else {
        gpu_profile::skip_or_fail("IGNIS_ENLARGE_OUT unset: no directory for the answers and the summary");
        return;
    };
    let rung = ladder.rungs[index].as_ref().expect("a registered rung");
    let side = rung.buttons.width;
    if let Some(larger) = index.checked_sub(1).and_then(|i| ladder.rungs[i].as_ref()) {
        let path = summary_path(&out, ladder, larger.buttons.width);
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("{}: {e}: the sizes are read largest first", path.display()));
        let summary: JsonValue = serde_json::from_str(&text).expect("a summary");
        if summary["clear_miss"].as_bool().expect("the summary says whether it was a clear miss") {
            println!("{} {side} px: not read, the ladder ended at {} px on a clear miss", ladder.file.name, larger.buttons.width);
            return;
        }
    }
    let summary = summary_path(&out, ladder, side);
    assert!(!summary.exists(), "{}: this size was read already, and a set is read once", summary.display());
    let Some(buttons) = rung.buttons.scenes() else { return };
    let Some(rectangles) = rung.rectangles.scenes() else { return };
    let Some((loaded, _)) = ladder.file.load() else { return };
    let app = loaded.app();
    // One question each way on a flat image, untimed and unjudged, so the
    // first scene's times hold no first-use costs.
    let (status, ..) = point(app, &media::shade(ladder.head_side, ladder.head_side, 200), "Where is the blue button?", HEADS).await;
    assert_eq!(status, 200, "{}: the warm-up heads question", ladder.file.name);
    let (status, ..) = point(app, &media::shade(side, side, 200), "Where is the blue button?", CHAIN).await;
    assert_eq!(status, 200, "{}: the warm-up chain question", ladder.file.name);
    let (b, b_times) = read(app, ladder, &rung.buttons, &buttons, &out).await;
    let (r, r_times) = read(app, ladder, &rung.rectangles, &rectangles, &out).await;
    let v = verdict(&b, &r);
    let every = |pick: fn(&Times) -> &Vec<Duration>| [pick(&b_times).as_slice(), pick(&r_times).as_slice()].concat();
    let (heads_ms, chain_ms, enlarge_ms) =
        (median_ms(&every(|t| &t.heads)), median_ms(&every(|t| &t.chain)), median_ms(&every(|t| &t.enlarge)));
    let set_json = |t: &Tally| json!({"scenes": t.scenes, "heads": t.heads, "chain": t.chain, "floor": t.floor()});
    let summary_json = json!({
        "file": ladder.file.name, "native_side": side, "enlarged_side": ladder.head_side,
        "buttons": set_json(&b), "rectangles": set_json(&r),
        "verdict": v.word(), "floors": v.floors, "beats_chain": v.beats, "clear_miss": v.clear_miss,
        "median_ms": {"heads_request": heads_ms, "chain_request": chain_ms, "enlargement": enlarge_ms},
    });
    std::fs::write(&summary, serde_json::to_vec_pretty(&summary_json).expect("a summary serializes")).expect("the summary is written");
    println!(
        "{} {side} px -> {} px: {}: buttons {} / {} (floor {}), rectangles {} / {} (floor {}); median ms over {} questions: enlarged heads {heads_ms:.0} (+ enlargement {enlarge_ms:.0}), chain {chain_ms:.0}{}",
        ladder.file.name,
        ladder.head_side,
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

fn run(ladder: &Ladder, index: usize) {
    tokio::runtime::Runtime::new().expect("a runtime").block_on(read_rung(ladder, index));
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
