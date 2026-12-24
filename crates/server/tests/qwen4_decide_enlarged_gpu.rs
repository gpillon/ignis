//! GitHub #1027: Qwen4-35B-A3B answers a `point` from its attention heads on
//! an image below its file's head size, which the server enlarges for that
//! question alone — the route test, whose verdict decides from which size
//! each file serves it. Through `/v1/decide` on a load made the way `main`
//! makes one, under `--profile rtx5090`; the finding
//! (`docs/findings/2026-12-24-qwen4-35b-a3bs-heads-answer-a-point-on-an-image-the-server-enlarges.md`)
//! wrote every set, seed and bar below before the first run.
//!
//! On each standard file, on fresh scenes, at one size that is not square
//! between its enlarging floor and its head size, then at the floor: each
//! scene is asked a `point` with no `method`, which the heads answer, and,
//! in a request of its own, the same `point` by `"method": "chain"` under
//! `"undetermined": "off"`, both judged in the pixels of the image sent,
//! edges included. A size passes by the study's rule
//! (`point_scenes::rule::verdict`): both floors met (230 buttons and 216
//! rectangles of 240) and the chain beaten. A miss at the larger size ends
//! the run: a floor under a size that missed is not served.
//!
//! Beside them, on the same load: under the floor the chain answers and the
//! heads by name are refused; a `box` on an image between is the chain's.
//!
//! The median time of each request is printed and holds nothing: it is a
//! release build's to read (`cargo test --release`), the card held alone.
//!
//! **The uncensored files** are read by hand, at their floor alone, each by
//! its standard file's test: a hard link to it under the standard file's
//! name in a directory `IGNIS_QWEN4_NVFP4_DIR` names for the run. The file
//! is told by its content hash, printed with the verdict.
//!
//! The scenes sit under `IGNIS_QWEN4_POINT_SCENES`, each set made once by the
//! command a skip prints; `IGNIS_POINT_OUT=<dir>` writes each set's answers as
//! JSON. Machine-local, explicit GPU profile (ADR 0006): a missing file,
//! scene set or GPU is a skip outside it, a failure under it.

#![cfg(feature = "cuda")]

use std::path::PathBuf;
use std::time::{Duration, Instant};

use serde_json::json;

#[path = "support/qwen4_point_scenes.rs"]
mod point_scenes;

use point_scenes::rule::{Kind, Tally, inside, median_ms, verdict};
use point_scenes::{File, NVFP4, Scene, Set, TRELLIS, UNCENSORED_NVFP4, UNCENSORED_TRELLIS, body, decide, media, pixels, quoted};

/// One size a file is read at: its buttons and its rectangles.
struct Size {
    buttons: Set,
    rectangles: Set,
}

const fn size(names: [&'static str; 2], (width, height): (u32, u32), seed: u64) -> Size {
    Size {
        buttons: Set { ticket: 1027, name: names[0], width, height, seed, scenes: 240, kind: Kind::Buttons },
        rectangles: Set { ticket: 1027, name: names[1], width, height, seed: seed + 1, scenes: 240, kind: Kind::Rectangles },
    }
}

/// One file, the floor its images are enlarged from, a square's side under
/// it, and the sizes it is read at, largest first.
struct Leg {
    file: File,
    floor_cells: u32,
    under_the_floor: u32,
    sizes: &'static [Size],
}

/// Written before the first run. Seeds no study and no test read: #993's
/// were 2026122201 to 2026122214, #1018's 202612231801 to 202612231842,
/// #1011's 202612231101 to 06, #1021's 202612231201 to 04, #1023's
/// 202612232301 to 10. The NVFP4 file was read at 1,024 px square too
/// (N1024, seeds 202612242705 and 06), and missed the buttons' floor by two:
/// its floor is the larger size, and that set is read no more.
const TRELLIS_LEGS: [Leg; 2] = [
    Leg {
        file: TRELLIS,
        floor_cells: 2_304,
        under_the_floor: 1_504,
        sizes: &[
            size(["T2560x1440B", "T2560x1440R"], (2_560, 1_440), 202_612_242_703),
            size(["T1536B", "T1536R"], (1_536, 1_536), 202_612_242_701),
        ],
    },
    Leg {
        file: UNCENSORED_TRELLIS,
        floor_cells: 2_304,
        under_the_floor: 1_504,
        sizes: &[size(["UT1536B", "UT1536R"], (1_536, 1_536), 202_612_242_709)],
    },
];

const NVFP4_LEGS: [Leg; 2] = [
    Leg {
        file: NVFP4,
        floor_cells: 2_040,
        under_the_floor: 1_440,
        sizes: &[size(["N1920x1080B", "N1920x1080R"], (1_920, 1_080), 202_612_242_707)],
    },
    Leg {
        file: UNCENSORED_NVFP4,
        floor_cells: 2_040,
        under_the_floor: 1_440,
        sizes: &[size(["UN1920x1080B", "UN1920x1080R"], (1_920, 1_080), 202_612_242_715)],
    },
];

/// The fields a `point` is asked with: what a caller gets, and the chain.
const DEFAULT: &str = "";
const CHAIN: &str = r#","method":"chain","undetermined":"off""#;

fn question(instruction: &str, fields: &str) -> String {
    format!(r#""q":{{"type":"point","instructions":{}{fields}}}"#, quoted(instruction))
}

/// Each request's time over a size's questions.
#[derive(Default)]
struct Times {
    heads: Vec<Duration>,
    chain: Vec<Duration>,
}

/// One set asked both ways.
async fn read(app: &axum::Router, file: &File, set: &Set, scenes: &[Scene], times: &mut Times) -> Tally {
    let started = Instant::now();
    let mut tally = Tally { scenes: scenes.len(), kind: set.kind, heads: 0, chain: 0 };
    let mut rows = Vec::with_capacity(scenes.len());
    for scene in scenes {
        let png = set.png(scene);
        let (h_status, h, h_time) = decide(app, body(&png, &question(&scene.instruction, DEFAULT))).await;
        let (c_status, c, c_time) = decide(app, body(&png, &question(&scene.instruction, CHAIN))).await;
        let (h, c) = (&h["answers"]["q"], &c["answers"]["q"]);
        assert_eq!(
            (h_status, h["method"].as_str(), c_status, c["method"].as_str()),
            (200, Some("head"), 200, Some("chain")),
            "{} {} {}: heads {h}, chain {c}",
            file.name,
            set.name,
            scene.id
        );
        let (h_in, c_in) = (inside(pixels(h), scene.blue_box), inside(pixels(c), scene.blue_box));
        tally.heads += usize::from(h_in);
        tally.chain += usize::from(c_in);
        times.heads.push(h_time);
        times.chain.push(c_time);
        if !h_in {
            println!("{} {} {}: the heads miss: {} for {:?}, share {}", file.name, set.name, scene.id, h["pixels"], scene.blue_box, h["region"]["share"]);
        }
        rows.push(json!({
            "id": scene.id, "box": scene.blue_box, "heads": h, "chain": c, "heads_inside": h_in, "chain_inside": c_in,
            "heads_ms": h_time.as_secs_f64() * 1e3, "chain_ms": c_time.as_secs_f64() * 1e3,
        }));
    }
    println!(
        "{} {} ({} scenes, {} x {} px, {:.0} s): heads {} inside (floor {}), chain {}",
        file.name,
        set.name,
        scenes.len(),
        set.width,
        set.height,
        started.elapsed().as_secs_f64(),
        tally.heads,
        tally.floor(),
        tally.chain
    );
    if let Ok(dir) = std::env::var("IGNIS_POINT_OUT") {
        let path = PathBuf::from(dir).join(format!("1027-{}.json", set.name));
        std::fs::write(&path, serde_json::to_vec_pretty(&rows).expect("rows serialize")).expect("the answers are written");
    }
    tally
}

/// What the enlargement leaves as it was, on flat images: under the floor a
/// `point` is the chain's and the heads by name are refused; between the
/// floor and the head size a `box` is the chain's.
async fn unmoved(app: &axum::Router, leg: &Leg) {
    let name = leg.file.name;
    let under = media::shade(leg.under_the_floor, leg.under_the_floor, 200);
    let (status, response, _) = decide(app, body(&under, &question("the blue button", DEFAULT))).await;
    assert_eq!((status, response["answers"]["q"]["method"].as_str()), (200, Some("chain")), "{name}: under the floor: {response}");
    let (status, response, _) = decide(app, body(&under, &question("the blue button", r#","method":"head""#))).await;
    assert_eq!((status, response["error"]["code"].as_str()), (422, Some("image_outside_head_size")), "{name}: under the floor, by name: {response}");
    let Set { width, height, .. } = leg.sizes[0].buttons;
    let between = media::shade(width, height, 200);
    let (status, response, _) = decide(app, body(&between, r#""q":{"type":"box","instructions":"the blue button"}"#)).await;
    assert_eq!((status, response["answers"]["q"]["method"].as_str()), (200, Some("chain")), "{name}: a box: {response}");
}

async fn holds(legs: &[Leg]) {
    // The standard file, unless the path holds its uncensored one.
    let leg = legs.iter().find(|leg| leg.file.is_on_disk()).unwrap_or(&legs[0]);
    let file = &leg.file;
    let mut sizes = Vec::new();
    for size in leg.sizes {
        let (Some(buttons), Some(rectangles)) = (size.buttons.scenes(), size.rectangles.scenes()) else { return };
        sizes.push((size, buttons, rectangles));
    }
    let Some((loaded, calibration)) = file.load() else { return };
    let enlargement = calibration.point_served.and_then(|served| served.enlargement(false));
    assert_eq!(
        enlargement.map(|enlargement| (enlargement.from_cells, enlargement.to_cells)),
        Some((leg.floor_cells, file.head_cells)),
        "{}: the floor and the size its images are enlarged to",
        file.name
    );
    let app = loaded.app();
    // Its questions also warm the load, so the first scene's times hold no
    // first-use costs of the chain; the heads' are one flat image's.
    unmoved(app, leg).await;
    let Set { width, height, .. } = leg.sizes[0].buttons;
    let (status, ..) = decide(app, body(&media::shade(width, height, 210), &question("the blue button", DEFAULT))).await;
    assert_eq!(status, 200, "{}: the warm-up question", file.name);
    for (size, buttons, rectangles) in &sizes {
        let mut times = Times::default();
        let b = read(app, file, &size.buttons, buttons, &mut times).await;
        let r = read(app, file, &size.rectangles, rectangles, &mut times).await;
        let verdict = verdict(&b, &r);
        let said = format!(
            "{} {} x {} px: {}: buttons {} / {} (floor {}), rectangles {} / {} (floor {})",
            file.name,
            size.buttons.width,
            size.buttons.height,
            verdict.word(),
            b.heads,
            b.chain,
            b.floor(),
            r.heads,
            r.chain,
            r.floor()
        );
        println!(
            "{said}; median ms over {} questions: heads {:.0}, chain {:.0}{}",
            times.heads.len(),
            median_ms(&times.heads),
            median_ms(&times.chain),
            if cfg!(debug_assertions) { " (a debug build's, not the served time)" } else { "" }
        );
        assert!(verdict.pass(), "{said}: no floor under this size is served");
    }
}

#[test]
#[ignore = "needs Qwen4-35B-A3B's trellis file, its fresh scenes and a GPU; run via the GPU profile (ADR 0006)"]
fn the_trellis_files_heads_hold_their_floors_on_an_image_the_server_enlarges() {
    tokio::runtime::Runtime::new().expect("a runtime").block_on(holds(&TRELLIS_LEGS));
}

#[test]
#[ignore = "needs Qwen4-35B-A3B's NVFP4 file, its fresh scenes and a GPU; run via the GPU profile (ADR 0006)"]
fn the_nvfp4_files_heads_hold_their_floors_on_an_image_the_server_enlarges() {
    tokio::runtime::Runtime::new().expect("a runtime").block_on(holds(&NVFP4_LEGS));
}
