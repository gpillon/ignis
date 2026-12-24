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
//! - **Below**: each scene asked a `point` with no `method`, which the heads
//!   answer on every one since GitHub #1027, on the image the server enlarges
//!   to the file's size; its count is printed, not floored (no bar was
//!   written for this set: `qwen4_decide_enlarged_gpu.rs` holds the floors on
//!   enlarged images, and the chain under the size they are enlarged from).
//!   The heads asked by name there answer too.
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

use std::path::PathBuf;
use std::time::Instant;

use serde_json::{Value as JsonValue, json};

#[path = "support/qwen4_point_scenes.rs"]
mod point_scenes;

use point_scenes::rule::{Kind, floor, inside};
use point_scenes::{File, NVFP4, Scene, Set, TRELLIS, body, decide, pixels, quoted};

/// One standard file's sets: two above its size, one below.
struct Sets {
    file: File,
    above: [Set; 2],
    below: Set,
}

/// GitHub #1011's set `name`: `T` (trellis) or `N` (NVFP4), the side, `B`
/// (buttons) or `R` (rectangles).
const fn set(name: &'static str, side: u32, seed: u64, scenes: usize, kind: Kind) -> Set {
    Set { ticket: 1011, name, width: side, height: side, seed, scenes, kind }
}

/// The sets, written before the first run. The trellis file is served from
/// 2,560 px (6,400 cells): above, 3,072 px (9,216 cells); below, 2,048 px
/// (4,096). The NVFP4 file from 2,048 px (4,096 cells): above, 2,560 px
/// (6,400); below, 1,536 px (2,304).
const SETS: [Sets; 2] = [
    Sets {
        file: TRELLIS,
        above: [
            set("T3072B", 3072, 202_612_231_101, 240, Kind::Buttons),
            set("T3072R", 3072, 202_612_231_102, 240, Kind::Rectangles),
        ],
        below: set("T2048B", 2048, 202_612_231_103, 60, Kind::Buttons),
    },
    Sets {
        file: NVFP4,
        above: [
            set("N2560B", 2560, 202_612_231_104, 240, Kind::Buttons),
            set("N2560R", 2560, 202_612_231_105, 240, Kind::Rectangles),
        ],
        below: set("N1536B", 1536, 202_612_231_106, 60, Kind::Buttons),
    },
];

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
        let (status, response, _) = decide(app, body(&set.png(scene), &questions)).await;
        let (h, c) = (&response["answers"]["heads"], &response["answers"]["chain"]);
        assert_eq!(
            (status, h["method"].as_str(), c["method"].as_str()),
            (200, Some("head"), Some("chain")),
            "{} {} {}: {response}",
            file.name,
            set.name,
            scene.id
        );
        let (h_in, c_in) = (inside(pixels(h), scene.blue_box), inside(pixels(c), scene.blue_box));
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
        set.width,
        started.elapsed().as_secs_f64(),
        floor(set.kind, scenes.len()),
    );
    write_out(set.name, &rows);
    Read { heads, chain }
}

async fn below(app: &axum::Router, file: &File, set: &Set, scenes: &[Scene]) {
    let started = Instant::now();
    let mut heads = 0;
    let mut rows = Vec::with_capacity(scenes.len());
    for scene in scenes {
        let questions = format!(r#""q":{{"type":"point","instructions":{}}}"#, quoted(&scene.instruction));
        let (status, response, _) = decide(app, body(&set.png(scene), &questions)).await;
        let answer = &response["answers"]["q"];
        assert_eq!((status, answer["method"].as_str()), (200, Some("head")), "{} {} {}: {response}", file.name, set.name, scene.id);
        heads += usize::from(inside(pixels(answer), scene.blue_box));
        rows.push(json!({"id": scene.id, "box": scene.blue_box, "heads": answer}));
    }
    println!(
        "{} {} ({} scenes, {} px, {:.0} s): every one the heads', on the image enlarged, {heads} inside (reported, not floored)",
        file.name,
        set.name,
        scenes.len(),
        set.width,
        started.elapsed().as_secs_f64()
    );
    write_out(set.name, &rows);
    let scene = &scenes[0];
    let named = format!(r#""q":{{"type":"point","instructions":{},"method":"head"}}"#, quoted(&scene.instruction));
    let (status, response, _) = decide(app, body(&set.png(scene), &named)).await;
    assert_eq!(
        (status, response["answers"]["q"]["method"].as_str()),
        (200, Some("head")),
        "{} {}: the heads by name under the file's size: {response}",
        file.name,
        set.name
    );
}

/// A `box` is the chain's: by default over an image the heads answer a
/// `point` on, and refused asked of the heads.
async fn boxes(app: &axum::Router, file: &File, set: &Set, scene: &Scene) {
    let question = format!(r#""b":{{"type":"box","instructions":{}}}"#, quoted(&scene.instruction));
    let (status, response, _) = decide(app, body(&set.png(scene), &question)).await;
    assert_eq!((status, response["answers"]["b"]["method"].as_str()), (200, Some("chain")), "{}: {response}", file.name);
    let named = format!(r#""b":{{"type":"box","instructions":{},"method":"head"}}"#, quoted(&scene.instruction));
    let (status, response, _) = decide(app, body(&set.png(scene), &named)).await;
    assert_eq!((status, response["error"]["code"].as_str()), (422, Some("pointing_head_unavailable")), "{}: {response}", file.name);
}

async fn holds(sets: &Sets) {
    let file = &sets.file;
    let Some(above_scenes) = sets.above.iter().map(Set::scenes).collect::<Option<Vec<_>>>() else {
        return;
    };
    let Some(below_scenes) = sets.below.scenes() else {
        return;
    };
    let Some((loaded, calibration)) = file.load() else {
        return;
    };
    assert_eq!(calibration.box_served, None, "{}: no head box", file.name);
    let app = loaded.app();
    let mut reads = Vec::new();
    for (set, scenes) in sets.above.iter().zip(&above_scenes) {
        reads.push((set, scenes.len(), above(app, file, set, scenes).await));
    }
    boxes(app, file, &sets.above[0], &above_scenes[0][0]).await;
    below(app, file, &sets.below, &below_scenes).await;
    // The bars: each set at its floor and at the chain's count, and the two
    // sets together over the chain's.
    for (set, scenes, read) in &reads {
        assert!(
            read.heads >= floor(set.kind, *scenes),
            "MISS {} {}: the heads land inside {} of {scenes}, under the floor {}",
            file.name,
            set.name,
            read.heads,
            floor(set.kind, *scenes)
        );
        assert!(read.heads >= read.chain, "MISS {} {}: the heads {} under the chain's {}", file.name, set.name, read.heads, read.chain);
    }
    let (heads, chain): (usize, usize) = reads.iter().fold((0, 0), |(h, c), (_, _, read)| (h + read.heads, c + read.chain));
    assert!(heads > chain, "MISS {}: the heads {heads} over both sets, not over the chain's {chain}", file.name);
}

#[test]
#[ignore = "needs Qwen4-35B-A3B's trellis file, its fresh scenes and a GPU; run via the GPU profile (ADR 0006)"]
fn the_trellis_files_heads_hold_their_floors_above_its_size_and_answer_below_it() {
    tokio::runtime::Runtime::new().expect("a runtime").block_on(holds(&SETS[0]));
}

#[test]
#[ignore = "needs Qwen4-35B-A3B's NVFP4 file, its fresh scenes and a GPU; run via the GPU profile (ADR 0006)"]
fn the_nvfp4_files_heads_hold_their_floors_above_its_size_and_answer_below_it() {
    tokio::runtime::Runtime::new().expect("a runtime").block_on(holds(&SETS[1]));
}
