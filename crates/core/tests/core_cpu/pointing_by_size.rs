//! Qwen4-35B-A3B's heads answer a `point` by the image's size (GitHub
//! #1011): the calibrations GitHub #1018 recorded, keyed to each file's
//! content hash; the size rule each reading is served by, in image cells;
//! a configuration field overriding a calibrated size; and the reading of a
//! map whose keys the attention did not all read, which past 2,051 keys
//! comes back `-inf` for a key Qwen4-35B-A3B's indexer did not list
//! (GitHub #1020) and carries no mass, as the study read it.

use std::path::PathBuf;

use ignis_core::ArtifactHash;
use ignis_core::pointing::{
    Calibration, EnlargeCellsUnmeasured, CalibratedEnlargement, Enlargement, HeadCellsUnmeasured, PointingHead, Served, UnreadKeys, calibration, read_anchored,
    read_anchored_with, read_head_map, read_head_map_with,
};
use serde_json::Value;

/// The four records `tools/pointing-scenes/calibrate.py record` wrote for
/// GitHub #1018: the trellis and NVFP4 files, and their uncensored files.
const RECORDS: [&str; 4] = ["c6e64547", "a090c014", "c05fa615", "6aa9216c"];

fn record(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/pointing-scenes")
        .join(format!("pointing-heads-qwen4-{name}.json"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// `[layer, head]` as the records write a head: backbone layer `4k + 3`.
fn head_of(pair: &Value) -> PointingHead {
    let layer = pair[0].as_u64().expect("a layer") as u32;
    assert_eq!(layer % 4, 3, "an attention layer is 4k + 3: {pair}");
    PointingHead { gqa_ordinal: (layer - 3) / 4, query_head: pair[1].as_u64().expect("a head") as u32 }
}

/// The sizes a record serves a reading from, `enlarged` the images under
/// them it answers on enlarged (GitHub #1027).
fn served_of(value: &Value, enlarged: Option<CalibratedEnlargement>) -> Option<Served> {
    if value.is_null() {
        return None;
    }
    let cells = |key: &str| value[key].as_u64().map(|cells| cells as u32);
    Some(Served {
        default_cells: cells("default_cells"),
        named_cells: cells("named_cells").expect("a reading served is served by name"),
        largest_cells: cells("largest_cells"),
        enlarged,
    })
}

fn enlarged_of(value: &Value) -> Option<CalibratedEnlargement> {
    let cells = |key: &str| value[key].as_u64().unwrap_or_else(|| panic!("{key} in {value}")) as u32;
    (!value.is_null()).then(|| CalibratedEnlargement { from_cells: cells("from_cells"), to_cells: cells("to_cells") })
}

fn calibrated(name: &str) -> (Value, Calibration) {
    let record = record(name);
    let hash = record["artifact_content_hash"].as_str().expect("a content hash");
    assert!(hash.starts_with(name), "{name}: {hash}");
    let found = calibration(ArtifactHash::from_hex(hash).expect("a content hash")).unwrap_or_else(|| panic!("{name}: the table has no calibration for {hash}"));
    (record, found)
}

/// Each file the study recorded is in the table under its own content
/// hash, with the record's pointing head, its head set in its order, its
/// fallback cells on every grid it measured, and its served sizes.
#[test]
fn each_qwen4_file_carries_the_calibration_its_record_names() {
    for name in RECORDS {
        let (record, found) = calibrated(name);
        assert_eq!(found.head, head_of(&record["anchor"]), "{name}: the pointing head");
        let set = found.set.unwrap_or_else(|| panic!("{name}: a head set"));
        let heads: Vec<PointingHead> = record["heads"].as_array().expect("heads").iter().map(head_of).collect();
        assert_eq!(set.heads, heads.as_slice(), "{name}: the set, in the record's order");
        for (grid, cells) in record["fallback_cells"].as_object().expect("fallback cells") {
            let (rows, cols) = grid.split_once('x').expect("RxC");
            let (rows, cols): (u32, u32) = (rows.parse().unwrap(), cols.parse().unwrap());
            let cells: Vec<u32> = cells.as_array().unwrap().iter().map(|c| c.as_u64().unwrap() as u32).collect();
            assert_eq!(set.fallback_cells(rows, cols), cells, "{name}: the fallback cells of {grid}");
        }
        assert_eq!(set.fallback_cells(30, 50), [0, 1499], "{name}: the first and the last on a grid not measured");
        assert_eq!(found.point_served, served_of(&record["served"]["point"], enlarged_of(&record["enlarged_point"])), "{name}: the point's sizes");
        assert_eq!(found.box_served, served_of(&record["served"]["box"], None), "{name}: the box's sizes");
        assert_eq!(found.unread, UnreadKeys::NoMass, "{name}: read over the keys the attention read");
        assert!(!found.point_after_reasoning && !found.box_after_reasoning, "{name}: GitHub #993, the heads miss after a reasoning");
    }
}

/// What #1018 served, as its finding says: the trellis file from 6,400
/// image cells, the NVFP4 file from 4,096, each uncensored file from 6,400
/// with its standard file's heads; every one up to 16,384 cells; no box.
/// And from which smaller image each is enlarged to its head size (GitHub
/// #1027).
#[test]
fn the_served_sizes_are_the_studys() {
    let point = |name| calibrated(name).1.point_served.expect("a point served");
    let from = |cells, enlarged_from| Served {
        default_cells: Some(cells),
        named_cells: cells,
        largest_cells: Some(16_384),
        enlarged: Some(CalibratedEnlargement { from_cells: enlarged_from, to_cells: cells }),
    };
    assert_eq!(point("c6e64547"), from(6_400, 2_304), "trellis");
    assert_eq!(point("a090c014"), from(4_096, 2_040), "NVFP4");
    assert_eq!(point("c05fa615"), from(6_400, 2_304), "uncensored trellis");
    assert_eq!(point("6aa9216c"), from(6_400, 2_040), "uncensored NVFP4: one size above its standard file");
    for name in RECORDS {
        assert_eq!(calibrated(name).1.box_served, None, "{name}: the head box missed on every file");
    }
    let (trellis, uncensored) = (calibrated("c6e64547").1, calibrated("c05fa615").1);
    assert_eq!((trellis.head, trellis.set), (uncensored.head, uncensored.set), "an uncensored file reads its standard file's heads");
    let (nvfp4, uncensored) = (calibrated("a090c014").1, calibrated("6aa9216c").1);
    assert_eq!((nvfp4.head, nvfp4.set), (uncensored.head, uncensored.set));
}

/// The size rule, at its edges: from the size, inclusive, up to the
/// largest measured, inclusive.
#[test]
fn the_heads_answer_from_their_size_up_to_the_largest_measured() {
    let trellis = calibrated("c6e64547").1.point_served.expect("a point served");
    for named in [false, true] {
        assert!(!trellis.answers(6_399, named), "one cell below the size: the chain");
        assert!(trellis.answers(6_400, named), "a 2,560 px square");
        assert!(trellis.answers(16_384, named), "a 4,096 px square");
        assert!(!trellis.answers(16_385, named), "past the largest image measured: the chain");
    }
    let by_name = Served { default_cells: None, named_cells: 2_304, largest_cells: Some(16_384), enlarged: None };
    assert!(!by_name.answers(9_000, false), "a reading passed by name alone never answers by default");
    assert!(by_name.answers(9_000, true));
}

/// The 27B's heads keep answering every image: no size rule, its point by
/// default and by name, its box by name alone (spec 14's default, the chain).
#[test]
fn the_27bs_heads_have_no_size() {
    let served = ignis_core::pointing::calibrated_artifacts()
        .next()
        .and_then(calibration)
        .expect("the 27B's file is calibrated");
    let point = served.point_served.expect("a point");
    let head_box = served.box_served.expect("a box by name");
    for cells in [1, 1_024, 16_384, 1 << 20] {
        assert!(point.answers(cells, false) && point.answers(cells, true), "{cells}");
        assert!(!head_box.answers(cells, false) && head_box.answers(cells, true), "{cells}");
    }
    assert_eq!(served.unread, UnreadKeys::Refused, "the 27B's attention reads every key");
}

/// GitHub #1011: a configuration field moves a calibrated size and keeps the
/// rest; an unset field changes nothing; on the 27B, whose heads answer
/// every image, a field set gives them a size too.
#[test]
fn a_size_field_overrides_the_calibrated_size() {
    let trellis = calibrated("c6e64547").1;
    assert_eq!(trellis.with_head_cells(None, None), Ok(trellis), "unset, the calibration's own");
    let moved = trellis.with_head_cells(Some(2_304), None).expect("under the largest size");
    assert_eq!(
        moved.point_served,
        trellis.point_served.map(|served| Served { default_cells: Some(2_304), named_cells: 2_304, ..served })
    );
    assert_eq!(moved.box_served, None, "the box's field unset: still not served");
    assert_eq!(
        trellis.with_head_cells(Some(16_384), None).map(|moved| moved.point_served.map(|served| served.named_cells)),
        Ok(Some(16_384)),
        "the largest size measured is a size"
    );
    let the_27b = ignis_core::pointing::calibrated_artifacts().next().and_then(calibration).expect("the 27B");
    let sized = the_27b.with_head_cells(Some(500), Some(700)).expect("the 27B's sizes have no bound");
    assert_eq!(sized.point_served, Some(Served { default_cells: Some(500), named_cells: 500, largest_cells: None, enlarged: None }));
    assert_eq!(
        sized.box_served,
        Some(Served { default_cells: None, named_cells: 700, largest_cells: None, enlarged: None }),
        "the 27B's box stays the chain's by default"
    );
}

/// Whether an image's size decides a reading: every Qwen4-35B-A3B file's
/// `point`, never the 27B's `point` nor its `box` by name, which answer
/// every image.
#[test]
fn a_reading_is_sized_where_an_image_can_fall_outside_it() {
    for name in RECORDS {
        assert!(calibrated(name).1.point_served.expect("a point").is_sized(), "{name}");
    }
    let the_27b = ignis_core::pointing::calibrated_artifacts().next().and_then(calibration).expect("the 27B");
    assert!(!the_27b.point_served.expect("a point").is_sized());
    assert!(!the_27b.box_served.expect("a box by name").is_sized());
    assert!(Served { default_cells: None, named_cells: 1, largest_cells: None, enlarged: None }.is_sized());
}

/// GitHub #1011 (spec #1017's review): a box field moves only a head `box`
/// the calibration already serves. No Qwen4-35B-A3B file serves one (its
/// head box missed the buttons' floor), so the field does nothing there and
/// a `box` stays the chain's: no field serves a box nobody measured.
#[test]
fn a_box_field_serves_no_box_the_calibration_does_not() {
    for name in RECORDS {
        let file = calibrated(name).1;
        assert_eq!(file.box_served, None, "{name}");
        let boxed = file.with_head_cells(None, Some(9_216)).expect("nothing to bound");
        assert_eq!(boxed, file, "{name}: the field moves nothing");
    }
}

/// GitHub #1011 (spec #1017's review): the largest image a reading answers
/// on is its calibration's, the largest it was measured on, and a size field
/// set past it refuses the load, naming the reading, the size and the bound,
/// rather than leaving the heads to answer no image at all.
#[test]
fn a_size_field_past_the_largest_measured_size_is_refused() {
    let trellis = calibrated("c6e64547").1;
    assert_eq!(
        trellis.with_head_cells(Some(16_385), None),
        Err(HeadCellsUnmeasured { reading: "point", cells: 16_385, largest_cells: 16_384 })
    );
    assert_eq!(
        trellis.with_head_cells(Some(20_000), Some(1)).map_err(|refused| refused.reading),
        Err("point")
    );
}

/// GitHub #1027: an image from the floor up to one cell under the head size
/// is enlarged to the head size, by default and by name; one under the
/// floor and one of the head size are not.
#[test]
fn an_image_between_the_floor_and_the_head_size_is_enlarged_to_it() {
    let nvfp4 = calibrated("a090c014").1.point_served.expect("a point");
    for named in [false, true] {
        let enlargement = nvfp4.enlargement(named).expect("the file enlarges");
        assert_eq!(enlargement, Enlargement { from_cells: 2_040, below_cells: 4_096, to_cells: 4_096 });
        let taken: Vec<bool> = [2_039, 2_040, 4_095, 4_096].map(|cells| enlargement.takes(cells)).to_vec();
        assert_eq!(taken, [false, true, true, false], "from 1,920 by 1,080 px, under a 2,048 px square");
    }
    let by_name = Served { default_cells: None, ..nvfp4 };
    assert_eq!(by_name.enlargement(false), None, "a reading served by name alone enlarges for no other question");
    assert!(by_name.enlargement(true).is_some());
    let the_27b = ignis_core::pointing::calibrated_artifacts().next().and_then(calibration).expect("the 27B");
    assert_eq!(the_27b.point_served.expect("a point").enlargement(false), None, "the 27B's heads answer every image as it is");
}

/// The floor's field (GitHub #1027) raises the calibrated floor and never
/// lowers it, at the head size turns the enlargement off, and does nothing
/// where the calibration enlarges none.
#[test]
fn the_enlarging_floors_field_raises_it_and_serves_no_size_unmeasured() {
    let trellis = calibrated("c6e64547").1;
    let floor = |calibration: Calibration| calibration.point_served.and_then(|served| served.enlargement(false)).map(|e| e.from_cells);
    assert_eq!(trellis.with_point_enlarge_cells(None), Ok(trellis), "unset, the calibration's own");
    assert_eq!(trellis.with_point_enlarge_cells(Some(3_600)).map(floor), Ok(Some(3_600)));
    assert_eq!(trellis.with_point_enlarge_cells(Some(2_304)), Ok(trellis), "the measured floor is a floor");
    assert_eq!(trellis.with_point_enlarge_cells(Some(2_303)), Err(EnlargeCellsUnmeasured { cells: 2_303, smallest_cells: 2_304 }));
    assert_eq!(trellis.with_point_enlarge_cells(Some(6_400)).map(floor), Ok(None), "at the head size nothing is enlarged");
    let the_27b = ignis_core::pointing::calibrated_artifacts().next().and_then(calibration).expect("the 27B");
    assert_eq!(the_27b.with_point_enlarge_cells(Some(1)), Ok(the_27b));
}

/// The head size's field beside the enlargement (GitHub #1027): lowered, an
/// image from it up is read as it is; raised past the calibrated size, the
/// size an image is enlarged to is no longer one the heads answer, and
/// nothing is enlarged.
#[test]
fn a_moved_head_size_never_enlarges_to_a_size_the_heads_do_not_answer() {
    let moved = |cells| calibrated("c6e64547").1.with_head_cells(Some(cells), None).expect("a size").point_served.and_then(|s| s.enlargement(false));
    assert_eq!(moved(3_000), Some(Enlargement { from_cells: 2_304, below_cells: 3_000, to_cells: 6_400 }));
    assert_eq!(moved(2_304), None, "every image from the floor is read as it is");
    assert_eq!(moved(9_216), None);
}

/// A 3x4 map whose keys 1, 5, 6 and 10 the attention read, the rest
/// `-inf`: worked by hand. The masses `exp(s - 2)` are e^-2, 1, 2/3 and
/// e^-2, nothing elsewhere; normalized, keys 5 and 6 (1 and 2/3) are the one
/// region at or above 0.5; its centre, weighted 1 and 2/3, is column
/// (1.5 + 2.5 * 2/3) / (5/3) = 1.9, row 1.5; its share
/// (5/3) / (5/3 + 2e^-2).
#[test]
fn a_key_the_attention_did_not_read_carries_no_mass() {
    let unread = f32::NEG_INFINITY;
    let mut scores = vec![unread; 12];
    scores[1] = 0.0;
    scores[5] = 2.0;
    scores[6] = 2.0 - 1.5f32.ln();
    scores[10] = 0.0;
    let reading = read_head_map_with(&scores, 3, 4, UnreadKeys::NoMass).expect("a map over the keys read");
    assert!((reading.x - 1.9).abs() < 1e-6, "{reading:?}");
    assert!((reading.y - 1.5).abs() < 1e-9, "{reading:?}");
    assert_eq!(reading.cells, 2);
    let share = (5.0 / 3.0) / (5.0 / 3.0 + 2.0 * (-2.0f64).exp());
    assert!((reading.share - share).abs() < 1e-6, "{reading:?} against {share}");
    assert_eq!(read_head_map(&scores, 3, 4), None, "the 27B's reading: a map not produced whole");
    assert_eq!(read_head_map_with(&scores, 3, 4, UnreadKeys::Refused), None);
}

/// A map with no key read, or a score that is not a number or is `+inf`, is
/// still no map: only `-inf` stands for a key not read.
#[test]
fn only_minus_infinity_is_a_key_not_read() {
    let none = vec![f32::NEG_INFINITY; 12];
    assert_eq!(read_head_map_with(&none, 3, 4, UnreadKeys::NoMass), None, "nothing read");
    for bad in [f32::NAN, f32::INFINITY] {
        let mut scores = vec![0.0f32; 12];
        scores[3] = bad;
        assert_eq!(read_head_map_with(&scores, 3, 4, UnreadKeys::NoMass), None, "{bad}");
    }
}

/// The anchored reading takes an unread key as a key far enough below the
/// peak that its mass is zero in f64: the same answer, bit for bit, as the
/// reading every key's score already gives (the golden cases'), and none
/// under the 27B's rule.
#[test]
fn the_anchored_reading_of_a_map_with_unread_keys_is_the_map_whose_unread_keys_weigh_nothing() {
    let (rows, cols) = (6usize, 8usize);
    let mut anchor = vec![f32::NEG_INFINITY; rows * cols];
    for (key, score) in [(9, 1.0), (10, 4.0), (11, 3.5), (18, 3.0), (19, 2.0), (30, 0.5), (41, 1.5)] {
        anchor[key] = score;
    }
    let argmax = [10u32, 11, 18, 19, 26];
    let peak = [4.0f32, 3.5, 3.0, 2.0, 1.0];
    let neighbours: Vec<Option<f32>> = [
        [Some(1.0), Some(3.5), None, Some(3.0)],
        [Some(4.0), None, None, Some(2.0)],
        [None, Some(2.0), Some(4.0), Some(-1.0)],
        [Some(3.0), None, Some(3.5), None],
        [None, None, Some(3.0), None],
    ]
    .concat();
    let read = read_anchored_with(&anchor, &argmax, &peak, &neighbours, rows, cols, 800, 600, UnreadKeys::NoMass)
        .expect("a set over the keys read");
    let finite: Vec<f32> = anchor.iter().map(|&s| if s.is_finite() { s } else { -10_000.0 }).collect();
    let every = read_anchored(&finite, &argmax, &peak, &neighbours, rows, cols, 800, 600).expect("a finite map");
    assert_eq!(read, every);
    assert_eq!(read_anchored(&anchor, &argmax, &peak, &neighbours, rows, cols, 800, 600), None, "the 27B's rule");
}
