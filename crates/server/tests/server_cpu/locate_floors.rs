//! The rule Qwen4-35B-A3B's served `locate` floors are held by
//! (`tests/support/locate_floors.rs`), which `qwen4_locate_gpu.rs` applies
//! on the card: held here, where CI runs it.

use std::io::Read;

use crate::locate_floors_support::{
    FLAGGED_AUTHORED, FLAGGED_RECORDS, FLAGGED_REMOVED, KEPT, REGRESSION_LOGS, RIGHT_RECORDS, SHORT_RECORDS, Tally, first_logs, log_of,
};

/// GitHub #1029's regression check: the GPU test asks the first logs of the
/// fresh set in the file's order, whole logs with their removed twins and
/// written-absent questions, to the longest log read whole.
#[test]
fn the_regression_logs_are_the_fresh_sets_first_in_file_order() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/locate/qwen4-logs-fresh.json.gz");
    let mut text = String::new();
    flate2::read::GzDecoder::new(std::fs::File::open(path).unwrap()).read_to_string(&mut text).unwrap();
    let doc: serde_json::Value = serde_json::from_str(&text).unwrap();
    let long: Vec<(&str, &str)> = doc["questions"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|q| q["set"] == "logs")
        .map(|q| (q["id"].as_str().unwrap(), q["variant"].as_str().unwrap()))
        .collect();
    let logs = first_logs(long.iter().map(|&(id, _)| id), REGRESSION_LOGS);
    let mut expected: Vec<String> = (0..13).map(|n| format!("l03000-{n:02}")).collect();
    expected.extend((0..7).map(|n| format!("l10500-{n:02}")));
    assert_eq!(logs, expected);
    let asked = |variant: &str| long.iter().filter(|&&(id, v)| v == variant && logs.contains(&log_of(id))).count();
    assert_eq!((asked("present"), asked("removed"), asked("authored")), (120, 120, 40));
    assert_eq!(first_logs(long.iter().map(|&(id, _)| id), usize::MAX).len(), 30, "the whole set");
}

/// The floors' rule (GitHub #1022 registers it as GitHub #1012 ran it): a
/// rate held at the questions it asks for, rounded up, and not judged under
/// ten questions; on GitHub #1012's NVFP4 records, both misses by one.
#[test]
fn a_floor_holds_at_its_rate_rounded_up_and_says_by_how_many() {
    let tally = |hits, n| Tally { hits, n };
    assert_eq!((tally(43, 48).holds(RIGHT_RECORDS), tally(43, 48).held_by(RIGHT_RECORDS)), (false, -1));
    assert_eq!((tally(44, 48).holds(RIGHT_RECORDS), tally(44, 48).held_by(RIGHT_RECORDS)), (true, 0));
    assert_eq!((tally(64, 67).holds(SHORT_RECORDS), tally(64, 67).held_by(SHORT_RECORDS)), (false, -1));
    assert_eq!((tally(65, 67).holds(SHORT_RECORDS), tally(65, 67).held_by(SHORT_RECORDS)), (true, 0));
    // GitHub #1022's set: 96 long present, 133 short present, 24 absent.
    assert_eq!((tally(87, 96).held_by(RIGHT_RECORDS), tally(86, 96).held_by(RIGHT_RECORDS)), (0, -1));
    assert_eq!((tally(128, 133).held_by(SHORT_RECORDS), tally(127, 133).held_by(SHORT_RECORDS)), (0, -1));
    assert_eq!((tally(22, 24).held_by(FLAGGED_RECORDS), tally(21, 24).held_by(FLAGGED_RECORDS)), (0, -1));
    // GitHub #1029's set: 156 removed and 52 written absent read whole, 180 and 60 folded.
    assert_eq!((tally(125, 156).held_by(FLAGGED_REMOVED), tally(124, 156).held_by(FLAGGED_REMOVED)), (0, -1));
    assert_eq!((tally(144, 180).held_by(FLAGGED_REMOVED), tally(143, 180).held_by(FLAGGED_REMOVED)), (0, -1));
    assert_eq!((tally(39, 52).held_by(FLAGGED_AUTHORED), tally(38, 52).held_by(FLAGGED_AUTHORED)), (0, -1));
    assert_eq!((tally(45, 60).held_by(FLAGGED_AUTHORED), tally(44, 60).held_by(FLAGGED_AUTHORED)), (0, -1));
    assert_eq!((tally(84, 88).holds(KEPT), tally(83, 88).holds(KEPT)), (true, false));
    assert!(tally(0, 9).holds(RIGHT_RECORDS), "not judged under ten questions");
    let mut counted = Tally::default();
    for hit in [true, false, true] {
        counted.add(hit);
    }
    assert_eq!((counted.hits, counted.n), (2, 3));
}
