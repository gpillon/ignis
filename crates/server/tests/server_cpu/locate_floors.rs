//! The rule Qwen4-35B-A3B's served `locate` floors are held by
//! (`tests/support/locate_floors.rs`), which `qwen4_locate_gpu.rs` applies
//! on the card: held here, where CI runs it.

use std::io::Read;

use crate::locate_floors_support::{
    FLAGGED_AUTHORED, FLAGGED_RECORDS, FLAGGED_REMOVED, KEPT, NVFP4_RECORDS, REGRESSION_LOGS, REGRESSION_NVFP4_RECORDS,
    REGRESSION_TRELLIS_RECORDS, RIGHT_RECORDS, RecordsPart, RecordsRead, SHORT_RECORDS, TRELLIS_RECORDS, Tally, first_logs, first_rounds, log_of,
    records_floors, refuse_unjudged, round_of,
};

/// GitHub #1028: the trellis file's bars judge what `found` adds, 72 of 96
/// absent questions flagged and 95% of the right picks kept over short and
/// long arrays together, and beside them its short states are held by their
/// picks alone, whatever `found` said of them; the NVFP4 file's are GitHub #1022's; a route with no `found` is held to its picks.
#[test]
fn a_records_route_is_held_to_its_files_bars() {
    let mut reads = Vec::new();
    let mut add = |n: usize, short: bool, absent: bool, picked: bool, named: bool| {
        reads.extend((0..n).map(|_| RecordsRead { short, absent, picked, named }));
    };
    // 20 long arrays, one wrong pick and one right one not named.
    add(18, false, false, true, true);
    add(1, false, false, false, true);
    add(1, false, false, true, false);
    // 80 short ones: four wrong picks, four right ones not named.
    add(72, true, false, true, true);
    add(4, true, false, false, true);
    add(4, true, false, true, false);
    // 96 absent, 72 flagged.
    add(72, false, true, false, false);
    add(24, false, true, false, true);
    let floors = |bars, finds| -> Vec<(&str, usize, usize, i64)> {
        records_floors(bars, finds, &reads).into_iter().map(|(name, tally, rate)| (name, tally.hits, tally.n, tally.held_by(rate))).collect()
    };
    assert_eq!(
        floors(TRELLIS_RECORDS, true),
        [
            ("right", 18, 20, 0),
            ("short states right by the pick", 76, 80, -1),
            ("found kept, long and short", 90, 95, -1),
            ("absent flagged", 72, 96, 0)
        ]
    );
    assert_eq!(
        floors(NVFP4_RECORDS, true),
        [("right", 18, 20, 0), ("short states right", 72, 80, -5), ("found kept", 18, 19, -1), ("absent flagged", 72, 96, -15)]
    );
    assert_eq!(floors(NVFP4_RECORDS, false), [("right", 18, 20, 0), ("short states right", 72, 80, -5)]);
}

/// A wrong pick on a short state is no right pick for `found` to keep: only
/// the floor on the picks sees it.
#[test]
fn wrong_picks_on_the_trellis_files_short_states_miss_a_floor() {
    let read = |short, absent, picked, named| RecordsRead { short, absent, picked, named };
    let mut reads = vec![read(false, false, true, true); 144];
    reads.extend(vec![read(false, true, false, false); 72]);
    reads.extend(vec![read(true, false, false, true); 207]);
    let missed: Vec<&str> =
        records_floors(TRELLIS_RECORDS, true, &reads).into_iter().filter(|(_, tally, rate)| !tally.holds(*rate)).map(|(name, ..)| name).collect();
    assert_eq!(missed, ["short states right by the pick"]);
}

/// A part of a records set that leaves a floor too few questions to be judged
/// is refused, naming it: it would pass with nothing held.
#[test]
fn a_part_that_leaves_a_floor_unjudged_is_refused_by_name() {
    let part = |rounds, shorts| Some(RecordsPart { rounds, shorts });
    assert_eq!(RecordsPart::named("2,200"), part(2, 200));
    assert_eq!(RecordsPart::named("all"), Some(RecordsPart::ALL));
    for malformed in ["", "2", "2,", "a,3", "2,200,1"] {
        assert_eq!(RecordsPart::named(malformed), None, "{malformed}");
    }
    // `0,0`, `1,5` and `0,200` of a set whose round asks 48 present and 24 absent questions.
    for bars in [NVFP4_RECORDS, TRELLIS_RECORDS] {
        let nothing = refuse_unjudged(bars, true, (0, 0, 0)).unwrap_err();
        for floor in ["right (0)", "short states right", "found kept", "absent flagged (0)"] {
            assert!(nothing.contains(floor), "{floor}: {nothing}");
        }
        let few_short = refuse_unjudged(bars, true, (48, 24, 5)).unwrap_err();
        assert!(few_short.contains("short states right") && few_short.contains("(5)"), "{few_short}");
        assert!(!few_short.contains("absent") && !few_short.contains("kept"), "{few_short}");
        assert!(refuse_unjudged(bars, true, (0, 0, 200)).unwrap_err().contains("absent flagged (0)"));
        assert_eq!(refuse_unjudged(bars, true, (48, 24, 10)), Ok(()));
    }
    // A route with no `found` has no absent floor to judge.
    assert_eq!(refuse_unjudged(TRELLIS_RECORDS, false, (48, 0, 10)), Ok(()));
}

/// A long records question's round begins its id, and a first part of a set
/// is its first rounds.
#[test]
fn the_first_rounds_are_the_files_first() {
    let ids = ["r00-j01000-tickets-03", "r00-j03300-products-00", "r01-j01000-tickets-00", "r02-j01000-tickets-00"];
    assert_eq!(first_rounds(ids.into_iter(), 2), ["r00", "r01"]);
    assert_eq!(first_rounds(ids.into_iter(), usize::MAX).len(), 3);
}

/// The fixture `name`'s JSON.
fn fixture(name: &str) -> serde_json::Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/locate").join(name);
    let mut text = String::new();
    flate2::read::GzDecoder::new(std::fs::File::open(path).unwrap()).read_to_string(&mut text).unwrap();
    serde_json::from_str(&text).unwrap()
}

/// GitHub #1033's regression check: each file's records part is whole rounds
/// of its set, both lengths and every kind in each, with the present and
/// absent questions its floors are held on.
#[test]
fn the_regression_records_are_their_sets_first_rounds_and_short_states() {
    for (name, part, asked) in [
        ("qwen4-nvfp4-records-margin.json.gz", REGRESSION_NVFP4_RECORDS, (192, 96, 460)),
        ("qwen4-trellis-records-found.json.gz", REGRESSION_TRELLIS_RECORDS, (144, 72, 207)),
    ] {
        let doc = fixture(name);
        let questions = doc["questions"].as_array().unwrap();
        let long: Vec<(&str, &str)> = questions
            .iter()
            .filter(|q| q["set"] == "records")
            .map(|q| (q["id"].as_str().unwrap(), q["variant"].as_str().unwrap()))
            .collect();
        let rounds = first_rounds(long.iter().map(|&(id, _)| id), part.rounds);
        let expected: Vec<String> = (0..part.rounds).map(|n| format!("r{n:02}")).collect();
        assert_eq!(rounds, expected, "{name}");
        let count = |variant: &str| long.iter().filter(|&&(id, v)| v == variant && rounds.contains(&round_of(id))).count();
        let shorts = questions.iter().filter(|q| q["set"] == "short" && q["variant"] == "present").count();
        assert_eq!((count("present"), count("absent"), part.shorts.min(shorts)), asked, "{name}");
        assert_eq!(first_rounds(long.iter().map(|&(id, _)| id), usize::MAX).len(), 4, "{name}: the whole set");
    }
}

/// GitHub #1029's regression check: the GPU test asks the first logs of the
/// fresh set in the file's order, whole logs with their removed twins and
/// written-absent questions, to the longest log read whole.
#[test]
fn the_regression_logs_are_the_fresh_sets_first_in_file_order() {
    let doc = fixture("qwen4-logs-fresh.json.gz");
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
