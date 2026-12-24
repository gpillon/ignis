//! The rule Qwen4-35B-A3B's served `locate` floors are held by
//! (`tests/support/locate_floors.rs`), which `qwen4_locate_gpu.rs` applies
//! on the card: held here, where CI runs it.

use crate::locate_floors_support::{FLAGGED_AUTHORED, FLAGGED_RECORDS, FLAGGED_REMOVED, KEPT, RIGHT_RECORDS, SHORT_RECORDS, Tally};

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
