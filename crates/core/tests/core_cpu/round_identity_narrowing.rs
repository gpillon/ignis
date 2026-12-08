//! The round identity test's narrowings (`support/round_identity_narrowing.rs`,
//! #901), which `round_identity_gpu.rs` runs its loads and arms by: no GPU.

#[path = "../support/round_identity_narrowing.rs"]
mod narrowing;

use ignis_core::ExceptionWeights::{self, Bf16, Fp8};
use narrowing::{exception_settings, repeats, Reach};

/// The selections the weights filter can make: each non-empty set of names.
const SELECTIONS: [&[&str]; 3] = [&["bf16"], &["fp8"], &["bf16", "fp8"]];

/// A body with BF16 exception tensors runs each setting the filter names, in
/// one order whatever the filter's.
#[test]
fn a_body_with_exception_tensors_runs_each_selected_setting() {
    assert_eq!(exception_settings(true, &["bf16"]), [Bf16]);
    assert_eq!(exception_settings(true, &["fp8"]), [Fp8]);
    assert_eq!(exception_settings(true, &["bf16", "fp8"]), [Bf16, Fp8]);
    assert_eq!(exception_settings(true, &["fp8", "bf16"]), [Bf16, Fp8]);
}

/// The trellis body holds no exception tensor, so its `fp8` load is its
/// `bf16` load byte for byte: it runs once, as `bf16`, whichever the filter
/// names. `IGNIS_ROUND_IDENTITY_WEIGHTS=fp8` once left out every trellis
/// load, and the run still passed on the NVFP4 body's.
#[test]
fn a_body_without_exception_tensors_runs_once_as_bf16_whichever_setting_is_selected() {
    for selected in SELECTIONS {
        assert_eq!(exception_settings(false, selected), [Bf16], "{selected:?}");
    }
}

/// A weights filter narrows the settings a load runs under, never the loads.
#[test]
fn no_weights_selection_leaves_a_load_out() {
    for body_has_exceptions in [true, false] {
        for selected in SELECTIONS {
            let settings: Vec<ExceptionWeights> = exception_settings(body_has_exceptions, selected);
            assert!(!settings.is_empty(), "exceptions {body_has_exceptions}, {selected:?}: no setting runs");
        }
    }
}

/// What a load runs, for the reach tests below: the 12 GB trellis load (MTP,
/// no exception tensor), the NVFP4 body's DFlash2 load at seven drafts under
/// each setting, a two-shape load past the mix loads, and a mix load.
const MTP_BF16: Reach = Reach { dflash2: false, fp8: false, two_shapes: false, mixes: false };
const DFLASH2_BF16: Reach = Reach { dflash2: true, fp8: false, two_shapes: false, mixes: false };
const DFLASH2_FP8: Reach = Reach { dflash2: true, fp8: true, two_shapes: false, mixes: false };
const TWO_SHAPES: Reach = Reach { dflash2: true, fp8: false, two_shapes: true, mixes: false };
const MIXES: Reach = Reach { dflash2: true, fp8: false, two_shapes: true, mixes: true };
const EVERY_LOAD: [Reach; 5] = [MTP_BF16, DFLASH2_BF16, DFLASH2_FP8, TWO_SHAPES, MIXES];

/// The arms the run holds, by name and switches, as `round_identity_gpu.rs`
/// names them.
const ROUND_TIMING: (&str, &[(&str, &str)]) = ("round-timing", &[("IGNIS_ROUND_TIMING", "1")]);
const SYNC_VERIFY: (&str, &[(&str, &str)]) = ("sync-verify", &[("IGNIS_DEFER_VERIFY", "0")]);
const MIXED_ROUND_TIMING: &[(&str, &str)] = &[("IGNIS_MIXED_ROUNDS", "1"), ("IGNIS_ROUND_TIMING", "1")];
const MIXED_SYNC_VERIFY: &[(&str, &str)] = &[("IGNIS_MIXED_ROUNDS", "1"), ("IGNIS_DEFER_VERIFY", "0")];

/// The sessions an arm repeats, by whose: the reference's, another arm's, or
/// none (it runs its own).
fn whose(switches: &[(&str, &str)], reach: Reach, at_unset: &[(&str, &str)], held: &[(&'static str, &[(&str, &str)])]) -> Option<String> {
    repeats(switches, reach, at_unset, held).map(|why| {
        let (_, whose) = why.rsplit_once("so its sessions are ").unwrap_or_else(|| panic!("a reason naming whose sessions: {why}"));
        whose.to_owned()
    })
}

/// A switch the reach table does not name is read wherever it is set: a new
/// lever's arm runs its sessions on every load until its reach is written.
#[test]
fn a_switch_the_reach_table_does_not_name_is_read_on_every_load() {
    for reach in EVERY_LOAD {
        assert_eq!(whose(&[("IGNIS_A_NEW_LEVER", "1")], reach, &[], &[]), None, "{reach:?}");
    }
}

/// An arm that sets no switch is the reference itself, or the eager arm,
/// whose difference is that it replays no graph: it repeats nothing.
#[test]
fn an_arm_that_sets_no_switch_repeats_nothing() {
    for reach in EVERY_LOAD {
        assert_eq!(whose(&[], reach, &[], &[ROUND_TIMING]), None, "{reach:?}");
    }
}

/// Each lever's switch, unread where its code does not run: the FP8 products'
/// off an fp8 load, the drafter's and the deferred verify's off a DFlash2
/// load, the extended round's off a two-shape load, the mixed graphs' off a
/// mix load. There the arm's sessions are the reference's; where the code
/// runs, its own.
#[test]
fn a_levers_arm_repeats_the_reference_where_no_code_on_the_load_reads_its_switch() {
    let reference = Some("the reference's".to_owned());
    let cases: [(&str, &str, Reach, Reach); 9] = [
        ("IGNIS_FP8_GEMV_PAIRED", "0", DFLASH2_BF16, DFLASH2_FP8),
        ("IGNIS_FP8_W8A8_TILE16", "0", DFLASH2_BF16, DFLASH2_FP8),
        ("IGNIS_DEFER_VERIFY", "0", MTP_BF16, DFLASH2_BF16),
        ("IGNIS_DFLASH2_APPEND_KV_ONLY", "0", MTP_BF16, DFLASH2_BF16),
        ("IGNIS_DFLASH2_SMALL_T_FILL", "0", MTP_BF16, DFLASH2_BF16),
        ("IGNIS_EXTENDED_ATTENTION", "vendored", DFLASH2_FP8, TWO_SHAPES),
        ("IGNIS_EXTENDED_ONE_PASS", "0", DFLASH2_FP8, TWO_SHAPES),
        ("IGNIS_MIXED_ROUNDS", "1", TWO_SHAPES, MIXES),
        ("IGNIS_MIXED_GRAPH_BUILD", "0", TWO_SHAPES, MIXES),
    ];
    for (switch, value, unreached, reached) in cases {
        assert_eq!(whose(&[(switch, value)], unreached, &[], &[]), reference, "{switch} on {unreached:?}");
        assert_eq!(whose(&[(switch, value)], reached, &[], &[]), None, "{switch} on {reached:?}");
    }
    for reach in EVERY_LOAD {
        for (switch, value) in [("IGNIS_ROUND_TIMING", "1"), ("IGNIS_DECODE_GRAPH_COPIES", "1"), ("IGNIS_GDN_GATING", "chain")] {
            assert_eq!(whose(&[(switch, value)], reach, &[], &[]), None, "{switch} on {reach:?}");
        }
    }
}

/// #901, the `gdn-gating-branch` arm: a switch at the value the reference's
/// capture took with it unset, on this card, runs the reference's path.
#[test]
fn an_arm_whose_switch_names_what_the_switch_unset_gives_repeats_the_reference() {
    let branch = [("IGNIS_GDN_GATING", "branch")];
    assert_eq!(whose(&branch, DFLASH2_FP8, &branch, &[]), Some("the reference's".to_owned()));
    assert_eq!(whose(&[("IGNIS_GDN_GATING", "chain")], DFLASH2_FP8, &branch, &[]), None);
}

/// A mixed arm off the mix loads still sets a switch the load reads: its
/// sessions are its twin's, the arm that sets that switch alone, where the
/// run holds that arm, and its own where the run does not; on a load that
/// reads neither switch, the reference's.
#[test]
fn a_mixed_arm_off_the_mix_loads_repeats_its_twin_only_where_the_run_holds_it() {
    let held = [ROUND_TIMING, SYNC_VERIFY];
    assert_eq!(whose(MIXED_ROUND_TIMING, TWO_SHAPES, &[], &held), Some("`round-timing`'s".to_owned()));
    assert_eq!(whose(MIXED_SYNC_VERIFY, DFLASH2_BF16, &[], &held), Some("`sync-verify`'s".to_owned()));
    assert_eq!(whose(MIXED_ROUND_TIMING, TWO_SHAPES, &[], &[SYNC_VERIFY]), None);
    assert_eq!(whose(MIXED_SYNC_VERIFY, MTP_BF16, &[], &[]), Some("the reference's".to_owned()));
    assert_eq!(whose(MIXED_ROUND_TIMING, MIXES, &[], &held), None);
}
