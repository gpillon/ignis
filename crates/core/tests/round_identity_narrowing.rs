//! The round identity test's narrowings (`support/round_identity_narrowing.rs`,
//! #901), which `round_identity_gpu.rs` runs its loads and arms by: no GPU.

#[path = "support/round_identity_narrowing.rs"]
mod narrowing;

use ignis_core::ExceptionWeights::{self, Bf16, Fp8};
use narrowing::exception_settings;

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

