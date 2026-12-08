//! The round identity test's narrowings (`round_identity_gpu.rs`, #901), with
//! no GPU, so that a CPU test (`round_identity_narrowing.rs`) holds them: the
//! exception settings a load runs under `IGNIS_ROUND_IDENTITY_WEIGHTS`.

use ignis_core::ExceptionWeights;

/// The exception settings a load runs under, of the `weights` the filter
/// selects (names of [`ExceptionWeights::NAMES`]): on a body that holds BF16
/// exception tensors, each one selected; on a body that holds none, whose
/// `fp8` load is its `bf16` load byte for byte, `bf16` once, whichever is
/// selected. A weights filter narrows the settings, never the loads: none
/// is left out while the filter selects a setting.
pub fn exception_settings(body_has_exceptions: bool, weights: &[&str]) -> Vec<ExceptionWeights> {
    let selected: Vec<ExceptionWeights> = [ExceptionWeights::Bf16, ExceptionWeights::Fp8]
        .into_iter()
        .filter(|setting| weights.contains(&setting.as_str()))
        .collect();
    if body_has_exceptions || selected.is_empty() {
        return selected;
    }
    vec![ExceptionWeights::Bf16]
}

