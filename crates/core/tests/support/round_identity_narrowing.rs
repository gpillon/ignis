//! The round identity test's narrowings (`round_identity_gpu.rs`, #901), with
//! no GPU, so that a CPU test (`round_identity_narrowing.rs`) holds them: the
//! exception settings a load runs under `IGNIS_ROUND_IDENTITY_WEIGHTS`, and
//! the arms whose sessions `IGNIS_ROUND_IDENTITY_UNREACHED=skip` leaves out.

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

/// What a load runs, as far as the arms' switches go.
#[derive(Clone, Copy, Debug)]
pub struct Reach {
    /// The DFlash2 drafter: its live verify rounds defer their fold and its
    /// kernels run. An MTP load's rounds never defer and run no drafter.
    pub dflash2: bool,
    /// The FP8 exception products: the NVFP4 body under `fp8`. `bf16` runs no
    /// FP8 GEMV and no W8A8 product, and the trellis body holds no exception
    /// tensor.
    pub fp8: bool,
    /// An extended round shape (DFlash2 past seven drafts), whose capture
    /// alone reads the extended route's switches and the mixed graphs' build.
    pub two_shapes: bool,
    /// A mixed graph the load's capture holds when asked, or forced mixed
    /// rounds in its sessions, which alone replay them: where neither, the
    /// mixed graphs' switches leave every graph a session replays as it was.
    pub mixes: bool,
}

/// Why no code a load of `reach` runs acts on `switch`, or `None` where some
/// does. A capture may still read it: `IGNIS_DEFER_VERIFY` is read at every
/// capture of a load with a verify round, and only a DFlash2 load's staging
/// and its rounds' maps (`kernel/src/verify_return.h`) act on it. A switch
/// this table does not name is acted on wherever it is set: a new lever's
/// arm runs its sessions on every load until its reach is written here.
fn unread(switch: &str, reach: Reach) -> Option<&'static str> {
    match switch {
        "IGNIS_FP8_GEMV_PAIRED" | "IGNIS_FP8_W8A8_TILE16" if !reach.fp8 => Some("no FP8 exception product runs on the load"),
        "IGNIS_DEFER_VERIFY" | "IGNIS_DFLASH2_APPEND_KV_ONLY" | "IGNIS_DFLASH2_SMALL_T_FILL" if !reach.dflash2 => {
            Some("no DFlash2 round runs on the load")
        }
        "IGNIS_EXTENDED_ATTENTION" | "IGNIS_EXTENDED_ONE_PASS" if !reach.two_shapes => Some("no extended round runs on the load"),
        "IGNIS_MIXED_ROUNDS" | "IGNIS_MIXED_GRAPH_BUILD" if !reach.mixes => Some("the load holds no mixed graph and rides no mixed round"),
        _ => None,
    }
}

/// Whose sessions an arm's would repeat on a load of `reach`, and why, under
/// `IGNIS_ROUND_IDENTITY_UNREACHED=skip`. `switches`: the arm's; `at_unset`:
/// those of them set to what the switch gives unset on this card (the GDN
/// gating's home the reference's capture took); `held`: the arms the run
/// holds to the reference, each by name and switches. The reference's
/// sessions, where every switch the arm sets is unread on the load or at its
/// unset value; a held arm's, where the switches left are exactly that arm's;
/// `None` where they are the arm's own, where no held arm sets just the ones
/// left, or where it sets none (the reference, and the eager arm, whose
/// difference is that it replays no graph).
pub fn repeats(
    switches: &[(&str, &str)],
    reach: Reach,
    at_unset: &[(&str, &str)],
    held: &[(&'static str, &[(&str, &str)])],
) -> Option<String> {
    let mut why = Vec::new();
    let mut left: Vec<(&str, &str)> = Vec::new();
    for &(name, value) in switches {
        if let Some(reason) = unread(name, reach) {
            why.push(format!("{name}: {reason}"));
        } else if at_unset.contains(&(name, value)) {
            why.push(format!("{name}={value}: what the switch gives unset on this card"));
        } else {
            left.push((name, value));
        }
    }
    if why.is_empty() {
        return None;
    }
    let whose = if left.is_empty() {
        "the reference's".to_owned()
    } else {
        let (name, _) = held.iter().find(|(_, other)| other.len() == left.len() && left.iter().all(|switch| other.contains(switch)))?;
        format!("`{name}`'s")
    };
    Some(format!("{}; so its sessions are {whose}", why.join("; ")))
}
