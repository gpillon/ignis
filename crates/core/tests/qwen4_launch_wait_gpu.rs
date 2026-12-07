//! The GPU clock's graph launches (GitHub #836) on Qwen4-35B-A3B's program,
//! under `IGNIS_ROUND_TIMING=1`: each round's graph, a verify round's pass and
//! its commit alike, opens with a node that records an event, and every graph
//! launch is counted by kind, with the card's time from the round's first input
//! copy to that node (and of it from the copies' end) and the host's time in
//! the copies', the launch's and the flush's calls.
//!
//! - **The stamp moves no token**: the text of plain rounds on two lanes and of
//!   the MTP head's verify rounds on one lane is the text of a load without the
//!   switch, whose clock counts nothing.
//! - **Every launch is counted once, by kind**: a plain round's graph, a verify
//!   round's pass and its commit, and the card's time is part of the work its
//!   clock counts; so is each kind's own work, the whole of each piece its
//!   launches were in (GitHub #867), which holds the card's time.
//!
//! The switch is read from the process's environment at each capture, so this
//! file is a binary of its own and its one test sets the switch after the loads
//! without it. Machine-local: the directory `IGNIS_QWEN4_DIR` names
//! (`make`: `F:/ai/models/Qwen4-35B-A3B-ignis/`), the artifact and its MTP head on the owner's machine
//! only, so CI cannot have it. Explicit GPU profile (ADR 0006): outside
//! `IGNIS_GPU_PROFILE=1` a missing artifact or GPU is a skip, under it a
//! failure.

#![cfg(feature = "cuda")]

use std::path::{Path, PathBuf};
use std::time::Duration;

use ignis_artifact::{flash_next, Reader};
use ignis_core::chain_timing::{LaunchKind, LaunchWait};
use ignis_core::flash_next::{artifact_in, EngineOptions, FlashNextEngine};
use ignis_core::gpu_profile;
use ignis_core::speculation::{FlashNextSpeculation, SpeculativeBackend};

const TOKENS: usize = 24;

/// The main container with its MTP head beside it, or None with a skip.
fn artifact() -> Option<PathBuf> {
    let dir = ignis_core::flash_next::qwen4_dir();
    let path = artifact_in(&dir);
    if !path.exists() {
        gpu_profile::skip_or_fail(&format!("no artifact at {}", path.display()));
        return None;
    }
    let main = Reader::open(&path).expect("open the artifact");
    let head = flash_next::mtp::companion_path(&path, &main).expect("an MTP head");
    if !head.exists() {
        gpu_profile::skip_or_fail(&format!("no MTP head at {}", head.display()));
        return None;
    }
    Some(path)
}

fn engine(path: &Path, mtp: bool) -> FlashNextEngine {
    let options = EngineOptions {
        prefill_chunk_tokens: 256,
        max_context_tokens: 4096,
        decode_lanes: 2,
        speculation: mtp.then(|| FlashNextSpeculation::new(SpeculativeBackend::Mtp, 2, 0).unwrap()),
        ..EngineOptions::default()
    };
    FlashNextEngine::load_artifact(path, options).expect("load")
}

fn prompt(len: usize, salt: u32) -> Vec<u32> {
    (0..len as u32).map(|i| 1000 + (i * 7919 + salt * 104_729) % 60_000).collect()
}

#[test]
#[ignore = "GPU"]
fn under_the_switch_every_graph_launch_is_counted_and_no_token_moves() {
    let Some(path) = artifact() else { return };
    let two = vec![prompt(300, 1), prompt(200, 2)];
    let one = vec![prompt(250, 3)];
    // One load at a time: the card holds one.
    let plain = {
        let mut e = engine(&path, false);
        let plain = e.generate(&two, TOKENS).unwrap();
        assert_eq!(e.gpu_clock(), (Duration::ZERO, LaunchWait::default()), "a clock without the switch");
        plain
    };
    let drafted = engine(&path, true).generate_speculative(&one, TOKENS, None).unwrap().tokens;
    // SAFETY: this binary's one test, and no other thread reads the
    // environment while it is set.
    unsafe { std::env::set_var("IGNIS_ROUND_TIMING", "1") };

    let mut e = engine(&path, false);
    let (tokens, rounds) = e.generate_timed(&two, TOKENS).unwrap();
    assert_eq!(tokens, plain, "the head stamp moved a token of a plain round");
    let (worked, wait) = e.gpu_clock();
    let n = |kind: LaunchKind| wait[kind as usize].n;
    assert_eq!((n(LaunchKind::Round), n(LaunchKind::Pass), n(LaunchKind::Commit)), (rounds.len() as u64, 0, 0), "{wait:?}");
    timed(worked, &wait[LaunchKind::Round as usize]);
    println!("plain, 2 lanes: {:?} of {worked:?}", wait[LaunchKind::Round as usize]);
    drop(e);

    let e = engine(&path, true);
    let run = e.generate_speculative(&one, TOKENS, None).unwrap();
    assert_eq!(run.tokens, drafted, "the head stamp moved a token of a verify round");
    let verified = run.windows.iter().filter(|&&w| w > 0).count() as u64;
    let plain = run.windows.len() as u64 - verified;
    let (worked, wait) = e.gpu_clock();
    let n = |kind: LaunchKind| wait[kind as usize].n;
    assert_eq!(
        (n(LaunchKind::Round), n(LaunchKind::Pass), n(LaunchKind::Commit)),
        (plain, verified, verified),
        "a verify round's pass and commit, a one-token round's graph: {:?}",
        run.windows
    );
    for kind in [LaunchKind::Pass, LaunchKind::Commit] {
        timed(worked, &wait[kind as usize]);
    }
    let kinds: Duration = wait.iter().map(|l| l.worked).sum();
    assert!(kinds <= worked, "the kinds' work is the GPU's, no piece counted twice: {kinds:?} of {worked:?}");
    println!("MTP, 1 lane: pass {:?}, commit {:?} of {worked:?}", wait[LaunchKind::Pass as usize], wait[LaunchKind::Commit as usize]);
}

/// Launches that were timed: on the card from the first copy to the graph's
/// first node, the copies' end inside it, all of it inside the work the
/// GPU's clock counted for the kind, itself inside the whole; and calls on
/// the host.
fn timed(worked: Duration, launches: &ignis_core::chain_timing::Launches) {
    assert!(launches.card > Duration::ZERO && launches.staged <= launches.card && launches.card < launches.worked, "{launches:?}");
    assert!(launches.worked <= worked, "{launches:?} of {worked:?}");
    assert!(launches.copies > Duration::ZERO && launches.call > Duration::ZERO, "{launches:?}");
}
