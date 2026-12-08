//! Qwen4-35B-A3B's NVFP4 file as it is published (GitHub #851): a start that
//! drafts with DFlash2 opens the drafter from the file itself, through the
//! call `check_dflash2_drafter` makes (`crates/server/src/load.rs`).
//!
//! The file is machine-local, `qwen4_35b_a3b_nvfp4.ignis` in the directory
//! `IGNIS_QWEN4_NVFP4_DIR` names, so CI cannot have it. The test guards the
//! file, not the code: it runs after each pack of the file, by hand, and the
//! GPU profile's sweep skips it by name (`$NotGpuLegs`). It reads the index
//! alone, in seconds; it runs only when asked for, so a missing file fails it.

use ignis_artifact::flash_next::{dflash2, FlashNextGeometry};
use ignis_artifact::{machine_path, Reader};

/// The leg below guards the file, not the code: the GPU profile's sweep,
/// which runs every `--ignored` test, skips it by name in both scripts.
#[test]
fn the_drafter_leg_runs_after_a_pack_and_not_in_the_gpu_profile() {
    let name = "the_nvfp4_files_dflash2_drafter_opens_from_the_file";
    let ps1 = include_str!("../../../scripts/gpu-profile.ps1");
    let listed = ps1.split("$NotGpuLegs = @(").nth(1).and_then(|rest| rest.split(')').next()).expect("gpu-profile.ps1 lists $NotGpuLegs");
    assert!(listed.contains(&format!("\"{name}\"")), "scripts/gpu-profile.ps1's $NotGpuLegs: {listed}");
    let sh = include_str!("../../../scripts/gpu-profile.sh");
    let listed = sh.split("not_gpu_legs=(").nth(1).and_then(|rest| rest.split(')').next()).expect("gpu-profile.sh lists not_gpu_legs");
    assert!(listed.lines().any(|line| line.trim() == name), "scripts/gpu-profile.sh's not_gpu_legs: {listed}");
}

/// The NVFP4 file holds the DFlash2 drafter as a part of its own, pinned to
/// its model, and the drafter opens from it as a start opens it: the
/// published drafter's sizes, reading the target's layers 20 to 36. After a
/// pack of the file, with `IGNIS_QWEN4_NVFP4_DIR` naming its directory:
/// `cargo test -p ignis-artifact --test qwen4_nvfp4_artifact -- --ignored`.
#[test]
#[ignore = "opens the DFlash2 drafter of the real Qwen4-35B-A3B NVFP4 file: run after a pack of the file"]
fn the_nvfp4_files_dflash2_drafter_opens_from_the_file() {
    let path = machine_path("IGNIS_QWEN4_NVFP4_DIR").join("qwen4_35b_a3b_nvfp4.ignis");
    assert!(
        path.exists(),
        "no NVFP4 file at {}: the test runs only when asked for, so a missing file fails it \
         (IGNIS_QWEN4_NVFP4_DIR names the file's directory)",
        path.display()
    );
    let reader = Reader::open(&path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let model = reader.model().expect("a .ignis file");
    let part = model.parts().iter().find(|part| part.name == dflash2::PART).expect("the file holds a dflash2 part");
    assert_eq!(part.model, *model.name(), "the drafter's part is pinned to the NVFP4 model");
    assert_eq!(part.identity.as_ref().map(|identity| identity.model_id.as_str()), Some("qwen4-35b-a3b-dflash2"));

    let geometry = FlashNextGeometry::of(&reader).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let opened = dflash2::open(&path, &reader, &geometry).unwrap_or_else(|e| panic!("the DFlash2 drafter of {}: {e}", path.display()));
    let g = &opened.geometry;
    assert_eq!((g.layers, g.hidden, g.vocab, g.block_size), (5, 2048, 248_320, 8));
    assert_eq!(opened.companion.tapped_layers(g), [20, 24, 28, 32, 36]);
    assert_eq!(opened.plan.handles.len(), 66, "every tensor of the drafter on the device");
    eprintln!("{}", opened.describe());
}
