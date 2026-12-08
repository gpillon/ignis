//! The Flash-Next container end to end (spec flash-next/01, acceptance 6):
//! the shipped binaries on the fixture artifact, and the real artifact when
//! this machine has it.
//!
//! The real artifact is machine-local (the directory `IGNIS_FLASH_NEXT_DIR`
//! names, written by the converter and the packer). Its test skips when the model
//! directory is absent, as `real_artifact.rs` does for the 27B, or while the
//! conversion is still running; once the converter has recorded a complete
//! run, a missing container is a failure, not a skip. Under the GPU profile
//! (`IGNIS_GPU_PROFILE=1`) each skip is a failure (ADR 0006). The expert hash
//! below runs only when asked for, after a conversion or a pack, never in the
//! GPU profile, and fails on a missing artifact (GitHub #901).

use std::path::Path;
use std::process::Command;

use ignis_artifact::flash_next::{self, fixture, FlashNextGeometry};
use ignis_artifact::machine_path;
use ignis_artifact::packer::{ARTIFACT_FILE_NAME, MTP_ARTIFACT_FILE_NAME};
use ignis_artifact::{verify, Reader, Sidecar};

#[test]
fn inspect_reads_the_flash_next_fixture() {
    let artifact = fixture::build("inspect").unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_ignis-artifact-inspect"))
        .arg(&artifact.path)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "{stdout}\n{}", String::from_utf8_lossy(&output.stderr));
    assert!(stdout.contains("identity: qwen3.8-flash-next/"), "{stdout}");
    assert!(stdout.contains("objects: 99 (92 tensors, 7 resources)"), "{stdout}");
    for format in ["TRELLIS_MUL1_K2", "TRELLIS_MUL1_K2P5", "TRELLIS_MUL1_K3", "TRELLIS_MUL1_K4", "Q4G32_F16S", "I64"] {
        assert!(stdout.contains(&format!("format {format}:")), "{format} in {stdout}");
    }
    // The digest retained state names the artifact by (ADR 0029): two
    // variants of one model tell apart by it (GitHub #422).
    let hash: String = Reader::open(&artifact.path).unwrap().content_hash().iter().map(|b| format!("{b:02x}")).collect();
    assert!(stdout.contains(&format!("content hash: {hash}\n")), "{hash} in {stdout}");
}

#[test]
fn the_pack_binary_waits_then_finishes_a_work_tree_beside_it() {
    let tree = fixture::WorkTree::new("pack-binary").unwrap();
    for unit in ["frontend", "global", "ngram"] {
        tree.write_unit(unit).unwrap();
    }
    tree.write_converter_json().unwrap();
    let run = || {
        Command::new(env!("CARGO_BIN_EXE_ignis-artifact-pack"))
            .arg("--work")
            .arg(tree.work_dir())
            .args(["--geometry", "fixture", "--header-mib", "1"])
            .output()
            .unwrap()
    };
    let waiting = run();
    let stdout = String::from_utf8_lossy(&waiting.stdout);
    assert_eq!(waiting.status.code(), Some(3), "{stdout}");
    assert!(stdout.contains("waiting: 3/5 units appended, layers/L00 is not complete yet"), "{stdout}");

    tree.write_unit("layers/L00").unwrap();
    tree.write_unit("layers/L01").unwrap();
    let done = run();
    let stdout = String::from_utf8_lossy(&done.stdout);
    assert!(done.status.success(), "{stdout}\n{}", String::from_utf8_lossy(&done.stderr));
    assert!(stdout.contains("99 objects"), "{stdout}");
    // --out defaults to the artifact's name beside work/.
    let artifact = tree.work_dir().parent().unwrap().join(ARTIFACT_FILE_NAME);
    let reader = Reader::open(&artifact).unwrap();
    flash_next::bind(&reader, &FlashNextGeometry::fixture()).expect("the packed tree binds");
}

#[test]
fn the_pack_binary_packs_an_mtp_companion_beside_its_work_tree() {
    let main = fixture::build("pack-binary-mtp").unwrap();
    main.tree.write_mtp(&main.path).unwrap();
    let run = |pair: bool| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_ignis-artifact-pack"));
        command.arg("--work").arg(main.tree.mtp_work_dir()).args(["--family", "mtp"]);
        if pair {
            command.arg("--pair-main").arg(&main.path);
        }
        command.output().unwrap()
    };
    let unpaired = run(false);
    assert_eq!(unpaired.status.code(), Some(2), "{}", String::from_utf8_lossy(&unpaired.stderr));
    assert!(String::from_utf8_lossy(&unpaired.stderr).contains("--family mtp needs --pair-main"));

    let done = run(true);
    let stdout = String::from_utf8_lossy(&done.stdout);
    assert!(done.status.success(), "{stdout}\n{}", String::from_utf8_lossy(&done.stderr));
    // --out defaults to the companion's name beside work-mtp/, with its identity.
    let companion = main.tree.mtp_work_dir().parent().unwrap().join(MTP_ARTIFACT_FILE_NAME);
    let reader = Reader::open(&companion).unwrap();
    assert_eq!(reader.identity().model_id, "qwen3.8-flash-next-mtp");
    assert!(reader.find("mtp.fc_hidden.weight").is_some());
}

/// The real artifact's path, or `None` (with the reason printed) when this
/// machine has none -- a CI runner, or a conversion still in progress. A
/// conversion recorded complete with no artifact is a failure, not a skip.
fn real_artifact_path() -> Option<std::path::PathBuf> {
    let model_dir = machine_path("IGNIS_FLASH_NEXT_DIR");
    if !model_dir.exists() {
        skip(&format!("{} does not exist", model_dir.display()));
        return None;
    }
    let path = model_dir.join(ARTIFACT_FILE_NAME);
    if !path.exists() {
        let record = model_dir.join("work").join("converter.json");
        let complete = std::fs::read(&record)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
            .is_some_and(|value| value["status"] == "complete");
        assert!(
            !complete,
            "{} records a complete conversion but {} is missing: run ignis-artifact-pack --work {}",
            record.display(),
            path.display(),
            model_dir.join("work").display()
        );
        skip(&format!("the conversion in {} has not completed", model_dir.display()));
        return None;
    }
    Some(path)
}

/// A skip, printed, or under the GPU profile a failure (ADR 0006).
/// `ignis_core::gpu_profile::skip_or_fail` decides this in the
/// crates above this one; this crate is beneath ignis-core, so it reads the
/// variable the profile sets itself (its preflight is the GPU's, and nothing
/// here touches the GPU).
fn skip(reason: &str) {
    assert!(
        std::env::var("IGNIS_GPU_PROFILE").as_deref() != Ok("1"),
        "{reason} -- GPU profile active (IGNIS_GPU_PROFILE=1): a missing fixture is a hard failure, never a skip (ADR 0006)"
    );
    eprintln!("skip: {reason}");
}

/// The real artifact, when present: the reader parses it, the binder
/// consumes every object and the sidecar invariants hold. Seconds: nothing
/// here reads the 71.8 GB of payload.
#[test]
fn real_flash_next_artifact_binds_every_object() {
    let Some(path) = real_artifact_path() else { return };
    let reader = Reader::open(&path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let geometry = FlashNextGeometry::of(&reader).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(geometry, FlashNextGeometry::qwen38_flash_next(), "its own config gives the published geometry");
    let bound = flash_next::bind(&reader, &geometry)
        .unwrap_or_else(|e| panic!("bind {}: {e}", path.display()));
    assert_eq!(bound.plan.object_count, reader.objects().len(), "every object consumed");
    assert_eq!(bound.experts.layers(), 48);
    assert_eq!(bound.experts.class_counts().values().sum::<usize>(), 48 * 512 * 2);
    assert_eq!(bound.plan.streamed_objects[0].bytes, 320_001_536 * 90, "the host-streamed n-gram table");

    let sidecar_path = format!("{}.conversion.json", path.display());
    let sidecar = Sidecar::load(Path::new(&sidecar_path))
        .unwrap_or_else(|e| panic!("load {sidecar_path}: {e}"));
    assert!(verify(&reader, &sidecar).unwrap().is_clean(), "file size and object count hold");
}

/// The expert hash below guards the artifact's bytes, not the code (GitHub
/// #901): the GPU profile's sweep, which runs every `--ignored` test, skips it
/// by name in both scripts, and the conversion's chain runs it once the
/// container is packed.
#[test]
fn the_expert_hash_runs_after_a_conversion_and_not_in_the_gpu_profile() {
    let name = "real_flash_next_expert_bytes_are_the_converters";
    let ps1 = include_str!("../../../scripts/gpu-profile.ps1");
    let listed = ps1.split("$NotGpuLegs = @(").nth(1).and_then(|rest| rest.split(')').next()).expect("gpu-profile.ps1 lists $NotGpuLegs");
    assert!(listed.contains(&format!("\"{name}\"")), "scripts/gpu-profile.ps1's $NotGpuLegs: {listed}");
    let sh = include_str!("../../../scripts/gpu-profile.sh");
    let listed = sh.split("not_gpu_legs=(").nth(1).and_then(|rest| rest.split(')').next()).expect("gpu-profile.sh lists not_gpu_legs");
    assert!(listed.lines().any(|line| line.trim() == name), "scripts/gpu-profile.sh's not_gpu_legs: {listed}");
    let launch = include_str!("../../../tools/flash-next-converter/launch.ps1");
    assert!(launch.contains(&format!("\"{name}\"")), "tools/flash-next-converter/launch.ps1 does not run {name}");
}

/// Every layer's expert bytes in the real artifact are the converter's
/// `experts.bin`. Ignored: it hashes tens of GB, minutes on every
/// `cargo test`, and guards the artifact's bytes, not the code (GitHub #901).
/// The conversion's chain (`tools/flash-next-converter/launch.ps1`) runs it
/// once the container is packed; after a pack by hand, run it by hand, with
/// `IGNIS_FLASH_NEXT_DIR` naming the artifact's directory:
/// `cargo test -p ignis-artifact --test flash_next_artifact -- --ignored --exact real_flash_next_expert_bytes_are_the_converters`.
/// The GPU profile's sweep skips it by name. It runs only when asked for, so
/// a missing artifact fails it rather than skips it.
#[test]
#[ignore = "hashes every expert byte of the real 71.8 GB artifact: run after a conversion or repack"]
fn real_flash_next_expert_bytes_are_the_converters() {
    let path = machine_path("IGNIS_FLASH_NEXT_DIR").join(ARTIFACT_FILE_NAME);
    assert!(
        path.exists(),
        "no Flash-Next artifact at {}: the expert hash runs only when asked for, so a missing artifact fails it \
         (IGNIS_FLASH_NEXT_DIR names the artifact's directory)",
        path.display()
    );
    let reader = Reader::open(&path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let bound = flash_next::bind(&reader, &FlashNextGeometry::qwen38_flash_next())
        .unwrap_or_else(|e| panic!("bind {}: {e}", path.display()));
    let sidecar_path = format!("{}.conversion.json", path.display());
    let record: serde_json::Value = serde_json::from_slice(&std::fs::read(&sidecar_path).unwrap()).unwrap();
    assert_eq!(
        flash_next::check_experts_sha256(&reader, &bound.experts, &record).unwrap(),
        48,
        "every layer's expert bytes are the converter's experts.bin"
    );
}
