//! Qwen4-35B-A3B's DFlash2 drafter on CI (GitHub #813):
//! `tests/fixtures/qwen4_35b_a3b_work_dflash2/` is a drafter at the reduced
//! model's sizes, which the drafter's converter wrote
//! (`tools/27b-nvfp4-converter/drafter_fixture.py`), its `config.json` stating
//! other values than the published drafter's wherever no shape tells them.
//! It is packed beside the reduced model of `qwen4_converter_fixture.rs`,
//! held to it, bound and placed on a CPU device; then repacked as a part of
//! the model's `.ignis` file, or added beside a `.ignis` file that has none.

use std::path::{Path, PathBuf};
use std::process::Command;

use ignis_artifact::flash_next::{self, dflash2, FlashNextGeometry, QWEN4_35B_A3B_MODEL_ID};
use ignis_artifact::ignis::pack::{add, repack, Add, Layout, Repack};
use ignis_artifact::packer::{pack, sidecar_path, PackOptions, PackOutcome};
use ignis_artifact::{materialize, CpuDevice, Reader};

/// A scratch directory removed on drop.
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

/// The reduced model packed into `name`'s scratch directory, and its
/// drafter packed beside it through the packer's own command.
fn packed(name: &str) -> (Scratch, PathBuf, PathBuf) {
    let scratch = Scratch(std::env::temp_dir().join(format!("ignis-qwen4-dflash2-{name}-{}", std::process::id())));
    let _ = std::fs::remove_dir_all(&scratch.0);
    std::fs::create_dir_all(&scratch.0).unwrap();
    let work = fixtures().join("qwen4_35b_a3b_work");
    let config = serde_json::from_slice(&std::fs::read(work.join("frontend/config.json")).unwrap()).unwrap();
    let main = scratch.0.join("reduced-v2.ninfer");
    let mut options = PackOptions::qwen4_35b_a3b(work, main.clone(), FlashNextGeometry::from_config(&config, 512).unwrap());
    options.keep_work = true;
    options.accept_status = vec!["fixture".into()];
    options.header_bytes = 1 << 20;
    assert!(matches!(pack(&options, &mut |_| {}).unwrap(), PackOutcome::Finished { .. }));
    let drafter = drafter_beside(&main);
    (scratch, main, drafter)
}

/// The reduced drafter packed beside the reduced model at `main` through the
/// packer's own command, from a copy of its work tree beside them: its file.
pub(crate) fn drafter_beside(main: &Path) -> PathBuf {
    let tree = main.with_file_name("work-dflash2");
    copy_dir(&fixtures().join("qwen4_35b_a3b_work_dflash2"), &tree);
    let done = Command::new(env!("CARGO_BIN_EXE_ignis-artifact-pack"))
        .arg("--work")
        .arg(&tree)
        .args(["--family", "dflash2", "--accept-status", "fixture", "--pair-main"])
        .arg(main)
        .output()
        .unwrap();
    assert!(done.status.success(), "{}{}", String::from_utf8_lossy(&done.stdout), String::from_utf8_lossy(&done.stderr));
    let drafter = main.with_file_name(dflash2::Companion::of(QWEN4_35B_A3B_MODEL_ID).unwrap().file_name);
    assert!(drafter.exists(), "--out defaults to the model's own name for its drafter");
    drafter
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &to.join(entry.file_name()));
        } else {
            std::fs::copy(entry.path(), to.join(entry.file_name())).unwrap();
        }
    }
}

fn refusal(main: &Path) -> String {
    let reader = Reader::open(main).unwrap();
    let geometry = FlashNextGeometry::of(&reader).unwrap();
    dflash2::open(main, &reader, &geometry).err().expect("refused").to_string()
}

/// Every value comes from the drafter's own config (none is the published
/// drafter's or the 27B's), its objects are what those sizes give, and every
/// tensor is placed on the device, which then holds the bytes the plan says.
#[test]
fn the_reduced_drafter_packs_beside_its_model_and_loads_at_its_own_sizes() {
    let (_scratch, main_path, drafter) = packed("load");
    let main = Reader::open(&main_path).unwrap();
    let target = FlashNextGeometry::of(&main).unwrap();
    assert_eq!(dflash2::companion_path(&main_path, &main).unwrap(), drafter);
    let opened = dflash2::open(&main_path, &main, &target).expect("the drafter opens beside its model");
    let g = &opened.geometry;
    assert_eq!((g.layers, g.hidden, g.vocab, g.intermediate), (2, 128, 512, 192));
    assert_eq!((g.attention_heads, g.kv_heads, g.head_dim), (2, 1, 32));
    assert_eq!(g.target_layer_ids, [0, 1, 2]);
    assert!(g.causal);
    assert_eq!((g.mask_token_id, g.sliding_window, g.block_size, g.selector_top_k), (509, 64, 4, 8));
    assert_eq!((g.conv_group, g.rope_theta, g.rms_norm_eps), (4, 20_000.0, 1e-5));
    assert_eq!(opened.companion.tapped_layers(g), [1, 2, 3]);
    assert_eq!(opened.reader.identity().model_id, "qwen4-35b-a3b-dflash2");

    assert_eq!(opened.plan.handles.len(), 2 + 2 * 12 + 4);
    assert_eq!(opened.plan.plan.device_objects.len(), opened.plan.handles.len(), "every tensor on the device");
    assert_eq!(opened.plan.plan.host_objects.len(), 1, "the config in host memory");
    let mut device = CpuDevice::new();
    let placed = materialize(&opened.reader, &opened.plan.plan, &mut device, None).unwrap();
    assert_eq!(device.used_bytes(), opened.device_bytes());
    let projection = placed.device_view(opened.plan.handles["dflash2/feature_projection"]).unwrap();
    assert_eq!(projection.bytes, 128 * 3 * 128 / 2 + 128 * 3 * 128 / 16 + 4, "three taps of 128, in NVFP4");
    let said = opened.describe();
    assert!(said.contains("2 layers of 128") && said.contains("target layers 1, 2, 3") && said.contains("MiB"), "{said}");
}

/// ADR 0109: the drafter is a part of the model's `.ignis` file that loads on
/// its own. A load without it opens the model, binds it and needs neither the
/// drafter's file nor its part; a load with it refuses, naming the file, when
/// that file is missing, and naming the part when the model has none.
#[test]
fn the_drafter_is_a_part_of_its_own_that_a_load_without_it_never_needs() {
    let (scratch, main, drafter) = packed("part");
    let repacked = |name: &str, parts: Vec<(String, PathBuf)>| {
        let options = Repack { main: main.clone(), companions: parts, smallest_card_gb: 32, version: 1, date: "2026-12-05".into() };
        repack(&options, &scratch.0.join(name), Layout::Parts, &mut |_| {}).unwrap()
    };
    let file = repacked("model.ignis", vec![("dflash2".into(), drafter.clone())]);
    let target = {
        let reader = Reader::open(&file).unwrap();
        let target = FlashNextGeometry::of(&reader).unwrap();
        let part = dflash2::open(&file, &reader, &target).expect("the drafter loads from its part");
        assert_eq!(part.reader.identity(), Reader::open(&drafter).unwrap().identity());
        assert_eq!(part.device_bytes(), dflash2::open(&main, &Reader::open(&main).unwrap(), &target).unwrap().device_bytes());
        target
    };

    // Its file mapped no more, the drafter's part is taken away.
    let own = scratch.0.join("model.dflash2.ignis");
    std::fs::remove_file(&own).unwrap();
    let reader = Reader::open(&file).expect("a model whose drafter's file is not there still opens");
    flash_next::bind_as(&reader, QWEN4_35B_A3B_MODEL_ID, &target).expect("and binds, without the drafter");
    let err = refusal(&file);
    assert!(err.contains("model.dflash2.ignis") && err.contains("missing"), "{err}");

    let without = repacked("bare.ignis", Vec::new());
    let err = refusal(&without);
    assert!(err.contains("no dflash2 part"), "{err}");
}

/// GitHub #818 (ADR 0109): a model whose `.ignis` file has no drafter, as
/// the one published, gets it in a file of its own beside it,
/// `<model>.dflash2.ignis`, which a load that drafts with DFlash2 finds:
/// whoever has the model downloads that file alone. The model's file and the
/// hash its state is named by stay as they were; without the added file the
/// model opens and binds, and the drafter is refused naming it. A drafter is
/// added only to the model of the main container it is pinned to.
#[test]
fn a_drafter_added_beside_a_model_file_without_one_loads_from_its_own_file() {
    let (scratch, main, drafter) = packed("added");
    let options = Repack { main: main.clone(), companions: Vec::new(), smallest_card_gb: 32, version: 1, date: "2026-12-05".into() };
    let model = repack(&options, &scratch.0.join("qwen4.ignis"), Layout::One, &mut |_| {}).unwrap();
    let (before, hash) = (std::fs::read(&model).unwrap(), Reader::open(&model).unwrap().content_hash());
    assert!(refusal(&model).contains("no dflash2 part"));

    let adding = |model: &Path, main: &Path| {
        let options = Add {
            model: model.to_path_buf(),
            main: main.to_path_buf(),
            part: dflash2::PART.into(),
            companion: drafter.clone(),
            version: 1,
            date: "2026-12-06".into(),
        };
        add(&options, &mut |_| {})
    };
    let added = adding(&model, &main).unwrap();
    assert_eq!(added, scratch.0.join("qwen4.dflash2.ignis"));
    assert!(std::fs::read(&model).unwrap() == before, "the model's file is as it was");
    let target = {
        let reader = Reader::open(&model).unwrap();
        assert_eq!(reader.content_hash(), hash);
        let target = FlashNextGeometry::of(&reader).unwrap();
        let opened = dflash2::open(&model, &reader, &target).expect("the drafter loads from the file beside the model");
        let own = dflash2::open(&main, &Reader::open(&main).unwrap(), &target).unwrap();
        assert_eq!(opened.reader.identity(), own.reader.identity());
        assert_eq!((&opened.geometry, opened.device_bytes()), (&own.geometry, own.device_bytes()));
        target
    };

    std::fs::remove_file(&added).unwrap();
    let reader = Reader::open(&model).expect("a model whose drafter's file is not there still opens");
    flash_next::bind_as(&reader, QWEN4_35B_A3B_MODEL_ID, &target).expect("and binds, without the drafter");
    let err = refusal(&model);
    assert!(err.contains("qwen4.dflash2.ignis") && err.contains("no dflash2 part"), "{err}");

    // The drafter is pinned to the reduced Qwen4: a model of another main container does not take it.
    let flash_next = flash_next::fixture::build("dflash2-added").unwrap();
    let other = flash_next.as_ignis("other", Layout::One).unwrap();
    let err = adding(&other, &flash_next.path).unwrap_err().to_string();
    assert!(err.contains("the dflash2 companion is pinned to another main container"), "{err}");
    let err = adding(&other, &main).unwrap_err().to_string();
    assert!(err.contains("reduced-v2.ninfer is not the model of other.ignis"), "{err}");
    assert!(!other.with_file_name("other.dflash2.ignis").exists());
    drop(scratch);
}

/// What is beside the model under its drafter's name and is not its drafter,
/// whole, is refused before any of it is bound: nothing, a truncated file, a
/// drafter pinned to another main container, another container in its place.
/// Flash-Next has no drafter of its own.
#[test]
fn a_missing_incomplete_or_foreign_drafter_is_refused_by_name() {
    let (scratch, main, drafter) = packed("refused");
    let name = dflash2::Companion::of(QWEN4_35B_A3B_MODEL_ID).unwrap().file_name;
    let bytes = std::fs::read(&drafter).unwrap();
    let sidecar = std::fs::read(sidecar_path(&drafter)).unwrap();

    std::fs::remove_file(&drafter).unwrap();
    let err = refusal(&main);
    assert!(err.contains(name) && err.contains("not beside"), "{err}");

    std::fs::write(&drafter, &bytes[..bytes.len() - 4096]).unwrap();
    let err = refusal(&main);
    assert!(err.contains(name), "incomplete: {err}");
    std::fs::write(&drafter, &bytes).unwrap();

    let mut pinned: serde_json::Value = serde_json::from_slice(&sidecar).unwrap();
    pinned["pair"]["main"]["content_hash"] = serde_json::json!("00");
    std::fs::write(sidecar_path(&drafter), pinned.to_string()).unwrap();
    let err = refusal(&main);
    assert!(err.contains("DFlash2") && err.contains("pair.main.content_hash"), "{err}");

    // The main container in the drafter's place, with the drafter's pin.
    std::fs::copy(&main, &drafter).unwrap();
    std::fs::write(sidecar_path(&drafter), &sidecar).unwrap();
    let err = refusal(&main);
    assert!(err.contains("qwen4-35b-a3b-dflash2") && err.contains("artifact model_id qwen4-35b-a3b "), "{err}");

    let flash_next = flash_next::fixture::build("dflash2-flash-next").unwrap();
    let err = refusal(&flash_next.path);
    assert!(err.contains("qwen3.8-flash-next has no DFlash2 drafter"), "{err}");
    drop(scratch);
}
