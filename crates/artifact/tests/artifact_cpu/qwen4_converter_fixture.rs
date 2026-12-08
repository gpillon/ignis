//! Qwen4-35B-A3B's artifact on CI (GitHub #800): `tests/fixtures/qwen4_35b_a3b_work/`
//! is one block of the model at small sizes, which the converter wrote through
//! the writers the full conversion uses (`convert.py fixture --reduced --model
//! qwen4-35b-a3b`), with the frontend the model publishes. Its tokenizer is the
//! published one, reduced to what the texts below need.

use std::path::{Path, PathBuf};

use ignis_artifact::flash_next::{self, fixture, mtp, vision, FlashNextGeometry, QWEN4_35B_A3B_MODEL_ID};
use ignis_artifact::frontend::Tokenizer;
use ignis_artifact::packer::{pack, sidecar_path, PackOptions, PackOutcome};
use ignis_artifact::Reader;
use ignis_core::compute::ModelFamily;
use sha2::{Digest, Sha256};

/// A scratch directory removed on drop.
pub(crate) struct Scratch(pub(crate) PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn work() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4_35b_a3b_work")
}

/// The tree packed into `name`'s scratch directory, and its container.
pub(crate) fn packed(name: &str) -> (Scratch, Reader) {
    let scratch = Scratch(std::env::temp_dir().join(format!("ignis-qwen4-{name}-{}", std::process::id())));
    let _ = std::fs::remove_dir_all(&scratch.0);
    std::fs::create_dir_all(&scratch.0).unwrap();
    let config = serde_json::from_slice(&std::fs::read(work().join("frontend/config.json")).unwrap()).unwrap();
    // The rows are the fixture's table's (its config states none).
    let geometry = FlashNextGeometry::from_config(&config, 512).unwrap();
    let artifact = scratch.0.join("reduced-v2.ninfer");
    let mut options = PackOptions::qwen4_35b_a3b(work(), artifact.clone(), geometry);
    // The committed tree is read, never consumed.
    options.keep_work = true;
    options.accept_status = vec!["fixture".into()];
    options.header_bytes = 1 << 20;
    let outcome = pack(&options, &mut |_| {}).unwrap();
    assert!(matches!(outcome, PackOutcome::Finished { converter_merged: true, .. }), "{outcome:?}");
    let reader = Reader::open(&artifact).unwrap();
    (scratch, reader)
}

#[test]
fn the_reduced_model_packs_and_binds_at_its_own_dimensions() {
    let (_scratch, reader) = packed("bind");
    let geometry = FlashNextGeometry::of(&reader).unwrap();
    assert_eq!((geometry.layers, geometry.hidden, geometry.vocab, geometry.hc_rank), (4, 128, 512, 16));
    assert_eq!((geometry.experts, geometry.experts_per_token, geometry.expert_intermediate), (4, 3, 128));
    assert_eq!((geometry.ngram_head_dim, geometry.ngram_rows, geometry.trained_positions), (128, 512, 1_048_576));

    let bound = flash_next::bind_as(&reader, QWEN4_35B_A3B_MODEL_ID, &geometry).expect("the reduced model binds");
    assert_eq!(bound.plan.object_count, reader.objects().len());
    assert_eq!(bound.experts.class_counts().len(), 8, "all eight K classes");
}

/// The header names the family, and neither family's container binds as the
/// other's.
#[test]
fn the_family_is_the_headers_and_another_familys_is_refused_by_name() {
    let (_scratch, reader) = packed("family");
    assert_eq!(reader.identity().model_id, "qwen4-35b-a3b");
    assert_eq!(ModelFamily::of_model_id(&reader.identity().model_id), Some(ModelFamily::Qwen4_35bA3b));

    let geometry = FlashNextGeometry::of(&reader).unwrap();
    let err = flash_next::bind(&reader, &geometry).unwrap_err().to_string();
    assert!(err.contains("qwen4-35b-a3b") && err.contains("qwen3.8-flash-next"), "{err}");

    let flash_next = fixture::build("not-qwen4").unwrap();
    let reader = Reader::open(&flash_next.path).unwrap();
    let geometry = FlashNextGeometry::of(&reader).unwrap();
    let err = flash_next::bind_as(&reader, QWEN4_35B_A3B_MODEL_ID, &geometry).unwrap_err().to_string();
    assert!(err.contains("qwen4-35b-a3b") && err.contains("qwen3.8-flash-next"), "{err}");
}

/// The container carries the published frontend: the chat template as it is,
/// and the tokenizer, with the ids the model's README prints for its example.
#[test]
fn the_container_carries_the_published_tokenizer_and_chat_template() {
    let (_scratch, reader) = packed("frontend");
    let resource = |name: &str| reader.payload(&format!("frontend/{name}")).unwrap().data.to_vec();
    assert_eq!(resource("chat_template.jinja"), std::fs::read(work().join("frontend/chat_template.jinja")).unwrap());
    assert_eq!(resource("chat_template.jinja").len(), 11_897, "the published file, whole");

    let tokenizer = Tokenizer::from_bytes(&resource("tokenizer.json")).unwrap();
    assert_eq!(
        tokenizer.encode("Write a Python function to merge two sorted linked lists.").unwrap(),
        [7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13]
    );
    assert_eq!(tokenizer.encode("<|im_start|>assistant\n<think>").unwrap(), [248_045, 74_455, 198, 248_068]);
}

/// Copies the committed head's tree into `to`, with the main container at
/// `main` recorded as the one it belongs to, as the head's conversion records
/// the one it was calibrated on.
pub(crate) fn head_work(main: &Path, to: &Path) {
    let from = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4_35b_a3b_work_mtp");
    std::fs::create_dir_all(to.join("mtp")).unwrap();
    for file in std::fs::read_dir(from.join("mtp")).unwrap() {
        let file = file.unwrap();
        std::fs::copy(file.path(), to.join("mtp").join(file.file_name())).unwrap();
    }
    let mut converter: serde_json::Value = serde_json::from_slice(&std::fs::read(from.join("converter.json")).unwrap()).unwrap();
    let digest: String = Sha256::digest(std::fs::read(main).unwrap()).iter().map(|b| format!("{b:02x}")).collect();
    converter["pair"] = serde_json::json!({"main": {"file": main.file_name().unwrap().to_str(), "file_sha256": digest}});
    std::fs::write(to.join("converter.json"), converter.to_string()).unwrap();
}

/// GitHub #806: the head the converter writes packs beside its model through
/// the packer's own command, named and shaped by the main container it is
/// paired with; it binds at the model's dimensions, and neither model's head
/// is taken for the other's.
#[test]
fn the_reduced_head_packs_beside_its_model_and_is_its_own() {
    let (scratch, main) = packed("head");
    let main_path = scratch.0.join("reduced-v2.ninfer");
    let work = scratch.0.join("work-mtp");
    head_work(&main_path, &work);
    let done = std::process::Command::new(env!("CARGO_BIN_EXE_ignis-artifact-pack"))
        .arg("--work")
        .arg(&work)
        .args(["--family", "mtp", "--accept-status", "fixture", "--pair-main"])
        .arg(&main_path)
        .output()
        .unwrap();
    assert!(done.status.success(), "{}{}", String::from_utf8_lossy(&done.stdout), String::from_utf8_lossy(&done.stderr));

    let own = mtp::Companion::of(&main.identity().model_id).unwrap();
    assert_eq!((own.identity.model_id.as_str(), own.file_name), ("qwen4-35b-a3b-mtp", "qwen4_35b_a3b_mtp_3p0-v2.ninfer"));
    let geometry = FlashNextGeometry::of(&main).unwrap();
    assert_eq!(mtp::companion_path(&main_path, &main).unwrap(), scratch.0.join(own.file_name));
    let (head, plan) = mtp::open(&main_path, &main, &geometry).expect("the head opens beside its main container");
    assert_eq!(head.identity(), &own.identity);
    assert_eq!((plan.handles.len(), plan.experts.len()), (29, 2 * 4));

    let flash_next = mtp::Companion::of("qwen3.8-flash-next").unwrap();
    let err = mtp::bind(&head, &flash_next, &geometry).err().unwrap().to_string();
    assert!(err.contains("qwen4-35b-a3b-mtp") && err.contains("qwen3.8-flash-next-mtp"), "{err}");
    let err = mtp::Companion::of("qwen3.8-27b").err().unwrap().to_string();
    assert!(err.contains("qwen3.8-27b"), "{err}");
}

/// GitHub #806: what lies under the head's name beside the model and is not
/// this model's head is refused naming both: nothing there, and Flash-Next's
/// head, by its pin and, with the pin rewritten, by its own identity.
#[test]
fn another_models_head_beside_the_model_is_refused_by_name() {
    let (scratch, main) = packed("other-head");
    let main_path = scratch.0.join("reduced-v2.ninfer");
    let geometry = FlashNextGeometry::of(&main).unwrap();
    let open = || mtp::open(&main_path, &main, &geometry).err().expect("refused").to_string();
    let path = mtp::companion_path(&main_path, &main).unwrap();
    let missing = open();
    assert!(missing.contains("qwen4_35b_a3b_mtp_3p0-v2.ninfer"), "{missing}");

    let flash_next = fixture::build("other-head").unwrap();
    flash_next.tree.write_mtp(&flash_next.path).unwrap();
    pack(&flash_next.tree.mtp_pack_options(flash_next.path.clone()), &mut |_| {}).unwrap();
    let theirs = flash_next.tree.mtp_artifact_path();
    std::fs::copy(&theirs, &path).unwrap();
    std::fs::copy(sidecar_path(&theirs), sidecar_path(&path)).unwrap();
    let pinned = open();
    assert!(pinned.contains("qwen3.8-flash-next") && pinned.contains("qwen4-35b-a3b"), "{pinned}");

    let mut sidecar: serde_json::Value = serde_json::from_slice(&std::fs::read(sidecar_path(&path)).unwrap()).unwrap();
    let hash: String = main.content_hash().iter().map(|b| format!("{b:02x}")).collect();
    let identity = main.identity();
    sidecar["pair"]["main"] =
        serde_json::json!({"model_id": identity.model_id, "weights_id": identity.weights_id, "content_hash": hash});
    std::fs::write(sidecar_path(&path), sidecar.to_string()).unwrap();
    let named = open();
    assert!(named.contains("qwen3.8-flash-next-mtp") && named.contains("qwen4-35b-a3b-mtp"), "{named}");
}

/// GitHub #827: the vision tower the converter writes packs beside its model
/// through the packer's own command, named by the main container it is paired
/// with; its merger writes the model's 2,048, and neither model's tower is
/// taken for the other's.
#[test]
fn the_reduced_models_vision_tower_packs_beside_it_and_is_its_own() {
    let (scratch, main) = packed("vision");
    let main_path = scratch.0.join("reduced-v2.ninfer");
    let tree = fixture::WorkTree::new("qwen4-vision").unwrap();
    tree.write_vision(&main_path).unwrap();
    let own = vision::Companion::of(&main.identity().model_id).unwrap();
    let done = std::process::Command::new(env!("CARGO_BIN_EXE_ignis-artifact-pack"))
        .arg("--work")
        .arg(tree.vision_work_dir())
        .args(["--family", "flash-next-vision", "--geometry", "fixture", "--pair-main"])
        .arg(&main_path)
        .output()
        .unwrap();
    assert!(done.status.success(), "{}{}", String::from_utf8_lossy(&done.stdout), String::from_utf8_lossy(&done.stderr));

    assert_eq!((own.identity.model_id.as_str(), own.identity.weights_id.as_str()), ("qwen4-35b-a3b-vision", "vision-w8-bf16-849378c"));
    assert_eq!(own.file_name, "qwen4_35b_a3b_vision-v2.ninfer");
    let flash_next = vision::Companion::of("qwen3.8-flash-next").unwrap();
    assert_eq!((own.tower().out_hidden, flash_next.tower().out_hidden), (2048, 2560));
    let packed = tree.vision_work_dir().with_file_name(own.file_name);
    let tower = Reader::open(&packed).expect("the tower, under its own name");
    vision::check_identity(&tower, &own).expect("its own tower");
    let err = vision::check_identity(&tower, &flash_next).unwrap_err().to_string();
    assert!(err.contains("qwen4-35b-a3b-vision") && err.contains("qwen3.8-flash-next-vision"), "{err}");
    let err = vision::Companion::of("qwen3.8-27b").err().unwrap().to_string();
    assert!(err.contains("qwen3.8-27b"), "{err}");
}
