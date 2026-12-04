//! Qwen4-35B-A3B's artifact on CI (GitHub #800): `tests/fixtures/qwen4_35b_a3b_work/`
//! is one block of the model at small sizes, which the converter wrote through
//! the writers the full conversion uses (`convert.py fixture --reduced --model
//! qwen4-35b-a3b`), with the frontend the model publishes. Its tokenizer is the
//! published one, reduced to what the texts below need.

use std::path::{Path, PathBuf};

use ignis_artifact::flash_next::{self, fixture, FlashNextGeometry, QWEN4_35B_A3B_MODEL_ID};
use ignis_artifact::frontend::Tokenizer;
use ignis_artifact::packer::{pack, PackOptions, PackOutcome};
use ignis_artifact::Reader;
use ignis_core::compute::ModelFamily;

/// A scratch directory removed on drop.
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn work() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4_35b_a3b_work")
}

/// The tree packed into `name`'s scratch directory, and its container.
fn packed(name: &str) -> (Scratch, Reader) {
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
