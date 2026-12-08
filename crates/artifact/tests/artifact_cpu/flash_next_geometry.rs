//! Flash-Next's dimensions come from the model being loaded (GitHub #797): the
//! `frontend/config.json` every container of the family carries is read into
//! a [`FlashNextGeometry`], and a field it lacks, or one that fits no other,
//! is refused by its name in that config.
//!
//! `fixtures/configs/` holds two published configs, as their repositories
//! serve them: `Qwen/Qwen3.8-Flash-Next` at `de4b8e4d`, the one the packed
//! artifact carries, and `Qwen/Qwen4-35B-A3B` at `849378c8`, whose dimensions
//! differ wherever the two models' do.

use ignis_artifact::flash_next::{self, fixture, FlashNextGeometry};
use ignis_artifact::Reader;
use serde_json::{json, Value};

const FLASH_NEXT: &str = include_str!("../fixtures/configs/qwen3_8_flash_next.json");
const QWEN4: &str = include_str!("../fixtures/configs/qwen4_35b_a3b.json");

fn config(text: &str) -> Value {
    serde_json::from_str(text).unwrap()
}

#[test]
fn flash_nexts_published_config_gives_the_geometry_the_crate_states() {
    let geometry = FlashNextGeometry::from_config(&config(FLASH_NEXT), 320_001_536).unwrap();
    assert_eq!(geometry, FlashNextGeometry::qwen38_flash_next());
}

#[test]
fn qwen4_35b_a3bs_published_config_gives_the_geometry_the_crate_states() {
    let geometry = FlashNextGeometry::from_config(&config(QWEN4), 160_003_584).unwrap();
    assert_eq!(geometry, FlashNextGeometry::qwen4_35b_a3b());
}

/// A model of other dimensions gives its own: what Flash-Next's 10 of 512
/// experts, 262,144 trained positions or 160-wide n-gram rows would be wrong
/// for.
#[test]
fn another_models_config_gives_its_own_dimensions() {
    let g = FlashNextGeometry::from_config(&config(QWEN4), 80_000_000).unwrap();
    assert_eq!((g.layers, g.hidden, g.vocab, g.hc_rank), (40, 2048, 248_320, 256));
    assert_eq!((g.attention_heads, g.kv_heads, g.head_dim, g.gdn_value_heads), (16, 2, 256, 32));
    assert_eq!((g.experts, g.experts_per_token, g.expert_intermediate, g.shared_intermediate), (256, 8, 512, 512));
    assert_eq!((g.ngram_vocab_base, g.ngram_vocab_divisor, g.ngram_parts), (10_000_000, 512, 128));
    assert_eq!((g.ngram_heads(), g.ngram_head_dim), (16, 128));
    assert_eq!(g.trained_positions, 1_048_576);
}

/// The config the converter writes for its reduced model is the geometry the
/// crate's fixtures are built at. Its `eos_token_id` is null, which the
/// hashing has no use for and the reader refuses, so the test names one.
#[test]
fn the_converters_reduced_config_gives_the_fixture_geometry() {
    let mut reduced = config(include_str!("../fixtures/flash_next_work/frontend/config.json"));
    let err = FlashNextGeometry::from_config(&reduced, 1_000).unwrap_err().to_string();
    assert!(err.contains("eos_token_id"), "{err}");
    reduced["text_config"]["eos_token_id"] = json!(500);
    assert_eq!(FlashNextGeometry::from_config(&reduced, 1_000).unwrap(), FlashNextGeometry::fixture());
}

/// A field the config lacks is refused by its name, never another model's
/// value, and so is one that does not fit the rest.
#[test]
fn a_config_is_refused_by_the_name_of_the_field_that_is_wrong() {
    let refusal = |field: &str, value: Value| {
        let mut config = config(QWEN4);
        match value {
            Value::Null => drop(config["text_config"].as_object_mut().unwrap().remove(field)),
            value => config["text_config"][field] = value,
        }
        FlashNextGeometry::from_config(&config, 80_000_000).unwrap_err().to_string()
    };
    for field in [
        "num_experts",
        "num_experts_per_tok",
        "moe_intermediate_size",
        "shared_expert_intermediate_size",
        "ngram_vocab_size_base",
        "make_ngram_vocab_size_divisible_by",
        "ple_embed_dim",
        "max_position_embeddings",
        "layer_types",
        "eos_token_id",
    ] {
        let err = refusal(field, Value::Null);
        assert!(err.contains(field), "{field} missing: {err}");
    }
    for field in ["num_experts", "num_experts_per_tok", "moe_intermediate_size", "ngram_vocab_size_base", "make_ngram_vocab_size_divisible_by"] {
        let err = refusal(field, json!(0));
        assert!(err.contains(field), "{field} of 0: {err}");
    }
    for (field, value, why) in [
        ("num_experts_per_tok", json!(257), "num_experts"),
        ("ple_embed_dim", json!(2049), "16 n-gram heads"),
        ("ple_embed_dim", json!(16 * 48), "48"),
        ("linear_value_head_dim", json!(64), "linear_key_head_dim"),
        ("ple_layer_ids", json!([2, 3]), "single layer"),
        ("max_position_embeddings", json!(1u64 << 40), "1099511627776"),
    ] {
        let err = refusal(field, value);
        assert!(err.contains(field) && err.contains(why), "{field}: {err}");
    }
}

/// A container's geometry is read from its own `frontend/config.json` and its
/// own table, and it binds at that geometry.
#[test]
fn a_containers_geometry_is_its_own_and_binds() {
    let artifact = fixture::build("geometry").unwrap();
    let reader = Reader::open(&artifact.path).unwrap();
    let geometry = FlashNextGeometry::of(&reader).unwrap();
    assert_eq!(geometry, FlashNextGeometry::fixture());
    flash_next::bind(&reader, &geometry).expect("the container binds at its own geometry");
}

/// A config that says something else than the tensors hold is refused naming
/// the tensor that differs: the expert sizes, the n-gram rows' width.
#[test]
fn a_config_the_containers_tensors_do_not_fit_is_refused_naming_the_tensor() {
    let refusal = |field: &str, value: u64| {
        let tree = fixture::WorkTree::new(&format!("geometry-{field}")).unwrap();
        tree.write_all().unwrap();
        let path = tree.work_dir().join("frontend/config.json");
        let mut config: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert!(config["text_config"][field].is_u64(), "the fixture states {field}");
        config["text_config"][field] = json!(value);
        std::fs::write(&path, config.to_string()).unwrap();
        tree.mark_done("frontend").unwrap();
        let artifact = fixture::build_from(tree).unwrap();
        let reader = Reader::open(&artifact.path).unwrap();
        flash_next::bind(&reader, &FlashNextGeometry::of(&reader).unwrap()).unwrap_err().to_string()
    };
    let experts = refusal("moe_intermediate_size", 256);
    assert!(experts.contains("layers.0.mlp.experts.0."), "{experts}");
    let rows = refusal("ple_embed_dim", 256);
    assert!(rows.contains("layers.1.ple."), "{rows}");
}
