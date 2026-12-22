//! The grammars of a Flash-Next load over its **real tokenizer** (GitHub
//! #994, #581), as `qwen4_grammar_real_tokenizer` holds Qwen4-35B-A3B's: the
//! provider a load serves (`ArtifactTemplateProvider::serving`) reads the
//! model's own logits row -- the vocabulary its file names -- as bytes, and
//! a held answer the model writes in its own tokens, the turn's end after
//! it, passes the grammar token by token, under `json_object` and under a
//! strict schema. The tokens a held answer starts after (`</think>`) and a
//! call opens with (`<tool_call>`) are one id each, as the server needs them.
//!
//! CPU-only; it reads the file's frontend and geometry, no weight.
//! Machine-local: skips when the file is not in `IGNIS_FLASH_NEXT_DIR`.

use ignis_artifact::flash_next::FlashNextGeometry;
use ignis_artifact::{FrontendSet, Reader};
use ignis_core::compute::ModelFamily;
use ignis_grammar::{GrammarLimits, Matcher};
use ignis_server::artifact_template::ArtifactTemplateProvider;
use ignis_server::template::TemplateProvider;

/// The file's reader, or `None` (a skip) where it is not on disk.
fn artifact() -> Option<Reader> {
    let path = ignis_artifact::machine_path("IGNIS_FLASH_NEXT_DIR").join(ignis_artifact::packer::ARTIFACT_FILE_NAME);
    if !path.exists() {
        eprintln!("skip: {} does not exist", path.display());
        return None;
    }
    Some(Reader::open(&path).expect("open the artifact"))
}

#[test]
fn a_held_answer_in_the_models_own_tokens_passes_its_grammar() {
    let Some(reader) = artifact() else { return };
    let width = FlashNextGeometry::of(&reader).expect("its geometry").vocab as usize;
    assert_eq!(width, 248_320, "the logits row's columns");
    let frontend = FrontendSet::from_reader(&reader).expect("its frontend");
    let stop = frontend.eos_token_id().expect("the file names its end of turn");
    let provider = ArtifactTemplateProvider::serving(frontend, ModelFamily::FlashNext, width, GrammarLimits::default());
    let grammars = provider.grammars().expect("the vocabulary reads as bytes");
    let vocab = grammars.vocab();
    assert_eq!(vocab.len(), width);
    let text = (0..width as u32).filter(|&id| vocab.token_bytes(id).is_some()).count();
    assert!(text > 240_000, "{text} columns read as text");
    assert!(vocab.is_stop(stop), "the turn's end ends an answer");
    for literal in ["</think>", "<tool_call>"] {
        assert_eq!(provider.encode_literal(literal).map(|ids| ids.len()), Some(1), "{literal} is one token");
    }

    let schema = r#"{"type":"object","properties":{"name":{"type":"string"},"legs":{"type":"integer"},"toys":{"type":"array","items":{"type":"string"}}},"required":["name","legs","toys"],"additionalProperties":false}"#;
    let answer = "{\"name\": \"Tom\", \"legs\": 4, \"toys\": [\"ball\", \"mouse\"]}";
    let ids = provider.encode_literal(answer).expect("the answer's ids");
    for (what, grammar) in [("json_object", grammars.json_object()), ("json_schema", grammars.json_schema(schema, true).expect("compiles"))] {
        let mut matcher = Matcher::new(grammar);
        assert_eq!(matcher.accept_run(&ids), ids.len(), "{what}: the answer passes token by token");
        assert!(matcher.accept(stop), "{what}: the turn's end ends it");
        assert!(matcher.is_finished(), "{what}");
    }
}
