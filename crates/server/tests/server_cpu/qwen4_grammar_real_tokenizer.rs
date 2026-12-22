//! The grammars of a Qwen4-35B-A3B load over its **real tokenizer** (GitHub
//! #994, spec #997): the provider a load serves
//! (`ArtifactTemplateProvider::serving`) reads the model's own logits row --
//! the vocabulary its file names -- as bytes, and a held answer the model
//! writes in its own tokens, the turn's end after it, passes the grammar
//! token by token, under `json_object` and under a strict schema. The tokens
//! a held answer starts after (`</think>`) and a call opens with
//! (`<tool_call>`) are one id each, as the server needs them.
//!
//! The answers over the mock are `qwen4_chat_http.rs`'s, on a reduced copy of
//! this tokenizer; only the model's own file shows the whole vocabulary reads
//! as bytes. CPU-only. Machine-local: skips when the trellis file is not in
//! `IGNIS_QWEN4_DIR`, the convention of `schema_description_real_template.rs`.
//!
//! A held tool's call (GitHub #1008) the same way: written in the model's own
//! form, between its two tokens, it passes the tool calls' grammar token by
//! token, the permitted set the reference's on every state of it, and the
//! tag's text written as text opens no call.

use ignis_artifact::flash_next::FlashNextGeometry;
use ignis_artifact::{FrontendSet, Reader};
use ignis_core::compute::ModelFamily;
use ignis_grammar::{DeclaredTool, GrammarLimits, Matcher, TokenSet, ToolCallMatcher, ToolHold};
use ignis_server::artifact_template::ArtifactTemplateProvider;
use ignis_server::template::TemplateProvider;

/// The trellis file's reader, or `None` (a skip) where it is not on disk.
fn artifact() -> Option<Reader> {
    let path = ignis_artifact::machine_path("IGNIS_QWEN4_DIR").join(ignis_artifact::packer::QWEN4_35B_A3B_ARTIFACT_FILE_NAME);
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
    let provider = ArtifactTemplateProvider::serving(frontend, ModelFamily::Qwen4_35bA3b, width, GrammarLimits::default());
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

#[test]
fn a_held_call_in_the_models_own_form_passes_its_grammar_between_its_two_tokens() {
    let Some(reader) = artifact() else { return };
    let width = FlashNextGeometry::of(&reader).expect("its geometry").vocab as usize;
    let frontend = FrontendSet::from_reader(&reader).expect("its frontend");
    let stop = frontend.eos_token_id().expect("the file names its end of turn");
    // The client's text as the template writes it: text whatever it spells.
    let as_text = |text: &str| frontend.tokenizer().encode_as_text(text).expect("ids").0;
    let provider = ArtifactTemplateProvider::serving(FrontendSet::from_reader(&reader).expect("its frontend"), ModelFamily::Qwen4_35bA3b, width, GrammarLimits::default());
    let grammars = provider.grammars().expect("the vocabulary reads as bytes");
    let token = |tag: &str| provider.encode_literal(tag).filter(|ids| ids.len() == 1).expect("one token")[0];
    let (open, close) = (token("<tool_call>"), token("</tool_call>"));
    let edit = r#"{"type":"object","properties":{"path":{"type":"string"},"line":{"type":"integer","minimum":1},"mode":{"type":"string","enum":["replace","append"]},"change":{"type":"object","properties":{"old":{"type":"string"},"new":{"type":"string"}},"required":["old","new"],"additionalProperties":false}},"required":["path","line","mode","change"],"additionalProperties":false}"#;
    let tools = [
        DeclaredTool { name: "edit_file".into(), hold: ToolHold::Strict(edit.into()) },
        DeclaredTool { name: "search".into(), hold: ToolHold::Free },
    ];
    let grammar = grammars.tool_calls(&tools).expect("compiles");
    assert!(!grammar.first_draw_may_miss(), "no ordinary token opens a call");
    // As the template renders a call, its values in the model's own order.
    let body = "\n<function=edit_file>\n<parameter=mode>\nreplace\n</parameter>\n<parameter=path>\nsrc/main.rs\n</parameter>\n<parameter=change>\n{\"old\": \"hello()\", \"new\": \"greet()\"}\n</parameter>\n<parameter=line>\n12\n</parameter>\n</function>\n";
    let (text, call) = (as_text("I will edit it.\n"), as_text(body));
    let ids: Vec<u32> = [&text[..], &[open], &call, &[close], &[stop]].concat();
    let mut matcher = ToolCallMatcher::new(grammar.clone());
    let (mut mask, mut reference) = (TokenSet::new(width), TokenSet::new(width));
    for (i, &id) in ids.iter().enumerate() {
        if i >= text.len() {
            matcher.mask(&mut mask);
            matcher.mask_reference(&mut reference);
            assert!(mask == reference, "the permitted set before token {i}");
            assert!(mask.contains(id), "token {i} is permitted");
        }
        assert!(matcher.accept(id), "token {i} ({id}) passes");
    }
    assert!(!matcher.in_call(), "the call closed at its token");
    // The tag written as text, in free text, opens no call.
    let mut matcher = ToolCallMatcher::new(grammar);
    for id in as_text("<tool_call>\n<function=edit_file>\n") {
        assert!(matcher.accept(id));
    }
    assert!(!matcher.in_call(), "the tag's text is no call: its token is");
}
