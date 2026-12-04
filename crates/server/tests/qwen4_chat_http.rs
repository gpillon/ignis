//! A conversation with Qwen4-35B-A3B is encoded as its own encoder writes it, and its answer is
//! read back (GitHub #802, #803): the recorded ids of `fixtures/qwen4_chat` against what the
//! server sends. CPU-only, over the model's published template and a reduced tokenizer.

use std::path::Path;
use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::Request;
use serde_json::{json, Value};
use tower::ServiceExt;

use ignis_artifact::fixture::{write_fixture_as, FixtureObject};
use ignis_artifact::{FrontendSet, Reader};
use ignis_core::{ConcreteScheduler, MockCompute, SchedulerConfig};
use ignis_server::artifact_template::ArtifactTemplateProvider;
use ignis_server::decoder::{Channel, OutputDecoder};
use ignis_server::engine::Engine;
use ignis_server::template::{ChatMessage, TemplateProvider};
use ignis_server::thinking::{thinking_close, ThinkingOptions};
use ignis_server::Server;

fn recorded() -> Value {
    serde_json::from_str(include_str!("fixtures/qwen4_chat/cases.json")).expect("the recorded cases")
}

/// The frontend of a container that names Qwen4-35B-A3B: its published files, the tokenizer reduced
/// to what the recorded cases use.
fn frontend() -> FrontendSet {
    frontend_with(include_str!("fixtures/qwen4_chat/tokenizer.json")).expect("the frontend")
}

fn frontend_with(tokenizer: &str) -> Result<FrontendSet, ignis_artifact::ArtifactError> {
    let published = Path::new(env!("CARGO_MANIFEST_DIR")).join("../artifact/tests/fixtures/qwen4_35b_a3b_work/frontend");
    let mut objects = Vec::new();
    let mut payload = Vec::new();
    for name in [
        "frontend/tokenizer.json",
        "frontend/tokenizer_config.json",
        "frontend/chat_template.jinja",
        "frontend/generation_config.json",
        "frontend/preprocessor_config.json",
        "frontend/video_preprocessor_config.json",
    ] {
        let bytes = match name {
            "frontend/tokenizer.json" => tokenizer.as_bytes().to_vec(),
            _ => std::fs::read(published.join(name.trim_start_matches("frontend/"))).expect(name),
        };
        objects.push(FixtureObject::Resource { name, encoding: "raw-bytes-v1", offset: payload.len() as u64, bytes: bytes.len() as u64 });
        payload.extend(bytes);
    }
    let artifact = write_fixture_as("qwen4-35b-a3b", &objects, &payload, "qwen4-chat").expect("the container");
    FrontendSet::from_reader(&Reader::open(&artifact.path).expect("open"))
}

fn server() -> Server {
    let scheduler = ConcreteScheduler::with_config(SchedulerConfig::default(), Arc::new(MockCompute::new()));
    Server::new(Engine::new(Box::new(scheduler)), Box::new(ArtifactTemplateProvider::new(frontend())))
}

/// The reasoning and the answer a client gets for `ids`, generated one at a time.
fn read_back(ids: &[u32], starts_in_reasoning: bool) -> (String, String) {
    let mut decoder = OutputDecoder::new(ArtifactTemplateProvider::new(frontend()).token_decoder(), starts_in_reasoning);
    let mut deltas: Vec<_> = ids.iter().flat_map(|&id| decoder.push(&[id])).collect();
    deltas.extend(decoder.finish());
    let text = |channel| deltas.iter().filter(|d| d.channel == channel).map(|d| d.text.as_str()).collect();
    (text(Channel::Reasoning), text(Channel::Content))
}

async fn tokenize(server: Server, body: Value) -> (u16, Value) {
    let request = Request::post("/v1/tokenize").header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
    let response = server.app().oneshot(request).await.unwrap();
    let status = response.status().as_u16();
    (status, serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).expect("a JSON body"))
}

/// A level the model lacks is the next one up that it has, and the highest above that; the template
/// arguments take the same levels as the API's own field.
#[tokio::test]
async fn every_effort_a_client_may_name_is_one_the_model_has() {
    let recorded = recorded();
    let case = |name: &str| recorded["chat"].as_array().unwrap().iter().find(|case| case["name"] == name).expect("a case");
    for (asked, encoded) in [
        ("off", "effort_off"),
        ("none", "effort_off"),
        ("minimal", "effort_low"),
        ("low", "effort_low"),
        ("medium", "effort_high"),
        ("high", "effort_high"),
        ("xhigh", "effort_xhigh"),
        ("max", "effort_xhigh"),
    ] {
        let case = case(encoded);
        for field in [json!({ "reasoning_effort": asked }), json!({ "chat_template_kwargs": { "reasoning_effort": asked } })] {
            let mut body = json!({ "messages": case["messages"], "return_token_ids": true });
            body.as_object_mut().unwrap().extend(field.as_object().unwrap().clone());
            let (status, sent) = tokenize(server(), body).await;
            assert_eq!((status, &sent["token_ids"]), (200, &case["ids"]), "{field}: {sent}");
        }
    }
}

/// The model takes a system message anywhere, so each stays a block of its own, where it stands and
/// as sent. The shared prefix ends after the first.
#[tokio::test]
async fn system_and_developer_messages_stay_where_they_are_as_sent() {
    let messages = json!([
        { "role": "system", "content": " Be brief.\n" },
        { "role": "system", "content": "Be kind." },
        { "role": "user", "content": "q" },
        { "role": "developer", "content": [{ "type": "text", "text": " Now " }, { "type": "text", "text": "French. " }] },
    ]);
    let (status, sent) = tokenize(server(), json!({ "messages": messages, "return_text": true })).await;
    let prompt = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n\
        <|im_start|>system\n Be brief.\n<|im_end|>\n\
        <|im_start|>system\nBe kind.<|im_end|>\n\
        <|im_start|>user\nq<|im_end|>\n\
        <|im_start|>system\n Now French. <|im_end|>\n\
        <|im_start|>assistant\n<think>";
    assert_eq!((status, sent["text"].as_str()), (200, Some(prompt)), "{sent}");
}

/// The ids that open the assistant's turn: `<|im_start|>assistant`, a line break and `<think>`.
const OPENER: [u32; 4] = [248045, 74455, 198, 248068];

#[tokio::test]
async fn a_conversation_is_sent_as_the_reference_encodes_it() {
    let cases = recorded()["chat"].as_array().unwrap().clone();
    assert_eq!(cases.len(), 21);
    let mut wrong = Vec::new();
    for case in &cases {
        let mut body = json!({ "messages": case["messages"], "return_token_ids": true });
        for field in ["enable_thinking", "reasoning_effort", "preserve_thinking"] {
            if let Some(value) = case["options"].get(field) {
                body[field] = value.clone();
            }
        }
        let (status, sent) = tokenize(server(), body).await;
        let expected = match case.get("ids") {
            None => (400, Value::Null),
            // The server always opens the assistant's turn.
            Some(ids) if case["options"]["add_generation_prompt"] == false => {
                (200, ids.as_array().unwrap().iter().cloned().chain(OPENER.map(Value::from)).collect())
            }
            Some(ids) => (200, ids.clone()),
        };
        if (status, &sent["token_ids"]) != (expected.0, &expected.1) {
            let sent = sent.get("token_ids").unwrap_or(&sent);
            wrong.push(format!("{}: {status}\n  sent     {sent}\n  recorded {}", case["name"], expected.1));
        }
    }
    assert!(wrong.is_empty(), "{} cases differ\n{}", wrong.len(), wrong.join("\n"));
}

/// What the format cannot say yet, or a container cannot back, is refused by name.
#[tokio::test]
async fn a_tool_or_a_tokenizer_without_the_control_tokens_is_refused() {
    let tools = json!([{ "type": "function", "function": { "name": "read_file", "parameters": { "type": "object", "properties": {} } } }]);
    let (status, refused) = tokenize(server(), json!({ "messages": [{ "role": "user", "content": "q" }], "tools": tools })).await;
    assert_eq!(status, 400, "{refused}");
    assert!(refused.to_string().contains("does not take tools yet"), "{refused}");

    let unnamed = include_str!("fixtures/qwen4_chat/tokenizer.json").replace("</think>", "</thought>");
    let error = frontend_with(&unnamed).expect_err("no `</think>` token").to_string();
    assert!(error.contains("`</think>`"), "{error}");
}

/// Where a later request may take over what this one left: each boundary, by the text before it.
#[test]
fn the_reuse_boundaries_stand_between_the_blocks() {
    let messages: Vec<ChatMessage> = serde_json::from_value(json!([
        { "role": "system", "content": "S" },
        { "role": "user", "content": "q" },
        { "role": "assistant", "content": "a", "reasoning_content": "r" },
        { "role": "user", "content": [{ "type": "text", "text": "One. " }, { "type": "text", "text": "Two." }] },
    ]))
    .unwrap();
    let provider = ArtifactTemplateProvider::new(frontend());
    let options = ThinkingOptions { preserve_thinking: true, ..ThinkingOptions::default() };
    let system = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nS<|im_end|>\n";
    let query = format!("{system}<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n<think>r</think>a<|im_end|>\n");
    let conversation = format!("{query}<|im_start|>user\nOne. Two.<|im_end|>\n");

    let sent = provider.apply_chat_template_with_part_ends(&messages, &options, &[]).expect("a prompt");
    let before = |tokens: Option<u32>| provider.render_tokens(&sent.tokens[..tokens.expect("a boundary") as usize]);
    assert_eq!(before(sent.system_block_tokens), system);
    assert_eq!(before(sent.user_turn_tokens), query);
    assert_eq!(before(sent.opener_tokens), format!("{conversation}<|im_start|>assistant\n"));
    assert_eq!(sent.part_ends.iter().map(|&end| before(end)).collect::<Vec<_>>(), [format!("{query}<|im_start|>user\nOne. ")]);

    // A schema's description follows the conversation, so the next turn shares what is before it.
    let described = provider.apply_chat_template_described(&messages, &options, &[], "One object.").expect("a prompt");
    assert_eq!(provider.render_tokens(&described.tokens[..described.opener_tokens.unwrap() as usize]), conversation);
}

/// The end of the reasoning is the `</think>` token, so one the model quotes as text ends nothing,
/// and the text on both sides is the model's, line breaks included.
#[test]
fn the_reasoning_is_read_back_from_the_answer() {
    const END_OF_TURN: u32 = 248046;
    let recorded = recorded();
    // The calls are GitHub #803's.
    const CALL: u32 = 248058;
    let cases: Vec<_> = recorded["parse"].as_array().unwrap().iter().filter(|c| !c["ids"].as_array().unwrap().contains(&CALL.into())).collect();
    assert_eq!(cases.len(), 5);
    for case in cases {
        let ids: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
        // The prompt opens the block, and the engine ends the stream at the end of the turn.
        let thinks = ids[0] == OPENER[3];
        let generated: Vec<u32> = ids[usize::from(thinks)..].iter().copied().take_while(|&id| id != END_OF_TURN).collect();
        let expected = match case.get("parsed") {
            Some(parsed) => (parsed["reasoning_content"].as_str().unwrap_or_default(), parsed["content"].as_str().unwrap_or_default()),
            // A block cut off before its end: the reference refuses it, a client gets what there is.
            None => ("cut off", ""),
        };
        let read = read_back(&generated, thinks);
        assert_eq!((read.0.as_str(), read.1.as_str()), expected, "{}", case["name"]);
    }
}

/// A spent thinking budget closes the reasoning as the model does: `</think>` right after the last
/// word, and the answer right after it.
#[test]
fn a_spent_thinking_budget_closes_the_reasoning_in_the_models_format() {
    let provider = ArtifactTemplateProvider::new(frontend());
    let encode = |text: &str| provider.encode_literal(text).ok_or_else(|| "no tokenizer".to_owned());
    let close = thinking_close(provider.thinking_close_text(), encode).expect("a close");
    let (reasoning, answer) = (encode("Let me see.").unwrap(), encode("Hi.").unwrap());

    let forced = read_back(&[&reasoning[..], close.tokens(), &answer].concat(), true);
    let handed_off = "Let me see.\n\nMy thinking time is over. I must now write the complete final answer \
        from what I already have, without calling any more tools.";
    assert_eq!(forced, (handed_off.to_owned(), "Hi.".to_owned()));

    // A model that closes the block as its budget runs out still gets the close's first token: a line break.
    let natural = read_back(&[&reasoning[..], &[close.think_end()], &close.tokens()[..1], &answer].concat(), true);
    assert_eq!(natural, ("Let me see.".to_owned(), "\n\nHi.".to_owned()));
}
