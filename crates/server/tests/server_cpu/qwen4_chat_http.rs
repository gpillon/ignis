//! A conversation with Qwen4-35B-A3B is encoded as its own encoder writes it, and its answer is
//! read back (GitHub #802, #803): the recorded ids of `fixtures/qwen4_chat` against what the
//! server sends. CPU-only, over the model's published template and a reduced tokenizer.

use std::path::Path;
use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::Request;
use serde_json::value::RawValue;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tower::ServiceExt;

use ignis_artifact::fixture::{write_fixture_as, FixtureObject};
use ignis_artifact::{FrontendSet, Reader};
use ignis_core::compute::ModelFamily;
use ignis_core::{ConcreteScheduler, MockCompute, SchedulerConfig};
use ignis_server::api::ToolArguments;
use ignis_server::artifact_template::ArtifactTemplateProvider;
use ignis_server::decoder::{Channel, OutputDecoder};
use ignis_server::engine::Engine;
use ignis_server::media::{MediaAcquirer, MediaPolicy};
use ignis_server::template::{ChatMessage, TemplateProvider};
use ignis_server::thinking::{thinking_close, ThinkingOptions};
use ignis_server::Server;

use crate::support::media;

fn recorded() -> Value {
    serde_json::from_str(include_str!("../fixtures/qwen4_chat/cases.json")).expect("the recorded cases")
}

/// The frontend of a container that names Qwen4-35B-A3B: its published files, the tokenizer reduced
/// to what the recorded cases use.
fn frontend() -> FrontendSet {
    frontend_with(include_str!("../fixtures/qwen4_chat/tokenizer.json")).expect("the frontend")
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
    server_writing(&[]).0
}

/// A server of Qwen4-35B-A3B whose first answer is `ids`.
fn server_writing(ids: &[u32]) -> (Server, Arc<MockCompute>) {
    server_over(ArtifactTemplateProvider::new(frontend()), ids)
}

/// [`server_writing`] of a load with vision on (GitHub #827).
fn server_with_vision(ids: &[u32]) -> (Server, Arc<MockCompute>) {
    let frontend = frontend();
    let processor = frontend.vision_processor().expect("the model's image processor");
    let acquirer = MediaAcquirer::new(Arc::new(processor.clone()), processor.options().clone(), MediaPolicy::new(false, 0));
    let (server, model) = server_over(ArtifactTemplateProvider::new(frontend).with_vision(processor), ids);
    (server.with_media(Arc::new(acquirer)), model)
}

fn server_over(template: ArtifactTemplateProvider, ids: &[u32]) -> (Server, Arc<MockCompute>) {
    let model = Arc::new(MockCompute::new());
    model.script(0, ids);
    // What a load of the model reuses by: whole KV pages, the opener's with its checkpoint.
    let config = SchedulerConfig { kv_page_tokens: 64, opener_page_rides_capture: true, ..SchedulerConfig::default() };
    let scheduler = ConcreteScheduler::with_config(config, model.clone());
    (Server::new(Engine::new(Box::new(scheduler)), Box::new(template)).with_family(ModelFamily::Qwen4_35bA3b), model)
}

/// The reasoning and the answer a client gets for `ids`, generated one at a time.
fn read_back(ids: &[u32], starts_in_reasoning: bool) -> (String, String) {
    let mut decoder = OutputDecoder::new(ArtifactTemplateProvider::new(frontend()).token_decoder(), starts_in_reasoning);
    let mut deltas: Vec<_> = ids.iter().flat_map(|&id| decoder.push(&[id])).collect();
    deltas.extend(decoder.finish());
    let text = |channel| deltas.iter().filter(|d| d.channel == channel).map(|d| d.text.as_str()).collect();
    (text(Channel::Reasoning), text(Channel::Content))
}

async fn tokenize(server: Server, body: impl ToString) -> (u16, Value) {
    let (status, text) = post(&server, "/v1/tokenize", body).await;
    (status, serde_json::from_str(&text).expect("a JSON body"))
}

async fn post(server: &Server, path: &str, body: impl ToString) -> (u16, String) {
    let request = Request::post(path).header("content-type", "application/json").body(Body::from(body.to_string())).unwrap();
    let response = server.app().oneshot(request).await.unwrap();
    let status = response.status().as_u16();
    (status, String::from_utf8(to_bytes(response.into_body(), usize::MAX).await.unwrap().to_vec()).unwrap())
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

/// A client can offer the efforts the model has: its own, and ignis's `max`, `xhigh` with no budget.
#[tokio::test]
async fn the_models_entry_names_its_own_efforts() {
    let request = Request::get("/v1/models").body(Body::empty()).unwrap();
    let response = server().app().oneshot(request).await.unwrap();
    let list: Value = serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap()).unwrap();
    assert_eq!(list["data"][0]["reasoning_efforts"], json!(["none", "low", "high", "xhigh", "max"]), "{list}");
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

/// A recorded case with tools, as written: the order of its keys is part of the prompt.
#[derive(serde::Deserialize)]
struct ToolsCase<'a> {
    name: String,
    #[serde(borrow)]
    messages: &'a RawValue,
    #[serde(borrow)]
    tools: &'a RawValue,
    options: Value,
    ids: Value,
}

fn tools_cases() -> Vec<ToolsCase<'static>> {
    #[derive(serde::Deserialize)]
    struct Recorded<'a> {
        #[serde(borrow)]
        tools: Vec<ToolsCase<'a>>,
    }
    serde_json::from_str::<Recorded>(include_str!("../fixtures/qwen4_chat/cases.json")).expect("the recorded cases").tools
}

#[tokio::test]
async fn a_conversation_with_tools_is_sent_as_the_reference_encodes_it() {
    let cases = tools_cases();
    assert_eq!(cases.len(), 11);
    let mut wrong = Vec::new();
    for case in &cases {
        let mut body = format!(r#"{{"messages":{},"tools":{},"return_token_ids":true"#, arguments_as_text(case.messages.get()), case.tools);
        if let Some(effort) = case.options.get("reasoning_effort") {
            body += &format!(r#","reasoning_effort":{effort}"#);
        }
        let (status, sent) = tokenize(server(), body + "}").await;
        if (status, &sent["token_ids"]) != (200, &case.ids) {
            wrong.push(format!("{}: {status} {sent}
  recorded {}", case.name, case.ids));
        }
    }
    assert!(wrong.is_empty(), "{} cases differ
{}", wrong.len(), wrong.join("
"));
}

/// A definition's numbers are spelled as Python's `json.dumps` spells them, which the reference
/// uses, and nothing is added to what the client sent.
#[tokio::test]
async fn a_definition_is_spelled_as_the_reference_spells_it() {
    let tool = r#"{"type":"function","function":{"name":"f","x":[1.0,1e-5,100,"è"]}}"#;
    let body = format!(r#"{{"messages":[{{"role":"user","content":"q"}}],"tools":[{tool}],"return_text":true}}"#);
    let (status, sent) = tokenize(server(), body).await;
    assert_eq!(status, 200, "{sent}");
    let line = r#"{"type": "function", "function": {"name": "f", "x": [1.0, 1e-05, 100, "è"]}}"#;
    assert!(sent["text"].as_str().unwrap().contains(&format!("<tools>\n{line}\n</tools>")), "{sent}");
}

/// Both surfaces send the model the prompt `/v1/tokenize` counts, the Responses API's flat tools
/// and items included.
#[tokio::test]
async fn both_surfaces_send_the_tools_as_the_reference_encodes_them() {
    let cases = tools_cases();
    let case = cases.iter().find(|case| case.name == "three_calls_results_out_of_order").expect("a case");
    let chat = format!(r#"{{"messages":{},"tools":{}}}"#, case.messages, case.tools);
    // The same turn, as the Responses API spells it: a tool is its function's fields beside the type.
    #[derive(serde::Deserialize)]
    struct Tool<'a> {
        #[serde(borrow)]
        function: &'a RawValue,
    }
    let tools: Vec<Tool> = serde_json::from_str(case.tools.get()).unwrap();
    let tools: Vec<_> = tools.iter().map(|tool| format!(r#"{{"type":"function",{}"#, &tool.function.get()[1..])).collect();
    let messages: Value = serde_json::from_str(case.messages.get()).unwrap();
    let mut input = vec![messages[0].clone(), json!({ "type": "reasoning", "summary": [], "content": [{ "type": "reasoning_text", "text": "r" }] })];
    input.push(json!({ "role": "assistant", "content": messages[1]["content"] }));
    for call in messages[1]["tool_calls"].as_array().unwrap() {
        let function = &call["function"];
        input.push(json!({ "type": "function_call", "call_id": call["id"], "name": function["name"], "arguments": function["arguments"] }));
    }
    for result in &messages.as_array().unwrap()[2..] {
        input.push(json!({ "type": "function_call_output", "call_id": result["tool_call_id"], "output": result["content"] }));
    }
    let responses = format!(r#"{{"input":{},"tools":[{}]}}"#, json!(input), tools.join(","));
    for (path, body) in [("/v1/chat/completions", chat), ("/v1/responses", responses)] {
        let (server, model) = server_writing(&[]);
        let (status, answer) = post(&server, path, &body).await;
        assert_eq!(status, 200, "{path}: {answer}");
        let sent: Vec<u32> = model.prefill_calls().into_iter().flatten().flat_map(|job| job.tokens).collect();
        assert_eq!(json!(sent), case.ids, "{path} {body}");
    }
}

/// `messages` with each call's `arguments` the JSON text the API carries: one case has an object.
fn arguments_as_text(messages: &str) -> String {
    const ARGUMENTS: &str = "\"arguments\":";
    let mut out = String::new();
    let mut rest = messages;
    while let Some(at) = rest.find(ARGUMENTS) {
        let (before, value) = rest.split_at(at + ARGUMENTS.len());
        let mut values = serde_json::Deserializer::from_str(value).into_iter::<&RawValue>();
        let sent = values.next().expect("a value").expect("JSON").get();
        out += before;
        out += &if sent.starts_with('{') { json!(sent).to_string() } else { sent.to_owned() };
        rest = &value[values.byte_offset()..];
    }
    out + rest
}

/// A recorded conversation with pictures (GitHub #827), as written.
#[derive(serde::Deserialize)]
struct ImageCase<'a> {
    name: String,
    #[serde(borrow)]
    messages: &'a RawValue,
    #[serde(borrow, default)]
    tools: Option<&'a RawValue>,
    options: Value,
}

/// A picture of `fixtures/vision_canary`, the ones the reference read.
fn picture(name: &str) -> Vec<u8> {
    std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/vision_canary").join(name)).expect(name)
}

/// The prompt of a conversation with pictures is the reference's: the token ids, each picture's
/// placeholders among them, the three-axis positions and the rope delta, and the patches of the
/// pictures in the order the reference reads them -- which, for tool results sent out of order, is
/// the calls'.
#[tokio::test]
async fn a_conversation_with_images_is_sent_as_the_reference_encodes_it() {
    #[derive(serde::Deserialize)]
    struct Recorded<'a> {
        #[serde(borrow)]
        images: Vec<ImageCase<'a>>,
    }
    let cases = serde_json::from_str::<Recorded>(include_str!("../fixtures/qwen4_chat/cases.json")).expect("the recorded cases").images;
    let read: Value = serde_json::from_str(include_str!("../fixtures/qwen4_chat/images.json")).expect("the recorded pictures");
    assert_eq!((cases.len(), read["cases"].as_array().unwrap().len()), (9, 9));
    for (case, expected) in cases.iter().zip(read["cases"].as_array().unwrap()) {
        assert_eq!(expected["name"], case.name, "the two files record the same cases");
        let mut messages = arguments_as_text(case.messages.get());
        for name in ["number.png", "colour.png", "circles.png", "text.png"] {
            messages = messages.replace(&format!("\"{name}\""), &format!("\"{}\"", media::data_uri(&picture(name))));
        }
        let mut body = format!(r#"{{"messages":{messages},"max_tokens":1"#);
        if let Some(tools) = case.tools {
            body += &format!(r#","tools":{tools}"#);
        }
        if let Some(effort) = case.options.get("reasoning_effort") {
            body += &format!(r#","reasoning_effort":{effort}"#);
        }
        let (server, model) = server_with_vision(&[]);
        let (status, answer) = post(&server, "/v1/chat/completions", body + "}").await;
        assert_eq!(status, 200, "{}: {answer}", case.name);
        let jobs: Vec<_> = model.prefill_calls().into_iter().flatten().collect();
        let sent: Vec<u32> = jobs.iter().flat_map(|job| job.tokens.clone()).collect();
        assert_eq!(json!(sent), expected["ids"], "{}: the token ids", case.name);
        let prompt = jobs[0].multimodal.as_ref().expect("a multimodal prompt");
        let axes: Vec<&[i32]> = prompt.positions.chunks(sent.len()).collect();
        assert_eq!(json!(axes), expected["positions"], "{}: the positions", case.name);
        assert_eq!(json!(prompt.rope_delta), expected["rope_delta"], "{}: the rope delta", case.name);
        let pictures: Vec<_> = expected["images"].as_array().unwrap().iter().map(|name| name.as_str().unwrap()).collect();
        assert_eq!(prompt.media.len(), pictures.len(), "{}", case.name);
        for (item, name) in prompt.media.iter().zip(pictures) {
            let digest: [u8; 32] = Sha256::digest(picture(name)).into();
            assert_eq!(item.content_digest, digest, "{}: {name} stands where the reference has it", case.name);
            assert_eq!(json!([item.grid.t, item.grid.h, item.grid.w]), read["images"][name]["grid"], "{name}");
            let patches: Vec<u8> = item.patches.iter().flat_map(|word| word.to_le_bytes()).collect();
            let digest: String = Sha256::digest(&patches).iter().map(|byte| format!("{byte:02x}")).collect();
            assert_eq!(digest, read["images"][name]["patches_sha256"], "{name}: the patches");
        }
    }
}

/// What a container cannot back is refused by name.
#[test]
fn a_tokenizer_without_the_control_tokens_is_refused() {
    for tag in ["</think>", "<tool_call>", "</tool_call>"] {
        let unnamed = include_str!("../fixtures/qwen4_chat/tokenizer.json").replace(tag, "<other>");
        let error = frontend_with(&unnamed).expect_err(tag).to_string();
        assert!(error.contains(&format!("`{tag}`")), "{error}");
    }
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

/// What `request` made the model read: the position it starts at and the tokens from there.
fn read_by(model: &MockCompute, request: u64) -> (u32, Vec<u32>) {
    let jobs: Vec<_> = model.prefill_calls().into_iter().flatten().filter(|job| job.request == request).collect();
    (jobs[0].start_position, jobs.into_iter().flat_map(|job| job.tokens).collect())
}

/// The whole prompt of `body`, as a server that has seen nothing sends it.
async fn whole_prompt(body: &Value) -> Vec<u32> {
    let mut body = body.clone();
    body["return_token_ids"] = json!(true);
    let (status, sent) = tokenize(server(), &body).await;
    assert_eq!(status, 200, "{sent}");
    serde_json::from_value(sent["token_ids"].clone()).unwrap()
}

/// The second turn, with the reasoning of the first kept as the client got it, reads what follows
/// the first turn's prompt and nothing before it.
#[tokio::test]
async fn a_second_turn_reads_only_what_follows_the_first_turns_prompt() {
    // Longer than a page: a checkpoint hands over at least one.
    let question = json!({ "role": "user", "content": "Ciao, come va?".repeat(20) });
    let (written, _) = generated("reasoning_then_answer");
    let (server, model) = server_writing(&written);
    let (status, text) = post(&server, "/v1/chat/completions", json!({ "messages": [question] })).await;
    assert_eq!(status, 200, "{text}");
    let said = serde_json::from_str::<Value>(&text).unwrap()["choices"][0]["message"].clone();
    assert_eq!((&said["reasoning_content"], &said["content"]), (&json!("Let me see."), &json!("The answer is 4.")));
    let (_, first) = read_by(&model, 0);

    let second = json!({ "messages": [question, said, { "role": "user", "content": "go" }] });
    let (status, text) = post(&server, "/v1/chat/completions", &second).await;
    assert_eq!(status, 200, "{text}");
    let (from, new) = read_by(&model, 1);
    // `<think>` is the answer's: a turn with its reasoning off has none.
    assert_eq!((from as usize, first.last()), (first.len() - 1, Some(&OPENER[3])));
    assert_eq!([&first[..first.len() - 1], &new].concat(), whole_prompt(&second).await);
    assert!(new[1..].starts_with(&written), "the answer as the model wrote it");
    let usage = &serde_json::from_str::<Value>(&text).unwrap()["usage"];
    assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], from, "{usage}");
}

/// The Responses API sends a picture as chat completions does: the same prompt, the same picture
/// where the reference puts it (GitHub #827).
#[tokio::test]
async fn the_responses_api_sends_an_image_as_chat_completions_does() {
    let image = media::data_uri(&picture("circles.png"));
    let chat = json!({ "messages": [{ "role": "user", "content": [
        { "type": "text", "text": "How many?" }, { "type": "image_url", "image_url": { "url": image } }] }] });
    let responses = json!({ "input": [{ "role": "user", "content": [
        { "type": "input_text", "text": "How many?" }, { "type": "input_image", "image_url": image }] }] });
    let mut sent = Vec::new();
    for (path, body) in [("/v1/chat/completions", chat), ("/v1/responses", responses)] {
        let (server, model) = server_with_vision(&[]);
        let (status, answer) = post(&server, path, &body).await;
        assert_eq!(status, 200, "{path}: {answer}");
        let jobs: Vec<_> = model.prefill_calls().into_iter().flatten().collect();
        let tokens: Vec<u32> = jobs.iter().flat_map(|job| job.tokens.clone()).collect();
        sent.push((tokens, jobs[0].multimodal.clone().expect("a multimodal prompt")));
    }
    assert_eq!(sent[0], sent[1]);
    assert_eq!(sent[0].1.media.len(), 1);
}

/// A question about a picture of an earlier turn reads neither the picture nor what came before it
/// again, and the rest of the prompt is the one a server that has seen nothing reads (GitHub #827).
#[tokio::test]
async fn a_question_about_an_earlier_image_reads_only_what_follows_the_first_turns_prompt() {
    let image = json!({ "type": "image_url", "image_url": { "url": media::data_uri(&picture("number.png")) } });
    let question = json!({ "role": "user", "content": [image, { "type": "text", "text": "What number is this?" }] });
    let (written, _) = generated("reasoning_then_answer");
    let (server, model) = server_with_vision(&written);
    let (status, text) = post(&server, "/v1/chat/completions", json!({ "messages": [question] })).await;
    assert_eq!(status, 200, "{text}");
    let said = serde_json::from_str::<Value>(&text).unwrap()["choices"][0]["message"].clone();
    let (_, first) = read_by(&model, 0);

    let second = json!({ "messages": [question, said, { "role": "user", "content": "go" }] });
    let (status, text) = post(&server, "/v1/chat/completions", &second).await;
    assert_eq!(status, 200, "{text}");
    let (from, new) = read_by(&model, 1);
    assert_eq!((from as usize, first.last()), (first.len() - 1, Some(&OPENER[3])));
    let (fresh, whole) = server_with_vision(&[]);
    let (status, text) = post(&fresh, "/v1/chat/completions", &second).await;
    assert_eq!(status, 200, "{text}");
    assert_eq!([&first[..first.len() - 1], &new].concat(), read_by(&whole, 0).1);
}

/// Another conversation with the same tools and the same system message reads neither again.
#[tokio::test]
async fn a_new_conversation_shares_the_tools_and_the_clients_system_message() {
    let cases = tools_cases();
    let tools = cases.iter().find(|case| case.name == "tools_with_the_client_key_order").expect("a case").tools;
    let asking = |question: &str| {
        let messages = json!([{ "role": "system", "content": "Ciao, come va?".repeat(20) }, { "role": "user", "content": question }]);
        format!(r#"{{"messages":{messages},"tools":{tools}}}"#)
    };
    let (server, model) = server_writing(&[]);
    for question in ["go", "Hello"] {
        let (status, text) = post(&server, "/v1/chat/completions", asking(question)).await;
        assert_eq!(status, 200, "{text}");
    }
    let ((_, first), (from, rest)) = (read_by(&model, 0), read_by(&model, 1));
    // Effort and tools, the client's system message, the question: the second ends inside a page.
    let blocks: Vec<u32> = (0..).zip(&first).filter(|(_, id)| **id == OPENER[0]).map(|(at, _)| at).collect();
    assert_eq!((from, blocks.len()), (blocks[2] / 64 * 64, 4), "{blocks:?}");
    assert!(from > blocks[1] + 64, "{blocks:?}");
    assert_eq!(first[from as usize..blocks[2] as usize], rest[..(blocks[2] - from) as usize]);
}

/// The end of the reasoning is the `</think>` token, so one the model quotes as text ends nothing,
/// and the text on both sides is the model's, line breaks included.
#[test]
fn the_reasoning_is_read_back_from_the_answer() {
    const END_OF_TURN: u32 = 248046;
    let recorded = recorded();
    // An answer with calls has its own test.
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

/// What a client reads of an answer: its reasoning, its content and its calls, each a name and the
/// text of its arguments.
#[derive(Debug, Default, PartialEq)]
struct Answer {
    reasoning: String,
    content: String,
    calls: Vec<(String, String)>,
    finish: String,
}

/// The answer to a chat request with `tools`, on which the model writes `ids`, read whole and
/// streamed: both must be the same.
async fn answer(ids: &[u32], tools: &str, more: &str) -> Answer {
    let mut answers = Vec::new();
    for stream in [false, true] {
        let body = format!(r#"{{"messages":[{{"role":"user","content":"go"}}],"tools":{tools},"stream":{stream}{more}}}"#);
        let (status, text) = post(&server_writing(ids).0, "/v1/chat/completions", body).await;
        assert_eq!(status, 200, "{text}");
        let chunks: Vec<Value> = match stream {
            false => vec![serde_json::from_str(&text).unwrap()],
            true => text.lines().filter_map(|line| line.strip_prefix("data: ")).filter(|data| *data != "[DONE]").map(|data| serde_json::from_str(data).unwrap()).collect(),
        };
        let mut answer = Answer::default();
        for choice in chunks.iter().map(|chunk| &chunk["choices"][0]) {
            let said = &choice[if stream { "delta" } else { "message" }];
            answer.reasoning += said["reasoning_content"].as_str().unwrap_or_default();
            answer.content += said["content"].as_str().unwrap_or_default();
            for call in said["tool_calls"].as_array().into_iter().flatten() {
                let text = |field: &str| call["function"][field].as_str().unwrap().to_owned();
                answer.calls.push((text("name"), text("arguments")));
            }
            answer.finish += choice["finish_reason"].as_str().unwrap_or_default();
        }
        answers.push(answer);
    }
    assert_eq!(answers[0], answers[1], "whole, then streamed");
    answers.remove(0)
}

/// A recorded answer as the engine gives it: after the `<think>` of the prompt, up to the turn's end.
fn generated(name: &str) -> (Vec<u32>, Value) {
    const END_OF_TURN: u32 = 248046;
    let recorded = recorded();
    let case = recorded["parse"].as_array().unwrap().iter().find(|case| case["name"] == name).expect("a case");
    let ids: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
    (ids[1..].iter().copied().take_while(|&id| id != END_OF_TURN).collect(), case["parsed"].clone())
}

#[tokio::test]
async fn the_calls_of_an_answer_are_the_ones_the_reference_reads() {
    for name in ["one_call", "two_calls", "argument_text_that_looks_like_a_number", "quoted_end_of_thinking_inside_reasoning",
        "text_after_a_call", "text_between_calls", "a_value_that_quotes_a_closing_tag"] {
        let (ids, parsed) = generated(name);
        // With no tool declared a value is read as the reference reads it: JSON, or else text.
        let answer = answer(&ids, "[]", "").await;
        assert_eq!(answer.reasoning, parsed["reasoning_content"], "{name}");
        assert_eq!(answer.content, parsed["content"].as_str().unwrap_or_default(), "{name}");
        let calls = answer.calls.iter().map(|(name, arguments)| json!({ "name": name, "arguments": serde_json::from_str::<Value>(arguments).unwrap() }));
        assert_eq!(Value::from_iter(calls), parsed["tool_calls"], "{name}");
    }
}

/// `text` as the model writes it after `</think>`, with each `[call]` and `[/call]` a tag's own
/// token: any other tag is text.
fn written(text: &str) -> Vec<u32> {
    const THINK_END: u32 = 248069;
    let frontend = frontend();
    let mut ids = vec![THINK_END];
    for part in text.split_inclusive("call]") {
        let (quoted, tag) = match (part.strip_suffix("[call]"), part.strip_suffix("[/call]")) {
            (Some(quoted), _) => (quoted, Some(248058)),
            (_, Some(quoted)) => (quoted, Some(248059)),
            _ => (part, None),
        };
        ids.extend(frontend.tokenizer().encode_as_text(quoted).expect("ids").0);
        ids.extend(tag);
    }
    ids
}

/// A value has the type its tool's schema declares, not the one it looks like, by the rules of the
/// model's own `qwen4_detector.py`: a value that is none of its type is the text.
#[tokio::test]
async fn an_argument_has_the_type_its_schema_declares() {
    let tools = tools_cases()[0].tools;
    let (one_call, _) = generated("one_call");
    let read = answer(&one_call, tools.get(), "").await.calls;
    assert_eq!(read, [("read_file".to_owned(), r#"{"path":"a.rs","limit":20}"#.to_owned())]);
    let (number, _) = generated("argument_text_that_looks_like_a_number");
    assert_eq!(answer(&number, tools.get(), "").await.calls[0].1, r#"{"command":"75001"}"#);

    for (schema, value, argument) in [
        (r#"{"type":"string"}"#, r#"{"a":1}"#, r#""{\"a\":1}""#),
        (r#"{"type":"string"}"#, "null", r#""null""#),
        (r#"{"type":"integer"}"#, "20.0", "20"),
        (r#"{"type":"integer"}"#, "2.5", r#""2.5""#),
        (r#"{"type":"integer"}"#, "true", r#""true""#),
        (r#"{"type":"number"}"#, "2.50", "2.50"),
        (r#"{"type":"boolean"}"#, "true", "true"),
        (r#"{"type":"boolean"}"#, "True", r#""True""#),
        (r#"{"type":"object"}"#, r#"{"b":1,"a":[null]}"#, r#"{"b":1,"a":[null]}"#),
        (r#"{"type":"object"}"#, "[1]", r#""[1]""#),
        (r#"{"type":"array"}"#, "[1]", "[1]"),
        (r#"{"type":["null","integer"]}"#, "7", "7"),
        (r#"{"type":["string","null"]}"#, "null", r#""null""#),
        (r#"{"anyOf":[{"type":"null"},{"type":"integer"}]}"#, "x", r#""x""#),
        (r#"{"enum":[1,2.5]}"#, "2.5", "2.5"),
        (r#"{"enum":["7","8"]}"#, "7", r#""7""#),
        (r#"{"items":{}}"#, "7", r#""7""#),
        // No type: any JSON is taken as it is.
        ("{}", "7", "7"),
        ("{}", "seven", r#""seven""#),
    ] {
        let tools = format!(r#"[{{"type":"function","function":{{"name":"f","parameters":{{"type":"object","properties":{{"x":{schema}}}}}}}}}]"#);
        let ids = written(&format!("[call]\n<function=f>\n<parameter=x>\n{value}\n</parameter>\n</function>\n[/call]"));
        assert_eq!(answer(&ids, &tools, "").await.calls, [("f".to_owned(), format!(r#"{{"x":{argument}}}"#))], "{schema} {value}");
    }
}

/// A call ends at its token: a value may quote every tag of the format but a `</parameter>` on a
/// line of its own. Only the text before the first call is the answer's.
#[tokio::test]
async fn a_value_may_quote_the_formats_own_tags() {
    let quoted = "<tool_call>\n<function=g>\n</function>\n</tool_call> a </parameter> <parameter=y>";
    let call = format!("\n<function=f>\n<parameter=z>\n{quoted}\n</parameter>\n<parameter=a>\n\n  1\n\n</parameter>\n</function>\n");
    let ids = written(&format!("A <tool_call>.\n[call]{call}[/call]\n\n[call]\nnot a call\n[/call] after"));
    let answer = answer(&ids, "[]", "").await;
    assert_eq!(answer.content, "A <tool_call>.\n");
    assert_eq!(answer.calls, [("f".to_owned(), format!(r#"{{"z":{},"a":1}}"#, json!(quoted)))]);
    assert_eq!(answer.finish, "tool_calls");
}

/// A call the generation cap cuts reaches the client as far as it was written; one the model itself
/// leaves open does not.
#[tokio::test]
async fn an_open_call_is_delivered_only_where_the_cap_cut_it() {
    let ids = written("[call]\n<function=f>\n<parameter=a>\n1\n</parameter>\n<parameter=b>\nline\n</para");
    let left_open = answer(&ids, "[]", "").await;
    assert_eq!((left_open.calls.len(), left_open.content.as_str()), (0, ""));
    let cut = answer(&ids, "[]", &format!(r#","max_tokens":{}"#, ids.len())).await;
    assert_eq!(cut.calls, [("f".to_owned(), r#"{"a":1,"b":"line"#.to_owned())]);
    assert_eq!(cut.finish, "length");
}

/// The Responses API reads the same calls, and a turn held to one call ends at the first.
#[tokio::test]
async fn the_responses_api_reads_the_same_calls() {
    let (ids, _) = generated("two_calls");
    let (read_file, bash) = (("read_file", r#"{"path":"a.rs"}"#), ("bash", r#"{"command":"ls <think>"}"#));
    for (parallel, calls) in [(true, vec![read_file, bash]), (false, vec![read_file])] {
        let body = json!({ "input": "go", "parallel_tool_calls": parallel });
        let (status, text) = post(&server_writing(&ids).0, "/v1/responses", &body).await;
        assert_eq!(status, 200, "{text}");
        let response: Value = serde_json::from_str(&text).unwrap();
        let items = response["output"].as_array().unwrap().iter().filter(|item| item["type"] == "function_call");
        let read: Vec<_> = items.map(|item| (item["name"].as_str().unwrap(), item["arguments"].as_str().unwrap())).collect();
        assert_eq!(read, calls, "parallel_tool_calls: {parallel}");
    }
}

/// GitHub #1008: a tool whose calls are held to its schema -- by its own `strict`, on chat completions
/// and the Responses API, or by the server's setting at `held` -- is served over the model's own
/// tokenizer, where 0.12.1 refused it naming the model. The call the model writes in its own form,
/// between its two tokens, is read as the grammar held it: the arguments in the schema's order, a
/// nullable one it left out delivered `null`, where a free call is read as written. Every other tool
/// is served too, the Responses API's without `strict` included.
#[tokio::test]
async fn a_tool_held_to_its_schema_is_served_in_the_models_own_form() {
    // As sent, its keys in this order, not the alphabet's.
    let schema = r#"{"type":"object","properties":{"path":{"type":"string"},"line":{"type":"integer"},"note":{"type":["string","null"]}},"required":["path","line","note"],"additionalProperties":false}"#;
    let ids = written("[call]\n<function=f>\n<parameter=line>\n12\n</parameter>\n<parameter=path>\na.rs\n</parameter>\n</function>\n[/call]");
    let chat = |strict: bool| {
        format!(r#"{{"messages":[{{"role":"user","content":"q"}}],"tools":[{{"type":"function","function":{{"name":"f","strict":{strict},"parameters":{schema}}}}}],"max_tokens":64}}"#)
    };
    let responses = format!(r#"{{"input":"q","tools":[{{"type":"function","name":"f","strict":true,"parameters":{schema}}}],"max_output_tokens":64}}"#);
    let held = r#"{"path":"a.rs","line":12,"note":null}"#;
    for (switch, path, body, arguments) in [
        (ToolArguments::AsSent, "/v1/chat/completions", chat(true), held),
        (ToolArguments::AsSent, "/v1/responses", responses, held),
        (ToolArguments::Held, "/v1/chat/completions", chat(false), held),
        (ToolArguments::AsSent, "/v1/chat/completions", chat(false), r#"{"line":12,"path":"a.rs"}"#),
    ] {
        let (server, model) = held_server_writing(&ids);
        let server = server.with_tool_arguments(switch).with_metrics();
        let (status, text) = post(&server, path, body).await;
        assert_eq!(status, 200, "{text}");
        let response: Value = serde_json::from_str(&text).unwrap();
        let calls: Vec<(&str, &str)> = match path {
            "/v1/responses" => response["output"].as_array().unwrap().iter().filter(|item| item["type"] == "function_call").map(|item| (item["name"].as_str().unwrap(), item["arguments"].as_str().unwrap())).collect(),
            _ => response["choices"][0]["message"]["tool_calls"].as_array().unwrap().iter().map(|call| (call["function"]["name"].as_str().unwrap(), call["function"]["arguments"].as_str().unwrap())).collect(),
        };
        assert_eq!(calls, [("f", arguments)], "{switch:?} {path}: {text}");
        let held = arguments == held;
        assert_eq!(model.decode_calls().iter().flatten().any(|job| job.checked), held, "{switch:?} {path}: the content's rounds checked");
        let metrics = server.metrics.as_ref().unwrap();
        crate::responses::metric_reaches(metrics, "ignis_request_duration_seconds_count 1").await;
        let counted = metrics.render().contains("\nignis_structured_requests_total{type=\"tool\"} 1\n");
        assert_eq!(counted, held, "{switch:?} {path}: counted as held");
    }
    let chat = |strict: bool| json!({ "messages": [{ "role": "user", "content": "q" }], "tools": [{ "type": "function", "function": { "name": "f", "strict": strict } }] });
    let free = json!({ "input": "q", "tools": [{ "type": "function", "name": "f" }] });
    for (server, path, body) in [(server(), "/v1/chat/completions", chat(false)), (server(), "/v1/responses", free)] {
        let (status, text) = post(&server, path, &body).await;
        assert_eq!(status, 200, "{text}");
    }
}

/// The model's logits row, its config's `vocab_size`: the columns a held answer's grammar reads.
const VOCAB: usize = 248_320;

/// [`server_writing`] of a load that serves structured output (GitHub #994): its grammars compiled
/// over the model's own tokenizer and logits row, the turn's end ending an answer, as a load's are.
fn held_server_writing(ids: &[u32]) -> (Server, Arc<MockCompute>) {
    let template =
        ArtifactTemplateProvider::serving(frontend(), ModelFamily::Qwen4_35bA3b, VOCAB, ignis_grammar::GrammarLimits::default());
    server_over(template, ids)
}

/// The text of a Responses API reply's messages.
fn output_text(response: &Value) -> String {
    let items = response["output"].as_array().unwrap().iter().filter(|item| item["type"] == "message");
    items.flat_map(|item| item["content"].as_array().unwrap()).filter_map(|part| part["text"].as_str()).collect()
}

/// GitHub #994: an answer held to a format is served on both surfaces -- `response_format` and
/// the Responses API's `text.format` -- over the model's own tokenizer, after its reasoning: the
/// remark the model writes after its object, past `</think>`, is repaired away, and the answer
/// parses and fits. (The misses a mock writes on purpose, a preamble among them, are the 27B's
/// suite's, `structured_output_http.rs`, over a vocabulary of one character a token: this mock
/// follows its script past a repair, which a word a token would leave out of step.)
#[tokio::test]
async fn an_answer_held_to_a_format_is_served_over_the_models_own_tokenizer() {
    let ids = written("{\"name\": \"Tom\"} Done.");
    let chat = json!({ "messages": [{ "role": "user", "content": "q" }], "response_format": { "type": "json_object" }, "max_tokens": 64 });
    let (status, text) = post(&held_server_writing(&ids).0, "/v1/chat/completions", &chat).await;
    assert_eq!(status, 200, "{text}");
    let message = &serde_json::from_str::<Value>(&text).unwrap()["choices"][0]["message"];
    let content = message["content"].as_str().expect("content");
    assert_eq!(serde_json::from_str::<Value>(content).unwrap_or_else(|e| panic!("{e}: {content:?}")), json!({ "name": "Tom" }));

    let schema = json!({ "type": "object", "properties": { "name": { "type": "string" } }, "required": ["name"], "additionalProperties": false });
    let format = json!({ "format": { "type": "json_schema", "name": "pet", "strict": true, "schema": schema } });
    let responses = json!({ "input": "q", "text": format, "max_output_tokens": 64 });
    let (status, text) = post(&held_server_writing(&ids).0, "/v1/responses", &responses).await;
    assert_eq!(status, 200, "{text}");
    let content = output_text(&serde_json::from_str::<Value>(&text).unwrap());
    assert_eq!(serde_json::from_str::<Value>(&content).unwrap_or_else(|e| panic!("{e}: {content:?}")), json!({ "name": "Tom" }));
}

/// Beside free tools a turn may open a call instead of the answer, in this model's form: the call's
/// own token releases the turn from the answer's grammar, and the call comes back as written.
#[tokio::test]
async fn beside_free_tools_a_held_answers_turn_may_call_in_the_models_own_form() {
    let (call, _) = generated("argument_text_that_looks_like_a_number");
    let tools = tools_cases()[0].tools;
    let body = format!(r#"{{"messages":[{{"role":"user","content":"go"}}],"tools":{},"response_format":{{"type":"json_object"}}}}"#, tools.get());
    let (status, text) = post(&held_server_writing(&call).0, "/v1/chat/completions", body).await;
    assert_eq!(status, 200, "{text}");
    let message = &serde_json::from_str::<Value>(&text).unwrap()["choices"][0]["message"];
    let calls: Vec<_> = message["tool_calls"].as_array().expect("a call").iter().map(|call| (call["function"]["name"].clone(), call["function"]["arguments"].clone())).collect();
    assert_eq!(calls, [(json!("bash"), json!(r#"{"command":"75001"}"#))], "{text}");
}

/// A forced call needs no grammar: the model is made to write its opening, whatever it would have.
#[tokio::test]
async fn a_forced_call_opens_with_the_calls_token() {
    let (mut call, _) = generated("argument_text_that_looks_like_a_number");
    call.drain(..2);
    // `<tool_call>`, a line break, `<`, `function`, `=b`, `ash`, `>` and a line break.
    const OPENING: usize = 8;
    call[..OPENING].fill(13);
    let tools = tools_cases()[0].tools;
    let read = answer(&call, tools.get(), r#","tool_choice":{"type":"function","function":{"name":"bash"}},"enable_thinking":false"#).await;
    assert_eq!(read.calls, [("bash".to_owned(), r#"{"command":"75001"}"#.to_owned())]);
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
