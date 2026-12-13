//! The card class (ADR 0064, spec 27b-16gb/04 §6, GitHub #336) over the
//! mock-backed router: on a 16 GB card a switch to a catalog entry above
//! the card's class — explicit, or a request's implicit one — is refused
//! `409 model_above_card_class` before anything is prepared, drained or torn
//! down, and the loaded model keeps serving; a request naming the 27B's
//! default id is served by the 16 GB entry that answers to it as an alias,
//! and only by an entry whose artifact is of the 27B's family;
//! `GET /v1/models` and `GET /v1/models/catalog` list such entries as
//! unavailable, with the reason. On a 32 GB card, or one of no known class,
//! nothing changes. The catalog is the built-in one, which holds the 16 GB
//! 27B (GitHub #338); every artifact is a file under `download.path`, and the
//! models are `support/switch.rs`'s mocks, loaded by id. An alias may also be
//! another entry's id of the same family (ADR 0064): the uncensored variant's
//! 16 GB build, also built in (GitHub #423), answers to
//! `qwen3.8-27b-abliterated` on a 16 GB card, and Swift 1.5's (GitHub #473)
//! to `swift-1.5-27b`. A 24 GB card (GitHub #480) is below every 32 GB entry
//! and above every 16 GB one, so there the 16 GB entries answer as on a 16 GB
//! card. A 12 GB card (spec #630, GitHub #638) is below every entry but the
//! 12 GB 27B, which answers to `qwen3.8-27b` there and loads by its own id on
//! every larger card, where the 27B's id stays the larger class's entry's,
//! and the uncensored variant's 12 GB build (spec #701, GitHub #706), which
//! answers to `qwen3.8-27b-abliterated` there the same way.
//!
//! The card is injected as the start reads it, by its total memory and its
//! compute capability, so the catalog fits an entry to the card's class and
//! its GPU generation together (spec #474, ADR 0079). On an RTX 3090 (24 GiB,
//! 8.6) and an RTX 4090 (24 GiB, 8.9) every Blackwell-only entry is refused
//! `409 model_above_gpu_generation`, while the 27B's 16 GB entries, which
//! state no generation, answer to their aliases; a 24 GB Blackwell card, an
//! RTX 5090 and no card at all refuse nothing by generation.

use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use http_body_util::BodyExt;
use ignis_core::compute::ModelFamily;
use ignis_server::config::profile::{CardClass, CardReading};
use ignis_server::download::catalog::Catalog;
use ignis_server::model_switch::{CatalogModels, Switcher};
use ignis_server::{ModelStatus, Server};
use serde_json::{json, Value};
use tower::ServiceExt;

use crate::switch_support;
use switch_support::MockLoader;

use crate::responses;

use crate::card as cards;
use cards::{card, rtx_3090, rtx_4090, rtx_5090};

const PATIENT: Duration = Duration::from_secs(30);

/// The 16 GB 27B's served id and artifact, and the id it answers to.
const SIXTEEN: &str = "qwen3.8-27b-16g";
const SIXTEEN_ARTIFACT: &str = "qwen3_8_27b_trellis_sc30-v2.ninfer";
const DEFAULT_27B: &str = "qwen3.8-27b";
const FLASH_NEXT: &str = "qwen3.8-flash-next";
const IMAGE: &str = "ignis-image-2.1-turbo";
/// The uncensored variant's served id, its 32 GB entry's, and the id of its
/// 16 GB build (ADR 0064, GitHub #423).
const ABLITERATED: &str = "qwen3.8-27b-abliterated";
const ABLITERATED_16G: &str = "qwen3.8-27b-abliterated-16g";
/// Swift 1.5's served id, its NVFP4 entry's, and the id of its 16 GB build
/// (GitHub #473): a fine-tune of the 27B's family, both entries stating it.
const SWIFT: &str = "swift-1.5-27b";
const SWIFT_16G: &str = "swift-1.5-27b-16g";
/// The 12 GB 27B's served id and artifact (spec #630, GitHub #638), which
/// answers to the 27B's default id on a 12 GB card.
const TWELVE: &str = "qwen3.8-27b-12g";
const TWELVE_ARTIFACT: &str = "qwen3_8_27b_trellis_ig28-v2.ninfer";
/// The uncensored variant's 12 GB build (spec #701, GitHub #706), which
/// answers to its served id on a 12 GB card.
const ABLITERATED_12G: &str = "qwen3.8-27b-abliterated-12g";
/// Qwen4-35B-A3B's trellis file's served id (GitHub #808): an entry of the
/// 12 GB class and no generation since GitHub #863, so every card loads it.
const QWEN4: &str = "qwen4-35b-a3b-trellis-3bpw";
/// Its NVFP4 file, the family name's default on a 32 GB Blackwell card (spec #842).
const QWEN4_NVFP4: &str = "qwen4-35b-a3b-nvfp4";
/// Its uncensored trellis file (GitHub #962), which the variant's name,
/// `qwen4-35b-a3b-abliterated`, no entry's id, answers with.
const QWEN4_UNCENSORED: &str = "qwen4-35b-a3b-abliterated-trellis-3bpw";
/// Its uncensored NVFP4 file (GitHub #963), which the variant's name answers
/// with on a Blackwell card of 32 GB or more.
const QWEN4_UNCENSORED_NVFP4: &str = "qwen4-35b-a3b-abliterated-nvfp4";
/// The catalog's CPU models: the three speech entries and the diarizer.
const CPU_MODELS: [&str; 4] = ["qwen3-asr-1.7b", "qwen3-asr-1.7b-q8", "qwen3-asr-0.6b", "nemotron-3-diarization"];

/// A condition image an edit decodes.
const PNG: &[u8] = include_bytes!("../../../artifact/tests/fixtures/vision/images/on_grid.png");

/// The built-in catalog, every entry's artifact a file under a fresh
/// `download.path`.
fn catalog_on_disk(tag: &str) -> CatalogModels {
    let dir = std::env::temp_dir().join(format!("ignis-card-class-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let catalog = Catalog::built_in().clone();
    for entry in catalog.entries() {
        std::fs::write(entry.artifact_path(&dir), b"mock").unwrap();
    }
    CatalogModels { catalog: Arc::new(catalog), dir }
}

/// A server on `start`, on `card`, whose requests may switch to any built-in
/// catalog entry on disk, the artifacts' headers of the three 16 GB entries
/// and the two 12 GB ones naming the 27B's family.
fn server_on(loader: &Arc<MockLoader>, start: &str, card: Option<CardReading>, tag: &str) -> Server {
    abliterated_server(loader, start, card, ModelFamily::Qwen38_27b, tag)
}

fn server_over(loader: &Arc<MockLoader>, start: &str, card: Option<CardReading>, catalog: CatalogModels) -> Server {
    Server::from_active(loader.model(start))
        .with_switcher(Switcher::new(Arc::clone(loader) as _, PATIENT).with_catalog(catalog, true).with_card(card))
}

/// [`server_on`], the header of the uncensored variant's 16 GB build's
/// artifact naming `header`.
fn abliterated_server(loader: &Arc<MockLoader>, start: &str, card: Option<CardReading>, header: ModelFamily, tag: &str) -> Server {
    loader.header(SIXTEEN, ModelFamily::Qwen38_27b);
    loader.header(ABLITERATED_16G, header);
    loader.header(SWIFT_16G, ModelFamily::Qwen38_27b);
    loader.header(TWELVE, ModelFamily::Qwen38_27b);
    loader.header(ABLITERATED_12G, ModelFamily::Qwen38_27b);
    server_over(loader, start, card, catalog_on_disk(tag))
}

/// Where the catalog entry `id`'s artifact is on `server`'s disk.
fn artifact_of(server: &Server, id: &str) -> std::path::PathBuf {
    let catalog = server.switcher.as_ref().unwrap().catalog().unwrap();
    catalog.catalog.entries().iter().find(|entry| entry.id == id).unwrap().artifact_path(&catalog.dir)
}

async fn send(app: &axum::Router, method: Method, uri: &str, body: Option<Value>) -> (StatusCode, Value) {
    let request = Request::builder().method(method).uri(uri).header(header::CONTENT_TYPE, "application/json");
    let request = request.body(body.map_or_else(Body::empty, |body| Body::from(body.to_string()))).unwrap();
    respond(app, request).await
}

async fn respond(app: &axum::Router, request: Request<Body>) -> (StatusCode, Value) {
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let body = serde_json::from_slice(&bytes).unwrap_or_else(|_| Value::String(String::from_utf8_lossy(&bytes).into_owned()));
    (status, body)
}

/// `POST /v1/images/edits` naming `model`, with a prompt and one condition
/// image.
async fn edit(app: &axum::Router, model: &str) -> (StatusCode, Value) {
    const BOUNDARY: &str = "ignis-card-class-boundary";
    let mut body = Vec::new();
    for (name, text) in [("model", model), ("prompt", "a fox")] {
        body.extend(format!("--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{text}\r\n").bytes());
    }
    body.extend(
        format!("--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"image[]\"; filename=\"image\"\r\nContent-Type: application/octet-stream\r\n\r\n")
            .bytes(),
    );
    body.extend_from_slice(PNG);
    body.extend(format!("\r\n--{BOUNDARY}--\r\n").bytes());
    let request = Request::builder()
        .method(Method::POST)
        .uri("/v1/images/edits")
        .header(header::CONTENT_TYPE, format!("multipart/form-data; boundary={BOUNDARY}"))
        .body(Body::from(body))
        .unwrap();
    respond(app, request).await
}

/// One `response.create` over the Responses WebSocket naming `model`, and
/// the events up to its end or its `error` — with the listener, which the
/// caller keeps while it reads the server: once dropped, its serve stops,
/// and the model it shares with the router with it.
async fn over_the_socket(server: &Server, model: &str) -> (responses::Live, Vec<Value>) {
    let live = responses::live(server.clone()).await;
    let mut socket = responses::socket(&live).await;
    let mut create = response_body(model);
    create["type"] = json!("response.create");
    responses::send(&mut socket, create).await;
    let events = responses::events_until(&mut socket, responses::terminal).await;
    (live, events)
}

fn chat(model: &str) -> Value {
    json!({ "model": model, "messages": [{ "role": "user", "content": "hello there" }], "max_tokens": 3 })
}

fn response_body(model: &str) -> Value {
    json!({ "model": model, "input": "hello there", "max_output_tokens": 3, "enable_thinking": false })
}

fn decision(model: &str) -> Value {
    json!({ "state": "s", "model": model, "questions": { "q": { "type": "noul", "instructions": "Urgent?" } } })
}

/// `GET /v1/models` until its `status` is `serving` (scheduling turns,
/// bounded).
async fn until_serving(app: &axum::Router) -> Value {
    for _ in 0..10_000 {
        let (status, body) = send(app, Method::GET, "/v1/models", None).await;
        if status == StatusCode::OK && body["status"] == "serving" {
            return body;
        }
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    panic!("`GET /v1/models` never reported serving");
}

/// A refusal naming the entry's class and the card's, a 16 GB one.
fn refused_by_class(status: StatusCode, body: &Value, model: &str) {
    refused_on(status, body, model, CardClass::Gb16);
}

/// A refusal naming the entry's class, 32 GB, and the card's, `card`.
fn refused_on(status: StatusCode, body: &Value, model: &str, card: CardClass) {
    assert_eq!(status, StatusCode::CONFLICT, "{model}: {body}");
    assert_eq!(body["error"]["code"], "model_above_card_class", "{body}");
    let message = body["error"]["message"].as_str().unwrap();
    assert!(message.contains(model) && message.contains("32 GB") && message.contains(&format!("the {card} class")), "{message}");
}

/// A refusal of `model` by name, naming the entry's class, `needs`, and the
/// card's, `card`.
fn refused_needing(status: StatusCode, body: &Value, model: &str, needs: CardClass, card: CardClass) {
    assert_eq!(status, StatusCode::CONFLICT, "{model}: {body}");
    assert_eq!(body["error"]["code"], "model_above_card_class", "{body}");
    let message = body["error"]["message"].as_str().unwrap();
    assert!(message.starts_with(&format!("{model} needs a {needs} card or larger")) && message.contains(&format!("the {card} class")), "{message}");
}

/// A 16 GB Blackwell card.
fn sixteen() -> Option<CardReading> {
    Some(card(16, "NVIDIA GeForce RTX 5080", 12, 0))
}

/// A 24 GB card of the Blackwell generation (GitHub #480): its class the RTX
/// 3090's and RTX 4090's, its generation every entry's.
fn twenty_four() -> Option<CardReading> {
    Some(card(24, "NVIDIA RTX (Blackwell)", 12, 0))
}

fn rtx_pro_6000() -> Option<CardReading> {
    Some(card(96, "NVIDIA RTX PRO 6000 Blackwell", 12, 0))
}

/// A 12 GB card of each generation the 12 GB entries load on (GitHub #638,
/// GitHub #706), the three the models reference names: an RTX 50, an RTX 30
/// and an RTX 40, 12 GiB each.
fn twelve_gb_cards() -> [(Option<CardReading>, &'static str); 3] {
    [
        (Some(card(12, "NVIDIA GeForce RTX 5070", 12, 0)), "rtx50"),
        (Some(card(12, "NVIDIA GeForce RTX 3060", 8, 6)), "rtx30"),
        (Some(card(12, "NVIDIA GeForce RTX 4070", 8, 9)), "rtx40"),
    ]
}

/// The server still serves `loaded`, nothing was prepared or loaded, and a
/// request naming no model is answered by it.
async fn still_serving(app: &axum::Router, server: &Server, loader: &MockLoader, loaded: &str) {
    assert!(loader.prepared_artifacts().is_empty(), "nothing was prepared: {:?}", loader.prepared_artifacts());
    assert!(loader.loads().is_empty(), "nothing was loaded: {:?}", loader.loads());
    assert_eq!(loader.resident(), 1, "the loaded model was never torn down");
    assert_eq!(*server.status(), ModelStatus::Serving);
    let (_, models) = send(app, Method::GET, "/v1/models", None).await;
    assert_eq!((models["status"].as_str(), models["data"][0]["id"].as_str()), (Some("serving"), Some(loaded)), "{models}");
    assert!(models.get("last_switch").is_none(), "no switch began, so none is recorded: {models}");
    let (status, completion) = send(app, Method::POST, "/v1/chat/completions", Some(json!({ "messages": [{ "role": "user", "content": "hi" }], "max_tokens": 3 }))).await;
    assert_eq!(status, StatusCode::OK, "{completion}");
    assert_eq!(completion["model"], loaded);
}

/// ADR 0064: `POST /v1/models/switch` by id to an entry above the card's
/// class is refused before anything stops — not even prepared, so the
/// status never leaves `serving` — and the loaded model serves on. A switch
/// naming its own artifact is the operator's word (ADR 0047), which only the
/// VRAM plan guards.
#[tokio::test]
async fn an_explicit_switch_to_an_entry_above_the_card_class_is_refused_before_anything_stops() {
    let loader = MockLoader::new();
    let server = server_on(&loader, SIXTEEN, sixteen(), "explicit");
    let app = server.app();
    for model in [FLASH_NEXT, IMAGE] {
        let (status, refused) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": model }))).await;
        refused_by_class(status, &refused, model);
    }
    still_serving(&app, &server, &loader, SIXTEEN).await;

    let (status, accepted) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": FLASH_NEXT, "artifact": "flash.ninfer" }))).await;
    assert_eq!(status, StatusCode::ACCEPTED, "{accepted}");
    assert_eq!(until_serving(&app).await["data"][0]["id"], FLASH_NEXT);
}

/// ADR 0064: a request naming an entry above the card's class is refused
/// before its implicit switch begins, on every route that switches — chat,
/// Responses over HTTP and over its WebSocket, image generations and edits,
/// decisions (`422`, its own refusal shape) — and on the counting route; the
/// loaded model serves on.
#[tokio::test]
async fn a_request_naming_an_entry_above_the_card_class_is_refused_before_anything_stops() {
    let loader = MockLoader::new();
    let server = server_on(&loader, SIXTEEN, sixteen(), "implicit");
    let app = server.app();
    for model in [FLASH_NEXT, &format!("{FLASH_NEXT}@agent")] {
        let (status, refused) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(model))).await;
        refused_by_class(status, &refused, FLASH_NEXT);
    }
    let (status, refused) = send(&app, Method::POST, "/v1/responses", Some(response_body(FLASH_NEXT))).await;
    refused_by_class(status, &refused, FLASH_NEXT);
    let (_live, events) = over_the_socket(&server, FLASH_NEXT).await;
    let refused = events.last().expect("an event");
    assert_eq!((refused["type"].as_str(), refused["status"].as_u64()), (Some("error"), Some(409)), "{events:?}");
    refused_by_class(StatusCode::CONFLICT, refused, FLASH_NEXT);
    let (status, refused) = send(&app, Method::POST, "/v1/tokenize", Some(json!({ "model": FLASH_NEXT, "messages": [{ "role": "user", "content": "count me" }] }))).await;
    refused_by_class(status, &refused, FLASH_NEXT);
    let (status, refused) = send(&app, Method::POST, "/v1/images/generations", Some(json!({ "model": IMAGE, "prompt": "a fox", "size": "1024x1024" }))).await;
    refused_by_class(status, &refused, IMAGE);
    let (status, refused) = edit(&app, IMAGE).await;
    refused_by_class(status, &refused, IMAGE);
    let (status, refused) = send(&app, Method::POST, "/v1/decide", Some(decision(FLASH_NEXT))).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{refused}");
    assert_eq!(refused["error"]["code"], "model_above_card_class", "{refused}");
    assert!(refused["error"]["message"].as_str().unwrap().contains("16 GB"), "{refused}");
    still_serving(&app, &server, &loader, SIXTEEN).await;
}

/// ADR 0064: on a 16 GB card with the 16 GB 27B loaded, a request naming
/// the 27B's default id is served by it — no switch, no refusal — on every
/// route, lane tag and all; the answer names the model that served it. On
/// the image routes the id the kind check reads is the loaded 16 GB 27B's,
/// a text model, never the default id.
#[tokio::test]
async fn on_a_16gb_card_the_default_id_is_served_by_the_entry_that_answers_to_it() {
    let loader = MockLoader::new();
    let server = server_on(&loader, SIXTEEN, sixteen(), "alias");
    let app = server.app();
    // The lane tag is kept, an empty one included.
    for model in [DEFAULT_27B, &format!("{DEFAULT_27B}@agent"), &format!("{DEFAULT_27B}@")] {
        let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(model))).await;
        assert_eq!(status, StatusCode::OK, "{model}: {completion}");
        assert_eq!(completion["model"], SIXTEEN);
    }
    let (status, answered) = send(&app, Method::POST, "/v1/responses", Some(response_body(DEFAULT_27B))).await;
    assert_eq!(status, StatusCode::OK, "{answered}");
    assert_eq!(answered["model"], SIXTEEN);
    let (_live, events) = over_the_socket(&server, DEFAULT_27B).await;
    let last = events.last().expect("a terminal event");
    assert!(matches!(last["type"].as_str(), Some("response.completed" | "response.incomplete")), "{events:?}");
    assert_eq!(last["response"]["model"], SIXTEEN, "{last}");
    let (status, counted) = send(&app, Method::POST, "/v1/tokenize", Some(json!({ "model": DEFAULT_27B, "messages": [{ "role": "user", "content": "count me" }] }))).await;
    assert_eq!(status, StatusCode::OK, "{counted}");
    let (status, decided) = send(&app, Method::POST, "/v1/decide", Some(decision(DEFAULT_27B))).await;
    // The mock template has no answer labels: refused past the model checks.
    assert_ne!(decided["error"]["code"], "model_not_found", "{status} {decided}");
    assert_ne!(decided["error"]["code"], "model_above_card_class", "{status} {decided}");
    let generation = send(&app, Method::POST, "/v1/images/generations", Some(json!({ "model": DEFAULT_27B, "prompt": "a fox", "size": "1024x1024" }))).await;
    for (status, refused) in [generation, edit(&app, DEFAULT_27B).await] {
        assert_eq!((status, refused["error"]["code"].as_str()), (StatusCode::CONFLICT, Some("model_kind_mismatch")), "{refused}");
        let message = refused["error"]["message"].as_str().unwrap();
        assert!(message.contains(&format!("the loaded model {SIXTEEN} is a text model")) && !message.contains(&format!("names {DEFAULT_27B},")), "{message}");
    }
    assert!(loader.loads().is_empty(), "served by the loaded model, no switch: {:?}", loader.loads());
    assert_eq!(server.active().model_id(), SIXTEEN);
}

/// ADR 0064: from another model, the default id switches to the entry
/// that answers to it on this card, never to its own 32 GB one — and the
/// model loaded stays served by its own id whatever its class.
#[tokio::test]
async fn on_a_16gb_card_the_default_id_switches_to_the_entry_that_answers_to_it() {
    let loader = MockLoader::new();
    let server = server_on(&loader, FLASH_NEXT, sixteen(), "alias-switch");
    let app = server.app();
    let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(FLASH_NEXT))).await;
    assert_eq!(status, StatusCode::OK, "the loaded model is served, whatever its class: {completion}");
    assert!(loader.loads().is_empty());

    let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(DEFAULT_27B))).await;
    assert_eq!(status, StatusCode::OK, "{completion}");
    assert_eq!(completion["model"], SIXTEEN);
    assert_eq!(loader.loads(), [SIXTEEN]);
    let dir = server.switcher.as_ref().unwrap().catalog().unwrap().dir.clone();
    assert_eq!(loader.prepared_artifacts(), [dir.join(SIXTEEN_ARTIFACT)], "the 16 GB entry's artifact, not the 32 GB one's");

    // And by id: the explicit switch resolves the alias the same way.
    let (status, _) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": FLASH_NEXT, "artifact": "flash.ninfer" }))).await;
    assert_eq!(status, StatusCode::ACCEPTED);
    until_serving(&app).await;
    let (status, accepted) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": DEFAULT_27B }))).await;
    assert_eq!(status, StatusCode::ACCEPTED, "{accepted}");
    assert_eq!(accepted["to"], SIXTEEN, "{accepted}");
    assert_eq!(until_serving(&app).await["data"][0]["id"], SIXTEEN);
}

/// ADR 0064: an alias only ever resolves within one model family, and the
/// family is the artifact's header's (ADR 0047), not the alias's. The entry
/// that answers to the 27B's default id, holding a Flash-Next artifact — on
/// disk, so its header is read before anything stops — does not answer to
/// it: a request or a switch naming the default id is refused naming both
/// families, nothing is prepared, and the lists say why. The same entry with
/// a 27B header answers to it.
#[tokio::test]
async fn an_alias_never_resolves_to_an_artifact_of_another_family() {
    for (header, tag) in [(ModelFamily::FlashNext, "family-other"), (ModelFamily::Qwen38_27b, "family-same")] {
        let loader = MockLoader::new();
        loader.header(SIXTEEN, header);
        let server = server_over(&loader, "mock-a", sixteen(), catalog_on_disk(tag));
        let app = server.app();
        if header == ModelFamily::Qwen38_27b {
            let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(DEFAULT_27B))).await;
            assert_eq!((status, completion["model"].as_str()), (StatusCode::OK, Some(SIXTEEN)), "{completion}");
            continue;
        }
        let (status, refused) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(DEFAULT_27B))).await;
        refused_by_class(status, &refused, DEFAULT_27B);
        let message = refused["error"]["message"].as_str().unwrap();
        for named in ["qwen3.8-27b-16g lists it as an alias", "Qwen3.8-Flash-Next", "Qwen3.8-27B", "one model family"] {
            assert!(message.contains(named), "{named}: {message}");
        }
        let (status, refused) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": DEFAULT_27B }))).await;
        refused_by_class(status, &refused, DEFAULT_27B);
        still_serving(&app, &server, &loader, "mock-a").await;
        let (_, models) = send(&app, Method::GET, "/v1/models", None).await;
        let default = models["data"].as_array().unwrap().iter().find(|entry| entry["id"] == DEFAULT_27B).cloned().unwrap();
        assert_eq!(default["available"], false, "{default}");
        assert!(default["reason"].as_str().unwrap().contains("one model family"), "{default}");
        // Named by its own id, the entry is the request's word: served.
        let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(SIXTEEN))).await;
        assert_eq!((status, completion["model"].as_str()), (StatusCode::OK, Some(SIXTEEN)), "{completion}");
    }
}

/// Spec 27b-16gb/04 §6: on a 32 GB card — or one of no known class — nothing
/// changes: the default id is its own entry's, and a request naming
/// Flash-Next switches to it.
#[tokio::test]
async fn on_a_32gb_card_or_an_unknown_one_nothing_changes() {
    for (card, tag) in [(Some(rtx_5090()), "32"), (None, "unknown")] {
        let loader = MockLoader::new();
        let server = server_on(&loader, DEFAULT_27B, card, tag);
        let app = server.app();
        let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(DEFAULT_27B))).await;
        assert_eq!((status, completion["model"].as_str()), (StatusCode::OK, Some(DEFAULT_27B)), "{completion}");
        assert!(loader.loads().is_empty());
        let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(FLASH_NEXT))).await;
        assert_eq!((status, completion["model"].as_str()), (StatusCode::OK, Some(FLASH_NEXT)), "{tag}: {completion}");
        assert_eq!(loader.loads(), [FLASH_NEXT], "{tag}");
        let (_, models) = send(&app, Method::GET, "/v1/models", None).await;
        let data = models["data"].as_array().unwrap();
        assert!(data.iter().all(|entry| entry["available"] == true && entry.get("reason").is_none()), "{tag}: {models}");
    }
}

/// ADR 0064: `GET /v1/models` lists an entry on disk the card cannot
/// load as unavailable, with the reason — the default id's own entry, and
/// the uncensored variant's (ADR 0064), saying which entry serves a request
/// naming it — and `GET /v1/models/catalog` says the same of every row, none
/// of them switchable.
/// Spec #842: a request naming the family's name, `qwen4-35b-a3b`, is
/// served by the loaded model when that model is one of the family's files,
/// the trellis one started by its id included, with no switch to the card's
/// default, on the chat, responses, socket and counting routes alike; the
/// answer names the loaded file. From another model it switches to the
/// card's default, the NVFP4 file.
#[tokio::test]
async fn a_family_name_is_served_by_the_loaded_model_when_it_is_one_of_the_familys_files() {
    let qwen4_loader = || {
        let loader = MockLoader::new();
        loader.header(QWEN4, ModelFamily::Qwen4_35bA3b);
        loader.header(QWEN4_NVFP4, ModelFamily::Qwen4_35bA3b);
        loader
    };
    for loaded in [QWEN4, QWEN4_NVFP4] {
        let loader = qwen4_loader();
        let server = server_on(&loader, loaded, Some(rtx_5090()), &format!("family-name-{loaded}"));
        let app = server.app();
        for model in ["qwen4-35b-a3b", "qwen4-35b-a3b@agent"] {
            let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(model))).await;
            assert_eq!(status, StatusCode::OK, "{loaded}, {model}: {completion}");
            assert_eq!(completion["model"], loaded, "{model}");
        }
        let (status, answered) = send(&app, Method::POST, "/v1/responses", Some(response_body("qwen4-35b-a3b"))).await;
        assert_eq!((status, answered["model"].as_str()), (StatusCode::OK, Some(loaded)), "{answered}");
        let (_live, events) = over_the_socket(&server, "qwen4-35b-a3b").await;
        let last = events.last().expect("a terminal event");
        assert_eq!(last["response"]["model"], loaded, "{last}");
        let counting = json!({ "model": "qwen4-35b-a3b", "messages": [{ "role": "user", "content": "count me" }] });
        let (status, counted) = send(&app, Method::POST, "/v1/tokenize", Some(counting)).await;
        assert_eq!(status, StatusCode::OK, "{counted}");
        assert!(loader.loads().is_empty(), "{loaded}: served by the loaded model, no switch: {:?}", loader.loads());
        assert_eq!(server.active().model_id(), loaded);
    }
    let loader = qwen4_loader();
    let server = server_on(&loader, SIXTEEN, Some(rtx_5090()), "family-name-other");
    let app = server.app();
    let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat("qwen4-35b-a3b"))).await;
    assert_eq!(status, StatusCode::OK, "{completion}");
    assert_eq!(completion["model"], QWEN4_NVFP4, "{completion}");
    assert_eq!(loader.loads(), [QWEN4_NVFP4]);
}

/// GitHub #962, #963: a request naming the uncensored variant's name,
/// `qwen4-35b-a3b-abliterated`, is served by Qwen4-35B-A3B's uncensored NVFP4
/// file on an RTX 5090 and by its uncensored trellis file on a 16 GB card: by
/// the loaded model with no switch when that file is loaded, the answer
/// naming it, and by a switch to it from another model. The family's own name
/// stays the standard files': from the uncensored file it switches to the
/// card's default. `GET /v1/models` lists each file under its own id, never
/// the name; the NVFP4 file's own id is refused, by name, on the 16 GB card.
#[tokio::test]
async fn the_uncensored_qwen4s_name_is_served_by_the_file_its_card_loads() {
    let name = "qwen4-35b-a3b-abliterated";
    let qwen4_loader = || {
        let loader = MockLoader::new();
        for id in [QWEN4, QWEN4_NVFP4, QWEN4_UNCENSORED, QWEN4_UNCENSORED_NVFP4] {
            loader.header(id, ModelFamily::Qwen4_35bA3b);
        }
        loader
    };
    for (card, tag, uncensored, standard) in [
        (rtx_5090(), "5090", QWEN4_UNCENSORED_NVFP4, QWEN4_NVFP4),
        (card(16, "NVIDIA GeForce RTX 5080", 12, 0), "16gb", QWEN4_UNCENSORED, QWEN4),
    ] {
        let loader = qwen4_loader();
        let server = server_on(&loader, uncensored, Some(card.clone()), &format!("variant-name-loaded-{tag}"));
        let app = server.app();
        for model in [name, "qwen4-35b-a3b-abliterated@agent", uncensored] {
            let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(model))).await;
            assert_eq!((status, completion["model"].as_str()), (StatusCode::OK, Some(uncensored)), "{tag}, {model}: {completion}");
        }
        let (status, answered) = send(&app, Method::POST, "/v1/responses", Some(response_body(name))).await;
        assert_eq!((status, answered["model"].as_str()), (StatusCode::OK, Some(uncensored)), "{tag}: {answered}");
        assert!(loader.loads().is_empty(), "{tag}: served by the loaded model, no switch: {:?}", loader.loads());
        let (_, models) = send(&app, Method::GET, "/v1/models", None).await;
        let data = models["data"].as_array().unwrap();
        let listed = data.iter().find(|entry| entry["id"] == uncensored).unwrap_or_else(|| panic!("{tag}: listed: {models}"));
        assert_eq!((&listed["available"], &listed["active"]), (&json!(true), &json!(true)), "{tag}: {listed}");
        assert!(data.iter().all(|entry| entry["id"] != name), "{tag}: the name is no entry: {models}");
        let other = data.iter().find(|entry| entry["id"] == QWEN4_UNCENSORED_NVFP4).unwrap();
        if tag == "5090" {
            assert_eq!(other["available"], true, "{tag}: {other}");
        } else {
            assert_eq!(other["available"], false, "{tag}: {other}");
            let reason = other["reason"].as_str().unwrap();
            assert!(reason.starts_with(QWEN4_UNCENSORED_NVFP4) && !reason.contains("served by"), "{tag}: {reason}");
        }
        // The family's own name is the standard files'.
        let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat("qwen4-35b-a3b"))).await;
        assert_eq!((status, completion["model"].as_str()), (StatusCode::OK, Some(standard)), "{tag}: {completion}");
        assert_eq!(loader.loads(), [standard], "{tag}");

        let loader = qwen4_loader();
        let server = server_on(&loader, QWEN4, Some(card.clone()), &format!("variant-name-switch-{tag}"));
        let app = server.app();
        let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(name))).await;
        assert_eq!((status, completion["model"].as_str()), (StatusCode::OK, Some(uncensored)), "{tag}: {completion}");
        assert_eq!(loader.loads(), [uncensored], "{tag}: a switch to the uncensored file");
    }
    // The NVFP4 file's own id is refused by name where it does not load, and nothing is loaded.
    let loader = qwen4_loader();
    let server = server_on(&loader, QWEN4_UNCENSORED, Some(card(16, "NVIDIA GeForce RTX 5080", 12, 0)), "variant-nvfp4-refused");
    let app = server.app();
    let (status, body) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(QWEN4_UNCENSORED_NVFP4))).await;
    refused_needing(status, &body, QWEN4_UNCENSORED_NVFP4, CardClass::Gb32, CardClass::Gb16);
    assert!(loader.loads().is_empty(), "{:?}", loader.loads());
}

#[tokio::test]
async fn the_model_lists_mark_entries_above_the_card_class_unavailable_with_the_reason() {
    let loader = MockLoader::new();
    let server = server_on(&loader, SIXTEEN, sixteen(), "lists");
    let app = server.app();
    let (status, models) = send(&app, Method::GET, "/v1/models", None).await;
    assert_eq!(status, StatusCode::OK);
    let listed: Vec<(&str, bool)> =
        models["data"].as_array().unwrap().iter().map(|entry| (entry["id"].as_str().unwrap(), entry["available"].as_bool().unwrap())).collect();
    assert_eq!(
        listed,
        [(SIXTEEN, true), (DEFAULT_27B, false), (ABLITERATED, false), (FLASH_NEXT, false), (IMAGE, false), (ABLITERATED_16G, true), (SWIFT, false), (SWIFT_16G, true), (TWELVE, true), (ABLITERATED_12G, true), (QWEN4, true), (QWEN4_NVFP4, false), (QWEN4_UNCENSORED, true), (QWEN4_UNCENSORED_NVFP4, false)],
        "the entries it lists today, each marked: {models}"
    );
    let reason = |id: &str| -> String {
        let entry = models["data"].as_array().unwrap().iter().find(|entry| entry["id"] == id).unwrap();
        entry["reason"].as_str().unwrap_or_default().to_owned()
    };
    for id in [DEFAULT_27B, ABLITERATED, FLASH_NEXT, IMAGE, SWIFT, QWEN4_NVFP4, QWEN4_UNCENSORED_NVFP4] {
        let reason = reason(id);
        assert!(reason.contains(id) && reason.contains("32 GB") && reason.contains("16 GB"), "{id}: {reason}");
    }
    assert_eq!(reason(QWEN4), "", "GitHub #863: the trellis file loads on the 12 GB class and up");
    assert!(reason(DEFAULT_27B).contains(&format!("served by {SIXTEEN}")), "{}", reason(DEFAULT_27B));
    assert!(reason(ABLITERATED).contains(&format!("served by {ABLITERATED_16G}")), "{}", reason(ABLITERATED));
    assert!(!reason(FLASH_NEXT).contains("served by"), "{}", reason(FLASH_NEXT));
    assert!(!reason(QWEN4_NVFP4).contains("served by"), "{}", reason(QWEN4_NVFP4));
    assert!(!reason(QWEN4_UNCENSORED_NVFP4).contains("served by"), "{}", reason(QWEN4_UNCENSORED_NVFP4));
    assert!(models["data"][0].get("reason").is_none(), "{models}");

    let (status, catalog) = send(&app, Method::GET, "/v1/models/catalog", None).await;
    assert_eq!(status, StatusCode::OK);
    for row in catalog["data"].as_array().unwrap() {
        let id = row["id"].as_str().unwrap();
        // A speech model and the diarizer run on the CPU: no class, so no card refuses them.
        // GitHub #863: Qwen4-35B-A3B's trellis file loads on the 12 GB class and up.
        let fits = id == SIXTEEN || id == ABLITERATED_16G || id == SWIFT_16G || id == TWELVE || id == ABLITERATED_12G || id == QWEN4 || id == QWEN4_UNCENSORED || CPU_MODELS.contains(&id);
        assert_eq!(row["available"], fits, "{row}");
        assert_eq!(row.get("reason").is_some(), !fits, "{row}");
        if !fits {
            assert_eq!(row["switchable"], false, "{row}");
        }
    }

    let thirty_two = server_on(&MockLoader::new(), SIXTEEN, Some(rtx_5090()), "lists-32").app();
    let (_, catalog) = send(&thirty_two, Method::GET, "/v1/models/catalog", None).await;
    for row in catalog["data"].as_array().unwrap() {
        assert_eq!((row["available"].as_bool(), row.get("reason")), (Some(true), None), "{row}");
        assert_eq!(row["switchable"], row["id"] != SIXTEEN && !CPU_MODELS.contains(&row["id"].as_str().unwrap()), "a CPU model is never switched to: {row}");
    }
}

/// ADR 0064: "A switch, explicit or implicit, a start and a download check
/// the card first" — the class is the catalog entry's, so a catalog id the
/// operator also listed by path (`switch.known_models`) is fitted all the
/// same: unavailable on both lists, never switchable, and a request or a
/// switch naming it is refused before anything stops. An id that is no
/// catalog entry, the operator's own model, has no class and is never
/// refused by it.
#[tokio::test]
async fn a_catalog_id_the_operator_listed_is_fitted_to_the_card_all_the_same() {
    let loader = MockLoader::new();
    let server = server_on(&loader, SIXTEEN, sixteen(), "listed");
    let switcher = server.switcher.as_ref().unwrap();
    let listed = [(FLASH_NEXT, switch_support::source(FLASH_NEXT).artifact), ("acme-own", switch_support::source("acme-own").artifact)];
    let listed: std::collections::BTreeMap<String, std::path::PathBuf> = listed.into_iter().map(|(id, artifact)| (id.to_owned(), artifact)).collect();
    switcher.set_knobs(PATIENT, listed.clone(), true);
    switcher.set_listed_models(listed);
    let app = server.app();
    let (_, models) = send(&app, Method::GET, "/v1/models", None).await;
    let entry = |id: &str| models["data"].as_array().unwrap().iter().find(|entry| entry["id"] == id).cloned().unwrap();
    assert_eq!(entry(FLASH_NEXT)["available"], false, "{models}");
    assert!(entry(FLASH_NEXT)["reason"].as_str().unwrap().contains("16 GB"), "{models}");
    assert_eq!((entry("acme-own")["available"].as_bool(), entry("acme-own").get("reason")), (Some(true), None), "{models}");
    let (_, catalog) = send(&app, Method::GET, "/v1/models/catalog", None).await;
    let row = catalog["data"].as_array().unwrap().iter().find(|row| row["id"] == FLASH_NEXT).cloned().unwrap();
    assert_eq!((row["available"].as_bool(), row["switchable"].as_bool()), (Some(false), Some(false)), "{row}");
    let (status, refused) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": FLASH_NEXT }))).await;
    refused_by_class(status, &refused, FLASH_NEXT);
    let (status, refused) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(FLASH_NEXT))).await;
    refused_by_class(status, &refused, FLASH_NEXT);
    still_serving(&app, &server, &loader, SIXTEEN).await;

    let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat("acme-own"))).await;
    assert_eq!((status, completion["model"].as_str()), (StatusCode::OK, Some("acme-own")), "the operator's own model: {completion}");
}

/// ADR 0064 for `image.prompt_enhancer`, `qwen3.8-27b` by default: it
/// takes the step a request's `model` takes, so on a 16 GB card the rewrite
/// runs on the entry that answers to the default id — the loaded one in
/// place, never a visit to itself, or the one a visit loads — and to the
/// uncensored variant's (ADR 0064). With no such entry it is an enhancer no
/// visit reaches, which the start and a `PATCH` say; on a 32 GB card it is
/// its own entry's.
#[tokio::test]
async fn the_prompt_enhancer_is_served_by_the_entry_that_answers_to_it() {
    use ignis_server::images::enhance::{enhancer_on_this_card, unknown_enhancer};
    let none = std::collections::BTreeMap::new();
    let loaded = server_on(&MockLoader::new(), SIXTEEN, sixteen(), "enhancer-loaded");
    assert_eq!(enhancer_on_this_card(&loaded, DEFAULT_27B), SIXTEEN, "the loaded model rewrites in place");
    assert_eq!(unknown_enhancer(&loaded, DEFAULT_27B, &none), None);

    let visited = server_on(&MockLoader::new(), FLASH_NEXT, sixteen(), "enhancer-visit");
    assert_eq!(enhancer_on_this_card(&visited, DEFAULT_27B), SIXTEEN);
    let via = visited.switcher.as_ref().unwrap().text_model(SIXTEEN).expect("a visit loads the 16 GB 27B");
    assert_eq!(via.artifact.file_name().and_then(|name| name.to_str()), Some(SIXTEEN_ARTIFACT));
    assert_eq!(unknown_enhancer(&visited, DEFAULT_27B, &none), None);
    assert_eq!(enhancer_on_this_card(&visited, ABLITERATED), ABLITERATED_16G);
    let via = visited.switcher.as_ref().unwrap().text_model(ABLITERATED_16G).expect("a visit loads the uncensored variant's 16 GB build");
    assert_eq!(via.artifact, artifact_of(&visited, ABLITERATED_16G));
    assert_eq!(unknown_enhancer(&visited, ABLITERATED, &none), None);

    // An enhancer no entry answers to on this card: Flash-Next's id.
    let alone = server_on(&MockLoader::new(), SIXTEEN, sixteen(), "enhancer-alone");
    assert_eq!(enhancer_on_this_card(&alone, FLASH_NEXT), FLASH_NEXT);
    assert!(unknown_enhancer(&alone, FLASH_NEXT, &none).is_some_and(|reason| reason.contains(FLASH_NEXT)));

    let thirty_two = server_on(&MockLoader::new(), FLASH_NEXT, Some(rtx_5090()), "enhancer-32");
    assert_eq!(enhancer_on_this_card(&thirty_two, DEFAULT_27B), DEFAULT_27B, "its own entry fits");
    assert_eq!(unknown_enhancer(&thirty_two, DEFAULT_27B, &none), None);
}

/// ADR 0064: on a 16 GB card a request naming the uncensored variant's id
/// switches to its 16 GB build, whose artifact is on disk — never to the
/// 32 GB entry's — and is served under the build's own id; once it is
/// loaded, a request naming the id is served by it, lane tag and all, with
/// no switch. An explicit switch by the id resolves it the same way.
#[tokio::test]
async fn on_a_16gb_card_the_uncensored_variants_id_is_served_by_its_16gb_build() {
    let loader = MockLoader::new();
    let server = abliterated_server(&loader, SIXTEEN, sixteen(), ModelFamily::Qwen38_27b, "abliterated");
    let app = server.app();
    let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(ABLITERATED))).await;
    assert_eq!((status, completion["model"].as_str()), (StatusCode::OK, Some(ABLITERATED_16G)), "{completion}");
    assert_eq!(loader.loads(), [ABLITERATED_16G]);
    assert_eq!(loader.prepared_artifacts(), [artifact_of(&server, ABLITERATED_16G)], "the 16 GB build's artifact, not the 32 GB entry's");
    let (status, answered) = send(&app, Method::POST, "/v1/responses", Some(response_body(&format!("{ABLITERATED}@agent")))).await;
    assert_eq!((status, answered["model"].as_str()), (StatusCode::OK, Some(ABLITERATED_16G)), "{answered}");
    assert_eq!(loader.loads(), [ABLITERATED_16G], "served by the loaded build, no switch");

    let (status, _) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": SIXTEEN }))).await;
    assert_eq!(status, StatusCode::ACCEPTED);
    assert_eq!(until_serving(&app).await["data"][0]["id"], SIXTEEN);
    let (status, accepted) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": ABLITERATED }))).await;
    assert_eq!(status, StatusCode::ACCEPTED, "{accepted}");
    assert_eq!(accepted["to"], ABLITERATED_16G, "{accepted}");
    assert_eq!(until_serving(&app).await["data"][0]["id"], ABLITERATED_16G);
    assert_eq!(loader.loads(), [ABLITERATED_16G, SIXTEEN, ABLITERATED_16G]);
}

/// ADR 0064: the implicit switch to the 16 GB build happens only when its
/// artifact is on disk. Without it, a request or a switch naming the
/// uncensored variant's id is refused before anything stops, naming the
/// build — never served by the 32 GB entry, which this card cannot load.
#[tokio::test]
async fn the_switch_to_the_uncensored_variants_16gb_build_needs_its_artifact_on_disk() {
    let loader = MockLoader::new();
    let server = abliterated_server(&loader, SIXTEEN, sixteen(), ModelFamily::Qwen38_27b, "abliterated-absent");
    std::fs::remove_file(artifact_of(&server, ABLITERATED_16G)).unwrap();
    let app = server.app();
    let (status, refused) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(ABLITERATED))).await;
    assert_eq!((status, refused["error"]["code"].as_str()), (StatusCode::NOT_FOUND, Some("model_not_found")), "{refused}");
    assert!(refused["error"]["message"].as_str().unwrap().contains(ABLITERATED_16G), "{refused}");
    let (status, refused) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": ABLITERATED }))).await;
    assert_eq!((status, refused["error"]["code"].as_str()), (StatusCode::NOT_FOUND, Some("model_not_found")), "{refused}");
    still_serving(&app, &server, &loader, SIXTEEN).await;
}

/// ADR 0064: the header stays the authority. The 16 GB build states the
/// 27B's family; holding an artifact whose header names Flash-Next, it does
/// not answer to the uncensored variant's id: a request and a switch naming
/// it are refused before anything stops, naming both families, and the
/// lists say why. Named by its own id, the build is the request's word.
#[tokio::test]
async fn an_uncensored_variants_16gb_build_whose_header_names_another_family_does_not_answer() {
    let loader = MockLoader::new();
    let server = abliterated_server(&loader, SIXTEEN, sixteen(), ModelFamily::FlashNext, "abliterated-header");
    let app = server.app();
    let (status, refused) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(ABLITERATED))).await;
    refused_by_class(status, &refused, ABLITERATED);
    let message = refused["error"]["message"].as_str().unwrap();
    for named in [&format!("{ABLITERATED_16G} lists it as an alias"), "its artifact is Qwen3.8-Flash-Next", &format!("{ABLITERATED} is Qwen3.8-27B"), "one model family"] {
        assert!(message.contains(named), "{named}: {message}");
    }
    let (status, refused) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": ABLITERATED }))).await;
    refused_by_class(status, &refused, ABLITERATED);
    still_serving(&app, &server, &loader, SIXTEEN).await;
    let (_, models) = send(&app, Method::GET, "/v1/models", None).await;
    let listed = models["data"].as_array().unwrap().iter().find(|entry| entry["id"] == ABLITERATED).cloned().unwrap();
    assert_eq!(listed["available"], false, "{listed}");
    assert!(listed["reason"].as_str().unwrap().contains("one model family"), "{listed}");

    let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(ABLITERATED_16G))).await;
    assert_eq!((status, completion["model"].as_str()), (StatusCode::OK, Some(ABLITERATED_16G)), "{completion}");
}

/// ADR 0064: on a 32 GB card, a 96 GB one or one of no known class nothing
/// changes for the uncensored variant: its id is its own entry's, for a
/// request's switch and an explicit one, whatever the 16 GB build's header.
#[tokio::test]
async fn on_other_cards_the_uncensored_variants_id_is_its_own_entrys() {
    for (card, tag) in [(Some(rtx_5090()), "abliterated-32"), (rtx_pro_6000(), "abliterated-96"), (None, "abliterated-unknown")] {
        let loader = MockLoader::new();
        let server = abliterated_server(&loader, DEFAULT_27B, card, ModelFamily::Qwen38_27b, tag);
        let app = server.app();
        let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(ABLITERATED))).await;
        assert_eq!((status, completion["model"].as_str()), (StatusCode::OK, Some(ABLITERATED)), "{tag}: {completion}");
        assert_eq!(loader.prepared_artifacts(), [artifact_of(&server, ABLITERATED)], "{tag}: the 32 GB entry's own artifact");
        let (status, _) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": DEFAULT_27B }))).await;
        assert_eq!(status, StatusCode::ACCEPTED, "{tag}");
        until_serving(&app).await;
        let (status, accepted) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": ABLITERATED }))).await;
        assert_eq!((status, accepted["to"].as_str()), (StatusCode::ACCEPTED, Some(ABLITERATED)), "{tag}: {accepted}");
        assert_eq!(until_serving(&app).await["data"][0]["id"], ABLITERATED, "{tag}");
        assert_eq!(loader.loads(), [ABLITERATED, DEFAULT_27B, ABLITERATED], "{tag}");
        let (_, models) = send(&app, Method::GET, "/v1/models", None).await;
        let data = models["data"].as_array().unwrap();
        assert!(data.iter().all(|entry| entry["available"] == true && entry.get("reason").is_none()), "{tag}: {models}");
    }
}

/// ADR 0064: on a 16 GB card `GET /v1/models` lists the
/// uncensored variant's 16 GB build, and marks its 32 GB entry unavailable
/// with the reason, naming the build that serves a request for its id here;
/// `GET /v1/models/catalog` says the same of their rows.
#[tokio::test]
async fn on_a_16gb_card_the_model_lists_name_the_build_that_serves_the_uncensored_variant() {
    let loader = MockLoader::new();
    let server = abliterated_server(&loader, SIXTEEN, sixteen(), ModelFamily::Qwen38_27b, "abliterated-lists");
    let app = server.app();
    let (status, models) = send(&app, Method::GET, "/v1/models", None).await;
    assert_eq!(status, StatusCode::OK);
    let entry = |id: &str| models["data"].as_array().unwrap().iter().find(|entry| entry["id"] == id).cloned().unwrap_or_else(|| panic!("{id} listed: {models}"));
    assert_eq!((entry(ABLITERATED_16G)["available"].as_bool(), entry(ABLITERATED_16G).get("reason")), (Some(true), None), "{models}");
    assert_eq!(entry(ABLITERATED)["available"], false, "{models}");
    let reason = entry(ABLITERATED)["reason"].as_str().unwrap().to_owned();
    for said in [ABLITERATED, "32 GB", "16 GB", &format!("served by {ABLITERATED_16G}")] {
        assert!(reason.contains(said), "{said}: {reason}");
    }

    let (status, catalog) = send(&app, Method::GET, "/v1/models/catalog", None).await;
    assert_eq!(status, StatusCode::OK);
    let row = |id: &str| catalog["data"].as_array().unwrap().iter().find(|row| row["id"] == id).cloned().unwrap();
    assert_eq!((row(ABLITERATED_16G)["available"].as_bool(), row(ABLITERATED_16G)["switchable"].as_bool()), (Some(true), Some(true)), "{catalog}");
    assert_eq!((row(ABLITERATED)["available"].as_bool(), row(ABLITERATED)["switchable"].as_bool()), (Some(false), Some(false)), "{catalog}");
    assert!(row(ABLITERATED)["reason"].as_str().unwrap().contains(&format!("served by {ABLITERATED_16G}")), "{catalog}");
}

/// GitHub #473 (ADR 0064): on a 16 GB card a request naming Swift 1.5's id
/// switches to its 16 GB build, whose artifact is on disk, never to the NVFP4
/// entry's, and is served under the build's own id; once it is loaded a
/// request naming the id is served by it, lane tag and all, with no switch,
/// and an explicit switch by the id resolves it the same way. The build can
/// be named by its own id too, by a request and by a switch.
#[tokio::test]
async fn on_a_16gb_card_swifts_id_is_served_by_its_16gb_build_which_can_be_named_too() {
    let loader = MockLoader::new();
    let server = server_on(&loader, SIXTEEN, sixteen(), "swift");
    let app = server.app();
    let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(SWIFT))).await;
    assert_eq!((status, completion["model"].as_str()), (StatusCode::OK, Some(SWIFT_16G)), "{completion}");
    assert_eq!(loader.loads(), [SWIFT_16G]);
    assert_eq!(loader.prepared_artifacts(), [artifact_of(&server, SWIFT_16G)], "the 16 GB build's artifact, not the NVFP4 entry's");
    let (status, answered) = send(&app, Method::POST, "/v1/responses", Some(response_body(&format!("{SWIFT}@agent")))).await;
    assert_eq!((status, answered["model"].as_str()), (StatusCode::OK, Some(SWIFT_16G)), "{answered}");
    assert_eq!(loader.loads(), [SWIFT_16G], "served by the loaded build, no switch");

    let (status, _) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": SIXTEEN }))).await;
    assert_eq!(status, StatusCode::ACCEPTED);
    assert_eq!(until_serving(&app).await["data"][0]["id"], SIXTEEN);
    let (status, accepted) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": SWIFT }))).await;
    assert_eq!((status, accepted["to"].as_str()), (StatusCode::ACCEPTED, Some(SWIFT_16G)), "{accepted}");
    assert_eq!(until_serving(&app).await["data"][0]["id"], SWIFT_16G);

    // Named by its own id, by a request and by a switch.
    let (status, _) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": SIXTEEN }))).await;
    assert_eq!(status, StatusCode::ACCEPTED);
    until_serving(&app).await;
    let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(SWIFT_16G))).await;
    assert_eq!((status, completion["model"].as_str()), (StatusCode::OK, Some(SWIFT_16G)), "{completion}");
    let (status, _) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": SIXTEEN }))).await;
    assert_eq!(status, StatusCode::ACCEPTED);
    until_serving(&app).await;
    let (status, accepted) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": SWIFT_16G }))).await;
    assert_eq!((status, accepted["to"].as_str()), (StatusCode::ACCEPTED, Some(SWIFT_16G)), "{accepted}");
    assert_eq!(until_serving(&app).await["data"][0]["id"], SWIFT_16G);
    assert_eq!(loader.loads(), [SWIFT_16G, SIXTEEN, SWIFT_16G, SIXTEEN, SWIFT_16G, SIXTEEN, SWIFT_16G]);
}

/// GitHub #473 (ADR 0064): the switch to Swift 1.5's 16 GB build needs its
/// artifact on disk, and its header to name the 27B's family. Without the
/// artifact, a request and a switch naming `swift-1.5-27b` are refused before
/// anything stops, naming the build, never served by the NVFP4 entry, which
/// this card cannot load; with an artifact of another family they are
/// refused naming both families, and the lists say why.
#[tokio::test]
async fn swifts_id_on_a_16gb_card_needs_its_16gb_build_on_disk_and_of_the_27bs_family() {
    let loader = MockLoader::new();
    let server = server_on(&loader, SIXTEEN, sixteen(), "swift-absent");
    std::fs::remove_file(artifact_of(&server, SWIFT_16G)).unwrap();
    let app = server.app();
    let (status, refused) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(SWIFT))).await;
    assert_eq!((status, refused["error"]["code"].as_str()), (StatusCode::NOT_FOUND, Some("model_not_found")), "{refused}");
    assert!(refused["error"]["message"].as_str().unwrap().contains(SWIFT_16G), "{refused}");
    let (status, refused) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": SWIFT }))).await;
    assert_eq!((status, refused["error"]["code"].as_str()), (StatusCode::NOT_FOUND, Some("model_not_found")), "{refused}");
    still_serving(&app, &server, &loader, SIXTEEN).await;

    let loader = MockLoader::new();
    let server = server_on(&loader, SIXTEEN, sixteen(), "swift-header");
    loader.header(SWIFT_16G, ModelFamily::FlashNext);
    let app = server.app();
    let (status, refused) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(SWIFT))).await;
    refused_by_class(status, &refused, SWIFT);
    let message = refused["error"]["message"].as_str().unwrap();
    for named in [&format!("{SWIFT_16G} lists it as an alias"), "its artifact is Qwen3.8-Flash-Next", &format!("{SWIFT} is Qwen3.8-27B"), "one model family"] {
        assert!(message.contains(named), "{named}: {message}");
    }
    let (status, refused) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": SWIFT }))).await;
    refused_by_class(status, &refused, SWIFT);
    still_serving(&app, &server, &loader, SIXTEEN).await;
    let (_, models) = send(&app, Method::GET, "/v1/models", None).await;
    let listed = models["data"].as_array().unwrap().iter().find(|entry| entry["id"] == SWIFT).cloned().unwrap();
    assert_eq!(listed["available"], false, "{listed}");
    assert!(listed["reason"].as_str().unwrap().contains("one model family"), "{listed}");
}

/// GitHub #473: on a 32 GB card, a 96 GB one or one of no known class
/// `swift-1.5-27b` is the NVFP4 entry's, for a request's switch and an
/// explicit one, and every list marks it available.
#[tokio::test]
async fn on_other_cards_swifts_id_is_its_nvfp4_entrys() {
    for (card, tag) in [(Some(rtx_5090()), "swift-32"), (rtx_pro_6000(), "swift-96"), (None, "swift-unknown")] {
        let loader = MockLoader::new();
        let server = server_on(&loader, DEFAULT_27B, card, tag);
        let app = server.app();
        let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(SWIFT))).await;
        assert_eq!((status, completion["model"].as_str()), (StatusCode::OK, Some(SWIFT)), "{tag}: {completion}");
        assert_eq!(loader.prepared_artifacts(), [artifact_of(&server, SWIFT)], "{tag}: the NVFP4 entry's own artifact");
        let (status, _) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": DEFAULT_27B }))).await;
        assert_eq!(status, StatusCode::ACCEPTED, "{tag}");
        until_serving(&app).await;
        let (status, accepted) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": SWIFT }))).await;
        assert_eq!((status, accepted["to"].as_str()), (StatusCode::ACCEPTED, Some(SWIFT)), "{tag}: {accepted}");
        assert_eq!(until_serving(&app).await["data"][0]["id"], SWIFT, "{tag}");
        assert_eq!(loader.loads(), [SWIFT, DEFAULT_27B, SWIFT], "{tag}");
        let (_, models) = send(&app, Method::GET, "/v1/models", None).await;
        let data = models["data"].as_array().unwrap();
        assert!(data.iter().all(|entry| entry["available"] == true && entry.get("reason").is_none()), "{tag}: {models}");
    }
}

/// GitHub #473, ADR 0064: on a 16 GB card `GET /v1/models` lists Swift
/// 1.5's 16 GB build, and marks its NVFP4 entry unavailable with the reason,
/// naming the build that serves a request for its id here;
/// `GET /v1/models/catalog` says the same of their rows.
#[tokio::test]
async fn on_a_16gb_card_the_model_lists_name_the_build_that_serves_swift() {
    let loader = MockLoader::new();
    let server = server_on(&loader, SIXTEEN, sixteen(), "swift-lists");
    let app = server.app();
    let (status, models) = send(&app, Method::GET, "/v1/models", None).await;
    assert_eq!(status, StatusCode::OK);
    let entry = |id: &str| models["data"].as_array().unwrap().iter().find(|entry| entry["id"] == id).cloned().unwrap_or_else(|| panic!("{id} listed: {models}"));
    assert_eq!((entry(SWIFT_16G)["available"].as_bool(), entry(SWIFT_16G).get("reason")), (Some(true), None), "{models}");
    assert_eq!(entry(SWIFT)["available"], false, "{models}");
    let reason = entry(SWIFT)["reason"].as_str().unwrap().to_owned();
    for said in [SWIFT, "32 GB", "16 GB", &format!("served by {SWIFT_16G}")] {
        assert!(reason.contains(said), "{said}: {reason}");
    }

    let (status, catalog) = send(&app, Method::GET, "/v1/models/catalog", None).await;
    assert_eq!(status, StatusCode::OK);
    let row = |id: &str| catalog["data"].as_array().unwrap().iter().find(|row| row["id"] == id).cloned().unwrap();
    assert_eq!((row(SWIFT_16G)["available"].as_bool(), row(SWIFT_16G)["switchable"].as_bool()), (Some(true), Some(true)), "{catalog}");
    assert_eq!((row(SWIFT)["available"].as_bool(), row(SWIFT)["switchable"].as_bool()), (Some(false), Some(false)), "{catalog}");
    assert!(row(SWIFT)["reason"].as_str().unwrap().contains(&format!("served by {SWIFT_16G}")), "{catalog}");
}

/// GitHub #480: on a 24 GB card of the Blackwell generation a switch to
/// Flash-Next or to the image model, explicit or a request's, is refused
/// `409 model_above_card_class` before anything stops, naming the entry's
/// class and the card's, and the loaded model serves on. Its generation
/// refuses nothing (spec #474); on an RTX 3090 or RTX 4090, the same class,
/// the code is the generation's, below.
#[tokio::test]
async fn on_a_24gb_card_a_switch_to_flash_next_or_the_image_model_is_refused_before_anything_stops() {
    assert_eq!(twenty_four().unwrap().class(), Some(CardClass::Gb24));
    let loader = MockLoader::new();
    let server = server_on(&loader, SIXTEEN, twenty_four(), "24-refused");
    let app = server.app();
    for model in [FLASH_NEXT, IMAGE] {
        let (status, refused) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": model }))).await;
        refused_on(status, &refused, model, CardClass::Gb24);
    }
    let (status, refused) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(FLASH_NEXT))).await;
    refused_on(status, &refused, FLASH_NEXT, CardClass::Gb24);
    let (status, refused) = send(&app, Method::POST, "/v1/images/generations", Some(json!({ "model": IMAGE, "prompt": "a fox", "size": "1024x1024" }))).await;
    refused_on(status, &refused, IMAGE, CardClass::Gb24);
    still_serving(&app, &server, &loader, SIXTEEN).await;
}

/// GitHub #480: on a 24 GB Blackwell card no built-in entry states the card's
/// class, so a request naming `qwen3.8-27b` is served by the 16 GB entry
/// through its alias, with no switch when it is loaded, and a switch by the
/// id goes to it; `qwen3.8-27b-abliterated` switches to its 16 GB build. The
/// lists mark the 32 GB entries unavailable, naming the entry that serves
/// each id here.
#[tokio::test]
async fn on_a_24gb_card_the_default_id_is_served_by_the_16gb_entry() {
    let loader = MockLoader::new();
    let server = server_on(&loader, SIXTEEN, twenty_four(), "24-alias");
    let app = server.app();
    let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(DEFAULT_27B))).await;
    assert_eq!((status, completion["model"].as_str()), (StatusCode::OK, Some(SIXTEEN)), "{completion}");
    assert!(loader.loads().is_empty(), "served by the loaded 16 GB entry, no switch: {:?}", loader.loads());

    let (_, models) = send(&app, Method::GET, "/v1/models", None).await;
    let entry = |id: &str| models["data"].as_array().unwrap().iter().find(|entry| entry["id"] == id).cloned().unwrap();
    for (id, served_by) in [(DEFAULT_27B, SIXTEEN), (ABLITERATED, ABLITERATED_16G), (SWIFT, SWIFT_16G)] {
        assert_eq!(entry(id)["available"], false, "{models}");
        let reason = entry(id)["reason"].as_str().unwrap().to_owned();
        for said in [id, "32 GB", "24 GB", &format!("served by {served_by}")] {
            assert!(reason.contains(said), "{said}: {reason}");
        }
    }
    for id in [SIXTEEN, ABLITERATED_16G, SWIFT_16G] {
        assert_eq!((entry(id)["available"].as_bool(), entry(id).get("reason")), (Some(true), None), "{models}");
    }

    let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(ABLITERATED))).await;
    assert_eq!((status, completion["model"].as_str()), (StatusCode::OK, Some(ABLITERATED_16G)), "{completion}");
    assert_eq!(loader.prepared_artifacts(), [artifact_of(&server, ABLITERATED_16G)], "the 16 GB build's artifact, not the 32 GB entry's");
    let (status, accepted) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": DEFAULT_27B }))).await;
    assert_eq!((status, accepted["to"].as_str()), (StatusCode::ACCEPTED, Some(SIXTEEN)), "{accepted}");
    assert_eq!(until_serving(&app).await["data"][0]["id"], SIXTEEN);
    assert_eq!(loader.loads(), [ABLITERATED_16G, SIXTEEN]);
}

/// A refusal by generation (spec #474, ADR 0079): `409
/// model_above_gpu_generation`, naming what `model` needs and the card — its
/// name, compute capability and generation.
fn refused_by_generation(status: StatusCode, body: &Value, model: &str, card: &Option<CardReading>) {
    let card = card.as_ref().unwrap();
    assert_eq!(status, StatusCode::CONFLICT, "{model}: {body}");
    assert_eq!(body["error"]["code"], "model_above_gpu_generation", "{body}");
    let message = body["error"]["message"].as_str().unwrap();
    let generation = card.generation().unwrap();
    let named = format!("this card, {} (compute capability {}), is of the {generation} generation", card.name, card.capability);
    assert!(message.contains(model) && message.contains("Blackwell generation (RTX 50, RTX PRO)") && message.contains(&named), "{message}");
}

/// Spec #474 on an RTX 3090 and an RTX 4090: a switch or a request to a
/// Blackwell-only entry — Flash-Next, the image model, Swift 1.5's NVFP4
/// entry by its own id's build — is refused `409 model_above_gpu_generation`
/// before anything stops, on every route that switches, `422` with the same
/// code on the decision endpoint; the loaded model keeps serving. Where the
/// class is above the card's too, the message names both.
#[tokio::test]
async fn on_an_rtx_3090_or_4090_a_blackwell_only_entry_is_refused_before_anything_stops() {
    for (card, tag) in [(Some(rtx_3090()), "3090-refused"), (Some(rtx_4090()), "4090-refused")] {
        let loader = MockLoader::new();
        let server = server_on(&loader, SIXTEEN, card.clone(), tag);
        let app = server.app();
        for model in [FLASH_NEXT, IMAGE] {
            let (status, refused) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": model }))).await;
            refused_by_generation(status, &refused, model, &card);
        }
        let tagged = format!("{FLASH_NEXT}@agent");
        for (model, named) in [(FLASH_NEXT, FLASH_NEXT), (tagged.as_str(), FLASH_NEXT)] {
            let (status, refused) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(model))).await;
            refused_by_generation(status, &refused, named, &card);
        }
        let (status, refused) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(FLASH_NEXT))).await;
        let message = refused["error"]["message"].as_str().unwrap();
        assert!(status == StatusCode::CONFLICT && message.contains("a 32 GB card or larger") && message.contains("of the 24 GB class"), "both named: {message}");
        let (status, refused) = send(&app, Method::POST, "/v1/responses", Some(response_body(FLASH_NEXT))).await;
        refused_by_generation(status, &refused, FLASH_NEXT, &card);
        let (status, refused) = send(&app, Method::POST, "/v1/images/generations", Some(json!({ "model": IMAGE, "prompt": "a fox", "size": "1024x1024" }))).await;
        refused_by_generation(status, &refused, IMAGE, &card);
        let (status, refused) = send(&app, Method::POST, "/v1/decide", Some(decision(FLASH_NEXT))).await;
        assert_eq!((status, refused["error"]["code"].as_str()), (StatusCode::UNPROCESSABLE_ENTITY, Some("model_above_gpu_generation")), "{refused}");
        still_serving(&app, &server, &loader, SIXTEEN).await;
    }
}

/// Spec #474 on an RTX 3090 and an RTX 4090: `qwen3.8-27b`,
/// `qwen3.8-27b-abliterated` and `swift-1.5-27b` (GitHub #529) are served by
/// their 16 GB builds, which state no generation — the loaded one with no
/// switch, the others switched to — and
/// both lists report every Blackwell-only entry unavailable with the reason,
/// naming the entry that serves its id here where one does; none of them is
/// switchable.
#[tokio::test]
async fn on_an_rtx_3090_or_4090_the_27bs_ids_are_served_by_their_16gb_builds_and_the_lists_say_why() {
    for (card, tag) in [(Some(rtx_3090()), "3090-alias"), (Some(rtx_4090()), "4090-alias")] {
        let loader = MockLoader::new();
        let server = server_on(&loader, SIXTEEN, card.clone(), tag);
        let app = server.app();
        let generation = card.as_ref().unwrap().generation().unwrap().to_string();

        let (_, models) = send(&app, Method::GET, "/v1/models", None).await;
        let listed: Vec<(&str, bool)> =
            models["data"].as_array().unwrap().iter().map(|entry| (entry["id"].as_str().unwrap(), entry["available"].as_bool().unwrap())).collect();
        assert_eq!(
            listed,
            [(SIXTEEN, true), (DEFAULT_27B, false), (ABLITERATED, false), (FLASH_NEXT, false), (IMAGE, false), (ABLITERATED_16G, true), (SWIFT, false), (SWIFT_16G, true), (TWELVE, true), (ABLITERATED_12G, true), (QWEN4, true), (QWEN4_NVFP4, false), (QWEN4_UNCENSORED, true), (QWEN4_UNCENSORED_NVFP4, false)],
            "{tag}: {models}"
        );
        let reason = |id: &str| -> String {
            let entry = models["data"].as_array().unwrap().iter().find(|entry| entry["id"] == id).unwrap();
            entry["reason"].as_str().unwrap_or_default().to_owned()
        };
        for id in [DEFAULT_27B, ABLITERATED, FLASH_NEXT, IMAGE, SWIFT, QWEN4_NVFP4, QWEN4_UNCENSORED_NVFP4] {
            let reason = reason(id);
            assert!(reason.contains(id) && reason.contains("Blackwell generation") && reason.contains(&format!("of the {generation} generation")), "{id}: {reason}");
        }
        assert_eq!(reason(QWEN4), "", "GitHub #862: it loads here");
        assert!(reason(DEFAULT_27B).ends_with(&format!("served by {SIXTEEN}")), "{}", reason(DEFAULT_27B));
        assert!(reason(ABLITERATED).ends_with(&format!("served by {ABLITERATED_16G}")), "{}", reason(ABLITERATED));
        assert!(reason(SWIFT).ends_with(&format!("served by {SWIFT_16G}")), "{}", reason(SWIFT));
        assert_eq!(reason(SWIFT_16G), "", "it loads here");

        let (_, catalog) = send(&app, Method::GET, "/v1/models/catalog", None).await;
        for row in catalog["data"].as_array().unwrap() {
            let id = row["id"].as_str().unwrap();
            let fits = id == SIXTEEN || id == ABLITERATED_16G || id == SWIFT_16G || id == TWELVE || id == ABLITERATED_12G || id == QWEN4 || id == QWEN4_UNCENSORED || CPU_MODELS.contains(&id);
            assert_eq!((row["available"].as_bool(), row.get("reason").is_some()), (Some(fits), !fits), "{tag}: {row}");
            if !fits {
                assert_eq!(row["switchable"], false, "{row}");
                assert!(row["reason"].as_str().unwrap().contains("Blackwell generation"), "{row}");
            }
        }

        let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(DEFAULT_27B))).await;
        assert_eq!((status, completion["model"].as_str()), (StatusCode::OK, Some(SIXTEEN)), "{completion}");
        assert!(loader.loads().is_empty(), "served by the loaded 16 GB entry: {:?}", loader.loads());
        let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(ABLITERATED))).await;
        assert_eq!((status, completion["model"].as_str()), (StatusCode::OK, Some(ABLITERATED_16G)), "{completion}");
        assert_eq!(loader.prepared_artifacts(), [artifact_of(&server, ABLITERATED_16G)], "the 16 GB build's artifact, not the NVFP4 entry's");
        let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(SWIFT))).await;
        assert_eq!((status, completion["model"].as_str()), (StatusCode::OK, Some(SWIFT_16G)), "{completion}");
        assert_eq!(loader.prepared_artifacts(), [artifact_of(&server, ABLITERATED_16G), artifact_of(&server, SWIFT_16G)], "Swift's 16 GB build");
        let (status, accepted) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": DEFAULT_27B }))).await;
        assert_eq!((status, accepted["to"].as_str()), (StatusCode::ACCEPTED, Some(SIXTEEN)), "{accepted}");
        assert_eq!(until_serving(&app).await["data"][0]["id"], SIXTEEN);
    }
}

/// Spec #474: the cards that change nothing by generation. On a 24 GB
/// Blackwell card, an RTX 5090, and with no card read (a capability unread or
/// absent), no list gives a generation as a reason, and a request naming
/// Swift 1.5 switches to an entry of it: its trellis build on the 24 GB card,
/// whose class is below the NVFP4 entry's, the NVFP4 entry elsewhere.
#[tokio::test]
async fn on_a_blackwell_card_or_none_nothing_is_refused_by_generation() {
    for (card, tag, swift) in [(twenty_four(), "gen-24", SWIFT_16G), (Some(rtx_5090()), "gen-5090", SWIFT), (None, "gen-none", SWIFT)] {
        let loader = MockLoader::new();
        let server = server_on(&loader, DEFAULT_27B, card, tag);
        let app = server.app();
        for path in ["/v1/models", "/v1/models/catalog"] {
            let (_, listed) = send(&app, Method::GET, path, None).await;
            for row in listed["data"].as_array().unwrap() {
                assert!(!row["reason"].as_str().unwrap_or_default().contains("generation"), "{tag} {path}: {row}");
            }
        }
        let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(SWIFT))).await;
        assert_eq!((status, completion["model"].as_str()), (StatusCode::OK, Some(swift)), "{tag}: {completion}");
    }
}

/// Spec #474: a card whose total is no class (48 GiB) but whose generation is
/// Ada (8.9). The NVFP4 entry is refused by its generation alone — unavailable
/// on the lists, naming the entry that serves its id — and the alias serves
/// the 16 GB entry; Flash-Next is refused `409 model_above_gpu_generation`.
#[tokio::test]
async fn on_an_ada_card_of_no_class_the_alias_serves_the_16gb_entry() {
    let ada = Some(card(48, "NVIDIA RTX (Ada)", 8, 9));
    assert_eq!(ada.as_ref().unwrap().class(), None);
    let loader = MockLoader::new();
    let server = server_on(&loader, SIXTEEN, ada.clone(), "ada-no-class");
    let app = server.app();
    let (_, models) = send(&app, Method::GET, "/v1/models", None).await;
    let default = models["data"].as_array().unwrap().iter().find(|entry| entry["id"] == DEFAULT_27B).cloned().unwrap();
    assert_eq!(default["available"], false, "{default}");
    let reason = default["reason"].as_str().unwrap();
    assert!(reason.contains("of the Ada generation") && !reason.contains("card_class") && reason.ends_with(&format!("served by {SIXTEEN}")), "{reason}");
    let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(DEFAULT_27B))).await;
    assert_eq!((status, completion["model"].as_str()), (StatusCode::OK, Some(SIXTEEN)), "{completion}");
    let (status, refused) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": FLASH_NEXT }))).await;
    refused_by_generation(status, &refused, FLASH_NEXT, &ada);
    still_serving(&app, &server, &loader, SIXTEEN).await;
}

/// Spec #474, ADR 0064: the generation is the catalog entry's,
/// whoever names its id, so on an RTX 3090 a catalog id the operator also
/// listed by path (`switch.known_models`) is fitted all the same: unavailable
/// on the list with the reason, and a switch or a request naming it refused
/// `409 model_above_gpu_generation` before anything stops.
#[tokio::test]
async fn on_an_rtx_3090_a_catalog_id_the_operator_listed_is_fitted_by_generation_all_the_same() {
    let loader = MockLoader::new();
    let card = Some(rtx_3090());
    let server = server_on(&loader, SIXTEEN, card.clone(), "3090-listed");
    let switcher = server.switcher.as_ref().unwrap();
    let listed: std::collections::BTreeMap<String, std::path::PathBuf> = [(FLASH_NEXT.to_owned(), switch_support::source(FLASH_NEXT).artifact)].into_iter().collect();
    switcher.set_knobs(PATIENT, listed.clone(), true);
    switcher.set_listed_models(listed);
    let app = server.app();
    let (_, models) = send(&app, Method::GET, "/v1/models", None).await;
    let entry = models["data"].as_array().unwrap().iter().find(|entry| entry["id"] == FLASH_NEXT).cloned().unwrap();
    assert_eq!(entry["available"], false, "{models}");
    assert!(entry["reason"].as_str().unwrap().contains("Ampere generation"), "{entry}");
    let (status, refused) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": FLASH_NEXT }))).await;
    refused_by_generation(status, &refused, FLASH_NEXT, &card);
    let (status, refused) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(FLASH_NEXT))).await;
    refused_by_generation(status, &refused, FLASH_NEXT, &card);
    still_serving(&app, &server, &loader, SIXTEEN).await;
}

/// Spec #630 (GitHub #638): on a 12 GB card, an RTX 50, an RTX 30 or an RTX
/// 40, a switch or a request naming a 16 GB entry is refused by name before anything
/// stops, naming its class and the card's, and the loaded model serves on;
/// a switch naming the 27B's default id loads the 12 GB entry, its artifact
/// and not the 32 GB one's, and `to` names it; a request naming the default
/// id, lane tag and all, is then served by it with no second load.
#[tokio::test]
async fn on_a_12gb_card_the_default_id_is_served_by_the_12gb_entry_and_a_16gb_entry_is_refused_by_name() {
    for (card, tag) in twelve_gb_cards() {
        let loader = MockLoader::new();
        let server = server_on(&loader, FLASH_NEXT, card, &format!("12-alias-{tag}"));
        let app = server.app();
        for model in [SIXTEEN, ABLITERATED_16G, SWIFT_16G] {
            let (status, refused) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": model }))).await;
            refused_needing(status, &refused, model, CardClass::Gb16, CardClass::Gb12);
            let (status, refused) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(model))).await;
            refused_needing(status, &refused, model, CardClass::Gb16, CardClass::Gb12);
        }
        still_serving(&app, &server, &loader, FLASH_NEXT).await;

        let (status, accepted) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": DEFAULT_27B }))).await;
        assert_eq!((status, accepted["to"].as_str()), (StatusCode::ACCEPTED, Some(TWELVE)), "{tag}: {accepted}");
        assert_eq!(until_serving(&app).await["data"][0]["id"], TWELVE);
        let dir = server.switcher.as_ref().unwrap().catalog().unwrap().dir.clone();
        assert_eq!(loader.prepared_artifacts(), [dir.join(TWELVE_ARTIFACT)], "{tag}: the 12 GB entry's artifact");
        for model in [DEFAULT_27B, &format!("{DEFAULT_27B}@agent")] {
            let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(model))).await;
            assert_eq!((status, completion["model"].as_str()), (StatusCode::OK, Some(TWELVE)), "{tag}: {completion}");
        }
        assert_eq!(loader.loads(), [TWELVE], "{tag}: served by the loaded 12 GB entry");
    }
}

/// Spec #630 (GitHub #638): on a 12 GB card both lists show which entry
/// answers to the 27B's id there: its own entry is unavailable, the reason
/// naming the 12 GB entry that serves it; each 16 GB entry is unavailable,
/// its reason naming its class and the card's and no entry serving it; the
/// two 12 GB entries (GitHub #706), Qwen4-35B-A3B's trellis file (GitHub
/// #863) and the CPU models alone are available.
#[tokio::test]
async fn on_a_12gb_card_the_lists_name_the_entry_that_answers_to_the_27bs_id() {
    for (card, tag) in twelve_gb_cards() {
        let loader = MockLoader::new();
        let server = server_on(&loader, TWELVE, card, &format!("12-lists-{tag}"));
        let app = server.app();
        let (_, models) = send(&app, Method::GET, "/v1/models", None).await;
        let listed: Vec<(&str, bool)> =
            models["data"].as_array().unwrap().iter().map(|entry| (entry["id"].as_str().unwrap(), entry["available"].as_bool().unwrap())).collect();
        assert_eq!(
            listed,
            [(TWELVE, true), (DEFAULT_27B, false), (ABLITERATED, false), (FLASH_NEXT, false), (IMAGE, false), (SIXTEEN, false), (ABLITERATED_16G, false), (SWIFT, false), (SWIFT_16G, false), (ABLITERATED_12G, true), (QWEN4, true), (QWEN4_NVFP4, false), (QWEN4_UNCENSORED, true), (QWEN4_UNCENSORED_NVFP4, false)],
            "{tag}: {models}"
        );
        let reason = |id: &str| -> String {
            let entry = models["data"].as_array().unwrap().iter().find(|entry| entry["id"] == id).unwrap();
            entry["reason"].as_str().unwrap_or_default().to_owned()
        };
        assert!(reason(DEFAULT_27B).ends_with(&format!("of the 12 GB class; a request naming it is served by {TWELVE}")), "{tag}: {}", reason(DEFAULT_27B));
        for id in [SIXTEEN, ABLITERATED_16G, SWIFT_16G] {
            assert_eq!(reason(id), format!("{id} needs a 16 GB card or larger (its catalog entry's card_class), and this card is of the 12 GB class"), "{tag}");
        }
        assert_eq!(reason(QWEN4), "", "{tag}: GitHub #863, the trellis file loads on the 12 GB class");
        assert!(
            reason(QWEN4_NVFP4).starts_with(QWEN4_NVFP4) && reason(QWEN4_NVFP4).contains("a 32 GB card or larger") && !reason(QWEN4_NVFP4).contains("served by"),
            "{tag}: {}",
            reason(QWEN4_NVFP4)
        );
        assert!(
            reason(QWEN4_UNCENSORED_NVFP4).starts_with(QWEN4_UNCENSORED_NVFP4)
                && reason(QWEN4_UNCENSORED_NVFP4).contains("a 32 GB card or larger")
                && !reason(QWEN4_UNCENSORED_NVFP4).contains("served by"),
            "{tag}: {}",
            reason(QWEN4_UNCENSORED_NVFP4)
        );

        let (_, catalog) = send(&app, Method::GET, "/v1/models/catalog", None).await;
        for row in catalog["data"].as_array().unwrap() {
            let id = row["id"].as_str().unwrap();
            let fits = id == TWELVE || id == ABLITERATED_12G || id == QWEN4 || id == QWEN4_UNCENSORED || CPU_MODELS.contains(&id);
            assert_eq!((row["available"].as_bool(), row.get("reason").is_some()), (Some(fits), !fits), "{tag}: {row}");
            if !fits {
                assert_eq!(row["switchable"], false, "{row}");
            }
        }
        let row = catalog["data"].as_array().unwrap().iter().find(|row| row["id"] == DEFAULT_27B).unwrap();
        assert!(row["reason"].as_str().unwrap().ends_with(&format!("served by {TWELVE}")), "{tag}: {row}");
    }
}

/// Spec #630 (GitHub #638): on every larger card the 12 GB entry loads by
/// its own id, and the 27B's default id stays that card's own entry's: the
/// 16 GB entry on a 16 or 24 GB card and an RTX 3090, the 32 GB entry on an
/// RTX 5090 and an RTX PRO 6000.
#[tokio::test]
async fn on_a_larger_card_the_12gb_entry_loads_by_its_own_id_and_the_default_id_is_the_cards_own_entrys() {
    for (card, tag, default_served) in
        [(sixteen(), "16", SIXTEEN), (twenty_four(), "24", SIXTEEN), (Some(rtx_3090()), "3090", SIXTEEN), (Some(rtx_5090()), "5090", DEFAULT_27B), (rtx_pro_6000(), "96", DEFAULT_27B)]
    {
        let loader = MockLoader::new();
        let server = server_on(&loader, "mock-a", card, &format!("12-larger-{tag}"));
        let app = server.app();
        let (_, catalog) = send(&app, Method::GET, "/v1/models/catalog", None).await;
        let row = catalog["data"].as_array().unwrap().iter().find(|row| row["id"] == TWELVE).cloned().unwrap();
        assert_eq!((row["available"].as_bool(), row.get("reason"), row["switchable"].as_bool()), (Some(true), None, Some(true)), "{tag}: {row}");
        let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(TWELVE))).await;
        assert_eq!((status, completion["model"].as_str()), (StatusCode::OK, Some(TWELVE)), "{tag}: {completion}");
        let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(DEFAULT_27B))).await;
        assert_eq!((status, completion["model"].as_str()), (StatusCode::OK, Some(default_served)), "{tag}: {completion}");
        assert_eq!(loader.loads(), [TWELVE, default_served], "{tag}");
    }
}

/// Spec #701 (GitHub #706, ADR 0064, ADR 0098): on a 12 GB card of each
/// generation, an RTX 50, an RTX 30 and an RTX 40, a request naming the
/// uncensored variant's id switches to its 12 GB build, whose artifact is on
/// disk, never to the 32 GB entry's or the 16 GB build's, and is served
/// under the build's own id; once it is loaded a request naming the id is
/// served by it, lane tag and all, with no switch. An explicit switch by the
/// id resolves it the same way, `to` naming the build, and the build can be
/// named by its own id too.
#[tokio::test]
async fn on_a_12gb_card_the_uncensored_variants_id_is_served_by_its_12gb_build() {
    for (card, tag) in twelve_gb_cards() {
        let loader = MockLoader::new();
        let server = server_on(&loader, TWELVE, card, &format!("12-abliterated-{tag}"));
        let app = server.app();
        let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(ABLITERATED))).await;
        assert_eq!((status, completion["model"].as_str()), (StatusCode::OK, Some(ABLITERATED_12G)), "{tag}: {completion}");
        assert_eq!(loader.loads(), [ABLITERATED_12G], "{tag}");
        assert_eq!(loader.prepared_artifacts(), [artifact_of(&server, ABLITERATED_12G)], "{tag}: the 12 GB build's artifact, not the 32 GB entry's or the 16 GB build's");
        let (status, answered) = send(&app, Method::POST, "/v1/responses", Some(response_body(&format!("{ABLITERATED}@agent")))).await;
        assert_eq!((status, answered["model"].as_str()), (StatusCode::OK, Some(ABLITERATED_12G)), "{tag}: {answered}");
        assert_eq!(loader.loads(), [ABLITERATED_12G], "{tag}: served by the loaded build, no switch");

        let (status, _) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": TWELVE }))).await;
        assert_eq!(status, StatusCode::ACCEPTED, "{tag}");
        assert_eq!(until_serving(&app).await["data"][0]["id"], TWELVE, "{tag}");
        let (status, accepted) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": ABLITERATED }))).await;
        assert_eq!((status, accepted["to"].as_str()), (StatusCode::ACCEPTED, Some(ABLITERATED_12G)), "{tag}: {accepted}");
        assert_eq!(until_serving(&app).await["data"][0]["id"], ABLITERATED_12G, "{tag}");

        // Named by its own id, by a request.
        let (status, _) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": TWELVE }))).await;
        assert_eq!(status, StatusCode::ACCEPTED, "{tag}");
        until_serving(&app).await;
        let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(ABLITERATED_12G))).await;
        assert_eq!((status, completion["model"].as_str()), (StatusCode::OK, Some(ABLITERATED_12G)), "{tag}: {completion}");
        assert_eq!(loader.loads(), [ABLITERATED_12G, TWELVE, ABLITERATED_12G, TWELVE, ABLITERATED_12G], "{tag}");
    }
}

/// Spec #701 (GitHub #706): on a 12 GB card the switch to the uncensored
/// variant's 12 GB build needs its artifact on disk. Without it, a request
/// and a switch naming `qwen3.8-27b-abliterated` are refused before anything
/// stops, naming the build, never served by the 16 GB build or the 32 GB
/// entry, which this card cannot load.
#[tokio::test]
async fn on_a_12gb_card_the_switch_to_the_uncensored_variants_12gb_build_needs_its_artifact_on_disk() {
    for (card, tag) in twelve_gb_cards() {
        let loader = MockLoader::new();
        let server = server_on(&loader, TWELVE, card, &format!("12-abliterated-absent-{tag}"));
        std::fs::remove_file(artifact_of(&server, ABLITERATED_12G)).unwrap();
        let app = server.app();
        let (status, refused) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(ABLITERATED))).await;
        assert_eq!((status, refused["error"]["code"].as_str()), (StatusCode::NOT_FOUND, Some("model_not_found")), "{tag}: {refused}");
        assert!(refused["error"]["message"].as_str().unwrap().contains(ABLITERATED_12G), "{tag}: {refused}");
        let (status, refused) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": ABLITERATED }))).await;
        assert_eq!((status, refused["error"]["code"].as_str()), (StatusCode::NOT_FOUND, Some("model_not_found")), "{tag}: {refused}");
        assert!(refused["error"]["message"].as_str().unwrap().contains(ABLITERATED_12G), "{tag}: {refused}");
        still_serving(&app, &server, &loader, TWELVE).await;
    }
}

/// Spec #701 (GitHub #706, ADR 0098): on every card above the 12 GB class
/// nothing changes for the uncensored variant: its id is served by the 16 GB
/// build on a 16 or 24 GB card and on an RTX 3090 or 4090, and by its own
/// entry on an RTX 5090, an RTX PRO 6000 and a card of no known class. The
/// 12 GB build loads there by its own id, available and switchable on the
/// catalog's list.
#[tokio::test]
async fn on_a_larger_card_the_uncensored_variants_12gb_build_loads_by_its_own_id_and_its_id_is_served_as_before() {
    for (card, tag, served) in [
        (sixteen(), "16", ABLITERATED_16G),
        (twenty_four(), "24", ABLITERATED_16G),
        (Some(rtx_3090()), "3090", ABLITERATED_16G),
        (Some(rtx_4090()), "4090", ABLITERATED_16G),
        (Some(rtx_5090()), "5090", ABLITERATED),
        (rtx_pro_6000(), "96", ABLITERATED),
        (None, "unknown", ABLITERATED),
    ] {
        let loader = MockLoader::new();
        let server = server_on(&loader, "mock-a", card, &format!("12-abliterated-larger-{tag}"));
        let app = server.app();
        let (_, catalog) = send(&app, Method::GET, "/v1/models/catalog", None).await;
        let row = catalog["data"].as_array().unwrap().iter().find(|row| row["id"] == ABLITERATED_12G).cloned().unwrap();
        assert_eq!((row["available"].as_bool(), row.get("reason"), row["switchable"].as_bool()), (Some(true), None, Some(true)), "{tag}: {row}");
        let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(ABLITERATED_12G))).await;
        assert_eq!((status, completion["model"].as_str()), (StatusCode::OK, Some(ABLITERATED_12G)), "{tag}: {completion}");
        let (status, completion) = send(&app, Method::POST, "/v1/chat/completions", Some(chat(ABLITERATED))).await;
        assert_eq!((status, completion["model"].as_str()), (StatusCode::OK, Some(served)), "{tag}: {completion}");
        assert_eq!(loader.prepared_artifacts(), [artifact_of(&server, ABLITERATED_12G), artifact_of(&server, served)], "{tag}");
        let (status, accepted) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": ABLITERATED_12G }))).await;
        assert_eq!((status, accepted["to"].as_str()), (StatusCode::ACCEPTED, Some(ABLITERATED_12G)), "{tag}: {accepted}");
        assert_eq!(until_serving(&app).await["data"][0]["id"], ABLITERATED_12G, "{tag}");
        let (status, accepted) = send(&app, Method::POST, "/v1/models/switch", Some(json!({ "model": ABLITERATED }))).await;
        assert_eq!((status, accepted["to"].as_str()), (StatusCode::ACCEPTED, Some(served)), "{tag}: {accepted}");
        assert_eq!(until_serving(&app).await["data"][0]["id"], served, "{tag}");
        assert_eq!(loader.loads(), [ABLITERATED_12G, served, ABLITERATED_12G, served], "{tag}");
    }
}

/// Spec #701 (GitHub #706), ADR 0064: on a 12 GB card of each generation
/// `GET /v1/models` lists the uncensored variant's 12 GB build as available,
/// and marks its 32 GB entry unavailable with the reason, naming the build
/// that serves a request for its id here, and its 16 GB build unavailable,
/// naming its class and the card's, no entry serving it;
/// `GET /v1/models/catalog` says the same of their rows, neither of the two
/// switchable.
#[tokio::test]
async fn on_a_12gb_card_the_model_lists_name_the_build_that_serves_the_uncensored_variant() {
    for (card, tag) in twelve_gb_cards() {
        let loader = MockLoader::new();
        let server = server_on(&loader, TWELVE, card, &format!("12-abliterated-lists-{tag}"));
        let app = server.app();
        let (status, models) = send(&app, Method::GET, "/v1/models", None).await;
        assert_eq!(status, StatusCode::OK);
        let entry = |id: &str| models["data"].as_array().unwrap().iter().find(|entry| entry["id"] == id).cloned().unwrap_or_else(|| panic!("{id} listed: {models}"));
        assert_eq!((entry(ABLITERATED_12G)["available"].as_bool(), entry(ABLITERATED_12G).get("reason")), (Some(true), None), "{tag}: {models}");
        assert_eq!(entry(ABLITERATED)["available"], false, "{tag}: {models}");
        let reason = entry(ABLITERATED)["reason"].as_str().unwrap().to_owned();
        assert!(reason.starts_with(&format!("{ABLITERATED} needs")) && reason.contains("32 GB"), "{tag}: {reason}");
        assert!(reason.ends_with(&format!("of the 12 GB class; a request naming it is served by {ABLITERATED_12G}")), "{tag}: {reason}");
        assert_eq!(entry(ABLITERATED_16G)["available"], false, "{tag}: {models}");
        assert_eq!(
            entry(ABLITERATED_16G)["reason"],
            format!("{ABLITERATED_16G} needs a 16 GB card or larger (its catalog entry's card_class), and this card is of the 12 GB class"),
            "{tag}"
        );

        let (status, catalog) = send(&app, Method::GET, "/v1/models/catalog", None).await;
        assert_eq!(status, StatusCode::OK);
        let row = |id: &str| catalog["data"].as_array().unwrap().iter().find(|row| row["id"] == id).cloned().unwrap();
        assert_eq!((row(ABLITERATED_12G)["available"].as_bool(), row(ABLITERATED_12G)["switchable"].as_bool()), (Some(true), Some(true)), "{tag}: {catalog}");
        for id in [ABLITERATED, ABLITERATED_16G] {
            assert_eq!((row(id)["available"].as_bool(), row(id)["switchable"].as_bool()), (Some(false), Some(false)), "{tag}: {catalog}");
        }
        assert!(row(ABLITERATED)["reason"].as_str().unwrap().ends_with(&format!("served by {ABLITERATED_12G}")), "{tag}: {catalog}");
        assert!(!row(ABLITERATED_16G)["reason"].as_str().unwrap().contains("served by"), "{tag}: {catalog}");
    }
}
