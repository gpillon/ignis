//! GitHub #858 (spec #853, ADR 0107, ADR 0087): where the expert staging ring
//! shrank to two layers of the projections outside the fixed part, a prompt
//! and an image are served as a load that holds every expert serves them, and
//! an image is shrunk only where the item bound says so.
//!
//! Qwen4-35B-A3B's trellis file under `--profile rtx5090`, vision on as the
//! profile gives it (`host`), its context named at 65,536 tokens so that
//! neither start lowers it, through the production load path and `POST
//! /v1/chat/completions`, the `ignis.runtime.flash_next_plan` event read off
//! a sink this binary installs:
//!
//! - **Device-only** on the card's own budget: every expert in VRAM, no ring,
//!   the item bound what the prefill scratch alone holds.
//! - **Offloaded** under a VRAM budget of 15 GiB, a 16 GB card's, its solo
//!   width pinned at the device-only load's 2,048-token chunk (`auto` would
//!   widen it to 4,096 there, GitHub #935), so both loads read at one width:
//!   the cache split by the profile's 4 GiB LRU into a fixed part and the LRU, the ring
//!   (`prefill_staging_bytes`) two layers of the projections outside the
//!   fixed part, above 0 and below two whole layers (606,601,216 bytes), and
//!   the item bound at least the device-only one's: the ring adds room to the
//!   scratch's, it never takes any.
//!
//! - **On the solo read's loan** (GitHub #934): the same budget with the solo
//!   width named at 8,192, on the loan, whose item bound is the one at that
//!   width's scratch, above the pinned load's: the large canary, too large
//!   for the scratch at the chunk and the ring, takes the loan to encode and
//!   is answered.
//!
//! On both, greedy, thinking off, the loop guard off: a text prompt and a
//! 448 x 448 canary (196 merged tokens, below either bound) give the same
//! answers and prompt tokens; the canary scaled to 4096 x 4096 (16,384 merged
//! tokens) is shrunk on each to its own bound and no further, read off the
//! prompt's tokens, and answered; where the two bounds are one, the two
//! answers and prompt tokens are one too.
//!
//! Machine-local: the directory `IGNIS_QWEN4_DIR` names, with the trellis
//! artifact and its vision companion. Run under `scripts/gpu-profile.ps1`
//! only (`IGNIS_GPU_PROFILE=1`): the card exclusively, and about 12 GiB of
//! host RAM for the expert pool and the tower.

#![cfg(feature = "cuda")]

use std::sync::{Arc, OnceLock};
use std::time::Duration;

use ignis_artifact::packer::QWEN4_35B_A3B_ARTIFACT_FILE_NAME;
use ignis_core::compute::ModelFamily;
use ignis_core::gpu_profile;
use serde_json::{json, Value};

#[path = "support/mod.rs"]
mod support;

use support::live_server::SwitchingLiveServer;
use support::media::data_uri;
use support::vision_canary::fixture_dir;

const FAMILY: ModelFamily = ModelFamily::Qwen4_35bA3b;
const CONTEXT: &str = "65536";
/// A 16 GB card's budget, simulated on the RTX 5090.
const BUDGET: &str = "15G";
/// Two whole layers of Qwen4-35B-A3B's projections: the ring before #858.
const WHOLE_RING: u64 = 606_601_216;
/// The canary's side in pixels, and its merged tokens (one per 32 x 32).
const CANARY_SIDE: u32 = 448;
const CANARY_TOKENS: u64 = 196;
const LARGE_SIDE: u32 = 4096;
/// Both loads' prefill chunk under `rtx5090`, the offloaded one's solo width pinned to it.
const CHUNK: &str = "2048";
const QUESTION: &str = "What number is shown in the image? Answer with the number only.";

fn events() -> &'static Arc<ignis_logging::MemorySink> {
    static SINK: OnceLock<Arc<ignis_logging::MemorySink>> = OnceLock::new();
    SINK.get_or_init(|| {
        use tracing_subscriber::layer::SubscriberExt;
        let sink = Arc::new(ignis_logging::MemorySink::new());
        let subscriber = tracing_subscriber::registry()
            .with(ignis_logging::JsonLayer::new(sink.clone()))
            .with(tracing_subscriber::fmt::layer());
        tracing::subscriber::set_global_default(subscriber).expect("this binary's only subscriber");
        sink
    })
}

/// The last `ignis.runtime.flash_next_plan` event, its fields flattened.
fn last_plan() -> Value {
    last_event("ignis.runtime.flash_next_plan")
}

/// The last `name` event, its fields flattened.
fn last_event(name: &str) -> Value {
    let line = events()
        .lines()
        .into_iter()
        .rev()
        .find(|line| line.contains(name))
        .unwrap_or_else(|| panic!("the start logged no {name}"));
    let event: Value = serde_json::from_str(&line).expect("json");
    let mut fields = event.get("attributes").cloned().unwrap_or_else(|| json!({}));
    for (key, value) in event.as_object().expect("an object") {
        fields.as_object_mut().expect("an object").entry(key.clone()).or_insert(value.clone());
    }
    fields
}

fn field(plan: &Value, name: &str) -> u64 {
    plan[name].as_u64().unwrap_or_else(|| panic!("no `{name}` in {plan}"))
}

/// `main`'s options under `--profile rtx5090` at [`CONTEXT`], with `extra`.
fn options(extra: &[&str]) -> ignis_server::config::Config {
    let context = support::scoped_flag(FAMILY, "model-max-context");
    let mut args: Vec<String> = [
        "--profile",
        "rtx5090",
        context.as_str(),
        CONTEXT,
        "--reuse-retained-host",
        "0",
        "--model-idle-unload",
        "0",
        "--model-loop-guard",
        "off",
    ]
    .map(String::from)
    .to_vec();
    args.extend(extra.iter().map(|flag| flag.to_string()));
    match ignis_server::config::resolve(&args, |_| None).expect("the options resolve") {
        ignis_server::config::ConfigOutcome::Config(config) => config,
        _ => unreachable!("flags without --help are a config"),
    }
}

/// The number canary scaled to `side` x `side`, nearest neighbour, as a PNG.
fn canary_at(side: u32) -> Vec<u8> {
    let bytes = std::fs::read(fixture_dir().join("number.png")).expect("the canary image");
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().expect("a PNG");
    let mut pixels = vec![0; reader.output_buffer_size().expect("a buffer size")];
    let info = reader.next_frame(&mut pixels).expect("its pixels");
    assert_eq!((info.width, info.height), (CANARY_SIDE, CANARY_SIDE), "the canary's size");
    let channels = info.color_type.samples();
    let rgb = |x: u32, y: u32, c: usize| -> u8 {
        let at = (y as usize * info.width as usize + x as usize) * channels;
        if channels < 3 { pixels[at] } else { pixels[at + c] }
    };
    let mut scaled = Vec::with_capacity((side * side * 3) as usize);
    for y in 0..side {
        let sy = y * info.height / side;
        for x in 0..side {
            let sx = x * info.width / side;
            scaled.extend([rgb(sx, sy, 0), rgb(sx, sy, 1), rgb(sx, sy, 2)]);
        }
    }
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, side, side);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.write_header().expect("header").write_image_data(&scaled).expect("pixels");
    }
    out
}

/// The answer and the prompt's tokens of `content`, greedy.
fn ask(runtime: &tokio::runtime::Runtime, url: &str, content: Value) -> (String, u64) {
    let body = json!({
        "model": FAMILY.model_id(),
        "messages": [{ "role": "user", "content": content }],
        "max_tokens": 32,
        "temperature": 0,
        "enable_thinking": false,
    });
    runtime.block_on(async {
        let response = reqwest::Client::new()
            .post(format!("{url}/v1/chat/completions"))
            .header("content-type", "application/json")
            .body(body.to_string())
            .timeout(Duration::from_secs(600))
            .send()
            .await
            .expect("the completion request");
        let status = response.status().as_u16();
        let reply: Value = serde_json::from_str(&response.text().await.expect("body")).expect("json");
        assert_eq!(status, 200, "{reply}");
        let content = reply["choices"][0]["message"]["content"].as_str().expect("an answer").to_owned();
        (content, reply["usage"]["prompt_tokens"].as_u64().expect("prompt tokens"))
    })
}

fn image(png: &[u8]) -> Value {
    json!([
        { "type": "image_url", "image_url": { "url": data_uri(png) } },
        { "type": "text", "text": QUESTION },
    ])
}

/// What one start served: its plan, then the text prompt's, the canary's and
/// the large canary's answers and prompt tokens.
struct Served {
    plan: Value,
    text: (String, u64),
    canary: (String, u64),
    large: (String, u64),
}

fn serve(extra: &[&str], artifact: &str) -> Option<Served> {
    let live = SwitchingLiveServer::start(options(extra), artifact, FAMILY.model_id())?;
    let plan = last_plan();
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().expect("client runtime");
    let text = ask(&runtime, &live.url, json!("What is the capital of Italy? Answer with one word."));
    let canary = ask(&runtime, &live.url, image(&canary_at(CANARY_SIDE)));
    let large = ask(&runtime, &live.url, image(&canary_at(LARGE_SIDE)));
    println!(
        "{extra:?}: ring {} bytes, item bound {}; text {text:?}, canary {canary:?}, large {large:?}",
        field(&plan, "prefill_staging_bytes"),
        field(&plan, "vision_item_max_tokens"),
    );
    Some(Served { plan, text, canary, large })
}

#[test]
#[ignore = "GPU profile only: Qwen4-35B-A3B's trellis file, its vision companion, and the card exclusively"]
fn where_the_ring_shrank_a_prompt_and_an_image_are_served_as_on_a_device_only_load() {
    events();
    let dir = ignis_core::flash_next::qwen4_dir();
    let artifact = dir.join(QWEN4_35B_A3B_ARTIFACT_FILE_NAME);
    for path in [&artifact, &ignis_core::flash_next_vision::companion_in(&dir)] {
        if !path.exists() && gpu_profile::skip_or_fail(&format!("absent: {}", path.display())) {
            return;
        }
    }
    let artifact = artifact.to_string_lossy().into_owned();
    let Some(device) = serve(&[], &artifact) else { return };
    if device.plan["kv_pool_policy"] != "resident" {
        gpu_profile::skip_or_fail(&format!("the card does not hold every expert: {}", device.plan));
        return;
    }
    let solo = support::scoped_flag(FAMILY, "model-prefill-chunk-solo");
    let Some(offloaded) = serve(&["--vram-budget-bytes", BUDGET, solo.as_str(), CHUNK], &artifact) else { return };
    assert_eq!(offloaded.plan["kv_pool_policy"], "offloaded", "{}", offloaded.plan);

    // The ring: none with every expert on the card; two layers of the
    // projections outside the fixed part where the experts stream.
    let ring = field(&offloaded.plan, "prefill_staging_bytes");
    assert_eq!(field(&device.plan, "prefill_staging_bytes"), 0, "device-only: no ring");
    assert!(field(&offloaded.plan, "expert_fixed_bytes") > 0, "the 4 GiB LRU leaves a fixed part: {}", offloaded.plan);
    assert!(ring > 0 && ring < WHOLE_RING, "a ring below two whole layers: {ring}");

    // The ring adds room to the scratch's, never takes any.
    let bounds = [&device, &offloaded].map(|served| field(&served.plan, "vision_item_max_tokens"));
    assert!(bounds[0] > 0 && bounds[1] >= bounds[0], "item bounds {bounds:?}");

    // Below either bound: the same answers and prompt tokens.
    assert_eq!(offloaded.text, device.text, "the text prompt");
    assert_eq!(offloaded.canary, device.canary, "the 448 x 448 canary");
    assert!(device.canary.0.contains("47"), "the canary's number: {:?}", device.canary);

    // The large canary shrunk to each load's bound and no further: its merged
    // tokens are the largest square of 32 x 32 cells within the bound
    // (`smart_resize`, whose floating-point square root may land a cell short).
    let overhead = device.canary.1 - CANARY_TOKENS;
    for (served, bound) in [&device, &offloaded].into_iter().zip(bounds) {
        let side = (1..=128u64).take_while(|s| s * s <= bound).last().expect("a bound of one cell or more");
        let tokens = served.large.1 - overhead;
        assert!(tokens == side * side || tokens == (side - 1) * (side - 1), "a {bound}-token bound, {tokens} image tokens: {:?}", served.large);
        assert!(served.large.0.contains("47"), "the large canary's number: {:?}", served.large);
    }
    if bounds[0] == bounds[1] {
        assert_eq!(offloaded.large, device.large, "one bound: one image, one answer");
    }

    // GitHub #934: on the loan the bound is the solo width's, above the chunk's, and the large
    // canary shrunk to it takes the loan to encode. 8,192, whose scratch passes the ring's room.
    let Some(lent) = serve(&["--vram-budget-bytes", BUDGET, solo.as_str(), "8192"], &artifact) else { return };
    assert_eq!(lent.plan["kv_pool_policy"], "offloaded", "{}", lent.plan);
    let loan = last_event("ignis.runtime.solo_loan");
    assert_eq!(loan["solo_loan"], "on", "the load runs the solo read's loan: {loan}");
    let bound = field(&lent.plan, "vision_item_max_tokens");
    assert!(bound > bounds[1], "the loan's item bound {bound}, the chunk's {}: the solo width's scratch", bounds[1]);
    let side = (1..=128u64).take_while(|s| s * s <= bound).last().expect("a bound of one cell or more");
    let tokens = lent.large.1 - (lent.canary.1 - CANARY_TOKENS);
    assert!(tokens == side * side || tokens == (side - 1) * (side - 1), "a {bound}-token bound, {tokens} image tokens: {:?}", lent.large);
    assert!(tokens > bounds[1], "the large canary needs more than the chunk's bound: {tokens}");
    assert!(lent.large.0.contains("47"), "the large canary on the loan: {:?}", lent.large);
    assert_eq!(lent.canary, offloaded.canary, "the small canary, at the chunk on both");
}
