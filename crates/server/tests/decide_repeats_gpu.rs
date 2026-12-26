//! GitHub #1032: a decision asked again answers the same, to the last bit,
//! with the host's retained slots on, whatever the server kept in between.
//!
//! The twin set (`fixtures/twins/`, over texts and images, every kind asked),
//! a `choice` over arrays of one page to twenty, six questions of six lengths
//! over one of those arrays, a `locate` over it, and every kind over a picture
//! of 4,000 tokens, asked of the 27B and of
//! both served Qwen4-35B-A3B files, each loaded the way `main` loads it
//! (`load::prepare_model` then `load::load_model`) under `--profile rtx5090`:
//! once with nothing kept, then again over what the requests before left.
//! Every answer of the second pass is the first one's JSON, its shares
//! included, and the load must have resumed from what it kept, or the pass
//! would have shown nothing.
//!
//! The pictures are asked twice a pass ([`over_pictures`]): with nothing kept,
//! with the state the first ask had the server keep, inside the picture, and
//! then resumed from there, the encoder's output at hand in a request and made
//! again between two pictures its pool has no room for both of. All four
//! readings are the same on Qwen4-35B-A3B, and their times are printed.
//!
//! Then once more of a load with no slot (not the NVFP4 file, for the quick
//! tier's time), which reads every prompt whole: the same answers again, on
//! the 27B for the prompts of [`WHOLE_ON_THE_27B`] tokens or fewer. A longer
//! one's answer there moves with where its cut falls: a chunk of the 27B's
//! reads its own keys as it computed them and those more than 512 before it
//! from the KV codec, where one of Qwen4-35B-A3B's reads each as the row's
//! position has it (GitHub #891).
//!
//! That is why **no question over a picture, a twin's small one included, is
//! promised to repeat on the 27B** (`ModelFamily::prompt_keys_by_chunk`): it is
//! held to no cuts, its answers that move are printed, and what is held is that
//! none resumed inside a large picture ([`resumed_inside`]).
//!
//! What cuts a prompt is held on the CPU
//! (`crates/core/tests/core_cpu/question_cuts.rs`), and that a cut there moves
//! no bit on the leaf alone by `crates/core/tests/qwen4_resumed_prompt_gpu.rs`,
//! which no profile runs; this is the two together, on the served route. On
//! 2026-12-25, before the cuts were held, 32 of 80 twins moved between two
//! passes on the NVFP4 file and 32 on the trellis one
//! (`docs/findings/2026-12-25-a-qwen4-35b-a3b-prompt-cut-under-64-rows-from-its-end-reads-otherwise.md`).
//!
//! Machine-local: CI has neither the models' files nor a card. Explicit GPU
//! profile (ADR 0006): a missing artifact or GPU is a skip outside it, a
//! failure under it.

#![cfg(feature = "cuda")]

use std::path::PathBuf;
use std::time::{Duration, Instant};

use axum::body::{Body, to_bytes};
use axum::http::Request;
use ignis_bench::decisions::sets;
use ignis_bench::decisions::{request_body, Setting, NO_EFFORT};
use ignis_core::compute::ModelFamily;
use ignis_core::gpu_profile;
use serde_json::Value as JsonValue;
use tower::ServiceExt;

#[path = "support/decide_arms.rs"]
mod decide_arms;
#[path = "support/media.rs"]
mod media;

/// A prompt of this many tokens the 27B reads in the same bits however it is
/// cut: its attention splits a row's keys from 481 on, by the chunk's width
/// (`pick_splits` in `kernel/src/hq_prompt_attention.cu`), and a cut past the
/// codec's 544 exact keys leaves some it reads otherwise.
const WHOLE_ON_THE_27B: u64 = 480;

/// `n` records, as `/v1/decide` takes them in a `state`.
fn records(n: usize) -> String {
    let names = ["Ana", "Bo", "Cy", "Dana", "Eli", "Finn", "Gus", "Hana", "Ivo", "Jun", "Kai"];
    let teams = ["red", "blue", "green"];
    let items: Vec<String> = (0..n)
        .map(|i| format!(r#"{{"id":{},"name":"{} {i}","team":"{}"}}"#, i + 1, names[i * 7 % names.len()], teams[i * i % 3]))
        .collect();
    format!("[{}]", items.join(","))
}

/// The requests, in the order each pass asks them; the `locate` is the last,
/// which a load without slots is not asked.
fn asks() -> Vec<(String, String)> {
    let mut asks = Vec::new();
    for item in sets::twins(&sets::default_fixtures()).expect("the twin set") {
        asks.push((item.id.clone(), request_body(&item, Setting::Hidden, NO_EFFORT, false)));
    }
    let team = |of: usize| {
        format!(
            r#"{{"type":"choice","instructions":"Which team is the person with id {of} in?","criteria":{{"red":"the red team","blue":"the blue team","green":"the green team"}}}}"#
        )
    };
    for n in [3, 8, 20, 60] {
        for of in [1, n / 2 + 1, n] {
            asks.push((format!("{n} records, id {of}"), format!(r#"{{"state":{},"questions":{{"q":{}}}}}"#, records(n), team(of))));
        }
    }
    // Together, so what one leaves is claimed by the ones beside it.
    let together: Vec<String> = [0, 5, 15, 30, 60, 110]
        .iter()
        .enumerate()
        .map(|(n, &words)| {
            let more = "Read every record before you answer. ".repeat(words / 5);
            format!(r#""q{n}":{{"type":"noul","instructions":"{more}Is anyone in team red?"}}"#)
        })
        .collect();
    asks.push(("six together".into(), format!(r#"{{"state":{},"questions":{{{}}}}}"#, records(20), together.join(","))));
    asks.push((
        "a locate".into(),
        format!(r#"{{"state":{},"questions":{{"q":{{"type":"locate","kind":"records","instructions":"the person with id 17"}}}}}}"#, records(60)),
    ));
    asks
}

/// A picture of 2,560 by 1,600 pixels, 4,000 tokens, as a content part:
/// squares of three colours over a graded ground, `seed` moving them.
fn picture(seed: usize) -> String {
    let (width, height, side) = (2560, 1600, 200);
    let mut pixels: Vec<u8> = (0..height)
        .flat_map(|y| (0..width).flat_map(move |x| [235 - (x / 40) as u8, 235 - (y / 40) as u8, 200 + ((x + y) / 100) as u8]))
        .collect();
    for n in 0..11 {
        let (left, top) = ((n * 7 + seed) % 12 * 210 + 5, (n * 5 + seed * 3) % 7 * 225 + 5);
        for y in top..top + side {
            for x in left..left + side {
                pixels[3 * (y * width + x)..][..3].copy_from_slice(&[[200, 30, 30], [30, 60, 200], [20, 140, 60]][n * n % 3]);
            }
        }
    }
    let mut png = Vec::new();
    let mut encoder = png::Encoder::new(&mut png, width as u32, height as u32);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.write_header().unwrap().write_image_data(&pixels).unwrap();
    format!(r#"{{"type":"image_url","image_url":{{"url":"{}"}}}}"#, media::data_uri(&png))
}

/// What begins the name of a request over a picture of 4,000 tokens.
const LARGE: &str = "a large picture";

/// Whether `resumed` of the `tokens` of a request over a large picture, summed
/// over its questions, end inside it. What comes before the picture is under an
/// eighth of any of those prompts; a state kept inside one leaves the width of
/// the GDN's prefill kernels to read, 64 tokens, and one at the generation
/// opener fewer.
fn resumed_inside(resumed: u64, tokens: u64) -> bool {
    resumed * 8 >= tokens && tokens - resumed >= 64
}

/// Every kind over one large picture, short questions beside a long one, then
/// a question over another, which takes the first one's place in the encoder's
/// pool, and one over two pictures. All of them twice, in that order. The
/// long question ends under two widths past the picture, where the prompt's
/// one kept state is inside it.
fn over_pictures() -> Vec<(String, String)> {
    let (one, other) = (picture(0), picture(5));
    let small = format!(r#"{{"type":"image_url","image_url":{{"url":"{}"}}}}"#, media::data_uri(&media::png(640, 480)));
    let ask = |what: &str, state: &str, questions: &str| {
        (format!("{LARGE}, {what}"), format!(r#"{{"state":[{state}],"questions":{{{questions}}}}}"#))
    };
    let red = r#""q":{"type":"noul","instructions":"Is any square red?"}"#;
    let long = "Look at every square before you answer. ".repeat(4);
    let asks = [
        ask("a noul", &one, red),
        ask("a choice", &one, r#""q":{"type":"choice","instructions":"Which colour has the most squares?","criteria":{"red":null,"blue":null,"green":null}}"#),
        ask("a number", &one, r#""q":{"type":"number","instructions":"How many squares are there?"}"#),
        ask("a scalar", &one, r#""q":{"type":"scalar","instructions":"How much of the picture do the squares cover?"}"#),
        ask("a point", &one, r#""q":{"type":"point","instructions":"the red square nearest the top"}"#),
        ask(
            "four together",
            &one,
            &format!(
                r#""a":{{"type":"noul","instructions":"{long}Do two squares touch?"}},"b":{{"type":"noul","instructions":"Is any square blue?"}},"c":{{"type":"noul","instructions":"Yellow?"}},"d":{{"type":"noul","instructions":"Is the ground darker at the right than at the left?"}}"#
            ),
        ),
        ask("another one", &other, red),
        ask("and a small one", &format!("{one},{small}"), red),
    ];
    [&asks[..], &asks[..]].concat()
}

/// Send `body`: the status, and the answer as text.
async fn send(app: &axum::Router, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let request = Request::builder().method(method).uri(path).header("content-type", "application/json");
    let request = request.body(body.map_or_else(Body::empty, |body| Body::from(body.to_owned()))).expect("a well-formed request");
    let response = app.clone().oneshot(request).await.expect("the router answers");
    let status = response.status().as_u16();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.expect("a body");
    (status, String::from_utf8(bytes.to_vec()).expect("utf-8"))
}

/// The prompt tokens the load resumed from kept or live state, so far.
async fn reused(metrics: &axum::Router) -> u64 {
    let (_, text) = send(metrics, "GET", "/metrics", None).await;
    text.lines()
        .filter(|line| line.starts_with("ignis_prefix_reused_tokens_total") || line.starts_with("ignis_retained_reused_tokens_total"))
        .filter_map(|line| line.rsplit(' ').next()?.parse::<f64>().ok())
        .sum::<f64>() as u64
}

/// What a load answered: each pass's answers, and the tokens it resumed from
/// kept or live state in each.
struct Passes {
    answers: Vec<Vec<JsonValue>>,
    /// Each request's prompt tokens, all its questions' together.
    tokens: Vec<u64>,
    /// Each pass's requests' milliseconds, and the tokens each resumed from:
    /// printed over the pictures.
    asked: Vec<Vec<(f64, u64)>>,
    resumed: Vec<u64>,
}

/// `family`'s file at `path` under the RTX 5090's profile and `slots` more
/// options, asked `asks` in order, `passes` times over; `None` where the
/// profile allows a skip.
async fn answers(family: ModelFamily, path: &PathBuf, slots: &[&str], asks: &[(String, String)], passes: usize) -> Option<Passes> {
    if !path.exists() && gpu_profile::skip_or_fail(&format!("artifact absent: {}", path.display())) {
        return None;
    }
    // The arena is smaller than the default, which this set does not fill. The
    // context is named: one fitted to the free memory differs from load to
    // load, and the 27B's rope factor, so every answer, follows it. The
    // vision envelope, so the encoder's pool, holds one large picture.
    let args: Vec<String> =
        ["--profile", "rtx5090", "--reuse-kv-host-pool-bytes", "512M", "--model-idle-unload", "0", "--model-loop-guard", "off"]
            .iter()
            .chain(&["--model-max-context", "262144", "--vision-max-tokens", "6000"])
            .chain(slots)
            .map(|flag| flag.to_string())
            .collect();
    let ignis_server::config::ConfigOutcome::Config(config) =
        ignis_server::config::resolve(&args, |_| None).expect("the options resolve")
    else {
        unreachable!("flags without --help are a config")
    };
    let config = config.for_family(family).expect("the family's options");
    let config = ignis_server::config::Config { model: family.model_id().to_owned(), model_named: true, ..config };
    let loaded = match ignis_server::load::prepare_model(&config, path).and_then(ignis_server::load::load_model) {
        Ok(loaded) => loaded,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load {}: {e}", path.display()));
            return None;
        }
    };
    let server = ignis_server::Server::from_active(loaded.model.clone())
        .with_metrics()
        .with_request_timeout(Duration::from_secs(180));
    let (app, metrics) = (server.app(), server.metrics_app().expect("metrics are on"));
    let mut out = Passes { answers: Vec::new(), tokens: Vec::new(), asked: Vec::new(), resumed: Vec::new() };
    for _ in 0..passes {
        let (mut answers, mut each) = (Vec::new(), Vec::new());
        out.tokens.clear();
        for (name, body) in asks {
            let before = reused(&metrics).await;
            let began = Instant::now();
            let (status, text) = send(&app, "POST", "/v1/decide", Some(body)).await;
            let ms = began.elapsed().as_secs_f64() * 1000.0;
            each.push((ms, reused(&metrics).await - before));
            assert_eq!(status, 200, "{family:?}, {name}: {text}");
            let answer: JsonValue = serde_json::from_str(&text).expect("JSON");
            answers.push(answer["answers"].clone());
            out.tokens.push(answer["usage"]["input_tokens"].as_u64().expect("the prompt's tokens"));
        }
        out.answers.push(answers);
        out.resumed.push(each.iter().map(|&(_, resumed)| resumed).sum());
        out.asked.push(each);
    }
    drop((app, metrics, server));
    loaded.model.shut_down();
    Some(out)
}

/// The answers of `again` in other bits than `first`'s, by request.
fn moved(asks: &[(String, String)], first: &[JsonValue], again: &[JsonValue]) -> Vec<String> {
    asks.iter()
        .zip(first.iter().zip(again))
        .filter(|(_, (first, again))| first != again)
        .map(|((name, _), (first, again))| format!("{name}:\n  {first}\n  {again}"))
        .collect()
}

/// Every request asked twice of one load with its slots, then, where
/// `whole_up_to` names a length, once of one with none, which reads each
/// prompt whole: held for a prompt of that many tokens or fewer. None over a
/// picture is held where `family` reads a key by its chunk.
async fn answers_the_same_every_time(family: ModelFamily, path: PathBuf, what: &str, whole_up_to: Option<u64>) {
    let mut asks = asks();
    // The `locate` stays the last.
    let pictures = asks.len() - 1;
    let over_pictures = over_pictures();
    let twice = over_pictures.len() / 2;
    asks.splice(pictures..pictures, over_pictures);
    let Some(kept) = answers(family, &path, &[], &asks, 2).await else { return };
    let resumed = &kept.resumed;
    let promised = |(_, body): &(String, String)| !(family.prompt_keys_by_chunk() && body.contains(r#""image_url""#));
    let again = moved(&asks, &kept.answers[0], &kept.answers[1]);
    println!("{what}: {} requests a pass, tokens resumed in each {resumed:?}, moved in the second {}", asks.len(), again.len());
    // A request over a picture, `n` of them in: asked twice in each pass.
    let over = |pass: usize, time: usize| -> Vec<JsonValue> { kept.answers[pass][pictures + time * twice..][..twice].to_vec() };
    let large = &asks[pictures..][..twice];
    let first = moved(large, &over(0, 0), &over(0, 1));
    println!("{what}: over pictures, moved between the first reading and the second {} of {twice}", first.len());
    for (n, (name, _)) in large.iter().enumerate() {
        let readings = [(0, 0), (0, 1), (1, 0), (1, 1)].map(|(pass, time)| {
            let (ms, resumed) = kept.asked[pass][pictures + time * twice + n];
            format!("{ms:.0} ms from {resumed}")
        });
        println!("{what}: {name}: {}", readings.join(", "));
    }
    assert!(resumed[1] > resumed[0], "{what}: the second pass resumes from what the first left: {resumed:?}");
    let passes = |held: bool| -> Vec<String> {
        let of = |pass: usize| -> (Vec<(String, String)>, Vec<JsonValue>) {
            asks.iter().cloned().zip(kept.answers[pass].iter().cloned()).filter(|(ask, _)| promised(ask) == held).unzip()
        };
        moved(&of(0).0, &of(0).1, &of(1).1)
    };
    let within: Vec<String> = first.into_iter().chain(moved(large, &over(1, 0), &over(1, 1))).collect();
    if large.iter().all(promised) {
        assert!(within.is_empty(), "{what}: answers moved within a pass:\n{}", within.join("\n"));
    } else {
        println!("{what}: moved over pictures, not held:\n{}", passes(false).into_iter().chain(within).collect::<Vec<_>>().join("\n"));
        for (n, (name, _)) in large.iter().enumerate() {
            for (pass, time) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let at = pictures + time * twice + n;
                let (resumed, tokens) = (kept.asked[pass][at].1, kept.tokens[at]);
                assert!(!resumed_inside(resumed, tokens), "{what}: {name} resumed inside its picture, from {resumed} of {tokens} tokens");
            }
        }
    }
    let again = passes(true);
    assert!(again.is_empty(), "{what}: answers moved between passes:\n{}", again.join("\n"));

    let Some(whole_up_to) = whole_up_to else { return };
    // A `locate` over records is refused without slots, and its rows are read
    // over a baseline's kept prefix: it is held between the passes alone.
    let whole: Vec<(String, String)> = asks.iter().filter(|(name, _)| name != "a locate").cloned().collect();
    let Some(alone) = answers(family, &path, &["--reuse-retained-host", "0"], &whole, 1).await else { return };
    let held: Vec<usize> = (0..whole.len()).filter(|&n| kept.tokens[n] <= whole_up_to && promised(&whole[n])).collect();
    let of = |answers: &[JsonValue]| -> Vec<JsonValue> { held.iter().map(|&n| answers[n].clone()).collect() };
    let held_asks: Vec<(String, String)> = held.iter().map(|&n| whole[n].clone()).collect();
    let slots = moved(&held_asks, &of(&kept.answers[0]), &of(&alone.answers[0]));
    println!(
        "{what}: moved without the slots {} of {} held, {} of {} in all",
        slots.len(),
        held.len(),
        moved(&whole, &kept.answers[0], &alone.answers[0]).len(),
        whole.len(),
    );
    assert!(slots.is_empty(), "{what}: answers moved without the slots:\n{}", slots.join("\n"));
}

#[tokio::test]
#[ignore = "GPU profile only: the 27B's file, and the card exclusively"]
async fn the_27b_answers_a_decision_asked_again_in_the_same_bits() {
    answers_the_same_every_time(ModelFamily::Qwen38_27b, decide_arms::artifact(), "27b", Some(WHOLE_ON_THE_27B)).await;
}

#[tokio::test]
#[ignore = "GPU profile only: Qwen4-35B-A3B's served trellis file, and the card exclusively"]
async fn qwen4s_trellis_file_answers_a_decision_asked_again_in_the_same_bits() {
    let path = ignis_core::flash_next::qwen4_nvfp4_dir().join("qwen4_35b_a3b.ignis");
    answers_the_same_every_time(ModelFamily::Qwen4_35bA3b, path, "qwen4/trellis", Some(u64::MAX)).await;
}

#[tokio::test]
#[ignore = "GPU profile only: Qwen4-35B-A3B's NVFP4 file, and the card exclusively"]
async fn qwen4s_nvfp4_file_answers_a_decision_asked_again_in_the_same_bits() {
    let path = ignis_core::flash_next::qwen4_nvfp4_dir().join(ignis_artifact::packer::QWEN4_35B_A3B_NVFP4_ARTIFACT_FILE_NAME);
    answers_the_same_every_time(ModelFamily::Qwen4_35bA3b, path, "qwen4/nvfp4", None).await;
}
