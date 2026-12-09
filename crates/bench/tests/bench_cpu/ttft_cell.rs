//! The G2 measurement instrument end to end (P2-05, GitHub #87): a TTFT
//! cell measured through the *real* HTTP transport (`HttpEndpoint` /
//! reqwest) against the in-process mock engine, then two records turned
//! into a G2 verdict.
//!
//! CPU-only, in-process (ADR 0006: no GPU, no model, no external engine).
//! What the mock gives that a unit test cannot is the wire contract the
//! cold-prefix rule rests on: `stream_options.include_usage` going out, and
//! the trailing usage chunk — `prompt_tokens`, and OpenAI's
//! `prompt_tokens_details.cached_tokens` when the engine served part of the
//! prompt from a prefix cache — coming back.

use crate::common;

use common::{MockEngine, IMAGE_TOKENS};
use ignis_bench::client::{Endpoint, HttpEndpoint, Outcome, Request};
use ignis_bench::g2;
use ignis_bench::trace::RequestClass;
use ignis_bench::ttft::{self, CellSpec, ImageCellSpec, PromptTemplate, Record, TtftConfig};

/// A template whose post-template token count is the content's whitespace
/// word count — exactly how the mock engine counts a prompt's tokens, so a
/// cell that claims N tokens is a cell the mock computes N tokens for.
struct WordTemplate;

impl PromptTemplate for WordTemplate {
    fn encode_user_message(&self, content: &str) -> Result<Vec<u32>, String> {
        Ok(content
            .split_whitespace()
            .map(|w| w.bytes().fold(7u32, |a, b| a.wrapping_mul(131).wrapping_add(b as u32)))
            .collect())
    }
    fn decode(&self, ids: &[u32]) -> Result<String, String> {
        // The filler path never decodes: a placeholder for the seam.
        Ok(ids.iter().map(|id| format!("t{id}")).collect::<Vec<_>>().join(" "))
    }
    /// The words, then the image's tokens as the mock counts them.
    fn encode_user_message_with_image(&self, content: &str, _image: &[u8]) -> Result<Vec<u32>, String> {
        let mut ids = self.encode_user_message(content)?;
        ids.extend(std::iter::repeat_n(151_655, IMAGE_TOKENS as usize));
        Ok(ids)
    }
}

/// A 64x40 RGB PNG.
fn screenshot() -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut out, 64, 40);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let pixels: Vec<u8> = (0..64u32 * 40).flat_map(|i| [i as u8, (i >> 3) as u8, 200]).collect();
        encoder.write_header().unwrap().write_image_data(&pixels).unwrap();
    }
    out
}

fn config(session: &str, label: &str, cells: &[u32], samples: usize) -> TtftConfig {
    TtftConfig {
        cells: cells
            .iter()
            .map(|&prompt_tokens| CellSpec { prompt_tokens, samples })
            .collect(),
        max_tokens: 4,
        label: label.into(),
        profile: format!("{label}-test-profile"),
        artifact: "mock.ninfer".into(),
        session: session.into(),
        corpus: None,
        image: None,
    }
}

fn measure(engine: &MockEngine, cfg: &TtftConfig) -> Record {
    let ep = HttpEndpoint::new(engine.url());
    ttft::measure(
        &ep,
        &WordTemplate,
        engine.state.model().to_string(),
        engine.url().to_string(),
        cfg,
    )
}

/// [`measure`] through [`AtTtft`]: the requests and the mock's answers go
/// over the real HTTP transport, every first token reported at `ttft_ms`.
fn measure_at(engine: &MockEngine, ttft_ms: f64, cfg: &TtftConfig) -> Record {
    let ep = AtTtft { http: HttpEndpoint::new(engine.url()), ttft_ms };
    ttft::measure(&ep, &WordTemplate, engine.state.model().to_string(), engine.url().to_string(), cfg)
}

/// An endpoint that sends through `HttpEndpoint` and reports every first
/// token at `ttft_ms`: what the mock answers, the usage chunk the coldness
/// rule reads among it, comes back as it was, and the time is the one given.
/// Two mocks' wall clocks are no ratio to judge: on a loaded CI box their
/// first tokens came back in 21 and 41 ms, past G2's threshold (GitHub #916).
struct AtTtft {
    http: HttpEndpoint,
    ttft_ms: f64,
}

impl Endpoint for AtTtft {
    fn complete(&self, req: &Request) -> Result<Outcome, String> {
        self.http.complete(req).map(|mut outcome| {
            outcome.ttft_ms = self.ttft_ms;
            outcome
        })
    }
}

#[test]
fn a_cell_measures_cold_samples_of_the_exact_claimed_length() {
    let engine = MockEngine::start();
    let record = measure(&engine, &config("S-cold", "ignis", &[48, 64], 3));

    assert_eq!(record.cells.len(), 2);
    for (cell, expected) in record.cells.iter().zip([48u32, 64]) {
        assert_eq!(cell.prompt_tokens, expected);
        assert_eq!(cell.samples.len(), 3, "three samples after the warmup");
        assert!(cell.warmup_ttft_ms.is_some(), "the warmup is recorded, never counted");
        assert!(
            cell.all_cold(),
            "every sample must be cold: {:?}",
            cell.void_samples()
        );
        for sample in &cell.samples {
            assert_eq!(
                sample.computed_prefill_tokens,
                Some(expected),
                "the engine must report computing the whole prompt"
            );
        }
        // The statistic is the median of the samples, not of the warmup.
        let ttfts: Vec<f64> = cell.samples.iter().map(|s| s.ttft_ms).collect();
        assert_eq!(cell.median_ttft_ms, ttft::median(&ttfts));
    }
    // Identity: everything a later audit needs to know what was measured.
    assert_eq!(record.session, "S-cold");
    assert_eq!(record.label, "ignis");
    assert_eq!(record.engine, engine.state.model());
    assert_eq!(record.artifact, "mock.ninfer");
    assert_eq!(record.profile, "ignis-test-profile");
    assert!(record.date.ends_with('Z'), "an RFC 3339 UTC date: {}", record.date);
}

#[test]
fn every_sample_including_the_warmup_reached_the_engine_with_its_own_prompt() {
    let engine = MockEngine::start();
    let record = measure(&engine, &config("S-distinct", "ignis", &[40], 5));
    assert!(record.cells[0].all_cold());

    // Six prompts on the wire: the warmup plus five samples, each one a
    // distinct string diverging at its very first word.
    let prompts = engine.state.prompts();
    assert_eq!(prompts.len(), 6, "one warmup + five samples");
    for i in 0..prompts.len() {
        for j in (i + 1)..prompts.len() {
            assert_ne!(prompts[i], prompts[j], "prompts {i} and {j} must differ");
            let first = |p: &String| p.split_whitespace().next().unwrap_or("").to_string();
            assert_ne!(
                first(&prompts[i]),
                first(&prompts[j]),
                "prompts {i} and {j} must diverge at the first content token"
            );
        }
    }
}

#[test]
fn a_sample_served_from_a_prefix_cache_is_void_and_fails_its_cell() {
    let engine = MockEngine::start();
    // The engine reports that it computed only 8 of the prompt's tokens —
    // the rest came from its prefix cache. That is not a measurement of
    // prefill, so the samples are void and the cell is unusable.
    engine.state.set_cached_prompt_tokens(Some(32));
    let record = measure(&engine, &config("S-hot", "ignis", &[40], 3));

    let cell = &record.cells[0];
    assert_eq!(cell.void_samples().len(), 3, "every sample is void");
    assert!(!cell.all_cold());
    for sample in &cell.samples {
        assert_eq!(sample.computed_prefill_tokens, Some(8));
        let reason = sample.void_reason.as_deref().expect("a reason");
        assert!(reason.contains("cache"), "{reason}");
    }
}

#[test]
fn an_engine_that_reports_no_usage_cannot_prove_a_cold_prefix() {
    let engine = MockEngine::start();
    let ep = HttpEndpoint::new(engine.url());
    // A cell measured without the trailing usage chunk has no evidence to
    // read back. A TTFT sample always asks for it, so the way to
    // reach this state is an engine that ignores `stream_options` — proved
    // here through the outcome shape the instrument reads.
    let outcome = ep
        .complete(&Request {
            id: "no-usage".into(),
            class: RequestClass::Main,
            prompt: "one two three".into(),
            max_tokens: 2,
            stream: true,
            include_usage: false,
            enable_thinking: Some(false),
            images: Vec::new(),
        })
        .expect("the completion");
    assert_eq!(
        outcome.computed_prefill_tokens(),
        None,
        "no usage chunk means no cold-prefix evidence"
    );
}

#[test]
fn two_live_records_produce_a_g2_verdict() {
    let ours_engine = MockEngine::start();
    let reference_engine = MockEngine::start();
    // Ours answers five times later on the wall clock, as one mock answered
    // twice later than the other on CI; the verdict reads the first tokens
    // the endpoints report (GitHub #916).
    ours_engine.state.set_prefill(std::time::Duration::from_millis(100));
    let session = "S-live";
    let cells = |label: &str| config(session, label, &[40, 64], 3);
    let ours = measure_at(&ours_engine, 30.0, &cells("ignis"));
    let reference = measure_at(&reference_engine, 24.0, &cells("reference"));

    let verdict = g2::check(&ours, &reference).expect("a verdict");
    assert_eq!(verdict.session, session);
    assert_eq!(verdict.cells.len(), 2);
    for cell in &verdict.cells {
        assert_eq!((cell.ours_median_ms, cell.reference_median_ms, cell.ratio), (30.0, 24.0, 1.25), "ours over the reference");
    }
    // 1.25 is within the threshold, so the gate passes, and 40 ms over the
    // same 24 is past it and fails it — the point here is the pipeline, not
    // the number.
    assert!(verdict.passed, "verdict:\n{}", verdict.render());
    let slower = measure_at(&ours_engine, 40.0, &cells("ignis"));
    let verdict = g2::check(&slower, &reference).expect("a verdict");
    assert!(!verdict.passed, "verdict:\n{}", verdict.render());
}

#[test]
fn a_contaminated_record_is_refused_a_verdict_rather_than_failing_one() {
    let ours_engine = MockEngine::start();
    let reference_engine = MockEngine::start();
    let session = "S-contaminated";
    let ours = measure(&ours_engine, &config(session, "ignis", &[40], 3));
    // The reference served part of every prompt from its prefix cache.
    reference_engine.state.set_cached_prompt_tokens(Some(16));
    let reference = measure(&reference_engine, &config(session, "reference", &[40], 3));

    let refusal = g2::check(&ours, &reference).expect_err("must refuse");
    assert!(refusal.0.contains("void sample"), "{refusal}");
}

#[test]
fn an_image_cell_measures_cold_samples_each_sending_its_own_image() {
    let engine = MockEngine::start();
    let question = "What does this screenshot show?";
    let cfg = TtftConfig {
        image: Some(ImageCellSpec { png: screenshot(), question: question.into(), samples: 3 }),
        ..config("S-image", "ignis", &[40], 3)
    };
    let record = measure(&engine, &cfg);

    assert_eq!(record.cells.len(), 2, "the text cell, then the image cell");
    assert!(record.cells[0].image.is_none());
    let cell = &record.cells[1];
    assert!(cell.error.is_none(), "{:?}", cell.error);
    // The nonce, the question's five words and the image's tokens.
    assert_eq!(cell.prompt_tokens, 1 + 5 + IMAGE_TOKENS);
    assert!(cell.all_cold(), "{:?}", cell.void_samples());
    let image = cell.image.as_ref().expect("the image cell names its image");
    assert_eq!((image.width, image.height, image.question.as_str()), (64, 40, question));
    assert_eq!(image.sha256.len(), 64);

    // The text cell's four requests sent no image; the image cell's warmup
    // and three samples each sent one, all different.
    let images = engine.state.images();
    assert_eq!(images.len(), 8);
    assert!(images[..4].iter().all(Vec::is_empty));
    let sent: Vec<&String> = images[4..].iter().map(|urls| {
        assert_eq!(urls.len(), 1);
        &urls[0]
    }).collect();
    for (i, url) in sent.iter().enumerate() {
        assert!(url.starts_with("data:image/png;base64,"), "{url}");
        assert!(sent[i + 1..].iter().all(|other| other != url), "image {i} is sent once");
    }
    assert!(record.render().contains("image 64x40"), "{}", record.render());
    assert_eq!(Record::from_json(&record.to_json().unwrap()).unwrap(), record);
}

/// GitHub #443: a run of a text cell and the image cell numbers the image
/// cell's prompts after the text cell's, so no prompt of one starts with the
/// nonce of a prompt of the other, where both started from nonce 0.
#[test]
fn the_image_cell_takes_the_run_numbers_after_the_text_cells() {
    let engine = MockEngine::start();
    let cfg = TtftConfig {
        image: Some(ImageCellSpec { png: screenshot(), question: "What does this show?".into(), samples: 3 }),
        ..config("S-image-run", "ignis", &[40], 3)
    };
    let record = measure(&engine, &cfg);
    assert!(record.cells.iter().all(|cell| cell.all_cold()), "{}", record.render());

    let prompts = engine.state.prompts();
    assert_eq!(prompts.len(), 8, "four text prompts, then four image prompts");
    let first = |p: &String| p.split_whitespace().next().unwrap_or("").to_string();
    let words: std::collections::HashSet<String> = prompts.iter().map(first).collect();
    assert_eq!(words.len(), 8, "every prompt starts with its own word: {prompts:?}");
}

#[test]
fn an_image_cell_whose_image_the_engine_counts_differently_is_void() {
    let engine = MockEngine::start();
    // Our template claims one token fewer per sample than the engine counts:
    // the samples are not measuring the length the cell claims.
    struct Undercounting;
    impl PromptTemplate for Undercounting {
        fn encode_user_message(&self, content: &str) -> Result<Vec<u32>, String> {
            WordTemplate.encode_user_message(content)
        }
        fn decode(&self, ids: &[u32]) -> Result<String, String> {
            WordTemplate.decode(ids)
        }
        fn encode_user_message_with_image(&self, content: &str, image: &[u8]) -> Result<Vec<u32>, String> {
            let mut ids = WordTemplate.encode_user_message_with_image(content, image)?;
            ids.pop();
            Ok(ids)
        }
    }
    let spec = ImageCellSpec { png: screenshot(), question: "What is it?".into(), samples: 2 };
    let cell = ttft::measure_image_cell(&HttpEndpoint::new(engine.url()), &Undercounting, &spec, 4);
    assert_eq!(cell.void_samples().len(), 2, "{cell:?}");
    assert!(cell.samples[0].void_reason.as_deref().unwrap().contains("not measuring the length"));
}

#[test]
fn two_live_image_records_produce_a_verdict() {
    let (ours_engine, reference_engine) = (MockEngine::start(), MockEngine::start());
    let spec = || ImageCellSpec { png: screenshot(), question: "What is it?".into(), samples: 3 };
    let ours = measure(&ours_engine, &TtftConfig { cells: Vec::new(), image: Some(spec()), ..config("S-img", "ignis", &[], 3) });
    let reference =
        measure(&reference_engine, &TtftConfig { cells: Vec::new(), image: Some(spec()), ..config("S-img", "reference", &[], 3) });
    let verdict = g2::check(&ours, &reference).expect("a verdict");
    assert_eq!(verdict.cells.len(), 1);
    assert_eq!(verdict.cells[0].prompt_tokens, ours.cells[0].prompt_tokens);
}

#[test]
fn a_record_round_trips_through_json() {
    let engine = MockEngine::start();
    let record = measure(&engine, &config("S-json", "ignis", &[40], 2));
    let json = record.to_json().expect("serialize");
    // Exact: a record is an audit artifact, so what is read back is what was
    // measured, down to the last bit of every TTFT. That holds because the
    // crate builds serde_json with `float_roundtrip` (see its Cargo.toml) --
    // the default parser is allowed to land one ULP off, which would make
    // this assertion flaky.
    assert_eq!(Record::from_json(&json).expect("parse"), record);
}
