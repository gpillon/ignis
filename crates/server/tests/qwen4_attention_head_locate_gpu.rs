//! Where does Qwen4-35B-A3B's attention point in a **text** state? The
//! `locate` calibration's dump on this model (GitHub #1010, for the study
//! #992), as `attention_head_locate_gpu.rs` writes the 27B's.
//!
//! For every question of a set written by `tools/locate-sets/generate.py`,
//! the state is rendered the way a `locate` would be -- layout L1, the
//! system message `{"evidence": …}` alone, the user message the kind text and
//! `{"instruction": …}`, the assistant turn opening with the forced scaffold
//! (`support/locate.rs`) -- with the endpoint's machinery
//! (`ArtifactTemplateProvider`: this model's own encoder, thinking off), and
//! prefilled four times:
//! `s1`, `s1-na`, `s2`, `s2-na`, as the 27B's harness does. Each prefill arms
//! the program's attention-score tap (`ignis_core::fn_attn_tap`) on all 10
//! attention layers and dumps, for each of their 16 query heads, the scores
//! `q . k / 16` at the last position -- the scaffold's last token -- over the
//! state's key span, from the first segment-owned token to the last.
//!
//! **Two readings, two dumps.** Past 2,051 visible keys the attention reads
//! only the keys its indexer lists, so the tap gives the scores over the keys
//! it read (`-inf` on the others: a softmax over the span weighs what the
//! attention weighed) and over every key. `<stem>.json` is the first,
//! `<stem>-every.json` the second; they share the rows file and every
//! offset, their bins differing only in the scores. Below 2,051 keys the two
//! are the same bits.
//!
//! **The keys are the ones attention read**: the BF16 pages, or under
//! hq-e8-2b (the default, `IGNIS_LOCATE_KV=hq`) the rows the prompt route
//! decoded for this row -- its own key plain, the 512 before it through the
//! residual window, the rest from the codec. The tap scores them where the
//! attention read them; GitHub #1010's GPU test
//! (`crates/core/tests/qwen4_attention_tap_gpu.rs`) holds them to the host.
//!
//! **Chunks**: the load's width, `IGNIS_LOCATE_CHUNK` (default 2,048, the
//! served load's on the RTX 5090: #990's runs), the program's own cut; a
//! prompt whose last chunk would be one token sends its last two apart
//! (`FlashNextEngine::tapped_prompt`).
//!
//! `IGNIS_LOCATE_SET=<dir with manifest.json>` (required),
//! `IGNIS_LOCATE_OUT=<dir>` (default: the OS temp dir), `IGNIS_LOCATE_LIMIT=<n>`
//! for a smoke run, `IGNIS_LOCATE_RESUME=1` to continue a dump a crash cut
//! short. For the study #992: `IGNIS_LOCATE_VARIANTS=s2,s2-na` dumps only the
//! prefills it names (the copy scaffold the endpoint serves and its twin),
//! and `IGNIS_LOCATE_MAX_CONTEXT=<tokens>` (default 20,480, the longest
//! `generate.py` state) loads the context a longer set needs. A prefill whose
//! tokens one already dumped in the run prefilled -- the content-free twin
//! of a state several questions share -- is not prefilled again: its row
//! names the first one's offset and `"reused": true`. The dump:
//! `<set>-qwen4-<kv>.bin` (and `-every.bin`), f16
//! little-endian, per question and per variant in the order above,
//! `[attention layer 0..10][query head 0..16][span key]`; a row per question
//! in `<set>-qwen4-<kv>.jsonl` as each finishes; `<set>-qwen4-<kv>.json` (and
//! `-every.json`) with the rest at the end, its `layers` the backbone layers
//! of the attention ones and its `q_heads` 16, which `tools/locate-sets/
//! score.py` reads its geometry from. A non-default chunk appends
//! `-chunk<N>` to the stem. `IGNIS_TEST_QWEN4_EXPERTS=nvfp4` dumps the NVFP4
//! file; `IGNIS_LOCATE_ARTIFACT=<path>` loads that file instead of the test's
//! own (a served `.ignis`, whose content hash a calibration is keyed to),
//! with the same variable naming its experts.
//!
//! Nothing is asserted about where the heads point: that is the scorer's,
//! on sets chosen for it. What is asserted is that the measurement is one:
//! the render, the token map, the capture.
//!
//! The non-default `attn-tap` feature, outside the GPU profile; under the
//! lock: `make gpu-run CMD='cargo test -p ignis-server --features cuda,attn-tap
//! --test qwen4_attention_head_locate_gpu -- --ignored --nocapture'`.

#![cfg(all(feature = "cuda", feature = "attn-tap"))]

#[path = "support/locate.rs"]
mod locate;
#[path = "support/locate_tap.rs"]
mod locate_tap;

use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

use ignis_artifact::{FrontendSet, Reader};
use ignis_core::compute::ModelFamily;
use ignis_core::decision::AnswerAlphabet;
use ignis_core::flash_next::{
    qwen4_test_artifact, qwen4_test_experts_nvfp4, qwen4_test_options, EngineOptions, FlashNextEngine,
};
use ignis_core::fn_attn_tap::{ScoreTap, QWEN4_ATTENTION_LAYERS, QWEN4_Q_HEADS};
use ignis_core::gpu_profile;
use ignis_core::residency::ClassSet;
use ignis_server::artifact_template::ArtifactTemplateProvider;
use ignis_server::decide::OrderedValue;
use ignis_server::runtime::EngineShape;
use ignis_server::template::{ChatMessage, TemplateProvider};
use ignis_server::thinking::ThinkingOptions;
use serde::Deserialize;

use locate::{CONTENT_FREE, Scaffold, evidence, map_segments, user_text, variant_name, variants_named};
use locate_tap::{KvMode, f32_to_f16};

/// The longest `generate.py` state, a 1,000-line log, renders about 18K
/// tokens; `IGNIS_LOCATE_MAX_CONTEXT` loads more.
const DEFAULT_MAX_CONTEXT: u32 = 20_480;
/// The served load's chunk on the RTX 5090 (#990's runs: `chunk=2048`).
const DEFAULT_PREFILL_CHUNK: u32 = 2048;

#[derive(Deserialize)]
struct Manifest {
    #[serde(default)]
    seed: Option<u64>,
    questions: Vec<Question>,
}

#[derive(Deserialize)]
struct Question {
    id: String,
    family: String,
    #[serde(default)]
    kind: Option<String>,
    split: String,
    absent: bool,
    state: OrderedValue,
    instruction: String,
    targets: Vec<usize>,
    #[serde(default)]
    distractors: Vec<usize>,
}

/// A reading's scores as the dump's f16, `-inf` kept (an unread key).
fn f16_le(scores: &[f32], what: &str) -> Vec<u8> {
    assert!(scores.iter().all(|s| !s.is_nan()), "{what}: a layer never scored");
    scores.iter().flat_map(|&s| f32_to_f16(s).to_le_bytes()).collect()
}

/// The backbone layer of each attention layer: the 27B's dumps name their
/// GQA layers so, and the scorers name heads by them.
fn attention_layers(path: &std::path::Path) -> Vec<usize> {
    let reader = Reader::open(path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let geometry = ignis_artifact::flash_next::FlashNextGeometry::of(&reader).expect("the geometry");
    (0..geometry.layers as usize).filter(|&l| geometry.is_attention_layer(l)).collect()
}

#[test]
#[ignore = "GPU, the real Qwen4-35B-A3B artifact, --features attn-tap"]
fn qwen4_attention_over_a_text_state_is_dumped_for_calibration() {
    let kv_mode = KvMode::from_env();
    let kv_format = kv_mode.format();
    let chunk: u32 = std::env::var("IGNIS_LOCATE_CHUNK")
        .map(|v| v.parse().unwrap_or_else(|e| panic!("IGNIS_LOCATE_CHUNK={v}: {e}")))
        .unwrap_or(DEFAULT_PREFILL_CHUNK);
    let max_context: u32 = std::env::var("IGNIS_LOCATE_MAX_CONTEXT")
        .map(|v| v.parse().unwrap_or_else(|e| panic!("IGNIS_LOCATE_MAX_CONTEXT={v}: {e}")))
        .unwrap_or(DEFAULT_MAX_CONTEXT);
    let variant_list = std::env::var("IGNIS_LOCATE_VARIANTS").ok();
    let dumped = variants_named(variant_list.as_deref()).unwrap_or_else(|e| panic!("IGNIS_LOCATE_VARIANTS: {e}"));
    let Ok(dir) = std::env::var("IGNIS_LOCATE_SET").map(PathBuf::from) else {
        if gpu_profile::skip_or_fail("IGNIS_LOCATE_SET names no question set") {
            return;
        }
        unreachable!("skip_or_fail panics under the profile");
    };
    let manifest_text = std::fs::read_to_string(dir.join("manifest.json"))
        .unwrap_or_else(|e| panic!("read {}: {e}", dir.join("manifest.json").display()));
    let manifest: Manifest = serde_json::from_str(&manifest_text).unwrap_or_else(|e| panic!("parse the manifest: {e}"));
    let limit = std::env::var("IGNIS_LOCATE_LIMIT")
        .ok()
        .map(|v| v.parse::<usize>().unwrap_or_else(|e| panic!("IGNIS_LOCATE_LIMIT: {e}")));
    let questions: Vec<&Question> = manifest.questions.iter().take(limit.unwrap_or(usize::MAX)).collect();
    let set_name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("set").to_owned();

    // #992: the served container by its path (`IGNIS_LOCATE_ARTIFACT`), the
    // file a calibration is keyed to; unset, the test's own.
    let path = std::env::var_os("IGNIS_LOCATE_ARTIFACT").map_or_else(qwen4_test_artifact, PathBuf::from);
    if !path.exists() && gpu_profile::skip_or_fail(&format!("no Qwen4-35B-A3B artifact at {}", path.display())) {
        return;
    }
    let reader = Reader::open(&path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let provider = ArtifactTemplateProvider::new(FrontendSet::from_reader(&reader).expect("frontend"));
    let tokenizer_set = FrontendSet::from_reader(&reader).expect("frontend");
    let tokenizer = tokenizer_set.tokenizer();
    let alphabet: Vec<String> =
        AnswerAlphabet::from_tokenizer(tokenizer).tokens().iter().map(|t| t.label.clone()).collect();
    let thinking = ThinkingOptions { enable_thinking: false, ..ThinkingOptions::default() };
    let layers = attention_layers(&path);
    assert_eq!(layers.len(), QWEN4_ATTENTION_LAYERS, "Qwen4-35B-A3B's attention layers");
    drop(reader);

    // The served load's prompt routes (`EngineShape::prompt_activations`), the
    // rest the engine's.
    let experts = if qwen4_test_experts_nvfp4() { ClassSet::Nvfp4 } else { ClassSet::Trellis };
    let (prefill_dense_activations, prefill_hc_activations) =
        EngineShape::default().prompt_activations(ModelFamily::Qwen4_35bA3b, experts);
    // GitHub #1019: `IGNIS_LOCATE_SHARE_PREFIX=1` prefills the tokens a
    // state's prompts share once (a prompt checkpoint in the one retained
    // slot) and each prompt's own tokens after it, as the served shortlist
    // reads a window's questions and baseline over one prefix.
    let share_prefix = std::env::var("IGNIS_LOCATE_SHARE_PREFIX").is_ok_and(|v| v == "1");
    let options = qwen4_test_options(EngineOptions {
        prefill_chunk_tokens: chunk,
        max_context_tokens: max_context,
        kv_format,
        decode_lanes: 1,
        capture_graphs: false,
        prefill_dense_activations,
        prefill_hc_activations,
        retained_device_slots: u32::from(share_prefix),
        ..EngineOptions::default()
    });
    let engine = match FlashNextEngine::load_artifact(&path, options) {
        Ok(engine) => engine,
        Err(e) => {
            if gpu_profile::skip_or_fail(&format!("load Qwen4-35B-A3B: {e}")) {
                return;
            }
            unreachable!("skip_or_fail panics under the profile");
        }
    };

    // ── the dump's files, continued on resume ────────────────────────────
    let out_dir = std::env::var("IGNIS_LOCATE_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| std::env::temp_dir().join("ignis-qwen4-attention-head-locate"));
    std::fs::create_dir_all(&out_dir).unwrap_or_else(|e| panic!("create {}: {e}", out_dir.display()));
    let stem = match chunk {
        DEFAULT_PREFILL_CHUNK => format!("{set_name}-qwen4-{}", kv_mode.name()),
        _ => format!("{set_name}-qwen4-{}-chunk{chunk}", kv_mode.name()),
    };
    let bin_paths = [out_dir.join(format!("{stem}.bin")), out_dir.join(format!("{stem}-every.bin"))];
    let rows_path = out_dir.join(format!("{stem}.jsonl"));
    let resume = std::env::var("IGNIS_LOCATE_RESUME").is_ok_and(|v| v == "1");
    let mut done: Vec<serde_json::Value> = Vec::new();
    if resume && rows_path.exists() {
        let file = std::fs::File::open(&rows_path).expect("open the rows");
        for line in std::io::BufReader::new(file).lines() {
            done.push(serde_json::from_str(&line.expect("a row")).expect("a JSON row"));
        }
        // The rows say where the scores end; a longer bin holds a question
        // the crash cut short, which is dropped.
        let end = done.last().map_or(0, |row| row["end"].as_u64().expect("end") * 2);
        for bin_path in &bin_paths {
            let bin = std::fs::OpenOptions::new().write(true).open(bin_path).expect("open a bin");
            bin.set_len(end).expect("truncate the bin to its last whole question");
        }
        for (row, question) in done.iter().zip(&questions) {
            assert_eq!(row["id"], question.id.as_str(), "resume: the dump is not this set's, in this order");
        }
        assert!(done.len() <= questions.len(), "resume: the dump holds more questions than this run asks");
        eprintln!("resume: {} questions already dumped", done.len());
    } else {
        for bin_path in &bin_paths {
            std::fs::write(bin_path, []).expect("create a bin");
        }
        std::fs::write(&rows_path, []).expect("create the rows");
    }
    let mut bins = bin_paths
        .each_ref()
        .map(|p| std::fs::OpenOptions::new().append(true).open(p).expect("open a bin"));
    let mut rows_file = std::fs::OpenOptions::new().append(true).open(&rows_path).expect("open the rows");
    let mut written: u64 = done.last().map_or(0, |row| row["end"].as_u64().expect("end"));

    eprintln!(
        "qwen4 attention head locate: set {set_name} ({} questions), KV {}, chunk {chunk}",
        questions.len(),
        kv_mode.name()
    );
    // The render, from the endpoint's machinery: Qwen4-35B-A3B's own encoder
    // (`ArtifactTemplateProvider`), its text, token ids and each token's bytes,
    // one encoding, held to its own tokens and to the served ones.
    let render = |id: &str, ev: &locate::Evidence, scaffold: Scaffold, instruction: &str| {
        let messages = [
            ChatMessage::text("system", ev.system.clone()),
            ChatMessage::text("user", user_text(scaffold, ev.unit, instruction)),
        ];
        let prompt = provider
            .apply_chat_template_with_text(&messages, &thinking, &[])
            .unwrap_or_else(|e| panic!("{id}: render: {e:?}"));
        let text = prompt.text.unwrap_or_else(|| panic!("{id}: the provider gave no text"));
        assert!(text.text.contains("Reasoning effort is set to off."), "{id}: thinking is not off");
        assert_eq!(text.offsets.len(), prompt.tokens.len(), "{id}: a token without its bytes");
        let served = provider
            .apply_chat_template(&messages, &thinking, &[])
            .unwrap_or_else(|e| panic!("{id}: tokens: {e:?}"))
            .tokens;
        assert_eq!(prompt.tokens, served, "{id}: the prompt is not the served one");
        (text.text, prompt.tokens, text.offsets)
    };

    let mut renders = serde_json::Map::new();
    for question in questions.iter().take(done.len()) {
        let ev = evidence(&question.state).unwrap_or_else(|e| panic!("{}: {e}", question.id));
        for scaffold in Scaffold::ALL {
            let key = format!("{}-{}", scaffold.name(), ev.unit.name());
            if !renders.contains_key(&key) {
                let (rendered, _, _) = render(&question.id, &ev, scaffold, &question.instruction);
                renders.insert(key, serde_json::Value::String(rendered));
            }
        }
    }
    let started = Instant::now();
    // The prefills of this run by their tokens: a later identical one names
    // the first one's offset (and its keys and time) instead of running.
    let mut prefilled: HashMap<Vec<u32>, serde_json::Value> = HashMap::new();
    // GitHub #1019: the shared prefix standing, its state's system message,
    // its tokens and the token every prompt over it holds next.
    let mut shared: Option<(String, ignis_core::flash_next::TappedPrefix<'_>, Vec<u32>)> = None;

    for question in questions.iter().skip(done.len()) {
        let ev = evidence(&question.state).unwrap_or_else(|e| panic!("{}: {e}", question.id));
        let owning = ev.segments.iter().filter(|s| s.owns).count();
        assert!(owning >= 2, "{}: {owning} segments own keys; a locate needs two", question.id);
        let mut segment_map: Option<(std::ops::Range<usize>, Vec<Option<std::ops::Range<usize>>>)> = None;
        let mut variants = serde_json::Map::new();

        // ── every variant rendered first: its tokens, the scaffold forced ──
        let mut prepared = Vec::with_capacity(dumped.len());
        for &(scaffold, content_free) in &dumped {
            let name = variant_name(scaffold, content_free);
            let instruction = if content_free { CONTENT_FREE } else { question.instruction.as_str() };
            let (rendered, ids, offsets) = render(&question.id, &ev, scaffold, instruction);
            let render_key = format!("{}-{}", scaffold.name(), ev.unit.name());
            renders.entry(render_key).or_insert_with(|| serde_json::Value::String(rendered.clone()));

            // ── the segment map, the same for every variant ──────────────
            let (span, keys) =
                map_segments(&rendered, &offsets, &ev).unwrap_or_else(|e| panic!("{}: {e}", question.id));
            match &segment_map {
                None => segment_map = Some((span.clone(), keys.clone())),
                Some(first) => assert!(
                    first.0 == span && first.1 == keys,
                    "{}: {name} maps the state to other keys than the first variant",
                    question.id
                ),
            }
            let opening = tokenizer
                .encode(scaffold.opening(ev.unit))
                .unwrap_or_else(|e| panic!("encode the opening: {e}"));
            let mut tokens = ids.clone();
            tokens.extend(opening);
            assert!(tokens.len() + 8 < max_context as usize, "{}: {} tokens do not fit", question.id, tokens.len());
            prepared.push((name, tokens, span));
        }

        // ── GitHub #1019: the prefix this state's prompts share ──────────
        let span_end = segment_map.as_ref().expect("a variant").0.end;
        let holds = |prefix: &[u32], tokens: &[u32]| tokens.len() > prefix.len() + 2 && tokens.starts_with(prefix);
        let standing = shared.as_ref().is_some_and(|(system, _, prefix)| {
            *system == ev.system && prepared.iter().all(|(_, tokens, _)| holds(prefix, tokens))
        });
        if share_prefix && !standing {
            shared = None;
            // The variants' common tokens, less a margin: another question
            // over the same state may tokenize its instruction's first
            // characters into the text before them.
            let first = &prepared[0].1;
            let common = prepared
                .iter()
                .map(|(_, tokens, _)| first.iter().zip(tokens).take_while(|(a, b)| a == b).count())
                .min()
                .unwrap_or(0);
            let length = common.saturating_sub(8);
            if length > span_end && length > 64 {
                let prefix_started = Instant::now();
                // `IGNIS_LOCATE_SHARE_MODE`: `checkpoint` (the default, the
                // next token named), `checkpoint-bare` (none named) or
                // `snapshot` (the prefix's sequence restored from the host).
                let mode = std::env::var("IGNIS_LOCATE_SHARE_MODE").unwrap_or_else(|_| "checkpoint".to_owned());
                let next = (mode == "checkpoint").then_some(first[length]);
                let prefix = engine
                    .tapped_prefix(&first[..length], next, mode == "snapshot")
                    .unwrap_or_else(|e| panic!("{}: the shared prefix: {e}", question.id));
                eprintln!(
                    "  {} shared prefix of {length} tokens ({:.1} s)",
                    question.id,
                    prefix_started.elapsed().as_secs_f64()
                );
                // The prefix holds the token after it too: the prompts over
                // it start with it.
                shared = Some((ev.system.clone(), prefix, first[..=length].to_vec()));
            }
        }

        for (name, tokens, span) in prepared {
            let total = tokens.len();
            if let Some(first) = prefilled.get(&tokens) {
                let mut row = first.clone();
                row["reused"] = serde_json::Value::Bool(true);
                variants.insert(name, row);
                continue;
            }
            let query = total as u64 - 1;
            let tap = ScoreTap::qwen4(query, span.start as u64..span.end as u64);
            let prefill_started = Instant::now();
            let after = shared.as_ref().filter(|(_, _, prefix)| holds(prefix, &tokens));
            let (prompt, scores) = match after {
                Some((_, prefix, _)) => engine.tapped_prompt_after(prefix, &tokens[prefix.tokens()..], &tap),
                None => engine.tapped_prompt(&tokens, None, &tap),
            }
            .unwrap_or_else(|e| panic!("{} {name}: the armed prefill: {e}", question.id));
            let shared_tokens = after.map_or(0, |(_, prefix, _)| prefix.tokens());
            let prefill_ms = prefill_started.elapsed().as_secs_f64() * 1e3;
            drop(prompt);
            assert!(scores.seen.iter().all(|&s| s), "{} {name}: a layer never scored the query", question.id);

            // ── every head's scores over the span, into both dumps ───────
            let what = format!("{} {name}", question.id);
            let (read, every) = (f16_le(&scores.read, &what), f16_le(&scores.every, &what));
            assert!(scores.every.iter().all(|s| s.is_finite()), "{what}: a key of the span unscored");
            bins[0].write_all(&read).expect("write the read scores");
            bins[1].write_all(&every).expect("write the every scores");
            let offset = written;
            written += (read.len() / 2) as u64;
            let row = serde_json::json!({
                "offset": offset,
                "prompt_tokens": total,
                "read_keys": scores.read_keys,
                "prefill_ms": prefill_ms,
                "shared_prefix": shared_tokens,
            });
            prefilled.insert(tokens, row.clone());
            variants.insert(name, row);
        }

        let (span, keys) = segment_map.expect("every variant mapped");
        eprintln!(
            "  {} {:7} {:10} {:7} span {:>5} read {}  [{:.0}s]",
            question.id,
            question.family,
            question.split,
            if question.absent { "absent" } else { "present" },
            span.len(),
            variants.values().next().expect("a variant")["read_keys"],
            started.elapsed().as_secs_f64()
        );
        let row = serde_json::json!({
            "id": question.id,
            "family": question.family,
            "kind": question.kind,
            "split": question.split,
            "absent": question.absent,
            "segments": ev.segments.len(),
            "owning": owning,
            "unit": ev.unit.name(),
            "targets": question.targets,
            "distractors": question.distractors,
            "span": [span.start, span.len()],
            "keys": keys.iter().map(|k| k.as_ref().map(|r| [r.start, r.end])).collect::<Vec<_>>(),
            "variants": variants,
            "verify_failures": Vec::<String>::new(),
            "end": written,
        });
        writeln!(rows_file, "{row}").expect("write a row");
        rows_file.flush().expect("flush the rows");
        for bin in &mut bins {
            bin.flush().expect("flush the scores");
        }
    }

    // ── the rest of the dump, one file per reading ───────────────────────
    for (reading, bin_path) in ["read", "every"].iter().zip(&bin_paths) {
        let meta = serde_json::json!({
            "set": set_name,
            "seed": manifest.seed,
            "model": "qwen4-35b-a3b",
            "artifact": path.file_name().and_then(|n| n.to_str()),
            "kv": kv_mode.name(),
            "kv_format": kv_format.as_str(),
            "prefill_chunk": chunk,
            "layers": layers,
            "q_heads": QWEN4_Q_HEADS,
            "dtype": "f16-le",
            "layout": "per question, per variant named in `variants`, at its row's offset (a reused prefill names \
                       an earlier one's): [attention layer][query head][span key]",
            "variants": dumped.iter().map(|&(s, na)| variant_name(s, na)).collect::<Vec<_>>(),
            "max_context": max_context,
            "reading": reading,
            "scores": match *reading {
                "read" => "q . k / 16 at the scaffold's last position over the state's key span, before softmax, on \
                           the keys the attention read (-inf on the keys its indexer did not list, past 2,051)",
                _ => "q . k / 16 at the scaffold's last position over every key of the state's span, before softmax",
            },
            "keys": match kv_mode {
                KvMode::Bf16 => "the BF16 keys attention reads",
                KvMode::HqConsumed => "the rows the hq prompt route decoded for the query row, as the attention read them",
            },
            "rows_file": rows_path.file_name().and_then(|n| n.to_str()),
            "bin_file": bin_path.file_name().and_then(|n| n.to_str()),
            "alphabet": alphabet,
            "renders": renders,
            "verify_failures": Vec::<String>::new(),
        });
        let meta_path = match *reading {
            "read" => out_dir.join(format!("{stem}.json")),
            _ => out_dir.join(format!("{stem}-every.json")),
        };
        std::fs::write(&meta_path, serde_json::to_string_pretty(&meta).expect("serialize"))
            .unwrap_or_else(|e| panic!("write the dump's metadata: {e}"));
    }
    eprintln!(
        "qwen4 attention head locate: {set_name} {}: dump {} ({:.0}s)",
        kv_mode.name(),
        out_dir.join(&stem).display(),
        started.elapsed().as_secs_f64()
    );
}
