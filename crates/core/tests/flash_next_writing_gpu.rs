//! GitHub #872: the KLD gate's writing route walks lanes teacher-forced along
//! held-out texts through Qwen4-35B-A3B's own rounds
//! (`ignis_core::flash_next::writing`). What the route reads must be what the
//! rounds compute when they write: the forcing picks the token a round
//! commits, never the logits it reads. Held here on the real artifact:
//!
//! - lanes forced along their own greedy text, through plain rounds of two
//!   lanes, read the logits their unforced rounds read, bit for bit, in BF16
//!   KV and in hq-e8-2b, and the walk's opening prefill, its draw pinned,
//!   reads the prompt's last row as the prompt route reads it, a prompt
//!   longer than the load's 2,048-token prefill chunk read a chunk at a time
//!   as the prompt route cuts it (GitHub #938);
//! - lanes forced through verify rounds on a verify-only load, the text's
//!   next tokens as their drafts, commit the text every round (the walk
//!   fails where a round committed anything else) and read a finite row at
//!   every column.
//!
//! Machine-local: Qwen4-35B-A3B's artifact, 25.5 GiB, in the directory
//! `IGNIS_QWEN4_DIR` names (`ignis_core::flash_next::qwen4_dir`), is on the
//! owner's machine only, and the rounds run on the card, so CI cannot have
//! this test. Explicit GPU profile (ADR 0006): outside `IGNIS_GPU_PROFILE=1`
//! a missing artifact or GPU is a skip, under it a failure.

#![cfg(feature = "cuda")]

use ignis_core::flash_next::writing::ForcedStep;
use ignis_core::flash_next::{artifact_in, qwen4_dir, EngineOptions, FlashNextEngine, RoundLogits};
use ignis_core::gpu_profile;
use ignis_core::kv_format::KvFormat;
use ignis_core::speculation::{FlashNextSpeculation, SpeculativeBackend};

const TOKENS: usize = 24;
const DRAFT_TOKENS: u32 = 3;

/// A load of two lanes, with `speculation` or without; None with a skip.
fn engine(kv_format: KvFormat, speculation: Option<FlashNextSpeculation>) -> Option<FlashNextEngine> {
    let path = artifact_in(&qwen4_dir());
    if !path.exists() {
        gpu_profile::skip_or_fail(&format!("no artifact at {}", path.display()));
        return None;
    }
    let options =
        EngineOptions { max_context_tokens: 4096, kv_format, decode_lanes: 2, speculation, ..EngineOptions::default() };
    match FlashNextEngine::load_artifact(&path, options) {
        Ok(engine) => Some(engine),
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load Qwen4-35B-A3B: {e}"));
            None
        }
    }
}

/// Two prompts of unequal length, the first past the load's 2,048-token
/// prefill chunk (GitHub #938), the second within one.
fn prompts() -> Vec<Vec<u32>> {
    vec![(0..2100).map(|i| 1000 + 37 * i).collect(), (0..31).map(|i| 5000 + 101 * i).collect()]
}

/// Each lane's greedy text from its prompt, and the logits row each round
/// drew its next token from: round `r` emits `text[lane][r]` (the prefill
/// drew the first), so `rows[lane][r]` drew `text[lane][r + 1]`, the last
/// round's a token past the text.
fn unforced(engine: &mut FlashNextEngine, prompts: &[Vec<u32>]) -> (Vec<Vec<u32>>, Vec<Vec<Vec<u16>>>) {
    let vocab = engine.vocab();
    let mut rows: Vec<Vec<Vec<u16>>> = vec![Vec::new(); prompts.len()];
    let texts = engine
        .generate_with_logits(prompts, TOKENS, &mut |round: RoundLogits<'_>| {
            for (i, &lane) in round.lanes.iter().enumerate() {
                let at = i * round.columns * vocab;
                rows[lane].push(round.rows[at..at + vocab].to_vec());
            }
        })
        .expect("the unforced run");
    for (lane, text) in texts.iter().enumerate() {
        assert_eq!(text.len(), TOKENS, "lane {lane} stopped early: {text:?}");
        assert_eq!(rows[lane].len(), TOKENS, "lane {lane}: a row per round");
    }
    (texts, rows)
}

#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact"]
fn a_lane_forced_along_its_own_text_reads_its_unforced_rounds_logits_bit_for_bit() {
    let prompts = prompts();
    for kv_format in [KvFormat::Bf16, KvFormat::HqE8_2b] {
        let Some(mut engine) = engine(kv_format, None) else { return };
        assert_ne!(engine.graphs_ready() & 0b11, 0, "{kv_format:?}: no round graph: {:?}", engine.graph_error());
        let (texts, want) = unforced(&mut engine, &prompts);
        let vocab = engine.vocab();
        let mut spans: Vec<Vec<u16>> = Vec::new();
        for prompt in &prompts {
            let mut last = vec![0u16; vocab];
            engine
                .span_logits(prompt, &mut |first, rows| {
                    let end = first + rows.len() / vocab;
                    if end == prompt.len() {
                        last.copy_from_slice(&rows[rows.len() - vocab..]);
                    }
                    Ok(())
                })
                .expect("the prompt route");
            spans.push(last);
        }
        assert_eq!(engine.forced_window(2), 0, "a load without speculation runs plain rounds");
        let openings: Vec<(&[u32], u32)> = prompts.iter().zip(&texts).map(|(p, t)| (&p[..], t[0])).collect();
        let mut opening = vec![0u16; openings.len() * vocab];
        let mut walk = engine.forced_walk(&openings, &mut opening).expect("open the walk");
        for (lane, got) in opening.chunks_exact(vocab).enumerate() {
            assert!(got == &spans[lane][..], "{kv_format:?} lane {lane}: the opening's row is not the prompt route's");
        }
        for r in 0..TOKENS - 1 {
            let steps: Vec<ForcedStep<'_>> = texts
                .iter()
                .enumerate()
                .map(|(lane, text)| ForcedStep { lane, anchor: text[r], run: &text[r + 1..r + 2] })
                .collect();
            let mut rows = vec![0u16; steps.len() * vocab];
            walk.round(&steps, &mut rows).unwrap_or_else(|e| panic!("{kv_format:?} round {r}: {e}"));
            for (lane, got) in rows.chunks_exact(vocab).enumerate() {
                assert!(got == &want[lane][r][..], "{kv_format:?} lane {lane} round {r}: the forced row moved");
            }
        }
    }
}

#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact"]
fn lanes_forced_through_verify_rounds_commit_the_text_every_round() {
    let prompts = prompts();
    let speculation = FlashNextSpeculation::new(SpeculativeBackend::VerifyOnly, DRAFT_TOKENS, 0).expect("valid");
    for kv_format in [KvFormat::Bf16, KvFormat::HqE8_2b] {
        let texts = {
            let Some(mut plain) = engine(kv_format, None) else { return };
            unforced(&mut plain, &prompts).0
        };
        let Some(engine) = engine(kv_format, Some(speculation)) else { return };
        let vocab = engine.vocab();
        for width in [1usize, 2] {
            let window = engine.forced_window(width);
            assert!(window > 0, "a verify-only load verifies at {width} lanes");
            let openings: Vec<(&[u32], u32)> =
                prompts[..width].iter().zip(&texts).map(|(p, t)| (&p[..], t[0])).collect();
            let mut opening = vec![0u16; width * vocab];
            let mut walk = engine.forced_walk(&openings, &mut opening).expect("open the walk");
            let mut at = 0;
            while at + 1 < TOKENS {
                let read = (window + 1).min(TOKENS - 1 - at);
                let steps: Vec<ForcedStep<'_>> = texts[..width]
                    .iter()
                    .enumerate()
                    .map(|(lane, text)| ForcedStep { lane, anchor: text[at], run: &text[at + 1..=at + read] })
                    .collect();
                let mut rows = vec![0u16; width * (window + 1) * vocab];
                walk.round(&steps, &mut rows)
                    .unwrap_or_else(|e| panic!("{kv_format:?} {width} lanes at {at}: {e}"));
                for (lane, lane_rows) in rows.chunks_exact((window + 1) * vocab).enumerate() {
                    let read_rows = &lane_rows[..read * vocab];
                    let finite = read_rows.iter().all(|&v| (v & 0x7f80) != 0x7f80);
                    assert!(finite, "{kv_format:?} {width} lanes lane {lane} at {at}: a row that is not finite");
                }
                at += read;
            }
        }
    }
}
