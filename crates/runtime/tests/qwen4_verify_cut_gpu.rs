//! Does a lane held to a grammar keep its drafts on Qwen4-35B-A3B, and is a
//! miss inside its verified run repaired from that round's own scores?
//! (GitHub #994, spec #997.)
//!
//! A held lane's verify round shows the host its run -- its anchor, then the
//! drafts the target accepted -- and commits the prefix the host keeps; the
//! draft after it waits as the lane's pending token, with the scores of the
//! pass's column it was drawn at kept for a repair (`StepLeaf::decode_cut`,
//! `ignis_decode_options::host_cut`). At the leaf seam, greedy, two lanes a
//! round, on a load of each drafter, the host here cutting every run of two
//! or more tokens before its last token (a grammar refusing the last draft
//! the target accepted), each part pins:
//!
//! 1. **The neighbour keeps its drafts.** The free lane beside the held one
//!    verifies its drafts every round and writes the text it writes beside a
//!    free lane; on the MTP load, whose rounds verify the width's window,
//!    it commits the same tokens and verifies the same drafts, round for
//!    round, as beside a free lane: a held lane costs it nothing. (A DFlash2
//!    load's draft length allots a round's rows across its lanes, so there a
//!    round of the neighbour's ends where its allotment falls.)
//! 2. **The held lane keeps its drafts.** Every one of its rounds is a verify
//!    round, it drafted, and some of its runs were cut inside.
//! 3. **The repair reads the column the cut ended at.** Each repair, under a
//!    set of the position's best tokens but the one drawn, is the draw a twin
//!    makes under that set from the same text in one-token rounds: on this
//!    model a row of a round of at most eight rows has the bits of the
//!    one-token round's row at its text index (GitHub #838,
//!    `crates/core/tests/flash_next_speculative_gpu.rs`), so the twin's draw
//!    is the masked argmax of the scores the verify round drew from. On an MTP
//!    load the head's commit writes the first columns again, so a cut column
//!    there is kept elsewhere (the held lane in lane 0); a held lane in lane 1
//!    keeps its column where the pass left it, as a DFlash2 load's every lane
//!    does. The next round consumes the repaired token.
//!
//! Machine-local: the trellis artifact in the directory `IGNIS_QWEN4_DIR`
//! names, or under `IGNIS_TEST_QWEN4_EXPERTS=nvfp4` the NVFP4 file in
//! `IGNIS_QWEN4_NVFP4_DIR`'s. Explicit GPU profile (ADR 0006): outside
//! `IGNIS_GPU_PROFILE=1` a missing artifact or GPU is a skip, under it a
//! failure.

#![cfg(feature = "cuda")]

use ignis_core::constrained::PermittedMask;
use ignis_core::flash_next::{qwen4_test_artifact, qwen4_test_options, EngineOptions};
use ignis_core::gpu_profile;
use ignis_core::speculation::{FlashNextSpeculation, SpeculativeBackend};
use ignis_core::{DecodeParams, TokenId};
use ignis_runtime::{DecodeLane, FlashNextLeaf, FlashNextModel, FlashNextSequence, LaneRun, StepLeaf};

const MAX_CONTEXT: u32 = 4096;
const PROMPT: usize = 300;
const ROUNDS: usize = 16;
/// The repair's set: the position's best tokens but the one drawn, at most a permitted set's 32.
const SET: usize = 24;

fn leaf(backend: SpeculativeBackend, drafts: u32) -> Option<FlashNextLeaf> {
    let path = qwen4_test_artifact();
    if !path.exists() {
        gpu_profile::skip_or_fail(&format!("no Qwen4-35B-A3B artifact at {}", path.display()));
        return None;
    }
    let options = qwen4_test_options(EngineOptions {
        max_context_tokens: MAX_CONTEXT,
        // Every expert on the card, as the model is served: 14 GiB holds trellis's, and
        // qwen4_test_options raises it to NVFP4's.
        expert_cache_bytes: 14 << 30,
        // The two lanes of a round, a scratch prefill and the twin.
        decode_lanes: 4,
        speculation: Some(FlashNextSpeculation::new(backend, drafts, 0).expect("valid")),
        ..EngineOptions::default()
    });
    match FlashNextLeaf::open(&path, options) {
        Ok(leaf) => Some(leaf),
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("open the Qwen4-35B-A3B leaf: {e}"));
            None
        }
    }
}

/// Deterministic ordinary token ids (the low vocabulary is text).
fn text(salt: u32) -> Vec<TokenId> {
    (0..PROMPT as u32).map(|i| 1000 + (i * 7919 + salt * 104_729) % 60_000).collect()
}

/// The readout's ids, best first, the lower id on a tie.
fn ranked(logits: &[f32]) -> Vec<TokenId> {
    let mut ids: Vec<TokenId> = (0..logits.len() as TokenId).collect();
    ids.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]).then(a.cmp(&b)));
    ids
}

struct Session<'a> {
    leaf: &'a FlashNextLeaf,
    model: &'a FlashNextModel,
    vocab: u32,
}

/// A miss the host cut at and its repair: the index of the repaired token in the held lane's
/// text, the set it was repaired under, and the token.
struct Repaired {
    index: usize,
    set: Vec<TokenId>,
    token: TokenId,
}

impl Session<'_> {
    /// A fresh sequence with `prompt` prefilled, its draw under `permitted`; with `logits`, the
    /// scores the draw read.
    fn prefill(&self, prompt: &[TokenId], keeps_scores: bool, permitted: &[TokenId], logits: Option<&mut [f32]>) -> FlashNextSequence {
        let mut sequence = self.leaf.allocate_sequence(self.model, MAX_CONTEXT).expect("a free lane");
        self.leaf
            .prefill(self.model, &mut sequence, prompt, 0, 0, None, false, keeps_scores, DecodeParams::default(), permitted, None, logits, None)
            .unwrap_or_else(|code| panic!("prefill: leaf code {code}"));
        sequence
    }

    fn pending(&self, sequence: &FlashNextSequence) -> TokenId {
        self.leaf.pending_token(sequence).expect("a pending token")
    }

    fn lanes<'l>(&self, count: usize, held: Option<usize>, permitted: &'l [TokenId]) -> Vec<DecodeLane<'l>> {
        (0..count)
            .map(|i| DecodeLane {
                params: DecodeParams::default(),
                remaining_tokens: 256,
                stop_ids: &[],
                permitted,
                reasoning_close: None,
                checked: held == Some(i),
            })
            .collect()
    }

    /// The best tokens at the position that follows `text` after `prompt` but `drawn`, read from a
    /// scratch prefill's readout: a set whose argmax is a near thing, the case a wrong column
    /// would get wrong. A prefill that keeps no scores writes no column of the decode logits.
    fn set_after(&self, prompt: &[TokenId], text: &[TokenId], drawn: TokenId) -> Vec<TokenId> {
        let mut logits = vec![0f32; self.vocab as usize];
        let whole: Vec<TokenId> = prompt.iter().chain(text).copied().collect();
        let scratch = self.prefill(&whole, false, &[], Some(&mut logits));
        self.leaf.release_sequence(self.model, scratch);
        ranked(&logits).into_iter().filter(|&id| id != drawn).take(SET).collect()
    }
}

/// The neighbour's rounds beside a free lane: its tokens and its counters, round by round.
fn free_run(s: &Session<'_>, held_lane: usize, prompts: &[Vec<TokenId>; 2]) -> Vec<LaneRun> {
    let mut lanes_seq = [s.prefill(&prompts[0], false, &[], None), s.prefill(&prompts[1], false, &[], None)];
    let mut runs = Vec::new();
    for _ in 0..ROUNDS {
        let [a, b] = &mut lanes_seq;
        let mut seqs = [a, b];
        let round = s.leaf.decode(s.model, &mut seqs, &s.lanes(2, None, &[])).unwrap_or_else(|code| panic!("free round: leaf code {code}"));
        runs.push(round.into_iter().nth(1 - held_lane).expect("the neighbour's run"));
    }
    for sequence in lanes_seq {
        s.leaf.release_sequence(s.model, sequence);
    }
    runs
}

/// The held lane's text, its repairs, and every round's runs, with lane `held_lane` held and
/// every run of two or more tokens cut before its last.
fn held_run(s: &Session<'_>, held_lane: usize, prompts: &[Vec<TokenId>; 2], what: &str) -> (Vec<TokenId>, Vec<Repaired>, Vec<Vec<LaneRun>>) {
    let mut lanes_seq = [
        s.prefill(&prompts[0], held_lane == 0, &[], None),
        s.prefill(&prompts[1], held_lane == 1, &[], None),
    ];
    let held_prompt = &prompts[held_lane];
    let mut text: Vec<TokenId> = Vec::new();
    let mut repairs = Vec::new();
    let mut rounds = Vec::new();
    for round in 0..ROUNDS {
        let mut shown: Vec<(usize, Vec<TokenId>)> = Vec::new();
        let mut cut = |lane: usize, run: &[TokenId]| -> usize {
            shown.push((lane, run.to_vec()));
            if run.len() >= 2 { run.len() - 1 } else { 1 }
        };
        let runs = {
            let [a, b] = &mut lanes_seq;
            let mut seqs = [a, b];
            s.leaf
                .decode_cut(s.model, &mut seqs, &s.lanes(2, Some(held_lane), &[]), &mut cut)
                .unwrap_or_else(|code| panic!("{what}: held round {round}: leaf code {code}"))
        };
        assert_eq!(shown.len(), 1, "{what}: round {round}: the host sees the held lane's run alone: {shown:?}");
        assert_eq!(shown[0].0, held_lane, "{what}: round {round}");
        let held = &runs[held_lane];
        assert!(held.spec.is_some(), "{what}: round {round}: a held lane's round verifies its drafts");
        if let Some(last) = repairs.last().filter(|r: &&Repaired| r.index == text.len()) {
            assert_eq!(held.tokens[0], last.token, "{what}: round {round}: the round consumes the repaired token");
        }
        let run = &shown[0].1;
        assert_eq!(&held.tokens[..], &run[..held.tokens.len()], "{what}: round {round}: the commit is the run's prefix");
        text.extend_from_slice(&held.tokens);
        let sequence = &mut lanes_seq[held_lane];
        let drawn = s.pending(sequence);
        if run.len() >= 2 {
            assert_eq!(held.tokens.len(), run.len() - 1, "{what}: round {round}: the host's keep");
            assert_eq!(drawn, run[run.len() - 1], "{what}: round {round}: the draft after the cut waits");
            let set = s.set_after(held_prompt, &text, drawn);
            let token = s
                .leaf
                .repair(s.model, sequence, DecodeParams::default(), &PermittedMask::from_ids(s.vocab, &set).expect("a mask"))
                .unwrap_or_else(|code| panic!("{what}: round {round}: the cut's miss keeps its scores: leaf code {code}"));
            assert!(set.contains(&token), "{what}: round {round}: {token} is outside the set");
            assert_eq!(s.pending(sequence), token);
            repairs.push(Repaired { index: text.len(), set, token });
        }
        rounds.push(runs);
    }
    // The last round's repair is the text's next token, which no round consumed.
    if let Some(last) = repairs.last().filter(|r| r.index == text.len()) {
        text.push(last.token);
    }
    for sequence in lanes_seq {
        s.leaf.release_sequence(s.model, sequence);
    }
    (text, repairs, rounds)
}

/// The twin's text of one-token rounds: the held lane's text drawn again, each token pinned but the
/// repaired ones, drawn under their set; the repaired tokens the twin draws.
fn twin_repairs(s: &Session<'_>, prompt: &[TokenId], text: &[TokenId], repairs: &[Repaired]) -> Vec<TokenId> {
    let mut twin = s.prefill(prompt, false, &text[..1], None);
    let mut drawn = Vec::new();
    for index in 1..text.len() {
        let repaired = repairs.iter().find(|r| r.index == index);
        let set: &[TokenId] = repaired.map_or(&text[index..index + 1], |r| &r.set);
        let run = s.leaf.decode(s.model, &mut [&mut twin], &s.lanes(1, Some(0), set)).unwrap_or_else(|code| panic!("twin: leaf code {code}"));
        assert_eq!(run[0].tokens, [text[index - 1]], "the twin's round consumes the text");
        assert!(run[0].spec.is_none(), "the twin's rounds are one-token rounds");
        let token = s.pending(&twin);
        if repaired.is_some() {
            drawn.push(token);
        }
        // Past a draw that parts from the held lane's, the twin's text is another one.
        if token != text[index] {
            break;
        }
    }
    s.leaf.release_sequence(s.model, twin);
    drawn
}

/// `fixed`: the load's rounds verify the width's window whatever their lanes' drafts say (an MTP
/// load with no draft vocabulary), so the neighbour's every round is the one it runs beside a free
/// lane; on a DFlash2 load the draft length allots the round's rows across its lanes, so the
/// neighbour's text is the one it writes beside a free lane, its rounds cut where its allotment
/// falls.
fn held_beside_free(s: &Session<'_>, held_lane: usize, fixed: bool, what: &str) {
    let prompts = [text(1), text(2)];
    let free = free_run(s, held_lane, &prompts);
    let (text, repairs, rounds) = held_run(s, held_lane, &prompts, what);

    // 1. The neighbour keeps its drafts.
    for (round, runs) in rounds.iter().enumerate() {
        let spec = runs[1 - held_lane].spec;
        assert!(spec.is_some(), "{what}: round {round}: the neighbour's round verifies its drafts");
    }
    if fixed {
        for (round, (runs, free)) in rounds.iter().zip(&free).enumerate() {
            let neighbour = &runs[1 - held_lane];
            assert_eq!(neighbour.tokens, free.tokens, "{what}: round {round}: the neighbour's commit");
            assert_eq!(neighbour.spec, free.spec, "{what}: round {round}: the neighbour's drafts");
        }
    }
    let written = |runs: &mut dyn Iterator<Item = &LaneRun>| runs.flat_map(|run| run.tokens.clone()).collect::<Vec<_>>();
    let beside_held = written(&mut rounds.iter().map(|runs| &runs[1 - held_lane]));
    let beside_free = written(&mut free.iter());
    let common = beside_held.len().min(beside_free.len());
    assert_eq!(beside_held[..common], beside_free[..common], "{what}: the neighbour's text");
    let neighbour_drafted: u32 = rounds.iter().filter_map(|runs| runs[1 - held_lane].spec).map(|spec| spec.drafted).sum();
    assert!(neighbour_drafted > 0, "{what}: the neighbour drafted nothing");
    // 2. The held lane keeps its drafts.
    let drafted: u32 = rounds.iter().filter_map(|runs| runs[held_lane].spec).map(|spec| spec.drafted).sum();
    assert!(drafted > 0, "{what}: the held lane drafted nothing");
    assert!(repairs.len() >= 2, "{what}: {} runs cut inside in {ROUNDS} rounds: too few to read", repairs.len());
    // 3. Each repair is the twin's draw under its set.
    let twin = twin_repairs(s, &prompts[held_lane], &text, &repairs);
    let repaired: Vec<TokenId> = repairs.iter().map(|r| r.token).collect();
    assert_eq!(repaired, twin, "{what}: the repairs are the draws of the scores the cut ended at");
    println!(
        "qwen4 verify cut gpu: {what}: {} tokens in {ROUNDS} rounds, {drafted} drafted, {} repairs, the neighbour's commits and drafts unchanged",
        text.len(),
        repairs.len()
    );
}

#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact"]
fn a_held_lane_keeps_its_drafts_beside_a_free_one_and_a_cut_miss_is_repaired_from_its_rounds_scores() {
    for (backend, drafts, lanes, fixed) in
        [(SpeculativeBackend::Mtp, 2, &[0usize, 1][..], true), (SpeculativeBackend::Dflash2, 7, &[0][..], false)]
    {
        let Some(leaf) = leaf(backend, drafts) else {
            return;
        };
        let model = leaf.load_model().unwrap_or_else(|code| panic!("model load: leaf code {code}"));
        let s = Session { leaf: &leaf, model: &model, vocab: leaf.vocab(&model) };
        for &held_lane in lanes {
            held_beside_free(&s, held_lane, fixed, &format!("{} held in lane {held_lane}", backend.as_str()));
        }
        leaf.release_model(model);
    }
}
