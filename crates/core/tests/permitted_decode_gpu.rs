//! Does a **permitted token set** actually constrain the draw? (GitHub #242,
//! ADR 0034.)
//!
//! Spec 06's acceptance 1: "a constrained decode returns only tokens from its
//! permitted set, under greedy and under temperature". That is a property of
//! the device — the mask runs between the model's traversal and the vendored
//! sampler — so nothing CPU-side can check it.
//!
//! **Where a constrained run starts.** A decode round returns the successor
//! the *previous* call made ready, so the first token of a run is the one the
//! **prefill** draws — a run that constrained only its rounds would commit one
//! free token in the middle of its own forced text. This test found that by
//! failing: the first version constrained a round and got the prompt's free
//! successor back.
//!
//! What each part of this pins:
//!
//! 1. **Greedy** takes the set's argmax. A mask that did nothing would still
//!    pass a test that only asked for a token id back, so the set here
//!    deliberately excludes what the unconstrained round commits — the same
//!    prompt is run twice, once free and once constrained away from its own
//!    free answer.
//! 2. **Temperature** draws from the set alone. A mask applied after the
//!    sampler, or one that left a few columns alive, would show up here and
//!    not under greedy: a spread distribution samples the tail.
//! 3. **The reported probability** is the committed token's share of its own
//!    set. Checked against the same softmax computed on the host from the
//!    round's own logits, which is the only independent statement of what it
//!    should be.
//! 4. **An unconstrained lane in the same round is untouched**, because the
//!    mask is per lane and a round mixes them.
//! 5. **The refusals**: a set larger than the leaf's cap, and an id outside
//!    the vocabulary, are errors rather than truncations or reads past the
//!    end of a row; and a round's logits copy, a Flash-Next round's (GitHub
//!    #329 item 5), is refused on the 27B rather than left unwritten.
//! 6. **The probability read at a permitted temperature** (GitHub #1004)
//!    is the set's softmax with its logits divided by it, against the host's
//!    from the same logits, on the prefill's draw and per lane in a round;
//!    the draw itself never moves, and at 0 and at 1 the share is the one
//!    the leaf always reported, bit for bit.
//! 7. **The measured token** (GitHub #1001), a constrained decode's "no
//!    value": the prefill's draw reports its share of the set and itself,
//!    against the host's from the same logits, at 1 and at a temperature,
//!    while the draw beside it is section 3's bit for bit; in the set and
//!    drawn, its share is the draw's own probability, bit for bit; and a draw
//!    that measures nothing reports none.
//!
//! Explicit GPU profile (ADR 0006, GitHub #38): outside `IGNIS_GPU_PROFILE=1`
//! a missing artifact or GPU is a skip; under the profile it is a failure.

#![cfg(feature = "cuda")]

use std::path::PathBuf;

use ignis_artifact::{CudaDevice, Reader, bind_text_scope_27b, materialize};
use ignis_artifact::machine_path;
use ignis_core::KvFormat;
use ignis_core::compute::ModelConfig;
use ignis_core::gpu_profile;
use ignis_core::model_load::{Model, load_qwen38_27b};
use ignis_core::seq::{Seq, SeqPool, SeqPoolBudget};
use ignis_core::step::{
    LaneDraw, PermittedLane, SamplingParams, decode_flash_next, decode_program_batch_permitted,
    decode_program_round, prefill_program_draw, prefill_program_permitted, prefill_program_sampled,
};

fn artifact() -> PathBuf { machine_path("IGNIS_ARTIFACT_27B") }
const MAX_CONTEXT: u32 = 128;
/// The leaf's own cap (`IGNIS_MAX_PERMITTED_TOKENS`), restated here so the
/// refusal test asks for one past it rather than for a number.
const CAP: usize = 32;

fn new_pool(slot_count: u32) -> Result<SeqPool, String> {
    SeqPool::create(
        &ModelConfig::qwen38_27b(),
        &SeqPoolBudget {
            kv_format: KvFormat::Bf16,
            kv_page_group_count: MAX_CONTEXT.div_ceil(64) * slot_count,
            max_context_tokens: MAX_CONTEXT,
            slot_count,
            retained_slot_count: 0,
            retained_host_slot_count: 0,
        },
    )
}

fn prompt() -> Vec<i32> {
    (0..6).map(|i| 11 + i).collect()
}

/// Prefill `sequence` with the shared prompt, keeping the round's logits.
fn prefill(model: &Model, pool: &SeqPool, sequence: &mut Seq<'_>, logits: &mut [f32]) {
    prefill_program_sampled(
        model,
        pool,
        sequence,
        &prompt(),
        0,
        SamplingParams::greedy(),
        Some(logits),
    )
    .unwrap_or_else(|e| panic!("prefill: {e}"));
}

/// The softmax of `ids`' logits over `ids` alone — what the device reports
/// for the token it committed, computed here from the host's own copy.
fn restricted(logits: &[f32], ids: &[i32], chosen: i32) -> f64 {
    restricted_at(logits, ids, chosen, 1.0)
}

/// [`restricted`] with every logit divided by `temperature` (GitHub #1004).
fn restricted_at(logits: &[f32], ids: &[i32], chosen: i32, temperature: f64) -> f64 {
    let highest = ids
        .iter()
        .map(|&id| logits[id as usize] as f64)
        .fold(f64::NEG_INFINITY, f64::max);
    let total: f64 = ids.iter().map(|&id| ((logits[id as usize] as f64 - highest) / temperature).exp()).sum();
    let own = ((logits[chosen as usize] as f64 - highest) / temperature).exp();
    own / total
}

#[test]
#[ignore = "GPU profile only: scripts/gpu-profile.ps1"]
fn a_permitted_set_is_the_only_thing_a_lane_can_commit() {
    let path = &artifact();
    if !path.exists() && gpu_profile::skip_or_fail(&format!("artifact absent: {}", path.display())) {
        return;
    }
    let reader = Reader::open(path).unwrap_or_else(|e| panic!("open artifact: {e}"));
    let (plan, handles) = bind_text_scope_27b(&reader).unwrap_or_else(|e| panic!("bind: {e}"));
    let mut device = match CudaDevice::create(0) {
        Ok(device) => device,
        Err(e) => {
            if gpu_profile::skip_or_fail(&format!("CUDA unavailable: {e}")) {
                return;
            }
            unreachable!("skip_or_fail panics under the profile");
        }
    };
    let artifact = match materialize(&reader, &plan, &mut device, None) {
        Ok(artifact) => artifact,
        Err(e) => {
            if gpu_profile::skip_or_fail(&format!("materialize: {e}")) {
                return;
            }
            unreachable!("skip_or_fail panics under the profile");
        }
    };
    let model = load_qwen38_27b(
        &reader,
        &artifact,
        &handles,
        MAX_CONTEXT,
        MAX_CONTEXT,
        KvFormat::Bf16,
    )
    .unwrap_or_else(|e| panic!("model load: {e}"));
    // Three slots: section 6's round runs three lanes.
    let pool = new_pool(3).unwrap_or_else(|e| panic!("seq pool: {e}"));
    let vocab = ModelConfig::qwen38_27b().vocab as usize;
    let mut logits = vec![0f32; vocab];

    // ── what the prompt's own successor is with nothing in its way ───────
    let free_token = {
        let mut sequence = pool.alloc(MAX_CONTEXT).unwrap_or_else(|e| panic!("alloc: {e}"));
        prefill(&model, &pool, &mut sequence, &mut logits);
        let (tokens, probabilities) = decode_program_batch_permitted(
            &model,
            &pool,
            &mut [&mut sequence],
            &[PermittedLane { sampling: SamplingParams::greedy(), permitted: &[] }],
        )
        .unwrap_or_else(|e| panic!("unconstrained round: {e}"));
        assert_eq!(
            probabilities[0], 0.0,
            "a lane that declared no set reports no probability, rather than a \
             number computed over a set it does not have"
        );
        tokens[0]
    };
    assert!(free_token >= 0, "the free round committed a token");

    /// Prefill the shared prompt with `set` in force, then surface the
    /// successor it drew — which the following round emits.
    macro_rules! constrained_draw {
        ($set:expr, $sampling:expr) => {{
            let mut sequence = pool.alloc(MAX_CONTEXT).unwrap_or_else(|e| panic!("alloc: {e}"));
            let probability = prefill_program_permitted(
                &model,
                &pool,
                &mut sequence,
                &prompt(),
                0,
                $sampling,
                $set,
                None,
            )
            .unwrap_or_else(|e| panic!("constrained prefill: {e}"));
            let (tokens, _) = decode_program_batch_permitted(
                &model,
                &pool,
                &mut [&mut sequence],
                &[PermittedLane { sampling: SamplingParams::greedy(), permitted: &[] }],
            )
            .unwrap_or_else(|e| panic!("round after a constrained prefill: {e}"));
            (tokens[0], probability)
        }};
    }

    // ── 1. greedy takes the set's argmax, not the model's own ────────────
    // A set of ten ids that deliberately excludes the free answer: if the
    // mask did nothing, greedy would commit `free_token` again.
    let set: Vec<i32> = (0..10).map(|k| (free_token + 1 + k) % vocab as i32).collect();
    assert!(!set.contains(&free_token), "the set excludes the free answer by construction");

    let (greedy, greedy_probability) = constrained_draw!(&set, SamplingParams::greedy());
    assert!(
        set.contains(&greedy),
        "greedy committed {greedy}, which is not in its permitted set {set:?}"
    );
    assert_ne!(
        greedy, free_token,
        "and the constraint really moved it off the free answer"
    );

    // 3. The probability is the committed token's share of the set, and the
    //    host can say what that is from the same logits.
    let expected = restricted(&logits, &set, greedy);
    eprintln!(
        "ignis permitted gpu: greedy {greedy} of {set:?}, p {greedy_probability} \
         (host {expected:.6})"
    );
    assert!(
        (greedy_probability as f64 - expected).abs() < 5e-3,
        "the reported probability {greedy_probability} is the restricted softmax {expected:.6}"
    );
    // Greedy over a set takes its argmax, so the winner holds the most of it.
    for &id in &set {
        assert!(
            logits[greedy as usize] >= logits[id as usize],
            "the committed token is the set's argmax: {greedy} vs {id}"
        );
    }
    // ── 2. temperature draws from the set, and only from it ──────────────
    // Spread wide on purpose: a peaked distribution would commit the argmax
    // every round and a mask applied in the wrong place could hide behind it.
    let hot = SamplingParams {
        temperature: 2.0,
        top_k: 0,
        top_p: 1.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        seed: 0x2420_0001,
    };
    let mut drawn = std::collections::BTreeSet::new();
    for round in 0..8 {
        let mut hot = hot;
        hot.seed = 0x2420_0001 + round;
        let (token, probability) = constrained_draw!(&set, hot);
        assert!(
            set.contains(&token),
            "a temperature draw committed {token}, which is not in its permitted set {set:?}"
        );
        assert!(
            probability > 0.0 && probability <= 1.0,
            "and reports a probability: {probability}"
        );
        drawn.insert(token);
    }
    eprintln!("ignis permitted gpu: eight hot draws committed {drawn:?}");
    assert!(
        drawn.len() > 1,
        "a temperature of 2.0 over ten ids drew the same one eight times, which \
         means this is not sampling at all: {drawn:?}"
    );

    // ── 4. a constrained lane does not constrain the one beside it ───────
    let mut left = pool.alloc(MAX_CONTEXT).unwrap_or_else(|e| panic!("alloc: {e}"));
    let mut right = pool.alloc(MAX_CONTEXT).unwrap_or_else(|e| panic!("alloc: {e}"));
    prefill(&model, &pool, &mut left, &mut logits);
    prefill(&model, &pool, &mut right, &mut logits);
    // Both lanes carry the free successor now; the sets here constrain the
    // token each will emit next, and only one lane declares one.
    let (_, probabilities) = decode_program_batch_permitted(
        &model,
        &pool,
        &mut [&mut left, &mut right],
        &[
            PermittedLane { sampling: SamplingParams::greedy(), permitted: &set },
            PermittedLane { sampling: SamplingParams::greedy(), permitted: &[] },
        ],
    )
    .unwrap_or_else(|e| panic!("mixed round: {e}"));
    assert!(
        probabilities[0] > 0.0,
        "the constrained lane reported its draw's share of the set: {}",
        probabilities[0]
    );
    assert_eq!(probabilities[1], 0.0, "an unconstrained lane reports no probability");
    let (tokens, _) = decode_program_batch_permitted(
        &model,
        &pool,
        &mut [&mut left, &mut right],
        &[
            PermittedLane { sampling: SamplingParams::greedy(), permitted: &[] },
            PermittedLane { sampling: SamplingParams::greedy(), permitted: &[] },
        ],
    )
    .unwrap_or_else(|e| panic!("round after the mixed one: {e}"));
    assert!(
        set.contains(&tokens[0]),
        "the constrained lane emitted from its set: {} of {set:?}",
        tokens[0]
    );
    assert!(
        !set.contains(&tokens[1]) || tokens[1] == tokens[0],
        "and the lane beside it drew freely — the mask is per lane, and a round \
         mixes them: {}",
        tokens[1]
    );
    drop(left);
    drop(right);

    // ── 5. the refusals ──────────────────────────────────────────────────
    let mut sequence = pool.alloc(MAX_CONTEXT).unwrap_or_else(|e| panic!("alloc: {e}"));
    prefill(&model, &pool, &mut sequence, &mut logits);
    let oversized: Vec<i32> = (0..CAP as i32 + 1).collect();
    let error = decode_program_batch_permitted(
        &model,
        &pool,
        &mut [&mut sequence],
        &[PermittedLane { sampling: SamplingParams::greedy(), permitted: &oversized }],
    )
    .expect_err("a set past the cap is refused");
    assert!(error.contains("refused, never truncated"), "{error}");

    let outside = [vocab as i32];
    let error = decode_program_batch_permitted(
        &model,
        &pool,
        &mut [&mut sequence],
        &[PermittedLane { sampling: SamplingParams::greedy(), permitted: &outside }],
    )
    .expect_err("an id past the vocabulary is refused");
    assert!(error.contains("outside the vocabulary"), "{error}");

    let mut copy = vec![0u16; ModelConfig::qwen38_flash_next().vocab as usize];
    let error = decode_flash_next(
        &model,
        &pool,
        &mut [&mut sequence],
        &[(SamplingParams::greedy(), &[][..])],
        &vec![0u8; model.ngram_token_bytes()],
        Some(&mut copy),
    )
    .expect_err("the 27B refuses a round's logits copy");
    assert!(error.contains("out_logits is read on a Flash-Next load only"), "{error}");

    // ── 6. the probability read at a permitted temperature (#1004) ───────
    drop(sequence);
    // The prefill's draw: the same token at every temperature, its share the
    // set's softmax at it, and at 0 and 1 the share section 3 read.
    let tempered_draw = |temperature: f32| -> (i32, f32) {
        let mut sequence = pool.alloc(MAX_CONTEXT).unwrap_or_else(|e| panic!("alloc: {e}"));
        let draw = LaneDraw { permitted: &set, permitted_temperature: temperature, ..LaneDraw::free(SamplingParams::greedy()) };
        let drawn = prefill_program_draw(&model, &pool, &mut sequence, &prompt(), 0, 0, None, false, false, draw, None)
            .unwrap_or_else(|e| panic!("prefill at {temperature}: {e}"));
        let (tokens, _) = decode_program_batch_permitted(
            &model,
            &pool,
            &mut [&mut sequence],
            &[PermittedLane { sampling: SamplingParams::greedy(), permitted: &[] }],
        )
        .unwrap_or_else(|e| panic!("round after a prefill at {temperature}: {e}"));
        (tokens[0], drawn.probability)
    };
    assert!(greedy_probability < 1.0, "a share below 1 can move: {greedy_probability}");
    for temperature in [1.0f32, 0.0] {
        let (token, probability) = tempered_draw(temperature);
        assert_eq!(token, greedy, "at {temperature}");
        assert_eq!(
            probability.to_bits(),
            greedy_probability.to_bits(),
            "at {temperature} the share is the model's own, bit for bit: {probability} against {greedy_probability}"
        );
    }
    let mut shares = Vec::new();
    for temperature in [0.5f32, 2.0] {
        let (token, probability) = tempered_draw(temperature);
        let expected = restricted_at(&logits, &set, greedy, f64::from(temperature));
        eprintln!("ignis permitted gpu: at {temperature}, p {probability} (host {expected:.6}, at 1 {greedy_probability})");
        assert_eq!(token, greedy, "the draw never moves with the temperature: at {temperature}");
        assert!(
            (probability as f64 - expected).abs() < 5e-3,
            "at {temperature} the share {probability} is the set's softmax at it, {expected:.6}"
        );
        shares.push(probability);
    }
    assert!(shares[0] > greedy_probability && greedy_probability > shares[1], "{shares:?} around {greedy_probability}");

    // A round: each lane's share at its own temperature, staged per lane.
    // Three lanes in one state, the free successor pending in each.
    let mut lanes: Vec<_> = (0..3).map(|_| pool.alloc(MAX_CONTEXT).unwrap_or_else(|e| panic!("alloc: {e}"))).collect();
    for lane in &mut lanes {
        prefill(&model, &pool, lane, &mut logits);
    }
    let temperatures = [1.0f32, 2.0, 0.5];
    let draws: Vec<LaneDraw<'_>> = temperatures
        .iter()
        .map(|&temperature| LaneDraw { permitted: &set, permitted_temperature: temperature, ..LaneDraw::free(SamplingParams::greedy()) })
        .collect();
    let mut refs: Vec<_> = lanes.iter_mut().collect();
    let drawn = decode_program_round(&model, &pool, &mut refs, &draws, None).unwrap_or_else(|e| panic!("tempered round: {e}"));
    eprintln!("ignis permitted gpu: a round at {temperatures:?}: {drawn:?}");
    let (tokens, _) = decode_program_batch_permitted(
        &model,
        &pool,
        &mut refs,
        &[
            PermittedLane { sampling: SamplingParams::greedy(), permitted: &[] },
            PermittedLane { sampling: SamplingParams::greedy(), permitted: &[] },
            PermittedLane { sampling: SamplingParams::greedy(), permitted: &[] },
        ],
    )
    .unwrap_or_else(|e| panic!("round after the tempered one: {e}"));
    assert!(tokens.iter().all(|&token| token == tokens[0] && set.contains(&token)), "one draw at every temperature: {tokens:?}");
    assert!(drawn[0].probability < 1.0, "a share below 1 can move: {}", drawn[0].probability);
    assert!(
        drawn[2].probability > drawn[0].probability && drawn[0].probability > drawn[1].probability,
        "each lane's share at its own temperature: {drawn:?}"
    );
    drop(refs);
    drop(lanes);

    // ── 7. the measured token (#1001) ────────────────────────────────────
    // `free_token` is outside the set and the prompt's own argmax: measured
    // beside the set's draw it weighs most of the set and itself.
    let measured_draw = |permitted: &[i32], temperature: f32, measured: Option<i32>| -> (i32, f32, Option<f32>) {
        let mut sequence = pool.alloc(MAX_CONTEXT).unwrap_or_else(|e| panic!("alloc: {e}"));
        let draw = LaneDraw { permitted, permitted_temperature: temperature, measured, ..LaneDraw::free(SamplingParams::greedy()) };
        let drawn = prefill_program_draw(&model, &pool, &mut sequence, &prompt(), 0, 0, None, false, false, draw, None)
            .unwrap_or_else(|e| panic!("measured prefill at {temperature}: {e}"));
        let (tokens, _) = decode_program_batch_permitted(
            &model,
            &pool,
            &mut [&mut sequence],
            &[PermittedLane { sampling: SamplingParams::greedy(), permitted: &[] }],
        )
        .unwrap_or_else(|e| panic!("round after a measured prefill: {e}"));
        (tokens[0], drawn.probability, drawn.measured)
    };
    let mut with_it = set.clone();
    with_it.push(free_token);
    let (_, _, none) = measured_draw(&set, 1.0, None);
    assert_eq!(none, None, "a draw that measures nothing reports nothing");
    for temperature in [1.0f32, 2.0] {
        let (token, probability, share) = measured_draw(&set, temperature, Some(free_token));
        let share = share.unwrap_or_else(|| panic!("a measured draw reports its share at {temperature}"));
        let expected = restricted_at(&logits, &with_it, free_token, f64::from(temperature));
        eprintln!("ignis permitted gpu: measured {free_token} at {temperature}: share {share} (host {expected:.6}), draw {token} p {probability}");
        assert_eq!(token, greedy, "the draw is the set's, whatever it measures: at {temperature}");
        assert!(
            (share as f64 - expected).abs() < 5e-3,
            "at {temperature} the share {share} is the softmax over the set and the token, {expected:.6}"
        );
        if temperature == 1.0 {
            assert_eq!(
                probability.to_bits(),
                greedy_probability.to_bits(),
                "the draw's share of its set is section 3's, bit for bit: {probability} against {greedy_probability}"
            );
        }
    }
    let (token, probability, share) = measured_draw(&with_it, 1.0, Some(free_token));
    assert_eq!(token, free_token, "in the set, the prompt's argmax is the draw");
    assert_eq!(
        share.map(f32::to_bits),
        Some(probability.to_bits()),
        "a measured token the set names and the draw took holds the draw's own probability: {share:?} against {probability}"
    );
}
