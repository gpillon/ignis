//! Qwen4-35B-A3B's DFlash2 drafter fed by the program it drafts for (GitHub
//! #814), on the real artifacts: the trellis main container and the
//! drafter's container beside it, or, under `IGNIS_TEST_QWEN4_EXPERTS=nvfp4`
//! (GitHub #847), the program's feeding on the file whose routed experts are
//! NVFP4, its drafter a part of the file (GitHub #851).
//!
//! - **The program feeds it.** A DFlash2 load taps the attention input of the
//!   layers the drafter reads while it reads a prompt and in every verify
//!   round, and drafts each lane's next round from them: the text is the one
//!   without drafting under the near-tie rule (ADR 0056), drafting does not
//!   collapse to the anchor alone, and the window a run of verify rounds left
//!   proposes what a window fed by reading the same text proposes, up to a
//!   near tie. The text is read, and the window fed, on the route that
//!   computed the run's (`support/logit_drift.rs`'s `near_tie_route`): the
//!   prompt route where it reads the experts with a round's 16-bit
//!   activations (the trellis file under `IGNIS_MOE_PREFILL=f16`); where it
//!   reads them with fewer bits -- the NVFP4 file's 4-bit activations, the
//!   trellis file's integer route, its default since GitHub #940 -- the
//!   prompt prefilled and the rest walked through one-token rounds, each draw
//!   pinned to the text.
//! - **It proposes the reference's drafts.** On the recorded texts
//!   (#813's dump, in the directory `IGNIS_QWEN4_TEXTS` names),
//!   at the positions a reference file names (`IGNIS_QWEN4_DFLASH2_REFERENCE`,
//!   [`ignis_core::dflash2_reference`]), ignis's drafts are the reference's
//!   up to a near tie. The reference today is ignis's FP64 oracle of the
//!   published architecture (`examples/qwen4_dflash2_reference.rs`), **not
//!   the drafter's publisher's code**, whose run waits on the owner's yes;
//!   the test says which one it read.
//!
//! CI cannot have the artifacts (26.6 GB and 0.22 GB) or the dump (1.9 GB).
//! Machine-local, explicit GPU profile (ADR 0006):
//! `cargo test -p ignis-core --features cuda --test qwen4_dflash2_drafts_gpu -- --ignored`.
//! The model directory is the one `IGNIS_QWEN4_DIR` names, and the NVFP4
//! file's the one `IGNIS_QWEN4_NVFP4_DIR` names.

#![cfg(feature = "cuda")]

use std::path::Path;

use ignis_artifact::flash_next::{self, dflash2, FlashNextGeometry, QWEN4_35B_A3B_MODEL_ID};
use ignis_artifact::{machine_path, Reader};
use ignis_core::dflash2_readout::{Dflash2Proposal, TOP_K};
use ignis_core::dflash2_reference::{Record, Reference, Verdict};
use ignis_core::flash_next::{artifact_in, qwen4_test_artifact, qwen4_test_options, EngineOptions, FlashNextEngine};
use ignis_core::flash_next_dflash2::Dflash2Load;
use ignis_core::model_load::{plan_flash_next_reservations, IgnisModelReservations};
use ignis_core::gpu_profile;
use ignis_core::speculation::{FlashNextSpeculation, SpeculativeBackend};
use ignis_core::step::SamplingParams;

#[path = "support/logit_drift.rs"]
mod logit_drift;

use logit_drift::{near_tie_route, near_tie_row, prompt_experts, Divergence, NearTieRoute};

const DRAFTS: u32 = 7;

fn read_u32s(path: &Path) -> Option<Vec<u32>> {
    let bytes = std::fs::read(path).ok()?;
    Some(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// A recorded text of the dump: its tokens (a prompt and the engine's greedy
/// continuation), or None with a skip.
fn text(name: &str) -> Option<Vec<u32>> {
    let path = machine_path("IGNIS_QWEN4_TEXTS").join(format!("{name}.tokens.u32"));
    let tokens = read_u32s(&path);
    if tokens.is_none() {
        gpu_profile::skip_or_fail(&format!("no recorded text at {}", path.display()));
    }
    tokens
}

/// A DFlash2 load of [`qwen4_test_artifact`]: the trellis file, or under
/// `IGNIS_TEST_QWEN4_EXPERTS=nvfp4` the NVFP4 one with a cache of every
/// expert (GitHub #847).
fn engine(decode_lanes: u32, max_context_tokens: u32) -> Option<FlashNextEngine> {
    engine_with(decode_lanes, max_context_tokens, true, EngineOptions::default().prefill_chunk_tokens)
}

/// [`engine`], its rounds replayed from captured graphs or run eagerly, at a prefill chunk.
fn engine_with(decode_lanes: u32, max_context_tokens: u32, capture_graphs: bool, prefill_chunk_tokens: u32) -> Option<FlashNextEngine> {
    let options = qwen4_test_options(options(decode_lanes, max_context_tokens, capture_graphs, prefill_chunk_tokens));
    load(&qwen4_test_artifact(), options)
}

/// The options of a DFlash2 load at the drafter's block.
fn options(decode_lanes: u32, max_context_tokens: u32, capture_graphs: bool, prefill_chunk_tokens: u32) -> EngineOptions {
    let speculation = FlashNextSpeculation::new(SpeculativeBackend::Dflash2, DRAFTS, 0).expect("valid");
    EngineOptions {
        max_context_tokens,
        decode_lanes,
        speculation: Some(speculation),
        capture_graphs,
        prefill_chunk_tokens,
        ..EngineOptions::default()
    }
}

/// The load of the main container at `path`, or None with a skip.
fn load(path: &Path, options: EngineOptions) -> Option<FlashNextEngine> {
    match FlashNextEngine::load_artifact(path, options) {
        Ok(engine) => Some(engine),
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("load Qwen4-35B-A3B with its DFlash2 drafter: {e}"));
            None
        }
    }
}

/// A readout as a record of the rule: its drafts, its candidates and the
/// scores of the row its own walk took each draft from.
fn record_of(proposal: &Dflash2Proposal, position: u64, anchor: u32) -> Record {
    let walk = proposal.walk();
    let window = proposal.window();
    let mut pred = 0usize;
    let mut scores = Vec::with_capacity(window);
    for (column, &succ) in walk.iter().enumerate() {
        scores.push((0..TOP_K).map(|s| proposal.score(column, pred, s)).collect());
        pred = succ;
    }
    Record {
        text: String::new(),
        position,
        anchor,
        drafts: proposal.drafts.iter().map(|&d| d as u32).collect(),
        candidates: (0..window).map(|c| proposal.candidates(c).iter().map(|&t| t as u32).collect()).collect(),
        scores,
        logits: proposal.candidate_logits.chunks_exact(TOP_K).map(<[f32]>::to_vec).collect(),
        runners_up: Vec::new(),
    }
}

fn bf16_ulp(x: f32) -> f32 {
    ignis_core::dflash2_reference::bf16_ulp(x)
}

/// How many of `drafts` the text's own next tokens confirm, in order.
fn confirmed(drafts: &[u32], next: &[u32]) -> usize {
    drafts.iter().zip(next).take_while(|(a, b)| a == b).count()
}

/// The leaf's plan of a Qwen4-35B-A3B load (`ignis_model_plan_reservations`: no weight placed) at
/// `speculation` over `decode_lanes`, with `dflash2` its drafter: of the trellis file whatever
/// `IGNIS_TEST_QWEN4_EXPERTS` names, the refusals it holds being the drafter's.
fn plan(
    speculation: Option<FlashNextSpeculation>,
    decode_lanes: u32,
    dflash2: impl FnOnce(Dflash2Load) -> Dflash2Load,
) -> Option<Result<IgnisModelReservations, String>> {
    let path = artifact_in(&ignis_core::flash_next::qwen4_dir());
    let Ok(main) = Reader::open(&path) else {
        gpu_profile::skip_or_fail(&format!("no Qwen4-35B-A3B artifact at {}", path.display()));
        return None;
    };
    let geometry = FlashNextGeometry::of(&main).expect("its geometry");
    let fn_plan = flash_next::bind_as(&main, QWEN4_35B_A3B_MODEL_ID, &geometry).expect("its plan");
    let opened = match dflash2::open(&path, &main, &geometry) {
        Ok(opened) => opened,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("no DFlash2 drafter beside the artifact: {e}"));
            return None;
        }
    };
    let drafts = speculation.is_some_and(|s| s.backend() == SpeculativeBackend::Dflash2);
    let load = drafts.then(|| dflash2(Dflash2Load::planned(&opened).expect("the drafter's load")));
    let options = EngineOptions { max_context_tokens: 8192, decode_lanes, speculation, ..EngineOptions::default() };
    Some(plan_flash_next_reservations(&fn_plan, &geometry, options.load_shape(), None, None, load.as_ref()))
}

/// A DFlash2 load the program cannot run is refused by name before anything is placed: taps
/// that read no layer of the model or one layer twice, more drafts than the drafter proposes.
/// GitHub #815: lanes whose round fits no draft in the row budget plan, their rounds one-token
/// rounds that still feed the window. A load that does not draft with it plans no line for it.
#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifacts"]
fn a_dflash2_load_the_program_cannot_run_is_refused_by_name_and_one_without_plans_nothing() {
    let dflash2 = |k| FlashNextSpeculation::new(SpeculativeBackend::Dflash2, k, 0).ok();
    let Some(planned) = plan(dflash2(DRAFTS), 3, |load| load) else { return };
    let planned = planned.expect("the drafter's own load");
    assert!(planned.drafter_round_bytes > 0, "{planned:?}");
    for (inputs, named) in [(vec![20, 24, 28, 32, 40], "layer 40"), (vec![20, 24, 24, 32, 36], "an earlier tap")] {
        let err = plan(dflash2(DRAFTS), 3, |load| load.with_attention_inputs(inputs.clone())).unwrap().unwrap_err();
        assert!(err.contains(named), "{inputs:?}: {err}");
    }
    // The verify round's own bound names it first; the drafter's is the same seven.
    let err = plan(dflash2(8), 3, |load| load).unwrap().unwrap_err();
    assert!(err.contains("8 tokens") && err.contains("1..7"), "{err}");
    let eight = plan(dflash2(DRAFTS), 8, |load| load).unwrap().expect("eight lanes, five of them stepping aside");
    assert!(eight.drafter_round_bytes >= planned.drafter_round_bytes, "{eight:?}");
    for speculation in [None, FlashNextSpeculation::new(SpeculativeBackend::VerifyOnly, 3, 0).ok()] {
        let off = plan(speculation, 3, |load| load).unwrap().expect("a load without the drafter");
        assert_eq!(off.drafter_round_bytes, 0, "{speculation:?}: {off:?}");
    }
}

/// The window a run left standing at `seq` against the one reading `prompt`, its committed
/// `emitted` and its pending token feeds: the same drafts, or apart at a near tie of the latter's.
/// The reading is the route's that fed the run's window past the prompt (`near_tie_route`, GitHub
/// #847, #940): the whole text prefilled where the prompt reads the experts as a round does
/// (trellis ones on the f16 prefill route); where it reads them with fewer bits (NVFP4 ones, or
/// trellis ones on the integer route) [`walked_window`].
fn same_window(engine: &mut FlashNextEngine, standing: (Dflash2Proposal, u32), prompt: &[u32], emitted: &[u32], what: &str) {
    let (proposal, pending) = standing;
    let route = near_tie_route(prompt_experts(engine), emitted.len());
    let frontier = prompt.len() + emitted.len();
    let reference = match route {
        NearTieRoute::Prompt => {
            let mut text = prompt.to_vec();
            text.extend_from_slice(emitted);
            text.push(pending);
            let fresh = engine.dflash2_proposals(&text, &[frontier]).expect("the fresh readout");
            let (anchor, fresh) = fresh.into_iter().next().expect("the readout at the frontier");
            if anchor != pending {
                println!("{what}: reading the text draws {anchor}, the run left {pending} pending: no comparison");
                return;
            }
            fresh
        }
        NearTieRoute::Writing => walked_window(engine, prompt, emitted, pending, what),
    };
    let ours: Vec<u32> = proposal.drafts.iter().map(|&d| d as u32).collect();
    let verdict = record_of(&reference, frontier as u64, pending).verdict(&ours);
    println!("{what}: the run's window proposes {ours:?}, the {}'s {:?}: {verdict:?}", route.name(), reference.drafts);
    assert!(verdict.holds(), "{what}: {verdict:?}");
}

/// The window the writing route leaves after `prompt` and `emitted` with `pending` pending:
/// `prompt` prefilled, its draw `emitted`'s first token, then one-token rounds of one lane along
/// `emitted`, each draw pinned to the text's next token (`pending` the last) by a permitted set of
/// that one id. The rounds tap the drafter's layers before the set masks the draw, so the window
/// holds what rounds that drew the text freely leave; run eagerly, as a round with a permitted set
/// runs, where the run's rounds replayed their graphs.
fn walked_window(engine: &FlashNextEngine, prompt: &[u32], emitted: &[u32], pending: u32, what: &str) -> Dflash2Proposal {
    let (seq, context, _) = engine.span(prompt, None, None).expect("the prompt");
    assert_eq!(seq.pending_token(), Some(emitted[0] as i32), "{what}: the prompt draws the run's first token");
    let (mut seqs, mut contexts) = (vec![seq], vec![context]);
    for (at, &token) in emitted.iter().enumerate() {
        let next = emitted.get(at + 1).copied().unwrap_or(pending);
        let pinned = [next as i32];
        let drawn = engine
            .decode_standing(&mut seqs, &mut contexts, &[(SamplingParams::greedy(), &pinned[..])], None)
            .unwrap_or_else(|e| panic!("{what}: the walk's round {at}: {e}"));
        assert_eq!(drawn[0].0, token as i32, "{what}: the walk's round {at} consumed another token");
        assert_eq!(seqs[0].pending_token(), Some(next as i32), "{what}: the walk's round {at} drew past its pin");
    }
    engine.dflash2_proposal_of(&seqs[0]).expect("the walked readout")
}

#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifacts"]
fn the_program_feeds_the_drafter_while_it_reads_a_prompt_and_in_a_verify_round() {
    let (Some(code), Some(chat)) = (text("code0"), text("chat4")) else { return };
    const TOKENS: usize = 96;
    let prompts = vec![code[..1024].to_vec(), chat[..1024].to_vec()];
    let rounds_of = |run: &ignis_core::flash_next::SpeculativeRun<'_>| -> Vec<Vec<(u32, u32)>> {
        run.rounds.iter().map(|round| round.iter().map(|lane| (lane.extent, lane.committed)).collect()).collect()
    };
    let (on, rounds) = {
        let Some(mut engine) = engine(2, 8192) else { return };
        let planned = engine.planned();
        assert_eq!(planned, engine.reserved(), "the load holds what it planned");
        assert!(planned.drafter_round_bytes > 0, "the drafter's round line: {planned:?}");
        // Every width's round and verify round replay their graphs, the drafter inside them.
        assert_eq!(engine.graphs_ready(), 0b11, "{:?}", engine.graph_error());
        assert_eq!(engine.verify_graphs_ready().expect("stats"), 0b11);

        let off = engine.generate(&prompts, TOKENS).expect("drafting off");
        let run = engine.generate_speculative(&prompts, TOKENS, None).expect("drafting with DFlash2");
        let on = run.tokens.clone();
        let rounds = rounds_of(&run);

        // Drafting does not collapse: a round whose drafts the program fed commits more than its anchor.
        let (mut drafted, mut committed) = (0usize, 0usize);
        for lane in rounds.iter().flatten().filter(|(extent, _)| *extent > 0) {
            drafted += 1;
            committed += lane.1 as usize;
        }
        let per_round = committed as f64 / drafted.max(1) as f64;
        println!("DFlash2 rounds with drafts: {drafted}, {per_round:.2} tokens committed a round");
        assert!(drafted > 0 && per_round >= 1.5, "drafting collapsed: {per_round:.2} tokens a round over {drafted} rounds");

        // The window a run of verify rounds left proposes what a window fed by reading the same text proposes.
        let standing: Vec<(Dflash2Proposal, u32)> = run
            .sequences
            .iter()
            .map(|seq| {
                let pending = seq.pending_token().expect("a pending token") as u32;
                (engine.dflash2_proposal_of(seq).expect("the standing readout"), pending)
            })
            .collect();
        drop(run);
        for (lane, (prompt, standing)) in prompts.iter().zip(standing).enumerate() {
            same_window(&mut engine, standing, prompt, &on[lane], &format!("verify rounds, lane {lane}"));
        }

        // And so does the one a run of one-token rounds left, each of whose lanes joins its window.
        // On the NVFP4 file the reading is itself one lane's one-token rounds ([`walked_window`]),
        // so there this holds the same feeder's rounds replayed from their graphs, drawing freely,
        // to its rounds run eagerly and pinned: graph against eager, not two feeders, which the
        // verify rounds above compare.
        let (standing, emitted) = {
            let (seq, context, _) = engine.span(&prompts[0], None, None).expect("the prompt");
            let (mut seqs, mut contexts) = (vec![seq], vec![context]);
            let mut emitted = Vec::new();
            for _ in 0..24 {
                let drawn = engine
                    .decode_standing(&mut seqs, &mut contexts, &[(SamplingParams::greedy(), &[][..])], None)
                    .expect("a one-token round");
                emitted.push(drawn[0].0 as u32);
            }
            assert_eq!(seqs[0].stats().position as usize, prompts[0].len() + emitted.len());
            let pending = seqs[0].pending_token().expect("a pending token") as u32;
            ((engine.dflash2_proposal_of(&seqs[0]).expect("the standing readout"), pending), emitted)
        };
        same_window(&mut engine, standing, &prompts[0], &emitted, "one-token rounds");

        // The text: drafting off's, or apart at a near tie the route that computed the picks rates
        // (`near_tie_route`, GitHub #847, #940): the prompt route where it reads the experts as a
        // round does, the writing route where it reads them with fewer bits (NVFP4 experts, trellis
        // ones on the integer route). The writing route is drafting off's own row, read one lane wide where
        // drafting off ran two, so it never sides with drafting on (`Divergence::judge`): a row
        // that depended on its round's width would.
        for (lane, ((prompt, a), b)) in prompts.iter().zip(&off).zip(&on).enumerate() {
            let Some(at) = a.iter().zip(b).position(|(x, y)| x != y) else {
                assert_eq!(a.len(), b.len(), "lane {lane}: lengths");
                continue;
            };
            let route = near_tie_route(prompt_experts(&engine), at);
            let d = Divergence::of(&near_tie_row(&mut engine, route, prompt, &a[..at]), a[at], b[at]);
            let line = format!(
                "lane {lane}: diverges at {at}: off {} on {}, {} gap {} (ulp {})",
                a[at],
                b[at],
                route.name(),
                d.gap,
                d.ulp
            );
            println!("{line}");
            if let Err(why) = d.judge(route, ignis_core::dflash2_reference::NEAR_TIE_ULPS) {
                panic!("{line}: {why}");
            }
        }
        (on, rounds)
    };

    // Run eagerly, the same rounds commit the same tokens: the graphs replay what the eager rounds run.
    let Some(eager) = engine_with(2, 8192, false, EngineOptions::default().prefill_chunk_tokens) else { return };
    assert_eq!(eager.verify_graphs_ready().expect("stats"), 0, "an eager load captures nothing");
    let run = eager.generate_speculative(&prompts, TOKENS, None).expect("drafting with DFlash2, eagerly");
    assert_eq!(run.tokens, on, "the eager rounds' text");
    assert_eq!(rounds_of(&run), rounds, "the eager rounds' extents and commits");
}

/// `count` positions of a recorded text's taps from `first`, BF16 `[count][width]`.
fn recorded_taps(name: &str, first: usize, count: usize, width: usize) -> Option<Vec<u16>> {
    use std::io::{Read, Seek, SeekFrom};
    let path = machine_path("IGNIS_QWEN4_TEXTS").join(format!("{name}.taps.bf16"));
    let mut file = std::fs::File::open(&path).ok()?;
    file.seek(SeekFrom::Start((first * width * 2) as u64)).ok()?;
    let mut bytes = vec![0u8; count * width * 2];
    file.read_exact(&mut bytes).ok()?;
    Some(bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect())
}

#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifacts and a reference file"]
fn ignis_proposes_the_reference_drafts_on_the_recorded_texts() {
    let path = machine_path("IGNIS_QWEN4_DFLASH2_REFERENCE");
    let reference = match Reference::read(&path) {
        Ok(reference) => reference,
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("no reference drafts: {e}"));
            return;
        }
    };
    println!(
        "reference: {} ({}), {} records",
        reference.provenance.producer,
        if reference.provenance.publisher { "the drafter's publisher's code" } else { "NOT the publisher's code" },
        reference.records.len()
    );
    assert_eq!(reference.window, DRAFTS, "the reference proposes the drafter's block");
    // The drafter alone on the reference's inputs: its window holds the recorded taps of the 2,048
    // positions before each record's (the program's own are the other test's), in a load whose
    // prefill chunk holds a whole window. On the trellis file whatever `IGNIS_TEST_QWEN4_EXPERTS`
    // names: the drafter alone on recorded taps reads no routed expert.
    let trellis = artifact_in(&ignis_core::flash_next::qwen4_dir());
    let Some(engine) = load(&trellis, options(1, 32_768, true, 2048)) else { return };
    const WINDOW: usize = 2048;
    let width = 5 * 2048;

    let (mut same, mut ties, mut differs) = (0usize, 0usize, Vec::new());
    let (mut ours_confirmed, mut theirs_confirmed) = (0usize, 0usize);
    // How far ignis's head logits sit from the reference's on the tokens both list, by draft column,
    // in BF16 ulps -- each column's head reads the block's hidden alone, whatever the walk -- for
    // records whose window has wrapped its ring and for the others.
    let mut drift: [Vec<Vec<f32>>; 2] = [vec![Vec::new(); DRAFTS as usize], vec![Vec::new(); DRAFTS as usize]];
    for record in &reference.records {
        let Some(tokens) = text(&record.text) else { return };
        let p = record.position as usize;
        let first = p.saturating_sub(WINDOW);
        let Some(taps) = recorded_taps(&record.text, first, p - first, width) else {
            gpu_profile::skip_or_fail(&format!("no recorded taps of {}", record.text));
            return;
        };
        let proposal = engine.dflash2_proposal_from_taps(&taps, first as u64, record.anchor).expect("the readout");
        let ours: Vec<u32> = proposal.drafts.iter().map(|&d| d as u32).collect();
        let next = &tokens[(p + 1).min(tokens.len())..];
        ours_confirmed += confirmed(&ours, next);
        theirs_confirmed += confirmed(&record.drafts, next);
        for (column, spread) in drift[usize::from(p >= WINDOW)].iter_mut().enumerate() {
            for (i, &token) in proposal.candidates(column).iter().enumerate() {
                let token = token as u32;
                let listed = record.candidates[column].iter().position(|&c| c == token).map(|j| record.logits[column][j]);
                if let Some(theirs) = listed.or_else(|| record.runners_up[column].iter().find(|r| r.0 == token).map(|r| r.1)) {
                    let mine = proposal.candidate_logits[column * TOP_K + i];
                    spread.push((mine - theirs).abs() / bf16_ulp(mine.abs().max(theirs.abs())));
                }
            }
        }
        match record.verdict(&ours) {
            Verdict::Same => same += 1,
            tie @ Verdict::NearTie { .. } => {
                ties += 1;
                println!("{} at {p}: {tie:?}", record.text);
            }
            verdict => {
                let column = if let Verdict::Differs { column, .. } = verdict { column } else { 0 };
                let mine = record_of(&proposal, record.position, record.anchor);
                differs.push(format!(
                    "{} at {p}: ours {ours:?}, theirs {:?}: {verdict:?}; ignis's column {column}: candidates {:?}, logits {:?}, scores {:?}",
                    record.text, record.drafts, mine.candidates[column], mine.logits[column], mine.scores[column]
                ));
            }
        }
    }
    let compared = same + ties + differs.len();
    println!("{compared} proposals compared: {same} the same, {ties} apart at a near tie, {} apart", differs.len());
    println!(
        "drafts the text confirms, a proposal: ignis {:.3}, reference {:.3} (add 1 for the token a round adds)",
        ours_confirmed as f64 / compared.max(1) as f64,
        theirs_confirmed as f64 / compared.max(1) as f64
    );
    for (wrapped, table) in drift.iter_mut().enumerate() {
        for (column, spread) in table.iter_mut().enumerate() {
            spread.sort_by(f32::total_cmp);
            let at = |q: f64| spread.get(((spread.len() as f64 - 1.0) * q) as usize).copied().unwrap_or(f32::NAN);
            println!(
                "{} records, draft column {column}: head logits apart by a median {:.1}, 90th percentile {:.1}, most {:.1}                  BF16 ulps over {} shared tokens",
                if wrapped == 1 { "wrapped" } else { "unwrapped" },
                at(0.5),
                at(0.9),
                at(1.0),
                spread.len()
            );
        }
    }
    for line in &differs {
        println!("{line}");
    }
    assert!(compared == reference.records.len(), "every record compared");
    assert!(differs.is_empty(), "{} proposals apart past a near tie", differs.len());
}
