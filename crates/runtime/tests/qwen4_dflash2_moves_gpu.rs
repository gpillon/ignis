//! A Qwen4-35B-A3B conversation that drafts with DFlash2 and leaves the
//! device drafts, once back, as if it had never left (GitHub #816), at the
//! leaf seam: the drafter's window is a state section of the sequence, and
//! the drafts its next verify round takes ride its blob.
//!
//! On a DFlash2 load (7 drafts, one lane), in BF16 KV and in hq-e8-2b, the
//! format it is served in, the reference prefills a history in two spans (the
//! whole pages, then the rest to the opener), turn N+1's new tokens, and
//! decodes greedy verify rounds. Every way the leaf moves the conversation
//! then runs the same rounds, and each round's committed tokens, its counters
//! (the drafts it verified and accepted) and the drafts it leaves for the next
//! round are the reference's, bit for bit:
//!
//! - a live sequence moved mid-decode as a whole blob (what KV-RAM holds) and
//!   a window at a time (a live move's and KV-disk's path): the first round
//!   after it verifies the drafts it would have, never a round of none;
//! - the checkpoint at the opener claimed from a device and a host retained
//!   slot and restored from its KV-RAM blob, and the prefix at the whole pages
//!   claimed and republished from its blob: the drafts the claimant's rounds
//!   propose read the window the claim carried;
//! - the same prompt sent again, its checkpoint claimed and nothing prefilled
//!   after it: the claimant drafts what the conversation that captured it
//!   drafts, so no part of the prompt is read again to rebuild the window.
//!
//! A long prompt read at the drafter floors the scheduler gives its jobs drafts
//! as one read without them, the chunks below the floor run as graphs (#974).
//!
//! The load's blob identity names its drafter, so a blob of a load with
//! another drafter, or none, is never read as this one's.
//!
//! Machine-local: the trellis artifact and its DFlash2 drafter in
//! the directory `IGNIS_QWEN4_DIR` names, 26.6 GB and
//! 0.22 GB, and a conversation recorded beside them, which CI cannot have; or,
//! under `IGNIS_TEST_QWEN4_EXPERTS=nvfp4` (GitHub #847), the file whose routed
//! experts are NVFP4 in the directory `IGNIS_QWEN4_NVFP4_DIR` names, its
//! drafter a part of the file (GitHub #851), the conversation still the
//! trellis directory's. Explicit GPU profile (ADR 0006): outside
//! `IGNIS_GPU_PROFILE=1` a missing artifact or GPU is a skip, under it a
//! failure.

#![cfg(feature = "cuda")]

use std::path::PathBuf;

use ignis_artifact::flash_next::dflash2;
use ignis_artifact::Reader;
use ignis_core::flash_next::{qwen4_test_artifact, qwen4_test_options, EngineOptions};
use ignis_core::gpu_profile;
use ignis_core::speculation::{FlashNextSpeculation, SpeculativeBackend};
use ignis_core::{BlobIdentity, DecodeParams, IdentityField, KvFormat, SpecCounters, Speculation};
use ignis_runtime::{DecodeLane, FlashNextLeaf, FlashNextModel, FlashNextSequence, StepLeaf, TransferWindow, KV_PAGE_TOKENS};

const MAX_CONTEXT: u32 = 8192;
const DRAFTS: u32 = 7;
/// The history before the opener, not a whole number of pages.
const HISTORY: usize = 1500;
/// Turn N+1's new tokens.
const NEW_TOKENS: usize = 300;
/// The rounds before a live move, and after it.
const ROUNDS: usize = 6;
/// Retained slots: 0 on the device, 1 and 2 on the host.
const DEVICE_SLOT: u32 = 0;
const HOST_SLOTS: [u32; 2] = [1, 2];

fn leaf(kv_format: KvFormat) -> Option<FlashNextLeaf> {
    let path = qwen4_test_artifact();
    if !path.exists() {
        gpu_profile::skip_or_fail(&format!("no Qwen4-35B-A3B artifact at {}", path.display()));
        return None;
    }
    let main = Reader::open(&path).expect("open the artifact");
    let drafter = dflash2::companion_path(&path, &main).expect("Qwen4-35B-A3B has a DFlash2 drafter");
    if !drafter.exists() {
        gpu_profile::skip_or_fail(&format!("no DFlash2 drafter at {}", drafter.display()));
        return None;
    }
    drop(main);
    let options = qwen4_test_options(EngineOptions {
        max_context_tokens: MAX_CONTEXT,
        kv_format,
        // Every expert on the card, as the model is served: 14 GiB holds trellis's, and
        // qwen4_test_options raises it to NVFP4's.
        expert_cache_bytes: 14 << 30,
        retained_device_slots: 1,
        retained_host_slots: 2,
        kv_ram_arena_bytes: 2 << 30,
        speculation: Some(FlashNextSpeculation::new(SpeculativeBackend::Dflash2, DRAFTS, 0).expect("valid")),
        ..EngineOptions::default()
    });
    match FlashNextLeaf::open(&path, options) {
        Ok(leaf) => Some(leaf),
        Err(e) => {
            gpu_profile::skip_or_fail(&format!("open Qwen4-35B-A3B with its DFlash2 drafter: {e}"));
            None
        }
    }
}

fn model_dir() -> PathBuf {
    ignis_core::flash_next::qwen4_dir()
}

/// A recorded conversation (`phase-a/chat4.tokens.u32` beside the artifact:
/// a chat prompt and the model's own greedy answer), so the drafts are a real
/// text's, some taken and some not; or None with a skip.
fn conversation() -> Option<Vec<u32>> {
    let path = model_dir().join("phase-a").join("chat4.tokens.u32");
    let Ok(bytes) = std::fs::read(&path) else {
        gpu_profile::skip_or_fail(&format!("no recorded conversation at {}", path.display()));
        return None;
    };
    let tokens: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    assert!(tokens.len() >= HISTORY + NEW_TOKENS, "the recorded conversation holds the history and turn N+1");
    Some(tokens)
}

/// One decode round of a lane: what it committed, its counters, and the
/// drafts it left for the next round.
#[derive(Debug, PartialEq, Eq)]
struct Round {
    tokens: Vec<u32>,
    spec: Option<SpecCounters>,
    next: Vec<u32>,
}

struct Run<'a> {
    leaf: &'a FlashNextLeaf,
    model: &'a FlashNextModel,
}

impl Run<'_> {
    fn fresh(&self) -> FlashNextSequence {
        self.leaf.allocate_sequence(self.model, MAX_CONTEXT).expect("a free lane")
    }

    fn prefill(&self, seq: &mut FlashNextSequence, tokens: &[u32], start: usize) {
        self.prefill_job(seq, tokens, start, 0, None);
    }

    /// A prompt's span as the scheduler's job gives it: its drafter floor and
    /// the prompt's token after it, with which it draws nothing.
    fn prefill_job(&self, seq: &mut FlashNextSequence, tokens: &[u32], start: usize, floor: u32, next: Option<u32>) {
        self.leaf
            .prefill(self.model, seq, tokens, start as u32, floor, next, false, false, DecodeParams::default(), &[], None, None, None)
            .unwrap_or_else(|code| panic!("prefill of {} at {start}: leaf code {code}", tokens.len()));
    }

    /// `rounds` greedy rounds of the lane alone, room for every draft.
    fn decode(&self, seq: &mut FlashNextSequence, rounds: usize) -> Vec<Round> {
        let lane = DecodeLane {
            params: DecodeParams::default(),
            remaining_tokens: 1 << 20,
            stop_ids: &[],
            permitted: &[],
            reasoning_close: None,
            checked: false,
        };
        (0..rounds)
            .map(|round| {
                let mut runs = self
                    .leaf
                    .decode(self.model, &mut [&mut *seq], std::slice::from_ref(&lane))
                    .unwrap_or_else(|code| panic!("decode round {round}: leaf code {code}"));
                let run = runs.pop().expect("one lane");
                Round { tokens: run.tokens, spec: run.spec, next: seq.pending_drafts().to_vec() }
            })
            .collect()
    }

    /// The history to the opener in two spans, as turn N reads it.
    fn history(&self, seq: &mut FlashNextSequence, tokens: &[u32]) {
        let whole = HISTORY / KV_PAGE_TOKENS as usize * KV_PAGE_TOKENS as usize;
        self.prefill(seq, &tokens[..whole], 0);
        self.prefill(seq, &tokens[whole..], whole);
    }

    /// Turn N+1 on a sequence standing at the opener: its new tokens, then
    /// `rounds` rounds.
    fn finish(&self, mut seq: FlashNextSequence, new: &[u32], rounds: usize) -> Vec<Round> {
        self.prefill(&mut seq, new, HISTORY);
        let out = self.decode(&mut seq, rounds);
        self.leaf.release_sequence(self.model, seq);
        out
    }

    /// A blob of `bytes` in the arena, filled by `write`.
    fn blob(&self, bytes: u64, write: impl FnOnce(&mut [u8]) -> Result<(), i32>) -> ignis_core::seq::ArenaBuffer {
        assert!(self.leaf.host_blob_fits(bytes), "a {bytes}-byte blob fits the arena");
        let mut buf = self.leaf.alloc_snapshot_buf(bytes).unwrap_or_else(|code| panic!("arena span: {code}"));
        write(buf.as_mut()).unwrap_or_else(|code| panic!("blob write: leaf code {code}"));
        buf
    }
}

/// The rounds a lane draws as it would never have moved: the same tokens,
/// counters and next drafts, round by round.
fn assert_same_rounds(got: &[Round], want: &[Round], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: rounds");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g, w, "{what}: round {i} is not the never-moved conversation's");
    }
}

/// GitHub #974: the leaf hands each span's drafter floor to the program. A
/// prompt of three 2,048-token chunks and the rest, read at the floor the
/// scheduler gives its jobs (its end less the window), runs the chunks below
/// the floor as graphs, where the same read without floors runs none, and
/// decodes the same rounds, drafts included.
fn a_floored_prompt_drafts_as_a_tapped_one(run: &Run<'_>, text: &[u32], label: &str) {
    const CHUNK: usize = 2048;
    let prompt: Vec<u32> = text.iter().copied().cycle().take(3 * CHUNK + 741).collect();
    let floor = prompt.len() as u32 - ignis_core::speculation::DFLASH2_WINDOW_TOKENS as u32;
    let graphed = || run.leaf.counter_source().read().prefill_graphs.graphed;
    let read = |floor: u32| {
        let before = graphed();
        let mut seq = run.fresh();
        for (i, span) in prompt.chunks(CHUNK).enumerate() {
            run.prefill_job(&mut seq, span, i * CHUNK, floor, prompt.get((i + 1) * CHUNK).copied());
        }
        let graphs = graphed() - before;
        let rounds = run.decode(&mut seq, ROUNDS);
        run.leaf.release_sequence(run.model, seq);
        (graphs, rounds)
    };
    let (none, tapped) = read(0);
    let (below, floored) = read(floor);
    assert_eq!((none, below), (0, 2), "{label}: the chunks run as graphs with no floor, and at the prompt's");
    assert!(tapped.iter().any(|r| r.spec.is_some_and(|s| s.accepted > 0)), "{label}: the long prompt's drafts land");
    assert_same_rounds(&floored, &tapped, &format!("{label}, a prompt read at its drafter floor"));
}

fn moves_draft_as_never_moved(kv_format: KvFormat) {
    let Some(text) = conversation() else { return };
    let Some(leaf) = leaf(kv_format) else { return };
    let model = leaf.load_model().expect("load the model");

    // ADR 0029's identity names the drafter: no blob of a load with another
    // drafter, or with none, is read as this one's.
    let identity = leaf.blob_identity();
    assert_eq!(identity.drafter, Some(Speculation::new(SpeculativeBackend::Dflash2, DRAFTS).unwrap()));
    assert_eq!(identity.layout_version, 0x103, "the program's layout, whose block carries the drafts");
    let no_drafter = BlobIdentity { drafter: None, ..identity };
    assert_eq!(identity.accepts(&no_drafter).expect_err("a load without the drafter").field, IdentityField::Drafter);

    let run = Run { leaf: &leaf, model: &model };
    let (tokens, new) = (&text[..HISTORY], &text[HISTORY..HISTORY + NEW_TOKENS]);
    let label = format!("{kv_format:?}");

    // The reference: never moved.
    let mut seq = run.fresh();
    run.history(&mut seq, tokens);
    let reference = run.finish(seq, new, 2 * ROUNDS);
    let drafted: u32 = reference.iter().filter_map(|r| r.spec).map(|s| s.drafted).sum();
    let accepted: u32 = reference.iter().filter_map(|r| r.spec).map(|s| s.accepted).sum();
    assert!(accepted > 0, "{label}: the drafter's drafts land ({accepted} of {drafted})");
    assert!(!reference[ROUNDS - 1].next.is_empty(), "{label}: the round before the move leaves drafts");
    println!(
        "{label}: {} tokens in {} rounds, {accepted} of {drafted} drafts accepted",
        reference.iter().map(|r| r.tokens.len()).sum::<usize>(),
        reference.len()
    );

    // A live sequence moved mid-decode as a whole blob, and a window at a
    // time, then decoded on.
    for windowed in [false, true] {
        let what = format!("{label}, a live sequence moved {}", if windowed { "a window at a time" } else { "whole" });
        let mut seq = run.fresh();
        run.history(&mut seq, tokens);
        run.prefill(&mut seq, new, HISTORY);
        let mut rounds = run.decode(&mut seq, ROUNDS);
        let bytes = leaf.snapshot_bytes(&model, &seq).expect("snapshot size");
        let mut back = run.fresh();
        if windowed {
            // 7 MiB windows: none lines up with a section, the first holds the block.
            let window = 7 << 20;
            let mut buf = leaf.alloc_snapshot_buf(bytes).unwrap_or_else(|code| panic!("arena span: {code}"));
            let at = |offset: u64| TransferWindow { offset, bytes: window.min(bytes - offset), blob_bytes: bytes };
            for offset in (0..bytes).step_by(window as usize) {
                let w = at(offset);
                let dst = &mut buf.as_mut()[offset as usize..(offset + w.bytes) as usize];
                leaf.snapshot_window(&model, &seq, w, dst).unwrap_or_else(|code| panic!("{what}: snapshot window: {code}"));
            }
            let fence = leaf.transfer_fence(&model).expect("fence");
            leaf.transfer_wait(&model, fence).expect("the windows out");
            leaf.release_sequence(&model, seq);
            for offset in (0..bytes).step_by(window as usize) {
                let w = at(offset);
                let src = &buf.as_mut()[offset as usize..(offset + w.bytes) as usize];
                leaf.restore_window(&model, &mut back, w, src).unwrap_or_else(|code| panic!("{what}: restore window: {code}"));
            }
            let fence = leaf.transfer_fence(&model).expect("fence");
            leaf.transfer_wait(&model, fence).expect("the windows in");
        } else {
            let blob = run.blob(bytes, |dst| leaf.snapshot_into(&model, &seq, dst));
            leaf.release_sequence(&model, seq);
            leaf.restore_sequence(&model, &mut back, &blob).expect("restore the live sequence");
        }
        assert_eq!(back.pending_drafts(), reference[ROUNDS - 1].next.as_slice(), "{what}: the drafts came back with it");
        rounds.extend(run.decode(&mut back, ROUNDS));
        leaf.release_sequence(&model, back);
        let first = rounds[ROUNDS].spec.expect("a verify round");
        assert!(first.drafted > 0, "{what}: the first round back drafts");
        assert_same_rounds(&rounds, &reference, &what);
    }

    // Turn N: the prefix at the whole pages, checkpoints at the opener.
    let whole = HISTORY / KV_PAGE_TOKENS as usize * KV_PAGE_TOKENS as usize;
    let mut turn = run.fresh();
    run.prefill(&mut turn, &tokens[..whole], 0);
    let prefix = leaf.publish_prefix(&model, &mut turn, whole as u32, HOST_SLOTS[0]).expect("publish the prefix");
    run.prefill(&mut turn, &tokens[whole..], whole);
    let on_host = leaf.capture_checkpoint(&model, &mut turn, HISTORY as u32, HOST_SLOTS[1]).expect("capture (host)");
    let on_device = leaf.capture_checkpoint(&model, &mut turn, HISTORY as u32, DEVICE_SLOT).expect("capture (device)");
    // A prompt that ends at the opener, sent again: turn N decodes on as if it
    // had captured nothing, and a claimant of its checkpoint, which prefills
    // nothing (its first token is the checkpoint's own draw), drafts what turn
    // N drafts. Its window came with the claim: nothing of the prompt is read
    // again to rebuild it.
    let at_opener = run.decode(&mut turn, 2 * ROUNDS);
    leaf.release_sequence(&model, turn);
    assert!(at_opener.iter().any(|r| r.spec.is_some_and(|s| s.accepted > 0)), "{label}: turn N's drafts land");
    for (slot, checkpoint) in [("host", &on_host), ("device", &on_device)] {
        let (mut seq, _) = leaf.allocate_sequence_from_checkpoint(&model, MAX_CONTEXT, checkpoint).expect("claim");
        let rounds = run.decode(&mut seq, 2 * ROUNDS);
        leaf.release_sequence(&model, seq);
        assert_same_rounds(&rounds, &at_opener, &format!("{label}, the same prompt again, its checkpoint claimed from a {slot} slot"));
    }
    for (slot, checkpoint) in [("host", &on_host), ("device", &on_device)] {
        let (seq, _) = leaf.allocate_sequence_from_checkpoint(&model, MAX_CONTEXT, checkpoint).expect("claim");
        assert_same_rounds(&run.finish(seq, new, 2 * ROUNDS), &reference, &format!("{label}, the checkpoint claimed from a {slot} slot"));
    }
    let bytes = leaf.checkpoint_snapshot_bytes(&model, &on_host).expect("checkpoint blob size");
    let blob = run.blob(bytes, |dst| leaf.checkpoint_snapshot_into(&model, &on_host, dst));
    drop((on_host, on_device));
    let mut seq = run.fresh();
    leaf.restore_sequence(&model, &mut seq, &blob).expect("restore the checkpoint blob");
    drop(blob);
    assert_same_rounds(&run.finish(seq, new, 2 * ROUNDS), &reference, &format!("{label}, the checkpoint from KV-RAM"));

    let mut seq = leaf.allocate_sequence_shared(&model, MAX_CONTEXT, &prefix).expect("claim the prefix");
    run.prefill(&mut seq, &tokens[whole..], whole);
    assert_same_rounds(&run.finish(seq, new, 2 * ROUNDS), &reference, &format!("{label}, the prefix claimed"));
    let bytes = leaf.prefix_snapshot_bytes(&model, &prefix).expect("prefix blob size");
    let blob = run.blob(bytes, |dst| leaf.prefix_snapshot_into(&model, &prefix, dst));
    leaf.release_prefix(&model, prefix);
    let mut carrier = leaf.allocate_sequence(&model, whole as u32 + KV_PAGE_TOKENS).expect("a carrier");
    leaf.restore_sequence(&model, &mut carrier, &blob).expect("restore the prefix blob");
    drop(blob);
    let prefix = leaf.publish_prefix(&model, &mut carrier, whole as u32, HOST_SLOTS[0]).expect("republish");
    leaf.release_sequence(&model, carrier);
    let mut seq = leaf.allocate_sequence_shared(&model, MAX_CONTEXT, &prefix).expect("claim the republished prefix");
    leaf.release_prefix(&model, prefix);
    run.prefill(&mut seq, &tokens[whole..], whole);
    assert_same_rounds(&run.finish(seq, new, 2 * ROUNDS), &reference, &format!("{label}, the prefix back from KV-RAM"));

    a_floored_prompt_drafts_as_a_tapped_one(&run, &text, &label);

    let (capacity, used) = leaf.kv_ram_arena_stats();
    assert_eq!(used, 0, "{label}: every blob went back to the {capacity}-byte arena");
    leaf.release_model(model);
}

#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact and its DFlash2 drafter"]
fn a_moved_conversation_drafts_as_one_never_moved_bf16() {
    moves_draft_as_never_moved(KvFormat::Bf16);
}

#[test]
#[ignore = "GPU profile only: the real Qwen4-35B-A3B artifact and its DFlash2 drafter"]
fn a_moved_conversation_drafts_as_one_never_moved_hq_e8_2b() {
    moves_draft_as_never_moved(KvFormat::HqE8_2b);
}
