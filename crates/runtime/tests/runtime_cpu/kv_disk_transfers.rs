//! Spec vram-budget/03 (ADR 0045) -- KV-disk through `RuntimeCompute` on a
//! CPU: a stub leaf whose sequences are byte vectors, windowed like a real
//! one, and the real store (a temp directory, real files, real IO threads).
//!
//! What this holds the adapter to: a blob spilled a window at a time and
//! read back is the same blob, its source given up only when the header
//! commits the file; a file torn, corrupt or foreign is never restored; a
//! spill's source keeps its bytes when the spill fails or is abandoned; the
//! n-gram table's prefill gathers go before the tier's IO; a restore is
//! fed onto the device in order, a slice of the move-in pace at a time
//! (GitHub #309); and a spill from KV-RAM hands the writer every window at
//! once, wakes the engine as it lands, and gives way with its source kept
//! (GitHub #828); and a file saved by a load at one context is read, or
//! refused by name, by a load whose context adaptation lowered (#843).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use ignis_core::compute::ModelFamily;
use ignis_core::identity::MatchKey;
use ignis_core::ngram_table::GatherGate;
use ignis_core::scheduler::{DiskBlob, DiskBlobMeta, DiskEvent, DiskOp, DiskOutcome, DiskSource, DiskTarget};
use ignis_core::{ArtifactHash, BlobIdentity, Compute, DecodeJob, DecodeParams, KvFormat, RopeSetting};
use ignis_runtime::kv_disk::{self, DiskIdentity, DiskStore, FileHeader, Refusal, HEADER_BYTES};
use ignis_runtime::{Model, RuntimeCompute, TransferPace, TransferWindow};

use crate::byte_leaf;
use byte_leaf::{decode, prefill, ByteLeaf, BLOB_BYTES, WINDOW};

fn identity() -> DiskIdentity {
    DiskIdentity {
        model_id: "stub".to_string(),
        artifact: [3; 32],
        kv_format: 1,
        layout_version: 7,
        drafter: String::new(),
        sidecar_sha256: None,
        rope_scaling: [0; 4],
    }
}

fn temp_location(tag: &str) -> std::path::PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "ignis-kv-disk-transfers-{tag}-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::remove_dir_all(&path);
    path
}

/// A temp location, removed when it drops -- after the adapter, which is
/// declared before it in [`Rig`].
struct TempDir(std::path::PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Rig {
    compute: RuntimeCompute<ByteLeaf>,
    leaf: Arc<ByteLeaf>,
    gate: GatherGate,
    location: std::path::PathBuf,
    _cleanup: TempDir,
}

fn new_rig(tag: &str) -> Rig {
    new_rig_paced(tag, TransferPace::default())
}

/// A rig whose moves onto the device are fed at `pace` (GitHub #309).
fn new_rig_paced(tag: &str, pace: TransferPace) -> Rig {
    new_rig_with(tag, pace, WINDOW)
}

/// [`new_rig_paced`] with windows of `window` bytes.
fn new_rig_with(tag: &str, pace: TransferPace, window: u64) -> Rig {
    new_rig_of(tag, pace, window, identity())
}

/// A rig whose store is a load's of `load` identity (#843).
fn new_rig_under(tag: &str, load: DiskIdentity) -> Rig {
    new_rig_of(tag, TransferPace::default(), WINDOW, load)
}

/// [`new_rig_with`] under the `load` identity.
fn new_rig_of(tag: &str, pace: TransferPace, window: u64, load: DiskIdentity) -> Rig {
    let location = temp_location(tag);
    let leaf = Arc::new(ByteLeaf::new());
    let model = Arc::new(Model::load(Arc::clone(&leaf)).unwrap());
    let gate = GatherGate::default();
    let store = DiskStore::open_with(
        &location,
        1 << 30,
        load,
        gate.clone(),
        Box::new(|| Ok(100 << 30)),
        window,
        10 << 30,
    )
    .unwrap()
    .unwrap();
    let staging: Vec<ignis_runtime::StagingWindow> = (0..kv_disk::STAGING_WINDOWS)
        .map(|_| Box::new(ignis_artifact::AlignedBuffer::new(window as usize).unwrap()) as ignis_runtime::StagingWindow)
        .collect();
    let compute = RuntimeCompute::new(model, 0).with_kv_disk(store, staging).with_transfer_pace(pace);
    let cleanup = TempDir(location.clone());
    Rig { compute, leaf, gate, location, _cleanup: cleanup }
}

fn live_meta() -> DiskBlobMeta {
    DiskBlobMeta {
        key: MatchKey::empty(),
        tokens: 5,
    }
}

/// Advance until `blob`'s transfer ends; its outcome, and how many advances.
fn run(compute: &RuntimeCompute<ByteLeaf>, blob: DiskBlob) -> (DiskOutcome, usize) {
    for step in 1..10_000 {
        if let Some(event) = compute.disk_advance().into_iter().find(|e| e.blob == blob) {
            return (event.outcome, step);
        }
        std::thread::sleep(Duration::from_micros(50));
    }
    panic!("the transfer of {blob:?} never ended");
}

fn files_in(rig: &Rig) -> Vec<String> {
    let root = rig.location.join(kv_disk::DIR_NAME);
    let mut names = Vec::new();
    for dir in std::fs::read_dir(root).unwrap().flatten() {
        for file in std::fs::read_dir(dir.path()).unwrap().flatten() {
            names.push(file.file_name().to_string_lossy().into_owned());
        }
    }
    names.retain(|n| n != "lock");
    names.sort();
    names
}

/// The files left once the deletes already queued have run: a transfer that
/// ends queues its file's delete on the IO thread, which runs it after.
fn files_once_deleted(rig: &Rig) -> Vec<String> {
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        let names = files_in(rig);
        if names.is_empty() || std::time::Instant::now() > deadline {
            return names;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Advances the disk queue until `done` holds or 5 s pass, then returns so the
/// test asserts the end state: a fixed count of rounds is too few when a sleep
/// of 1 ms lasts 15 ms and work is still queued on the IO thread. 5 s is the
/// deadline of `files_once_deleted`, far past any drain and short enough that
/// an end state that never comes fails the assertion after it, not a hang.
fn advance_until(rig: &Rig, done: impl Fn(&Rig) -> bool) {
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while !done(rig) && std::time::Instant::now() < deadline {
        rig.compute.disk_advance();
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn file_of(rig: &Rig, name: &str) -> std::path::PathBuf {
    let root = rig.location.join(kv_disk::DIR_NAME);
    let dir = std::fs::read_dir(root).unwrap().flatten().next().unwrap().path();
    dir.join(name)
}

// ── the round trip ──────────────────────────────────────────────────────────

#[test]
fn a_live_sequence_spilled_and_restored_a_window_at_a_time_continues_as_if_it_never_moved() {
    let rig = new_rig("roundtrip");
    let (a, b) = (1, 2);
    prefill(&rig.compute, a);
    prefill(&rig.compute, b);
    decode(&rig.compute, a, 3);
    decode(&rig.compute, b, 3);

    let blob = DiskBlob::Live(a);
    assert_eq!(rig.compute.disk_spill(blob, DiskSource::Device, live_meta()).unwrap(), BLOB_BYTES as u64);
    let released_before = rig.leaf.calls.lock().unwrap().released;
    let (outcome, steps) = run(&rig.compute, blob);
    let file_bytes = ignis_core::disk::disk_file_bytes(BLOB_BYTES as u64);
    assert_eq!(outcome, DiskOutcome::Spilled { bytes: file_bytes });
    assert!(steps >= 6, "six windows, at most one new one an advance: {steps}");
    assert_eq!(
        rig.leaf.calls.lock().unwrap().released,
        released_before + 1,
        "the device sequence is released with the commit, not before"
    );
    assert_eq!(files_in(&rig), vec!["live-1.kv"]);
    let on_disk = std::fs::metadata(file_of(&rig, "live-1.kv")).unwrap().len();
    assert_eq!(on_disk, file_bytes, "a header page, then the blob padded to a sector");
    let windows = rig.leaf.calls.lock().unwrap().snapshot_windows.clone();
    assert_eq!(windows.len(), 6);
    assert_eq!(windows[5], TransferWindow { offset: 5 * WINDOW, bytes: 1000, blob_bytes: BLOB_BYTES as u64 });

    rig.compute
        .disk_restore(blob, DiskTarget::Sequence { request: a, context_tokens: 64 })
        .unwrap();
    let (outcome, _) = run(&rig.compute, blob);
    assert!(matches!(outcome, DiskOutcome::Restored { .. }), "{outcome:?}");
    assert_eq!(rig.leaf.calls.lock().unwrap().restore_windows.len(), 6);
    assert_eq!(decode(&rig.compute, a, 5).len(), 5, "A decodes again on its restored sequence");
    assert!(files_once_deleted(&rig).is_empty(), "a live file goes once it has landed");
}

#[test]
fn the_restored_bytes_are_the_spilled_bytes() {
    // The stub's token hashes the whole sequence, so a restored sequence
    // that decodes what an unmoved copy of it decodes holds its bytes.
    let rig = new_rig("bytes");
    let twin = new_rig("bytes-twin");
    for r in [&rig, &twin] {
        prefill(&r.compute, 1);
        decode(&r.compute, 1, 4);
    }
    let blob = DiskBlob::Live(1);
    rig.compute.disk_spill(blob, DiskSource::Device, live_meta()).unwrap();
    assert!(matches!(run(&rig.compute, blob).0, DiskOutcome::Spilled { .. }));
    rig.compute
        .disk_restore(blob, DiskTarget::Sequence { request: 1, context_tokens: 64 })
        .unwrap();
    assert!(matches!(run(&rig.compute, blob).0, DiskOutcome::Restored { .. }));
    assert_eq!(decode(&rig.compute, 1, 6), decode(&twin.compute, 1, 6));
}

#[test]
fn a_kv_ram_blob_spills_from_its_span_and_comes_back_onto_the_device() {
    let rig = new_rig("kvram");
    let twin = new_rig("kvram-twin");
    for r in [&rig, &twin] {
        prefill(&r.compute, 4);
        decode(&r.compute, 4, 2);
    }
    rig.compute.evict(4).unwrap();
    let blob = DiskBlob::Live(4);
    rig.compute.disk_spill(blob, DiskSource::KvRam, live_meta()).unwrap();
    assert!(matches!(run(&rig.compute, blob).0, DiskOutcome::Spilled { .. }));
    assert!(rig.compute.restore(4, 64).is_err(), "KV-RAM gave its blob up with the commit");
    rig.compute
        .disk_restore(blob, DiskTarget::Sequence { request: 4, context_tokens: 64 })
        .unwrap();
    assert!(matches!(run(&rig.compute, blob).0, DiskOutcome::Restored { .. }));
    assert_eq!(decode(&rig.compute, 4, 5), decode(&twin.compute, 4, 5));
}

// ── AC 15: torn, corrupt and foreign files are never restored ───────────────

fn spilled(tag: &str) -> Rig {
    let rig = new_rig(tag);
    prefill(&rig.compute, 1);
    let blob = DiskBlob::Live(1);
    rig.compute.disk_spill(blob, DiskSource::Device, live_meta()).unwrap();
    assert!(matches!(run(&rig.compute, blob).0, DiskOutcome::Spilled { .. }));
    rig
}

fn refused(rig: &Rig) {
    let blob = DiskBlob::Live(1);
    rig.compute
        .disk_restore(blob, DiskTarget::Sequence { request: 1, context_tokens: 64 })
        .unwrap();
    let (outcome, _) = run(&rig.compute, blob);
    assert_eq!(outcome, DiskOutcome::Failed { op: DiskOp::Read });
    assert!(
        rig.leaf.calls.lock().unwrap().restore_windows.len() < 6,
        "the restore never completed"
    );
    assert!(
        rig.compute.decode_step(&[DecodeJob {
            request: 1,
            lane: 0,
            params: DecodeParams::default(),
            remaining_tokens: 1,
            permitted: None,
            reasoning_close: None,
            anchor_emitted: false,
            emits_draw: false,
            checked: false,
        }])
        .is_err(),
        "and no sequence was handed back for the request"
    );
}

#[test]
fn a_torn_file_with_no_header_is_never_restored() {
    let rig = spilled("torn");
    let path = file_of(&rig, "live-1.kv");
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[..HEADER_BYTES].fill(0);
    std::fs::write(&path, bytes).unwrap();
    refused(&rig);
}

#[test]
fn a_flipped_byte_in_a_window_is_never_restored() {
    for window in [0usize, 3, 5] {
        let rig = spilled(&format!("flip-{window}"));
        let path = file_of(&rig, "live-1.kv");
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[HEADER_BYTES + window * WINDOW as usize + 17] ^= 0x40;
        std::fs::write(&path, bytes).unwrap();
        refused(&rig);
        let fed = rig.leaf.calls.lock().unwrap().restore_windows.len();
        assert!(fed <= window, "window {window} failed its CRC before it was fed (fed {fed})");
    }
}

#[test]
fn a_header_naming_another_load_is_never_restored() {
    let rig = spilled("foreign");
    let path = file_of(&rig, "live-1.kv");
    let mut bytes = std::fs::read(&path).unwrap();
    let mut header = FileHeader::decode(&bytes[..HEADER_BYTES]).unwrap();
    header.identity.model_id = "another-model".to_string();
    bytes[..HEADER_BYTES].copy_from_slice(&header.encode().unwrap());
    std::fs::write(&path, bytes).unwrap();
    refused(&rig);
    assert!(rig.leaf.calls.lock().unwrap().restore_windows.is_empty(), "refused before any byte moved");
}

// ── #843: saved under one context, resumed under an adapted, smaller one ────

/// The KV-disk identity of a load of `family` at `context`, under an `auto`
/// rotary table, as the load computes it (`DiskIdentity::of_load` over the
/// table `auto` resolves at that context, ADR 0057).
fn identity_at(family: ModelFamily, context: u32) -> DiskIdentity {
    let blob = BlobIdentity::of_flash_next_load(ArtifactHash::from_bytes([3; 32]), KvFormat::HqE8_2b, None, None, 0x103);
    let rope = RopeSetting::Auto.resolve(context, family.trained_positions()).expect("a context auto resolves");
    DiskIdentity::of_load(family.model_id(), &blob, rope, None)
}

/// #843: a conversation saved to KV-disk by a load at the context the
/// `rtx5090` profile gives, resumed by a load whose context an expert model's
/// adaptation lowered: Qwen4-35B-A3B's 1,048,576 to 917,504, Flash-Next's
/// 589,824 to 524,288. A later load never meets an earlier one's file (each
/// load's directory goes with it, and a start removes what a dead one left),
/// so the one way the two can meet is the saved file itself in the resuming
/// load's directory, which this puts there. The file's identity names no
/// context, only the rotary table a context resolves: Qwen4-35B-A3B's is the
/// same at both, so the file is read and the conversation decodes as one that
/// never moved; Flash-Next's is not, so the file is refused by name, before
/// any byte reaches the device, and no sequence is handed back.
#[test]
fn a_file_saved_at_the_profiles_context_is_read_or_refused_by_name_at_an_adapted_one() {
    for (family, configured, lowered) in [(ModelFamily::Qwen4_35bA3b, 1_048_576, 917_504), (ModelFamily::FlashNext, 589_824, 524_288)] {
        let (saved_under, resumed_under) = (identity_at(family, configured), identity_at(family, lowered));
        let saving = new_rig_under(&format!("{family:?}-saving"), saved_under.clone());
        let resuming = new_rig_under(&format!("{family:?}-resuming"), resumed_under.clone());
        let unmoved = new_rig(&format!("{family:?}-unmoved"));
        for rig in [&saving, &resuming, &unmoved] {
            prefill(&rig.compute, 1);
            decode(&rig.compute, 1, 3);
        }
        // Each load saves the same conversation; the resuming load's file is
        // then the saving load's.
        let blob = DiskBlob::Live(1);
        for rig in [&saving, &resuming] {
            rig.compute.disk_spill(blob, DiskSource::Device, live_meta()).unwrap();
            assert!(matches!(run(&rig.compute, blob).0, DiskOutcome::Spilled { .. }), "{family:?}");
        }
        let own = std::fs::read(file_of(&resuming, "live-1.kv")).unwrap();
        let saved = std::fs::read(file_of(&saving, "live-1.kv")).unwrap();
        std::fs::write(file_of(&resuming, "live-1.kv"), &saved).unwrap();
        let expected = FileHeader::decode(&own[..HEADER_BYTES]).unwrap();
        let read = FileHeader::decode(&saved[..HEADER_BYTES]).unwrap().check(&resumed_under, &expected);

        resuming.compute.disk_restore(blob, DiskTarget::Sequence { request: 1, context_tokens: lowered }).unwrap();
        let (outcome, _) = run(&resuming.compute, blob);
        if family == ModelFamily::Qwen4_35bA3b {
            assert_eq!(saved_under, resumed_under, "the table is the linear one at both contexts");
            assert_eq!(read, Ok(()));
            assert!(matches!(outcome, DiskOutcome::Restored { .. }), "{outcome:?}");
            assert_eq!(decode(&resuming.compute, 1, 5), decode(&unmoved.compute, 1, 5), "read as it was saved");
        } else {
            assert_ne!(saved_under.rope_scaling, resumed_under.rope_scaling, "YaRN 2.25 against 2.0");
            assert_eq!(DiskIdentity { rope_scaling: resumed_under.rope_scaling, ..saved_under.clone() }, resumed_under, "and nothing else");
            assert_eq!(read, Err(Refusal::Foreign("rope scaling")));
            assert_eq!(read.unwrap_err().to_string(), "the file was taken under another load: its rope scaling differs");
            assert_eq!(outcome, DiskOutcome::Failed { op: DiskOp::Read });
            assert!(resuming.leaf.calls.lock().unwrap().restore_windows.is_empty(), "refused before any byte moved");
            let job = DecodeJob {
                request: 1,
                lane: 0,
                params: DecodeParams::default(),
                remaining_tokens: 1,
                permitted: None,
                reasoning_close: None,
                anchor_emitted: false,
                emits_draw: false,
                checked: false,
            };
            assert!(resuming.compute.decode_step(&[job]).is_err(), "and no sequence was handed back for the request");
        }
    }
}

// ── a spill that does not happen leaves its source as it was ────────────────

/// AC 21: a spill the scheduler discards mid-write (its request was
/// cancelled) deletes its file and frees the KV-RAM span it was writing
/// from: nothing is put back under a request that is gone.
#[test]
fn a_discarded_spill_deletes_its_file_and_frees_its_source() {
    let rig = new_rig("abandon");
    prefill(&rig.compute, 1);
    decode(&rig.compute, 1, 2);
    rig.compute.evict(1).unwrap();
    let blob = DiskBlob::Live(1);
    rig.compute.disk_spill(blob, DiskSource::KvRam, live_meta()).unwrap();
    rig.compute.disk_advance();
    rig.compute.disk_discard(blob);
    advance_until(&rig, |rig| files_in(rig).is_empty());
    assert!(files_in(&rig).is_empty(), "its file is deleted once its writes drained");
    assert!(rig.compute.restore(1, 64).is_err(), "the KV-RAM span went with the discard, not back to the map");
}

// ── GitHub #828: a spill from KV-RAM runs at the disk's speed ───────────────

/// A waker counting its calls.
fn counting_waker(rig: &Rig) -> Arc<AtomicU64> {
    let woken = Arc::new(AtomicU64::new(0));
    let wake = Arc::clone(&woken);
    rig.compute.set_transfer_waker(Arc::new(move || {
        wake.fetch_add(1, Ordering::SeqCst);
    }));
    woken
}

/// Wait, advancing nothing, until `woken` has counted `calls`, or 5 s pass.
fn until_woken(woken: &AtomicU64, calls: u64) {
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while woken.load(Ordering::SeqCst) < calls && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(woken.load(Ordering::SeqCst), calls, "the waker was called {calls} times");
}

#[test]
fn a_kv_ram_spill_hands_the_writer_every_window_as_it_starts_and_commits_on_its_wakes() {
    // Six windows, all handed to the writer by the spill itself, so a spill
    // started in an advance that leaves the engine idle still moves: each
    // wakes the engine as it lands, with no advance between. The advance on
    // the sixth wake queues the header, which wakes it once more; the advance
    // on that wake commits the file. Two advances in all, each on a wake.
    let rig = new_rig("kvram-together");
    let twin = new_rig("kvram-together-twin");
    for r in [&rig, &twin] {
        prefill(&r.compute, 4);
        decode(&r.compute, 4, 2);
    }
    rig.compute.evict(4).unwrap();
    let woken = counting_waker(&rig);
    let blob = DiskBlob::Live(4);
    rig.compute.disk_spill(blob, DiskSource::KvRam, live_meta()).unwrap();
    until_woken(&woken, 6);
    assert!(rig.compute.disk_advance().is_empty(), "the header is written last");
    until_woken(&woken, 7);
    let ended = rig.compute.disk_advance();
    assert_eq!(ended.len(), 1, "the second advance commits it: {ended:?}");
    assert!(matches!(ended[0].outcome, DiskOutcome::Spilled { .. }), "{ended:?}");
    rig.compute
        .disk_restore(blob, DiskTarget::Sequence { request: 4, context_tokens: 64 })
        .unwrap();
    assert!(matches!(run(&rig.compute, blob).0, DiskOutcome::Restored { .. }));
    assert_eq!(decode(&rig.compute, 4, 5), decode(&twin.compute, 4, 5), "and the file holds the same sequence");
}

#[test]
fn a_kv_ram_window_waiting_for_a_staging_slot_moves_on_the_wake_of_the_transfer_that_frees_it() {
    // Each blob one window whose tail is not whole sectors, so a spill from
    // KV-RAM writes it through a staging slot. Both slots hold the windows of
    // two spills from the device, their writes queued behind a pending
    // gather, and the KV-RAM spill finds none free. The device spills are
    // discarded: their writes, dropped unrun, wake the engine as they end,
    // and the advance on that gives their slots back and hands the KV-RAM
    // window to the writer, which commits on its own wakes. Nothing advances
    // but on a wake.
    let rig = new_rig_with("kvram-slot", TransferPace::UNPACED, 64 << 10);
    for r in [1, 2, 3] {
        prefill(&rig.compute, r);
    }
    let held = rig.gate.enter();
    for r in [1, 2] {
        rig.compute.disk_spill(DiskBlob::Live(r), DiskSource::Device, live_meta()).unwrap();
    }
    for _ in 0..3 {
        assert!(rig.compute.disk_advance().is_empty());
    }
    assert_eq!(rig.compute.disk_staging_busy(), 2, "both slots hold a device window");
    rig.compute.evict(3).unwrap();
    let woken = counting_waker(&rig);
    let blob = DiskBlob::Live(3);
    rig.compute.disk_spill(blob, DiskSource::KvRam, live_meta()).unwrap();
    for r in [1, 2] {
        rig.compute.disk_discard(DiskBlob::Live(r));
    }
    until_woken(&woken, 2);
    drop(held);
    assert!(rig.compute.disk_advance().is_empty(), "the advance on the wake hands the KV-RAM window over");
    until_woken(&woken, 3);
    assert!(rig.compute.disk_advance().is_empty(), "the header is written last");
    until_woken(&woken, 4);
    let ended = rig.compute.disk_advance();
    assert_eq!(ended.len(), 1, "{ended:?}");
    assert!(matches!(ended[0].outcome, DiskOutcome::Spilled { .. }), "{ended:?}");
}

#[test]
fn a_withdrawal_that_finds_no_spill_under_way_is_reported_at_the_next_advance() {
    // The scheduler withdraws only a spill it holds under way, and waits for
    // the report: one that finds none is reported all the same.
    let rig = new_rig("withdraw-none");
    let blob = DiskBlob::Checkpoint(9);
    rig.compute.disk_withdraw(blob);
    let ended = rig.compute.disk_advance();
    assert_eq!(ended, vec![DiskEvent { blob, outcome: DiskOutcome::Failed { op: DiskOp::Write } }]);
}

#[test]
fn a_withdrawn_kv_ram_spill_drops_its_queued_windows_and_has_its_span_back_when_reported() {
    // Every window queued behind a pending gather, then the spill withdrawn
    // for a live move: once the gather is done the windows are dropped
    // unwritten, the file goes, and the spill is reported failed only once
    // its span is back in KV-RAM, where the blob comes back onto the device
    // from.
    let rig = new_rig("withdraw");
    let twin = new_rig("withdraw-twin");
    for r in [&rig, &twin] {
        prefill(&r.compute, 1);
        decode(&r.compute, 1, 2);
    }
    rig.compute.evict(1).unwrap();
    let blob = DiskBlob::Live(1);
    let held = rig.gate.enter();
    rig.compute.disk_spill(blob, DiskSource::KvRam, live_meta()).unwrap();
    rig.compute.disk_advance();
    rig.compute.disk_withdraw(blob);
    drop(held);
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    let mut ended = Vec::new();
    while ended.is_empty() && std::time::Instant::now() < deadline {
        ended.extend(rig.compute.disk_advance());
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(ended.len(), 1, "{ended:?}");
    assert_eq!(ended[0].outcome, DiskOutcome::Failed { op: DiskOp::Write });
    assert!(rig.compute.restore(1, 64).is_ok(), "the span was back when it was reported");
    assert!(files_once_deleted(&rig).is_empty(), "the file went");
    assert_eq!(decode(&rig.compute, 1, 5), decode(&twin.compute, 1, 5), "and the blob is the sequence's own");
}

// ── AC 22: the n-gram table goes first ──────────────────────────────────────

#[test]
fn a_spill_issues_no_io_while_a_prefill_gather_is_pending() {
    let rig = new_rig("gate");
    prefill(&rig.compute, 1);
    let held = rig.gate.enter();
    let blob = DiskBlob::Live(1);
    rig.compute.disk_spill(blob, DiskSource::Device, live_meta()).unwrap();
    for _ in 0..50 {
        assert!(rig.compute.disk_advance().is_empty(), "nothing lands while the gather is pending");
        std::thread::sleep(Duration::from_millis(1));
    }
    let copied = rig.leaf.calls.lock().unwrap().snapshot_windows.len();
    assert!(copied <= kv_disk::STAGING_WINDOWS, "the copies wait on the writes the gate holds: {copied}");
    drop(held);
    assert!(matches!(run(&rig.compute, blob).0, DiskOutcome::Spilled { .. }));
}

#[test]
fn the_directory_goes_with_the_adapter() {
    let rig = new_rig("shutdown");
    prefill(&rig.compute, 1);
    let blob = DiskBlob::Live(1);
    rig.compute.disk_spill(blob, DiskSource::Device, live_meta()).unwrap();
    rig.compute.disk_advance();
    let root = rig.location.join(kv_disk::DIR_NAME);
    assert_eq!(std::fs::read_dir(&root).unwrap().count(), 1);
    let Rig { compute, _cleanup, .. } = rig;
    drop(compute);
    assert_eq!(
        std::fs::read_dir(&root).unwrap().count(),
        0,
        "a clean shutdown removes the process's directory, a spill under way included"
    );
}

// ── GitHub #309: a restore's feed is paced ──────────────────────────────────

/// Advance until `rig`'s leaf has been fed `windows` restore windows.
fn until_fed(rig: &Rig, windows: usize) {
    for _ in 0..10_000 {
        if rig.leaf.calls.lock().unwrap().restore_windows.len() >= windows {
            return;
        }
        rig.compute.disk_advance();
        std::thread::sleep(Duration::from_micros(50));
    }
    panic!("the restore never fed {windows} window(s)");
}

#[test]
fn a_restore_is_fed_in_order_a_slice_of_the_move_in_pace_at_a_time() {
    let pace = TransferPace { move_in_bytes: 4096, move_out_bytes: 4096 };
    let rig = new_rig_paced("paced", pace);
    let twin = new_rig("paced-twin");
    for r in [&rig, &twin] {
        prefill(&r.compute, 1);
        decode(&r.compute, 1, 3);
    }
    let blob = DiskBlob::Live(1);
    rig.compute.disk_spill(blob, DiskSource::Device, live_meta()).unwrap();
    assert!(matches!(run(&rig.compute, blob).0, DiskOutcome::Spilled { .. }));
    rig.compute
        .disk_restore(blob, DiskTarget::Sequence { request: 1, context_tokens: 64 })
        .unwrap();
    assert!(matches!(run(&rig.compute, blob).0, DiskOutcome::Restored { .. }));
    let fed = rig.leaf.calls.lock().unwrap().restore_windows.clone();
    let mut next = 0;
    for slice in &fed {
        assert_eq!(slice.offset, next, "slices in the blob's order");
        assert!(slice.bytes <= 4096, "no slice over the pace: {slice:?}");
        next += slice.bytes;
    }
    assert_eq!(next, BLOB_BYTES as u64, "the whole blob, once");
    assert_eq!(fed.len(), 11, "each 8 KiB window in two slices, the last 1,000 bytes in one");
    assert_eq!(decode(&rig.compute, 1, 6), decode(&twin.compute, 1, 6), "and it is the same sequence");
}

#[test]
fn one_slice_of_a_restore_is_on_the_link_at_a_time() {
    let rig = new_rig_paced("one-slice", TransferPace { move_in_bytes: 4096, move_out_bytes: 4096 });
    prefill(&rig.compute, 1);
    let blob = DiskBlob::Live(1);
    rig.compute.disk_spill(blob, DiskSource::Device, live_meta()).unwrap();
    assert!(matches!(run(&rig.compute, blob).0, DiskOutcome::Spilled { .. }));
    rig.leaf.hold_fences();
    rig.compute
        .disk_restore(blob, DiskTarget::Sequence { request: 1, context_tokens: 64 })
        .unwrap();
    until_fed(&rig, 1);
    for _ in 0..50 {
        assert!(rig.compute.disk_advance().is_empty());
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(
        rig.leaf.calls.lock().unwrap().restore_windows.len(),
        1,
        "the next slice waits for the one on the link to land, both windows read or not"
    );
    rig.leaf.release_fences();
    assert!(matches!(run(&rig.compute, blob).0, DiskOutcome::Restored { .. }));
}

// ── GitHub #310: a spill's device copies are paced ─────────────────────────

#[test]
fn a_spill_from_the_device_is_copied_in_order_a_slice_of_the_move_out_pace_at_a_time() {
    let rig = new_rig_paced("spill-paced", TransferPace { move_in_bytes: 4096, move_out_bytes: 4096 });
    let twin = new_rig("spill-paced-twin");
    for r in [&rig, &twin] {
        prefill(&r.compute, 1);
        decode(&r.compute, 1, 3);
    }
    let blob = DiskBlob::Live(1);
    rig.compute.disk_spill(blob, DiskSource::Device, live_meta()).unwrap();
    let (outcome, advances) = run(&rig.compute, blob);
    assert!(matches!(outcome, DiskOutcome::Spilled { .. }));
    let copied = rig.leaf.calls.lock().unwrap().snapshot_windows.clone();
    let mut next = 0;
    for slice in &copied {
        assert_eq!(slice.offset, next, "slices in the blob's order");
        assert!(slice.bytes <= 4096, "no slice over the pace: {slice:?}");
        next += slice.bytes;
    }
    assert_eq!(next, BLOB_BYTES as u64, "the whole blob, once");
    assert_eq!(copied.len(), 11, "each 8 KiB window in two slices, the last 1,000 bytes in one");
    assert!(advances >= copied.len(), "at most one new slice an advance: {advances} advances");
    rig.compute
        .disk_restore(blob, DiskTarget::Sequence { request: 1, context_tokens: 64 })
        .unwrap();
    assert!(matches!(run(&rig.compute, blob).0, DiskOutcome::Restored { .. }));
    assert_eq!(decode(&rig.compute, 1, 6), decode(&twin.compute, 1, 6), "and the file holds the same sequence");
}

#[test]
fn one_slice_of_a_spill_is_on_the_link_at_a_time() {
    let rig = new_rig_paced("spill-one-slice", TransferPace { move_in_bytes: 4096, move_out_bytes: 4096 });
    prefill(&rig.compute, 1);
    rig.leaf.hold_fences();
    let blob = DiskBlob::Live(1);
    rig.compute.disk_spill(blob, DiskSource::Device, live_meta()).unwrap();
    let mut ended = Vec::new();
    for _ in 0..50 {
        ended.extend(rig.compute.disk_advance());
        std::thread::sleep(Duration::from_millis(1));
    }
    let copied = rig.leaf.calls.lock().unwrap().snapshot_windows.len();
    // Released before anything is asserted: an adapter dropped with a copy
    // still on the link waits for it.
    rig.leaf.release_fences();
    assert!(ended.is_empty(), "nothing ends while its copy is on the link");
    assert_eq!(copied, 1, "the next slice waits for the one on the link to land, a staging slot free or not");
    assert!(matches!(run(&rig.compute, blob).0, DiskOutcome::Spilled { .. }));
}

/// Advance until `rig`'s leaf has copied `slices` spill slices off the device.
fn until_copied(rig: &Rig, slices: usize) {
    for _ in 0..10_000 {
        if rig.leaf.calls.lock().unwrap().snapshot_windows.len() >= slices {
            return;
        }
        rig.compute.disk_advance();
        std::thread::sleep(Duration::from_micros(50));
    }
    panic!("the spill never copied {slices} slice(s)");
}

#[test]
fn a_spill_abandoned_mid_window_gives_its_staging_back() {
    let rig = new_rig_paced("spill-abandon", TransferPace { move_in_bytes: 4096, move_out_bytes: 4096 });
    prefill(&rig.compute, 1);
    let blob = DiskBlob::Live(1);
    rig.compute.disk_spill(blob, DiskSource::Device, live_meta()).unwrap();
    // The window's first slice lands at once; its second stays on the link.
    until_copied(&rig, 1);
    rig.leaf.hold_fences();
    until_copied(&rig, 2);
    let busy = rig.compute.disk_staging_busy();
    rig.compute.disk_discard(blob);
    let waited = rig.leaf.calls.lock().unwrap().waits;
    rig.leaf.release_fences();
    advance_until(&rig, |rig| rig.compute.disk_staging_busy() == 0 && files_in(rig).is_empty());
    assert!(busy > 0, "a window was half copied");
    assert_eq!(waited, 0, "the model thread did not wait for the slice on the link");
    assert_eq!(rig.compute.disk_staging_busy(), 0, "every staging window came back once its slice landed");
    assert!(files_in(&rig).is_empty(), "and the file went");
}

#[test]
fn a_spill_failing_mid_window_gives_its_staging_back() {
    let rig = new_rig_paced("spill-fail", TransferPace { move_in_bytes: 4096, move_out_bytes: 4096 });
    prefill(&rig.compute, 1);
    let blob = DiskBlob::Live(1);
    rig.compute.disk_spill(blob, DiskSource::Device, live_meta()).unwrap();
    until_copied(&rig, 1);
    rig.leaf.fail_windows(true);
    let (outcome, _) = run(&rig.compute, blob);
    rig.leaf.fail_windows(false);
    assert!(matches!(outcome, DiskOutcome::Failed { op: DiskOp::Write }), "{outcome:?}");
    advance_until(&rig, |rig| rig.compute.disk_staging_busy() == 0);
    assert_eq!(rig.compute.disk_staging_busy(), 0, "the half-copied window's slot came back");
    assert_eq!(decode(&rig.compute, 1, 1).len(), 1, "and the sequence is still the request's");
}

#[test]
fn a_restore_abandoned_mid_feed_gives_its_staging_back() {
    let rig = new_rig("abandon-feed");
    prefill(&rig.compute, 1);
    let blob = DiskBlob::Live(1);
    rig.compute.disk_spill(blob, DiskSource::Device, live_meta()).unwrap();
    assert!(matches!(run(&rig.compute, blob).0, DiskOutcome::Spilled { .. }));
    rig.leaf.hold_fences();
    rig.compute
        .disk_restore(blob, DiskTarget::Sequence { request: 1, context_tokens: 64 })
        .unwrap();
    until_fed(&rig, 1);
    assert!(rig.compute.disk_staging_busy() > 0, "a window is on its way");
    rig.compute.disk_discard(blob);
    assert!(rig.leaf.calls.lock().unwrap().waits >= 1, "the slice on the link was waited for");
    advance_until(&rig, |rig| rig.compute.disk_staging_busy() == 0 && files_in(rig).is_empty());
    assert_eq!(rig.compute.disk_staging_busy(), 0, "every staging window came back");
    assert!(files_in(&rig).is_empty(), "and the file went");
}
