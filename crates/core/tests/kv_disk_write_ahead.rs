//! GitHub #828 (ADR 0045) -- KV-RAM keeps room standing for the checkpoint
//! the device pushes to it next, through the write to the disk that push
//! would start, done ahead; and a write that outlives its request lands on
//! the backend's wake, with no request running.
//!
//! Seams (ADR 0006): the `Scheduler` trait driven with a `MockCompute` whose
//! blobs are one nominal byte each, so KV-RAM's budget counts blobs, and a
//! fake disk. Every turn here is an Agent's, opens no conversation another
//! continues, and leaves one checkpoint; the device keeps two retained slots,
//! so from the second turn on each capture pushes the one before it to
//! KV-RAM.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use ignis_core::checkpoint::{RetainedKind, RetainedStateOperation, ReuseSource};
use ignis_core::disk::disk_file_bytes;
use ignis_core::scheduler::{DiskBlob, DiskOp};
use ignis_core::types::{DecodeParams, RequestClass, RequestInput, SchedEvent};
use ignis_core::{ConcreteScheduler, FakeDisk, MockCompute, MockSections, RoomStanding, Scheduler, SchedulerConfig};

const MODEL: &str = "qwen3.8-27b";
const PAGE: u32 = 16;

/// Turn `k`: an Agent's 70 prompt tokens of its own, its opener at 66, and
/// 8 tokens to generate. Its checkpoint is published by request `k`.
fn turn(k: u32) -> RequestInput {
    turn_to(k, 66)
}

/// [`turn`] with its opener at `opener`, four tokens before its end.
fn turn_to(k: u32, opener: u32) -> RequestInput {
    let start = 1000 * (k + 1);
    RequestInput {
        decision: None,
        model: MODEL.into(),
        tokens: (start..start + opener + 4).collect(),
        params: DecodeParams { max_tokens: Some(8), ..DecodeParams::default() },
        multimodal: None,
        opener_tokens: Some(opener),
        user_turn_tokens: None,
        system_block_tokens: None,
        reuse_boundaries: Vec::new(),
        constrained: None,
        forced_literal: None,
        grammar: None,
        warm_up: false,
    }
}

/// Two retained slots, KV-RAM for two blobs, and a disk ledger for
/// `disk_files` files.
fn config(disk_files: u64) -> SchedulerConfig {
    SchedulerConfig {
        model: MODEL.into(),
        max_in_flight: 8,
        max_sequence_tokens: 1024,
        kv_capacity_pages: 256,
        kv_page_tokens: PAGE,
        host_capacity_bytes: 2,
        kv_disk_capacity_bytes: disk_files * disk_file_bytes(1),
        kv_disk_restore_floor_tokens: 1,
        prompt_reuse: true,
        retained_slots: 2,
        ..SchedulerConfig::default()
    }
}

/// A disk with room for anything, writing a file in three advances.
fn slow_disk() -> FakeDisk {
    FakeDisk { room_bytes: 1 << 30, window_bytes: u64::MAX, advances_per_window: 3 }
}

/// Run `sched` until no request is in flight, every advance's events apart.
fn to_idle(sched: &mut ConcreteScheduler) -> Vec<Vec<SchedEvent>> {
    let mut advances = Vec::new();
    while !sched.is_idle() {
        advances.push(sched.advance());
        assert!(advances.len() < 10_000, "the scheduler never went idle");
    }
    advances
}

fn send(sched: &mut ConcreteScheduler, input: RequestInput) -> Vec<SchedEvent> {
    sched.submit(input, RequestClass::Agent).unwrap();
    to_idle(sched).concat()
}

fn retained(events: &[SchedEvent], operation: RetainedStateOperation, source: ReuseSource) -> usize {
    events
        .iter()
        .filter(|e| {
            matches!(e, SchedEvent::RetainedState { operation: o, source: s, kind: RetainedKind::Checkpoint }
                if *o == operation && *s == source)
        })
        .count()
}

fn discards(events: &[SchedEvent]) -> usize {
    events
        .iter()
        .filter(|e| matches!(e, SchedEvent::RetainedState { operation: RetainedStateOperation::Discard, .. }))
        .count()
}

/// Where turn `k`'s checkpoint is held, if it is.
fn held(sched: &ConcreteScheduler, k: u64) -> Option<ReuseSource> {
    sched.checkpoint_pool().entries().iter().find(|e| e.publisher == k).map(|e| e.tier)
}

#[test]
fn a_checkpoint_the_device_pushes_takes_the_room_standing_for_it_with_no_write_on_its_path() {
    // Turns 0 and 1 fill the slots, and turn 2's capture pushes turn 1's
    // checkpoint into KV-RAM beside turn 0's: KV-RAM is full, and the
    // device's next push, turn 2's checkpoint, needs a blob of room. Turn 0's
    // blob, the one that push would send to the disk, is written now. Turn
    // 3's capture pushes turn 2's checkpoint, which takes the room at once.
    // Before #828 the push started turn 0's write itself and turn 2's
    // checkpoint was the bet given up while the file committed.
    let compute = Arc::new(MockCompute::new().with_disk(slow_disk()));
    let mut sched = ConcreteScheduler::with_config(config(8), compute.clone());
    for k in 0..3 {
        send(&mut sched, turn(k));
    }
    assert_eq!(compute.disk_files().keys().collect::<Vec<_>>(), vec![&DiskBlob::Checkpoint(0)], "turn 0's blob was written ahead");
    assert_eq!(sched.host().retained_count(), 1, "and KV-RAM holds turn 1's, with a blob of room");

    sched.submit(turn(3), RequestClass::Agent).unwrap();
    let writes = compute.disk_spills().len();
    let pushed = sched.advance();
    assert_eq!(retained(&pushed, RetainedStateOperation::Spill, ReuseSource::KvRam), 1, "turn 2's checkpoint went to KV-RAM");
    assert_eq!(compute.disk_spills().len(), writes, "with no write on its path");
    assert_eq!(discards(&pushed), 0, "and nothing given up for it");
    assert_eq!(held(&sched, 2), Some(ReuseSource::KvRam), "turn 2's checkpoint is held in KV-RAM");
    to_idle(&mut sched);
    assert_eq!(held(&sched, 2), Some(ReuseSource::KvRam), "and stays there");
}

#[test]
fn the_room_standing_is_a_span_long_enough_in_the_arena() {
    // KV-RAM is one arena of 300 bytes, a blob a byte a token. Turns 1 to 3
    // push turn 0's blob (100 bytes), turn 1's (50) and turn 2's (100), laid
    // out in that order with 50 free at the end. Turn 3's checkpoint, 150
    // bytes, is the device's next push: turn 0's blob is written ahead, and
    // the 150 bytes free then lie in two spans, so turn 1's is written ahead
    // too. Turn 4's push takes a span long enough at once. Byte room alone
    // would have left the push the second write, and turn 3's checkpoint the
    // bet given up while it committed.
    let sections = MockSections { image_bytes: 0, bytes_per_token: 1 };
    let compute = Arc::new(MockCompute::with_sections(sections).with_arena(300).with_disk(slow_disk()));
    let mut sched = ConcreteScheduler::with_config(
        SchedulerConfig { host_capacity_bytes: 300, kv_disk_capacity_bytes: 8 * disk_file_bytes(150), ..config(8) },
        compute.clone(),
    );
    for (k, opener) in [(0, 100), (1, 50), (2, 100), (3, 150)] {
        send(&mut sched, turn_to(k, opener));
    }
    let files: Vec<_> = compute.disk_spills().into_iter().map(|(blob, _)| blob).collect();
    assert_eq!(files, vec![DiskBlob::Checkpoint(0), DiskBlob::Checkpoint(1)], "turn 0's and turn 1's blobs were written ahead");

    sched.submit(turn_to(4, 66), RequestClass::Agent).unwrap();
    let pushed = sched.advance();
    assert_eq!(retained(&pushed, RetainedStateOperation::Spill, ReuseSource::KvRam), 1, "turn 3's checkpoint went to KV-RAM");
    assert_eq!(compute.disk_spills().len(), 2, "with no write on its path");
    assert_eq!(held(&sched, 3), Some(ReuseSource::KvRam));
    to_idle(&mut sched);
}

#[test]
fn a_write_ahead_deletes_only_the_files_the_push_would_delete() {
    // As above, with a disk ledger of one file. Turn 0's blob is written
    // ahead into it. Once turn 3's capture has taken the room, the next
    // push's write is turn 1's blob, which the disk takes only by deleting
    // turn 0's file, which ranks below it: the write ahead deletes it, as
    // that push's own write would, and nothing else is given up. Turn 4's
    // capture pushes turn 3's checkpoint, which takes its room at once.
    let compute = Arc::new(MockCompute::new().with_disk(slow_disk()));
    let mut sched = ConcreteScheduler::with_config(config(1), compute.clone());
    for k in 0..3 {
        send(&mut sched, turn(k));
    }
    assert!(compute.disk_files().contains_key(&DiskBlob::Checkpoint(0)), "turn 0's blob was written ahead");
    let events = send(&mut sched, turn(3));
    assert_eq!(compute.disk_discards(), vec![DiskBlob::Checkpoint(0)], "turn 0's file went for turn 1's");
    assert_eq!(discards(&events), 1, "and nothing else was given up");
    assert!(compute.disk_files().contains_key(&DiskBlob::Checkpoint(1)), "turn 1's blob was written ahead");

    let events = send(&mut sched, turn(4));
    assert_eq!(retained(&events, RetainedStateOperation::Spill, ReuseSource::KvRam), 1, "turn 3's checkpoint went to KV-RAM");
    assert_eq!(retained(&events, RetainedStateOperation::Discard, ReuseSource::Device), 0, "and was not given up");
}

#[test]
fn a_write_that_displaces_a_file_asks_the_volume_only_for_its_net_growth() {
    // GitHub #840 (ADR 0045, ADR 0029): the volume is at its margin, its room
    // exactly the files the ledger holds, as when the budget was cut at start
    // to the volume's free space and filled. With a ledger of one file, turn
    // 1's blob goes in place of turn 0's file, as large: nothing grows.
    let one_file = disk_file_bytes(1);
    let volume = FakeDisk { room_bytes: one_file, ..slow_disk() };
    let compute = Arc::new(MockCompute::new().with_disk(volume));
    let mut sched = ConcreteScheduler::with_config(config(1), compute.clone());
    for k in 0..3 {
        send(&mut sched, turn(k));
    }
    assert!(compute.disk_files().contains_key(&DiskBlob::Checkpoint(0)), "turn 0's blob was written ahead");
    send(&mut sched, turn(3));
    assert_eq!(compute.disk_discards(), vec![DiskBlob::Checkpoint(0)], "turn 0's file went for turn 1's");
    assert!(compute.disk_files().contains_key(&DiskBlob::Checkpoint(1)), "turn 1's blob took its place");
    assert_eq!(compute.disk_files().len(), 1, "and the volume holds no more than it did");
}

#[test]
fn a_write_that_grows_the_volume_past_its_margin_is_still_refused() {
    // The case above with a ledger of two files on a volume with room for
    // one: turn 1's blob displaces nothing and would grow the volume, so it
    // is turned away and stays in KV-RAM.
    let volume = FakeDisk { room_bytes: disk_file_bytes(1), ..slow_disk() };
    let compute = Arc::new(MockCompute::new().with_disk(volume));
    let mut sched = ConcreteScheduler::with_config(config(2), compute.clone());
    for k in 0..4 {
        send(&mut sched, turn(k));
    }
    assert_eq!(compute.disk_files().len(), 1, "the volume's one file is all there is");
    assert!(compute.disk_discards().is_empty(), "and nothing was deleted for a write that displaced nothing");
}

#[test]
fn without_deleting_ahead_a_full_ledger_keeps_no_room_standing() {
    // The case above under `RoomStanding::WithoutDeleting`, the replay's
    // comparison: the write ahead of turn 1's blob would delete turn 0's
    // file, so nothing is written ahead, nothing is deleted or given up, and
    // turn 1's blob stays in KV-RAM. Turn 4's capture is that push, under the
    // rules before #828: turn 0's file goes for turn 1's, whose write holds
    // its bytes, and turn 3's checkpoint is the bet given up.
    let compute = Arc::new(MockCompute::new().with_disk(slow_disk()));
    let mut sched = ConcreteScheduler::with_config(config(1), compute.clone())
        .with_room_standing(RoomStanding::WithoutDeleting);
    for k in 0..3 {
        send(&mut sched, turn(k));
    }
    assert!(compute.disk_files().contains_key(&DiskBlob::Checkpoint(0)), "turn 0's blob was written ahead");
    let events = send(&mut sched, turn(3));
    assert_eq!(discards(&events), 0, "turn 3 gave nothing up");
    assert_eq!(compute.disk_spills().len(), 1, "and wrote nothing ahead");
    assert!(compute.disk_files().contains_key(&DiskBlob::Checkpoint(0)), "turn 0's file stays");
    assert_eq!(sched.host().retained_count(), 2, "and turn 1's and turn 2's blobs are in KV-RAM");

    let events = send(&mut sched, turn(4));
    assert_eq!(compute.disk_discards(), vec![DiskBlob::Checkpoint(0)], "the push deleted turn 0's file");
    assert_eq!(retained(&events, RetainedStateOperation::Discard, ReuseSource::Device), 1, "and gave turn 3's checkpoint up");
}

#[test]
fn a_write_ahead_that_fails_leaves_its_blob_in_kv_ram() {
    // As in the first case, on a volume that fails every write: turn 0's
    // blob, written ahead, stays in KV-RAM beside turn 1's, and nothing is
    // given up until a push needs the room.
    let compute = Arc::new(MockCompute::new().with_disk(slow_disk()));
    let mut sched = ConcreteScheduler::with_config(config(8), compute.clone());
    compute.fail_disk_writes(true);
    let mut events = Vec::new();
    for k in 0..3 {
        events.extend(send(&mut sched, turn(k)));
    }
    assert_eq!(compute.disk_spills().len(), 1, "turn 0's blob was written ahead");
    assert!(events.iter().any(|e| matches!(e, SchedEvent::DiskFailure { op: DiskOp::Write })), "and the write failed");
    assert_eq!(sched.host().retained_count(), 2, "turn 0's blob is in KV-RAM beside turn 1's");
    assert_eq!(discards(&events), 0, "and nothing was given up");
}

#[test]
fn a_write_that_outlives_its_request_lands_on_the_wake_with_no_request_running() {
    // As in the first case, on a disk writing from KV-RAM at a byte a
    // second, so turn 0's blob, written ahead once turn 2 has captured, is
    // still being written when turn 2 ends. No request runs and nothing
    // advances; the write's windows land a second after it started, and the
    // backend calls the waker. The advance on it queues the header page,
    // which wakes it again, and the advance on that commits the file.
    let compute = Arc::new(
        MockCompute::new()
            .with_virtual_time(Duration::from_millis(250), Duration::from_millis(3))
            .with_disk(slow_disk())
            .with_disk_speed(1),
    );
    let mut sched = ConcreteScheduler::with_config(config(8), compute.clone()).with_clock(compute.clock());
    let woken = Arc::new(AtomicUsize::new(0));
    let wake = woken.clone();
    sched.set_transfer_waker(Arc::new(move || {
        wake.fetch_add(1, Ordering::SeqCst);
    }));
    for k in 0..3 {
        send(&mut sched, turn(k));
    }
    assert_eq!(compute.disk_spills().len(), 1, "turn 0's blob is being written");
    assert!(sched.disk_busy() && compute.disk_files().is_empty(), "and is not on the disk yet");
    compute.pass_time(Duration::from_millis(100));
    assert_eq!(woken.load(Ordering::SeqCst), 0, "no wake before it lands");
    compute.pass_time(Duration::from_secs(1));
    assert_eq!(woken.load(Ordering::SeqCst), 1, "one wake once it has");
    sched.advance();
    assert!(compute.disk_files().is_empty(), "the header is queued");
    assert_eq!(woken.load(Ordering::SeqCst), 2, "and wakes the engine as it lands");
    let events = sched.advance();
    assert!(compute.disk_files().contains_key(&DiskBlob::Checkpoint(0)), "the advance on it committed the file");
    assert_eq!(retained(&events, RetainedStateOperation::Spill, ReuseSource::Disk), 1, "and the scheduler holds it on the disk");
    assert!(!sched.disk_busy(), "with nothing left under way");
    assert_eq!(sched.host().retained_count(), 1, "and a blob of room standing in KV-RAM");
}

#[test]
fn a_write_ahead_started_on_a_wake_lands_on_the_wakes_that_follow() {
    // The arena case above, on a disk writing from KV-RAM at a byte a second:
    // turn 0's blob, written ahead once turn 3 has captured, is still being
    // written when turn 3 ends. From then on nothing advances but on the
    // backend's wakes. The advance that commits turn 0's file starts turn
    // 1's write, the second the room needs, and that write lands on the
    // wakes alone too.
    let sections = MockSections { image_bytes: 0, bytes_per_token: 1 };
    let compute = Arc::new(
        MockCompute::with_sections(sections)
            .with_arena(300)
            .with_virtual_time(Duration::from_millis(250), Duration::from_millis(3))
            .with_disk(slow_disk())
            .with_disk_speed(1),
    );
    let mut sched = ConcreteScheduler::with_config(
        SchedulerConfig { host_capacity_bytes: 300, kv_disk_capacity_bytes: 8 * disk_file_bytes(150), ..config(8) },
        compute.clone(),
    )
    .with_clock(compute.clock());
    let woken = Arc::new(AtomicUsize::new(0));
    let wake = woken.clone();
    sched.set_transfer_waker(Arc::new(move || {
        wake.fetch_add(1, Ordering::SeqCst);
    }));
    for (k, opener) in [(0, 100), (1, 50), (2, 100), (3, 150)] {
        send(&mut sched, turn_to(k, opener));
    }
    assert_eq!(compute.disk_spills().len(), 1, "turn 0's blob is being written");
    assert!(compute.disk_files().is_empty(), "and is not on the disk yet");
    for _ in 0..4 {
        compute.pass_time(Duration::from_secs(1000));
        while woken.swap(0, Ordering::SeqCst) > 0 {
            sched.advance();
        }
    }
    let files: Vec<_> = compute.disk_spills().into_iter().map(|(blob, _)| blob).collect();
    assert_eq!(files, vec![DiskBlob::Checkpoint(0), DiskBlob::Checkpoint(1)], "turn 1's write started on a wake");
    assert!(compute.disk_files().contains_key(&DiskBlob::Checkpoint(1)), "and its file committed on the wakes that followed");
    assert!(!sched.disk_busy(), "with nothing left under way");
}

#[test]
fn a_retained_prefix_kv_ram_gives_up_first_holds_no_room_back() {
    // KV-RAM, 264 bytes at a byte a token, holds a retained prefix the device
    // gave up for a request needing its pages (64 bytes, an Agent's, the
    // oldest), then turn 0's and turn 1's checkpoints (100 bytes each): full.
    // The device's next push, turn 2's checkpoint, needs 100 bytes: the
    // prefix's and turn 0's. A prefix never goes to the disk, and the push
    // gives it up when it comes; turn 0's blob, the one that push would
    // write, is written ahead. Turn 3's capture pushes turn 2's checkpoint,
    // which takes the room turn 0's write made at once, and the prefix stays.
    // Before, the prefix held the room back: the push gave it up, started
    // turn 0's write itself, and turn 2's checkpoint was the bet given up.
    let sections = MockSections { image_bytes: 0, bytes_per_token: 1 };
    let compute = Arc::new(MockCompute::with_sections(sections).with_disk(slow_disk()));
    let mut sched = ConcreteScheduler::with_config(
        SchedulerConfig { host_capacity_bytes: 264, kv_capacity_pages: 64 + 1, ..config(8) },
        compute.clone(),
    );
    // Requests 0 and 1: the block's publisher, and one needing its pages.
    let block = RequestInput {
        system_block_tokens: Some(64),
        opener_tokens: None,
        tokens: (1..105).collect(),
        ..turn(100)
    };
    send(&mut sched, block);
    let pool = RequestInput { tokens: (500_000..501_000).collect(), opener_tokens: None, ..turn(101) };
    send(&mut sched, pool);
    assert_eq!(compute.spilled_prefixes(), vec![(0, 64)], "the device gave the prefix to KV-RAM");
    // Turn k is request k + 2, its checkpoint `Checkpoint(k + 2)`.
    for k in 0..3 {
        send(&mut sched, turn_to(k, 100));
    }
    let spills: Vec<_> = compute.disk_spills().into_iter().map(|(blob, _)| blob).collect();
    assert_eq!(spills, vec![DiskBlob::Checkpoint(2)], "turn 0's blob was written ahead");
    assert_eq!(sched.host().retained_count(), 2, "and KV-RAM holds the prefix and turn 1's");

    sched.submit(turn_to(3, 100), RequestClass::Agent).unwrap();
    let pushed = sched.advance();
    assert_eq!(retained(&pushed, RetainedStateOperation::Spill, ReuseSource::KvRam), 1, "turn 2's checkpoint went to KV-RAM");
    assert_eq!(compute.disk_spills().len(), 1, "with no write on its path");
    assert_eq!(discards(&pushed), 0, "and nothing given up for it");
    assert!(compute.discarded_spilled_prefixes().is_empty(), "the prefix kept");
    to_idle(&mut sched);
}

/// [`turn`] answering 40 tokens: some forty advances after its capture, with
/// nothing KV-RAM's room standing plans from changing.
fn long_turn(k: u32) -> RequestInput {
    RequestInput {
        params: DecodeParams { max_tokens: Some(40), ..DecodeParams::default() },
        ..turn(k)
    }
}

#[test]
fn a_write_ahead_the_volume_refuses_is_not_asked_again_while_nothing_changes() {
    // As in the first case, on a volume with no room: the ledger takes turn
    // 0's blob, the volume does not. Turn 2's capture leaves KV-RAM full and
    // the write ahead is refused, its blob kept in KV-RAM. The volume, a
    // free-space query on a real one, is asked that once over the forty
    // advances of turn 2's answer, as nothing it was asked for changes.
    let compute = Arc::new(MockCompute::new().with_disk(FakeDisk { room_bytes: 0, ..slow_disk() }));
    let mut sched = ConcreteScheduler::with_config(config(8), compute.clone());
    for k in 0..2 {
        send(&mut sched, turn(k));
    }
    let asked = compute.disk_fits_asked();
    send(&mut sched, long_turn(2));
    assert!(compute.disk_spills().is_empty(), "nothing was written ahead");
    assert_eq!(sched.host().retained_count(), 2, "both blobs stay in KV-RAM");
    assert_eq!(compute.disk_fits_asked() - asked, 1, "the volume was asked once");
}

#[test]
fn a_write_ahead_that_failed_is_not_started_again_while_nothing_changes() {
    // As in the first case, on a volume that fails every write, and with
    // 30 ms decode rounds: the write ahead of turn 0's blob, started at turn
    // 2's capture, fails, and the tier pauses its writes for a second. Turn
    // 2's answer goes on for longer than that, and the write is not started
    // again: nothing it planned from changed.
    let compute = Arc::new(
        MockCompute::new()
            .with_virtual_time(Duration::from_millis(250), Duration::from_millis(30))
            .with_disk(slow_disk()),
    );
    let mut sched = ConcreteScheduler::with_config(config(8), compute.clone()).with_clock(compute.clock());
    compute.fail_disk_writes(true);
    for k in 0..2 {
        send(&mut sched, turn(k));
    }
    let events = send(&mut sched, long_turn(2));
    assert!(events.iter().any(|e| matches!(e, SchedEvent::DiskFailure { op: DiskOp::Write })), "the write ahead failed");
    assert_eq!(compute.disk_spills().len(), 1, "and was not started again");
    assert_eq!(sched.host().retained_count(), 2, "both blobs are in KV-RAM");
}
