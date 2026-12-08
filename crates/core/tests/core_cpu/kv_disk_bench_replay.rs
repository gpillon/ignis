//! GitHub #828 -- #810's reuse bench replayed on the scheduler, at
//! Qwen4-35B-A3B's sizes, with a fake disk and virtual time: which of the five
//! long agent prompts the bench sends again resume from the checkpoint their
//! first send left.
//!
//! The bench (`ignis-bench qwen4-compare`, its trace
//! `bench/traces/reuse-191-trace.jsonl`) warms the server with 29
//! `interactive` chats and long prompts, then sends six recorded agent
//! requests, then the same six again. The replay keeps its shape, not its
//! prompts: the lengths, system blocks and answers of the trace, fresh tokens
//! elsewhere, one request at a time with 45 ms between them (the low end of
//! the card's 45-140 ms). Its sizes are the `rtx5090` profile's for Qwen4 in
//! `hq-e8-2b`: a 76,678,720-byte state image and 3,520 bytes a token, eight
//! retained slots, a 2 GiB KV-RAM budget, a 2,048-token chunk, and the 2.91 GB
//! KV-disk budget the bench's runs had. Time: 250 ms a prefill chunk and 3 ms
//! a decode round, the card's own (`.scratch/810/quiet-819/*/server.log`,
//! 8,192 tokens prefilled in about a second, about 3 ms a token).

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use ignis_core::checkpoint::{RetainedKind, RetainedStateOperation, ReuseSource};
use ignis_core::types::{DecodeParams, RequestClass, RequestInput, SchedEvent};
use ignis_core::{ConcreteScheduler, FakeDisk, MockCompute, MockSections, RoomStanding, Scheduler, SchedulerConfig};

const MODEL: &str = "qwen4-35b-a3b";
const GAP: Duration = Duration::from_millis(45);

/// A request of `tokens` whose generation opener ends three tokens before its
/// end, opening with a system block of `system` tokens when it has one, and
/// `max` tokens to generate.
fn input(tokens: Vec<u32>, system: Option<u32>, max: u32) -> RequestInput {
    let n = tokens.len() as u32;
    RequestInput {
        decision: None,
        model: MODEL.into(),
        tokens,
        params: DecodeParams { max_tokens: Some(max), ..DecodeParams::default() },
        multimodal: None,
        opener_tokens: Some(n - 3),
        user_turn_tokens: Some(system.unwrap_or(0) + 1),
        system_block_tokens: system,
        reuse_boundaries: Vec::new(),
        constrained: None,
        forced_literal: None,
        grammar: None,
        warm_up: false,
    }
}

struct Bench {
    sched: ConcreteScheduler,
    compute: Arc<MockCompute>,
    /// The waker's calls not yet answered: the engine advances once on them.
    woken: Arc<AtomicUsize>,
    next: u32,
    /// What the replay did, once it counts.
    tally: Tally,
    counting: bool,
}

/// What a replay did beside what it resumed, from the warm-up on: device
/// checkpoints given up, writes from KV-RAM to the disk started, the second
/// pass's among them, and disk files deleted.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Tally {
    given_up: usize,
    writes: usize,
    resent_writes: usize,
    deleted: usize,
}

impl Bench {
    fn new(compute: Arc<MockCompute>, disk_bytes: u64, room: RoomStanding) -> Self {
        let config = SchedulerConfig {
            model: MODEL.into(),
            max_in_flight: 8,
            max_prefill_batch: 8,
            resident_slot_capacity: 8,
            kv_page_tokens: 64,
            max_sequence_tokens: 262_144,
            kv_capacity_pages: 51_014,
            host_capacity_bytes: 2 << 30,
            serving_chunk_tokens: 2048,
            prompt_reuse: true,
            opener_page_rides_capture: true,
            retained_slots: 8,
            kv_disk_capacity_bytes: disk_bytes,
            kv_disk_restore_floor_tokens: 8192,
            ..SchedulerConfig::default()
        };
        let mut sched = ConcreteScheduler::with_config(config, compute.clone())
            .with_clock(compute.clock())
            .with_room_standing(room);
        let woken = Arc::new(AtomicUsize::new(0));
        let wake = woken.clone();
        sched.set_transfer_waker(Arc::new(move || {
            wake.fetch_add(1, Ordering::SeqCst);
        }));
        Self { sched, compute, woken, next: 1000, tally: Tally::default(), counting: false }
    }

    fn fresh(&mut self, n: u32) -> Vec<u32> {
        let start = self.next;
        self.next += n + 10;
        (start..start + n).collect()
    }

    /// Send `inputs` together as `class`, run them to their end, and let the
    /// gap to the next request pass, advancing once on every call of the
    /// waker an advance did not serve, as the engine does. What reused what,
    /// for the requests sent.
    fn send(&mut self, inputs: Vec<RequestInput>, class: RequestClass) -> Vec<(ReuseSource, RetainedKind, u32)> {
        let ids: Vec<_> = inputs.into_iter().map(|i| self.sched.submit(i, class).unwrap()).collect();
        let mut events = Vec::new();
        let mut steps = 0;
        while !self.sched.is_idle() {
            // This advance serves every wake so far.
            self.woken.store(0, Ordering::SeqCst);
            events.extend(self.sched.advance());
            steps += 1;
            assert!(steps < 1_000_000, "the scheduler never went idle");
        }
        self.idle_wakes(&mut events);
        self.compute.pass_time(GAP);
        self.idle_wakes(&mut events);
        if self.counting {
            for e in &events {
                match e {
                    SchedEvent::RetainedState {
                        operation: RetainedStateOperation::Discard,
                        source: ReuseSource::Device,
                        kind: RetainedKind::Checkpoint,
                    } => self.tally.given_up += 1,
                    SchedEvent::RetainedState { operation: RetainedStateOperation::Discard, source: ReuseSource::Disk, .. } => {
                        self.tally.deleted += 1
                    }
                    _ => {}
                }
            }
        }
        events
            .iter()
            .filter_map(|e| match *e {
                SchedEvent::StateReused { request, source, tokens, kind, .. } if ids.contains(&request) => {
                    Some((source, kind, tokens))
                }
                _ => None,
            })
            .collect()
    }

    /// With no request running, an advance on each wake not yet served.
    fn idle_wakes(&mut self, events: &mut Vec<SchedEvent>) {
        while self.woken.swap(0, Ordering::SeqCst) > 0 {
            events.extend(self.sched.advance());
        }
    }

    fn one(&mut self, n: u32, max: u32) {
        let t = self.fresh(n);
        self.send(vec![input(t, None, max)], RequestClass::Interactive);
    }

    fn together(&mut self, lengths: &[u32], max: u32) {
        let inputs = lengths.iter().map(|&n| input(self.fresh(n), None, max)).collect();
        self.send(inputs, RequestClass::Interactive);
    }
}

/// The bench on `compute`, KV-RAM keeping its room standing as `room` says:
/// the warm-up, then the six agent requests twice. For each long prompt of
/// the second pass, its length and the checkpoint it resumed from, `None` for
/// one that resumed from none.
fn replay(compute: Arc<MockCompute>, disk_bytes: u64, room: RoomStanding) -> Vec<(u32, Option<ReuseSource>)> {
    replay_after(compute, disk_bytes, room, 0).0
}

/// What KV-disk's ledger holds after `earlier` agent requests of 30,000
/// tokens, one at a time, a session's older subagents, before the bench.
fn replay_after(
    compute: Arc<MockCompute>,
    disk_bytes: u64,
    room: RoomStanding,
    earlier: usize,
) -> (Vec<(u32, Option<ReuseSource>)>, Tally, u64) {
    let mut bench = Bench::new(compute, disk_bytes, room);
    for _ in 0..earlier {
        let t = bench.fresh(30_000);
        bench.send(vec![input(t, None, 8)], RequestClass::Agent);
    }
    let disk = bench.sched.disk_tier().expect("the bench runs with KV-disk");
    let free = disk.capacity_bytes() - disk.used_bytes();
    bench.counting = true;
    let writes_before = bench.compute.disk_spills().len();
    bench.one(26, 9);
    for n in [81, 77, 76, 73, 73, 73, 122, 122, 122, 63, 63, 63] {
        bench.one(n, 512);
    }
    bench.together(&[63, 73, 122, 79], 512);
    for _ in 0..3 {
        bench.one(30, 8);
    }
    for _ in 0..3 {
        bench.one(8192, 8);
    }
    bench.together(&[8192; 4], 8);
    bench.one(65_536, 8);
    bench.one(30, 9);
    // The agent requests: their lengths and system blocks. The sixth opens
    // with the fifth's first 16,400 tokens.
    let shapes = [(684u32, 640u32), (21_530, 4032), (101_239, 19_520), (30_064, 17_856), (24_798, 16_384), (46_920, 16_384)];
    let mut prompts: Vec<Vec<u32>> = Vec::new();
    for (i, &(n, _)) in shapes.iter().enumerate() {
        let prompt = match i {
            5 => {
                let mut t = prompts[4][..16_400].to_vec();
                t.extend(bench.fresh(n - 16_400));
                t
            }
            _ => bench.fresh(n),
        };
        prompts.push(prompt);
    }
    let mut resumed = Vec::new();
    let mut resent_from = 0;
    for pass in 0..2 {
        if pass == 1 {
            resent_from = bench.compute.disk_spills().len();
        }
        for (i, &(n, system)) in shapes.iter().enumerate() {
            // The first is the trace's main conversation, the rest its
            // subagents.
            let class = if i == 0 { RequestClass::Interactive } else { RequestClass::Agent };
            let reused = bench.send(vec![input(prompts[i].clone(), Some(system), 512)], class);
            if pass == 1 && i > 0 {
                let checkpoint = reused.iter().find(|&&(_, kind, _)| kind == RetainedKind::Checkpoint);
                resumed.push((n, checkpoint.map(|&(source, _, _)| source)));
            }
        }
    }
    let spills = bench.compute.disk_spills().len();
    bench.tally.writes = spills - writes_before;
    bench.tally.resent_writes = spills - resent_from;
    (resumed, bench.tally, free)
}

fn qwen4() -> MockSections {
    MockSections { image_bytes: 76_678_720, bytes_per_token: 3_520 }
}

const DISK_BYTES: u64 = 2_910_822_400;

/// The bench's backend: KV-RAM one 2 GiB arena its blobs are placed in first
/// fit, and a disk of the budget's room writing a 32 MiB window an advance.
fn bench_compute() -> MockCompute {
    bench_compute_on(DISK_BYTES)
}

/// [`bench_compute`] on a volume with `room` bytes for files.
fn bench_compute_on(room: u64) -> MockCompute {
    MockCompute::with_sections(qwen4())
        .with_arena(2 << 30)
        .with_virtual_time(Duration::from_millis(250), Duration::from_millis(3))
        .with_disk(FakeDisk { room_bytes: room, window_bytes: 32 << 20, advances_per_window: 1 })
}

/// What the replay resumes from with KV-RAM keeping room standing for the
/// device's next push.
fn every_one() -> Vec<(u32, Option<ReuseSource>)> {
    vec![
        (21_530, Some(ReuseSource::Disk)),
        (101_239, Some(ReuseSource::Disk)),
        (30_064, Some(ReuseSource::Disk)),
        (24_798, Some(ReuseSource::Disk)),
        (46_920, Some(ReuseSource::Device)),
    ]
}

/// Before #828's fix: KV-RAM writing to the disk a 32 MiB window an advance,
/// and no room standing. 30,064 and 24,798 miss, as on the card's runs with
/// drafting off: each was pushed off the device into a KV-RAM whose room went
/// through a write to the disk, and was the bet given up while the file
/// committed.
#[test]
fn before_the_fix_the_bench_replayed_resumes_three_of_the_five() {
    let resumed = replay(Arc::new(bench_compute()), DISK_BYTES, RoomStanding::Off);
    assert_eq!(
        resumed,
        vec![
            (21_530, Some(ReuseSource::Disk)),
            (101_239, Some(ReuseSource::Disk)),
            (30_064, None),
            (24_798, None),
            (46_920, Some(ReuseSource::KvRam)),
        ]
    );
}

#[test]
fn the_bench_replayed_resumes_every_long_prompt_it_sends_again() {
    // KV-RAM writes to the disk at 1.2 GB/s (the KV-disk arithmetic's figure,
    // docs/findings/2026-10-07-kv-disk-arithmetic-on-the-rtx-5090-host.md), its windows
    // queued at once, and keeps room standing for the device's next push.
    let resumed = replay(
        Arc::new(bench_compute().with_disk_speed(1_200_000_000)),
        DISK_BYTES,
        RoomStanding::default(),
    );
    assert_eq!(resumed, every_one());
}

#[test]
fn the_room_standing_alone_resumes_every_one_in_this_replay() {
    // As above with KV-RAM writing a window an advance: the pushes here are
    // seconds apart, longer than a write at either pace.
    assert_eq!(replay(Arc::new(bench_compute()), DISK_BYTES, RoomStanding::default()), every_one());
}

/// Qwen4-35B-A3B's default KV-disk budget, and a long session's older
/// subagents before the bench: enough of them to fill it.
const LEDGER: u64 = 4 << 30;
const EARLIER: usize = 48;

/// The replay after [`EARLIER`] agent requests, on a ledger of [`LEDGER`] and
/// a volume with 10 GiB free past its margin beyond the ledger, as a start
/// whose budget was not cut to the volume's free space has, KV-RAM writing
/// at 1.2 GB/s; and asserts that the ledger is full when the bench starts:
/// what is left free holds none of the bench's files, the smallest of which
/// holds 21,527 tokens. On a volume with no room beyond the ledger, the
/// finding's last row, a full ledger takes no write at all.
fn replay_on_a_full_ledger(room: RoomStanding) -> (Vec<(u32, Option<ReuseSource>)>, Tally) {
    let compute = Arc::new(bench_compute_on(LEDGER + (10 << 30)).with_disk_speed(1_200_000_000));
    let (resumed, tally, free) = replay_after(compute, LEDGER, room, EARLIER);
    assert!(free < qwen4().blob_bytes(21_527), "the ledger is full of the earlier files: {free} bytes free");
    (resumed, tally)
}

/// A long session fills the ledger with files ranking below the bench's own
/// blobs, the older subagents' checkpoints, and no file leaves it but
/// superseded or displaced. A write ahead that deletes those below its blob,
/// as the push's own write would, keeps the room standing: every long prompt
/// resumes, and the five sent again write nothing.
#[test]
fn on_a_full_ledger_writes_ahead_displace_its_older_files_and_every_long_prompt_resumes() {
    let (resumed, tally) = replay_on_a_full_ledger(RoomStanding::Displacing);
    assert_eq!(resumed, every_one());
    assert_eq!(tally.resent_writes, 0, "{tally:?}");
}

/// The case above with writes ahead that delete no file: none is made once
/// the ledger is full, the pushes make their own room, and two of the five
/// resume.
#[test]
fn on_a_full_ledger_writes_ahead_that_delete_nothing_resume_two_of_the_five() {
    let (resumed, _) = replay_on_a_full_ledger(RoomStanding::WithoutDeleting);
    assert_eq!(
        resumed,
        vec![
            (21_530, Some(ReuseSource::KvRam)),
            (101_239, None),
            (30_064, None),
            (24_798, None),
            (46_920, Some(ReuseSource::KvRam)),
        ]
    );
}
