# A checkpoint the device pushed into a full KV-RAM was given up while its room was written to KV-disk; room kept standing for the next push resumes all five re-sent prompts of a replay of #810's bench

- Kind: experiment
- Status: current
- Observed: 2026-12-05
- Last verified: 2026-12-05
- Scope: core / the scheduler's retained state across KV-RAM and KV-disk (`make_kv_ram_room_for_retained`,
  `keep_room_standing`); runtime / the KV-disk writer
- Topic: kv-and-state
- Related: [GitHub #828](https://github.com/gpillon/ignis/issues/828), [GitHub #805](https://github.com/gpillon/ignis/issues/805),
  [ADR 0045](../adr/0045-the-kv-pool-follows-residency-and-state-goes-down-to-disk.md),
  [ADR 0029](../adr/0029-cross-request-state-reuse.md)
- Superseded by: none
- Summary: Qwen4-35B-A3B, #810's reuse bench replayed on the scheduler: KV-RAM room made through a write to KV-disk cost the pushed checkpoint, 3 of 5 re-sent prompts resumed; room kept standing for the next push resumes 5 of 5

## Question

Why did #810's bench find no checkpoint for one to three of the five long agent prompts it sent again
(Qwen4-35B-A3B, `rtx5090`, a KV-RAM arena of 2 GiB, KV-disk on), and what keeps them?

## Evidence

**Before, on the card.** `ignis-bench qwen4-compare` sends six recorded agent requests at temperature 0, then the same
six at temperature 1. In the `server.log` of each start of `.scratch/810/quiet-819` and `.scratch/810/dflash2-budget`
(builds of a32b7191 with #810's kernels; retention code as on 3f3ae4c2), the second pass:

| Prompt tokens | MTP (4 starts) | off (4 starts) | DFlash2 (2 starts) |
|---:|---|---|---|
| 21,530 | disk checkpoint 21,529 | disk checkpoint | disk checkpoint |
| 101,239 | disk checkpoint 101,238 | disk checkpoint | **prefix 19,520** |
| 30,064 | **prefix 17,856** | **prefix 17,856** | disk checkpoint 30,063 |
| 24,798 | KV-RAM checkpoint 24,797 | **prefix 16,384** | **prefix 16,384** |
| 46,920 | KV-RAM checkpoint 46,919 | KV-RAM checkpoint | **prefix 16,384** |

A miss costs the first token: 1.56 s for the 30,064-token prompt against 0.03-0.21 s for a hit (MTP).

**The cause, read from the code.** A checkpoint the device gives up for a retained slot goes to KV-RAM
(`spill_checkpoint`), which makes its room out of what ranks below it (`make_kv_ram_room_for_retained`). With
KV-disk on, the entry it makes room from leaves for the disk, and a blob being written keeps its KV-RAM bytes until
its file commits: the push finds no room, and its checkpoint is the bet given up. A disk already writing another
file gives it up the same way.

**The replay** (`crates/core/tests/kv_disk_bench_replay.rs`, `cargo test -p ignis-core --test
kv_disk_bench_replay`): the bench's 40 requests one at a time on the scheduler with its fake disk, in their classes
(the long agent requests `agent`, the warm-up's chats `interactive`), at Qwen4-35B-A3B's sizes (a 76,678,720-byte
state image and 3,520 bytes a token in `hq-e8-2b`), eight retained slots, a 2 GiB KV-RAM arena its blobs are placed
in first fit, a 2,048-token chunk, the 2.91 GB KV-disk budget #810's runs had, 512 tokens of answer to each agent
request, virtual time (250 ms a prefill chunk and 3 ms a decode round, the card's), and 45 ms between requests; an
advance on every wake of the backend that no advance served, as the engine does. The re-sent long prompts and the
tier each resumed from:

| Prompt tokens | Before (3f3ae4c2, the test at 4204494a) | After |
|---:|---|---|
| 21,530 | disk | disk |
| 101,239 | disk | disk |
| 30,064 | **none** | disk |
| 24,798 | **none** | disk |
| 46,920 | KV-RAM | device |

Before, KV-RAM writes to the disk a 32 MiB window an advance and the test modelled no arena; after, it writes at
1.2 GB/s (ADR 0045's figure), its windows queued together, its header page queued on the advance after they land
and the file committed on the next, and KV-RAM keeps room standing for the device's next push.

Each half alone, and other disk budgets, run by hand on this test with the arena (`keep_room_standing`'s call
removed for "no room standing", its condition relaxed to let a write ahead delete lower files for the last
column):

| KV-disk budget | No room standing | Room standing, no file deleted ahead | Room standing, lower files deleted ahead |
|---|---|---|---|
| 2.91 GB | 3 of 5, 2 given up, 2 writes | 5 of 5, none given up, 4 writes | 5 of 5, 4 writes |
| 1 GiB | 3 of 5, 2 given up, 2 writes | 5 of 5, none given up, 4 writes | 5 of 5, 4 writes |
| 512 MiB | 1 of 5 | 1 of 5 | 0 of 5, 9 writes, 7 files deleted |

"Given up" counts checkpoints pushed off the device and given up; "writes" counts blobs written from KV-RAM to the
disk over the whole replay, out of the same 23 checkpoints pushed to KV-RAM. Every row is the same at either
writer's pace: room standing with writes a window an advance resumes the same five (a test,
`the_room_standing_alone_resumes_every_one_in_this_replay`), and writes at the disk's speed with no room standing the
same three as before.

**On the fake disk** (`crates/core/tests/kv_disk_write_ahead.rs`): a checkpoint pushed into a full KV-RAM takes the
room standing for it with no write on its path; the room is a span long enough in an arena, not only free bytes;
nothing is given up ahead of the push, in KV-RAM or on the disk, and a write ahead that fails leaves its blob in
KV-RAM; a write still under way when its request ends lands on two advances, each after the backend's wake (its windows,
then its header page), with no request running.

**The card after: not measured here.** The bench with the tier on, before and after, is #828's third criterion and
the coordinator's run.

## Finding

Observed:

- Before, in the replay, the 30,064- and 24,798-token prompts found no checkpoint: each had been pushed into a full
  KV-RAM whose room had to come through a write to the disk, and was given up.
- With KV-RAM keeping room standing for the device's next push, all five resume, and no checkpoint pushed off the
  device is given up. The disk is written twice as often over the run (4 blobs against 2): each kept checkpoint
  displaces one to the disk once KV-RAM is full.
- The writer's pace changes nothing here: at the disk's speed, with no room standing, the push still starts the
  write itself and gives its checkpoint up while the file commits.
- With a disk too small to take a blob without deleting a file (512 MiB), no room stands and the pushes meet the
  rules from before; letting a write ahead delete lower files there resumes none and writes nine blobs.

Inferred:

- In this replay the pushes come seconds apart (a request's publish, then its capture, then the next request's),
  longer than a write at either pace, so the room stands again before the next push whatever the writer's pace.
  The disk's speed should matter where a push follows the last one within a write's time at a window an advance,
  which this replay does not exercise.

## Implications

- While the device's retained slots are full, KV-RAM holds up to one blob less, the room for the next push, and
  the disk holds that blob instead. A hit from either costs the first token about the same on the card for a
  checkpoint past the disk's restore floor (8,192 tokens on Qwen4-35B-A3B); a shorter one written ahead is never
  read back from the disk, so it is in effect given up one push early.
- Two pushes inside one write's time (a batch's checkpoints landing in one step), a push from the page path, which
  picks the least recently used checkpoint whatever its class, and a push into a KV-RAM whose room the disk can take
  only by deleting a file still meet the rules from before: the checkpoint is given up if its room needs a write.

## Limits and unknowns

- The replay keeps the bench's shape, not its prompts: system blocks and openers were placed from the trace's
  character counts, and every answer is 512 tokens.
- The disk's speed is ADR 0045's figure, not measured on the bench's volume.
- The card's run after the change is owed (above).

## Follow-ups

- The MTP bench with the tier on, before and after
  ([GitHub #828](https://github.com/gpillon/ignis/issues/828)).
