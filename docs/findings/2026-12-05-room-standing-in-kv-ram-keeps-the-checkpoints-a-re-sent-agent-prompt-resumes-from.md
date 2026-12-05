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
state image and 3,520 bytes a token in `hq-e8-2b`), eight retained slots, a 2 GiB KV-RAM budget, a 2,048-token
chunk, the 2.91 GB KV-disk budget #810's runs had, 512 tokens of answer to each agent request, virtual time (250 ms
a prefill chunk and 3 ms a decode round, the card's), and 45 ms between requests. The re-sent long prompts and the
tier each resumed from:

| Prompt tokens | Before (3f3ae4c2, the test at 4204494a) | After |
|---:|---|---|
| 21,530 | disk | disk |
| 101,239 | disk | disk |
| 30,064 | **none** | disk |
| 24,798 | **none** | KV-RAM |
| 46,920 | KV-RAM | device |

Before, KV-RAM writes to the disk a 32 MiB window an advance; after, at 1.2 GB/s (ADR 0045's figure), its windows
queued together, and KV-RAM keeps room standing for the device's next push. Run by hand with each half alone: room
standing with writes still a window an advance resumes the same five, and writes at the disk's speed with no room
standing the same three as before. Over the whole replay, 23 checkpoints went from the device to KV-RAM either way;
before, 2 of them were given up and 2 blobs were written to the disk, after, none was given up and 3 were written.

**On the fake disk** (`crates/core/tests/kv_disk_write_ahead.rs`): a checkpoint pushed into a full KV-RAM takes the
room standing for it with no write on its path; the room is a span long enough in an arena, not only free bytes;
nothing is given up ahead of the push, in KV-RAM or on the disk, and a write ahead that fails leaves its blob in
KV-RAM; a write still under way when its request ends lands on one advance after the backend's wake, with no
request running.

**The card after: not measured here.** The bench with the tier on, before and after, is #828's third criterion and
the coordinator's run.

## Finding

Observed:

- Before, in the replay, the 30,064- and 24,798-token prompts found no checkpoint: each had been pushed into a full
  KV-RAM whose room had to come through a write to the disk, and was given up.
- With KV-RAM keeping room standing for the device's next push, all five resume, and no checkpoint pushed off the
  device is given up. The disk is written once more over the run: the blob a kept checkpoint displaces.
- The writer's pace alone changes nothing here: at the disk's speed, with no room standing, the push still starts
  the write itself and gives its checkpoint up while the file commits.

Inferred:

- In this replay the pushes come seconds apart (a request's publish, then its capture, then the next request's),
  longer than a write at either pace, so the room stands again before the next push whatever the writer's pace.
  The disk's speed should matter where a push follows the last one within a write's time at a window an advance,
  which this replay does not exercise.

## Implications

- While the device's retained slots are full, KV-RAM holds up to one blob less, the room for the next push, and
  the disk holds that blob instead. A hit from either costs the first token about the same on the card.
- Two pushes inside one write's time (a batch's checkpoints landing in one step) and a push from the page path,
  which picks the least recently used checkpoint whatever its class, still meet the rules from before: the
  second one is given up if its room needs a write.

## Limits and unknowns

- The replay keeps the bench's shape, not its prompts: system blocks and openers were placed from the trace's
  character counts, every answer is 512 tokens, and the KV-RAM arena is not modelled (its span rule is tested on the
  fake disk instead).
- The disk's speed is ADR 0045's figure, not measured on the bench's volume.
- The card's run after the change is owed (above).

## Follow-ups

- The MTP bench with the tier on, before and after
  ([GitHub #828](https://github.com/gpillon/ignis/issues/828)).
