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
- Summary: Qwen4-35B-A3B, #810's reuse bench on the scheduler: KV-RAM room made through a KV-disk write cost the pushed checkpoint, 3 of 5 resumed; room kept standing resumes 5 of 5, on a full ledger only if the write ahead deletes lower files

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

**The replay** (`crates/core/tests/core_cpu/kv_disk_bench_replay.rs`, `cargo test -p ignis-core --test
kv_disk_bench_replay`): the bench's 40 requests one at a time on the scheduler with its fake disk, in their classes
(the long agent requests `agent`, the warm-up's chats `interactive`), at Qwen4-35B-A3B's sizes (a 76,678,720-byte
state image and 3,520 bytes a token in `hq-e8-2b`), eight retained slots, a 2 GiB KV-RAM arena its blobs are placed
in first fit, a 2,048-token chunk, the 2.91 GB KV-disk budget #810's runs had, 512 tokens of answer to each agent
request, virtual time (250 ms a prefill chunk and 3 ms a decode round, the card's), and 45 ms between requests; an
advance on every wake of the backend that no advance served, as the engine does. The re-sent long prompts and the
tier each resumed from, both halves tests on the same code (`RoomStanding`, a test seam):

| Prompt tokens | Before: no room standing, writes a window an advance | After: room standing, writes at 1.2 GB/s |
|---:|---|---|
| 21,530 | disk | disk |
| 101,239 | disk | disk |
| 30,064 | **none** | disk |
| 24,798 | **none** | disk |
| 46,920 | KV-RAM | device |

The disk's speed is ADR 0045's figure. A write from KV-RAM hands the writer all its windows when it starts, its
header page is queued on the advance after they land and the file committed on the next, each advance on a wake.

**A full ledger.** A disk hit keeps its file, so a file leaves the ledger only when superseded or displaced, and a
long session's older checkpoints fill it. The same replay after 48 earlier agent requests of 30,000 tokens, one at
a time, on Qwen4-35B-A3B's default 4 GiB budget (`replay_after`; the first row's two room-standing cells are tests,
`on_a_full_ledger_*`), and on emptier ledgers. Each cell: the re-sent prompts resumed of 5; then, from the warm-up on, the device checkpoints
given up, the writes from KV-RAM to the disk started (those of the second pass in brackets), and the disk files
deleted:

| KV-disk budget | Before the bench | No room standing | Room standing, the write ahead deleting no file | Room standing, the write ahead deleting the files below its blob |
|---|---|---|---|---|
| 4 GiB | 48 earlier requests | 2; 13, 13 (1), 5 | 2; 16, 13 (1), 13 | **5; 2, 22 (0), 23** |
| 4 GiB | empty | 3; 2, 2 (0), 0 | 5; 0, 4 (0), 0 | 5; 0, 4 (0), 0 |
| 2.91 GB | empty | 3; 2, 2 (0), 0 | 5; 0, 4 (0), 0 | 5; 0, 4 (0), 0 |
| 1 GiB | empty | 3; 2, 2 (0), 0 | 5; 0, 4 (0), 0 | 5; 0, 4 (0), 0 |
| 512 MiB | empty | 1; 2, 2 (0), 1 | 1; 1, 2 (0), 1 | 0; 0, 9 (5), 7 |
| 4 GiB, a volume no larger | 48 earlier requests | 0; 8, 8 (0), 0 | 0; 2, 0 (0), 0 | 0; 2, 0 (0), 0 |

With room standing the 48 earlier requests leave 102,617,088 bytes free, less than the bench's smallest file
(21,527 tokens, 152 MB): the ledger is full. Without it they leave 1.56 GB free. The volume has the tier's 10 GiB
room past its margin beyond the budget, as a start whose budget was not cut to the volume's free space has, but in
the last row, where it has none, as when the budget was cut. Every write here runs at 1.2 GB/s; on the 2.91 GB
ledger, room standing with writes a window an advance resumes the same five
(`the_room_standing_alone_resumes_every_one_in_this_replay`), and no room standing with writes a window an advance,
0.11.2's writer, resumes the same as at 1.2 GB/s on the 2.91 GB and 512 MiB ledgers, 3 and 1 of 5.

**On the fake disk** (`crates/core/tests/core_cpu/kv_disk_write_ahead.rs`): a checkpoint pushed into a full KV-RAM takes the
room standing for it with no write on its path; the room is a span long enough in an arena, not only free bytes; a
retained prefix the push would give up first holds no room back; a write ahead deletes only the files below its
blob, the push's own write's, and gives up nothing in KV-RAM, a write that fails leaving its blob there; a volume
that refuses is asked once while nothing changes, and a failed write is not started again; a write still under way
when its request ends lands on the backend's wakes, and so does a write ahead that the commit of another starts on
a wake, with no request running. On the runtime's adapter (`crates/runtime/tests/runtime_cpu/kv_disk_transfers.rs`): a spill
from KV-RAM hands the writer every window as it starts and commits on its wakes; a window of one waiting for a
staging slot goes out on the wake of the request that frees it; a withdrawn one drops its queued windows unwritten.

**The card after: not measured here.** The bench with the tier on, before and after, is #828's third criterion and
the coordinator's run.

## Finding

Observed:

- Before, in the replay, the 30,064- and 24,798-token prompts found no checkpoint: each had been pushed into a full
  KV-RAM whose room had to come through a write to the disk, and was given up.
- With KV-RAM keeping room standing for the device's next push, all five resume, and no checkpoint pushed off the
  device is given up. The disk is written twice as often over the run (4 blobs against 2): each kept checkpoint
  displaces one to the disk once KV-RAM is full.
- The writer's pace changes nothing here: room standing with writes a window an advance resumes the same five.
- On a 4 GiB ledger full of earlier files, a write ahead that deletes no file keeps no room standing, and 2 of 5
  resume, fewer than with no room standing on an empty ledger. One that deletes the files below its blob resumes
  all five; over the run it writes 22 blobs, none in the second pass, and deletes 23 files.
- On a volume with no room past its margin beyond the full ledger, none of the five resume, whatever the rule: the
  volume is asked for the new file before the files the write displaces are deleted, so it refuses every write,
  the push's own as well, and what KV-RAM gives up is dropped.
- On a 512 MiB ledger, which holds one long checkpoint, the write ahead that deletes resumes none of the five and
  writes nine blobs, five in the second pass; with none deleted, or no room standing, one resumes.

Inferred:

- In this replay the pushes come seconds apart (a request's publish, then its capture, then the next request's),
  longer than a write at either pace, so the room stands again before the next push whatever the writer's pace.
  The disk's speed should matter where a push follows the last one within a write's time at a window an advance,
  which this replay does not exercise.
- A budget the size of one long checkpoint replaces it with every newer one when the write ahead deletes; the
  default budget holds the five re-sent prompts' checkpoints (1.17 GB) more than three times over.

## Implications

- While the device's retained slots are full, KV-RAM holds up to one blob less, the room for the next push, and
  the disk holds that blob instead. A hit from either costs the first token about the same on the card for a
  checkpoint past the disk's restore floor (8,192 tokens on Qwen4-35B-A3B); a shorter one written ahead is never
  read back from the disk, so it is in effect given up one push early.
- The write ahead deletes the files below its blob, as the push's own write would (ADR 0045): a full ledger is a
  long session's steady state, and there only that keeps the room standing.
- A push meets the rules from before, its checkpoint given up if its room needs a write, when no room stands for
  it: a second push inside one write's time (a batch's checkpoints landing in one step, or a short prompt's system
  block and checkpoint in one); a push from the page path, which picks the least recently used checkpoint whatever
  its class; a retained prefix the device pushes, for which no room is planned; and a first checkpoint the disk
  will not take, a ledger whose files rank at or above it among the reasons.
- A budget cut at start to the volume's free space less the margin takes no new file once it is full, until the
  order of the volume's question and the deletions changes: a write could ask the volume for its file less the
  files it displaces.

## Limits and unknowns

- The replay keeps the bench's shape, not its prompts: system blocks and openers were placed from the trace's
  character counts, and every answer is 512 tokens.
- The disk's speed is ADR 0045's figure, not measured on the bench's volume.
- The earlier requests are one shape, 30,000-token agent prompts; a session's real mix of classes and lengths
  ranks its files otherwise.
- The card's run after the change is owed (above).

## Follow-ups

- The MTP bench with the tier on, before and after
  ([GitHub #828](https://github.com/gpillon/ignis/issues/828)).
