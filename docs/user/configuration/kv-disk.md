---
title: "KV-disk"
description: "The disk tier under the host KV pool, for long contexts."
sidebar:
  order: 7
---

The tier below KV-RAM ([ADR 0045](../../adr/0045-the-kv-pool-follows-residency-and-state-goes-down-to-disk.md)):
when a sequence has to leave the device and KV-RAM has no room for it, or
KV-RAM needs room for a newer one, its state is written to a file instead of
being dropped, and read back when its turn comes -- exactly where it stopped,
with no token re-prefilled. Retained prompt checkpoints KV-RAM gives up go
there too, and a later request on the same conversation restores from the
file when that saves at least the restore floor (8,192 tokens on Flash-Next
and on Qwen4-35B-A3B, 16,384 on the 27B) over re-prefilling.

| Flag | Env | Default | Meaning |
|---|---|---|---|
| `--kv-disk-bytes <bytes>` | `IGNIS_KV_DISK_BYTES` | `4G` on Flash-Next (about three whole 262K-token lanes, ~1.25 GB each) and on Qwen4-35B-A3B (one whole 1,048,576-token conversation, 3.8 GB), `0` (off) on the 27B | The tier's ceiling (accepts `K`/`M`/`G`). At start it is cut to the volume's free space less a 10 GiB margin, and printed with the directory on `ignis.kv_disk.ready`; a WARN says when it was cut, and a volume with no room above the margin starts without the tier. A write that would cross the margin is refused and the state stays where it was; a write that deletes older files to make its room asks the volume only for what it adds, so a budget cut to the volume's free space keeps taking newer state in place of older. `0` turns the tier off. (`make` knob `KV_DISK_BYTES`.) |
| `--kv-disk-path <model\|auto\|dir>` | `IGNIS_KV_DISK_PATH` | `model` | Where the files go, by the n-gram cache's rule: `model` is the artifact's own directory, `auto` is `LOCALAPPDATA/ignis/cache/kv-disk` on Windows and `XDG_CACHE_HOME/ignis/kv-disk` or `HOME/.cache/ignis/kv-disk` on Linux, anything else is that directory. (`make` knob `KV_DISK_PATH`.) |
| `--kv-disk-restore-floor-tokens <tokens>` | `IGNIS_KV_DISK_RESTORE_FLOOR_TOKENS` | `8192` on Flash-Next and Qwen4-35B-A3B, `16384` on the 27B | The restore floor: the fewest prompt tokens a checkpoint's file must save over the best match still on the device or in KV-RAM to be read back. Lower it on a fast disk, raise it on a slow one. The default is the model's own, one prefill chunk on Flash-Next and the [measured break-even](../../findings/2026-10-07-kv-disk-arithmetic-on-the-rtx-5090-host.md) on the 27B. |

- Each process writes in its own `ignis-kv-disk/<pid>-<nonce>/` directory
  there, locked for its life, and removes it at shutdown; a dead process's
  directory is removed at the next start. Nothing is reused across a restart,
  and two servers on one location never touch each other's files.
- One file per state, written with unbuffered IO in 32 MiB windows through
  64 MiB of pinned staging reserved at load, on two IO threads of its own. A
  file's header is written last, with a CRC32 per window: a file torn by a
  crash, corrupted, or written by another load is never restored. A live
  request whose file is refused is prefilled again from its tokens.
- The model thread never waits on the disk: a move is a few steps during
  which the other lanes keep decoding, and a Flash-Next prefill's n-gram
  reads go before the tier's. A write from KV-RAM runs at the
  disk's speed, not a window a step, and finishes with no request running.
- KV-RAM keeps room for the prompt checkpoint the device will
  move down next: once the device's retained slots are full, the state that
  move would send to the disk is written there ahead, deleting for it, as
  that move would, the files that rank below it, so the checkpoint finds its
  room at once. KV-RAM so holds up to one checkpoint less, which the disk holds
  instead; one that saves fewer tokens than the restore floor is never read
  back from there, so for a short checkpoint the room costs its reuse one
  move early. A checkpoint can still be dropped as before when no room
  stands for it:
  - it is the second moved down within one write: several requests reaching
    their checkpoints in the same step, or a short prompt reaching its system
    block and its checkpoint in one;
  - it moves down to free KV pages for a request rather than a retained slot,
    which can pick another checkpoint than the one the room stands for;
  - the device moves down a retained system block, for which no room is kept;
  - the disk would have to delete a file that ranks above the state to write
    for it, such as the main conversation's recent checkpoint for a
    subagent's.

  A budget far below the default keeps less: one that holds a single long
  checkpoint replaces it with each newer one, and in the bench's replay a
  512 MiB budget resumes none of the five re-sent prompts.
- When the device, KV-RAM and the disk are all full of live work, a new
  request waits in the queue until room returns: nothing is refused or loses
  work for it (the in-flight cap's 503 is unchanged).
- A live sequence's move comes before retained state's: when the disk is
  writing a prompt checkpoint only to make room in KV-RAM for other retained
  state, a live sequence that has to go to the disk, and that the disk can
  take, is written first; that checkpoint stays in KV-RAM.
  One moving into KV-RAM waits for the space the
  checkpoint's file frees when that space is what it needs. From 0.12.0,
  when the checkpoint's file would not free enough and the next state KV-RAM
  gives up, a live sequence's or retained state, would make the room by
  leaving with the checkpoint staying, that state goes first and the
  checkpoint stays in KV-RAM, so the move waits for one file at most, not
  two: a live sequence's state once the disk is known to take it, retained
  state to the disk where the disk takes it, and dropped where the disk ranks
  it below its lowest file, as it always is. When the room needs both the
  checkpoint's file and that state's departure, the move waits for both.
- From 0.12.0 a live sequence the volume would turn away at its margin, as
  the volume stands when a request needs its room, gives nothing up: the
  request waits with the retained state where it was, and the refusal is
  counted and logged once, as a refused write is. Two live sequences that
  have to go to the disk for the same request are read together, so a pair
  whose files the volume takes one at a time and not both gives nothing up
  either. Once the request's room can be made, the room counted for the
  live sequences it needs moved is held to the end of that step (the
  counted room): on the disk, the room for their files in the tier's budget
  and on the volume; in KV-RAM, the bytes of the one moving there when
  KV-RAM has room for it as it stands, or when the disk's write of a prompt
  checkpoint gives way to make it, until it moves. A prompt
  checkpoint KV-RAM would write to the disk to make room for other retained
  state does not take the disk's. Where the write would make that room now
  the checkpoint is dropped instead, as one the disk ranks below its lowest
  file is; one written ahead stays in KV-RAM for a later step. Neither is
  logged as a refused write. Retained state the request gives up on the
  device moves into KV-RAM only beside the counted bytes, making its room
  there as before, or, when other retained state's departure makes the
  moving sequence's room, into the free bytes that departure leaves it, if
  it ranks above that state; where they leave it none, it is dropped, and nothing
  already in KV-RAM is dropped or written to the disk for it. So under
  pressure more retained state is dropped instead of moving down a tier,
  among it a prompt checkpoint that would have moved into KV-RAM while the
  live sequence waited for a file, and when the counted move then fails to
  start (a copy or a file that fails), what was given up for it is lost.
  The room is held for one step only: of two live sequences bound for the
  disk the second moves in a later step, one move at a time, and a file for
  retained state started in between can still take its room on the volume.
  KV-RAM's counted room is a number of bytes, not a place in its memory: a
  checkpoint that fits beside them can still split the free space so that
  the live sequence no longer fits in one piece, and its move can then
  still wait.
- With metrics on (the default) the tier is `tier="disk"` on the retained-state series and
  `ignis_kv_disk_*` (bytes, spills, failures); the Monitor shows a Disk row.
