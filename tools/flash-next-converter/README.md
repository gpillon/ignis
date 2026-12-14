# Flash-Next converter

Spec 01 (GitHub #299): the offline
tool that turns `Qwen/Qwen3.8-Flash-Next` at revision
`de4b8e4d43b917e7706784d8bb445c9af86a3540` into ignis **work files** (trellis experts with a K
per expert, FP8 non-experts, the INT4 n-gram table), the **reference recordings** and the
**routing traces**, in one layer-streamed GPU pass. The byte contract is
`docs/formats/flash-next-layout.md`; the Rust packer (`ignis-artifact-pack`, `crates/artifact`)
assembles the `.ninfer` container from the work files. Python never writes the container.

The recipe and the pass are the compression study's run 8 (`real/e2e8.py`), ported here.
Nothing under `.scratch` is imported or named by the Python: the study's token files, its
n-gram cache and the coverage sample's parquet files are passed by command-line arguments
(`launch.ps1` holds their default paths) and pinned by `corpus_manifest.json`.

## Files

| File | What it is |
|---|---|
| `convert.py` | The command: `run` (the conversion; preflight, resume, stop file), `verify` (after packing: decode sampled experts from the container) and `fixture` (a reduced work tree for the packer's tests). |
| `pipeline.py` | The pass: three streams per layer (BF16, quantized, FP8-only), Hessians, the four-K sweep, allocation, work files, replay of finished layers, the n-gram table sweep, the kernel recordings. |
| `finish.py` | After the last layer: the head, stored references, the G1 fixture, traces, the verdicts (acceptance 2-4), `converter.json`, `report.txt`. |
| `driver.py` | The layer loop: DONE markers checked on resume, replay, the crash-safe checkpoint, the stop file (exit 75). |
| `layout.py`, `fp8.py`, `table.py` | The byte formats of flash-next-layout.md: expert records and index, FP8 row-scale payloads, INT4 g32 table rows, the non-expert encoding rule, the DONE protocol. |
| `allocate.py` | Run 8's Lagrangian K allocation, rate = K + fp16 scales. |
| `corpus.py`, `corpus_manifest.json` | The study's run 4-8 calibration/test set in its order; every source checked against the allowlist; token files pinned by sha256; the n-gram cache pinned per shard (size and the sha256 of its first and last MiB, all 128 shards; a full hash of 102 GB is too slow); the coverage sample's parquet files pinned by sha256. |
| `container.py` | Reads expert records back out of a packed container (for `verify`). |
| `fetch.py` | HTTP range fetcher at the pinned revision (the study's, ported). |
| `trellis.py` | The only exllamav3 user: batch quantizer, the decode oracle, the reconstruct checksum. |
| `preflight.py` | GPU lock owner, GPU workloads by name, VRAM in use (the Makefile's gpu-guard rules), VRAM cap, disk. |
| `checkpoint.py` | The checkpoints it takes (Flash-Next, Qwen4-35B-A3B and its abliteration): where each is published, its dimensions, its frontend files. Every dimension the pass reads comes from here, and a config that states another is refused. |
| `source_diff.py` | The CPU check of a derived checkpoint against the one it was derived from: every tensor's bytes compared, the changed ones counted by kind and layer, and a change outside the stated ones refused (GitHub #962). |
| `fixture.py` | The reduced work trees (Flash-Next's 2 layers and 8 experts, Qwen4-35B-A3B's one block; the tests' `crates/artifact/tests/fixtures/`). |
| `launch.ps1` | Detached launch: hidden process, streams to files, exit-code sentinels, GPU lock held for the whole chain (pass, packer, verify) and released at its end, then the expert hash on the CPU. |
| `test_*.py` | Unit tests (CPU only). |

## Tests

```
F:/ai/ngram-venv/Scripts/python.exe -m pytest tools/flash-next-converter -q
```

## The full conversion

Check `make gpu-status` and `bash ../.inference-qwen-worktrees/.swarm/gpu-lock.sh status`
first. Then, from the repository root:

```
powershell -NoProfile -ExecutionPolicy Bypass -File tools/flash-next-converter/launch.ps1 `
    -CkptDir <BF16 stream's checkpoint dir> -CkptSmallDir <other streams' checkpoint dir> `
    -LockOwner flash-next-convert -StopFile <out>/STOP
```

Defaults: `-Out` the directory `IGNIS_FLASH_NEXT_DIR` names and `-Python` the interpreter
`IGNIS_FLASH_NEXT_PYTHON` names (`local.mk.example`), `--prefetch 0` (RAM), the packer at `target/x86_64-pc-windows-msvc/release/ignis-artifact-pack.exe` (build it with `cargo build --release -p ignis-artifact --bin ignis-artifact-pack`).

- **Watch:** `convert.log` in `-Out` (one line per layer: time, RSS, VRAM peak, MoE dB beside
  run 6 / run 8, rates, K histogram); `convert.exit` appears when the pass ends.
- **Exit codes of the pass:** 0 done; 75 stopped by the stop file; 4 stopped because a drive
  filled during the run (before a layer, F: must hold the rest of the output + 5 GB,
  `--disk-floor-gb`; a checkpoint needs room for its slot on E:/C:), checkpointed first when
  it can be, relaunch after freeing space; 2 refused (GPU lock, a GPU
  workload or VRAM in use, disk, a work tree of another configuration); 3 done but an
  acceptance check FAILED (rates over `--budget`, the MoE error of acceptance 3, KLD or MMLU of
  acceptance 4, or a work-file re-decode mismatch): the report names the fallback, a
  re-conversion at a 3.0-bit mean into a new `-Out` with `-Extra "--budget 3.0"` (its rate
  check then follows the 3.0 budget); 1 error (traceback in `convert.log`).
- **After an exit 0** the hidden process runs the packer (`pack.exit`) and then `convert.py
  verify` (`verify.exit`, `verify.json`: the sampled expert projections decoded from the
  container's bytes against the sha256 the pass recorded), still under the lock.
- **The expert hash** (GitHub #901): once the packer exited 0 and the lock is released, when the
  container's sidecar (`<artifact>.conversion.json`) records a `complete` conversion (a dry
  run's container is not of the published geometry the hash binds), the hidden process runs
  `crates/artifact`'s `real_flash_next_expert_bytes_are_the_converters` on `-Out`'s container:
  every layer's expert bytes against the converter's `experts.bin`, on the CPU, about 3 minutes
  beside the test's build (`hash.out`, `hash.err`, `hash.exit`: the test's exit code, 0 when the
  bytes are the converter's). The GPU profile does not run it. After a pack by hand
  (`ignis-artifact-pack --work <out>/work`: a pack resumed or run again), run it by hand from
  the repository root; it runs only when asked for, so a missing container fails it:

  ```
  IGNIS_FLASH_NEXT_DIR=<out> cargo test -p ignis-artifact --test flash_next_artifact -- --ignored --exact real_flash_next_expert_bytes_are_the_converters
  ```
- **GPU windows:** create the stop file; the converter checkpoints before its next layer and
  exits 75, releasing the lock. Delete the stop file and launch the same command again.
- **Resume after a crash:** launch the same command. Every finished layer's files are checked
  against its DONE (a torn one is redone); the state comes from the checkpoint, or is replayed
  from the finished layers' work files and re-fetched BF16 weights (~130 s per layer) when the
  checkpoint is missing, torn or past a redone layer.
- **One configuration per tree:** a dry run goes to its own `-Out`, e.g.
  `-Out F:/ai/models/fn-dryrun -Extra "--layers 2 --table-shards 4 --ckpt-every 1"`.

## Qwen4-35B-A3B

The same pass at the model's own dimensions (GitHub #800), reading the checkpoint at its pinned revision over HTTP,
with no local copy of its 114 GB. The experts are allocated a mean of 3 bits per weight. The run must hold the repo's
GPU lock, so it goes through `make gpu-run`, from the repository root:

```
make gpu-run GPU_LOCK_WAIT=86400 CMD='F:/ai/ngram-venv/Scripts/python.exe tools/flash-next-converter/convert.py run --model qwen4-35b-a3b --ood-dir <ood> --windows-dir <windows> --ckpt-dir <dir> --ckpt-small-dir <dir> --prefetch 0'
```

- It writes `F:/ai/models/Qwen4-35B-A3B-ignis` (`--out`), about 30 GB. The n-gram table comes from the checkpoint
  too (41 GB of downloads, one part at a time). An interrupted run resumes by the same command.
- The calibration corpus is Flash-Next's: its ids are Qwen4's as they are (the two vocabularies, merges and special ids are the
  same).
- The canary questions are laid out as Qwen4's encoder does, and its published chat template is not rendered.
- It is judged on its rates and the re-decode alone: the MoE error, the KLD and the MMLU-Pro proxy are in the report, with no
  baseline, and the owner decides on them. A `FAIL` (exit 3) is a verdict on the numbers: the work files are complete.
- The container is packed by `ignis-artifact-pack --family qwen4-35b-a3b --work <out>/work`.

### Its abliteration

`--model qwen4-35b-a3b-abliterated` converts `huihui-ai/Huihui-Qwen4-35B-A3B-abliterated` at its pinned revision
(GitHub #962) by the same pass: the family's dimensions, rate and file names, read from the repository's full shards
(`model-000NN-of-00033.safetensors`), its tokenizer and chat template at the repository's root. Its
`abliterated-patch-all/` directory, XOR-obfuscated patches and the script that decodes them, is never read and the
script is never run. The run names its own `--out`: this checkpoint has no directory of its own, so it never writes
into the published model's.

Before the GPU pass, the check on the CPU that the abliteration changed what it states and nothing else:

```
F:/ai/ngram-venv/Scripts/python.exe tools/flash-next-converter/source_diff.py --derived qwen4-35b-a3b-abliterated --base qwen4-35b-a3b --layers 3-31 --state <dir>
```

- It compares every tensor of the two checkpoints byte for byte and counts the changed ones by kind and layer. The
  kinds an abliteration may change are the four projections that write to the residual stream: the attention output,
  the GDN output, the shared expert's down projection and the routed experts' down projection.
- It exits 3, naming them, when a tensor outside those kinds and `--layers` changed, or a frontend file differs:
  the work stops there.
- Each checkpoint is 114 GB. A file of either that somebody downloaded (`--derived-dir`, `--base-dir`) is read in
  place of the download once it is whole; `--only <file>` compares one file's tensors, so that its two copies can be
  deleted before the next pair is downloaded.

On this checkpoint it exits 3. Of its 1,466 tensors 118 are not the base's: 87 of the four kinds, all in layers 3 to
31 (the attention output in the 8 layers that have one, the GDN output in the other 21, both down projections in all
29), and the 31 `mtp.*` tensors. Those 31 are not the abliteration's: they are, byte for byte, the MTP head
`Qwen/Qwen4-35B-A3B` holds from `c93e56b88723044caa5fb44d752795e41f7a0cc8`, a later revision than the one the
published file is converted from. The pass reads no `mtp.*` tensor, and the file holds the published file's MTP head
(below), so the pass went on from there.

The container is packed under a weights id of its own, which is what tells its weights from the published model's:

```
ignis-artifact-pack --family qwen4-35b-a3b --work <out>/work --weights-id trellis-3p0-fp8rows-q4g32-abliterated-ab982bc
```

The MTP head, the vision tower and the DFlash2 drafter are not converted again:
`ignis-artifact-file repack --main <container> --parts-of <the published model's .ignis>` carries the published
file's into the new file as they are. The vision tower's source tensors are the published model's. The MTP head's
are not (above): the file holds the head the published file holds, not the one this checkpoint stores. The head and
the drafter were made for the published weights, and neither was measured on the abliterated ones.

GitHub #972 converted the head of `c93e56b8` (`convert_head.py run --model qwen4-35b-a3b`, which reads the head at the
checkpoint's `head_revision`) and put it into the published files and the abliterated ones with
`ignis-artifact-file replace --part mtp=<head> --main <the published model's .ninfer>`, every other part as it was:
from then the abliterated files hold the head their checkpoint stores, converted on the published trunk's states.

## Departures from the study

- **An expert with no calibration token** is quantized with the layer's Hessian (gate/up: the
  layer H; down: its activations' second moment over 64K calibration tokens), as spec 01
  says, where run 8 left it to exllamav3's uncalibrated fallback. Such an expert still gets
  K = 2 (zero routed energy). The dry run's layer 0 had 6 of them.
- **FP8 scales are bf16** (the container's existing format), rounded up from amax/448.
- **The hot-row list** ranks the calibration set together with the research session's n-gram
  coverage sample (flash-next-layout.md §7.3).

## Resources

Measured on the 2-layer dry run of 2026-10-05 (`--layers 2 --table-shards 4`), on this machine.

- **Layer 0 reproduces run 8:** MoE error -20.97 dB, rates 2.4982 / 2.5000, K histograms
  gu [189, 163, 156, 4], dn [228, 130, 133, 21], all identical to run 8's layer 0 (before the
  zero-token Hessian fallback, which touches 6 unrouted experts there).
- **Time:** GDN layer ~700 s (K sweep ~635 s, BF16 stream ~30-85 s, quantized and FP8-only
  streams ~17 s); a QSA layer adds ~200 s (the checkpoint's own indexer on the eight 8192-token
  windows, ~12.9 s per window per stream). 36 x 700 + 12 x 900 s, plus start-up, checkpoints,
  the layer fetches of `--prefetch 0` (~45-120 s each) and the head (~70 s): **~11 h**.
- **VRAM:** peak reserved 23.8 GB under the 24 GB cap (`--vram-gb`); ~25.6 GB on the card with
  the desktop.
- **RAM:** peak working set 39.1 GB during layer 0 with `--prefetch 1` (states 20.4 GB, layer
  1's n-gram rows 4.4 GB, the next layer's BF16 weights ~5 GB, the K sweep's records ~3.6 GB);
  `--prefetch 0` (the launcher's default) saves the ~5 GB of the next layer.
- **Disk:** work files ~0.89 GB per layer (experts 0.79), globals 1.28 GB, the INT4 table
  28.8 GB, references and traces ~1 GB: **~74 GB on F:** at the end of the pass; the preflight
  refuses below what is still to write + 15 GB (+ the small checkpoint when it is on the same
  drive). Packing moves the work files into the container and deletes them as it goes (peak
  ~74 GB + one unit).
- **Checkpoint:** one slot, 13.5 GB (BF16 stream) on `E:/flash-next-ckpt` + 6.9 GB (quantized
  and FP8-only streams) on `C:/flash-next-ckpt-small`; written in 53-83 s, loaded in 38 s;
  every 3 layers (`--ckpt-every`), after the last layer and at every clean stop: a crash costs
  at most 2 layers, and about 20 min of checkpoint writes in all. The old slot's files are
  removed before the
  new ones are written (two copies do not fit), so the peak is one slot; the slot is marked
  invalid first and a torn slot is never loaded.
- **Resume:** checked on the dry run: a relaunch with the stop file present loads the
  checkpoint and exits 75; a relaunch without it resumes from the checkpoint and writes
  references bit-identical to the uninterrupted run's; with the checkpoint torn, the replay
  from layer 0 writes them bit-identical too.
