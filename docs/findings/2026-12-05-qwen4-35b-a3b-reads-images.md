# Qwen4-35B-A3B reads images: its W8 tower 0.056 from its BF16 tower against Flash-Next's 0.059, 66 of 66 known answers, and a vision load that plans what its text load plans on the RTX 5090

- Kind: experiment
- Status: current
- Observed: 2026-12-05
- Last verified: 2026-12-05
- Scope: Qwen4-35B-A3B's vision companion (`qwen4_35b_a3b_vision-v2.ninfer`, every matrix W8) on its 3-bit artifact,
  the prompt with images against the reference encoder, the served model on the RTX 5090 (PCIe Gen 3 x16 host,
  Windows/WDDM) under the `rtx5090` profile
- Topic: vision
- Related: [GitHub #827](https://github.com/gpillon/ignis/issues/827), [GitHub #796](https://github.com/gpillon/ignis/issues/796),
  [ADR 0087](../adr/0087-flash-nexts-vision-encoder-ships-in-a-companion-container-and-encodes-in-memory-its-prefill-already-reserves.md),
  [Flash-Next's images checked](2026-11-10-flash-next-images-checked-without-the-bf16-checkpoint.md),
  [the 3-bit artifact against its original](2026-12-04-qwen4-35b-a3b-at-3-bits-per-expert-weight.md),
  [Qwen4-35B-A3B measured on the RTX 5090](2026-12-05-qwen4-35b-a3b-measured-on-the-rtx-5090.md)
- Superseded by: none
- Summary: RTX 5090, Qwen4-35B-A3B's W8 tower 0.0560 rel L2 from BF16 against Flash-Next's 0.0586 (32 images); known answers 66/66 as FN and 27B; vision on plans the same VRAM, decodes 99.7% of off at one lane, 100.3% at three

## Question

Does Qwen4-35B-A3B read images as Flash-Next does, by #555's checks: is its encoded tower as close to its BF16
tower as Flash-Next's, measured the same way; how does it answer images with known answers beside Flash-Next and
the 27B; what does a vision load cost on the RTX 5090, and does its text stay as it was?

## Evidence

The measures, bars and alarm rules are #560's, fixed before its runs (the
[Flash-Next finding](2026-11-10-flash-next-images-checked-without-the-bf16-checkpoint.md)); this run applies them to
a second model, with Flash-Next's figures of that run as the bar. The commands are in
[docs/agents/testing/vision-canary.md](../agents/testing/vision-canary.md#qwen4-35b-a3bs-image-checks-github-827).
Raw output in `H:/qwen4-vision-827/` (the companion's build, the dump, `tower-check.json`, `known-runs/`, the gate's two runs in `gate-a/` and `gate-b/`)
and the GPU tests' logs in the worktree's `.scratch/827/`.

**The companion.** Built from `Qwen/Qwen4-35B-A3B` at `849378c8`: its 333 `model.visual.*` tensors are in four
files, one contiguous range in each (19,850,656 bytes of shard 11, 188,157,248 of 31, 383,602,880 of 32 and
301,531,712 of 33; 893,142,496 bytes in all, SHA-256 `f4a49a20…b964`), read by HTTP range for shard 11 and from the
whole files of 31-33 that were on disk, each held to the hub's size and SHA-256. Every matrix W8 as Flash-Next's
(111 W8 matrices, 222 BF16 objects), the merger writing 2,048 columns: 478,937,440 bytes of payload, the container
479,992,064 bytes (SHA-256 `a4bddca3…2acf`), 480,194,560 bytes of host spans and 478,943,488 on the device.

**The prompt** (CI, `crates/server/tests/server_cpu/qwen4_chat_http.rs`): nine conversations recorded from the reference
encoder (`encoding_qwen4.py` at `849378c8`, run isolated): one image, several, an image between two texts, an image
in an earlier turn, an image in a tool result, images in tool results sent out of order, image tokens quoted beside
an image, an image inside an answer, and thinking off. The image processor the repository names,
`Qwen2VLImageProcessorFast` as transformers 5.17 implements it, gave each picture's grid and patches; the
placeholders were expanded as `processing_qwen4.py` does (read, not run), and the three-axis positions are
transformers 5.17's `Qwen4ExpModel.get_rope_index`, whose code `qwen4_moe` takes over. Through
`/v1/chat/completions`, every case's token ids, positions, rope delta, picture order and patches equal the
recorded ones; the Responses API sends the same prompt. On the canary images the patches are bit for bit the
processor's; on the other PNGs of the processor's fixtures fewer than 1% of the values differ, by at most 2 levels
of 255 (resize rounding), and on JPEGs the decoders differ by 3 to 5 levels on average, as for every model.

**The tower against its BF16 tower** (#555's seam 2): `vision_tower_dump_gpu.rs` encoded #560's 32 images through
the model's processor and media encode under the `host` residency; `tower_check.py reference` ran the BF16 tower
(transformers 5.17's `Qwen4ExpVisionModel`, float32, CPU) on the same patches; `compare --against-record` read
Flash-Next's per-image figures from #560's record of the same images.

| | Qwen4-35B-A3B, W8 | Flash-Next, W8 (#560) |
|---|---:|---:|
| images | 32 | 32 |
| pooled relative L2 | 0.0560 | 0.0586 |
| median of the images' relative L2 | 0.0525 | 0.0512 |
| largest image (2,025 merged tokens) | 0.0681 | 0.0670 |
| median row relative L2, median over images | 0.0352 | 0.0449 |
| centred cosine, mean over images | 0.9971 | 0.9968 |
| control within the item, median (range) | 1.16 (0.95-1.29) | 1.12 (0.84-1.27) |
| control across images, median (range) | 1.20 (1.02-1.66) | 1.22 (1.05-1.53) |

The bar: Qwen4-35B-A3B less Flash-Next, mean −0.0043, 95% interval [−0.0141, +0.0060], lower on 21 of 32 images,
pooled ratio 0.955: at most Flash-Next's.

**Known answers** (#555's seam 1): `tools/vision-known-answers`, the same manifest and photos as #560, through
`/v1/chat/completions` of a server `make start MODEL=qwen4-35b-a3b` started with the profile's own vision (on),
greedy, thinking off: 66 of 66 (canaries 4, objects 27, colours 10, counts 10, texts 10, scenes 5), as Flash-Next and
the 27B in #560; paired difference 0.0 against each, McNemar p 1.0, no alarm.

**On the card** (GPU tests under the profile, `IGNIS_FLASH_NEXT_DIR` naming the model's directory):

- the four canary images answered right through chat completions and Responses, with MTP off and on (2 drafts):
  16 of 16;
- vision on and off at one pinned VRAM budget (27 GiB) plan the same lines: weights 3,211,771,392, program
  2,460,913,136, KV pool 10,723,774,976 (40,761 pages), expert cache 12,130,058,240, prefill staging 0, media
  embedding 0; the item bound 16,384, at a 2,048- and a 1,024-token chunk alike; a 4,096 x 4,096 image (16,423
  prompt tokens) answers "47" and "red";
- an image followed by more than the indexer's dense range of text: answered "47" and "red";
- a follow-up turn: 102 of its 133 prompt tokens cached, the encode 0 s; three questions fanned out over one picture
  encode it once;
- text alone: a 300-token span's logits bit for bit with vision off, on, and at three equal axes; and the text
  logits of the artifact's own windows (300 and 4,096 tokens, context 8,192) and of the 27B (two windows) bit for
  bit before and after the change;
- a sequence with an image through a checkpoint claim (host and device slots), KV-RAM and a spill, at two
  frontiers inside blocks begun on image tokens: every path computes the cold prefill's logits bit for bit; and
  through KV-disk, its 96 greedy tokens its lone run's;
- (2026-12-05, after the review) the same sequence spilled at each frontier and mid-decode through a file, in
  KV-disk's windows cut at Flash-Next's pace (the leaf's `snapshot_window` and `restore_window`, without the tier's
  header page and CRCs): its next logits, rounds and probe the cold prefill's bit for bit;
- greedy MTP on against off on the canary images (MTP-3, BF16 KV, the tower in VRAM): 3 of 8 runs split, each a
  near tie of 2-3 BF16 ulps (ADR 0056's 16); acceptance 42.8% on image prompts (149 of 348 drafts) against 36.6% on
  text (130 of 355);
- a switch from the 27B with vision on to Qwen4-35B-A3B and back answers the canaries on both; a switch to a copy
  without the tower answers `409 vision_companion_missing` naming the file, the 27B serving on.

**What a vision load holds** (the served start under the `rtx5090` profile, `ignis.runtime.flash_next_plan` and
`flash_next_host_plan`): `vision_residency` host, `vision_item_max_tokens` 16,384, `media_embedding_bytes` 0; the
tower's 480,194,560 bytes and the embedding pool's 134,217,728 (2,048 columns at the 32,768-token envelope) in
host memory. With every expert on the card there is no staging ring: the item bound is what the prefill scratch
holds, 2.2 GB at the profile's 1,048,576-token context. Planned at a shorter context (default engine options): at
262,144 tokens and 2,048-token chunks 10,652 under `host`; at 40,960 and 1,024, 1,690; at 8,192 and 128 no image
under `host` (705 under `device`).

**The decode gate** (#555's phase gate, `decode_gate.py`): four `make start` legs, off, on, on, off, under the
profile with the VRAM budget pinned at 27 GiB, a config file of Qwen4-35B-A3B's own settings and
`--qwen435ba3b-vision-enabled` the one difference; each leg's host plan held the tower's bytes exactly when on.
Every leg planned a 10,101,493,760-byte KV pool and a 12,130,058,240-byte expert cache, and every prompt decoded
the same text in every leg (MTP on, 2 drafts). Two runs, minutes apart:

| run | C=1 tok/s (off, on, on, off) | C=1 pairs | C=3 tok/s | C=3 pairs | verdict |
|---|---|---|---|---|---|
| a | 325.7, 324.2, 323.4, 326.9 | 99.55%, 98.94% | 571.9, 572.9, 574.4, 572.1 | 100.17%, 100.41% | fails at C=1 by 0.06 points |
| b | 325.3, 322.8, 325.4, 321.6 | 99.22%, 101.18% | 572.3, 575.4, 573.6, 573.3 | 100.53%, 100.06% | passes |

Over the eight legs, on is 99.72% of off at C=1 and 100.29% at C=3; the off legs alone span 321.6-326.9 at C=1,
1.6%, wider than the gate's 1%.

## Finding

Observed:
- Qwen4-35B-A3B's W8 tower is 0.0560 in pooled relative L2 from its BF16 tower, Flash-Next's 0.0586 on the same 32
  images; at most Flash-Next's on #560's bar (mean −0.0043 [−0.0141, +0.0060]), its controls at 0.95-1.66. The
  interval crosses zero, and the median image is a little further than Flash-Next's (0.0525 against 0.0512): the
  two towers are as close to their BF16 towers, not one closer.
- Known answers 66 of 66, beside Flash-Next's and the 27B's 66 of 66; every canary right on both APIs with MTP off
  and on.
- The prompt with images is the reference encoder's, the processor's and the reference positions', id for id.
- At the `rtx5090` profile's settings a vision load plans every VRAM line its text load plans; its tower and pool
  take 0.61 GB of host memory; the item bound is the processor's 16,384.
- Text logits do not move with vision on, nor for the 27B and Qwen4-35B-A3B with the change.
- Decode with vision on and no image: 99.72% of off at one lane and 100.29% at three over two gate runs; one run
  of two misses the 99% rule on one one-lane pair by 0.06 points, inside the off legs' own 1.6% spread.

Inferred:
- The same recipe holds for a second tower retrained with its model: every matrix W8 lands within the error of
  Flash-Next's, where the 27B's grouped formats would have to be checked again.
- The item bound of a load that holds every expert follows its context, not a ring: at the profile's context it is
  the processor's whole, below it a large image is shrunk to what the scratch holds.

## Implications

- No alarm: the companion ships with every matrix W8 and no KLD against BF16 on image prompts runs.
- The `rtx5090` profile turns Qwen4-35B-A3B's vision on: it costs no VRAM line, no expert cache and no decode
  speed the gate separates from its noise, and 0.61 GB of host memory.
- At 325 tokens a second a lane, the gate's 1% rule is at the noise of one leg: a run that misses it by a hair is
  read with a second run, not as a cost.
- A context well below the profile's lowers the largest image a load encodes whole; `device` residency raises it.

## Limits and unknowns

- One host, one card, Windows only; the tower compared on items of at most 2,025 merged tokens.
- The reference positions and tower are transformers 5.17's `qwen4_exp` code, which `qwen4_moe` reuses; the
  repository's `processing_qwen4.py` was read, not run.
- The known-answer set is small and at its ceiling for all three models: it shows a gross loss only.
- The MTP figures are four canary images at 64 tokens, BF16 KV, the tower in VRAM.
- The short-context item bounds are plans at default engine options, not served starts.
- KV-disk's logits are compared at the leaf, through a file in the tier's windows; the tier itself, its header
  page and CRCs included, is held by greedy tokens, since the scheduler a served load runs shows no logits.
- Flash-Next's own image checks were not run again: its GPU tests, edited to take either model, ran on
  Qwen4-35B-A3B only.

## Follow-ups

- The final `.ignis` file with the `vision` part (#808).
