# The image job's per-step latent transposes cost 14-22 ms at 2048x2048, and an edit decoded its condition images one core at a time

- Kind: experiment
- Status: current
- Observed: 2026-11-25
- Last verified: 2026-11-28
- Scope: server / `images::leaf` (the latents' host transposes) and `images::routes::decode_conditions`
- Topic: image
- Related: [GitHub #735](https://github.com/gpillon/ignis/issues/735), [GitHub #737](https://github.com/gpillon/ignis/issues/737), [The image job's PNG encode on the host](2026-11-25-image-png-encode-on-the-host.md), [The image leaf meets the survey's bars](2026-10-14-image-model-on-the-5090.md)
- Superseded by: none
- Summary: Tiled, the latent transposes save 14-22 ms a 2048x2048 step on one host and ~3.6 ms on the 5090's; ten condition images decode 2.5-3.4x faster on 2 threads, at about the serial memory once no full frame is copied.

## Question

[The PNG encode](2026-11-25-image-png-encode-on-the-host.md) was the largest host cost
after the leaf's decode. What else does the host do between the GPU calls of a job,
and what does it cost?

## Evidence

Release builds, one 24-thread x86-64 Linux host, best of 3-7, the repo's own functions
(`packed`, `channels`, `decode_conditions`) timed from in-module tests that were not
kept; synthetic 2048x2048 photo-like pictures.

**The latents' transposes.** `ImageRunner::denoise_step` takes the job's host latents,
channel-major, and the leaf's slot is `[y · w + x][c]`, so every step runs `packed`
(host to leaf) and `channels` (leaf to host) over 64 channels:

| target | `channels` before | `channels` after | `packed` before | `packed` after |
|---|---|---|---|---|
| 1024x1024 | 1.26 ms | 0.04 ms | 0.13 ms | 0.06 ms |
| 2048x2048 | 14.3-22.1 ms | 0.17 ms | 0.54 ms | 0.26 ms |
| 2752x2752 | 0.46 ms | 0.30 ms | 0.99 ms | 0.46 ms |

The 2048x2048 grid is 16,384 cells, so the 64 channels' writes sit 64 KiB apart and map
to the same cache sets: the same loop over 29,584 cells (2752x2752) takes 0.4 ms. It
ran at every one of the 8 steps. A tile of 128 cells was the best of 32 to 512 at every
size, and the result is a permutation, equal to the plain one value for value.

**The edit's condition images.** `decode_conditions` decoded and resized them one after
another. 2048x2048 PNGs, each resized to ~1 MP:

| images | serial | side by side |
|---|---|---|
| 1 | 89 ms | 90 ms |
| 2 | 174 ms | 92 ms |
| 4 | 350 ms | 98 ms |
| 10 | 903 ms | 114 ms |

Measured and left alone: `TargetLatents::noise` 12.2 ms at 2048x2048 (3.1 ms at
1024x1024).

**Rechecked on the 5090 host's CPU (2026-11-28, #737).** An i9-10900K (10 cores, 20
threads), Windows 11, release builds. The transposes, as a standalone copy of both loop
pairs (min of 15, a fresh `Vec` per call as the server allocates one):

| target | `packed` before | after | `channels` before | after | saved per 8-step job |
|---|---|---|---|---|---|
| 1024x1024 | 0.99 ms | 0.50 ms | 0.84 ms | 0.42 ms | 7 ms |
| 2048x2048 | 4.08 ms | 1.80 ms | 3.45 ms | 2.12 ms | 29 ms |
| 2400x1792 | 5.05 ms | 2.50 ms | 2.45 ms | 2.09 ms | 23 ms |
| 2752x1536 | 3.64 ms | 1.43 ms | 2.01 ms | 1.91 ms | 19 ms |

Into a preallocated buffer the plain `channels` takes 1.9-3.0 ms at 2048x2048 against
0.5-0.7 ms at the other presets, so the power-of-two cost is there, smaller than on the
first host; the fresh allocation's page faults are most of what is left.

The condition decode, `decode_conditions` from a temporary test, one process per row,
ten synthetic photo-like images; time, then the peak commit the decode added:

| images | serial (before) | side by side, unbounded | 2 threads, after | 10 threads, after |
|---|---|---|---|---|
| 10 PNG 2048x2048 | 2098 ms, 77 MiB | 259 ms, 403 MiB | 610 ms, 88 MiB | 179 ms, 282 MiB |
| 10 PNG 4096x4096 | 5483 ms, 181 MiB | 1049 ms, 1446 MiB | 2198 ms, 200 MiB | 629 ms, 844 MiB |
| 10 JPEG 4096x4096 | 7847 ms, 182 MiB | 1293 ms, 1447 MiB | 3013 ms, 210 MiB | 870 ms, 884 MiB |
| 10 WebP 4096x4096, lossy, no alpha | not measured | not measured | 4079 ms, 227 MiB | 1123 ms, 977 MiB |

Unbounded, a 16 MP image in flight held ~145 MiB, not the 64 MiB of its frame: the PNG
decode kept its buffer and an RGBA copy of it, and `resize_rgba` the frame, a
premultiplied copy of all of it and the horizontal pass. "After" is the PNG and WebP
decodes widening their samples in place, the JPEG one writing each pixel as RGBA where
its EXIF orientation puts it, and `resize_rgba` premultiplying one row at a time into
the horizontal pass, on Pillow's `INT32` sums, byte for byte the same result: ~85 MiB
for a PNG or a JPEG and ~100 MiB for a WebP in flight. The JPEG and WebP rows are a
later run, which read 3106 ms and 257 MiB for JPEG and 4087 ms and 226 MiB for WebP on
2 threads before their decodes changed. On 1 thread after, the same run took 1058 ms and
65 MiB (10 PNG 2048x2048), 3943 ms and 121 MiB (PNG 4096x4096) and 5818 ms and 126 MiB
(JPEG): 2 threads take 1.8-1.95x less time. One 16 MP image's split: PNG decode 196 ms,
JPEG decode 411 ms, resize 356 ms before and 227 ms after.

## Finding

Observed: at 2048x2048 the transposes cost 14-22 ms a step, ~115-180 ms of a ~6.8 s job
(2-3%), and ~10 ms of a 1.37 s job at 1024x1024. Tiling removes it and slows no size
tried.

Observed: the condition images' decode and resize scale with the images on a host with
the cores; one image is unchanged.

Inferred, not measured: the cache conflict is the cause of the 50x gap between the two
grids; the tile removes it, and the other grid sizes in the table agree.

Observed on the 5090 host's CPU: the transposes' saving is ~20-30 ms a job, about 0.4%
of a 2048x2048 one. Decoded side by side without a bound, an edit's condition images
took up to 8x the serial path's memory; bounded by `image.max_condition_decode_threads`
(default 2) and with the full-frame copies gone, they decode 2.5-3.4x faster than
serial for 88-210 MiB against 77-182 MiB.

## Implications

- An edit's condition decode is worth parallelising only under a bound: on 2 threads it
  takes about half the 1-thread time for about the serial path's memory, and each thread
  more adds one image in flight, ~85-100 MiB at 16 MP.
- The transposes' tiling is free and value-for-value the same; how much it saves depends
  on the host's cache: ~3.6 ms a 2048x2048 step on the 5090's, 14-22 ms on the first host.

## Limits and unknowns

- Two CPUs, synthetic pictures. The side-by-side gain is bounded by the host's cores.
- The transposes' PCIe transfers (4 MB each way a step at 2048x2048, ~0.7 ms) remain;
  the job still round-trips its latents every step.
- No GPU run.

## Follow-ups

- Keep the latents on the device between steps: needs `ImageRunner`'s signature to change.
  After tiling the transposes are ~4 ms a step on the 5090 host, plus the ~0.7 ms
  transfer, under 1% of a job.
