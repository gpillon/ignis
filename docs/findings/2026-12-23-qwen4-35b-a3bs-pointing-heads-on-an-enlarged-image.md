# Qwen4-35B-A3B's pointing heads on an enlarged image

- Kind: experiment
- Status: current
- Observed: 2026-12-23
- Last verified: 2026-12-23
- Scope: serving / `/v1/decide` `point` on Qwen4-35B-A3B read from its attention heads over a small image enlarged to its file's head size, its trellis and NVFP4 files on the RTX 5090, hq-e8-2b KV
- Topic: decide-pointing
- Related: [GitHub #1023](https://github.com/gpillon/ignis/issues/1023), [GitHub #1017](https://github.com/gpillon/ignis/issues/1017),
  [GitHub #1018](https://github.com/gpillon/ignis/issues/1018), [GitHub #1011](https://github.com/gpillon/ignis/issues/1011),
  [Qwen4-35B-A3B's pointing heads by image size](2026-12-23-qwen4-35b-a3bs-pointing-heads-by-image-size.md),
  [ADR 0117](../adr/0117-a-files-heads-answer-a-point-from-the-image-size-they-were-measured-to-pass-at.md)
- Superseded by: none
- Summary: Registered before its run: whether Qwen4-35B-A3B's heads, asked a point on a 1,024 to 2,048 px scene enlarged to the file's head size, hold #1018's floors and beat the chain on the native scene, and at what time.

## Question

Qwen4-35B-A3B's attention heads answer a `point` from an image of at least
its file's head size: 6,400 image cells (2,560 px square) on the trellis
file, 4,096 cells (2,048 px) on the NVFP4 file
([#1018](2026-12-23-qwen4-35b-a3bs-pointing-heads-by-image-size.md), served
by #1011). Below it the digit chain answers. The scene makers draw every
part of a scene at a fixed fraction of its side, so a small scene enlarged
to the head size puts its target over as many image cells as a scene made
at that size, only softer. Do the heads, asked the `point` on a small scene
enlarged to the head size and their point mapped back, hold #1018's floors
and beat the chain asked on the same scene at its own size? And what does a
question cost each way? A study: nothing a caller sees changes.

### Pre-registration

Written and committed before the first run that reads a scene of this
study. The bars do not move after this commit. The rule is code, tested on
the CPU before the first run: `floor`, `CLEAR_MISS_SCENES`, `verdict`,
`native_point`, `inside` and `enlarge` in
`crates/server/tests/qwen4_enlarged_point_gpu.rs`, held by that file's tests
that are not ignored.

#### Files and calibrations

The served containers: the trellis file `qwen4_35b_a3b.ignis` (content hash
`c6e64547...`) and the NVFP4 file `qwen4_35b_a3b_nvfp4.ignis`
(`a090c014...`), each with its calibration as #1018 recorded it
(`tools/pointing-scenes/pointing-heads-qwen4-c6e64547.json`,
`pointing-heads-qwen4-a090c014.json`), unchanged: the harness loads each file
as `main` does under `--profile rtx5090` and checks the load's pointing head
and head size are the record's. The uncensored files are not read.

#### Native sizes

Square scenes of 2,048, 1,536 and 1,024 px on the trellis file (enlarged
1.25, 1.67 and 2.5 times) and of 1,536 and 1,024 px on the NVFP4 file
(1.33 and 2 times). The NVFP4 file's 2,048 px is its head size already.

#### The enlargement

One: the resize the server's own image processor applies to an image off
its grid, `ignis_artifact::vision`'s `resize_bicubic`, the reference
processor's antialiased bicubic (Keys cubic convolution, a = -0.5, weights
computed in f64 and kept as f32, each channel accumulated in f32, a
horizontal pass into a u8 intermediate then a vertical one, rounded half to
even). The harness restates it (`enlarge`; the function is not public) and a
test holds it to the processor itself: the enlarged image gives the image
encoder the same patches as the processor's own resize of the native image
to the same size, at each of the five native and head sizes. The target is
the file's head size, 2,560 px square on the trellis file and 2,048 px on
the NVFP4 file. The enlarged image is sent as a lossless 8-bit RGB PNG; on
the 32 px grid, the processor resizes it no further.

#### What is asked, and how it is judged

Each scene, through `/v1/decide` in process on one load of the file, two
requests, the image the whole `state`:

- **The enlarged heads**: the enlarged image, one `point` with the scene's
  instruction and `"method": "head"`. The answer's `pixels` are mapped back
  by the scale (native side over head size) and judged inside the scene's
  target rectangle, edges included, as #1018 and #1011 judge.
- **The chain**: the native image, one `point` with `"method": "chain"` and
  `"undetermined": "off"`, the prompt #1018 read the chain on, judged the
  same way.

#### Scenes

Fresh, with seeds no study and no test read (#993's were 2026122201 to
2026122214, #1018's 202612231801 to 202612231842, #1011's 202612231101 to
202612231106, #1021's 202612231201 to 202612231204), made by the makers
#1018 used, one pair of sets a file and size, 240 buttons and 240
rectangles each. The commands are `.scratch/1023/make-scenes.sh` in the
worktree; each set's directory is `1023-<set>` under
`IGNIS_QWEN4_POINT_SCENES`, and the harness refuses a manifest that is not
the registered set's:

| set | command |
|---|---|
| T2048B / R | `scenes.py --varied --side 2048 --seed 202612232301 --n 240`; `rectangles.py --side 2048 --seed 202612232302 --n 240` |
| T1536B / R | the same at `--side 1536`, seeds 202612232303, 04 |
| T1024B / R | `--side 1024`, seeds 202612232305, 06 |
| N1536B / R | `--side 1536`, seeds 202612232307, 08 |
| N1024B / R | `--side 1024`, seeds 202612232309, 10 |

`T` sets are read on the trellis file alone, `N` sets on the NVFP4 file
alone: each set is read once.

#### The bars

The floors are #1018's for the head set's point, at the size the heads
read: the file's head size, between 1,024 and 4,096 px, where a floor is
the higher of the 27B's 1,024 px and 4,096 px rates for each set, a count
being the rate times the set's size, rounded up. On sets of 240: **buttons 230, rectangles
216**, at every native size. (Read at the native size, the 27B's 1,024 px
button rate would give 225; the heads answer the enlarged image, so its
size's floor is the bar.)

**Beats the chain**, as #1018 wrote it: at least the chain's count on each
set and more over the two together; level with the chain is not enough.

#### The rule

A file passes at a native size when the enlarged heads meet both floors and
beat the chain. Otherwise it misses, the verdict naming which (the floors,
the chain, or both). No route by name is read: the files' calibrations
admitted no `point` by its share alone (#1018).

#### The order and the stopping rule

Each file from its largest native size down, one size a leg. A size where
**both** sets fall 12 scenes or more under their floors (5% of a set) is a
clear miss and ends that file's ladder: no smaller size is read on it. The
harness refuses a size before the larger size's summary is written, after a
clear miss there, and a size read already.

#### Times

For each file and size, the median over its 480 questions of each request's
wall time through the route in process, from its built body to its parsed
answer: the body's parse and base64, the PNG's decode, the processor, the
vision encode, the prefill, and the heads' readout or the chain's digit
decode. The enlarged heads' request holds the enlarged image; the chain's
the native one. The enlargement in the client is timed apart: the native
PNG's decode and the resize (not the PNG encode, which a served enlargement
would not do). One question each way on a flat image, untimed and unjudged,
comes first on each load. The build is the test profile (opt-level 2), the
card held by the leg under the GPU lock.

#### Reported beside the verdict, not floored

Where the enlarged heads miss: the targets' sizes and their distance from
the image's edges, from the misses the run already has.

## Evidence

Pending the run.

## Finding

Pending the run.

## Implications

Pending the run.

## Limits and unknowns

Pending the run.

## Follow-ups

Pending the run.
