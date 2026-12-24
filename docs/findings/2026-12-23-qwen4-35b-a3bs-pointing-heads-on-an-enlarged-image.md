# Qwen4-35B-A3B's pointing heads on an enlarged image

- Kind: experiment
- Status: corrected
- Observed: 2026-12-23
- Last verified: 2026-12-23
- Scope: serving / `/v1/decide` `point` on Qwen4-35B-A3B read from its attention heads over a small image enlarged to its file's head size, its trellis and NVFP4 files on the RTX 5090, hq-e8-2b KV
- Topic: decide-pointing
- Related: [GitHub #1023](https://github.com/gpillon/ignis/issues/1023), [GitHub #1017](https://github.com/gpillon/ignis/issues/1017),
  [GitHub #1018](https://github.com/gpillon/ignis/issues/1018), [GitHub #1011](https://github.com/gpillon/ignis/issues/1011),
  [Qwen4-35B-A3B's pointing heads by image size](2026-12-23-qwen4-35b-a3bs-pointing-heads-by-image-size.md),
  [ADR 0117](../adr/0117-a-files-heads-answer-a-point-from-the-image-size-they-were-measured-to-pass-at.md)
- Superseded by: none
- Corrected by: [the route test](2026-12-24-qwen4-35b-a3bs-heads-answer-a-point-on-an-image-the-server-enlarges.md)
- Summary: RTX 5090, sets of 240: enlarged to the head size, Qwen4-35B-A3B's heads hold the floors and beat the chain from 1,536 px (trellis); the NVFP4 file's pass at 1,024 px was a miss through the route (228, floor 230), which passes at 1,920x1080.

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

The runs, 2026-12-23, on the RTX 5090, from the branch `1023-enlarge-study`
after the pre-registration's commit (fc4a4c2a7), the harness as committed
there, built once (`cargo test -p ignis-server --features
cuda,measurement --test qwen4_enlarged_point_gpu --no-run`): three legs
under the GPU lock, the card held by each leg alone (the trellis file's
2,048 px; its 1,536 and 1,024 px; the NVFP4 file's 1,536 and 1,024 px), each
size read once, largest first. The registration said one size a leg; legs 2
and 3 each read two sizes, one test after the other in one process. Each
size was still its own test and its own load of the file, and the smaller
ran only after the larger one's summary was written and read for a clear
miss, so the stopping rule held as registered. The host's CPU was shared
with other work.
The answers, one row a scene with both points, the mapped one and each
request's time, are `.scratch/1023/out/1023-<set>.json` in the worktree,
each size's summary `1023-<file>-<side>.json`, the legs' logs
`.scratch/1023/leg1.log` to `leg3.log`, and the misses' reading
`.scratch/1023/analyse.py`.

Before the run, the harness's tests that are not ignored passed (8): the
floors, the rule's pass, miss and clear-miss cases, the mapping, the edge
rule, the median, and the enlargement against the processor at the five
native and head sizes, which a filter with a = -0.75 fails. After the run,
the code review reorganised the harness and measured no figure again: its
copy of the filter, held patch for patch to the processor before the run,
gave way to the processor's own `resize_bicubic`, now public in
`ignis_artifact::vision`; the rule, the mapping, the median and the
enlargement moved to `crates/server/tests/support/qwen4_enlarged_point.rs`;
and the 8 tests moved to the server's CPU suite
(`crates/server/tests/server_cpu/qwen4_enlarged_point.rs`), which CI runs.

### The verdicts

Points inside the target, of 240 a set: the enlarged heads / the chain on
the native image, with the floor; the margin over the floor and over the
chain; the verdict by the rule.

| file | native side, enlarged to | buttons: heads / chain (floor) | rectangles: heads / chain (floor) | held by: floor / chain | verdict |
|---|---|---|---|---|---|
| trellis | 2,048 px, 2,560 px | 236 / 215 (230) | 240 / 235 (216) | buttons +6 / +21, rectangles +24 / +5 | PASS |
| trellis | 1,536 px, 2,560 px | 232 / 212 (230) | 239 / 239 (216) | +2 / +20, +23 / +0 | PASS |
| trellis | 1,024 px, 2,560 px | **229** / 213 (230) | 240 / 237 (216) | -1 / +16, +24 / +3 | MISS (floors) |
| NVFP4 | 1,536 px, 2,048 px | 231 / 208 (230) | 239 / 235 (216) | +1 / +23, +23 / +4 | PASS |
| NVFP4 | 1,024 px, 2,048 px | 234 / 223 (230) | 240 / 236 (216) | +4 / +11, +24 / +4 | PASS |

No size was a clear miss, so every registered size was read. The trellis
file's 1,024 px misses its buttons' floor by one scene, beating the chain
there by 16 buttons and 3 rectangles.

### Times

The median over each size's 480 questions, in milliseconds: the request
through the route in process (body parse and base64, PNG decode, processor,
vision encode, prefill, and the heads' readout or the chain's digits), and
the enlargement in the client (the native PNG's decode and the resize).

| file | native side | enlarged heads: request | enlargement | chain on the native image: request | heads over chain |
|---|---|---|---|---|---|
| trellis | 2,048 px | 1,080 | 171 | 734 | 1.5 times (1.7 with the enlargement) |
| trellis | 1,536 px | 1,070 | 146 | 432 | 2.5 times (2.8) |
| trellis | 1,024 px | 1,073 | 125 | 270 | 4.0 times (4.4) |
| NVFP4 | 1,536 px | 553 | 109 | 397 | 1.4 times (1.7) |
| NVFP4 | 1,024 px | 549 | 86 | 249 | 2.2 times (2.6) |

The heads' times, and so the ratios, are upper bounds on what an
enlargement would cost served (Limits). The enlarged heads' request costs
what the head size costs, whatever the native size: its prompt is the
head size's (6,533 tokens at 2,560 px and
4,229 at 2,048 px, #1018), where the chain's is the native image's (4,229
tokens at 2,048 px, 2,437 at 1,536 px, and 1,024 image cells with the same
text at 1,024 px).

### Where the enlarged heads miss

Reported, not floored, from the rows above. A near miss lands 3 px or less
from the target, in the native image's pixels:

| file, native side | buttons missed | near misses, each just under a thin button's lower edge | others: another object |
|---|---|---|---|
| trellis, 2,048 px | 4 | 0 | 4 |
| trellis, 1,536 px | 8 | 2 | 6 |
| trellis, 1,024 px | 11 | 4 | 7 |
| NVFP4, 1,536 px | 9 | 5 | 4 |
| NVFP4, 1,024 px | 6 | 6 | 0 |

The rectangles: none missed but one at 1,536 px on each file. The near
misses are on the smallest buttons (short side at most about 3% of the
side, 18 to 32 px at 1,024 px), the point 0 to 3 px under the button's lower
edge; on the NVFP4 file at 1,024 px every miss is one. Of the 11 misses on
the trellis file at 1,024 px, 5 are on the quarter of the buttons with the
shortest side. The image's edges are not where the heads miss: of the 118
buttons within 2% of the side from an edge, over the five button sets, they
missed 4 (3.4%, against 3.2% of all 1,200), where the chain missed 48 of
them (against 11% of all). The chain missed 17 to 32 buttons a set; the
heads and the chain missed the same button 0 to 3 times a set.

## Finding

Observed, against the bars written before the run:

- **Enlarged to the head size, the heads pass on the trellis file at
  2,048 and 1,536 px, and on the NVFP4 file at 1,536 and 1,024 px.** At
  each they meet both floors and beat the chain on the same scenes at their
  own size, by 11 to 23 buttons and 0 to 5 rectangles. Both 1,536 px passes
  clear the buttons' floor by little, 2 scenes on the trellis file and 1 on
  the NVFP4 file, within what another seed could move (Limits).
  (Corrected 2026-12-24, [the route test](2026-12-24-qwen4-35b-a3bs-heads-answer-a-point-on-an-image-the-server-enlarges.md): on fresh
  scenes the server enlarged, the NVFP4 file at 1,024 px missed the buttons'
  floor, 228 of 240 against 230, and held it at 1,920 by 1,080 px; the
  trellis file held it at 1,536 px, 231.)
- **On the trellis file at 1,024 px they miss**, on the buttons' floor by
  one scene (229 of 240 against 230), still over the chain (213) by 16. Not a
  clear miss.
- **A question by the enlarged heads costs the head size's time**: about
  1.07 s on the trellis file and 0.55 s on the NVFP4 file whatever the
  native size, against the chain's 0.25 to 0.73 s on the native image, 1.4
  to 4 times as long, and 0.09 to 0.17 s more for the enlargement in this
  client. These are upper bounds on a served enlargement's cost (Limits).
- **The enlarged heads' misses, as the native size falls, are more and
  more near misses under thin buttons**: 0, 2 and 4 on the trellis file
  from 2,048 to 1,024 px, 5 and 6 on the NVFP4 file, each 3 px or less under
  the lower edge of one of the smallest buttons; the rest land on another
  object. The image's edges are not where they miss (4 of the 118 buttons
  near an edge), where the chain misses 41% of those.

Inferred, not measured:

- The makers draw a scene at fractions of its side, so an enlarged small
  scene puts its button over as many image cells as a scene made at the head
  size; what enlarging loses is sharpness, and it shows on the thinnest
  buttons, where a point read a little low falls out of a button a few
  native pixels tall. On the NVFP4 file at 1,536 px the heads on the native
  image missed in #1018 (217 of 240) and the enlarged heads pass here (231 of
  240), on other scenes of the same makers.
- The trellis file's 1,024 px miss is one button, within what another seed's
  scenes move on a set of 240 (#1018's own limits); the trellis file's
  buttons cleared their floor by 2 at 1,536 px too.

## Implications

- **Serving it is the owner's decision**, accuracy against time: enlarged,
  the heads beat the chain by the rule at every size read (over it on every
  set but the trellis file's 1,536 px rectangles, where they are level, 239
  and 239) and hold the floors from 1,536 px on the trellis file and
  1,024 px on the NVFP4 file (the 1,536 px passes by 2 and 1 buttons, within
  seed noise), at most 1.4 to 4 times the chain's time a question, and a
  prompt of the head size's tokens in the context and the KV cache instead
  of the native image's. Nothing a caller sees changed: below the head size
  the chain answers a `point`, and `"method": "head"` there is refused
  (`image_outside_head_size`).
  (Corrected 2026-12-24, [the route test](2026-12-24-qwen4-35b-a3bs-heads-answer-a-point-on-an-image-the-server-enlarges.md): the owner
  decided to serve it, from 1,536 px square on the trellis file and from 1,920
  by 1,080 px, not 1,024 px, on the NVFP4 file.)
- **What serving would need**: the processor enlarging a `point`'s image
  below the head size to the head size for the heads' prefill alone (its
  `smart_resize` upscale to a lower pixel bound already uses this filter),
  the point and extent mapped back by the scale; the smallest native size
  served that way, per file, as a configuration field whose default is the
  smallest size that passed here (on the trellis file 1,536 px, a pass by 2
  buttons); a question asked of the chain beside the heads in one request
  prefilled twice, the two prompts holding different images; and a route
  test on fresh seeds before it is served.

What a miss left that is worth another look:

- **The near misses under thin buttons**: the head point, the centre of the
  head set's extent, lands a few native pixels low on the smallest buttons
  once enlarged. #1018 saw that extent run small on buttons; its refit of the
  extent on this model's calibration scenes, registered and judged on fresh
  seeds, may recover these and the trellis file's 1,024 px with them.

## Limits and unknowns

- Synthetic square scenes from makers that scale every part with the side;
  a real screenshot made at 1,024 px draws its text and controls at fixed
  pixel sizes, so enlarged it is not a 2,560 px screenshot made smaller. No
  real screenshot is floored.
- One seed per set, sets of 240: a pass or a miss by one or two scenes
  (trellis 1,536 and 1,024 px, NVFP4 1,536 px) is within what another seed
  could move.
- One enlargement, the processor's bicubic, to the head size and no
  further; enlarging past the head size, another filter, and native sizes
  between those read are not measured. Square images only.
- Times in process, through the route with no HTTP, in the test profile
  (opt-level 2), the card held by the leg alone and the host's CPU shared
  with other work; the enlargement's time is this client's, with a PNG
  decode a served enlargement would also do and no PNG encode.
- The heads' times are upper bounds on a served enlargement's: each heads
  request carries the already enlarged PNG, so the route parses and
  base64-decodes its larger body and decodes the 2,560 or 2,048 px image,
  which an enlargement done by the server, from the native image it decodes
  anyway, would not. The ratio with the enlargement adds the native image's
  decode on top, so it counts two decodes where a served enlargement does
  one.
- The chain was asked under `"undetermined": "off"`, #1018's prompt; the
  served default, `hidden`, offers one more option at its first step.

## Follow-ups

- Done: a `point` below the head size enlarged for the heads, served by
  [GitHub #1027](https://github.com/gpillon/ignis/issues/1027) behind a
  configuration field, from the sizes
  [its route test](2026-12-24-qwen4-35b-a3bs-heads-answer-a-point-on-an-image-the-server-enlarges.md)
  passed at.
- Open, tracked on [GitHub #1023](https://github.com/gpillon/ignis/issues/1023):
  the head set's extent refit (#1018's follow-up), which may close the near
  misses under thin buttons.
