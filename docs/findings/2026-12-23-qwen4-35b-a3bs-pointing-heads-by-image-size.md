# Qwen4-35B-A3B's pointing heads by image size

- Kind: experiment
- Status: current
- Observed: 2026-12-23
- Last verified: 2026-12-23
- Scope: serving / `/v1/decide` `point` and `box` on Qwen4-35B-A3B read from its attention heads (the test tap, #1010), its trellis and NVFP4 files and their uncensored counterparts on the RTX 5090, hq-e8-2b KV; tools / `tools/pointing-scenes`
- Topic: decide-pointing
- Related: [GitHub #1018](https://github.com/gpillon/ignis/issues/1018), [GitHub #1017](https://github.com/gpillon/ignis/issues/1017),
  [GitHub #1011](https://github.com/gpillon/ignis/issues/1011), [GitHub #993](https://github.com/gpillon/ignis/issues/993),
  [Qwen4-35B-A3B's heads held to the 27B's pointing bars](2026-12-22-qwen4-35b-a3bs-attention-heads-held-to-the-27bs-pointing-bars.md),
  [the head set holds through `/v1/decide`](2026-09-23-the-head-set-holds-through-decide.md),
  [ADR 0038](../adr/0038-the-compute-seam-carries-an-attention-readout.md)
- Superseded by: none
- Summary: RTX 5090, 240 + 240 fresh scenes a size, the 27B's floors: Qwen4-35B-A3B's heads beat the chain for a point from 2,560 px (trellis) and 2,048 px (NVFP4), uncensored files from 2,560 px; the head box misses everywhere.

## Question

From what image size, on each of Qwen4-35B-A3B's two files, should a
`point`, and a `box` read in the `point`'s own pass, come from the attention
heads instead of the digit chain? The study before this one
([#993](2026-12-22-qwen4-35b-a3bs-attention-heads-held-to-the-27bs-pointing-bars.md))
measured two sizes: at 1,024 px the heads lose to the chain on both files; at
4,096 px they win on both and pass only on the NVFP4 file, the trellis file
missing by one rectangle in 60, on sets where one scene decided. A `box` read
in the `point`'s pass, as the 27B serves a head `box`, beat the chain's box at
4,096 px, but it was read after the first figures and decided nothing. This
study measures the sizes between, and 4,096 px again, on new scenes in sets
large enough that one scene does not decide, with that box registered as a
reading of its own. Then it asks whether each uncensored file may share its
standard file's calibration. #1011 serves what passes.

### Pre-registration

Written and committed before the first dump of this study, calibration
included. The bars do not move after this commit. The rule is code, tested on
synthetic dumps with planted heads before the first run:
`FLOORS`, `floors_at`, `TELLS_AUC`, `TELLS_MIN_MISSES`, `verdict`, `ladder` and
`SIDES` in `tools/pointing-scenes/calibrate.py`, held by
`tools/pointing-scenes/test_calibrate.py` (`SizesStudyTest`).

#### Files

The served containers: the trellis file `qwen4_35b_a3b.ignis` and the NVFP4
file `qwen4_35b_a3b_nvfp4.ignis` (the standard files), then the uncensored
trellis and NVFP4 files (the uncensored check, below). Each dump names its
file's content hash, the key a calibration is recorded under.

#### Sizes

1,280, 1,536, 2,048, 2,560, 3,072 and 4,096 px, square: an image of side `s`
is `s / 32` image cells a side (1,600 to 16,384 cells). A 1,280 px `point`
prompt is about 1,733 tokens, under the 2,051 keys past which this model's
attention reads only the keys its indexer lists, and a 1,536 px one about
2,437, past them: the ladder says whether that boundary is where the heads
start to win. 1,024 px is not asked again: there the heads missed the floor by
17 and 23 buttons in 240 (#993), more than any one scene turns.

#### Scenes

From the makers the 27B's heads were calibrated on
(`tools/pointing-scenes/scenes.py --varied`, `rectangles.py`), with seeds no
earlier study used (#993's were 2026122201 to 2026122214). Calibration seeds
and fresh seeds are apart. The calibration chooses; a fresh scene is read
once, with what the calibration chose. The commands are
`.scratch/1018/make-scenes.sh` in the worktree, in full:

| set | command | role |
|---|---|---|
| C1280B / R / K | `scenes.py --varied --side 1280 --seed 202612231801 --n 120`; `rectangles.py --side 1280 --seed 202612231802 --n 60`; `rectangles.py --blank --side 1280 --seed 202612231803` | calibration: buttons, rectangles, blank priors |
| C1536B / R / K | the same at `--side 1536`, seeds 202612231804, 05, 06 | calibration |
| C2048B / R / K | `--side 2048`, seeds 202612231807, 08, 09 | calibration |
| C2560B / R / K | `--side 2560`, seeds 202612231810, 11, 12 | calibration |
| C3072B / R / K | `--side 3072`, seeds 202612231813, 14, 15 | calibration |
| C4096B / R / K | `--side 4096`, seeds 202612231816, 17, 18 | calibration |
| F1280B / R | `scenes.py --varied --side 1280 --seed 202612231831 --n 240`; `rectangles.py --side 1280 --seed 202612231832 --n 240` | fresh: buttons, rectangles |
| F1536B / R | `--side 1536`, seeds 202612231833, 34 | fresh |
| F2048B / R | `--side 2048`, seeds 202612231835, 36 | fresh |
| F2560B / R | `--side 2560`, seeds 202612231837, 38 | fresh |
| F3072B / R | `--side 3072`, seeds 202612231839, 40 | fresh |
| F4096B / R | `--side 4096`, seeds 202612231841, 42 | fresh |

At each size: 240 fresh buttons and 240 fresh rectangles; for calibration,
120 buttons, 60 rectangles and the five blank priors that give that grid's
fallback cells. 240 is the 27B's own button set, four times #993's 4,096 px
rectangle set and twice its 4,096 px button set: one scene is 0.4 points of a
set, where the trellis verdict of #993 turned on one rectangle in 60.

#### What is read

The dump harness `crates/server/tests/qwen4_attention_head_point_gpu.rs`
(`--features cuda,attn-tap`) on each file, as #993 ran it: the prompt
`/v1/decide` writes for a `point` (the model's own encoder, thinking off,
`point_system(3)`, the forced `{"x":`), hq-e8-2b KV, a 2,048-token chunk, the
served load's context and staging ring; every head of the 10 attention layers
scored at the last position over the image; then the greedy three-digit chain
from the same prefill. **One reading**: the scores over the keys the attention
read, a key it did not read carrying no mass (`IGNIS_POINT_READINGS=read`),
which is what a served readout computes; #993 found it gives the verdict that
scoring every key gives. The fresh scenes are asked the `box` question too
(`box_system(3)`, `{"x0":`), for the chain's box alone; the calibration scenes
the `point` question alone.

#### Calibration

One per file, chosen on the calibration scenes of every size pooled
(`calibrate.py choose` over the six sizes' buttons and rectangles), by the
27B's selection rule and its folds as #993 ran them: the pointing head (the
region rule's inside rate on the buttons, five folds); the head set (spec 14's
selection, its first layer, selectivity 0.5 to 0.9 and mass 0.05 to 0.3 chosen
as the ones with the most point plus box hits of spec 15's anchored reading,
its constants unchanged, on the buttons and rectangles; five folds, each
choosing its own head and thresholds on its training scenes alone). The
fallback cells are found on each size's grid from its blank priors (at least
5% of all heads' peaks, with the first and the last cell). The held-out counts
are given pooled and for each size. The calibration is frozen before any
fresh scene is read.

#### The readings judged

At each size, on the fresh scenes, with the file's one calibration:

1. **The head set's `point`**: spec 15's anchored reading's point, against the
   chain's `point` from the same prefill.
2. **The head set's `box`, read in the `point`'s own pass**, registered here as
   a reading of its own: the set's extent from the `point` question's prefill,
   as the 27B serves a head `box` (`decide.rs` `prompt_kind`), a hit at
   IoU >= 0.5, against the chain's `box` from the `box` question's own prompt on
   the same scene.

Not asked again, and why: 1,024 px (above); the heads after a reasoning (#993:
they miss on every file, size and reading; a reasoned `point` or `box` takes
the chain); the pointing head alone (no served shape here uses it); the box
read from the `box` question's own prefill (#993: there the heads look at the
target's top-left corner).

#### The bars

The 27B's admission floors read as rates (spec 15's for the head set's point
and box), a count being the rate times the set's size, rounded up: at
4,096 px, the 4,096 px rates; at a size between, the higher of the 1,024 px and
the 4,096 px rate for each set and reading (1,024 px: buttons 225/240 for the
point and 180/240 for the box, rectangles 108/120 and 108/120; 4,096 px:
buttons 230/240 and 230/240, rectangles 54/60 and 48/60). On sets of 240:

| size | buttons: point | buttons: box | rectangles: point | rectangles: box |
|---|---|---|---|---|
| 4,096 px | 230 | 230 | 216 | 192 |
| 1,280 to 3,072 px | 230 | 230 | 216 | 216 |

And this model's own chain on the same scenes: the chain's `point` and the
chain's `box`, each from its own prompt.

#### The rule

The last study's, unchanged. A reading passes at a size when, on both fresh
sets of that size, it meets its floors and **beats the chain**: at least the
chain's count on each set and more over the two together. Only then may it
answer with no `method`. A reading that meets its floors and whose share (the
pointing head's region share in the same pass) tells its misses from its hits
at an AUC of at least 0.80, with at least 5 misses over the two sets, passes
for `"method": "head"` alone, the default staying the chain. Otherwise it
misses. As good as the chain is not enough: a reading level with the chain
over both sets misses.

#### A file's served size

For each reading and file, the smallest size at which it and every larger
size pass: by beating the chain, its served size with no `method`; by either
route, its size by name. If 4,096 px misses, it has none (`calibrate.py
ladder`).

#### The order

The calibration scenes of every size first, both files: the pooled choice
needs them all. Then the fresh scenes, from the largest size down. The first
size a reading misses on a file ends that reading's ladder on that file: no
smaller size is run for it, since none could be served. The `box` question is
asked only while the box reading's ladder runs. The verdict is reported with
the number of scenes each set held by. #993's pass of the NVFP4 file at
4,096 px is reported beside it and does not stand in for it.

#### The uncensored check

Last, each uncensored file is read with its standard file's calibration (the
same pointing head, set and fallback cells), through the same harness
(`IGNIS_POINT_ARTIFACT`), on the same fresh scenes, at every size from its
standard file's served size up and only for the readings its standard file
passed, against the same floors and its own chain on the same scenes, by the
same rule. Where it passes at each such size it may share that calibration,
keyed to its own content hash; where it misses it keeps the chain. If the
standard file passed nothing, its uncensored file is not run and this finding
says so. Neither uncensored file is calibrated on its own.

#### Reported beside the verdict, not floored

The calibration's held-out counts; the median distance from the target's
centre per diagonal, of the set's point and the chain's; the share's AUC over
each reading's misses; the chain's first-digit probability as its own signal
of a miss (AUC).

## Evidence

The runs, 2026-12-23, on the RTX 5090 shared with two other agents' work (no
time below is a figure of this study), from the branch `1017-1018` after the
pre-registration's commit (76bbe471b), with the harness and `calibrate.py` as
committed there. Each dump was reduced to features as its leg finished and its
scores deleted (the box question's unreduced, its chains read from its
`.json`); the features, the calibrations, the reads and the run logs are in
the worktree's `.scratch/1018/` (`features/`, `cal/`, `read/`, `logs/`), the
plan and the legs' cost in `.scratch/1018/plan.md`.

**The order as run.** Each file's calibration scenes of all six sizes were
dumped before its fresh ones, with one exception: the first 90 fresh 4,096 px
buttons of each file were dumped in the same hold as that file's 4,096 px
calibration sets, before the calibrations were chosen and frozen (9d4980670).
They were reduced to features there and read only after the freeze, with the
frozen calibration; the departure is in when they were dumped, not in what
chose what. The `box` question was asked on the 4,096 px sets alone, the box's
ladder ending there on both files. The uncensored files' first sets were
dumped in the hold that dumped the standard files' last sizes, at sizes both
standard files had already passed, and every size of each uncensored file's range was
dumped: the ticket asks a verdict at each.

### Prompts and keys

A `point` prompt is 1,733 tokens at 1,280 px, 2,437 at 1,536, 4,229 at 2,048,
6,533 at 2,560, 9,349 at 3,072 and 16,517 at 4,096 px, of which 1,600 to
16,384 the image's. At 1,280 px every key is read (1,733 a layer at the last
position); from 1,536 px on, the attention read 2,049 keys a layer there, 84%
of the prompt's keys at 1,536 px and 12% at 4,096 px, and the `read` reading
gives the others no mass.

### Calibration

One calibration per file over the calibration scenes of the six sizes pooled
(720 buttons, 360 rectangles; `calibrate.py choose`), frozen in the commit
9d4980670 before any fresh scene was read, as
`tools/pointing-scenes/pointing-heads-qwen4-c6e64547.json` (trellis) and
`pointing-heads-qwen4-a090c014.json` (NVFP4):

| file | pointing head | its folds' picks | held-out (head) | thresholds | set heads | held-out (set) |
|---|---|---|---|---|---|---|
| trellis | L19.h4 | L19.h4 four times, L19.h5 once | 531/720 | 3, 0.7, 0.3 | 60 (L15-L35) | 1,928/2,160 |
| NVFP4 | L15.h3 | L15.h3 four times, L19.h5 once | 531/720 | 3, 0.9, 0.3 | 45 (L15-L35) | 1,917/2,160 |

The held-out counts by size (the head on 120 buttons; the set's point plus
box hits on 120 buttons and 60 rectangles, of 360):

| size | trellis: head | trellis: set | NVFP4: head | NVFP4: set |
|---|---|---|---|---|
| 4,096 px | 95 | 341 | 95 | 346 |
| 3,072 px | 103 | 341 | 92 | 337 |
| 2,560 px | 100 | 332 | 99 | 331 |
| 2,048 px | 80 | 333 | 86 | 323 |
| 1,536 px | 76 | 294 | 79 | 299 |
| 1,280 px | 77 | 287 | 80 | 281 |

The fallback cells, beyond the first and the last of every grid: on the
trellis file 127 at 128x128; 1 and 95 at 96x96; 1 and 79 at 80x80; 1 and 63
at 64x64; 1, 40 and 47 at 48x48; 1, 33 and 39 at 40x40. On the NVFP4 file the
same but for 95 alone at 96x96 and no 40 or 33 at 48x48 and 40x40: on a blank
image the heads look at the first row's corners. Both sets keep no head of
the first three attention layers or of the last, though the folds' first
layer was the lowest offered.

### Fresh scenes

Each fresh set read once with its file's calibration (`calibrate.py read
--box-from point`; the reports `.scratch/1018/read/<file>-<size>.json`).
`point` inside: the set / the chain, with the floor; the box read in the
`point`'s pass at IoU >= 0.5 against the chain's box from its own prompt,
with the floor, and their median IoU; the median distance of the point from
the target's centre per diagonal (set / chain); the share's AUC over the
reading's misses on that set.

| file, size | set | n | point: set / chain (floor) | box: set / chain (floor) | box median IoU | distance: set / chain | share AUC: point, box |
|---|---|---|---|---|---|---|---|
| trellis, 4,096 px | buttons | 240 | 230 / 213 (230) | 213 / 182 (230) | 0.73 / 0.90 | 0.035 / 0.012 | 0.69, 0.54 |
| | rectangles | 240 | 238 / 238 (216) | 230 / 176 (192) | 0.91 / 0.97 | 0.016 / 0.005 | 0.87, 0.53 |
| NVFP4, 4,096 px | buttons | 240 | 235 / 210 (230) | 211 / 183 (230) | 0.74 / 0.89 | 0.037 / 0.011 | 0.79, 0.56 |
| | rectangles | 240 | 240 / 238 (216) | 236 / 175 (192) | 0.93 / 0.97 | 0.013 / 0.004 | (no miss), 0.44 |
| trellis, 3,072 px | buttons | 240 | 231 / 214 (230) | not asked | | 0.043 / 0.011 | 0.73 |
| | rectangles | 240 | 240 / 235 (216) | not asked | | 0.014 / 0.005 | (no miss) |
| trellis, 2,560 px | buttons | 240 | 237 / 209 (230) | not asked | | 0.048 / 0.012 | 0.60 |
| | rectangles | 240 | 240 / 237 (216) | not asked | | 0.015 / 0.005 | (no miss) |
| trellis, 2,048 px | buttons | 240 | **228** / 216 (230) | not asked | | 0.054 / 0.019 | 0.63 |
| | rectangles | 240 | 237 / 237 (216) | not asked | | 0.023 / 0.008 | 0.68 |
| NVFP4, 3,072 px | buttons | 240 | 233 / 216 (230) | not asked | | 0.045 / 0.012 | 0.72 |
| | rectangles | 240 | 238 / 235 (216) | not asked | | 0.013 / 0.004 | 0.86 |
| NVFP4, 2,560 px | buttons | 240 | 234 / 210 (230) | not asked | | 0.055 / 0.010 | 0.54 |
| | rectangles | 240 | 240 / 237 (216) | not asked | | 0.014 / 0.004 | (no miss) |
| NVFP4, 2,048 px | buttons | 240 | 232 / 221 (230) | not asked | | 0.062 / 0.016 | 0.47 |
| | rectangles | 240 | 240 / 235 (216) | not asked | | 0.019 / 0.006 | (no miss) |
| NVFP4, 1,536 px | buttons | 240 | **217** / 209 (230) | not asked | | 0.071 / 0.021 | 0.28 |
| | rectangles | 240 | 240 / 237 (216) | not asked | | 0.019 / 0.009 | (no miss) |

Over both 4,096 px sets the set's point has 12 misses on the trellis file and
5 on the NVFP4 one, and its share separates them at an AUC of 0.64 and 0.76;
the box's 37 and 33 misses at 0.50 and 0.50. The set and the chain miss
different scenes: on the trellis file the set lands inside 26 scenes the chain
misses and the chain 9 the set misses (NVFP4: 29 and 2). The chain's
first-digit probability tells the chain's own misses at 0.83 to 0.99.

The box's misses on buttons are mostly near ones: on the NVFP4 file 17 of the
29 at an IoU of 0.40 to 0.50, the set's point inside on 24 of them; the
extent runs small (its height a median 0.88 of the button's over every button,
and narrower than the button on about half the misses), and five land far off.
The chain's box, where it lands, fits tighter (median IoU 0.89 to 0.97) and
misses outright more often.

### The verdict

By the rule written before the run (`calibrate.py ladder` over the reads,
`.scratch/1018/read/<file>-ladder.json`), with the scenes each set held by:
over its floor, and over the chain.

| file | reading | 4,096 px | 3,072 px | 2,560 px | 2,048 px | 1,536 px | 1,280 px | served from |
|---|---|---|---|---|---|---|---|---|
| trellis | set point | PASS: buttons +0 / +17, rectangles +22 / +0 | PASS: +1 / +17, +24 / +5 | PASS: +7 / +28, +24 / +3 | MISS: buttons -2 / +12, rectangles +21 / +0 | not run | not run | 2,560 px (6,400 cells) |
| trellis | box in the point's pass | MISS: buttons -17 / +31, rectangles +38 / +54 | not run | | | | | none |
| NVFP4 | set point | PASS: +5 / +25, +24 / +2 | PASS: +3 / +17, +22 / +3 | PASS: +4 / +24, +24 / +3 | PASS: +2 / +11, +24 / +5 | MISS: buttons -13 / +8, rectangles +24 / +3 | not run | 2,048 px (4,096 cells) |
| NVFP4 | box in the point's pass | MISS: buttons -19 / +28, rectangles +44 / +61 | not run | | | | | none |

No reading passed by its share alone (the route by name): every set point's
and box's share AUC is under 0.80 where it has 5 misses to read, so each
file's size by name is its size with no `method`. #993's pass of the NVFP4
file at 4,096 px (117 of 120 buttons and 59 of 60 rectangles) stands beside
this one; the trellis file, which missed there by one rectangle in 60, passes
here on sets four times as large, by no scene on the buttons' floor and none
over the chain on the rectangles.

### The uncensored files

Each read with its standard file's calibration on the same fresh scenes, the
`point` alone (the standard files passed no box), at every size from its
standard file's served size up, against the same floors and its own chain.
The uncensored trellis file's content hash is `c05fa615...f834654e`.

| file, size | set | n | point: set / chain (floor) | distance: set / chain | share AUC | held by: floor / chain |
|---|---|---|---|---|---|---|
| uncensored trellis, 4,096 px | buttons | 240 | 235 / 213 (230) | 0.032 / 0.011 | 0.91 | +5 / +22 |
| | rectangles | 240 | 239 / 237 (216) | 0.013 / 0.004 | 0.11 | +23 / +2 |
| uncensored trellis, 3,072 px | buttons | 240 | 232 / 212 (230) | 0.045 / 0.011 | 0.73 | +2 / +20 |
| | rectangles | 240 | 240 / 235 (216) | 0.012 / 0.004 | (no miss) | +24 / +5 |
| uncensored trellis, 2,560 px | buttons | 240 | 239 / 209 (230) | 0.046 / 0.012 | 0.54 | +9 / +30 |
| | rectangles | 240 | 240 / 237 (216) | 0.014 / 0.004 | (no miss) | +24 / +3 |
| uncensored NVFP4, 4,096 px | buttons | 240 | 232 / 213 (230) | 0.035 / 0.013 | 0.52 | +2 / +19 |
| | rectangles | 240 | 239 / 238 (216) | 0.010 / 0.004 | 0.07 | +23 / +1 |
| uncensored NVFP4, 3,072 px | buttons | 240 | 236 / 215 (230) | 0.044 / 0.012 | 0.73 | +6 / +21 |
| | rectangles | 240 | 240 / 236 (216) | 0.011 / 0.004 | (no miss) | +24 / +4 |
| uncensored NVFP4, 2,560 px | buttons | 240 | 234 / 209 (230) | 0.048 / 0.011 | 0.44 | +4 / +25 |
| | rectangles | 240 | 240 / 237 (216) | 0.013 / 0.004 | (no miss) | +24 / +3 |
| uncensored NVFP4, 2,048 px | buttons | 240 | **228** / 220 (230) | 0.059 / 0.017 | 0.55 | -2 / +8 |
| | rectangles | 240 | 240 / 237 (216) | 0.016 / 0.007 | (no miss) | +24 / +3 |

The uncensored NVFP4 file's content hash is `6aa9216c...a200453f`. The
registered rule is read per size: a verdict at each size, and the file's
served size by the same rule as its standard file's, the smallest size from
which it and every larger size pass, never below its standard file's.

| file | 4,096 px | 3,072 px | 2,560 px | 2,048 px | shares its standard file's calibration from |
|---|---|---|---|---|---|
| uncensored trellis | PASS | PASS | PASS | (below the trellis file's size) | 2,560 px (6,400 cells), as the trellis file |
| uncensored NVFP4 | PASS | PASS | PASS | MISS: buttons 2 under the floor | 2,560 px (6,400 cells), one size above the NVFP4 file's |

Both are recorded under their own content hash with their own served size
(`tools/pointing-scenes/pointing-heads-qwen4-c05fa615.json`,
`pointing-heads-qwen4-6aa9216c.json`, written by `calibrate.py record`).

### Held through the route on scenes no study read (GitHub #1011)

Once #1011 served the `point`, its GPU test
(`crates/server/tests/qwen4_decide_heads_gpu.rs`) asked new scenes, seeds
202612231101 to 202612231106, registered with the bars in the test before
its run, through `/v1/decide` on the two served files, with #1020's served
readout: at one size above each standard file's served size, a `point` with
no `method` beside the same `point` by the chain under `"undetermined":
"off"`, the prompt the chain was read on here; at one size below, a `point`
with no `method`. The bars are this study's floors and rule. 2026-12-23, RTX
5090, the card held by the test alone:

| file, size | set | n | point: heads / chain (floor) | held by: floor / chain |
|---|---|---|---|---|
| trellis, 3,072 px | buttons | 240 | 231 / 209 (230) | +1 / +22 |
| | rectangles | 240 | 239 / 233 (216) | +23 / +6 |
| NVFP4, 2,560 px | buttons | 240 | 237 / 219 (230) | +7 / +18 |
| | rectangles | 240 | 240 / 236 (216) | +24 / +4 |

Both pass. Below the served size every answer named the chain (trellis
2,048 px, 56 of 60 buttons inside; NVFP4 1,536 px, 54 of 60), and the heads
asked by name there were refused. The trellis file's buttons cleared their
floor by one scene again, as at 3,072 and 4,096 px above.

## Finding

Observed, against the bars written before the run:

- **The head set's `point` passes on both files from a size on, and misses
  below it.** On the trellis file it passes at 4,096, 3,072 and 2,560 px and
  misses at 2,048 px (228 of 240 buttons against a floor of 230); on the NVFP4
  file it passes at 4,096 down to 2,048 px and misses at 1,536 px (217 of
  240). The served sizes are **2,560 px (6,400 image cells) on the trellis file
  and 2,048 px (4,096 cells) on the NVFP4 file**, up to the largest measured,
  4,096 px (16,384 cells).
- **The uncensored files hold their standard file's calibration** from
  2,560 px: the uncensored trellis file passes at every size of its range
  (4,096 to 2,560 px), the uncensored NVFP4 file at 4,096 to 2,560 px and
  misses at 2,048 px (228 of 240 buttons), so it serves one size above its
  standard file.
- **The floor on the buttons decides, not the chain.** On both standard
  files, at every size read, the set's point lands inside more scenes than the
  chain over the two sets (by 11 to 31) and at least as many on each, the
  misses included (and on the uncensored files, by 11 to 33): at 2,048 px on
  the trellis file 465 against 453, at 1,536 px on the NVFP4 file 457 against
  446. The chain lands 209 to 221 of 240 buttons at every size; the set's
  buttons fall from 230 to 237 at the sizes that pass to 228 and 217 below.
  Rectangles are not the constraint: the set lands 237 to 240 of 240 at every
  size.
- **The 2,051-key boundary is not where the heads start to lose**: both misses
  are past it (at 2,048 and 1,536 px the attention read 48% and 84% of the
  keys), so neither ladder reached the 1,280 px images below it.
- **The box read in the `point`'s pass misses on both files at 4,096 px**, on
  the buttons' floor (213 and 211 of 240 against 230), though it lands inside
  more than the chain's box on every set (by 28 to 61) and clears the
  rectangles' floor (230 and 236 against 192). Its ladder ended there: no
  size serves a head `box` on either file.
- **The share tells no miss from a hit**: the pointing head's region share
  separates the set's misses at an AUC of 0.28 to 0.87 (0.86 and 0.87 on sets
  with 2 misses), and over both sets of a size never at 0.80 with 5 misses to
  read. The chain's first-digit probability tells the chain's own misses at
  0.80 to 0.997.

Inferred, not measured:

- The heads' win over the chain shrinks with the image: over both sets 17 to
  31 scenes at 2,560 px and above, 12 and 16 at 2,048 px and 11 at 1,536 px;
  their buttons fall faster than the chain's. A 1,280 px image, below 2,051
  keys, was not read for either file, the ladders having ended above it.
- The two files part at 2,048 px by two buttons on the trellis file's side:
  the NVFP4 file passes there by two over the floor, the trellis file misses
  by two under it, and the uncensored NVFP4 file by two under it too. On sets
  of 240 that is within what one seed's scenes move,
  so the two served sizes say where each file passed on these scenes rather
  than that the files differ.

## Implications

- **For #1011 (serving)**: on the trellis file a `point` with no `method` on
  an image of at least 6,400 cells, and on the NVFP4 file of at least 4,096
  cells, up to 16,384 cells, is read from the heads in one pass with the
  file's calibration (`tools/pointing-scenes/pointing-heads-qwen4-c6e64547.json`,
  `pointing-heads-qwen4-a090c014.json`); below that size, and above 16,384
  cells, the chain answers. Each uncensored file takes its standard file's
  calibration under its own content hash from 6,400 cells
  (`pointing-heads-qwen4-c05fa615.json`,
  `pointing-heads-qwen4-6aa9216c.json`). A `box` with no `method` is the
  chain's on every file at every size, and `"method": "head"` on a `box` is
  refused: nothing passed. The sizes are configuration fields whose defaults are these.
- **The calibration is a procedure**: `tools/pointing-scenes/README.md`,
  "Calibrating Qwen4-35B-A3B's heads (a new file)", with the size it serves
  from.

What a miss left that is worth another look:

- **The box in the point's pass on buttons**: most of its misses are near
  ones (on the NVFP4 file 17 of 29 at an IoU of 0.40 to 0.50, the point inside
  on 24), and its extent runs small (a median 0.88 of the button's height).
  The anchored reading's extent constants are spec 15's, fitted on the 27B; a
  fit of them on this model's calibration scenes, registered and judged on
  fresh seeds, may lift the buttons past their floor. It already lands inside
  more boxes than the chain's box on every set.
- **The point just under the served sizes**: at 2,048 px on the trellis file
  and 1,536 px on the NVFP4 file the heads still land inside more scenes than
  the chain that answers there today, and miss only the 27B's floor on the
  buttons (by 2 and 13). The floor is this spec's bar and stays; whether a
  size should be served on beating the chain alone is the owner's to decide.
- **The chain's own signal**: its first-digit probability tells its misses at
  0.80 to 0.997, where the heads' share never does; a reading that keeps the
  chain where it is sure and the heads elsewhere was not measured.

## Limits and unknowns

- Synthetic square scenes from the 27B's makers only, as the 27B's admission
  was; no real screenshot is floored, and a non-square image is served by its
  cells, a mapping this study did not measure.
- One card, hq-e8-2b KV, a 2,048-token chunk, the test tap's `read` scores
  (#1020's served readout equals them bit for bit, its notes say); no
  reasoning (#993: the heads miss after one).
- One seed per set: the sets are 240 scenes, so a pass or a miss by one or two
  scenes on a set (trellis 4,096 and 3,072 px, both files at 2,048 px) is
  within what another seed could move.
- Sizes between the six read are not measured: an image between two sizes
  takes the rule of the smaller one's cells.

## Follow-ups

- #1011 serves the `point` at these sizes, on the four files, and the chain's `box`.
- The head box's extent refit on this model's calibration scenes, registered
  first and judged on fresh seeds.
