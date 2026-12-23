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
- Summary: Pre-registered before any run: Qwen4-35B-A3B's head set's point and its box read in the point's pass, held to the 27B's floors and to the digit chain on 240 + 240 fresh scenes at each size from 1,280 to 4,096 px, on both files.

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

The runs follow the commit of the pre-registration.

## Finding

Pending the runs.

## Implications

Pending the runs.

## Limits and unknowns

Pending the runs.

## Follow-ups

Pending the runs.
