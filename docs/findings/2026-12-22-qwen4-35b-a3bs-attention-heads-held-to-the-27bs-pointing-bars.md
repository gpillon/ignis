# Qwen4-35B-A3B's attention heads point on 4,096 px images and not on 1,024 px ones or after a reasoning: held to the 27B's bars, the head set's point passes on the NVFP4 file at 4,096 px alone

- Kind: experiment
- Status: current
- Observed: 2026-12-22
- Last verified: 2026-12-22
- Scope: serving / `/v1/decide` `point` and `box` on Qwen4-35B-A3B read from its attention heads (the test tap, #1010), its trellis and NVFP4 files on the RTX 5090, hq-e8-2b KV; tools / `tools/pointing-scenes`
- Topic: decide-pointing
- Related: [GitHub #993](https://github.com/gpillon/ignis/issues/993), [GitHub #997](https://github.com/gpillon/ignis/issues/997),
  [GitHub #1010](https://github.com/gpillon/ignis/issues/1010), [GitHub #1011](https://github.com/gpillon/ignis/issues/1011),
  [the head points through `/v1/decide`](2026-09-22-the-head-points-through-decide.md),
  [the head set holds through `/v1/decide`](2026-09-23-the-head-set-holds-through-decide.md),
  [the sub-cell reading holds through `/v1/decide`](2026-09-23-the-sub-cell-reading-holds-through-decide.md),
  [Qwen4-35B-A3B answers `/v1/decide`](2026-12-19-qwen4-35b-a3b-answers-v1-decide.md),
  [ADR 0038](../adr/0038-the-compute-seam-carries-an-attention-readout.md)
- Superseded by: none
- Summary: RTX 5090, fresh scenes, the 27B's floors: Qwen4-35B-A3B's head set beats the chain at 4,096 px (117-119 vs 107-108 of 120 buttons), a pass on the NVFP4 file only; at 1,024 px, for a box and after a reasoning it misses.

## Question

On the 27B a `point` or a `box` over an image is read in one pass from
calibrated attention heads (spec 13's pointing head, spec 14 and 15's head
set, ADR 0038), with the region the point came from, its share of the
attention and the object's extent. On Qwen4-35B-A3B the digit chain answers,
and a head method is refused (`pointing_head_unavailable`). Do this model's
heads point, to the bars the 27B's were admitted on, and where do they beat
its own digit chain or tell a miss from a hit? That decides whether #1011
serves them.

Past 2,051 visible keys this model's attention reads only the blocks its
indexer lists (2,048 keys a layer), so the study reads two things at the last
position: the scores over the keys the attention read (`read`, `-inf` on the
others) and over every key (`every`). A 1,024 px scene's prompt is about 1.2K
tokens, below that length, where the two are the same bits; a 4,096 px one is
about 16.5K, above it.

### Pre-registration

Written and committed before the first run that produces a figure. The bars
do not move after this commit. The rule is also code: `FLOORS`, `TELLS_AUC`,
`TELLS_MIN_MISSES` and `verdict` in `tools/pointing-scenes/calibrate.py`.

#### Scenes

Every set is new, from the makers the 27B's heads were calibrated on
(`tools/pointing-scenes/scenes.py --varied`, `rectangles.py`), with seeds no
earlier study used. Calibration sets choose; fresh sets are read once, with
what the calibration chose.

| set | command | role |
|---|---|---|
| QC1 | `scenes.py --varied --seed 2026122201 --n 240` | calibration: buttons, 1,024 px |
| QC2 | `rectangles.py --seed 2026122202 --n 120` | calibration: rectangles among distractors, 1,024 px |
| QC3 | `rectangles.py --blank --seed 2026122203` | calibration: blank priors, 1,024 px (32x32 cells) |
| QC4 | `scenes.py --varied --side 4096 --seed 2026122204 --n 60` | calibration: buttons, 4,096 px |
| QC5 | `rectangles.py --side 4096 --seed 2026122205 --n 30` | calibration: rectangles, 4,096 px |
| QC6 | `rectangles.py --blank --side 4096 --seed 2026122206` | calibration: blank priors, 4,096 px (128x128 cells) |
| QF1 | `scenes.py --varied --seed 2026122211 --n 240` | fresh: buttons, 1,024 px |
| QF2 | `rectangles.py --seed 2026122212 --n 120` | fresh: rectangles, 1,024 px |
| QF3 | `scenes.py --varied --side 4096 --seed 2026122213 --n 120` | fresh: buttons, 4,096 px |
| QF4 | `rectangles.py --side 4096 --seed 2026122214 --n 60` | fresh: rectangles, 4,096 px |

The 27B's acceptance sets were 240, 240, 120 and 60 scenes; QF3 is half of its
4,096 px button set, for the card's time. With a reasoning, the fresh sets'
first 120, 60, 60 and 30 scenes are asked again.

#### What is read

The dump harness `crates/server/tests/qwen4_attention_head_point_gpu.rs`
(`--features cuda,attn-tap`), on each file (`qwen4_35b_a3b.ignis`, trellis;
`qwen4_35b_a3b_nvfp4.ignis`, NVFP4): the prompt `/v1/decide` writes (the
model's own encoder, thinking off, `point_system(3)` and the forced
`{"x":`, or for a fresh scene's `box` question `box_system(3)` and `{"x0":`),
hq-e8-2b KV, a 2,048-token chunk, the served load's context and staging ring;
every head of the 10 attention layers (16 each) scored at the last position
over the image, in both readings; then the greedy three-digit chain from the
same prefill (`x`, `y`; or `x0`, `y0`, `x1`, `y1`). The calibration sets are
asked the `point` question only, as the 27B's were.

**With a reasoning**: thinking on at effort `low`, the model's reasoning drawn
greedily from that prompt and closed by its own `</think>`, or at 512 tokens by
the close the server forces at a thinking budget; the tapped prompt is the
same prompt, the reasoning, its close and the forced opening, prefilled whole.
It is read with the calibration chosen without a reasoning (whether the
served heads hold after one), against the chain after the same reasoning.

#### Calibration

Per file; at 1,024 px once (the readings are the same bits), at 4,096 px for
each reading on its own. `tools/pointing-scenes/calibrate.py`:

- **Fallback cells**: on the blank priors, the cells at least 5% of all heads'
  peaks land on, with the first and the last cell (spec 14's rule).
- **The pointing head**: the head whose point by TAG's region rule (spec 13's,
  `read_head_map`) lands inside the most calibration buttons; five folds over
  the buttons give its held-out count.
- **The head set**: spec 14's selection (the heads at or past a first layer
  whose median softmax mass on the asked rectangle is at least a selectivity
  of its mass on the asked one and the distractors together, and those two
  together at least a mass), its three thresholds chosen among first layer
  (each of the 10 attention layers), selectivity (0.5 to 0.9) and mass (0.05
  to 0.3) as the ones with the most point hits plus box hits (IoU >= 0.5) on
  the calibration buttons and rectangles, read with spec 15's anchored reading
  and its constants unchanged; five folds give the held-out count, each fold
  choosing its own pointing head and thresholds on its training scenes alone.

#### The bars

The 27B's admission floors, as rates of a set: spec 15's for the head set's
point and box (the 27B's served reading), spec 13's for the pointing head
alone. A count is the rate times the set's size, rounded up.

| fresh set | n | set point | set box (IoU >= 0.5) | head alone point | reasoned n | set point | set box | head alone |
|---|---|---|---|---|---|---|---|---|
| QF1 buttons 1,024 px | 240 | 225 | 180 | 221 | 120 | 113 | 90 | 111 |
| QF2 rectangles 1,024 px | 120 | 108 | 108 | — | 60 | 54 | 54 | — |
| QF3 buttons 4,096 px | 120 | 115 | 115 | 115 | 60 | 58 | 58 | 58 |
| QF4 rectangles 4,096 px | 60 | 54 | 48 | — | 30 | 27 | 24 | — |

#### The rule

For each file, each size, each reading at that size, without and with a
reasoning:

- **The set's point passes** when, on both fresh sets of the size, it lands
  inside on at least its floor, and either
  - it **beats the chain**: at least the chain's count on each of the two
    sets and more over both together (the 27B's rule for a default) — it may
    then answer a `point` with no `method`; or
  - it **tells a miss from a hit**: the pointing head's region share
    separates the set point's hits from its misses at an AUC of at least 0.80
    (the 27B's, at 1,024 px) over both sets together, with at least 5 misses
    to read — served on `"method": "head"` alone, the default staying the
    chain.
  Otherwise it misses.
- **The set's box passes** by the same rule: its extent, read from the `box`
  question's prefill, a hit at IoU >= 0.5, against the chain's box from the
  same prefill, the share's AUC over its hits and misses.
- **The pointing head alone** (spec 13's shape, a load with no set) passes on
  the buttons of the size by spec 13's floor and more hits than the chain, or
  by the share's AUC of at least 0.80 with at least 5 misses. The `point`
  passes where the set or the head alone passes.
- A result that holds in one reading and not the other, at one size and not
  the other, or without a reasoning and not with one, is reported as that.

Reported beside the verdict and not floored: the held-out counts of the
calibration, the distance from the target's centre per diagonal, the chain's
first-digit probability as its own signal of a miss (AUC), the reasoning's
length and how often the budget closed it, the head the fresh set itself
would pick (an upper bound), the 27B's selection rule at this model's depth
(layers 19 and deeper, 0.8, 0.3), and the 1,024 px choice read at 4,096 px.

## Evidence

The runs, 2026-12-22, on the RTX 5090 shared with other agents' work (no
time below is a figure of this study), from the branch `997-993` at the
pre-registration's commit (622320990), with the harness and `calibrate.py` as
committed there. Each dump was reduced to features as it finished and its scores
deleted; the features, the calibrations, the reads and the run logs are in
the worktree's `.scratch/993/` (`features/`, `cal/`, `read/`, `hold-*.log`).

### Below and above 2,051 keys

- **1,024 px**: a `point` prompt is 1,157 tokens, a `box` one about 1,200, a
  reasoned one 1.2K to 1.7K. Every key is read, and the `every` dump equalled
  the `read` dump bit for bit on every 1,024 px set, both files, with and
  without a reasoning: one capture.
- **4,096 px**: 16,517 tokens (`point`) and 16,556 (`box`), 16,384 of them the
  image's. At the last position the attention read 2,048 to 2,051 keys a layer,
  so `read` scores about one image key in eight and leaves the rest `-inf`.

### Calibration

The pointing head by the region rule on the calibration buttons (the folds'
held-out hits), and the set's thresholds (first layer, selectivity, mass) with
the folds' held-out point plus box hits over the calibration buttons and
rectangles. The fallback cells: the first and the last, and at 32x32 the cells
1, 27 and 31 (both files); at 128x128 the cell 127 (both files, both readings).

| file, size, reading | pointing head | held-out (head) | thresholds | set heads | held-out (set) |
|---|---|---|---|---|---|
| trellis, 1,024 px | L15.h13 | 155/240 | 3, 0.5, 0.3 | 69 | 574/720 |
| trellis, 4,096 px, `read` | L35.h3 | 52/60 | 3, 0.5, 0.3 | 59 | 173/180 |
| trellis, 4,096 px, `every` | L35.h3 | 50/60 | 3, 0.5, 0.3 | 50 | 171/180 |
| NVFP4, 1,024 px | L15.h2 | 159/240 | 3, 0.7, 0.3 | 61 | 545/720 |
| NVFP4, 4,096 px, `read` | L19.h5 | 47/60 | 3, 0.9, 0.3 | 48 | 170/180 |
| NVFP4, 4,096 px, `every` | L19.h5 | 47/60 | 3, 0.7, 0.3 | 47 | 167/180 |

No single head comes near the 27B's L39.h10 (227 of 240 buttons at 1,024 px):
the best on the 1,024 px calibration buttons lands 167 (trellis) and 165
(NVFP4). Every calibration kept heads from the first attention layer on (layer
3); the trellis file's took the lowest selectivity offered (0.5), the NVFP4
file's 0.7 to 0.9.

### Fresh scenes, without a reasoning

`point` inside: the set / the pointing head alone / the chain, with the floor
on the set; `box` at IoU >= 0.5 from the `box` question's prefill: the set /
the chain, with the floor; the median distance from the target's centre per
diagonal: the set / the chain.

| file, size, reading | set | n | point: set / head / chain (floor) | box: set / chain (floor) | distance: set / chain |
|---|---|---|---|---|---|
| trellis, 1,024 px | buttons | 240 | 208 / 151 / 215 (225) | 24 / 192 (180) | 0.084 / 0.013 |
| | rectangles | 120 | 118 / 29 / 119 (108) | 10 / 92 (108) | 0.030 / 0.006 |
| trellis, 4,096 px, `read` | buttons | 120 | 119 / 104 / 108 (115) | 11 / 101 (115) | 0.032 / 0.010 |
| | rectangles | 60 | 58 / 12 / 59 (54) | 13 / 44 (48) | 0.014 / 0.005 |
| trellis, 4,096 px, `every` | buttons | 120 | 119 / 104 / 108 (115) | 11 / 101 (115) | 0.032 / 0.010 |
| | rectangles | 60 | 58 / 12 / 59 (54) | 13 / 44 (48) | 0.010 / 0.005 |
| NVFP4, 1,024 px | buttons | 240 | 202 / 163 / 216 (225) | 35 / 193 (180) | 0.094 / 0.013 |
| | rectangles | 120 | 120 / 12 / 119 (108) | 8 / 92 (108) | 0.032 / 0.006 |
| NVFP4, 4,096 px, `read` | buttons | 120 | 117 / 92 / 107 (115) | 25 / 104 (115) | 0.038 / 0.011 |
| | rectangles | 60 | 59 / 29 / 59 (54) | 16 / 44 (48) | 0.011 / 0.004 |
| NVFP4, 4,096 px, `every` | buttons | 120 | 118 / 92 / 107 (115) | 30 / 104 (115) | 0.039 / 0.011 |
| | rectangles | 60 | 60 / 29 / 59 (54) | 20 / 44 (48) | 0.011 / 0.004 |

The pointing head alone against spec 13's floor on the buttons: 151 and 163
of 240 (floor 221) at 1,024 px, 104 and 92 of 120 (floor 115) at 4,096 px.

**The share does not tell a miss from a hit.** The pointing head's region
share separates the set point's hits from its misses at an AUC of 0.34 to
0.65 wherever there are misses to read, and the head alone's own at 0.40 to
0.81 (0.81 on the NVFP4 file's 4,096 px buttons, where the head alone lands
92 of 120). The chain's own first-digit probability separates the chain's
misses at 0.77 to 0.96 (0.58 on the NVFP4 file's 4,096 px rectangles, one
miss).

**Where the set and the chain miss.** At 1,024 px they miss different
buttons: on the trellis file 191 both inside, 17 the set alone, 24 the chain
alone, 8 neither (NVFP4: 186, 16, 30, 8). The set loses most on targets named
by colour (trellis 83 of 108 against the chain's 93; by label 125 of 132
against 122). At 4,096 px the set covers the chain's misses: 12 buttons inside
for the set alone and 1 or 2 for the chain alone on each file and reading. The
chain's median error is about one unit of 999 on each axis at both sizes, with
no drift.

### The verdict, without a reasoning

| file, size, reading | set point | set box | head alone (buttons) |
|---|---|---|---|
| trellis, 1,024 px | MISS (floor on buttons) | MISS | MISS |
| trellis, 4,096 px, `read` | MISS: floors met, 58 rectangles against the chain's 59 | MISS | MISS |
| trellis, 4,096 px, `every` | MISS: the same | MISS | MISS |
| NVFP4, 1,024 px | MISS (floor on buttons) | MISS | MISS |
| NVFP4, 4,096 px, `read` | **PASS: beats the chain** (117 and 59 against 107 and 59) | MISS | MISS |
| NVFP4, 4,096 px, `every` | **PASS: beats the chain** (118 and 60 against 107 and 59) | MISS | MISS |

On the trellis file at 4,096 px the set lands inside 177 of 180 against the
chain's 167 over both sets, but one rectangle fewer than the chain, and its 3
misses are too few for its share to be read: by the rule, a miss.

### The box question's prefill reads the corner

On the trellis file, on the `box` question's prefill (forced `{"x0":`), the
set's point sits a median 0.17 to 0.28 of the diagonal from the target's
top-left corner and 0.36 to 0.40 from its centre, where on the `point`
question's it sits about 0.5 from the corner and 0.03 to 0.08 from the centre;
its extent covers 0.23 to 0.63 of the target's area. The heads read at
`{"x0":` look where `x0` is to be written.

### Not pre-registered: the head box read in the point's pass

The 27B serves a head `box` read in the `point`'s pass (`decide.rs`
`prompt_kind`: under `point_system` and `{"x":`); the pre-registration read
this model's from the `box` question's own prefill instead. Read as the 27B
serves it, from the `point` dumps (the set's extent; the chain's box still
from the `box` prompt), against the same floors:

| file, size, reading | buttons: extent / chain box (floor) | rectangles: extent / chain box (floor) |
|---|---|---|
| trellis, 1,024 px | 113 / 192 of 240 (180) | 115 / 92 of 120 (108) |
| trellis, 4,096 px, `read` | 116 / 101 of 120 (115) | 57 / 44 of 60 (48) |
| trellis, 4,096 px, `every` | 116 / 101 of 120 (115) | 58 / 44 of 60 (48) |
| NVFP4, 1,024 px | 104 / 193 of 240 (180) | 117 / 92 of 120 (108) |
| NVFP4, 4,096 px, `read` | 114 / 104 of 120 (115) | 58 / 44 of 60 (48) |
| NVFP4, 4,096 px, `every` | 114 / 104 of 120 (115) | 58 / 44 of 60 (48) |

These are read after the first figures and are not a verdict; the share
separates none of their misses (AUC 0.27 to 0.55).

### With a reasoning

The first 120, 60, 60 and 30 scenes of the fresh sets, each question reasoned
at effort `low` before its prefill was tapped, read with the calibration chosen
without a reasoning (same file, size and reading), against the chain after the
same reasoning. The reasoning's median length and how many the 512-token
budget closed; and, for comparison, the same scenes without a reasoning
(set / chain).

| file, size, reading | set | n | point: set / head / chain (floor) | box: set / chain (floor) | reasoning: median tokens, closed at the budget | without a reasoning: set / chain |
|---|---|---|---|---|---|---|
| trellis, 1,024 px | buttons | 120 | 63 / 27 / 103 (113) | 27 / 94 (90) | 248, 6 | 105 / 107 |
| | rectangles | 60 | 26 / 5 / 59 (54) | 11 / 44 (54) | 116, 0 | 58 / 59 |
| trellis, 4,096 px, `read` | buttons | 60 | 59 / 55 / 52 (58) | 8 / 50 (58) | 512, 37 | 60 / 53 |
| | rectangles | 30 | 16 / 6 / 29 (27) | 16 / 20 (24) | 220, 0 | 29 / 29 |
| trellis, 4,096 px, `every` | buttons | 60 | 59 / 55 / 52 (58) | 7 / 50 (58) | 512, 37 | 60 / 53 |
| | rectangles | 30 | 15 / 6 / 29 (27) | 15 / 20 (24) | 220, 0 | 29 / 29 |
| NVFP4, 1,024 px | buttons | 120 | 32 / 3 / 104 (113) | 26 / 90 (90) | 142, 1 | 102 / 108 |
| | rectangles | 60 | 24 / 0 / 59 (54) | 10 / 44 (54) | 70, 0 | 60 / 59 |
| NVFP4, 4,096 px, `read` | buttons | 60 | 53 / 50 / 52 (58) | 13 / 45 (58) | 270, 7 | 60 / 53 |
| | rectangles | 30 | 14 / 2 / 29 (27) | 13 / 19 (24) | 145, 3 | 29 / 29 |
| NVFP4, 4,096 px, `every` | buttons | 60 | 54 / 50 / 52 (58) | 10 / 45 (58) | 270, 7 | 60 / 53 |
| | rectangles | 30 | 15 / 3 / 29 (27) | 13 / 19 (24) | 145, 3 | 30 / 29 |

**The heads do not hold after a reasoning**, on either file, at either size,
in either reading: every set point misses its floor on the rectangles (26 and
24 of 60 at 1,024 px, where they landed 58 and 60 without one; 14 to 16 of 30
at 4,096 px, where they landed 29 and 30), and at 1,024 px on the buttons too
(63 and 32 of 120 where they landed 105 and 102 without one). The one place
they still point is the 4,096 px buttons: 59 of 60 on the trellis file and 53
to 54 on the NVFP4 one, against the chain's 52. The chain keeps its rectangles
(59 of 60, 29 of 30) and loses a few buttons to the reasoning (103 and 104 of
120 at 1,024 px against 107 and 108 without). The reasoning writes the
answer's coordinates out (`{"x":…,"y":…}`) on most scenes, and that does not
account for the heads' misses: on the trellis file's 1,024 px buttons the set
lands inside 56 of the 107 scenes whose reasoning wrote them and 7 of the 13
whose reasoning did not. On the trellis file most 4,096 px reasonings over
buttons ran to the 512-token budget (37 of 60), on the NVFP4 file few (7 of
60); the NVFP4 file reasons shorter everywhere.

By the rule, every combination with a reasoning misses: the set's point, its
box and the pointing head alone, on both files, at both sizes, in both
readings.

### For reference, not floored

- **The 27B's selection rule at this model's depth** (attention layers 19 and
  deeper, selectivity 0.8, mass 0.3), anchored on the same head: trellis
  1,024 px 206/240 and 117/120; 4,096 px `read` 119/120 and 58/60 — within
  two scenes of the chosen set's.
- **The 1,024 px choice read at 4,096 px** (trellis, `read`): the set 118/120
  and 58/60, within one scene of the 4,096 px choice; its pointing head alone,
  L15.h13, 40/120.
- **The best single head on each fresh set itself** (chosen on the scenes it
  is scored on, an upper bound): trellis 1,024 px buttons L19.h5 158/240,
  rectangles L27.h0 94/120; 4,096 px buttons L35.h3 104/120, rectangles
  L27.h0 52/60.

## Finding

Observed, against the bars written before the run:

- **Below 2,051 keys (1,024 px) the heads miss, on both files.** The set's
  point lands inside 208 and 202 of 240 buttons against a floor of 225, where
  this model's chain lands 215 and 216; the pointing head alone 151 and 163
  against 221. On rectangles the set lands 118 and 120 of 120, the chain 119.
- **Above 2,051 keys (4,096 px) the set's point clears the floors on both
  files and in both readings**, 117 to 119 of 120 buttons and 58 to 60 of 60
  rectangles, and lands inside 10 to 12 more buttons than the chain (107,
  108). By the rule it **passes on the NVFP4 file**, in both readings (it is
  at least the chain's on the rectangles too: 59 and 60 against 59), and
  **misses on the trellis file by one rectangle** (58 against the chain's 59;
  177 against 167 over both sets).
- **`read` and `every` give the same verdict everywhere**: their counts
  differ by at most one scene in a set, and their calibrations pick the same
  pointing head. Scored over only the 2,048 keys the attention read, the heads
  point as well as over every key.
- **The box misses everywhere** as it was pre-registered, read from the `box`
  question's own prefill (24 to 35 of 240 buttons at 1,024 px, 11 to 30 of 120
  at 4,096 px): there the heads look at the target's top-left corner.
- **The share tells no miss from a hit**: no AUC reaches 0.80 for the set's
  point, so no pass comes by that route. The chain's first-digit probability
  tells the chain's own misses better (0.77 to 0.96).
- **After a reasoning the heads miss on every file, size and reading**: the
  rectangles fall to 24 to 26 of 60 at 1,024 px and 14 to 16 of 30 at
  4,096 px, and at 1,024 px the buttons to 63 and 32 of 120. Only the 4,096 px
  buttons keep them near their unreasoned count. The chain keeps its
  rectangles.

Inferred, not measured:

- This model's chain is the harder bar at 1,024 px: it lands 215 and 216 of
  240 buttons, where the 27B's chain landed 211 to 220 on its fresh sets and
  its heads beat it there. At 4,096 px the chain misses about one button in ten
  (12 and 13 of 120; the 27B's 46 of 240), and there the heads win.
- The 27B's set reading (spec 15's constants, unchanged) carries to this model
  at 4,096 px; its pointing head does not have a counterpart as good as
  L39.h10, and the set does the pointing.


## Implications

- **For #1011 (serving)**, by the rule: one combination passes, the head
  set's `point` on the NVFP4 file at 4,096 px, without a reasoning, in either
  reading. Serving it means what the 27B's serving does not do: a method chosen
  by the image's size (the heads on a 16,384-token image, the chain on a
  1,024-token one) and by file (the trellis file misses by one rectangle). That
  is a product choice for the owner, worth 10 buttons in 120 at 4,096 px on one
  of two files; nothing passes for the `box`, at 1,024 px, or after a reasoning.
- **A head method asked with a reasoning** stays refused
  (`reasoning_not_served`, as #1002 already answers), and a reasoned `point`
  or `box` takes the chain.
- **The calibration is a procedure**: `tools/pointing-scenes/README.md`,
  "Calibrating Qwen4-35B-A3B's heads", the commands in order, ran on both files
  here.

What a miss left that is worth another look:

- **The head box read in the `point`'s pass**, as the 27B serves it: at
  4,096 px 116 and 114 of 120 buttons and 57 and 58 of 60 rectangles against
  the chain's box's 101 to 104 and 44 (the trellis file above every floor,
  the NVFP4 file one button short of 115). Not pre-registered here; a run on
  fresh seeds with that reading written down first would settle it.
- **The trellis file's 4,096 px point**, one rectangle from a pass: a larger
  rectangle set (60 is the 27B's size) would tell a scene of noise from a
  difference.
- **At 1,024 px the set and the chain miss different buttons** (17 and 16 for
  the set alone, 24 and 30 for the chain alone): a reading that keeps the
  chain where its own first-digit probability is high (it tells its misses at
  0.88 to 0.89 there) and the set elsewhere was not measured.
- **The trellis file's folds took the lowest selectivity offered** (0.5), at
  the edge of the grid; a lower one was not tried.


## Limits and unknowns

- Synthetic scenes from the 27B's generators only, as the 27B's admission
  was; no real screenshot is floored.
- The 4,096 px fresh buttons are 120, half the 27B's set, and the 4,096 px
  calibration 60 buttons and 30 rectangles: a fold there holds 12 buttons.
- One card, hq-e8-2b KV, a 2,048-token chunk, the test tap's scores (#1010
  holds them to a host reference); the served readout for this model does not
  exist yet. The served `read_head_map` refuses a non-finite score: a served
  `read` reading past 2,051 keys would need the study's rule, a key not read
  carrying no mass.
- The heads after a reasoning are read on a prompt prefilled whole; the served
  reasoned decision (#1002) will claim the reasoning's own prefix and prefill
  the close and the opening after it. The same keys reach the query row; the
  numbers may differ by the prefill's rounding. One effort (`low`), a greedy
  reasoning and a 512-token budget, which the trellis file's 4,096 px button
  reasonings reached on 37 of 60.
- Where the set passes or nearly does (4,096 px) it has 2 to 4 misses over
  both sets: too few to read its share's AUC, which the rule therefore never
  reads there.

## Follow-ups

- #1011 serves what passes, if the owner takes the size rule it needs; the
  study serves nothing.
- The head box read in the `point`'s pass at 4,096 px, pre-registered on fresh
  seeds.
