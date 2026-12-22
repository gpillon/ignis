# Qwen4-35B-A3B's attention heads held to the 27B's pointing bars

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
- Summary: Pre-registered before any run: Qwen4-35B-A3B's heads are held to the 27B's spec 13 and 15 floors and to this model's own digit chain, on fresh scenes at 1,024 and 4,096 px, both files, both readings, with and without a reasoning.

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

## Pre-registration

Written and committed before the first run that produces a figure. The bars
do not move after this commit. The rule is also code: `FLOORS`, `TELLS_AUC`,
`TELLS_MIN_MISSES` and `verdict` in `tools/pointing-scenes/calibrate.py`.

### Scenes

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

### What is read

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

### Calibration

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

### The bars

The 27B's admission floors, as rates of a set: spec 15's for the head set's
point and box (the 27B's served reading), spec 13's for the pointing head
alone. A count is the rate times the set's size, rounded up.

| fresh set | n | set point | set box (IoU >= 0.5) | head alone point | reasoned n | set point | set box | head alone |
|---|---|---|---|---|---|---|---|---|
| QF1 buttons 1,024 px | 240 | 225 | 180 | 221 | 120 | 113 | 90 | 111 |
| QF2 rectangles 1,024 px | 120 | 108 | 108 | — | 60 | 54 | 54 | — |
| QF3 buttons 4,096 px | 120 | 115 | 115 | 115 | 60 | 58 | 58 | 58 |
| QF4 rectangles 4,096 px | 60 | 54 | 48 | — | 30 | 27 | 24 | — |

### The rule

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

Pending: the runs follow this commit.

## Finding

Pending.

## Implications

Pending.

## Limits and unknowns

- Synthetic scenes from the 27B's generators only, as the 27B's admission
  was; no real screenshot is floored.
- The heads after a reasoning are read on a prompt prefilled whole; the served
  reasoned decision (#1002) will claim the reasoning's own prefix and prefill
  the close and the opening after it. The same keys reach the query row; the
  numbers may differ by the prefill's rounding.

## Follow-ups

- #1011 serves what passes; nothing is served from this study alone.
