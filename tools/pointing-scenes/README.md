# Pointing scenes, the pointing head and the head set

The tools behind `/v1/decide`'s one-pass `point` (spec
13, GitHub #260, ADR 0038) and
its anchored head set (spec 14, GitHub #263),
kept as they were run so that recalibrating for a new artifact is a repeat
and not a new study.

| File | What it is |
|---|---|
| `scenes.py` | The synthetic scene generator every pointing number was measured on: an app window, a target button and distractors, with the target's box in `manifest.json`. `--varied` varies the target's colour and names it by label half the time. Deterministic per `--seed` (it reproduces set C's PNGs byte for byte). Needs Pillow. |
| `engine_score.py` | Scores a dump of `crates/server/tests/attention_head_point_gpu.rs` (or, GitHub #1010, of Qwen4-35B-A3B's `qwen4_attention_head_point_gpu.rs`, its geometry read from the dump's `.json`): every GQA head's map through TAG's region rule, and which head cross-validation picks. |
| `test_engine_score.py` | `engine_score.py` on a synthetic dump of Qwen4-35B-A3B's geometry with a planted head (`python tools/pointing-scenes/test_engine_score.py`). |
| `c5_score.py` | The region rule, the argmax reading and the cross-validation `engine_score.py` imports (first written for the PyTorch vehicle's maps). Needs NumPy. |
| `rectangles.py` | Large coloured rectangles among one to three distractors of other colours, asked for by colour -- the regime where an object's corner and its centre are different image tokens (spec 14). `--blank` writes five blank priors instead (grey, black, white, noise, gradient) for the fallback cells. Deterministic per `--seed`; sizes scale with `--side`. |
| `ensemble_score.py` | Spec 14's head set: `select` chooses it (and the fallback cells) from harness dumps; `score` reads every scene with the anchored ensemble beside the anchor alone and the chain; `golden` writes the golden cases `crates/core/tests/fixtures/anchored_reading.json` holds the host rule to. Its `read_anchored` is the reading rule the server ships (`ignis_core::pointing::read_anchored`) — spec 14's, reading inside the image cell and with spec 15's allowance. Needs NumPy. |
| `calibrate.py` | The calibration of a file's pointing head and head set, for Qwen4-35B-A3B's harness dumps (GitHub #993, #1018): each dump part reduced to compact features, then the fallback cells of each grid, one head and one set's thresholds chosen by cross-validation on the calibration scenes of every size pooled, fresh scenes read against the bars written before the run (the head box in the `point`'s own pass among them), and a file's head size by its ladder. See "Calibrating Qwen4-35B-A3B's heads" below. Needs NumPy. |
| `test_calibrate.py` | `calibrate.py` on synthetic dumps of Qwen4-35B-A3B's geometry with a planted head and set, on one grid and on two pooled, and the rules of GitHub #1018 (`python tools/pointing-scenes/test_calibrate.py`). |
| `pointing-heads-4bdc7b13.json` | The head set chosen for the served NVFP4 27B (content hash `4bdc7b13...6542513`): anchor L39.h10, 96 heads over L31-L63, the fallback cells measured on the 32x32 and 128x128 grids. `ensemble_score.py select` reproduces it from the dumps named inside; it is compiled into `crates/core/src/pointing.rs` (`SERVED_NVFP4_27B_SET`). |
| `pointing-heads-qwen4-c6e64547.json` | The calibration chosen for Qwen4-35B-A3B's trellis file (content hash `c6e64547...683d40508`) by GitHub #1018: pointing head L19.h4, 60 heads, the fallback cells of the six grids from 40x40 to 128x128, the `point` served from 6,400 image cells, no `box`, the held-out counts by grid. `calibrate.py choose` chooses it from the study's features and `calibrate.py record` writes it. |
| `pointing-heads-qwen4-a090c014.json` | The same for its NVFP4 file (content hash `a090c014...b8b957e5`): pointing head L15.h3, 45 heads, the `point` from 4,096 cells. |
| `pointing-heads-qwen4-c05fa615.json` | The trellis file's calibration recorded for its uncensored counterpart (content hash `c05fa615...f834654e`), which passed with it from 6,400 cells. |
| `bench_readout.cu` | Microbenchmark of the attention readout for spec 14: the engine's single-head kernel, the same kernel launched once per head, and a fused per-layer kernel with the per-head argmax on the device (the prototype spec 14's kernel decision comes from). Standalone `nvcc -O3 -arch=sm_120a`. |

## The sets, and what each was for

| Set | Command | Role |
|---|---|---|
| A | `scenes.py --seed 20260921` | development (blue target) |
| B | `scenes.py --varied --seed 20260922` | development (colour and label) |
| C | `scenes.py --varied --seed 20260923` | the head's engine check at 1024 px |
| C4096 | `scenes.py --varied --side 4096 --seed 20260924` | the same at 4096 px |
| D | `scenes.py --varied --seed 20260925` | spec 13's acceptance, 1024 px — used once |
| D4096 | `scenes.py --varied --side 4096 --seed 20260926` | spec 13's acceptance, 4096 px — used once |

Spent by the vision study behind spec 14
(`docs/findings/2026-09-22-the-heads-outline-the-object.md`,
`docs/findings/2026-09-23-an-anchored-head-set-points-and-boxes.md`):

| Set | Command | Role |
|---|---|---|
| T1 | `scenes.py --varied --seed 20260930` | the unanchored ensemble's test (failed on buttons), then development |
| T2 | `rectangles.py --seed 20260931` | the unanchored ensemble's test, then development |
| T1' | `scenes.py --varied --seed 20260932` | the anchored ensemble's pre-registered test — used once |
| T2' | `rectangles.py --seed 20260933` | the same — used once |
| T1c | `scenes.py --varied --side 4096 --seed 20260934 --n 10` | the ensemble at 4096 px — used once |
| T2c | T2' scenes 0-9 upscaled x4 (nearest) | the same — used once |

Spec 14's acceptance (GitHub #263), each used once, through
`crates/server/tests/decide_point_acceptance_gpu.rs`:

| Set | Command | Role |
|---|---|---|
| E1 | `scenes.py --varied --seed 20260940` | buttons, 1024 px |
| E2 | `scenes.py --varied --side 4096 --seed 20260941` | buttons, 4096 px |
| E3 | `rectangles.py --seed 20260942 --n 120` | large objects among distractors, 1024 px |
| E4 | `rectangles.py --side 4096 --seed 20260943 --n 60` | the same, 4096 px |

Spec 15's acceptance (GitHub #264), each used once, through the same test:

| Set | Command | Role |
|---|---|---|
| F1 | `scenes.py --varied --seed 20260950` | buttons, 1024 px |
| F2 | `scenes.py --varied --side 4096 --seed 20260951` | buttons, 4096 px |
| F3 | `rectangles.py --seed 20260952 --n 120` | large objects among distractors, 1024 px |
| F4 | `rectangles.py --side 4096 --seed 20260953 --n 60` | the same, 4096 px |

Spent on calibration: `rectangles.py --blank --side 4096 --seed 20260944`,
the 128x128 grid's blank priors (only the first and the last cell reach the
fallback rule there).

Generate into `.scratch/` (git does not track it). A set used to choose a
head or a rule is spent for judging it; a recalibration needs fresh seeds.

## Recalibrating the pointing head for a new artifact

`crates/core/tests/pointing_head_artifact_gpu.rs` fails in the GPU profile
the day the served artifact's content hash leaves the calibration table in
`crates/core/src/pointing.rs`. Until a head is recorded, `/v1/decide` answers
`point` with the digit chain and logs `ignis.decide.pointing_head` with
`point_method = "chain"` at startup.

1. **Scenes.** Generate development sets like A and B above and a check set
   like C, all with fresh seeds.
2. **Dump every head.** Run the attention-head harness over each set with
   every GQA layer armed, the served render and the consumed hq keys — the
   configuration production reads:

   ```text
   IGNIS_POINT_SCENES=<set dir> IGNIS_POINT_RENDER=served IGNIS_POINT_KV=hq \
   IGNIS_POINT_LAYERS=all IGNIS_POINT_OUT=<dir> \
   cargo test -p ignis-server --features cuda,attn-tap --test attention_head_point_gpu \
     -- --ignored --test-threads=1 --nocapture
   ```

   (under the GPU profile; see `docs/agents/testing.md`).
3. **Choose the head by cross-validation** on the development sets with
   `engine_score.py <dump>.json ... --folds 5`: the head the folds pick on
   the region rule's inside rate. L39.h10 was picked on every fold of every
   arm for the served 27B.
4. **Record it**: the artifact's content hash (the failing test prints it)
   and the head's (GQA ordinal, query head) as a new row of `CALIBRATED` in
   `crates/core/src/pointing.rs`.
5. **Re-run spec 13's acceptance** on fresh sets with floors written down
   before the run: `crates/server/tests/decide_point_acceptance_gpu.rs`
   (`IGNIS_POINT_SCENES=<set dir>`), which asks through `/v1/decide` with no
   `method`, and record the result as a finding.

## Recalibrating the head set (spec 14)

The head set is chosen once per artifact, after the pointing head, from the
same harness dumps:

1. **Scenes.** `rectangles.py --seed <fresh> --out <dir>` (distractors of
   other colours: selectivity needs something to be selective against) and
   `rectangles.py --blank --seed <fresh> --out <dir>` at every grid the table
   should list (1024 px gives 32x32; 4096 px gives 128x128).
2. **Dump every head** of both sets with the harness command above
   (`IGNIS_POINT_LAYERS=all`). BF16 and hq pick the same set to within a
   few heads; the served set was picked on BF16.
3. **Select**: `ensemble_score.py select --distractors <dump.json> <dir>
   --blanks <dump.json> <dir> --out heads.json` keeps the heads at layer 31
   and deeper that put at least 0.8 of their mass over the boxes on the asked
   one, with at least 0.3 on the boxes together, and lists the cells at least
   5% of all heads peak on when there is nothing to find.
4. **Record it** in the calibration table beside the pointing head, keyed to
   the same content hash (`crates/core/src/pointing.rs`, a `HeadSet` in the
   artifact's `Calibration`), and re-run spec 14's acceptance on fresh seeds
   (`crates/server/tests/decide_point_acceptance_gpu.rs`, with floors written
   down first). `ensemble_score.py score` reads any harness dump with the
   recorded set, and `ensemble_score.py golden` regenerates the host rule's
   golden cases from dumps of the new artifact.
   `crates/core/tests/pointing_head_artifact_gpu.rs` fails until both the
   head and the set are recorded.

## Qwen4-35B-A3B's sets (GitHub #993)

Spent by the study of whether Qwen4-35B-A3B's heads point
(`docs/findings/2026-12-22-qwen4-35b-a3bs-attention-heads-held-to-the-27bs-pointing-bars.md`),
on both of its files:

| Set | Command | Role |
|---|---|---|
| QC1 | `scenes.py --varied --seed 2026122201 --n 240` | calibration: buttons, 1,024 px |
| QC2 | `rectangles.py --seed 2026122202 --n 120` | calibration: rectangles, 1,024 px |
| QC3 | `rectangles.py --blank --seed 2026122203` | calibration: blank priors, 1,024 px |
| QC4 | `scenes.py --varied --side 4096 --seed 2026122204 --n 60` | calibration: buttons, 4,096 px |
| QC5 | `rectangles.py --side 4096 --seed 2026122205 --n 30` | calibration: rectangles, 4,096 px |
| QC6 | `rectangles.py --blank --side 4096 --seed 2026122206` | calibration: blank priors, 4,096 px |
| QF1 | `scenes.py --varied --seed 2026122211 --n 240` | fresh: buttons, 1,024 px — used once |
| QF2 | `rectangles.py --seed 2026122212 --n 120` | fresh: rectangles, 1,024 px — used once |
| QF3 | `scenes.py --varied --side 4096 --seed 2026122213 --n 120` | fresh: buttons, 4,096 px — used once |
| QF4 | `rectangles.py --side 4096 --seed 2026122214 --n 60` | fresh: rectangles, 4,096 px — used once |

## Qwen4-35B-A3B's sets by size (GitHub #1018)

Spent by the study of from what image size Qwen4-35B-A3B's heads beat its
digit chain
(`docs/findings/2026-12-23-qwen4-35b-a3bs-pointing-heads-by-image-size.md`),
on its two standard files, the fresh sets read once on each down to the size
the file's ladder ended at and again on the two uncensored files from their
standard file's head size up; the commands, in full, are in that finding.
`s` is the side in px.

| Set | Command | Role |
|---|---|---|
| C`s`B | `scenes.py --varied --side s --seed 2026122318NN --n 120` | calibration: buttons |
| C`s`R | `rectangles.py --side s --seed 2026122318NN --n 60` | calibration: rectangles |
| C`s`K | `rectangles.py --blank --side s --seed 2026122318NN` | calibration: blank priors |
| F`s`B | `scenes.py --varied --side s --seed 2026122318NN --n 240` | fresh: buttons -- used once |
| F`s`R | `rectangles.py --side s --seed 2026122318NN --n 240` | fresh: rectangles -- used once |

At 1,280, 1,536, 2,048, 2,560, 3,072 and 4,096 px; `NN` is 01 to 18 for the
calibration sets (three a size, 1,280 px first) and 31 to 42 for the fresh
ones (two a size).

## Calibrating Qwen4-35B-A3B's heads (a new file)

The procedure GitHub #1018 ran on both of Qwen4-35B-A3B's standard files (and
#993 at two sizes before it), written so that a new file (its own content
hash) goes through it as a run and not a study: its pointing head, its head
set, each grid's fallback cells, and the image size from which it serves a
`point` and a `box` from its heads. Everything on the card goes through the
GPU lock (`docs/agents/testing.md`); paths are absolute. On the RTX 5090 a
`point` question takes 0.39 s at 1,280 px, 0.81 s at 2,048 px, 2.3 s at
3,072 px and 4.9 s at 4,096 px (the image's encode in it), a `box` question
beside it 0.6 to 1.6 s more, a set's load about 30 s: a file's calibration
sets hold the card about 50 minutes, its fresh sets about 2.5 hours if every
size is read. Hold it about 30 minutes a run.

1. **Scenes**, with seeds no earlier calibration used, under `.scratch/`, at
   each size the heads may serve from (#1018: 1,280, 1,536, 2,048, 2,560, 3,072
   and 4,096 px): for calibration 120 buttons, 60 rectangles and the blank
   priors, and for the fresh acceptance sets 240 buttons and 240 rectangles:

   ```text
   python tools/pointing-scenes/scenes.py --varied --side <s> --seed <c1> --n 120 --out <dir>/C<s>B
   python tools/pointing-scenes/rectangles.py --side <s> --seed <c2> --n 60 --out <dir>/C<s>R
   python tools/pointing-scenes/rectangles.py --blank --side <s> --seed <c3> --out <dir>/C<s>K
   python tools/pointing-scenes/scenes.py --varied --side <s> --seed <f1> --n 240 --out <dir>/F<s>B
   python tools/pointing-scenes/rectangles.py --side <s> --seed <f2> --n 240 --out <dir>/F<s>R
   ```

2. **Write the bars down** (a finding's pre-registration) and commit them
   before any dump. `calibrate.py`'s `FLOORS` and `floors_at` are the 27B's
   floors at 1,024 and 4,096 px and, between, the higher of the two rates;
   `verdict` is the rule (beat the chain: at least its count on each set and
   more over both); `ladder` is the head size.
3. **Build the harness once**, outside the lock:
   `CARGO_BUILD_JOBS=6 cargo test -p ignis-server --features cuda,attn-tap --test qwen4_attention_head_point_gpu --no-run`.
4. **Dump the calibration sets**, every size, the `point` question, on the
   file:

   ```text
   make gpu-run CMD='IGNIS_GPU_PROFILE=1 IGNIS_POINT_READINGS=read \
     IGNIS_POINT_ARTIFACT=<abs file> IGNIS_TEST_QWEN4_EXPERTS=<trellis|nvfp4> \
     IGNIS_POINT_SCENES=<abs set dir> IGNIS_POINT_OUT=<abs out dir> \
     target/x86_64-pc-windows-msvc/debug/deps/qwen4_attention_head_point_gpu-<hash>.exe \
     --ignored --nocapture --test-threads=1'
   ```

   One hold may run several sets in turn, one such command after another;
   hold the card about 30 minutes at most (`IGNIS_POINT_SKIP`,
   `IGNIS_POINT_LIMIT` split a set). A dump's `.json` names the file's
   content hash.
5. **Reduce each dump to features** as soon as it is written, then delete its
   `.bin` (a 4,096 px scene's is about 5 MB); a `box` question's dump is read
   for its chain alone:

   ```text
   python tools/pointing-scenes/calibrate.py features <dump.json> <set dir> --out <f.npz>
   python tools/pointing-scenes/calibrate.py features <box dump.json> <set dir> --out <f.npz> --chain-only
   ```

6. **Fallback cells**, each grid from its own blank priors:

   ```text
   python tools/pointing-scenes/calibrate.py fallback <C<s>K f.npz for every s> --out fallback.json
   ```

7. **One pointing head and one head set over every size pooled**, by
   cross-validation; it prints the head each fold picks, the set's
   thresholds and the held-out hits, pooled and for each grid:

   ```text
   python tools/pointing-scenes/calibrate.py choose --buttons <C<s>B f.npz for every s> \
     --rects <C<s>R f.npz for every s> --fallback fallback.json --out heads.json
   ```

8. **Read the fresh sets, the largest size first**: dump F`s`B and F`s`R with
   `IGNIS_POINT_KINDS=point,box` (the `box` question only while the box's
   ladder runs: it gives the chain's box), reduce them (step 5), read them
   once, then the file's ladder says each reading's verdict by size, its
   head size with no `method` and by name, and the size to dump next, or
   that its ladder ended at its first miss:

   ```text
   python tools/pointing-scenes/calibrate.py read --heads heads.json --set <file>-<s> --box-from point \
     --readings set-point,pass-box --points <F<s>B f.npz> <F<s>R f.npz> \
     --boxes <F<s>B box f.npz> <F<s>R box f.npz> --out <file>-<s>.json
   python tools/pointing-scenes/calibrate.py ladder <every <file>-<s>.json> --out <file>-ladder.json
   ```

9. **A variant of a calibrated file** (an uncensored one): step 8 alone, with
   its standard file's `heads.json`, at each size from that file's head size
   up and for the readings it passed, a verdict at each. Its own ladder over
   those verdicts gives its head size by the same rule (the smallest size
   from which it and every larger size pass), never below its standard
   file's; where it passes nothing, it keeps the chain.
10. **After a reasoning** (GitHub #1003): dump the scenes the head and the set
    passed on again with `IGNIS_POINT_REASONING=<the template's default
    effort>` (step 8), read them against the floors they passed on, written
    before the run, and keep the point's and the head box's verdicts apart,
    as `docs/findings/2026-12-22-the-27b-heads-after-a-reasoning.md` did for
    the 27B. #993 found Qwen4-35B-A3B's heads miss after one; #1018 did not
    ask again.
11. **Record** a passing calibration for the file's content hash, beside the
    others here, where the server reads it (GitHub #1011):

    ```text
    python tools/pointing-scenes/calibrate.py record --heads heads.json --ladder <file>-ladder.json \
      --spec "GitHub #<n>" --note "<the calibration scenes>" --out pointing-heads-qwen4-<hash8>.json
    ```

    (for a variant, its own ladder with `--content-hash <its hash>
    --artifact <its file name>`). The record holds the pointing head
    (`anchor`, `[backbone layer, query head]`), the set (`heads`), each
    grid's fallback cells (`fallback_cells`, `"<rows>x<cols>"` to row-major
    cells, the first and the last always among them), the file's
    `artifact_content_hash`, the head sizes (`served.point`,
    `served.box`: `default_cells` with no `method`, `named_cells` by name,
    `largest_cells` measured, or `null` where nothing passed; an image cell
    is 32 px, so a side of `s` px is `(s / 32)` squared cells), the
    thresholds (`rule`) and the held-out counts (`held_out`, with
    `by_grid`). A load with no record keeps the digit chain. `enlarged_point`,
    the smallest image the server enlarges for the heads and the size it
    enlarges it to, in image cells, is written by hand from the route test's
    verdict (GitHub #1027, `crates/server/tests/qwen4_decide_enlarged_gpu.rs`).

Note that the 27B serves a head `box` read in the `point`'s pass (the
question is put under `point_system` and `{"x":`, `decide.rs`
`prompt_kind`), while #993's pre-registration read Qwen4-35B-A3B's head box
from the `box` question's own prefill; the finding reports both.

