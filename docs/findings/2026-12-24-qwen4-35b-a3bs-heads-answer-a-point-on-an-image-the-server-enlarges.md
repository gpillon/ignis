# Qwen4-35B-A3B's heads answer a `point` on an image the server enlarges

- Kind: experiment
- Status: current
- Observed: 2026-12-24
- Last verified: 2026-12-24
- Scope: serving / `/v1/decide` `point` on Qwen4-35B-A3B over an image below its file's head size, enlarged by the server; its four files on the RTX 5090, hq-e8-2b KV
- Topic: decide-pointing
- Related: [GitHub #1027](https://github.com/gpillon/ignis/issues/1027), [GitHub #1023](https://github.com/gpillon/ignis/issues/1023),
  [the study of the enlarged image](2026-12-23-qwen4-35b-a3bs-pointing-heads-on-an-enlarged-image.md),
  [Qwen4-35B-A3B's pointing heads by image size](2026-12-23-qwen4-35b-a3bs-pointing-heads-by-image-size.md),
  [ADR 0117](../adr/0117-a-files-heads-answer-a-point-from-the-image-size-they-were-measured-to-pass-at.md)
- Superseded by: none
- Summary: RTX 5090, fresh sets of 240 through the route: Qwen4-35B-A3B's heads hold the floors and beat the chain on images the server enlarges from 1,536 px square (trellis) and 1,920x1080 (NVFP4), 1.5-3x its time; NVFP4 misses at 1,024 px.

## Question

The [study](2026-12-23-qwen4-35b-a3bs-pointing-heads-on-an-enlarged-image.md)
enlarged small scenes in the client and found Qwen4-35B-A3B's attention
heads hold the floors on them from 1,536 px square on the trellis file and
1,024 px on the NVFP4 file, by 2 and by 1 scenes at two of the sizes read.
Now the server enlarges the image, for a `point`'s own read alone, and
answers in the pixels of the image it was sent. Asked through the endpoint
on scenes nobody read, do the heads hold the same floors at those two sizes,
and between them and the head size on images that are not square? What does
a whole question cost in a release build, beside the chain's?

### Pre-registration

Written and committed before the first run that reads a scene of this
finding. The bars do not move after this commit.

#### The route

A `point` with no `method` over an image of at least the file's floor and
under its head size, both in image cells, is read off the heads over that
image enlarged by the server's image processor: its lower pixel bound raised
to the file's calibrated head size (6,400 cells on the trellis file, 4,096 on
the NVFP4 file, 6,400 on each uncensored file), its own rounding to the
32 px grid and its own bicubic. So the enlarged image keeps the aspect ratio
to the grid's rounding, and has at least the head size's cells. The
answer's pixels are the sent image's: the point's place on the grid times
the sent image's own sides. The candidate floors are the smallest sizes the
study passed: 2,304 cells (1,536 px square) on the trellis file, 1,024 cells
(1,024 px) on the NVFP4 file, and each uncensored file its standard file's.

#### Scenes

Fresh sets of 240 buttons and 240 rectangles, by the makers of the study,
with seeds no study and no test read. `U` sets are read on the uncensored
file alone, the others on the standard file alone; each is read once.

| set | file, size (cells sent, enlarged to) | seeds, B and R |
|---|---|---|
| T1536 | trellis, 1,536 px square (2,304, 6,400) | 202612242701, 02 |
| T2560x1440 | trellis, 2,560 by 1,440 px (3,600, 6,420) | 202612242703, 04 |
| N1024 | NVFP4, 1,024 px square (1,024, 4,096) | 202612242705, 06 |
| N1920x1080 | NVFP4, 1,920 by 1,080 px (2,040, 4,128) | 202612242707, 08 |
| UT1536 | uncensored trellis, 1,536 px square (2,304, 6,400) | 202612242709, 10 |
| UN1024 | uncensored NVFP4, 1,024 px square (1,024, 6,400) | 202612242711, 12 |

`B` is `scenes.py --varied`, `R` is `rectangles.py`, `--side S` for a square
and `--width W --height H` for the others, which draw every part at the size
it has on the square of the same area and place it over the whole canvas.
Should a standard file's floor move up to its other size, its uncensored
file is read there instead, on sets of that size with the seeds
202612242713, 14 (trellis) and 202612242715, 16 (NVFP4).

#### What is asked, and how it is judged

Each scene, through `/v1/decide` in process, two requests, the sent image
the whole `state`: one `point` with no `method`, which must answer
`"method": "head"`, and one with `"method": "chain"` and `"undetermined":
"off"`. Both answers' `pixels` are judged inside the target's rectangle,
edges included.

The rule is the study's, as code
(`crates/server/tests/support/qwen4_enlarged_point.rs`, `verdict`): a size
passes when the heads meet the floors, **buttons 230 of 240 and rectangles
216 of 240**, and beat the chain, at least its count on each set and more
over the two together.

#### The order and the stopping rule

Each standard file at its size that is not square first, then at its
candidate floor. A floor is served only when every size read at it and above
it passed: if the larger size misses, the smaller is not read and the file
serves nothing new; if the candidate floor alone misses, the floor moves up
to the larger size, 3,600 or 2,040 cells. Each uncensored file is read at its
standard file's floor alone, and only when that file serves one; it serves
the enlargement if it passes there. No size is read twice.

#### Times

The median over a size's 480 questions of each request's wall time through
the route in process, from its built body to its parsed answer, in a release
build, the card held by the leg alone under the GPU lock. The host's CPU is
shared with another agent's builds. Time is reported and is not a bar.

## Evidence

The runs, 2026-12-24, on the RTX 5090, from the branch
`1027-serve-enlarged-point` at the registration's commit (fefbc5ebb),
`cargo test --release -p ignis-server --features cuda --test
qwen4_decide_enlarged_gpu`, the test as committed there, one file a leg under
the GPU lock. Another agent's CPU builds may have run beside them. The
answers, one row a scene with both answers and times, are
`.scratch/1027/out/1027-<set>.json` in the worktree, the legs' logs
`.scratch/1027/leg*.log`, and the misses' reading `.scratch/1027/analyse.py`.

The trellis file's leg was started twice. The first was stopped by hand about
9 minutes in, when the card was needed for other work, before it had read its
first size whole. It had printed one count, the 2,560 by 1,440 px buttons, 233
of 240 for the heads and 203 for the chain, and gave no verdict. The leg was
then run again whole, on the same registered sets: that set is therefore
read twice, which the registration ruled out, and the second read is the one
judged; its counts were the first's. The second run, and the uncensored
files' legs after it, are of the commit after, 63a778d71, whose one change to
the served code is the NVFP4 files' floor.

### The verdicts

Points inside the target, of 240 a set, the heads on the image the server
enlarged / the chain on the image as sent, by the rule; the median time of a
whole question over a size's 480, in milliseconds.

| file | image sent (cells), enlarged to | buttons (floor 230) | rectangles (floor 216) | verdict | ms: heads / chain |
|---|---|---|---|---|---|
| trellis | 2,560 by 1,440 px (3,600), 6,420 | 233 / 203 | 240 / 234 | PASS | 1,304 / 627 |
| trellis | 1,536 px square (2,304), 6,400 | 231 / 213 | 238 / 234 | PASS | 1,256 / 427 |
| NVFP4 | 1,920 by 1,080 px (2,040), 4,128 | 231 / 220 | 240 / 234 | PASS | 773 / 507 |
| NVFP4 | 1,024 px square (1,024), 4,096 | **228** / 213 | 240 / 236 | MISS (floors) | 766 / 283 |
| uncensored trellis (`c05fa615...`) | 1,536 px square (2,304), 6,400 | 236 / 221 | 240 / 236 | PASS | 1,227 / 423 |
| uncensored NVFP4 (`6aa9216c...`) | 1,920 by 1,080 px (2,040), 6,420 | 234 / 202 | 240 / 238 | PASS | 1,312 / 502 |

Each uncensored file was loaded through a hard link under its standard
file's name, in a directory of the worktree, removed after; the test told it
by the content hash it loaded, on record in the leg's log.

The NVFP4 file's 1,024 px misses the buttons' floor by two scenes, where the
study's scenes of that size passed it by four. By the registered rule its
floor moves up to the size that passed, 2,040 cells.

### One size between, read without a floor

The served heads test (`crates/server/tests/qwen4_decide_heads_gpu.rs`), run
once more on the branch, asks 60 button scenes under each standard file's
head size, which the server now enlarges. On the trellis file at 2,048 px
square 60 of 60 points are inside; **on the NVFP4 file at 1,536 px square
(2,304 cells), between its floor and its head size, 57 of 60**, where the
buttons' floor pro rata is 58 (57.5). It was not registered here, its scenes
were read before by the chain, and 60 scenes are not a floored run, so it
gives no verdict. The [study](2026-12-23-qwen4-35b-a3bs-pointing-heads-on-an-enlarged-image.md)
read that size on 240 scenes enlarged in the client: 231 buttons, one over
the floor.

### Where the heads miss

On the trellis file 11 of the 16 buttons missed over the two sizes are missed
by 110 px or more; three points land 11 to 26 px beside their button and two
1 px under its lower edge. Its two rectangles missed at 1,536 px are by 35 and
64 px. On the NVFP4 file 7 of the 9 buttons missed at 1,920 by 1,080 px and 7
of the 12 at 1,024 px are near misses, the point 1 to 5 px under the lower
edge of a button 19 to 36 px tall; the others are by 84 px or more, and no
rectangle was missed.

### The times

A question the heads answer costs its head size's prompt whatever the image
sent: about 1.3 s where it is 6,400 cells (both trellis files and the
uncensored NVFP4 file) and 0.77 s on the NVFP4 file, against the chain's 0.28
to 0.63 s on the image as sent, 1.5 to 3 times as long. The
heads' time includes the enlargement, which the server does on the host.

## Finding

Observed, against the bars written before the run:

- **The trellis file's heads hold the floors and beat the chain on both
  sizes** the server enlarged, 2,560 by 1,440 px and 1,536 px square: its
  floor is 2,304 image cells.
- **The NVFP4 file's pass at 1,920 by 1,080 px and miss at 1,024 px square**,
  on the buttons' floor by two: its floor is 2,040 image cells, not the
  study's 1,024. Its images from 1,024 px square up to there stay the chain's.
- **Each uncensored file passes at its standard file's floor** with its
  standard file's heads, by 6 and by 4 buttons, enlarged to its own head size,
  6,400 cells: served from 2,304 and from 2,040 cells.
- **Both standard files' floors are held by one button** (231 of 240 against 230).
- Images that are not square pass as square ones do, the enlarged grid
  (45 by 80 to 60 by 107 image cells, 34 by 60 to 48 by 86) being one no
  calibration measured fallback cells on.

Inferred, not measured:

- A pass by one button is within what another seed could move.
- Between two sizes read, a size takes the smaller one's rule, as the head
  size does (ADR 0117): the shapes and sizes between have no floored read by
  this route. The NVFP4 file's 1,536 px square is one: it is served on the
  registered rule, with the 57 of 60 above and no floored route run of its
  own.
- The 1,024 px verdict turned from a pass by four in the study to a miss by
  two here, on scenes of the same makers, so a set of 240 does not settle a
  size this close to the floor.
- The uncensored NVFP4 file, which enlarges to 6,400 cells where its standard
  file enlarges to 4,096, had no near miss under a thin button (6 misses, each
  50 px or more off its target). Whether the standard file would lose its near misses
  enlarged that far, at the trellis file's time a question, is not measured.

## Implications

- Served by default from those floors (`model.point_enlarge_cells` raises
  them, and at the head size turns the enlargement off), the chain one request
  field away.
- **The shared prefix**: the enlarged image is the `point`'s own, under a
  digest of its own. A question beside it that reads the image as sent (a
  `box`, a `point` by the chain, any other kind) shares none of its image
  prefill with it, where two `point`s by the chain, or the chain's and the
  heads' at the head size, share theirs. Two `point`s the heads answer enlarged
  share the enlarged one, in a request or across two.
- **Room**: the prompt holds at least the head size's tokens, and an image the
  load's vision budget, context or the request's other images leave no room to
  enlarge is read as sent, by the chain, unless the heads were asked by name.

## Limits and unknowns

- Synthetic scenes whose every part is a fraction of the image's size, on
  one shape that is not square a file, both 16:9. A real screenshot draws its
  controls at fixed pixel sizes, and none is floored.
- One set of 240 a kind and size: a verdict by one or two scenes is within
  what another seed could move.
- The NVFP4 file from 2,304 to 4,095 cells: no floored read by this route,
  and the one unfloored read, 57 of 60, is just under the floor's share.
- Times in process, with no HTTP, the host's CPU shared with other work.
- The uncensored files are read at their floor's one size, square on one and
  not on the other.

## Follow-ups

none
