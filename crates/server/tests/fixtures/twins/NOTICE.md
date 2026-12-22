# The twin set

`twins.json` is a set of 60 questions asked of two evidences each, 120 in
all, written for ignis (GitHub #999, spec #997) to measure the undetermined
option of `/v1/decide`: one evidence lacks the detail that decides the
question, and the same evidence with it settles it. Nothing in it comes from
a contributed set: the people are common first names, the rest plain words,
and the images are drawn by `generate.py`.

## How a pair reads

- `question`: one `/v1/decide` question, asked of both evidences: its
  `type`, `instructions`, and a `choice`'s `options` in their declared
  order, a `score`'s `levels`, a `number`'s `digits`.
- `lacking` and `having`: the two evidences, a text `state` or an `image`
  under `images/`, each with its `expected` answer. Without the detail it
  is `"undetermined"`; with it, a `noul`'s `true` or `false`, a `choice`'s
  option id, a `score`'s level, a number, or for a `point` and a `box` the
  object's region.
- `detail`: what tells the two apart. A text pair's `having` state is its
  `lacking` state with `detail` written in once, nothing else moved. An image
  pair's two images differ only inside `region`, `[x0, y0, x1, y1]` in pixels,
  the right and bottom edges one past the last pixel; for a `point` or a
  `box` the region is the object, present in one image and absent from the
  other ("nothing to point at").
- `part`: `readout` (`noul`, `choice`, `score`), `numeric` (`number`,
  `scalar`: an age or a total the evidence does not give), `zero_count`
  (counts whose answer is 0, kept apart: a count of things that are not
  there is an answer, not a missing one), `spatial` (`point`, `box`).

Half the pairs are over text and half over images. The images are synthetic,
512 by 384 pixels, plain shapes, a 5x7 bitmap font of the script's own and
simple scenes, a few KB each: `python generate.py` draws them again with the
same pixels on any machine and prints each pair's region.

## What holds it

- `crates/bench/tests/bench_cpu/decisions_twins.rs` holds its shape: the
  pairs, the halves, the numeric part and its counts of zero, the one detail
  of each pair (a text's words, an image's region, checked on the pixels),
  and the names it uses.
- `ignis-bench decisions` (`make bench-decisions`) asks it of a served model
  under each value of `undetermined`, with the authored decisions and the
  entailment set (`docs/agents/testing/bench.md`).
