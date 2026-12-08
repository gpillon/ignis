# The grid a bigram can name is 9 x 9, and that is too coarse to point with

- Kind: experiment
- Status: archived
- Observed: 2026-09-21
- Last verified: 2026-09-21
- Scope: serving / decision readout primitives, answer alphabet, one-pass pointing
- Topic: decide-pointing
- Related: `crates/core/tests/core_cpu/grid_label_rectangle.rs`, `crates/core/src/decision.rs`,
  `docs/specs/decide/11-point-in-one-pass.md`, ADR 0034,
  `2026-09-19-constrained-digit-readout-points.md`,
  `2026-09-21-scalar-readout-legend-width.md`
- Superseded by: none
- Summary: Negative (spec 11 E0): 114 of 676 uppercase bigrams are not single tokens, so a one-label grid is at most 9 x 9 contiguous (11.1% of the side per cell), far coarser than the digit chain's 2.1%; single letters have no holes.

> **Archived.** Spec 11's E0 fired negative: no one-label grid is fine enough
> to point, which closed the one-pass point through the vocabulary.
> `crates/core/tests/core_cpu/grid_label_rectangle.rs` still measures the grid for any
> artifact.

## Question

A readout reads one position and names one vocabulary entry, so the only way
to answer a **point** without generating anything is to make the whole answer
one token: a label that names a cell of a 2-D grid.

The answer alphabet has a naming that is already compositional. `AX` reads as
row `A`, column `X`, so a grid of uppercase bigrams needs a legend of one
sentence rather than one line per cell — which is the difference that matters,
because spec 08 measured a legend the model has to *read* collapsing at width
(4/5 correct at 20 and 32 cells, 0/6 at 100).

But a label is admitted only if it encodes to exactly one token that decodes
back to itself, and **114 of the 676 uppercase bigrams fail that** in this
tokenizer (ADR 0034). A grid with a hole in it is not a coarser grid: the
missing cell's logit belongs to some other label, which is the one thing the
alphabet rule exists to prevent. So the grid has to fit entirely inside the
admitted set.

How big is that grid?

## Evidence

`crates/core/tests/core_cpu/grid_label_rectangle.rs`, against the real
`qwen3_8_27b_nvfp4full-v2` artifact. No GPU, no materialization: a directory
walk and the tokenizer's own round-trip, ~0.6 s.

Alphabet: **624 labels = 62 singles + 562 bigrams**, matching ADR 0034's
count exactly (676 - 114).

The admitted map, `.` admitted and `x` refused, rows down and columns across:

```
     ABCDEFGHIJKLMNOPQRSTUVWXYZ
  A ..........................
  B ................x........x
  C .........x......x........x
  D ................x........x
  E .........x..............x.
  F .........x......x....x...x
  G .........xx.....x........x
  H .........x................
  I ........................x.
  J .....xxx...x.x..x.....xxxx
  K .........x......x......x.x
  L .......x.x......x.....xx.x
  M ..........................
  N ..........................
  O .........x......x.......xx
  P ................x........x
  Q ...x.x..xxx...x......xxxxx
  R ................x........x
  S ..........................
  T .........x......x.........
  U .........x....x.x.....x...
  V .......x.x......x...x.xxxx
  W .........x......x...xx..xx
  X ......x..xx..xx.x...xxx..x
  Y .x.x.x.xxxx.....xx..xx.x..
  Z .xxx..x..xxxx..xx.xxxx....
```

The holes are not scattered. Columns `J`, `Q` and `Z` are refused across most
rows, and rows `J`, `Q`, `V`, `W`, `X`, `Y`, `Z` are refused across most
columns — the second half of the alphabet in both directions. Only four rows
(`A`, `M`, `N`, `S`) are clean across all 26 columns.

Exhaustive over all 26^4 contiguous rectangles, and greedy-with-every-seed
over non-contiguous ones:

| grid | size | cells | per cell (% of the side) |
|---|---|---|---|
| largest contiguous square | **9 x 9** | 81 | **11.11%** |
| largest contiguous rectangle | 21 x 4 | 84 | — |
| largest free (non-contiguous) | **18 x 18** | 324 | **5.56%** |

The free rectangle's letters are rows `ABCDEFGHIKMNOPRSTW` and columns
`ABCDEFGHILMNOPRSTW` — the alphabet minus eight letters in each direction,
and the two sets differ by one letter (`K` in the rows, `L` in the columns),
so a *symmetric* legend is at most 17 x 17 unless an exact search says
otherwise. Greedy is not exact for maximum edge biclique; this is a lower
bound on the free rectangle and an exact answer for the contiguous one.

Single uppercase letters: **26 of 26 admitted**, with no holes at all.

## Finding

**A one-position bigram grid cannot answer a point.** The measured pointing
error of the digit chain is 2.1% of the side worst case
(`2026-09-19-constrained-digit-readout-points.md`). A 9 x 9 contiguous grid
is 11.11% per cell and an 18 x 18 free grid is 5.56% — 5x and 2.6x coarser
than the answer it would replace, before any question about whether the model
can do the grid arithmetic at all. On the committed fixture, `small`'s button
is 2.2% of the side tall, so an argmax cell misses it **by construction** at
either width.

**The contiguity cost is real and it is a factor of four in cells.** A
contiguous range is a legend of one sentence ("rows A-I top to bottom"); the
free rectangle needs the omissions enumerated ("the letters A-Z omitting J,
L, Q, U, V, X, Y, Z"), which is still one sentence but is a list the model
has to hold rather than a range it can count. 81 cells against 324 is the
price of not knowing which of those two the model handles — and that is a
measurement nobody has taken.

**Single letters have no holes, and that is where a nameable grid actually
is.** 26 of 26 admitted means a **strip** readout — "which of the 26 equal
vertical strips contains the target" — is nameable with a trivially
compositional legend and no rectangle problem at all.

It is not, on its own, an accurate one: a strip is 3.8% of the side and half
of it is 1.9%, against `small`'s 1.1% half-height, so **a strip argmax does
not clear acceptance 3 either** — by a factor of 1.7 rather than 5, which is
a smaller gap and the same kind. What the strip buys over the cell is that
the readout returns the whole 26-way distribution over an **ordered** axis,
so a centroid is not bounded by 3.8%, and that two strip counts of coprime
width can be multiplied. Both of those are unmeasured. The price of either
is that x and y are then **two positions rather than one**, which is a
different design and a different experiment.

**Any future compositional naming over this tokenizer hits the same wall**,
and it is worth checking with this test rather than assuming — one artifact
swap moves every number above.

## Implications

- The chain-free single-readout point (candidate C1 of
  `docs/specs/decide/11-point-in-one-pass.md`) is **not viable as a point
  answer**. It stays viable as the *coarse* pass of a two-pass box, where
  11% of the side is plenty to seed a scaffold.
- What replaces it is a **per-axis strip readout at two positions**, in one
  of two forms, and the arithmetic picks between them: a single 26-strip read
  per axis does not clear acceptance 3 on its argmax and rests on an
  unmeasured centroid, while two coprime strip counts per axis (11 and 13,
  multiplied as densities) resolve to 0.7% of the side and clear it on the
  argmax alone. Either needs the multi-position readout head, and either
  needs the study's E2 to establish that a second readout conditioned on a
  placeholder first answer is not damaged — "which vertical strip" and "which
  horizontal strip" are self-contained questions, which is exactly the
  cross-axis case E2 exists to test.
- The hole map *looks* like BPE merge frequency: the clean rows are letters
  that begin common English words and the refused ones are the rare pairs,
  which would explain the concentration in `J`, `Q`, `V`, `W`, `X`, `Y`,
  `Z`. The merge table was not inspected, so this is listed rather than
  attributed - a cause nobody measured is a guess.
- Nothing here says the model can *read* any grid. This is a property of the
  tokenizer alone: it bounds what could work, and bounds nothing else.

## Limits and unknowns

- The free rectangle is a greedy lower bound. An exact maximum edge biclique
  over 26 x 26 would settle whether 18 x 18 is the best, and whether a
  symmetric row/column alphabet reaches 18 or stops at 17.
- Only uppercase bigrams were considered, because that is the alphabet
  `candidate_labels()` builds. A mixed-case or letter-digit naming would have
  a different map and is not compositional in the same obvious way.
- Whether the model can map a visual position onto a declared grid at *any*
  width is untested here and is the study's E1.
- One artifact (`qwen3_8_27b_nvfp4full-v2`). Every number is that
  tokenizer's.
