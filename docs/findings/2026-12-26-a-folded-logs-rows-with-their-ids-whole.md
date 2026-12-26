# A folded log's rows with their ids whole

- Kind: experiment
- Status: current
- Observed: 2026-12-26
- Last verified: 2026-12-26
- Scope: `/v1/decide` `locate` over a folded log on the 27B and both Qwen4-35B-A3B files: a fold that never cuts inside a value, against the fold before it
- Topic: decide-locate
- Related: [GitHub #1031](https://github.com/gpillon/ignis/issues/1031);
    [the diagnosis](2026-12-25-a-folded-logs-heads-drop-the-row-an-id-names.md);
    [the logs' `found` cuts](2026-12-24-qwen4-35b-a3b-logs-found-cut-that-keeps-every-right-pick.md);
    [ADR 0042](../adr/0042-locate-copies-over-a-folded-state.md); `tools/locate-sets/fold_cut.py`
- Superseded by: none
- Summary: Registered, not yet run: on 0.12.2's fold, whose rows keep every id whole, whether ids are found and absent ids flagged on the 27B and both Qwen4-35B-A3B files, and whether other folded logs lose nothing.

## Question

A fold's second level cut what a slot's values share wherever they stop
agreeing, inside an id too, and the heads then dropped the row a question
names by its id. With the cut held back to a separator, is a line found by its
id, is an id no line holds flagged, and does anything else a folded log
answers get worse?

## Evidence

### The change

A row leaves out what a slot's values share at their ends, back to a
separator in every value: one of `" , ; ( ) [ ] { } =`, which the fold strips
off a token's ends before it reads it as a value, or `|`, by which its rows
set values apart. A `,` between two digits is part of a number. `. : / - _`
join the parts of one address, time, path or id and never separate:
`core.194` stays whole beside `core.1423`, and `request=r4024` is `r4024`.

A row grows with what it keeps. Over the 42 windows of set R3, in characters
of every template's rows against the old cut: most systems 1.03 to 1.20
times, the supercomputer log of `R32-M0-NF-C:J08-U01` names 1.40 to 1.47, the
distributed file system's 1.35, a single template 1.5 at most. The 27B reads a
longer text in windows. A Qwen4-35B-A3B file reads one window of 200,000
tokens and refuses a template past it (`locate_too_long`); synthetic logs of
30,000 lines went from 225,000 to 234,000 characters, and none was refused in
the smoke below.

### A smoke, before the registration

RTX 5090 limited to 450 W, one leg, on the state that raised the ticket and on
calibration questions, none of the set below: all twenty questions of that
state are answered with their line on the 27B (14 before), `r4024` among them
with `found` 0.88; of 54 lookups on each of the 27B and the trellis file, 36
of 36 present ids named and 18 of 18 absent ones flagged. Of the
calibration's real logs, 28 of 36 present lines were named on the 27B and 33
of 46 on the trellis file, with no answer of the build before to set beside
them. The leg also gave the seconds a question takes, from which the sizes
below were cut.

### Registered before any question of the set is asked

- **The set** (`fold_cut.py sets fresh`), every seed new:

    | Part | Made by | Questions |
    |---|---|---|
    | ids | `id_lookups.py`'s logs, seeds 2031 to 2034, 30, 120 and 480 lines of the asked template, ids in sequence, six digits or hex | 144 present (48 in sequence), 36 whose id no line holds (in sequence, a gap) |
    | synthetic logs | `locate_found.log_hosts`, seed 20261257: five logs of 3,000 lines, four of 10,500, one of 30,000 | 60 present, 60 with the line removed, 20 written absent |
    | real logs | `r3set.py`, seed 20261256: windows of 100,000 tokens, none sharing a line with set R3's, sixteen with questions | 77 present, 39 with the line removed, 25 written absent |

    The real logs are not committed: the manifest's sha256 is
    `f3025263afc839efd36553aa63eb7731fbb47048533bf185c97aab68158bdd04` and the
    whole set's `9a61e83cf619d98be03224c70649de7d530ef0e1fed4b33d9c63bd10aaf71657`.
- **Who is asked what**: every file the ids and the real logs; the Qwen4-35B-A3B
  files the synthetic logs too, and no removed twin of a real one. Each file is
  asked of the build before the change (`83d0e3656`) and of this one, the same
  questions, eight a request, `kind: log` and `compression: template_fold`.
- **Why the synthetic logs are not enough**: none of their asked lines is in a
  template of more than sixteen rows, so the heads never choose among its rows
  and the change cannot move a present question there. Of the real logs' 77, 33
  are in one, and the rows differ for 29.
- **The bars**, for each file (`fold_cut.bars_of`):

    | Bar | Needs |
    |---|---|
    | a present id's line named | 90%: 130 of 144 |
    | the same, ids in sequence | 85%: 41 of 48 |
    | an absent id flagged | 75%: 27 of 36 |
    | the other logs' lines named, each part | not under the build before by more than two points |
    | right picks `found` keeps, each part | 95% |
    | the line removed, flagged | 60% on the 27B, 80% on the Qwen4-35B-A3B files |
    | written absent, flagged | 65% on the 27B, 75% on the Qwen4-35B-A3B files |

    The last three are what the served files are held to. Where the build
    before misses one of them on these same questions, the bar is that build's
    own rate less two points: such a miss says nothing of the change.
- **What the sizes tell apart**: at the 97% the diagnosis read with ids whole,
  each id bar is missed less than once in a thousand; at the old cut's 28% in
  sequence, or at 70%, it is held at most once in ninety. Absent ids flagged at
  90% hold the bar 998 times in a thousand, at 60%, 45. Two points are one
  question of 60 or 77, so the paired bar allows one line lost, net, and is
  read on the same questions because the two builds send the same requests but
  where the rows differ.
- **The verdict of a file** (`fold_cut.verdict`): *holds*; *misses*; or *found
  alone misses*, when every bar missed is one `found` decides: what it keeps
  or flags, or a line the pick has right and `found` does not name.
- **If `found` alone misses on a file**, a new cut on `found` may be chosen
  once and judged once. It is chosen on questions already read, asked again
  through the new rows (`sets calibration`: the diagnosis's id seeds,
  GitHub #1019's synthetic logs' seed, set R3 to 100,000 tokens): the cut that
  keeps every right pick where it flags every kind of absent question at its
  bar, else the smallest that flags them so where it keeps 95% of each part's
  right picks, else none (`fold_cut.refit`). It is then judged by the same
  bars on `sets second` (seeds 3031 to 3034 and 20261258; ids and synthetic
  logs, for the 27B too). On a Qwen4-35B-A3B file the cut is
  `model.locate_folded_log_cut`; the 27B's 0.5 is a constant of its rule
  (`ignis_core::locate::FOUND_THRESHOLD`), which its other kinds share, so a
  new one there is a change of the code.

About 42 minutes of card at the smoke's seconds a question, loads counted:
14 on the 27B, 14 on each Qwen4-35B-A3B file.

```sh
python tools/locate-sets/fold_cut.py sets fresh --real <R4>/manifest.json --out <out>
make gpu-run CMD='python tools/locate-sets/fold_cut.py run <out>/fresh.json --file 27b --artifact <file> --today <exe before> --new <exe> --out <out> --server="--model-kv-format hq-e8-2b --model-rope-scaling yarn:4 --reuse-kv-host-pool-bytes 0 --reuse-retained-host 4"'
make gpu-run CMD='python tools/locate-sets/fold_cut.py run <out>/fresh.json --file trellis --artifact <file> --today <exe before> --new <exe> --out <out> --server="--reuse-kv-host-pool-bytes 0 --reuse-retained-host 4"'
make gpu-run CMD='python tools/locate-sets/fold_cut.py run <out>/fresh.json --file nvfp4 --artifact <file> --today <exe before> --new <exe> --out <out> --server="--reuse-kv-host-pool-bytes 0 --reuse-retained-host 4"'
python tools/locate-sets/fold_cut.py judge <out>/fresh.json --out <out>
```

Only where `found` alone misses: `run <out>/calibration.json` with `--new`
alone, `refit <out>/calibration.json --file <file>`, then `run
<out>/second.json` with `--server-new="--model-locate-folded-log-cut <cut>"`
and `judge <out>/second.json`.

## Finding

Not run yet.

## Implications

None yet.

## Limits and unknowns

- One synthetic shape of log asks for ids; the real logs ask for them in
  sixteen shapes, a third of the questions past sixteen rows.
- The servers run with four retained slots in host memory and no KV-RAM, the
  host being short of memory, on both builds.

## Follow-ups

- [GitHub #1031](https://github.com/gpillon/ignis/issues/1031) carries the run.
