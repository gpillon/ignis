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
- Summary: RTX 5090, ids kept whole by the fold: ids in sequence named 33-36 of 36 on the 27B and both Qwen4-35B-A3B files, 20-22 before; other folded logs lose nothing. Trellis `found` keeps 90% of right real-log picks, as before.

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
set values apart. A `,` between two digits is part of a number. A `=` opens a
value and never closes one, so the `==` that ends an encoded one stays.
`. : / - _` join the parts of one address, time, path or id and never
separate: `core.194` stays whole beside `core.1423`, and `request=r4024` is
`r4024`. An id written with a separator is still cut there: `a[1]` beside
`a[2]` is `1`.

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
below were chosen. Its build still cut a trailing `=`, which changes the rows
of 8 of the 2,973 templates of the set below.

### Registered before any question of the set is asked

- **The set** (`fold_cut.py sets fresh`), every seed new:

    | Part | Made by | Questions |
    |---|---|---|
    | ids | `id_lookups.py`'s logs, seeds 2031 and 2032, 30, 120 and 480 lines of the asked template, ids in sequence, six digits or hex | 108 present (36 in sequence), 36 whose id no line holds (in sequence, a gap) |
    | real logs | `r3set.py`, seed 20261256: eighteen windows of 100,000 tokens, none sharing a line with set R3's | 125 present over sixteen windows, 45 written absent, 80 removed: the first five present of each window, over the window without their five lines |
    | synthetic logs | `locate_found.log_hosts`, seed 20261257: five logs of 3,000 lines, four of 10,500, one of 30,000 | 60 with the line removed, 20 written absent |

    The real logs are not committed: the manifest's sha256 is
    `19b856d56a71b9dcfebbf0a7904234e73b82a97fc20d4964c5274ee7faf8f988` and the
    whole set's `3a21240b3585affdbb3aaeff1e85796f1d8d5ce0ea7ec00615c4fc9933b83310`.
- **Who is asked what**: every file the ids and the real logs' present and
  written absent questions; the 27B the real logs' removed ones, and the
  Qwen4-35B-A3B files, whose floors were read on them, the synthetic logs' in
  their place. 394 questions a file, each asked of the build before the change
  (`83d0e3656`) and of this one, eight a request, `kind: log` and
  `compression: template_fold`.
- **Why no present question of the synthetic logs**: none of the 60 has its
  line in a template of more than sixteen rows. The last `choice` is then
  given every row of it, as sent, by either build, so the change cannot make
  one right or wrong. Of the real logs' 125, 53 are in such a template, and
  its rows differ for 47.
- **The bars**, for each file (`fold_cut.bars_of`); the logs that ask for no
  id, real and synthetic, are one pool, and its parts are printed and not
  judged:

    | Bar | Needs |
    |---|---|
    | a present id's line named | 90%: 98 of 108 |
    | the same, ids in sequence | 85%: 31 of 36 |
    | an absent id flagged | 75%: 27 of 36 |
    | the pool's lines named | at most 3 of 125 lost net to the build before |
    | the pool's absent questions flagged, removed and written | at most 3 of 125 lost net to the build before |
    | of the pool's right picks, those `found` keeps | 95% |
    | removed, flagged | 60% of 80 on the 27B, 80% of 60 on the Qwen4-35B-A3B files |
    | written absent, flagged | 65% of 45 on the 27B, 75% of 65 on the Qwen4-35B-A3B files |

    *Lost net* counts question by question: those the build before had right
    and this one has not, less the reverse. The last three are the floors the
    served files are held to. Where the build before misses one of them on
    these same questions, the miss says nothing of the change: this build is
    held there to a net loss a pool of that size allows, and the bar is then
    named *under before too*, which is no pass of the floor. A bar with no
    question is an error, and a refused question is neither right nor flagged.
- **What the two paired bars tell apart** (`fold_cut.over`, `allowed`). Each
  question is lost with chance *l* or gained with chance *g*, and the net loss
  over *n* questions is the sum of *n* such draws. A change that does nothing
  is taken to flip 3% of the answers each way; the loss allowed is the
  smallest such a change exceeds at most one time in ten:

    | Questions | Net loss allowed | Missed by a change that does nothing (*l* = *g* = 3%) | A loss of five points caught (*l* = 8%, *g* = 3%) | The same, nothing gained (*l* = 5%) |
    |---|---|---|---|---|
    | 60 | 2 | 8.9% | 57% | 58% |
    | 77 | 3 | 5.0% | 54% | 54% |
    | **125** | **3** | **9.8%** | **77%** | **88%** |
    | 140 | 4 | 5.9% | 74% | 83% |
    | 160 | 4 | 7.2% | 80% | 91% |

    125 is near the most that three lost allows. What gives is the catch
    against the harder reading of five points, 77% for 80%: 160 questions would
    hold it, for four minutes more of card, past the 45 allowed. Five points are six
    questions, all of them among the 47 the change can move; were only those
    to flip, 3% each way, the bar would be missed 2% of the time. The six
    paired bars of the three files are missed at least once 46% of the time
    if every answer flips so, 8% at 1% each way.
- **What the other bars tell apart**, at the rate a file has and at a lower
  one. For the floors, the first is a change that does nothing, 3% each way,
  turning a held floor into a missed one, and the second a file that has lost
  five points found under its floor:

    | Bar | At | Missed | Lower |
    |---|---|---|---|
    | ids named, 98 of 108 | 97% (the diagnosis's `whole` rows) | 0.04% | at 85%, missed 94% |
    | ids in sequence, 31 of 36 | 97% | 0.07% | at 70%, missed 98% |
    | absent ids, 27 of 36 | 90% | 0.2% | at 60%, missed 96% |
    | right picks kept, 94 of the 98 the smoke's rate gives | 98% | 4.5% | 82% |
    | removed, 27B, 48 of 80 | 84% | 0% | 0% |
    | removed, trellis and NVFP4, 48 of 60 | 90%, 86% | 0.4%, 4.2% | 11%, 38% |
    | written absent, 27B, 30 of 45 | 100% | 0% | 0% |
    | written absent, trellis and NVFP4, 49 of 65 | 95%, 85% | 0%, 0.6% | 0%, 14% |

    The absent questions' rates are each file's last ones on fresh questions
    ([27B](2026-09-28-locate-shortlist-acceptance-partial.md),
    [Qwen4-35B-A3B](2026-12-24-qwen4-35b-a3b-logs-found-cut-that-keeps-every-right-pick.md)).
    Two things give. A floor so far under a file's rate does not see five
    points lost: the paired bar over both kinds does. And where a file's rate
    sits at its floor, a change that does nothing misses it more than one time
    in ten: 20% of the time for the right picks kept, 12% for either kind of
    absent question. No size of pool mends that. The floors are the served
    files' and stay, and the paired bars beside them say whether anything was
    lost. The smoke kept 33 right picks of 36 on the trellis file's real logs,
    so it can happen there; the 27B kept 28 of 28.
- **The verdict of a file** (`fold_cut.verdict`): *holds*; *holds, under a
  floor the build before misses too*; *misses*; or *found alone misses*, when
  every bar missed is one `found` decides: what it keeps or flags, or lines
  named whose picks, held to the picks before by the same bar, hold it. A bar
  missed with one of its questions refused is never `found`'s alone.
- **If `found` alone misses on a file**, a new cut on `found` may be chosen
  once and judged once. It is chosen on questions already read, asked again
  through the new rows (`sets calibration`: the diagnosis's id seeds,
  GitHub #1019's synthetic logs' seed, set R3 to 100,000 tokens): the cut that
  keeps every right pick where it flags every kind of absent question at its
  bar, else the smallest that flags them so where it keeps 95% of the ids' and
  of the pool's right picks, else none (`fold_cut.refit`). It is then judged
  by the same bars on `sets second`: id seeds 3031 and 3032, synthetic logs of
  seed 20261258, and real logs drawn with seed 20261259, no line of them in set
  R3 or in the set above, 122 present (at most 3 lost net: 9.5%, 76% and 86%),
  45 written absent and 80 removed. Its manifest's sha256 is
  `9a6fc640ad9af8dcf57135d708948e7ef2cf9b533284340abdd35f594faddae6`, the
  set's `e299539821ebe1ab4903647673cd33891ddd42c926b7214fdedc6c8ce3dce1bb`. On
  a Qwen4-35B-A3B file the cut is `model.locate_folded_log_cut`; the 27B's 0.5
  is a constant of its rule (`ignis_core::locate::FOUND_THRESHOLD`), which its
  other kinds share, so a new one there is a change of the code.

About 44 minutes of card at the smoke's seconds a question, loads counted: 14
to 15 a file, the NVFP4 file at the trellis file's seconds, never timed.

```sh
python tools/locate-sets/fold_cut.py sets fresh --real <R4>/manifest.json --out <out>
make gpu-run CMD='python tools/locate-sets/fold_cut.py run <out>/fresh.json --file 27b --artifact <file> --before <exe before> --new <exe> --out <out> --server="--model-kv-format hq-e8-2b --model-rope-scaling yarn:4 --reuse-kv-host-pool-bytes 0 --reuse-retained-host 4"'
make gpu-run CMD='python tools/locate-sets/fold_cut.py run <out>/fresh.json --file trellis --artifact <file> --before <exe before> --new <exe> --out <out> --server="--reuse-kv-host-pool-bytes 0 --reuse-retained-host 4"'
make gpu-run CMD='python tools/locate-sets/fold_cut.py run <out>/fresh.json --file nvfp4 --artifact <file> --before <exe before> --new <exe> --out <out> --server="--reuse-kv-host-pool-bytes 0 --reuse-retained-host 4"'
python tools/locate-sets/fold_cut.py judge <out>/fresh.json --out <out>
```

Only where `found` alone misses: `sets calibration --real <R3>/manifest.json`
and `sets second --real <R5>/manifest.json`, `run <out>/calibration.json` with
`--new` alone, `refit <out>/calibration.json --file <file>`, then `run
<out>/second.json` with `--server-new="--model-locate-folded-log-cut <cut>"`
and `judge <out>/second.json`.

## Finding

Observed, one run a file on 2026-12-26, all 394 questions answered by both
builds: **the 27B and the NVFP4 file hold every bar; the trellis file holds,
under a floor the build before misses too.**

| | 27B | Trellis | NVFP4 |
|---|---|---|---|
| present ids named, of 108 | 92 to **105** | 89 to **108** | 86 to **107** |
| those in sequence, of 36 | 22 to **33** | 21 to **36** | 20 to **36** |
| absent ids flagged, of 36 | 36 to 36 | 36 to 36 | 36 to 36 |
| other logs' lines named, of 125 | 113 to 114 | 104 to 107 | 115 to 118 |
| other logs' absent questions flagged, of 125 | 115 to 116 | 115 to 114 | 114 to 114 |
| right picks `found` keeps | 113 of 113 to 114 of 114 | 104 of 115 to **107 of 119** | 115 of 115 to 118 of 118 |
| removed, flagged | 73 to 73 of 80 | 52 to 52 of 60 | 53 to 53 of 60 |
| written absent, flagged | 42 to 43 of 45 | 63 to 62 of 65 | 61 to 61 of 65 |

Each cell is the build before, then this one. The trellis file's `found`
rejects 12 right picks of 119 on real logs, 90% kept against a floor of 95%;
the build before rejected 11 of 115 of the same questions. Its floor had been
read on synthetic logs.

Beside the bars: a question took a median 1.10 times as long on the 27B and
1.02 (ids) to 1.05 (other logs) on the NVFP4 file. The build before was always
asked first, so the order is in that figure. The trellis file's times say
nothing: other work held the machine during the first of its two passes.

## Implications

- A line of a folded log can be asked for by its id, ids in sequence included.
- No cut on `found` moves: no bar was missed by `found` alone.
- On the trellis file an "absent" over a real log is wrong more often than its
  floor says. A cut for real logs would need a calibration on real logs.

## Limits and unknowns

- One synthetic shape of log asks for ids; the real logs ask for them in
  sixteen shapes, two questions in five past sixteen rows.
- The Qwen4-35B-A3B files' floors were read on synthetic logs, and most of
  their pool is real ones, where the build before may already miss them.
- Both builds here are without GitHub #1032's cuts, which land beside this
  change and move a decision's shares a little; its own comparison asks folded
  logs of the build that lands, not these id lookups.
- The servers run with four retained slots in host memory and no KV-RAM, the
  host being short of memory, on both builds.

## Follow-ups

- None for this change. The trellis file's `found` on real logs has no issue yet.
