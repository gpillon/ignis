# On 788 fresh records questions a file, Qwen4-35B-A3B's trellis `locate` holds its bars by a margin, and the NVFP4 file's short arrays sit at their floor

- Kind: experiment
- Status: current
- Observed: 2026-12-24
- Last verified: 2026-12-24
- Scope: `/v1/decide` `locate` over records on Qwen4-35B-A3B's served trellis and NVFP4 files, RTX 5090, as each serves
    them; fresh questions through the endpoint, the server's default reuse; the size of the served GPU test's
    records part
- Topic: decide-locate
- Related: [GitHub #1033](https://github.com/gpillon/ignis/issues/1033); the NVFP4 records' route,
    [GitHub #1022's finding](2026-12-23-qwen4-35b-a3b-nvfp4-records-picked-by-the-plain-choice.md); the trellis
    file's set and run, [GitHub #1028's second finding](2026-12-24-qwen4-35b-a3b-trellis-records-found-under-its-own-bars.md);
    the logs' part of the same test, [GitHub #1029's finding](2026-12-24-qwen4-35b-a3b-logs-found-cut-that-keeps-every-right-pick.md);
    the test, `crates/server/tests/qwen4_locate_gpu.rs`
- Superseded by: none
- Summary: RTX 5090, 788 fresh records questions a file: every floor holds; a part of each set holds all by 3 answers or more (trellis 423 questions, NVFP4 748), but NVFP4's short arrays, 481/500 against 95.7%, sit at their bar.

## Question

The served `locate` GPU test holds the records floors by 0 to 2 answers on
both files (trellis 45 of 48 and 66 of 67; NVFP4 92 of 96, 129 of 133, 92 of
92 and 23 of 24), and answers vary by one or two between runs, so it can turn
red with no change in the code. On more fresh questions, is there a part of
the set at which every floor holds by 3 answers or more, or does a floor's
rate sit at its bar?

### What is registered (committed before any run on these questions, never moved after)

**The sets**, `tools/locate-sets/qwen4_fresh_set.py`, one a file, seeds no
study and no test used, 500 present short states and 24 arrays in four rounds
each (a round is an array of 1,000 and of 3,300 records of each of three
kinds, four targets and two absent values each): 192 present and 96 absent
questions over the arrays.

| File | `--kinds` | Seeds | Fixture's JSON, sha256 |
|---|---|---|---|
| NVFP4 | `nvfp4-records-margin` | 20261254 (short), 20261255 (arrays) | `d54a899d106f54d964990813f91cf4d9beaffa5a62e60ff5b8963f01456d0b8e` |
| trellis | `trellis-records-found` | 20261252, 20261253 | `84934e1201e9b2bab1ca9fe94943e2976e83ed63fb21e4417302cddf7243cc3f` |

**The runs**, one a file on its whole set: the NVFP4 file's records by the
route it serves; the trellis file's is GitHub #1028's second run, not asked
twice.

**The floors** stay the registered rates. NVFP4: GitHub #1022's (right 90%,
short states right 44/46, `found` kept 95% of the long arrays' right picks,
absent flagged 90%). Trellis: the bars of GitHub #1028's second registration
if that run passes; if it misses, today's, of the picks alone (right 90%,
short states right 44/46), read on the same answers, the pick being the same
request's with `found` and without.

**The part the GPU test reads**, chosen on the runs' saved answers by
`tools/locate-sets/records_prefix.py`: the first so many whole rounds and the
first so many present short states in the file's order, the fewest rounds and
then the fewest short states at which every floor holds by 3 answers or more.
Where none does, the part whose narrowest floor holds by the most, and the
floors that stay under 3 on the whole set are named as sitting at their bar.
A size chosen on these answers makes a regression check, not a measurement:
the measurement is the whole set's run.

## Evidence

**The runs** (2026-12-24, RTX 5090, under the GPU lock, each once, on commit
7d04a5cb8's test binary; content hashes `a090c014...` and `c6e64547...`; each
floor's hits and, in brackets, the questions it held by):

| File | Right, long arrays | Short states right | `found` kept | Absent flagged | Time |
|---|---|---|---|---|---|
| NVFP4 | 176/192 (+3) | 481/500 (+2) | 176/181 (+4) | 94/96 (+7) | 567 s |
| trellis | 177/192 (+4) | no floor of the run's (485/500) | 662/671, short and long (+24) | 92/96 (+20) | 546 s |

All 788 readings and 788 second requests of each file claimed their kept
prompts. The picks alone: 181 of 192 long and 491 of 500 short on the NVFP4
file, so its `found` rejects 5 and 10 right ones; 180 and 491 on the trellis
file.

**One floor added after the runs**, by the change's review, and none moved:
the trellis file's short states right by the pick alone, before `found`, at
the registered 44/46. GitHub #1028's bars leave it out, since they judge
`found`, and `found` kept counts right picks only, so a test held to them alone
passes with every short state's pick wrong. The whole set holds it by 12 (491
of 500). It is the served test's, no part of #1028's verdict. The part was
chosen again with it, by the registered rule on the same answers: without it
the rule gives 3 rounds and 10 short states.

**The parts chosen** (`python tools/locate-sets/records_prefix.py <answers>
--bars nvfp4` and `--bars trellis-found`):

| File | Part | Questions | Right | Short states right | `found` kept | Absent flagged |
|---|---|---|---|---|---|---|
| NVFP4 | 4 rounds, 460 short | 748 | 176/192 (+3) | 443/460 (+3) | 176/181 (+4) | 94/96 (+7) |
| trellis | 3 rounds, 207 short | 423 | 134/144 (+4) | 201/207 (+3), by the pick | 331/336, short and long (+11) | 69/72 (+15) |

**The NVFP4 file's short states by the number asked**: held by -1 at 100, -3
at 200, 0 at 300 and at 400, 2 at 440, 3 at 460 to 468 and at 483 and 484, 2
at every other number from 440 on, 500 included. The trellis file's picks hold theirs by 3 or more at every number
from 207 on.

**The GPU test**, one run (2026-12-24, all its tests, the regression logs too),
with the trellis part still at 10 short states: it passes in **1,584 s**, 898 s on the NVFP4 file and
665 s on the trellis one, the records 458 s and 169 s of them. The NVFP4
file's records counted exactly as in the table of parts above, and the trellis
file's as those 226 questions did in the first run: against the first run,
no question changed between named and not named, 6 of 974 changed their pick,
none between right and wrong, and one `found` moved by 0.88. The logs' floors held
too, the narrowest the NVFP4 file's folded removed targets (99 of 120, by 3).
The 197 short states added since took 124 s in the trellis file's whole run,
so the tests are estimated at about **1,710 s**; that part has not been run by
itself.

The logs are `.scratch/1033/leg-nvfp4.log`, `.scratch/1028b/leg1-trellis.log`
and `.scratch/1033/final.log`, the answers `answers-nvfp4.jsonl`,
`answers-trellis.jsonl` and `answers-final.jsonl` beside them.

## Finding

Observed:

- **Every records floor holds on both whole sets**, and a part of each holds
  every floor by 3 answers or more.
- **The NVFP4 file's short states sit at their floor**: 481 of 500 is 96.2%
  against 44 of 46, 95.7%. The margin of 3 is reached at eleven of the sizes
  up to 500 and lost between and after them, so it is where the rounding
  falls and not a distance from the bar: more questions of this rate give
  about one answer of margin for each 180.
- The NVFP4 file's long arrays need the whole set's four rounds: 91.7% right
  against 90%.

## Implications

- The GPU test asks these parts (`support/locate_floors.rs`,
  `REGRESSION_NVFP4_RECORDS` and `REGRESSION_TRELLIS_RECORDS`), the floors
  unchanged; `IGNIS_QWEN4_LOCATE_RECORDS=all` asks the whole sets.
- **The NVFP4 file's test can still turn red with no change in the code**, on
  the short states: a run that loses four of these answers does. Read such a
  miss against this finding first.
- The trellis file's short states are held twice: their picks by 44/46, and
  `found` on the right ones with the long arrays' at 95%. A `found` that
  rejects right picks on short arrays alone is seen only past 11 more of them; a
  change aimed there is read with `IGNIS_QWEN4_LOCATE_RECORDS=all`.

## Limits and unknowns

- Synthetic records only, one run a file before the parts were chosen.
- The parts were chosen on the answers they are counted on.
- The uncensored files' records are held by no GPU test.

## Follow-ups

- Whether the NVFP4 file's `found` cut, which rejects 10 of 491 right short
  picks, should move: a study with a calibration of its own.
