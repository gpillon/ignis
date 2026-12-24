# Qwen4-35B-A3B's trellis records with `found` read apart from the pick miss two floors and stay without one

- Kind: experiment
- Status: superseded
- Observed: 2026-12-24
- Last verified: 2026-12-24
- Scope: `/v1/decide` `locate` over records on Qwen4-35B-A3B's served trellis file, RTX 5090: the pick by the plain
    labelled `choice` the file serves today, `found` read by that `choice` asked again under `hidden`; fresh
    questions through the endpoint, the server's default reuse
- Topic: decide-locate
- Related: [GitHub #1028](https://github.com/gpillon/ignis/issues/1028); the arm on the NVFP4 file,
    [GitHub #1022's finding](2026-12-23-qwen4-35b-a3b-nvfp4-records-picked-by-the-plain-choice.md); the study whose
    calibration chose its cut, [GitHub #1019's finding](2026-12-23-qwen4-35b-a3b-locate-with-a-found-rule-measured-on-it.md);
    the test, `crates/server/tests/qwen4_locate_gpu.rs`; asked again under other bars, and served,
    [GitHub #1028's second finding](2026-12-24-qwen4-35b-a3b-trellis-records-found-under-its-own-bars.md)
- Superseded by: [the same arm and cut under bars written for the trellis file](2026-12-24-qwen4-35b-a3b-trellis-records-found-under-its-own-bars.md)
- Summary: RTX 5090, fresh questions, default reuse: trellis records with found read apart (cut 0.003028) flag 20/24 absent (22 needed) and get 124/133 short arrays right (128): a miss, no found served; no cut held both floors.

## Question

The trellis file answers a `locate` over records with no `found`: a question
with no answer in the array gets a record named all the same. GitHub #1022
gave the NVFP4 file's records a `found` read apart from the pick. Does the
same route hold the same floors on the trellis file?

### What is registered (committed before the first run, never moved after)

**The arm** is GitHub #1022's (`FoundRule::UndeterminedApart`) on the route
the trellis file serves today: the same heads and narrowing, to 3,300
records, the plain labelled `choice` picking, then the same `choice` asked
once more under `hidden`, `found` one minus the undetermined option's share.

**The cut** is chosen as GitHub #1022 chose its own, on GitHub #1019's
calibration of this file and nothing else (182 present, 38 absent), with no
request asked: the smallest that flags 90% of the absent questions, halfway
to the next value above. It is **0.003027506314926154**, which keeps 171 of
171 right picks and flags 35 of 38 absent
(`python tools/locate-sets/records_apart.py`, `.scratch/1028/chosen-trellis.json`).

**Known before the run**: this is GitHub #1019's cut for its `undetermined`
candidate on this file (0.00303), whose `found` is the same request's, and
there it flagged 19 of 24 absent questions of the study's fresh set, under
the 22 this floor asks. What changes here is the pick, not `found`. A miss of
the absent floor would repeat that figure.

**The fresh questions**, `tools/locate-sets/qwen4_fresh_set.py --kinds
trellis-records`, seeds no study and no test used (not 20261222 to 20261232,
not 20261240 to 20261247), kept as
`crates/server/tests/fixtures/locate/qwen4-trellis-records-fresh.json.gz`,
its JSON's sha256
`feec945d9621f73ceabf3d003be67b3b45fce488e1aacdfaa2ec376c5a309a94`: 133
present short states (seed 20261250, 160 states, the 27 absent not asked),
and over arrays of 1,000 and 3,300 records of three kinds 96 present and 24
absent questions (seed 20261251).

**The floors** are those the GPU test holds for the NVFP4 file's records:

| Floor | Rate | On this set |
|---|---|---|
| right: the pick names a target and a segment is named | 90% | 87 of 96 |
| short states right | 44/46 | 128 of 133 |
| `found` kept, of the right picks | 95% | of the picks |
| absent flagged: no segment named | 90% | 22 of 24 |

**The run**, once: `qwen4_locate_gpu.rs`'s trellis test, the arm in place of
the records route for that load alone, on code that carries GitHub #1025's
fix, under the server's default reuse.

**The rule.** Every floor held, the trellis file serves records with this
`found`, `model.locate_records_cut` moving its cut; the uncensored trellis
file too, only if it holds the same floors on the same questions at the same
cut, its content hash on record. One missed, the records stay as they are,
with no `found`, and no other cut is tried.

## Evidence

**The run** (2026-12-24, RTX 5090, commit 6921cd1ca under the GPU lock,
content hash `c6e64547...`, context 1,048,576; `.scratch/1029/leg1-trellis.log`,
each answer in `.scratch/1029/leg1-answers-trellis.jsonl`):

| Floor | Figure | Held by |
|---|---|---|
| right | 90/96 | +3 |
| short states right | **124/133** | **-4, miss** |
| `found` kept | 90/91 | +3 |
| absent flagged | **20/24** | **-2, miss** |

170 s for 253 questions; all 253 heads readings and all 253 second requests
claimed their kept prompt.

**The same answers read otherwise**, after the verdict and no part of it
(`python tools/locate-sets/answers_at_cuts.py
.scratch/1029/leg1-answers-trellis.jsonl --kind records 0 0.003027506314926154
0.02 0.05 0.5`; a cut of 0 is none):

| Cut | Right | Short states right | `found` kept | Absent flagged |
|---|---|---|---|---|
| none (as served: the pick always named) | 91/96 | 128/133 | 91/91 | 0/24 |
| **0.0030, registered** | 90/96 | 124/133 | 90/91 | 20/24 |
| 0.02 | 90/96 | 121/133 | 90/91 | 20/24 |
| 0.05 | 89/96 | 120/133 | 89/91 | 22/24 |
| 0.5 | 82/96 | 111/133 | 82/91 | 24/24 |

## Finding

Observed:

- **The arm misses on the trellis file**, on the absent questions as in GitHub
  #1019's study (19 of 24 there) and on the short arrays, which the picks
  alone hold by none (128 of 133): any right pick `found` rejects is a miss
  there, and it rejects four, at 0.00002 to 0.0010.
- **No cut holds both floors on these answers**: the short arrays' floor
  allows no right pick rejected, so a cut no higher than the lowest one's
  `found`, 0.0000222 (at 0.00003 they are 127 of 133), and flagging 22
  absent questions takes one above 0.029, which rejects eight (120 of 133).
- **The picks, as served today, hold their floors on this set**: 91 of 96, and
  128 of 133 by none.

Inferred: on this file the undetermined option's share does not separate a
right record from an absent one as it does on the NVFP4 file, whose same
request kept 92 of 92 long picks and flagged 23 of 24 on its own set.

## Implications

- The trellis file and its uncensored file serve records as before, with no
  `found`; the uncensored file was not checked, there being nothing to serve.
- The GPU test holds the trellis file's records on GitHub #1012's set again;
  this set is not read again for a verdict.

## Limits and unknowns

- Synthetic records only, one run, one fresh set.
- The table by cut is read on the questions that gave the verdict: it says
  this signal has no cut here, and chooses nothing.

## Follow-ups

- What looked worth another look: another signal than the undetermined
  option's share. On GitHub #1019's calibration, at 35 of 38 absent flagged,
  the pick's own probability keeps 170 of 171 right picks and asks no second
  request; the yes/no on the pick keeps 154 and the "none" option 168
  (`.scratch/1019/work/trellis/chosen.json`). That calibration kept 171 of 171
  under the arm that missed here, so it is a weak guide.
