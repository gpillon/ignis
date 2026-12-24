# Qwen4-35B-A3B's logs with the `found` cut that keeps every right calibration pick: registered, not yet run

- Kind: experiment
- Status: current
- Observed: 2026-12-24
- Last verified: 2026-12-24
- Scope: `/v1/decide` `locate` over logs, read whole and folded, on Qwen4-35B-A3B's served trellis and NVFP4 files,
    RTX 5090: each route's `found` rule as it is, its cut moved; fresh questions through the endpoint, the server's
    default reuse
- Topic: decide-locate
- Related: [GitHub #1029](https://github.com/gpillon/ignis/issues/1029); the study whose rules and calibration these
    are, [GitHub #1019's finding](2026-12-23-qwen4-35b-a3b-locate-with-a-found-rule-measured-on-it.md); the test,
    `crates/server/tests/qwen4_locate_gpu.rs`
- Superseded by: none
- Summary: Registered before its run: each log route's found cut moves to the largest that keeps every right calibration pick, held to 80% of removed and 75% of written-absent questions flagged on fresh logs, today's other floors kept.

## Question

On GitHub #1019's fresh logs a question whose target line was removed was
flagged absent 110 (trellis) and 121 (NVFP4) times of 156 folded, 82 and 80
of 132 read whole: a caller gets a line named for a question the log does not
answer about one time in three. The study took the smallest cut that flags
60% (removed) and 65% (written absent) of the absent calibration questions.
Does the largest cut that keeps every right calibration pick flag more on
questions nobody has read, and still keep the right picks?

### Read beforehand

An offline pass over GitHub #1019's saved answers, with no request asked
(2026-12-24), scored this policy among others on that study's fresh
questions too, so it is a reason to run a check and no result. Folded, the
trellis file kept 155 of 155 right picks and flagged 140 of 156 removed and
45 of 52 written absent; the NVFP4 file 155 of 156, 138 and 44. Read whole,
130 of 132, 127 of 132 and 42 of 44; and 130 of 131, 127 and 42. Reading the
undetermined option apart from the pick gave no gain for logs.

### What is registered (committed before the first run, never moved after)

**The cuts**: per file and per route, the rule GitHub #1019 chose stays and no
request is added; the cut is the largest that keeps every right pick of that
study's calibration questions (238 a route), placed halfway between the
lowest right pick's `found` and the next absent question's below it, as the
study placed its own between two values (`tools/locate-sets/log_cuts.py`,
`found_rules.keep_all_cut`; `.scratch/1029/cuts-<file>.json`):

| File | Route | Rule | Cut served today | Registered cut | Calibration: right picks kept; removed; written absent |
|---|---|---|---|---|---|
| trellis | read whole | undetermined | 0.002995 | **0.9929252313509408** | 162/162; 32/32; 42/42 |
| trellis | folded | yes/no on the pick | 0.02763 | **0.3924370344220374** | 163/163; 27/32; 39/42 |
| NVFP4 | read whole | undetermined | 0.01173 | **0.999148033621232** | 164/164; 32/32; 41/42 |
| NVFP4 | folded | undetermined | 0.01537 | **0.19656610558203003** | 164/164; 28/32; 34/42 |

Each rests on one calibration question, the lowest right pick (0.9933, 0.4073,
0.9998 and 0.2451).

**The fresh questions**, `tools/locate-sets/qwen4_fresh_set.py --kinds logs`,
seeds no study and no test used (not 20261222 to 20261232, not 20261240 to
20261247, not GitHub #1028's 20261250 and 20261251), kept as
`crates/server/tests/fixtures/locate/qwen4-logs-fresh.json.gz`, its JSON's
sha256 `fa626c4f1425a9071120638a12e887d09ea9bcc410dee0087cfde7c3596315bf`:
67 present short logs (seed 20261248), and 13 logs of 3,000 lines, 13 of
10,500 and 4 of 30,000 (seed 20261249), six asked events each, their removed
twins, two written-absent questions each. Read whole, to 10,500 lines: 156
present, 156 removed, 52 written absent; folded, all: 180, 180 and 60.

**The floors**, today's but for the absent questions, which are raised from
60% and 65%:

| Floor | Rate | Read whole | Folded |
|---|---|---|---|
| right: the pick names a target and a segment is named | 85% | 133 of 156 | 153 of 180 |
| short states right | 39/43 | 61 of 67 | 61 of 67 |
| `found` kept, of the right picks | 95% | of the picks | of the picks |
| removed flagged | **80%** | 125 of 156 | 144 of 180 |
| written absent flagged | **75%** | 39 of 52 | 45 of 60 |

**The run**, once per file: `qwen4_locate_gpu.rs`, the cuts in place of the
served ones for that load alone, on code that carries GitHub #1025's fix,
under the server's default reuse.

**The rule**, per file and per route: every floor held, the cut is served, and
`model.locate_log_cut` or `model.locate_folded_log_cut` still moves it. One
missed, that route keeps the cut it serves today, and no other cut is tried.
The uncensored NVFP4 file's folded logs, which share the standard file's cut,
are checked once on the same questions and floors, the loaded file's content
hash on record, and move only if they hold them; the uncensored trellis file
serves no log.

## Evidence

None yet: the run follows this registration.

## Finding

Not run yet.

## Implications

None yet.

## Limits and unknowns

- Synthetic logs only, of the same makers as the calibration's.
- Each cut rests on one calibration question.

## Follow-ups

- The run.
