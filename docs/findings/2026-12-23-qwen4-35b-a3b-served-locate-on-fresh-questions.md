# Qwen4-35B-A3B's served `locate` on fresh questions: each kind its study passed, through the endpoint, held to the study's floors

- Kind: experiment
- Status: current
- Observed: 2026-12-23
- Last verified: 2026-12-23
- Scope: `/v1/decide` `locate` on Qwen4-35B-A3B's served trellis and NVFP4 files, RTX 5090, as GitHub #1012
    serves it (the shortlist, `found` by each kind's chosen rule and cut, one window): logs read whole and folded,
    records; fresh questions no study read, through the route a caller uses
- Topic: decide-locate
- Related: [GitHub #1012](https://github.com/gpillon/ignis/issues/1012) (spec
    [#1017](https://github.com/gpillon/ignis/issues/1017)); the study whose floors and rules these are,
    [GitHub #1019's finding](2026-12-23-qwen4-35b-a3b-locate-with-a-found-rule-measured-on-it.md); the test,
    `crates/server/tests/qwen4_locate_gpu.rs`
- Superseded by: none
- Summary: Registered before its run: the served `locate` on both Qwen4-35B-A3B files, on fresh logs and records, against GitHub #1019's floors; the figures follow the run.

## Question

GitHub #1019 judged the heads' shortlist on its fresh sets through a
harness (the heads' readings dumped, the last requests asked of a server)
and chose, for each kind and file, a `found` rule and cut. GitHub #1012
serves that inside the endpoint: the readout of GitHub #1020, the readings
ported to the server, the rule and cut from the file's calibration. Does the
served route hold the same floors on questions no study read?

### What is registered (committed before the first run, never moved after)

**The questions**, made with the locate sets' tool, seeds no study used
(`.scratch/1012/make_sets.py`, kept as the test's fixture
`crates/server/tests/fixtures/locate/qwen4-fresh.json.gz`, its JSON's
sha256 `0e5ad1b5db69f25c544d7da531c224e106fa0b0bab8e926aa425ef0b6181bb26`):

| Set | Maker and seed | Questions |
|---|---|---|
| short | `logs.generate` and `records.generate` as `generate.py` seeds them, seed 20261240 | 67 present logs, 67 present records (their 13 and 13 absent are not asked) |
| logs | `locate_found.log_hosts`, seed 20261241: two logs of 3,000 lines, two of 10,500, one of 30,000, six asked events each | 30 present, 30 with the target removed, 15 written absent |
| records | `zd_records.build`, seed 20261242: arrays of 1,000 and 3,300 records of each of three kinds, four targets and two absent values each | 48 present, 24 absent |

**What is asked**, for each kind the loaded file's calibration serves, by
its route, every question of one state in one request: a log read whole
over the logs to 10,500 lines and the short logs; a log folded over every
log, to 30,000 lines, and the short logs; records over every array, to
3,300, and the short records.

**The floors**, GitHub #1019's as proportions, each judged on at least 10
questions:

| Floor | Questions | Rate |
|---|---|---|
| right: the pick names a target and a segment is named (`found` at or above its cut, where read) | long present | logs 85%, records 90% |
| short states right | short present | logs 39/43, records 44/46 |
| `found` kept: a segment named | long present whose pick names a target | 95% |
| absent flagged: no segment named | long absent | logs removed 60%, written absent 65%; records 90% |

A route with no `found` (the trellis file's records) is held to the first
two, and names a segment on every question. A floor missed fails the test
and is reported as a miss; nothing is moved.

### Run 2, registered after run 1 and before its own first request

Run 1 (below) loaded each file with the host's retained slots off
(`--reuse-retained-host 0`, copied from the decide GPU test), so every
question over a state read its whole prompt, where the served default and
GitHub #1019's study read each one over the prefix its content-free baseline
keeps. Run 2 asks the same routes on a load with the default reuse, on a new
set made the same way with seeds 20261243 (short), 20261244 (logs) and
20261245 (records), the same sizes, its JSON's sha256
`82a45727c136ae3f30b43fd1db1577e42adf3427d7fd0dc18b8dc9bf2703745e`, held to the
same floors. Run 1's set is not read again.

## Evidence

- **Run 1** (2026-12-23, RTX 5090, the host's retained slots off, every
  question its whole prompt; each floor's hits over its questions, held by in
  brackets):

  | File | Route | Right | Short states right | `found` kept | Absent flagged | Time |
  |---|---|---|---|---|---|---|
  | trellis | log read whole (undetermined, 0.002995) | 24/24 (+3) | 67/67 (+6) | 24/24 (+1) | removed 18/24 (+3), written 10/12 (+2) | 410 s |
  | trellis | log folded (yes/no on the pick, 0.02763) | 30/30 (+4) | 67/67 (+6) | 30/30 (+1) | removed 23/30 (+5), written 12/15 (+2) | 87 s |
  | trellis | records (no `found`) | 45/48 (+1) | **64/67 (-1) miss** | -- | -- (24 of 24 absent named a record) | 358 s |
  | NVFP4 | log read whole (undetermined, 0.01173) | 24/24 (+3) | 67/67 (+6) | 24/24 (+1) | removed 16/24 (+1), written 10/12 (+2) | 329 s |
  | NVFP4 | log folded (undetermined, 0.01537) | 30/30 (+4) | 67/67 (+6) | 30/30 (+1) | removed 26/30 (+8), written 13/15 (+3) | 71 s |
  | NVFP4 | records (undetermined, 0.1101) | **41/48 (-3) miss** | **61/67 (-4) miss** | 41/42 (+1) | 22/24 (+0) | 287 s |

  Loads 15 and 17 s; 869 and 705 s in all.

## Finding

To follow the run.

## Implications

To follow the run.

## Limits and unknowns

- One fresh set per kind, smaller than GitHub #1019's (logs 30 present
  against 156, records 48 against 96): a floor here turns on fewer
  questions, and several of GitHub #1019's held by 0 to 2.
- Synthetic logs and records only; prose is not served.

## Follow-ups

- None registered.
