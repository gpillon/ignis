# Qwen4-35B-A3B's served `locate` on fresh questions: each kind its study passed, through the endpoint, held to the study's floors

- Kind: experiment
- Status: corrected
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
- Corrected by: [the NVFP4 records' second arm](2026-12-23-qwen4-35b-a3b-nvfp4-records-picked-by-the-plain-choice.md), [the logs' higher cuts](2026-12-24-qwen4-35b-a3b-logs-found-cut-that-keeps-every-right-pick.md)
- Summary: RTX 5090, fresh questions, default reuse: logs hold every floor on both files (since at higher cuts, but with no retained slot), trellis records too; NVFP4 records missed by one, then held by a second arm, the plain choice picking.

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

- **Run 2** (2026-12-23, RTX 5090, the server's default reuse, run 2's set):

  | File | Route | Right | Short states right | `found` kept | Absent flagged | Time |
  |---|---|---|---|---|---|---|
  | trellis | log read whole (undetermined, 0.002995) | 24/24 (+3) | 66/67 (+5) | 24/24 (+1) | removed 17/24 (+2), written 10/12 (+2) | 105 s |
  | trellis | log folded (yes/no on the pick, 0.02763) | 30/30 (+4) | 67/67 (+6) | 30/30 (+1) | removed 22/30 (+4), written 14/15 (+4) | 80 s |
  | trellis | records (no `found`) | 45/48 (+1) | 66/67 (+1) | -- | -- (24 of 24 absent named a record) | 86 s |
  | NVFP4 | log read whole (undetermined, 0.01173) | 24/24 (+3) | 66/67 (+5) | 24/24 (+1) | removed 16/24 (+1), written 10/12 (+2) | 96 s |
  | NVFP4 | log folded (undetermined, 0.01537) | 29/30 (+3) | 66/67 (+5) | 29/30 (+0) | removed 24/30 (+6), written 13/15 (+3) | 77 s |
  | NVFP4 | records (undetermined, 0.1101) | **43/48 (-1) miss** | **64/67 (-1) miss** | 43/43 (+2) | 24/24 (+2) | 80 s |

  Loads 15 and 17 s; 287 and 271 s in all.

- **The maker, tracked after the runs** (spec #1017's review): the script
  the registration names moved to `tools/locate-sets/qwen4_fresh_set.py`,
  which made again with run 2's seeds gives the committed fixture's states
  and questions byte for byte (checked 2026-12-23). The fixture's `made_by`
  now names it, and that string alone changed its JSON's sha256, to
  `33b1a9eb993927139067d4f406620e5b35a137e8d09b377e43a7dcc4bb1e4aa7`: the
  set read is the registered one.

## Finding

Observed, by the floors registered before each run:

- **Logs pass on both files, read whole and folded, in both runs.** Every
  present log named its line (one folded NVFP4 question excepted in run 2,
  whose pick was right and its `found` under the cut), and the absent ones
  were flagged above the 27B's rates, the narrowest margin the NVFP4 file's
  removed lines read whole (16 of 24, held by 1, in both runs).
- **The trellis file's records, served with no `found`, pass in run 2**
  (45 of 48, short states 66 of 67) and missed in run 1 on short states by
  one (64 of 67). As registered, every absent record question named a
  record.
- **The NVFP4 file's records miss in both runs.** Run 2: 43 of 48 right
  against 44, short states 64 of 67 against 65; every right pick kept its
  segment (43 of 43) and every absent question was flagged (24 of 24): the
  misses are picks. GitHub #1019 passed them at 90 of 96 and 65 of 67 (held
  by 3 and by 0).
- **With the host's retained slots off** (run 1) each question read its whole
  prompt: three to four times slower on the logs read whole (410 s against
  105 s on the same route), and the records missed more (the NVFP4 file 41 of
  48 and 61 of 67). Inferred: the heads read over a whole prompt rank
  differently from over the baseline's prefix, as GitHub #1019's check of the
  shared prefix saw on per-head winners.

What looked worth another look, observed: the NVFP4 records' wrong picks
come from the last `choice` asked under the undetermined option, which adds
an option to the prompt; the trellis file's records, asked the plain
`choice`, picked right on 66 of the same 67 short states.

## Implications

- Logs on both files and records on the trellis file hold on fresh questions
  through the endpoint, at the server's default reuse.
  Corrected 2026-12-24 ([the logs' higher cuts](2026-12-24-qwen4-35b-a3b-logs-found-cut-that-keeps-every-right-pick.md),
  GitHub #1029): with retained slots, the default, logs are served at higher
  cuts than those in the tables above, held on fresh questions of their own at
  higher absent floors. A load that keeps no retained slot still serves them
  at the cuts above, the ones run 1 read on such a load.
- The NVFP4 file's records missed two floors by one question each: a miss,
  reported to the owner with the spec (GitHub #1017); no floor was moved. By
  the rule that what misses is not served, they are refused on that file
  (`locate_kind_unserved`, naming its logs) from spec #1017's review on,
  although GitHub #1019's study had passed them; its finding is corrected.
  Corrected 2026-12-23 ([the second arm](2026-12-23-qwen4-35b-a3b-nvfp4-records-picked-by-the-plain-choice.md),
  GitHub #1022): picked by the plain `choice`, `found` read apart from it,
  they held every floor on fresh questions of their own and are served so.
- With the host's retained slots off every question reads its whole prompt,
  a reading under which records missed and logs held. From the same review,
  such a load refuses a `locate` over records before any prefill and answers
  logs; and with the slots on, a records question that finds its baseline's
  prefix gone (its slot given up meanwhile, or none free) fails with
  `locate_prefix_lost` rather than answer from its whole prompt.

## Limits and unknowns

- One fresh set per kind, smaller than GitHub #1019's (logs 30 present
  against 156, records 48 against 96): a floor here turns on fewer
  questions, and several of GitHub #1019's held by 0 to 2.
- Synthetic logs and records only; prose is not served.

## Follow-ups

- The NVFP4 file's records: the owner may serve them anyway (one line,
  `records` in its calibration), or ask for a look at the `choice` asked
  under the undetermined option, which made every miss here.
