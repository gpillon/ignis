# Qwen4-35B-A3B's logs with the `found` cut that keeps every right calibration pick flag 86% to 98% of removed targets, served

- Kind: experiment
- Status: current
- Observed: 2026-12-24
- Last verified: 2026-12-24
- Scope: `/v1/decide` `locate` over logs, read whole and folded, on Qwen4-35B-A3B's served trellis and NVFP4 files
    and its uncensored NVFP4 file, RTX 5090: each route's `found` rule as it is, its cut moved; fresh questions through the endpoint, the server's
    default reuse
- Topic: decide-locate
- Related: [GitHub #1029](https://github.com/gpillon/ignis/issues/1029); the study whose rules and calibration these
    are, [GitHub #1019's finding](2026-12-23-qwen4-35b-a3b-locate-with-a-found-rule-measured-on-it.md); the test,
    `crates/server/tests/qwen4_locate_gpu.rs`
- Superseded by: none
- Summary: RTX 5090, fresh logs, default reuse: the cut keeping every right calibration pick flags 205/208 absent (trellis), 201/208 (NVFP4) read whole, 219/240 and 205/240 folded, no right pick lost; uncensored NVFP4 folded 208/240, losing 2 of 178.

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

**The runs** (2026-12-24, RTX 5090, each under the GPU lock, once, on commit
6921cd1ca's test binary, contexts of 1,048,576; each floor's hits and, in
brackets, the questions it held by):

| File | Route | Right | Short states right | `found` kept | Removed flagged | Written absent flagged | Time |
|---|---|---|---|---|---|---|---|
| trellis | read whole | 155/156 (+22) | 67/67 (+6) | 155/155 (+7) | 153/156 (+28) | 52/52 (+13) | 482 s |
| trellis | folded | 180/180 (+27) | 67/67 (+6) | 180/180 (+9) | 162/180 (+18) | 57/60 (+12) | 314 s |
| NVFP4 | read whole | 154/156 (+21) | 67/67 (+6) | 154/154 (+7) | 150/156 (+25) | 51/52 (+12) | 398 s |
| NVFP4 | folded | 180/180 (+27) | 67/67 (+6) | 180/180 (+9) | 154/180 (+10) | 51/60 (+6) | 264 s |
| uncensored NVFP4 | folded | 176/180 (+23) | 67/67 (+6) | 176/178 (+6) | 158/180 (+14) | 50/60 (+5) | 283 s |

Every heads reading and every yes/no on a pick claimed its kept prompt (none
lost). The loads' content hashes are `c6e64547...`, `a090c014...` and, for the
uncensored file, `6aa9216c2da81ea13c1968c930b62f18819351aba7be4aa8ff7da394a200453f`,
its key in the calibration table; it was hard-linked in the worktree under the
standard file's name, the link removed after.

**The same answers at the cuts served before**, so on the same questions
(`python tools/locate-sets/answers_at_cuts.py <answers> --kind log
--compression <none|template_fold> <cuts>` over the answers files below, the
cuts of the registration's table): the right picks kept are the same but for the
uncensored file's, and the absent questions flagged, removed and written:

| File | Route | Cut before | New cut |
|---|---|---|---|
| trellis | read whole | 105/156, 37/52 | 153/156, 52/52 |
| trellis | folded | 143/180, 48/60 | 162/180, 57/60 |
| NVFP4 | read whole | 108/156, 35/52 | 150/156, 51/52 |
| NVFP4 | folded | 135/180, 47/60 | 154/180, 51/60 |
| uncensored NVFP4 | folded, 178 of 178 kept before, 176 after | 135/180, 46/60 | 158/180, 50/60 |

**Records in the same runs**: the NVFP4 file's, whose second requests GitHub
#1025's change touched, on GitHub #1022's set: 92/96 right, 129/133 short
arrays, 92/92 kept, 23/24 absent flagged, the figures of that change's own
run. The uncensored NVFP4 file's, read for the first time since it: 90/96,
130/133, 90/92 and 22/24, GitHub #1022's figures. All 253 second requests of
each claimed the records the first had kept.

The logs are `.scratch/1029/leg1-trellis.log`, `leg2-nvfp4.log` and
`leg3-uncensored-nvfp4.log`, each answer beside them in
`leg1-answers-trellis.jsonl`, `answers-nvfp4.jsonl` and
`answers-uncensored-nvfp4.jsonl`.

**The same answers over the regression logs**: from these runs on, the GPU
test asks the set's short logs and its first 20 long ones in the file's order
(thirteen of 3,000 lines, seven of 10,500), at the same floors, unless
`IGNIS_QWEN4_LOCATE_ALL_LOGS=1` asks the whole set. The number was chosen on
these saved answers, the smallest at which every log floor holds by at least
3, so this is a regression check and no measurement: the measurement is the
whole set's run above. It takes about 1,150 s for the file's tests against
about 1,760 s, both sums of parts and never one run. What that test is
expected to read (`answers_at_cuts.py --first-logs 20`):

| File | Route | Right | Short states right | `found` kept | Removed flagged | Written absent flagged |
|---|---|---|---|---|---|---|
| trellis | read whole | 120/120 (+18) | 67/67 (+6) | 120/120 (+6) | 118/120 (+22) | 40/40 (+10) |
| trellis | folded | 120/120 (+18) | 67/67 (+6) | 120/120 (+6) | 107/120 (+11) | 38/40 (+8) |
| NVFP4 | read whole | 120/120 (+18) | 67/67 (+6) | 120/120 (+6) | 116/120 (+20) | 39/40 (+9) |
| NVFP4 | folded | 120/120 (+18) | 67/67 (+6) | 120/120 (+6) | 100/120 (+4) | 34/40 (+4) |
| uncensored NVFP4 | folded | 116/120 (+14) | 67/67 (+6) | 116/118 (+3) | 104/120 (+8) | 34/40 (+4) |

## Finding

Observed:

- **Every floor holds on both standard files, read whole and folded, and on
  the uncensored NVFP4 file's folded logs**, the narrowest the written-absent
  folded questions (51 and 50 of 60, held by 6 and 5).
- **The new cuts lose no right pick on the standard files** on these
  questions, and 2 of 178 on the uncensored one.
- Read on the same answers, they leave 3 absent questions of 208 named where
  the cuts before left 66 (trellis, read whole), 7 for 65 (NVFP4, read
  whole), 21 for 49 (trellis, folded) and 35 for 58 (NVFP4, folded).

Inferred: the weak `found` GitHub #1019 reported on logs came from the cut's
target rates, not from the signal.

## Implications

- The cuts are served: 0.9929 and 0.3924 on the trellis file, 0.9991 and
  0.1966 on the NVFP4 file, read whole and folded, and 0.1966 on the
  uncensored NVFP4 file's folded logs. No request is added.
  `model.locate_log_cut` and `model.locate_folded_log_cut` move them.
- **A load that keeps no retained slot serves logs at the cuts before**
  (0.002995 and 0.02763 on the trellis file, 0.01173 and 0.01537 on the NVFP4
  file, 0.01537 on the uncensored one's folded logs): there every question
  reads its whole prompt, which gives another `found`, and [GitHub #1012's
  first run](2026-12-23-qwen4-35b-a3b-served-locate-on-fresh-questions.md)
  held the standard files' logs so at those cuts alone. A field set by the
  user is the cut on either load.
- The served GPU test holds the regression logs above at these floors. This
  set has given its verdict and gives no other.

## Limits and unknowns

- Synthetic logs only, of the same makers and events as the calibration's; a
  real log's right lines may read a lower `found`.
- **Read whole, the cuts are close to 1 and fragile.** A right pick is not
  named once the undetermined option takes 0.71% on the trellis file, 0.085%
  on the NVFP4 file. The lowest right pick of this run read 0.99957 on the
  NVFP4 file, 0.0004 over its cut (0.99915), and 0.9990 on the trellis file,
  0.006 over (0.99293). The same policy lost 2 of 132 right picks (trellis)
  and 1 of 131 (NVFP4) on GitHub #1019's fresh set.
- **The same question can read another `found`, and a right answer lose its
  own.** Read whole, `found` comes from the question's first `choice`, which
  reads its candidates whole or over a kept prompt by whether an earlier
  request left one: counted by no metric, and no request is refused for it.
  [GitHub #1025's finding](2026-12-24-a-requests-own-questions-took-each-others-kept-prompts.md)
  saw a pick's share go from 0.99997 to 0.9796 between two asks of one
  records question on the NVFP4 file (not a `found`, and no log): a move of
  that size crosses both read-whole cuts.
- Lowering `model.locate_log_cut` or `model.locate_folded_log_cut` to the cut
  before restores the old behaviour: more right lines named, and more absent
  questions too.
- Each cut rests on one calibration question.
- With the retained slots on, a log question whose baseline's prefix is gone
  is still answered from its whole prompt, at these cuts, which were not read
  there: every reading of these runs claimed its prefix.
- The uncensored NVFP4 file's folded logs were read on no load without
  retained slots, at any cut: there it keeps the one it served.
- The GPU test's regression logs hold no folded log of 30,000 lines.
- The uncensored file read the standard file's questions and cut.

## Follow-ups

- The cuts on real logs.
