# Qwen4-35B-A3B's trellis records with `found` read apart hold the bars written for that file, on both trellis files, and are served

- Kind: experiment
- Status: current
- Observed: 2026-12-24
- Last verified: 2026-12-24
- Scope: `/v1/decide` `locate` over records on Qwen4-35B-A3B's served trellis file and its uncensored file, RTX 5090: the pick by the plain
    labelled `choice` the files already served, `found` read by that `choice` asked again under `hidden`; fresh
    questions through the endpoint, the server's default reuse
- Topic: decide-locate
- Related: [GitHub #1028](https://github.com/gpillon/ignis/issues/1028); its first measurement, under the NVFP4
    file's floors, [a miss](2026-12-24-qwen4-35b-a3b-trellis-records-with-found-read-apart.md); the arm,
    [GitHub #1022's finding](2026-12-23-qwen4-35b-a3b-nvfp4-records-picked-by-the-plain-choice.md); the test,
    `crates/server/tests/qwen4_locate_gpu.rs`
- Superseded by: none
- Summary: RTX 5090, fresh questions, default reuse: trellis records with found read apart (cut 0.003028) flag 92/96 absent, keep 662/671 right picks, 177/192 long arrays right; uncensored 77/96, 682/683, 185/192: every bar held, served.

## Question

GitHub #1028 asked whether the trellis file's records can carry a `found`
read apart from the pick, as the NVFP4 file's do, and held it to the NVFP4
file's floors: a miss. One of those floors, the short arrays right, is held
by the trellis file's picks alone by none (128 of 133), so it judged the pick,
which is served already, and allowed `found` no error at all; and 24 absent
questions cannot tell a rate of 80% from one of 90%. The owner reopened the
question. Does `found`, judged by what it adds to the picks, hold bars written
for this file?

### What is registered (committed before any run on these questions, never moved after)

**The arm and its cut** are the first measurement's, unchanged:
`FoundRule::UndeterminedApart` on the route the trellis file serves, cut
**0.003027506314926154**, chosen on GitHub #1019's calibration of the file.
Nothing chooses a cut again.

**Known before the run**: the bars were written after the first measurement,
whose answers read under them give 20 of 24 absent flagged (83%), 214 of 219
right picks kept over short and long arrays together (97.7%), and 90 of 96
long arrays right. They are a reason to ask again, not a result: this verdict
is read on questions nobody has read.

**The fresh questions**, `tools/locate-sets/qwen4_fresh_set.py --kinds
trellis-records-found`, seeds no study and no test used, kept as
`crates/server/tests/fixtures/locate/qwen4-trellis-records-found.json.gz`, its
JSON's sha256
`84934e1201e9b2bab1ca9fe94943e2976e83ed63fb21e4417302cddf7243cc3f`: 500
present short states (seed 20261252, 600 states, the 100 absent not asked),
and 24 arrays, four rounds of one of 1,000 and one of 3,300 records of each
of the three kinds, four targets and two absent values each (seed 20261253):
192 present and 96 absent questions.

**The bars** (`crates/server/tests/support/locate_floors.rs`,
`TRELLIS_RECORDS`):

| Bar | Rate | On this set |
|---|---|---|
| absent questions flagged: no segment named | 75% | 72 of 96 |
| `found` kept, of the right picks, short and long arrays together | 95% | of the picks |
| long arrays right: the pick names a target and a segment is named | 90% | 173 of 192 |

The pick's own floors, the short states right by the pick alone at 44/46 among
them, are no part of this verdict: their figures are reported beside it, read
from the same answers.

**The run**, once: `qwen4_locate_gpu.rs`'s trellis test on the whole set,
records alone (`IGNIS_QWEN4_LOCATE_KINDS=records`), the arm in place of the
records route for that load alone, under the server's defaults.

**The time the second request adds**, no part of the verdict: one short leg
more asks the first two rounds of arrays and the first 200 short states of the
same set by the route as served today (`IGNIS_QWEN4_LOCATE_AS_SERVED=1`,
`IGNIS_QWEN4_LOCATE_RECORDS=2,200`), each request's seconds against the arm's
on the same state.

**The rule.** Every bar held, the trellis file serves records with this
`found` by default, `model.locate_records_cut` moving its cut. The uncensored
trellis file serves it only if one run of the same questions at the same cut
holds the same bars, its content hash on record; otherwise it stays with no
`found`. One bar missed, nothing is served and no other cut is tried.

## Evidence

**The runs** (2026-12-24, RTX 5090, each under the GPU lock, once, on commit
7d04a5cb8's test binary, contexts of 1,048,576; each bar's hits and, in
brackets, the questions it held by):

| File | Absent flagged | `found` kept, short and long | Long arrays right | Verdict | Time |
|---|---|---|---|---|---|
| trellis | 92/96 (+20) | 662/671 (+24) | 177/192 (+4) | **every bar held** | 546 s |
| uncensored trellis, the standard file's cut | 77/96 (+5) | 682/683 (+33) | 185/192 (+12) | **every bar held** | 572 s |

Every heads reading and every second request, 788 of each a file, claimed its
kept prompt. The loads' content hashes are `c6e64547...` and, for the
uncensored file,
`c05fa615d8e360ac80ba7a65f489ce5c6eea96f8e9f494e90633f409f834654e`, its key in
the calibration table; it was hard-linked in the worktree under the standard
file's name, the link removed after.

**Beside the verdict**, the picks alone, read from the same answers:

| File | Long arrays, the pick | Short states, the pick (44/46 is 479 of 500) | Short states right, the pick named |
|---|---|---|---|
| trellis | 180/192 | 491/500 (+12) | 485/500 (+6) |
| uncensored trellis | 185/192 | 498/500 (+19) | 497/500 (+18) |

**The time the second request adds**: 0.10 s a question. Over the first two
rounds of arrays and the first 200 short states, 344 questions in 212
requests, the arm took 245.4 s and the route as served 210.5 s:

| Questions | With `found` | The pick alone | Added, a question |
|---|---|---|---|
| 200 short states, one a request | 125.6 s | 111.5 s | 0.07 s |
| 72 over arrays of 1,000 records, twelve a request | 37.3 s | 28.9 s | 0.12 s |
| 72 over arrays of 3,300 records, twelve a request | 82.5 s | 70.1 s | 0.17 s |

The two loads picked the same record on all 344 questions.

The logs are `.scratch/1028b/leg1-trellis.log`, `leg2-as-served.log` and
`leg3-uncensored-trellis.log`, each answer beside them in
`answers-trellis.jsonl`, `answers-trellis-as-served.jsonl` and
`answers-uncensored-trellis.jsonl` (`.scratch/1028b/time.py` reads the times).

## Finding

Observed:

- **Every bar holds on the trellis file**, the narrowest the long arrays right
  (177 of 192, by 4), of which the picks alone miss 12 and `found` takes 3
  more.
- **The same questions at the same cut hold every bar on the uncensored
  trellis file**, which flags fewer absent questions (77 of 96) and rejects one
  right pick of 683.
- **The pick's short-state floor, held by none on the first set, holds by 12**
  on this one with the pick alone.
- On this set the trellis file's `found` flags 96% of the absent questions, at
  the cut that flagged 20 of 24 on the first set and 19 of 24 in GitHub #1019's.

Inferred: the first measurement's miss came from the floors it was held to
and the size of its set as much as from the signal; its 20 of 24 and this
run's 92 of 96 are what one rate near 90% can give.

## Implications

- Both trellis files serve records with this `found` by default, cut 0.003028,
  which `model.locate_records_cut` moves; at 0 every pick is named, as before.
- A load with no retained slot refuses records (`locate_kind_unserved`), and a
  question whose second request finds the first's records gone is refused
  (`locate_prefix_lost`), as on the NVFP4 file.
- The GPU test holds the trellis file's records to these bars on the first
  part of this set, and beside them its short states' picks to 44/46: a
  regression floor, no part of this verdict
  ([GitHub #1033's finding](2026-12-24-qwen4-35b-a3b-records-floors-held-by-a-margin.md)).
  This set has given its verdict and gives no other.

## Limits and unknowns

- Synthetic records only, one run a file.
- The bars were written after the first measurement's answers were known (the
  registration says what they gave).
- The uncensored file names a record for one absent question in five.
- The time is one leg against another on one load each.

## Follow-ups

None.
