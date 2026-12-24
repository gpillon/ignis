# Qwen4-35B-A3B's trellis records with `found` read apart, under bars written for that file

- Kind: experiment
- Status: current
- Observed: 2026-12-24
- Last verified: 2026-12-24
- Scope: `/v1/decide` `locate` over records on Qwen4-35B-A3B's served trellis file, RTX 5090: the pick by the plain
    labelled `choice` the file serves today, `found` read by that `choice` asked again under `hidden`; fresh
    questions through the endpoint, the server's default reuse
- Topic: decide-locate
- Related: [GitHub #1028](https://github.com/gpillon/ignis/issues/1028); its first measurement, under the NVFP4
    file's floors, [a miss](2026-12-24-qwen4-35b-a3b-trellis-records-with-found-read-apart.md); the arm,
    [GitHub #1022's finding](2026-12-23-qwen4-35b-a3b-nvfp4-records-picked-by-the-plain-choice.md); the test,
    `crates/server/tests/qwen4_locate_gpu.rs`
- Superseded by: none
- Summary: Registered, not run yet: the trellis file's records with found read apart (cut 0.003028) against 75% of 96 absent questions flagged, 95% of right picks kept, 90% of long arrays right.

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
