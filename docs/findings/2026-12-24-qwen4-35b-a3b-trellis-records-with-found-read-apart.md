# Qwen4-35B-A3B's trellis records with `found` read apart from the pick: registered, not yet run

- Kind: experiment
- Status: current
- Observed: 2026-12-24
- Last verified: 2026-12-24
- Scope: `/v1/decide` `locate` over records on Qwen4-35B-A3B's served trellis file, RTX 5090: the pick by the plain
    labelled `choice` the file serves today, `found` read by that `choice` asked again under `hidden`; fresh
    questions through the endpoint, the server's default reuse
- Topic: decide-locate
- Related: [GitHub #1028](https://github.com/gpillon/ignis/issues/1028); the arm on the NVFP4 file,
    [GitHub #1022's finding](2026-12-23-qwen4-35b-a3b-nvfp4-records-picked-by-the-plain-choice.md); the study whose
    calibration chose its cut, [GitHub #1019's finding](2026-12-23-qwen4-35b-a3b-locate-with-a-found-rule-measured-on-it.md);
    the test, `crates/server/tests/qwen4_locate_gpu.rs`
- Superseded by: none
- Summary: Registered before its run: the trellis file's records, picked by the plain choice, `found` read apart at cut 0.003028, held to the NVFP4 records' floors on fresh questions; served only if every floor holds.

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

None yet: the run follows this registration.

## Finding

Not run yet.

## Implications

None yet.

## Limits and unknowns

- Synthetic records only.

## Follow-ups

- The run.
