# The served records floors of Qwen4-35B-A3B's `locate` on larger fresh sets, and the smallest part of each that holds them by a margin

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
- Summary: Registered, not run yet: 788 fresh records questions a file, and the smallest part of each set at which every served records floor holds by 3 answers.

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
