# Qwen4-35B-A3B's NVFP4 records picked by the plain `choice`, `found` read apart: a second arm holds every floor on fresh questions and is served

- Kind: experiment
- Status: corrected
- Observed: 2026-12-23
- Last verified: 2026-12-24
- Scope: `/v1/decide` `locate` over records on Qwen4-35B-A3B's served NVFP4 file and its uncensored file, RTX
    5090: the shortlist GitHub #1012 serves, its last step picked by the plain labelled `choice` and `found` read
    by that `choice` asked again under `hidden`; fresh questions through the endpoint, the server's default reuse
- Topic: decide-locate
- Related: [GitHub #1022](https://github.com/gpillon/ignis/issues/1022) (spec
    [#1017](https://github.com/gpillon/ignis/issues/1017)); the miss it answers,
    [GitHub #1012's finding](2026-12-23-qwen4-35b-a3b-served-locate-on-fresh-questions.md); the study whose
    calibration chose its cut, [GitHub #1019's finding](2026-12-23-qwen4-35b-a3b-locate-with-a-found-rule-measured-on-it.md);
    the same floors on a larger set, where the short arrays sit at theirs,
    [GitHub #1033's finding](2026-12-24-qwen4-35b-a3b-records-floors-held-by-a-margin.md); the test,
    `crates/server/tests/qwen4_locate_gpu.rs`
- Superseded by: none
- Corrected by: [GitHub #1025's finding](2026-12-24-a-requests-own-questions-took-each-others-kept-prompts.md)
- Summary: RTX 5090, fresh questions, default reuse: NVFP4 records picked by the plain choice, found read apart (cut 0.11007), hold every floor: 90/96 right, then 92/96 with each second request on its kept prompt; the uncensored file 90/96 both times.

## Question

GitHub #1012 served a `locate` over records on the NVFP4 file by the
shortlist with `found` by the undetermined option: one `choice` asked under
`hidden`, its pick among the declared options and `found` one minus the
undetermined option's share. On fresh questions through the endpoint it
missed two floors by one question each (right 43 of 48 against 44, short
states 64 of 67 against 65) while its `found` held every question (43 of 43
kept, 24 of 24 absent flagged), and the file's records were refused. Every
wrong pick was made by that `choice`, which carries the undetermined option
in its prompt; the trellis file's records, picked by the plain `choice`,
picked 66 of the same 67 short states.

Does a last step whose pick comes from the plain labelled `choice`, as on the
trellis file, with `found` read apart from it by the same `choice` asked once
more under `hidden`, hold GitHub #1012's floors on fresh records questions?

### What is registered (committed before the first run, never moved after)

**The arm.** The NVFP4 file's records route as GitHub #1012 serves it -- the
heads GitHub #992 chose, the end and sum readings standardized and summed
(the narrowing GitHub #1019 chose for records), the first 16 records over one
window, to 3,300 records, the retained-slot rules of a route measured only
over its baseline's prefix -- with its last step in two requests over the
same labelled text: the plain labelled `choice` over the 16, no undetermined
option, whose pick names the segment and whose shares are the ranking's, the
pointers' and the confidence; then the same `choice` asked once more with the
undetermined option under `hidden` (its default wording), after it and
claiming its prompt, `found` being one minus that option's share. A segment
is named where `found` is at or above the cut. One prefill more than GitHub
#1012's arm, of the 16 records' labelled text. In code:
`FoundRule::UndeterminedApart` (`crates/core/src/locate.rs`), asked and read
in `crates/server/src/decide/shortlist.rs`.

**The cut**, chosen on GitHub #1019's calibration and on nothing else: the
`shortlist/read` records questions it asked of the NVFP4 file (Q4cal, Q4fresh
and Q4J: 182 present, 38 absent). #1019 asked every one of them both requests
(its `pick` and `undetermined` candidates read them), so the arm's rows are
read from its results (`.scratch/1019/work/nvfp4/results-cal.json`) with no
request asked: the plain `choice`'s pick, the hidden `choice`'s `found`. The
cut is chosen as #1019 chose every candidate's (`found_rules.choose_cut`,
through `found_rules.apart_cut`): the smallest that flags the absent
questions at 90%, halfway to the next value above. It is
**0.11007376298083899**, #1019's cut for its `undetermined` candidate to the
last digit: the absent questions' `found` is the same request's under both
arms, and on these questions the plain and the hidden `choice` pick a target
on the same 172, so the next value above, a right pick's, is the same too.
On those questions it
keeps 171 of 182 right (the plain pick names a target on 172) and flags 35 of
38 absent, the figures of #1019's arm
(`python tools/locate-sets/records_apart.py`, its output in the worktree's
`.scratch/1022/chosen-nvfp4.json`).

**The fresh questions**, made by `tools/locate-sets/qwen4_fresh_set.py
--kinds records` with seeds no study and no test used (not #1019's 20261227
to 20261232, not #1012's 20261240 to 20261245, not #1021's 20261223), kept as
`crates/server/tests/fixtures/locate/qwen4-records-fresh.json.gz`, its JSON's
sha256 `b2b9e6235ff168c61051c4095fd7f2dd2f2fe62d0d10698353125a28ef6bf32f`:

| Set | Maker and seed | Questions |
|---|---|---|
| short | `records.generate` as `generate.py` seeds it, seed 20261246, 160 states | 133 present (the 27 absent are not asked, as GitHub #1012's were not) |
| records | `zd_records.build`, seed 20261247: arrays of 1,000 and 3,300 records of each of three kinds, eight targets and two absent values each | 96 present, 24 absent |

At least #1019's records sets (96 present and 24 absent, against the bars'
90 and 18), and twice #1012's short records, so that one question weighs
less on a floor.

**The floors**, exactly those #1012's GPU test holds for records, as
proportions, each judged on at least 10 questions
(`qwen4_locate_gpu.rs`'s `Tally`, held by its test
`a_floor_holds_at_its_rate_rounded_up_and_says_by_how_many`):

| Floor | Questions | Rate | On this set |
|---|---|---|---|
| right: the pick names a target and a segment is named | long present | 90% | 87 of 96 |
| short states right | short present | 44/46 | 128 of 133 |
| `found` kept: a segment named | long present whose pick names a target | 95% | of the picks |
| absent flagged: no segment named | long absent | 90% | 22 of 24 |

(Moved 2026-12-24, in spec #1017's review of GitHub #1022, the rule
unchanged: `Tally` and the floors are
`crates/server/tests/support/locate_floors.rs`'s, which the GPU test reads,
and their test is the CPU suite's `locate_floors.rs`, where CI runs it.)

**The run**, once, on the code of the commit that registers this:
`qwen4_locate_gpu.rs`'s
`the_nvfp4_files_records_picked_by_the_plain_choice_hold_the_floors_on_their_own_fresh_questions`,
the NVFP4 file loaded as `main` loads it under `--profile rtx5090` with the
server's default reuse (the host's retained slots on), its records route
replaced by the arm for that load alone, every question of one state in one
request through `/v1/decide`. A question's time is the route's wall time over
its questions, beside #1012's run 2 of the arm it served (80 s for 139
questions).

**The rule.** The arm passes where every floor holds. Passing, the NVFP4
file serves its records by it, the cut its calibrated value and
`model.locate_records_cut` moving it. The uncensored NVFP4 file is checked
only after a pass, with the standard file's arm and cut, on the same fresh
questions and floors (as #1019 checked the uncensored files on their standard
files' sets), through the same test on that file, and serves records only if
every floor holds there. Missing, nothing a caller sees changes and no third
arm is tried.

## Evidence

- **The run** (2026-12-23, RTX 5090 shared with the pointing study, each leg
  under the GPU lock, on the registering commit's test binary): each file
  loaded in 17 to 19 s with eight retained host slots, then the arm on the
  fresh questions, each floor's hits over its questions and (in brackets)
  the questions it held by:

  | File | Route | Right | Short states right | `found` kept | Absent flagged | Time |
  |---|---|---|---|---|---|---|
  | NVFP4 | records, the plain `choice`'s pick, `found` apart (cut 0.11007) | 90/96 (+3) | 129/133 (+1) | 90/92 (+2) | 23/24 (+1) | 155 s |
  | uncensored NVFP4, the standard file's cut | the same | 90/96 (+3) | 130/133 (+2) | 90/92 (+2) | 22/24 (+0) | 149 s |

  On the NVFP4 file 155 s for 253 questions, 0.61 s a question, every
  question of a state in one request; GitHub #1012's run 2 of the arm it
  served took 80 s for 139 questions on the same file (0.58 s a question),
  one prefill fewer in each last step, on its own fresh questions. The
  uncensored file's leg ran the same
  test binary with `IGNIS_QWEN4_NVFP4_DIR` naming a directory where that
  file was hard-linked under the standard file's name (the test reads that
  name; the load looks its calibration up by content hash), the link removed
  after. The logs: `.scratch/1022/leg1-nvfp4.log` and
  `.scratch/1022/leg2-uncensored-nvfp4.log` in the worktree; the second
  prints no content hash, so it does not show which file was loaded.
- **The uncensored file's check, run again** (2026-12-24, spec #1017's
  review, the served test on commit 3acb544cf asking records alone,
  `IGNIS_QWEN4_LOCATE_KINDS=records`, through the same kind of hard link in
  the worktree's `.scratch/1022/`, removed after): the load read content
  hash `6aa9216c2da81ea13c1968c930b62f18819351aba7be4aa8ff7da394a200453f`,
  the uncensored NVFP4 file's key in the calibration table, and the link's
  other name was `qwen4_35b_a3b_abliterated_nvfp4.ignis`
  (`fsutil hardlink list`, in the log). Its records answered as the first
  leg's: 90/96 right, 130/133 short arrays, 90/92 kept, 22/24 absent
  flagged, in 167 s (`.scratch/1022/review-leg3-uncensored-nvfp4.log`).
- **Served** (2026-12-24, the serving commit's GPU test, the NVFP4 file, no
  override): its records answer the same on the same set, 90/96, 129/133,
  90/92 and 23/24 in 154 s, beside its logs on GitHub #1012's set as that
  check read them (24/24, 66/67, 24/24, 16/24, 10/12 read whole; 29/30,
  66/67, 29/30, 24/30, 13/15 folded); 337 s for the file
  (`.scratch/1022/leg3-final-nvfp4.log`). Again in the review, on commit
  3acb544cf, content hash `a090c014...`: the same figures, records in 168 s,
  373 s for the file (`.scratch/1022/review-leg2-nvfp4.log`).

## Finding

(Corrected 2026-12-24,
[GitHub #1025's finding](2026-12-24-a-requests-own-questions-took-each-others-kept-prompts.md):
the figures above and in this section were read with 108 of the NVFP4 file's
253 second requests reading their whole prompt instead of the records the
first had kept: counted on a later run with the same figures, not on these.
A `found` here, and so "90 of them" kept and the segments named, comes from
both kinds of read; the picks are the first request's, which follows none.
Read again
with all 253 on their kept prompt: 92/96 right, 129/133 short arrays, 92/92
kept, 23/24 absent flagged, on a load of another context, a difference no
larger than one run against another can give. The uncensored file, read again
in [GitHub #1029's runs](2026-12-24-qwen4-35b-a3b-logs-found-cut-that-keeps-every-right-pick.md):
90/96, 130/133, 90/92 and 22/24, all 253 claimed.)

Observed, by the floors registered before the run:

- **The arm passes on the NVFP4 file**: every floor holds, the narrowest
  the short arrays (129 of 133, held by 1); 92 of 96 picks name the target
  and `found` keeps 90 of them, while 23 of 24 absent questions name no
  record. GitHub #1012's arm missed on its own fresh set by one question on
  two floors (43 of 48 right, 64 of 67 short arrays), its `found` holding.
- **The same check passes on the uncensored NVFP4 file** at the standard
  file's cut: 90 of 96 right, 130 of 133 short arrays, 22 of 24 absent
  flagged (held by none, as the NVFP4 file's absent records were in GitHub
  #1019's study).
- **A question took 0.61 s** on this set, the second request of each last
  step claiming the first's labelled text. (Corrected 2026-12-24, GitHub
  #1025: 108 of the 253 did not claim it.)

Inferred, not measured here: the undetermined option in the prompt of the
`choice` that picks moves a few picks off the target on this file, as GitHub
#1012's misses suggested; read apart, the option still flags the absent
records it flagged. The second request's cost is not measured: 0.61 s
against GitHub #1012's 0.58 s compares unlike runs -- 20 questions over each
array here against 12, so each array's heads reading is shared by more of
them, twice the short states, which are quick, and a card another run shared
-- so the 6% between them is no price of the second request, and leans low.

## Implications

- The NVFP4 file serves records by this arm from GitHub #1022, to 3,300
  records, its cut 0.1101 (`model.locate_records_cut` moves it), with the
  retained-slot rules of the trellis file's records (refused on a load that
  keeps no retained slot, `locate_prefix_lost` where a question finds its
  baseline's prefix gone, and, from GitHub #1025, where its second request
  finds the first's records gone); the uncensored NVFP4 file serves them too, on its
  standard file's arm and cut. The GPU test holds the NVFP4 file's records on
  this set, its logs on GitHub #1012's.
- The trellis file's records, served with no `found`, and every other route
  stay as they were.

## Limits and unknowns

- Synthetic records only, as #1012's and #1019's.
- The cut comes from #1019's calibration, whose absent questions are the same
  requests under both arms: it did not have to be chosen again, and was not.
- One fresh set per file; the uncensored file read the standard file's set,
  as #1019's uncensored checks did, and its absent floor held by none.
- A second request that finds the first's labelled records no longer kept
  (their retained host slot given up meanwhile) reads its whole prompt, its
  last chunk's keys read exact where a claimed prefix's come through the KV
  codec, so its `found`, and whether a segment is named, can change and not
  only its time, the pick being the first request's; nothing refuses such a
  question as `locate_prefix_lost` refuses a heads reading, and the run did
  not record how many second requests claimed.
  Corrected 2026-12-24
  ([GitHub #1025's finding](2026-12-24-a-requests-own-questions-took-each-others-kept-prompts.md)):
  under the same defaults, on the same set and with the same figures, 145 of
  the 253 second requests claimed and 108 read their whole prompt. Since that
  finding's change a second request that finds the records gone is refused,
  `locate_prefix_lost`; asked again on this set, none of the 253 was.

## Follow-ups

- No GPU test holds the uncensored NVFP4 file's records, as none holds the
  uncensored files' other routes: no machine path names those files.
