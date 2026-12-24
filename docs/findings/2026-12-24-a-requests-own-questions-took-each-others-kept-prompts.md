# Twenty questions of one request took each other's kept prompts: the later request of a `locate` read its whole prompt

- Kind: experiment
- Status: current
- Observed: 2026-12-24
- Last verified: 2026-12-24
- Scope: `/v1/decide` `locate`, RTX 5090, the server's default reuse, nothing else on the server: which requests
    a question asks after one of its own claim the prompt that one kept; Qwen4-35B-A3B's served trellis and NVFP4
    files, the 27B's served file
- Topic: decide-locate
- Related: [GitHub #1025](https://github.com/gpillon/ignis/issues/1025); the finding whose limit it counts,
    [GitHub #1022's](2026-12-23-qwen4-35b-a3b-nvfp4-records-picked-by-the-plain-choice.md); the tests,
    `crates/server/tests/qwen4_locate_gpu.rs` and `crates/server/tests/locate_shortlist_gpu.rs`
- Superseded by: none
- Summary: RTX 5090, default reuse: 108 of 253 NVFP4 records second requests, 12 of 142 trellis yes/nos and 17 of 20 on the 27B read their whole prompt; asked before the next questions' choices, all claim and every floor holds.

## Question

A `locate` asks later requests over the prompt an earlier one of its own
kept in a retained slot: its **follower steps**. One whose kept prompt is
gone reads its whole prompt, silently, and a whole prompt is not read as a
claimed one is (the prompt attention reads the current chunk's keys exact and
a claimed prefix's through the KV codec), so its answer can differ. How many
follower steps of each served route claim their prompt, under the server's
defaults?

## Evidence

**The routes with a follower step**, read from the code
(`crates/server/src/decide.rs`, `decide/shortlist.rs`):

| Step | Claims | Asked by |
|---|---|---|
| a heads reading | its text's content-free baseline | every `locate` whose heads read a text, on both models; the vote's baseline (the 27B), over its question's state |
| the undetermined option asked apart | the plain `choice`'s candidates | records on Qwen4-35B-A3B's NVFP4 files |
| the yes/no on the pick | the `choice`'s candidates | folded logs on Qwen4-35B-A3B's trellis file |
| the "none" variant, and a folded log's yes/no | the `choice`'s candidates | the 27B's folded logs, prose and records read whole |
| a reasoned question's read | the prompt its reasoning was written after | every question asked with a `reasoning_effort` |

**The count** is the server's own, `ignis_decide_follower_steps_total`:
claimed, lost (the step read its whole prompt) or unkept (nothing is ever
kept for it: no retained slot, or evidence under one 64-token page).

**Before any change** (commit 0db000460, which only counts), each served
test once under the GPU lock, every question of one state in one request:

| File | Route | Heads readings, claimed / lost / unkept | `found` steps, claimed / lost / unkept |
|---|---|---|---|
| Qwen4-35B-A3B NVFP4 | log read whole | 127 / 0 / 0 | none asked |
| | folded log | 171 / 0 / 0 | none asked |
| | records | 253 / 0 / 0 | **145 / 108 / 0** |
| Qwen4-35B-A3B trellis | log read whole | 127 / 0 / 0 | none asked |
| | folded log | 168 / 0 / 0 | **130 / 12 / 0** |
| | records | 139 / 0 / 0 | none asked |
| 27B | the fixture's log, records and prose, two questions each | 4 / 0 / 0 | 8 / 0 / 0 |
| | the same, reasoned | 4 / 0 / 0 | 8 / 0 / 0; reasoned reads 14 / 0 / 0 |
| | twenty questions over one array of 80 records | 20 / 0 / 0 | **3 / 17 / 0** |

Every floor held in those runs, with the figures GitHub #1022 recorded:
NVFP4 records 90/96 right, 129/133 short arrays, 90/92 kept, 23/24 absent
flagged; trellis folded logs 30/30 right, 67/67 short, 30/30 kept, 22/30
removed and 14/15 authored flagged. The 27B named all twenty records. The logs
are the worktree's `.scratch/1025/before-*.log`.

On the CPU, over the mock (`qwen4_locate_http.rs`'s
`twenty_questions_of_one_request_do_not_lose_each_others_prefixes`, run on the
code before the change), twenty questions over eight slots claimed 0 of the 20
prompts kept for them (`.scratch/1025-t2.log`).

**After the change** (commit a3b84e794: a few questions' `choice`s, then the
requests their `found` is read from, then the next questions'; a step that
still finds its prompt gone refused), the same tests once each, asserting
every reading and `found` step claimed:

| File | Route | `found` steps, claimed / lost / unkept | Floors, before | after |
|---|---|---|---|---|
| Qwen4-35B-A3B NVFP4 | records | 253 / 0 / 0 | 90/96, 129/133, 90/92, 23/24 | **92/96**, 129/133, **92/92**, 23/24 |
| | folded log | none asked | 29/30, 66/67, 29/30, 24/30, 13/15 | 29/30, 66/67, 29/30, **23/30, 12/15** |
| | log read whole | none asked | 24/24, 66/67, 24/24, 16/24, 10/12 | the same |
| Qwen4-35B-A3B trellis | folded log | 142 / 0 / 0 | 30/30, 67/67, 30/30, 22/30, 14/15 | the same |
| | log read whole; records | none asked | 24/24, 66/67, 24/24, 17/24, 10/12; 45/48, 66/67 | the same |
| 27B | the fixture, plain and reasoned | 16 / 0 / 0 | every target named, every absent question flagged | the same |
| | twenty questions over one array | 20 / 0 / 0 | 20/20 | the same |

The floors are in the test's order: right, short states right, `found` kept,
then absent flagged (records) or removed and written absent flagged (logs).
Every heads reading claimed again. The logs are `.scratch/1025/after-*.log`.

**The two NVFP4 runs did not load the same context**: 917,504 tokens before,
1,048,576 after (`before-nvfp4.log`, `after-nvfp4.log`). No option differs:
the load fits its context to the KV pages the card has room for, 15,231 before
and 17,118 after, by what else held the card's memory. The trellis file's two
runs loaded 1,048,576 each, the 27B's 262,144.

**The NVFP4 file's folded logs over its runs on this set**, removed and
authored absent flagged: 24/30 and 13/15 in GitHub #1012's run 2 (its
finding) and at contexts of 851,968 and 917,504
(`.scratch/1022/leg3-final-nvfp4.log`, `.scratch/1022/review-leg2-nvfp4.log`,
`.scratch/1025/before-nvfp4.log`); 24/30 and **12/15** at 917,504 on code
without this change (`.scratch/1017-final/locate.log`); 23/30 and 12/15 after
it.

## Finding

Observed:

- **A step `found` is read from lost its prompt on both models**, with nothing
  else on the server: 108 of 253 on the NVFP4 file's records, 12 of 142 on the
  trellis file's folded logs, 17 of 20 where one request asked the 27B twenty
  questions. No heads reading did, on any route, nor any reasoned read of the
  fourteen asked.
- **With two questions a request none was lost.**
- **After the change none was, on any route, and every floor holds.** The
  trellis file's figures do not move.
- **The NVFP4 file's records name two more right segments, and its folded logs
  flag one absent question fewer in each class.** Neither is credited to the
  change or blamed on it: the two runs loaded different contexts, and each
  difference is within what one run gives against another. The folded logs
  ask no later request, their heads readings, which run before the changed
  code, already differ (170 against 171), and one of the two classes had
  moved by the same question on code without this change.

Inferred, from the code and a CPU test over the mock:

- **The request's own questions take the slots.** Every question's plain
  `choice` was asked first, in waves, and only then every second request. Each
  `choice` keeps its records in a retained slot and the least recently used
  one goes; with eight slots and an array's twenty questions the first
  `choice`s' are gone when their second requests come, and each of those keeps
  its own prompt in turn, taking the next one's. On the mock, twenty
  questions over eight slots claimed none of the twenty.
- **The fix holds at any lanes and slots**, on the mock (its widths are the
  runs' above at the defaults; the 27B's tests ran again on it, every step
  claimed, `.scratch/1025/fix-27b.log`): as many questions are
  asked together as the slots hold what each keeps (its candidates and, where
  it reasons, each step's reasoning prompt) beside what the running requests
  take, one at a time at the least
  (`the_questions_of_one_request_keep_their_own_prompts_at_any_lanes_and_slots`).
- So the losses are the arrays' (20 questions a request), not the short
  states': the run counts the route whole and does not separate them.

## Implications

- A `found` read by a request of its own is read, from GitHub #1025, over the
  prompt its `choice` kept, however many questions a request asks. Where other
  traffic takes that prompt the question answers `locate_prefix_lost`.
- GitHub #1022's records figures were read with 108 whole prompts among them;
  the served figures are now the ones above.
- **Not done, of the ticket's "no silent whole-prompt read"**: a reasoned
  question's read whose reasoning's prompt is gone, and a heads reading on the
  27B or over a Qwen4-35B-A3B log whose baseline's prefix is gone, still read
  their whole prompt and answer, and the answer does not say so. On purpose:
  refusing a reasoned read discards a reasoning the caller paid for, those
  readings held their floors over whole prompts or were never held to a
  claim, and none was lost in the runs above. The metric counts them and the
  guide says which they are.
- **A records array whose evidence is under one 64-token page** (Qwen4-35B-A3B,
  its four files, two or three small records) has nothing a slot can keep. It
  was refused `locate_prefix_lost` on every retry, before this change too; it
  is now answered and counted `unkept`. Its reading reads its whole prompt
  every time, as its baseline does, and with sixteen records or fewer all of
  them go to the labelled `choice`, so the reading decides nothing. On the
  NVFP4 file three such records were answered twice over, both present
  questions named right and the absent one flagged, six readings `unkept` and
  six `found` steps claimed (`.scratch/1025/fix-nvfp4-small.log`).

## Limits and unknowns

- One request at a time: what other traffic takes is not measured.
- **The first `choice` of a question is no follower step and is not counted,
  yet it too reads its candidates whole or over a kept prompt**, by whether an
  earlier request over the same text left one. On the NVFP4 file, three small
  records asked twice, one plain `choice` gave its pick 0.99997 and then
  0.9796 (the same pick), while every `found`, claimed both times, was the
  same to the last digit (`.scratch/1025/fix-nvfp4-small.log`). That the kept
  prompt is why is inferred. Whether it moves a pick is not measured.
- **Slots filled by earlier interactive requests still make a request's own
  questions take each other's prompts.** A decision is of the `agent` class,
  whose retained prompts are given up before any interactive one's however
  old. On the mock, sixteen slots each left holding an interactive request's
  prompt, twenty folded logs on the 27B's route lost 8 of their 40 `found`
  steps, and 16 of 40 asked again; asked as `@interactive` they lost none
  (`.scratch/1025/fix-t3.log`, its probe
  `.scratch/1025/fix-probe-interactive-leftovers.rs`).
- **The before and after runs are one each, the NVFP4 file's on different
  contexts**: they show the claims and that the floors hold, not what claiming
  is worth on any figure.
- **The uncensored NVFP4 file was neither counted nor read again** after the
  change, though its records are read by the same route: its figures (90/96,
  130/133, 22/24, GitHub #1022) are from before it, an unknown share of its
  second requests on whole prompts. Read again since (2026-12-24, [GitHub
  #1029's runs](2026-12-24-qwen4-35b-a3b-logs-found-cut-that-keeps-every-right-pick.md)):
  the same figures, all 253 second requests claimed.
- No study's set holds a records array under one page: the smallest it read is
  about 2,500 characters.
- How often a lost prompt moves `found` is not measured alone: only whole
  routes were held to their floors, once before and once after.
- A vote's count has its baseline alone, not the votes that follow the first.

## Follow-ups

- Keeping an `agent` request's questions from taking each other's prompts
  where interactive ones fill the slots (above).
- Whether a reasoned read whose prompt is gone should be refused too.
