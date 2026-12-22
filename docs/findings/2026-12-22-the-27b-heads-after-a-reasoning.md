# The 27B's attention heads read after a reasoning, against the floors they were admitted on

- Kind: experiment
- Status: current
- Observed: 2026-12-22
- Last verified: 2026-12-22
- Scope: serving / `/v1/decide` on the 27B's 32 GB NVFP4 file: a `point` and a head `box` read off the anchored head
  set, and a `locate` by the head vote, each read after a reasoning at `medium`; spec 15's scenes F1-F4 and set F
- Topic: decide-pointing
- Related: [GitHub #1003](https://github.com/gpillon/ignis/issues/1003), [GitHub #997](https://github.com/gpillon/ignis/issues/997),
  [GitHub #1002](https://github.com/gpillon/ignis/issues/1002), [ADR 0038](../adr/0038-the-compute-seam-carries-an-attention-readout.md),
  [ADR 0041](../adr/0041-the-readout-reads-a-text-span.md),
  [the sub-cell reading holds through `/v1/decide`](2026-09-23-the-sub-cell-reading-holds-through-decide.md),
  [locate through `/v1/decide`](2026-09-27-locate-through-decide.md),
  `crates/server/tests/decide_heads_after_reasoning_gpu.rs` (the run)
- Superseded by: none
- Summary: Read after a reasoning at `medium` on the 27B, the head point holds its admission floors on F1-F4 (233/240 on F1) and is served; the head box misses F1 (173 against 180) and the vote misses set F (records 12/46), both refused.

## Question

The 27B answers a `point` by default, a `box` asked with `"method": "head"`
and a `locate` by `"method": "vote"` from calibrated attention heads read at
the answer's scaffold, right after the question: the pointing head and its
anchored set at `{"x":` over the image (specs 13-15, ADR 0038), the vote's
32 heads at `{"quote":"` over the state's lines (spec 18, ADR 0041). Every
head was chosen, and every one of these readings admitted, at that position.
A reasoned decision (GitHub #1002) reads its answer at the same scaffold, but
after the model has written a reasoning, often a hundred tokens or more, and
the server has fed its close and the answer's opening. Do the heads still
point there? This is measured before a head method is served with a
reasoning: where they hold the floors they were admitted on, it is served;
where they do not, a head method asked with a reasoning is refused, and a
`point` with no `method` is answered by the digit chain.

### The scenes, the floors and the rule, registered before any run

This section is committed before the first question was asked with a
reasoning, and is not changed after.

- **The scenes and the set** are the ones the served readings were admitted
  on, none chosen for this measurement:
  - spec 15's four pointing sets, generated with `tools/pointing-scenes/`:
    F1 (`scenes.py --varied --seed 20260950`, 240 buttons, 1024 px), F2
    (`scenes.py --varied --side 4096 --seed 20260951`, 240 buttons, 4096 px),
    F3 (`rectangles.py --seed 20260952 --n 120`, 1024 px) and F4
    (`rectangles.py --side 4096 --seed 20260953 --n 60`); manifest sha256
    F1 `f584c4814848defb1b8fe76b9d30fbd3637a6e4ac100ca1d5b2974378828c5dd`,
    F2 `b268f62f1287987ddd8d003971500a7aef50bd91e1791fec5468ec29666117f5`,
    F3 `5bcf6c13292b159056b49aff96f981bfcb575ff54fcea5abd9ffc004ddd7b04a`,
    F4 `f486ab7e854a85c36b5c3250fd30cd74878475cb54ad8dff7e72e8056b8eccf1`;
  - set F of spec 18 phase B (`generate.py --seed 20261014 --exclude A B C D`,
    240 questions, 201 present), manifest sha256
    `38fcb560ee2b1126726bf7087b01cf7446bbfff36f6b3bdb08aea3107223fb07`.

  Their seeds were spent by those admissions, and they are asked again here
  on purpose: the question is whether what held on them holds after a
  reasoning. Nothing about the heads, the reading or the reasoning is chosen
  from them.
- **The requests** are a caller's, through `/v1/decide`. A scene: its image
  as the `state` and one `point` with no `method` (the head set's, the
  served default) with the scene's instruction. The head `box` is that
  point's `extent`, which is the head `box` of the same pass
  (`head_answer_for` answers both from one anchored reading), so one
  reasoning serves both. A question of set F: its state as the set wrote it
  and one `locate` with `"method": "vote"` and `"compression": "none"`; its
  content-free baseline is read as every vote's is, without a reasoning.
- **The two arms**, each question asked in both, one after the other, on
  one load of one build: **as served** (no `reasoning_effort`), and
  **reasoned** at `"reasoning_effort": "medium"` (the 27B template's
  default, the effort #1002's measurement ran at) under the default
  `decide.thinking_budget` of 2,048 tokens. The reasoned heads read at the
  last position of the reasoning's prompt, the reasoning, the close the
  server feeds a reasoning that reached its limit, and the answer's opening
  (`\n\n{"x":` for a point, `\n\n{"quote":"` for the vote). The reasoning is
  sampled as a chat's is, from the seed the server gives every request, 1003
  (`Server::with_seedless_seed`): one draw.
- **The load** is the one the heads were admitted under: the 27B's 32 GB
  NVFP4 file (`IGNIS_ARTIFACT_27B`, the file the calibration names), vision
  on, hq-e8-2b with its residual window, the DFlash2 drafter at 7, on the
  RTX 5090, through `decide_heads_after_reasoning_gpu.rs`, whose load admits
  the heads after a reasoning whatever the calibration table says.
- **The floors** are the admissions' own:

  | Set | `point` inside | head `box` at IoU >= 0.5 |
  |---|---|---|
  | F1 | >= 225 of 240 | >= 180 of 240 |
  | F2 | >= 230 of 240 | >= 230 of 240 |
  | F3 | >= 108 of 120 | >= 108 of 120 |
  | F4 | >= 54 of 60 | >= 48 of 60 |

  and, for the vote on set F, each family's top-1 on the present questions
  the vote serves (a target longer than 4,554 keys is refused
  `locate_too_long`, and counted apart) at or above set D's rate: logs
  41/43, records 43/45, prose 58/67.
- **The rule**, one verdict for each of three switches of the 27B's
  calibration:
  - the **point holds** after a reasoning when the reasoned arm's `point`
    lands inside its target at or above the floor on every one of F1-F4;
  - the **head box holds** when the reasoned arm's head `box` reaches IoU
    0.5 at or above the floor on every one of F1-F4;
  - the **vote holds** when the reasoned arm's top-1 is at or above the
    floor rate in every family of set F.

  What holds is served (`point_after_reasoning`, `box_after_reasoning`,
  `vote_after_reasoning` set in the 27B's calibration). What does not is
  refused with a reasoning (`heads_uncalibrated_after_reasoning`), a `point`
  with no `method` then taking the digit chain. The served arm is judged
  against the same floors and reported beside, as the check that this build
  and load still read what the admissions read; it does not enter the rule.
  A set is judged whole: a run cut short is asked again from its first
  unanswered question, nothing chosen from what it printed.

## Evidence

The runs: `decide_heads_after_reasoning_gpu.rs` under the GPU lock on the
RTX 5090, 2026-12-22, the 27B's 32 GB NVFP4 file, one load per leg (F1 and
F3 in one leg, F4 and set F in one, F2 in two halves of 120). Raw answers,
reasonings included, in `.scratch/1003/out/` of the branch's worktree
(`points-<set>-<from>-<to>.json`, `vote-0-201.json`); the summary below is
`.scratch/1003/analyze.py` over them.

**The point and the head box.**

| Set | `point` inside: served / reasoned (floor) | head `box` IoU >= 0.5: served / reasoned (floor) | reasoning tokens: mean, max |
|---|---|---|---|
| F1 | 234 / **233** (225) | 183 / **173** (180) | 82, 400 |
| F2 | 239 / **239** (230) | 238 / **234** (230) | 86, 486 |
| F3 | 120 / **116** (108) | 118 / **114** (108) | 108, 265 |
| F4 | 60 / **58** (54) | 59 / **58** (48) | 109, 239 |

- **The point holds on every set**, the head box on F2, F3 and F4 and
  **not on F1**: 173 of 240 against a floor of 180. The served arm meets
  every floor, as at the admissions (F1 236 and 183 then, 234 and 183 now).
- Scene by scene, the reasoned point leaves the served one's target on 12
  of 660 scenes and enters it on 5; the head box crosses IoU 0.5 downwards on
  26 and upwards on 7. The point moves a median 5 to 17 px (1024 px to
  4096 px images) from the served one: the same cell, read at another
  peak.
- **F1's box loss is in the bucket the head box was already weakest in**:
  buttons under 1.25 image cells tall (a cell is 32 px), 40 of 92 served,
  33 reasoned. At 1.25 cells and over it is 143 of 148 served and 140
  reasoned.
- The region share still reads as a confidence after a reasoning, if less
  sharply: the reasoned hits' median share is 0.143 (served 0.161), its 14
  misses' 0.102 (served 7 misses, 0.140).
- **The reasoning**: 91 tokens a scene on average, 89 median, 120 at the
  90th percentile, 486 at most; none reached `decide.thinking_budget`. A
  reasoned point took a median 0.53 to 0.63 s at 1024 px against the served
  0.18 s. At 4096 px the reasoned arm, asked second, claimed the image the
  served arm had prefilled: 2.1-2.2 s against the served 5.1 s asked first,
  so those times are not a comparison.

**The vote.** Set F's 201 present questions, 156 of them within the
vote's 4,554 keys (45 refused `locate_too_long` in both arms, as at the
admission):

| Family | top-1: served / reasoned (floor) | reasoned against served: lost, gained | reasoning tokens: median, max |
|---|---|---|---|
| logs | 40 / **31** of 43 (41) | 9, 0 | 100, 278 |
| records | 45 / **12** of 46 (43 of 45) | 33, 0 | 105, 374 |
| prose | 58 / **57** of 67 (58) | 8, 7 | 462, 1,580 |

- **The vote does not hold in any family.** Records collapse: 33 right
  answers lost, and of the 34 wrong reasoned picks 32 are one of the
  array's first five elements (element 1 twenty times), where the served
  vote's misses are scattered: after a reasoning the heads' lift over the
  content-free baseline goes to the start of the array. Logs lose 9 and
  gain none. Prose comes closest, one question under its floor, losing 8
  and gaining 7, with the target in the reasoned top 3 on 65 of 67.
- The winner's share of the votes, the vote's confidence, falls from a
  median 0.56-0.67 served to 0.31 reasoned on logs and records (prose 0.56
  to 0.53).
- **The served arm is under its own floor on logs**, 40 of 43 against 41
  (93.0% against 95.3%); records (45 of 46) and prose (58 of 67, at the
  floor) meet theirs. At the admission the vote read 41, 46 and 59 of the
  same questions: this build reads one question fewer in each family,
  which the rule does not judge but a reader of the vote's floors should
  know.

**A fault found on the way.** The first run of set F stopped the model
thread at its 26th reasoned vote: `concrete.rs`'s debug assertion "a
retained slot is taken only for the chunk that lands on its point". A
reasoning, which generates, captures a prompt checkpoint at its generation
opener, and #1002 kept the reasoning's prompt for the read with a boundary
at the prompt's end; when a page boundary fell between the opener and the
end (about one prompt in 64 on the 27B's template, whose opener sits a few
tokens before the end), the chunk that captured at the opener also landed
on the boundary past it, two points to cut one chunk at. The read now
claims the reasoning's prompt up to its opener, and a CPU test asks a
reasoned decision at every offset of a page
(`a_reasoned_decision_is_answered_wherever_its_prompt_ends_against_a_page`).
Set F was asked again on the fixed build; F1, F3, F4 and F2's first half
ran on the build before the fix, where such a chunk stops the thread rather
than answering, so none of their answers went through it.

## Finding

Observed, on the 27B's calibrated file at `medium`, one draw:

- **The point holds after a reasoning.** Read after about ninety tokens of
  reasoning, the anchored head set puts the `point` inside its target at or
  above the floor it was admitted on, on all four of spec 15's sets, within
  four scenes of the served reading on each.
- **The head box does not hold.** It stays above its floor on F2-F4 and
  falls seven boxes short on F1, 1024 px buttons, losing them where a
  button is under one and a quarter image cells tall.
- **The vote does not hold.** Its rows read after a reasoning, against the
  unreasoned content-free baseline every vote subtracts, miss logs' floor
  by ten questions and records' by thirty-one, and prose's by one.

Inferred: the pointing heads point at the object after a reasoning as
before it, and what a reasoning moves is where their peaks fall inside a
small object's cell, which the point's centre absorbs and a box's edges do
not. The vote's heads were chosen as one vote each over a baseline read at
the same position with no question; after a reasoning the question's
position is no longer the baseline's, and on records what is left of the
lift is the array's opening.

## Implications

- The 27B's calibration sets `point_after_reasoning`: a `point` asked with
  a `reasoning_effort`, with no `method` or with `"method": "head"`, is
  read off the heads after its reasoning, and `decide_point_gpu.rs` holds
  it to the served point's bar on the pointing fixture.
- `box_after_reasoning` stays false: a `box` asked with `"method": "head"`
  and an effort is refused `heads_uncalibrated_after_reasoning`; one with no
  `method` is the digit chain's, as unreasoned.
- `vote_after_reasoning` stays false: a `locate` by `"method": "vote"`
  asked with an effort is refused `heads_uncalibrated_after_reasoning`. A
  `locate` by the shortlist, the default, reasons before its last labelled
  `choice` only, and its heads read without one (GitHub #1003's other half,
  `locate_shortlist_gpu.rs`).

## Limits and unknowns

- One draw of each reasoning (seed 1003), at one effort, `medium`; a longer
  reasoning (`xhigh`) was not asked.
- The scenes are synthetic buttons and rectangles, and set F's logs and
  records are synthetic; the admissions' limits carry over. The scenes were
  the admissions' own, so the served arm on them is a check of this build,
  not a fresh measurement.
- The fix of the reasoning prompt's boundary landed between legs (see
  Evidence); the legs before it are kept because no answer of theirs went
  through the changed chunk.

## Follow-ups

- The head box after a reasoning: what was promising is that it holds on
  every set but F1 and on F1's buttons of 1.25 cells and more (140 of 148);
  a reading that keeps the served extent for an object under a cell and a
  quarter, or a reasoning that ends before the box's scaffold, is the place
  to start. Owner's call whether to pursue.
- The vote after a reasoning: what was promising is prose, one question
  under its floor with the target in the top 3 on 65 of 67. A baseline read
  after the same reasoning with no question, rather than the unreasoned one,
  is the obvious next reading and was not measured. Owner's call whether to
  pursue; the shortlist already serves a reasoned `locate`.
- The served vote reads one question fewer in each family than at its
  admission on this build, logs under their floor (40 of 43 against 41):
  not judged here.
