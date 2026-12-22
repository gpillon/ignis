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
- Summary: Registered before the runs: the 27B's heads are served after a reasoning where, asked again with one at `medium`, spec 15's scenes F1-F4 and set F hold the floors the point, the head box and the vote were admitted on.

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

To be written with the runs.

## Finding

To be written with the runs.

## Implications

To be written with the runs.

## Limits and unknowns

- One draw of each reasoning (seed 1003), at one effort.
- The scenes are synthetic buttons and rectangles, and set F's logs and
  records are synthetic; the admissions' limits carry over.

## Follow-ups

To be written with the runs.
