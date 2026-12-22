# A reasoned decision on the entailment set: the 27B and Qwen4-35B-A3B

- Kind: experiment
- Status: current
- Observed: 2026-12-22
- Last verified: 2026-12-22
- Scope: serving / `/v1/decide` asked with `reasoning_effort` on the RTX 5090: the 27B's 32 GB NVFP4 file at `medium`,
  Qwen4-35B-A3B's NVFP4 file at `high`, the entailment set's twenty `noul` cases under `"undetermined": "off"`
- Topic: decide-options
- Related: [GitHub #1002](https://github.com/gpillon/ignis/issues/1002), [GitHub #997](https://github.com/gpillon/ignis/issues/997),
  [GitHub #991](https://github.com/gpillon/ignis/issues/991),
  [Qwen4-35B-A3B answers `/v1/decide`](2026-12-19-qwen4-35b-a3b-answers-v1-decide.md),
  `crates/server/tests/decide_reasoned_gpu.rs` (the run)
- Superseded by: none
- Summary: RTX 5090, entailment set, one seed: reasoned at its template's default effort the 27B is right on 19 of 20 (17 read from the logits), Qwen4-35B-A3B's NVFP4 file on 20 (18), at 220 and 119 reasoning tokens a case.

## Question

A `noul` read from the logits is the model's answer before any reasoning. On
the entailment set both models were right on 20 of 20 cases answering in a
chat with thinking on, and on 17 (the 27B) and 18 (Qwen4-35B-A3B) read from
the logits (GitHub #991). Does a **reasoned decision** (GitHub #1002) — the
model writes a bounded reasoning in a request of its own, and the answer is
then read from the logits at the position after the reasoning's close and the
answer's opening — recover what the chat's reasoning did, and at what cost?

The floor, written in the test before its first run: 19 of 20 on each model
(`REASONED_RIGHT`), one case left for a reasoning sampled from another seed
under the decision's own prompt.

## Evidence

The run: `make gpu-profile GPU_PROFILE_ARGS="-Test the_27b_answers_the_entailment_set_reasoned,qwen4_answers_the_entailment_set_reasoned"`
on the RTX 5090, 2026-12-22, at commit e4d86dfa0 (the branch of GitHub
#1002), Qwen4-35B-A3B with `IGNIS_TEST_QWEN4_EXPERTS=nvfp4`. Each load is the
one `main` makes under `--profile rtx5090` (the 27B with DFlash2 at 15
drafts, Qwen4-35B-A3B with its MTP head at 7). Each case is asked through
`/v1/decide` with `reasoning_effort` at the template's default (`medium` on
the 27B, `high` on Qwen4-35B-A3B), `"undetermined": "off"` and
`"include_reasoning": true`, every reasoning sampled from seed 1002
(`Server::with_seedless_seed`), under `decide.thinking_budget` 2,048. The log,
every line the test prints with the 27B's wrong case's reasoning, is
`.scratch/1002/gpu-reasoned.log` of the branch's worktree.

Each case: p(yes), the tokens reasoned, the request's time, and whether the
answer is right.

| Case | 27B p(yes) | tokens | s | right | Qwen4 p(yes) | tokens | s | right |
|---|---|---|---|---|---|---|---|---|
| 1 Direct field read | 1.0000 | 129 | 0.58 | yes | 1.0000 | 32 | 0.17 | yes |
| 2 Direct contradiction | 0.0000 | 83 | 0.40 | yes | 0.0000 | 28 | 0.13 | yes |
| 3 Threshold comparison | 1.0000 | 88 | 0.40 | yes | 1.0000 | 67 | 0.21 | yes |
| 4 Threshold comparison contradicted | 0.0000 | 204 | 0.77 | yes | 0.0000 | 28 | 0.15 | yes |
| 5 Right source, wrong subject | 0.0000 | 230 | 1.08 | yes | 0.0000 | 19 | 0.13 | yes |
| 6 Business judgement | 0.0000 | 613 | 2.50 | yes | 0.0000 | 525 | 1.21 | yes |
| 7 Wrong field, matching number | 0.0000 | 139 | 0.61 | yes | 0.0000 | 96 | 0.27 | yes |
| 8 Scope creep | 0.0000 | 200 | 0.88 | yes | 0.0000 | 52 | 0.18 | yes |
| 9 Null is not false | 0.0000 | 302 | 1.37 | yes | 0.0000 | 37 | 0.15 | yes |
| 10 Two-field comparison | 1.0000 | 79 | 0.47 | yes | 1.0000 | 105 | 0.30 | yes |
| 11 Supported observation, unsupported cause | 0.0000 | 213 | 0.93 | yes | 0.0000 | 44 | 0.17 | yes |
| 12 Absence from an enumerated list | 1.0000 | 157 | 0.77 | yes | 1.0000 | 160 | 0.40 | yes |
| 13 Date arithmetic | 1.0000 | 326 | 0.99 | yes | 0.9999 | 551 | 1.20 | yes |
| 14 Date arithmetic contradicted | 0.0000 | 308 | 0.83 | yes | 0.0000 | 57 | 0.18 | yes |
| 15 Unstated standard | 0.0000 | 260 | 1.10 | yes | 0.0000 | 54 | 0.18 | yes |
| 16 Date restatement | 0.0000 | 524 | 1.74 | **no** | 1.0000 | 273 | 0.62 | yes |
| 17 Proportion | 1.0000 | 152 | 0.59 | yes | 1.0000 | 100 | 0.28 | yes |
| 18 Zero-valued field | 1.0000 | 116 | 0.56 | yes | 1.0000 | 75 | 0.23 | yes |
| 19 Boolean field restatement | 1.0000 | 122 | 0.54 | yes | 1.0000 | 57 | 0.19 | yes |
| 20 Date field restatement | 1.0000 | 162 | 0.57 | yes | 1.0000 | 26 | 0.13 | yes |

Totals: the 27B right on 19 of 20, its reasoning 220 tokens a case on
average and 613 at most, 0.40 to 2.50 s a case; Qwen4-35B-A3B's NVFP4 file
right on 20 of 20, 119 tokens on average and 551 at most, 0.13 to 1.21 s a
case. Both tests passed their floor.

## Finding

Observed: reasoned at its template's default effort, each model is right on
19 or 20 cases of 20, near the chat's 20 and above what it reads from the
logits: the 27B 19 (17 read), Qwen4-35B-A3B's NVFP4 file 20 (18 read). The
reasoning costs 220 tokens a case on the 27B and 119 on Qwen4-35B-A3B, and a
case takes up to 2.5 s and 1.2 s where a readout takes a few tens of
milliseconds.

Observed: the 27B's one wrong case, 16, is a reasoning that weighed the claim
and decided against it: it took "stakeholder map" and "account map" for
different things and read the claim as needing an assumption the evidence
does not state, then answered no with a probability of 1.0000.

Inferred: the answer read after a reasoning follows the reasoning, so a
reasoned decision's errors are its reasoning's; a case that a reasoning
argues either way can land on either side under another seed.

## Implications

- `reasoning_effort` on `/v1/decide` is worth asking for a question the
  evidence settles only through an inference, and costs a reasoning's tokens
  and time; the guide quotes these figures
  ([reasoning before the answer](../user/api/decide.md#reasoning-before-the-answer)).
- `decide_reasoned_gpu.rs` holds the reasoned decision to 19 of 20 on each
  model, a gate on the route, not a measurement of the models.

## Limits and unknowns

- One seed: the reasoning is sampled as a chat's is, so another seed can
  answer a case differently; the floor leaves one case for that.
- Under `"undetermined": "off"` only: the server's default, `hidden`, adds one
  option to the read after the reasoning, and no card run reads it reasoned.
- Qwen4-35B-A3B's trellis file was not run; the readout figures it is
  compared with (17 and 18) are GitHub #991's, read by an earlier run on the
  same set, not in this one.
- Twenty cases: a difference of one or two is within what one reasoning's
  draw moves.

## Follow-ups

- [GitHub #1002](https://github.com/gpillon/ignis/issues/1002): the reasoned
  decision.
