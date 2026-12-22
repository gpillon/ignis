# A constrained decode ends on the round that draws its last token: the round after it verified a draft nobody reads wherever the drafter's writes fit in the sequence's last page

- Kind: experiment
- Status: current
- Observed: 2026-12-22
- Last verified: 2026-12-22
- Scope: serving / `/v1/decide` constrained decodes (`number`, `scalar`, a `point` or `box` by the digit chain) on
  Qwen4-35B-A3B and the 27B with each drafter, RTX 5090; core scheduler and runtime adapter
- Topic: decide-options
- Related: [GitHub #996](https://github.com/gpillon/ignis/issues/996), [GitHub #997](https://github.com/gpillon/ignis/issues/997), [Qwen4-35B-A3B answers /v1/decide](2026-12-19-qwen4-35b-a3b-answers-v1-decide.md)
- Superseded by: none
- Summary: RTX 5090: the round after a constrained decode's last draw verified a draft on 14 (MTP) and 19 (DFlash2) of Qwen4-35B-A3B's 27 decodes and 20 of the 27B's 28; gone, a 3-digit number takes 5 to 20 ms less.

## Question

[The finding of #990](2026-12-19-qwen4-35b-a3b-answers-v1-decide.md)
counted, on Qwen4-35B-A3B, 14 verify rounds over 27 constrained decodes with
the MTP head and 19 with DFlash2 at 7 tokens: the round that closes a decode
holds no permitted set, so the leaf verified a draft in it, and its draw went
with the sequence. Not known: why 14 and 19 and not 27, what that round
costs, how many the 27B runs with each of its drafters, and whether a
decision needs the round at all.

## Evidence

**The code.** A round returns the token the call before it drew, and draws
the next (`crates/core/src/constrained.rs`); since #518 the prefill emits the
first draw itself. A run of K tokens took the prefill and K rounds: the last
one carried the step past the end of the schedule, `None`, and only emitted
the token the round before had drawn. It is needed for nothing else: the
leaf holds that token on the host once the round that drew it returns
(`pending_token`), and its probability with it.

Which leaf verifies that round:

- Qwen4-35B-A3B's (`FlashNextLeaf::decode`) verifies only where the round's
  writes fit before the sequence's capacity, its mapped 64-token pages of
  prompt and budget (`flash_next_window_within`). After a round with a set a
  lane holds no drafts, so the draft length takes a window of 1: under MTP
  the round writes `window + drafted` = 1 + 7 = 8 positions, under DFlash2
  `window + 1` = 2. With less room the round is a plain step.
- The 27B's (`CudaLeaf::decode`) has no such rule: it clamps each lane's
  extent inside the round to `remaining_tokens - 1`, here 0, and runs the
  verify round with its drafter all the same.

**One instrumented run**, under one GPU lock hold: the two decision tests
below, built at 86c7bf4ad with the change's source files taken back to
`997-integration`'s and a probe printing each round handed no set (its room,
window and the drafts it writes for), then built with the change. Qwen4-35B-A3B's trellis
file under `--profile rtx5090`; the 27B on the harness shape (hq-e8-2b,
prompt reuse) with MTP and DFlash2 at 7 tokens:

```
make gpu-run CMD='sh .scratch/996/legs.sh'
```

The raw lines are in `.scratch/996/`.

Of Qwen4-35B-A3B's 27 decodes, 8 ran no closing round without a set: the
two one-digit numbers ran no round at all, the prefill drawing their only
digit, and the six `scalar`s ended on their `}`, drawn under a set, whose
round held the next step's set. The other 19 had a closing round with no set:

| Room before the capacity | Decodes | MTP (needs 8) | DFlash2 (needs 2) |
|---|---:|---|---|
| 2 to 7 (`days` at 2 and 3 digits, `emails` at 2 to 4) | 5 | plain | verify |
| 44 to 64 | 14 | verify | verify |
| Verify rounds | | **14** | **19** |

On the 27B the decisions are the 24 cells of `decide_number_width_gpu.rs`
and its four truths asked as a `scalar`: the four one-digit cells ran no
round and the four `scalar`s ended on `}`, and each of the 20 others ran its
closing round as a verify round, at `remaining_tokens` 1, under each drafter.

**Verify rounds**, over the decision set and ten more decodes of one number
(`rejected` at 3 digits), each load once:

| Load | Before | After |
|---|---:|---:|
| Qwen4-35B-A3B trellis, MTP | 24 of 37 | 0 |
| Qwen4-35B-A3B trellis, DFlash2 | 29 of 37 | 0 |
| Qwen4-35B-A3B NVFP4, MTP / DFlash2 | 14 / 19 of 27 (#990) | 0 / 0 |
| 27B, MTP | 30 of 38 | 0 |
| 27B, DFlash2 | 30 of 38 | 0 |

**A decode's time**, the median of the ten decodes of that number on each
load, ms, the range in brackets; before and after ran one after the other in
the same lock hold, while other agents compiled on the host:

| Load | Before | After | Less |
|---|---:|---:|---:|
| Qwen4-35B-A3B trellis, no drafter | 67.2 (63.0-72.2) | 61.9 (57.9-64.7) | 5.3 |
| Qwen4-35B-A3B trellis, MTP | 67.5 (58.3-75.8) | 62.0 (58.9-64.3) | 5.5 |
| Qwen4-35B-A3B trellis, DFlash2 | 67.3 (62.8-75.8) | 60.0 (53.6-62.6) | 7.3 |
| 27B, no drafter | 101.4 (95.5-102.9) | 88.6 (83.8-94.5) | 12.8 |
| 27B, MTP | 114.3 (112.1-121.7) | 93.9 (90.1-96.8) | 20.4 |
| 27B, DFlash2 | 108.4 (103.5-111.3) | 96.9 (89.3-111.8) | 11.5 |

On every load, both files and the 27B, each answer and every digit's
probability under a drafter is the load's without one (the tests assert it),
before and after. A chat of 16 tokens on each drafter load wrote the same
text before and after, with the same verify rounds (Qwen4-35B-A3B 8 and 4,
the 27B 2 and 2).

## Finding

Observed:

- The round that closed a constrained decode ran as a verify round wherever
  the leaf let a lane with no set verify: on the 27B always, on
  Qwen4-35B-A3B where the round's writes fit before the sequence's mapped
  capacity, which DFlash2's two positions did on every decode measured and
  the MTP head's eight on 14 of 19.
- A one-digit `number` runs no round, and a `scalar` that closes its own
  object ends on a round that holds a set: neither ran it.
- That round costs a decode a round: 5 to 7 ms on Qwen4-35B-A3B whether
  plain or verify, 13 ms plain and 20 ms under MTP on the 27B.
- With each round of the decode emitting its own draw, as the prefill does,
  the run ends on the round that draws its last token, the closing round is
  never asked for, and no constrained decode runs a verify round.

Inferred:

- The probe's figures make the rule the room before the capacity, and the
  counts follow from it; a prompt or budget that moves the page boundary
  moves which decodes verified, which is why #990 counted 14 and not 27.

## Implications

- `DecodeJob::emits_draw` (GitHub #996): set on a constrained decode's
  rounds; the runtime adapter and the mock emit the draw with its
  probability, and the next round takes it as an anchor already emitted. No
  leaf or kernel changed, and a chat's jobs carry `false`.
- A `number`, `scalar`, `point` or `box` by the digit chain costs a prefill
  and a round per token after the first.
- `qwen4_decide_gpu` and `decide_number_width_gpu` assert no verify round
  under each drafter, with the answers of the load without one.

## Limits and unknowns

- One card, one load each way, ten decodes of one question: the medians move
  by a few ms with the host's load, and other agents compiled throughout.
- The before build carried the probe, one line printed per round with no
  set.
- The NVFP4 file was run after the change only; its counts before are #990's.
- On the 27B a decode on a drafter load takes 5 to 8 ms more than on a load
  without one even with no verify round, before and after: not read here.
- A chat that stops at its `max_tokens` also ends on a round that emits the
  token drawn before it and draws one nobody reads. Its rounds are not
  changed here.

## Follow-ups

- None.
