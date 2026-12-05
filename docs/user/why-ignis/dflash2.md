---
title: "A drafter inside the artifact"
description: "DFlash2 proposes up to seven tokens a round and the model verifies them in the same pass, so the output stays the model's own."
sidebar:
  order: 3
---

Decoding one token at a time leaves the card waiting on the weight stream. The
27B artifact carries a small drafter, **DFlash2**, grafted in beside the
weights. After every token it proposes up to seven more (up to
fifteen under the `rtx5090` profile); the model checks them
all in one pass and keeps the ones it would have chosen itself. On coding
prompts at seven that commits **5.43 tokens a round at one lane**, and one lane
decodes at **367 tok/s**; at fifteen a greedy JSON answer decodes at **794
tok/s**. Because the model decides, the output is the model's own, not the
drafter's.

## How it works

DFlash2 is a five-layer drafter with a 2,048-position sliding window. It reads
the target's own hidden states, tapped during prefill and verify, and proposes
up to `spec.draft_tokens` tokens after each lane's anchor. A verify round runs
every lane's anchor plus its drafts through the model once. Each lane commits
the longest run the model itself would have picked, plus the model's own next
token. Attention layers keep every column's keys; the recurrent layers record
per-column state and replay only the committed prefix, so a rejected draft
leaves no trace. Greedy output equals non-speculative output up to near-ties,
and sampling keeps its distribution.

The drafter proposes with the target's own output head by default. The
artifact also carries a Q4 "shortlist" head over the 131,072 most frequent
tokens (about 356 MB). It was measured, lost acceptance and was slower, so it
is opt-in: 5.03 committed tokens a round against 5.43, geometric mean -5.5%.

The drafter's speed depended on one kernel. The reference engine's top-k over
the drafter's 248,046-token logits gave one warp to each of 7 columns and took
3,145 us a round, 16.4% of decode kernel time, to move 3.47 MB that the card
moves in 2 us. The replacement splits the row axis across blocks and holds k
in registers: 44.26 us, 71 times faster. It selects bit-identically (largest
first, ties to the smaller row id), so acceptance does not move, and the faster
round is faster tokens. That replacement is allowed by a narrow rule: a
vendored kernel may be replaced only when it is measured to be the bottleneck
([ADR 0031](../../adr/0031-vendored-kernel-bottleneck-exemption.md)), and the
kernel's provenance is written down
([ADR 0051](../../adr/0051-kernel-code-is-ours-adapted-or-vendored.md)).

The full round, draft by draft:
[Speculative decoding](../concepts/speculative-decoding.md).

## The numbers

| Figure | Measured on | Source |
|---|---|---|
| Top-k 3,145.23 us down to 44.26 us (71x); 16.4% down to 0.27% of decode kernel time | RTX 5090, one lane, 7 drafts | [Top-k, one warp per column](../../findings/2026-09-18-dflash2-topk-one-warp-per-column.md) |
| Round 19.18 ms down to 15.81 ms; rounds in 8 s 388 up to 471 (**+21.4%**) | one lane | same |
| At eight lanes the vendored kernel already gets 56 columns: round 33.54 down to 32.18 ms (−4.1%), +3.3% rounds | eight lanes | same |
| **367 tok/s** one lane, geometric mean over eight coding prompts; **1,065 tok/s** the same eight at once | greedy, 512 tokens, 262,144 context, no vision, full proposal head | [Quick wins A/B](../../findings/2026-09-24-upstream-quick-wins-ab.md) |
| 5.43 committed tokens a round at one lane (full head) | same | same |
| 491 tok/s on predictable code, 167 tok/s on free prose, one lane, greedy | retained-slots build | [Retained slots on the host](../../findings/2026-09-28-retained-slots-on-the-host.md) |
| **3.46 tokens a round** on 200 recorded agent turns, the fixed draft | teacher-forced replay, T=1.0, top_p 0.95, top_k 20, 7 drafts | [Sampled acceptance](../../findings/2026-09-24-dflash2-sampled-acceptance.md) |
| **3.83 tokens a round** on the same turns under the sampled draft, the default, against 3.45 under the fixed draft (+10.9%) | the same replay on the RTX 5090 | [The sampled draft served](../../findings/2026-11-13-the-sampled-draft-served-on-the-27b.md) |
| Up to 15 drafts under `rtx5090`: a JSON answer **13.4 tokens a round** (7.9 at 7 drafts), 800 tok/s against 529 | one lane, greedy, the 27B NVFP4, FP8 exception weights, context 262,144, RTX 5090, alternated launches | [DFlash2 at 15 drafts served](../../findings/2026-11-20-the-27bs-draft-window-of-15-served-on-the-rtx-5090.md) |
| At 15 drafts with the extended round in one pass: a greedy JSON answer **794 tok/s** one lane, **2,144** eight at once in aggregate; free prose sampled at 0.6 about 185 | the 27B NVFP4, FP8 exception weights, context 262,144, RTX 5090, means over four alternated runs | [The extended round in one pass](../../findings/2026-11-30-the-27bs-extended-round-in-one-pass-served-on-the-rtx-5090.md) |

:::caution[Greedy coding is the best case]
The 367 and 1,065 tok/s are greedy coding numbers. Agent traffic samples, and
under sampling a draft is accepted less often: on recorded agent turns the
round commits about 3.8 tokens under the sampled draft, the default,
and about 3.5 under the fixed draft, against about 5.4 on greedy
coding prompts. The sampled-acceptance finding splits the fixed draft's loss
from a perfect 8-token run into 3.08 tokens to one-hot drafting under sampling
and 1.47 to the drafter. Plan for the lower figure when you size an agent
workload. The 367 and 1,065 tok/s were measured in September 2026;
the verify round itself is shorter on the RTX 5090, with the figures on [One
round for every lane](decode-round.md).
:::

## See it, control it

- **The backend**: [`spec.backend`](../reference/configuration.md#specbackend)
  (`dflash2`, `mtp` or `off`) and
  [`spec.draft_tokens`](../reference/configuration.md#specdraft_tokens), 1 to 15
  and required with `dflash2` where the profile
  gives the 27B none (`--spec-backend dflash2` takes the profile's,
  [the window](../configuration/context-and-speculation.md)); past 7 the load holds
  [two round shapes](../concepts/speculative-decoding.md#past-seven-drafts-two-round-shapes).
  The built-in `rtx5090` profile sets `dflash2` at 15,
  and `rtxpro6000`, `rtx-16gb` and `rtx-24gb` at 7.
- **The proposal head**: [`spec.draft_head`](../reference/configuration.md#specdraft_head),
  `full` or `shortlist`. The `ignis.runtime.draft_head` log line prints the
  choice at load.
- **Metrics**: `ignis_speculative_rounds_total`,
  `ignis_speculative_drafted_tokens_total`,
  `ignis_speculative_accepted_tokens_total`, the per-position pair
  `ignis_speculative_position_drafted_total` and
  `ignis_speculative_position_accepted_total`, and the rounds at
  each round shape (base, extended or mixed), `ignis_speculative_shape_rounds_total`, and the rounds of
  two requests or more that did not all ask the same shape,
  `ignis_speculative_shape_split_rounds_total`
  ([metrics](../reference/metrics.md)).
  They appear after the first speculative request; accepted over rounds is
  your live tokens-per-round. From 0.11.3 `ignis_speculative_drafter_info`
  names the loaded model's drafter, `dflash2` or `mtp`, from its start.
- **Qwen4-35B-A3B** has a DFlash2 drafter of its own from 0.11.3, opt-in
  beside its MTP head
  ([its two drafters](../concepts/speculative-decoding.md#qwen4-35b-a3bs-two-drafters)).
- **Playground**: the [Monitor](../playground/monitor.md) and the timings
  beside each reply in [Chat](../playground/chat.md).

## Limits

- Acceptance follows predictability. Free prose and sampled turns accept fewer
  drafts than code at temperature zero.
- Speculation costs VRAM only when it is on, and it needs a backend: a draft
  setting where no backend runs changes nothing
  ([where a draft setting counts](../concepts/speculative-decoding.md#where-a-draft-setting-counts)).
- The kernel replacement's gain is a one-lane figure. It shrinks to 4% at
  eight lanes.
- The replacement is not at its own bound either: the finding measures it at
  22 times its 2 us floor.
- The abliterated 27B uses the same drafter, fitted to the standard weights; a
  mismatch only lowers acceptance.

## Read more

- [Speculative decoding](../concepts/speculative-decoding.md): one round, DFlash2, MTP, the row budget.
- [Context and speculation](../configuration/context-and-speculation.md): the knobs in use.
- [One round for every lane](decode-round.md): the round the drafts ride in.
- [A 125B MoE on a 32 GB card](flash-next.md): the same idea with an MTP head.
