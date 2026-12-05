# Qwen4-35B-A3B's two drafters on the RTX 5090: the MTP head writes the recorded agent requests faster than DFlash2, which wins code and JSON alone and loses to no drafting from three requests at once, and its sampled draft would add under 5%

- Kind: experiment
- Status: current
- Observed: 2026-12-05
- Last verified: 2026-12-05
- Scope: server / Qwen4-35B-A3B's MTP head and DFlash2 drafter, one request and several at once, temperature 0
  and 1, on the RTX 5090 and on a simulated 16 GB budget; the sampled draft priced offline
- Topic: flash-next
- Related: [GitHub #817](https://github.com/gpillon/ignis/issues/817), [GitHub #810](https://github.com/gpillon/ignis/issues/810),
  [ADR 0110](../adr/0110-qwen4-35b-a3b-has-two-drafters-its-mtp-head-by-default-which-the-recorded-agent-requests-chose.md),
  [the baseline of #810](2026-12-05-qwen4-35b-a3b-baseline-and-what-the-round-kernels-of-819-give.md),
  [the sampled draft served on the 27B](2026-11-13-the-sampled-draft-served-on-the-27b.md)
- Superseded by: none
- Summary: RTX 5090, VOID by builds, server's clock: on recorded agent requests the MTP head writes 1.3x DFlash2 and 1.4x none; DFlash2 1.5x the head on code alone, slower than none at 3-4 requests; 16 GB head +21%; sampled draft +3.7%

## Question

Which of Qwen4-35B-A3B's two drafters is faster on the recorded agent requests, which the model is served for,
on the whole RTX 5090 and under a simulated 16 GB budget? With several requests at once, does drafting stay at
least as fast as no drafting, and where not, which row budget makes it step aside? What would the 27B's sampled
draft add to DFlash2 here at temperature 1?

## Evidence

### The measurement

- **Build and command.** One release server, 810-integration `95b8ca0d`'s (`817-2742fcce.exe`, sha256
  `cae23984…`), measured alone with `ignis-bench qwen4-compare --drafting off,mtp,dflash2,dflash2:rows=7,dflash2:rows=5
  --at-once 2,3,4,8 --no-kernels` (#811's command, with the arms and counts of #817), each arm started twice; then
  `--16gb --drafting off,mtp,dflash2,dflash2:rows=5 --at-once 2,3`, and `--16gb --drafting off,mtp:rows=3,mtp:rows=5
  --at-once 2,3`. The trellis artifact, hq-e8-2b, a context of
  262,144 (131,072 on 16 GB), prefill chunks of 2,048, vision off, the whole n-gram table on every start of the
  whole card (1 GiB on 16 GB). The head drafts 2, DFlash2 7; neither window was swept.
- **The whole card's run is VOID by builds.** Other sessions compiled beside every start (`cargo`, `nvcc`, `ptxas`), and H: filled for a
  minute during the head's starts. Following #817's rule, the run decides where a margin is past 5%; a closer call
  is listed for a quiet rerun. The first start of the `rows=7` arm read a long prompt 12% slower than any other
  start (contention), so that arm is not read.
- **The agent requests are timed by the server's clock.** Six requests of the recorded opencode session, at
  temperature 0 and again at 1. Their answers are mostly tool calls, which the server sends whole at their end and
  the client reads as no token, so the client's span had put the answers at 483 tok/s with no drafting, where one
  request writes 277 alone: that row of #811's command, and the earlier 1,514 / 621 / 500 of DFlash2, the head and
  no drafting, are not decode speeds. Here they are the tokens after the first over the server's `first_token` to
  `done` marks (`IGNIS_ROUND_TIMING`), which the command uses since #817; the same slicing gives the client's own
  figures for the plain-text requests to 0.5%.

### Whole card

Tokens a second, the mean of two starts; in brackets how far apart the starts were.

| measure | no drafting | MTP head, 2 | DFlash2, 7 | DFlash2, 7, rows 5 |
|---|--:|--:|--:|--:|
| agent requests, temperature 0 (server's clock) | 260 | 366 | 280 | 339 |
| agent requests, temperature 1 (server's clock) | 261 | 314 (15%) | 261 | 295 (9%) |
| code, one request | 278 | 425 | 643 | 605 |
| JSON | 280 | 414 | 621 | 566 |
| conversation | 278 | 337 | 307 | 362 |
| prose | 277 | 303 | 217 (10%) | 278 |
| 2 at once, T0 / T1 | 441 / 441 | 550 / 508 | 509 / 479 (12%) | 517 / 493 |
| 3 at once, T0 / T1 | 585 / 588 | 654 / 619 | 531 / 504 (12-14%) | 571 / 582 |
| 4 at once, T0 / T1 | 690 / 692 | 728 / 681 | 609 / 587 (6-12%) | 683 / 683 |
| 8 at once, T0 / T1 | 946 / 924 | 937 / 909 | 861 / 905 (11%) | 944 / 929 |

Drafts a lane at one to four lanes: the head 2, 2, 1, 1; DFlash2 7, 3, 1, 1; DFlash2 at a row budget of 5 4, 1, 0, 0;
from five lanes none of them drafts. Tokens a verify round (the server's counters, one start): the head 2.63 on
code, 2.53 JSON, 2.07 conversation, 1.87 prose, 2.41 and 2.21 on the agent requests; DFlash2 5.43, 5.19, 2.54,
1.89, 2.50 and 2.33; DFlash2 at rows 5 4.12, 3.79, 2.44, 1.87, 2.43 and 2.22. The texts of the agent requests
differ between arms past near ties (1,044 to 1,296 tokens over six requests), so those rows also carry what was
written. The first token of the reused agent prompts was 1.9 s on every arm, beside a KV-disk budget cut to the
0.5 GB its volume had free: no drafter's doing, and not read here.

### 16 GB

Two runs on the RTX 5090 held to a 16 GB budget (`--16gb`: 15,753,940,042 bytes, the expert cache's floor lifted,
1 GiB of n-gram rows, 3 lanes, the model's own on a card without its own profile), each with its own arm of no
drafting. No build ran beside the first (off, the head, DFlash2 at 7 and at rows 5), which is a measurement; the second
(off, the head at rows 3 and 5) is VOID by builds. Tokens a second, the mean of two starts.

| measure | none (1st / 2nd run) | head, 8 rows | head, rows 5 | head, rows 3 | DFlash2, 7 | DFlash2, rows 5 |
|---|--:|--:|--:|--:|--:|--:|
| agent requests, T0 (server's clock) | 232 / 231 | 281 | 282 | 278 | 197 | 243 |
| agent requests, T1 (server's clock) | 226 / 233 | 262 | 268 | 266 | 181 | 218 |
| code, one request | 237 / 236 | 323 | 325 | 320 | 432 | 428 |
| JSON | 259 / 257 | 372 | 361 | 356 | 559 | 485 |
| conversation | 259 / 257 | 307 | 304 | 303 | 280 | 314 |
| prose | 261 / 259 | 281 | 281 | 278 | 215 | 249 |
| 2 at once, T0 / T1 | 370 / 378, 380 / 376 | 357 / 344 | 415 / 390 | 349 / 340 | 417 / 382 | 391 / 389 |
| 3 at once, T0 / T1 | 431 / 432, 429 / 431 | 359 / 375 | 356 / 357 | 357 / 356 | 366 / 355 | 380 / 373 |

A drafter's memory comes out of the expert cache on this budget: the plan held 9.67 GB of experts with no drafting
(an expected hit rate of 88.5%), 9.15 GB beside the head (84.9%) and 9.27 GB beside DFlash2 (85.7%). So a drafter
that steps aside is still slower than none: the head at rows 5 and 3 at three requests, 17%, and at rows 3 at two,
8 to 10%, where at rows 5 its one draft a lane keeps it 4 to 9% faster than none.

### The sampled draft, priced without building it

- **Method.** `crates/core/examples/qwen4_dflash2_sampled_price.rs` on a DFlash2 load of one lane (7 drafts,
  hq-e8-2b), untimed, under the GPU lock. For each of #813's 16 recorded texts (code, Python, prose, English, chat;
  2,048, 8,704 and 25,088 tokens), the target sampled 1,024 tokens after the text at temperature 1, top_p 0.95,
  top_k 20 (a verified run keeps the target's distribution): the chain. One prefill of text and chain gave the
  target's top 20 logits at every chain position, another the drafter's taps; at every chain token, the drafter on
  the card proposed from the taps of the 2,048 positions before it. 16,272 anchors.
- **Estimator** (`ignis_core::sampled_draft::price`, the 27B study's): along the chain, the tokens a round commits in
  expectation, `1 + sum_i prod_{j<i} a_j m_i`. Fixed draft (what this model's sampling lanes verify):
  `m_i = p_i(x_i)`, `a_j = 1[r_j = x_j]`. Sampled draft at the 27B's drafter temperature 0.9 times the request's and
  drafter top-p 0.95: `m_i = sum min(p_i, q_i)`, `a_j = min(1, q_j(r_j) / p_j(r_j))`, q from the selector's
  scores after the chain's token at the column before.

| | fixed draft | sampled draft | gain |
|---|--:|--:|--:|
| pooled, 16 texts | 3.760 | 3.899 | +3.7% (95% over texts, resampled whole: +0.1% to +10.4%) |
| code, 8 texts | 3.854 | 3.882 | +0.7% |
| prose and English, 6 | 3.367 | 3.707 | +10.1% |
| chat, 2 | 4.564 | 4.540 | -0.5% |
| pooled without `en8` | 3.864 | 3.916 | +1.35% |

The median text gains 1.9%. One English text, `en8`, gains 65%: at half its anchors the walk's first draft is one
the target takes with about 9%, while the sampled draft takes nearly all seven. Drafter temperatures of 0.7, 0.8 and
1.0 times the request's give +4.7%, +4.3% and +2.7%, read after the fact.

## Finding

- On the recorded agent requests the MTP head writes faster than DFlash2 at 7 drafts, by 31% at temperature 0 and
  20% at 1, and faster than DFlash2 at a row budget of 5 by 8% and 6%: the head stays `rtx5090`'s drafter.
  DFlash2's 7 drafts are seldom taken there (2.5 tokens a round, against 5.4 on code), and each of its rounds
  verifies 8 columns against the head's 3.
- DFlash2 is the faster drafter for one or two requests at a time on code and JSON (643 and 621 against the head's
  425 and 414). On prose it is slower than no drafting, 22%.
- With several requests at once, the head at 8 rows is faster than no drafting at two and three requests, even at
  four (+5.5% at temperature 0, -1.5% at 1: a close call for a quiet rerun), and steps aside from five, where it
  costs 1-2%. DFlash2 at 7 drafts is slower than none at three and four requests (one draft a lane); a row budget
  of 5 steps it aside from three, where it is within 2.5% of none, and keeps it faster than none at two.
- On a 16 GB budget the head writes the agent requests 21% and 16% faster than none and DFlash2 15% and 20% slower;
  at a row budget of 5 the head stays faster than none at two requests, and from three, stepped aside, its memory
  leaves it 17% slower than none.
- The sampled draft would add 3.7% to DFlash2's tokens a round at temperature 1 on these texts, under #810's 5%,
  and 1.35% without one text: it is not built.

## Implications

- `rtx5090` keeps the head at 2 drafts and 8 rows. `rtx-16gb` takes the head too, at 2 drafts and a row budget of
  5 (ADR 0110): alone it writes the agent requests about a fifth faster than none, two at once stay faster, and from
  three it steps aside, which on this budget still leaves it slower than none by its memory.
- A row of `qwen4-compare` that a client times is a decode speed only for an answer streamed as text; the agent
  rows of the earlier runs, the #810 baseline's among them, are not.
- Code and JSON at one or two requests are where DFlash2 is worth naming; with several requests at once, name a row
  budget of 5 beside it.

## Limits and unknowns

- One build, two starts an arm; the whole card's run and the second 16 GB run VOID by builds: their margins past 5%
  decide, the rest is for a quiet rerun.
- The agent figures come from the starts' logs, by `agent_marks.py` beside them in #817's worktree scratch
  (`.scratch/817/`, with each run's `qwen4-compare.json` and `tables.md`); those tables still print the client's
  span for the agent rows, the definition the command had before #817.
- The 16 GB runs load as the bench does (131,072 tokens of context, 1 GiB of n-gram rows, no profile), not as
  `rtx-16gb` would (40,960 and the whole table where the host has it); the loss at three requests depends on that
  shape. At two requests rows 5 against 8 is a comparison across the two runs.
- Six agent requests, whose texts diverge between arms; DFlash2's window was not swept (a row budget of 5 is a
  window of 4 at one lane, and wrote the agent requests faster than 7).
- DFlash2's tokens a round on conversation (2.54) and prose (1.89) are below the publisher's MT-Bench figure (3.0
  greedy), where code is near its HumanEval one: whether the converted drafter or its taps lose there is open.
- The sampled draft is priced on #813's texts, not on agent turns, along chains of 1,024 tokens after them.

## Follow-ups

- A quiet rerun of the head at four requests at temperature 1, with more agent requests (`--agent-requests`).
- Whether the walk's first draft on `en8`-like text leaves the target's top token (it would cost greedy too).
