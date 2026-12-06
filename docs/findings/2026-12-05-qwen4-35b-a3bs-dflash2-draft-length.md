# Qwen4-35B-A3B's DFlash2 draft length: a round's cost by its columns, its drafts by position, and a drafter's stated chance as the acceptance

- Kind: experiment
- Status: current
- Observed: 2026-12-05
- Last verified: 2026-12-05
- Scope: Flash-Next's program's DFlash2 verify round (`flash_next/speculative.cu`, `flash_next/draft_chance.cu`) and
  the draft length rule (`crates/core/src/draft_length.rs`) on Qwen4-35B-A3B
- Topic: flash-next
- Related: [GitHub #829](https://github.com/gpillon/ignis/issues/829), [GitHub #810](https://github.com/gpillon/ignis/issues/810),
  [ADR 0112](../adr/0112-qwen4-35b-a3bs-dflash2-lanes-verify-the-drafts-that-pay-by-the-chance-the-drafter-states-and-the-measured-cost-of-a-column.md),
  [ADR 0110](../adr/0110-qwen4-35b-a3b-has-two-drafters-its-mtp-head-by-default-which-the-recorded-agent-requests-chose.md),
  [ADR 0056](../adr/0056-speculation-past-eight-verify-rows-is-numerically-equivalent.md)
- Superseded by: none
- Summary: RTX 5090, Qwen4-35B-A3B, DFlash2: a round costs 4.77 ms plus 0.36 ms a verified draft; prose takes 1.9 tokens a round of 7 drafts and writes fastest at 2; the drafter's stated chance is its draft's acceptance within about 0.1

## Question

#829 part 2: DFlash2 verified all 7 of its drafts every round, and its 8-column verify pass cost 74% more than a
plain round, so on prose and conversation it wrote little faster than no drafting at all. What does a round cost by
its columns, how many of the 7 drafts pass by position on each kind of text, and does anything known before the verify
tell a draft that will pass from one that will not?

## Evidence

**A round's cost by its columns.** Release server of 810-integration de9fbc3c (`829a-0-de9fbc3c`), `make
bench-qwen4-compare`'s command alone (`ignis-bench qwen4-compare`, `--profile rtx5090`, hq-e8-2b, a context of
262,144, the whole n-gram table in RAM), arms `off` and `dflash2:rows=N` for N = 2, 3, 4, 5, 6 and 8 (one request:
N - 1 drafts a round), two starts each, `--at-once 2,3,4`, `--no-kernels --longest-tokens 0`; the tokens a round from
the bench's new per-phase counters. A round's time is the tokens a round over the server-clocked tok/s. The DFlash2
starts ran with no compiler beside them; the two `off` starts had other sessions' builds beside them (VOID by the
bench's rule; a plain round's GPU work moves little with a CPU load). Raw record: `.scratch/829a/costs/` of the
810-813 worktree.

| drafts a round (one request) | 0 (`off`) | 1 | 2 | 3 | 4 | 5 | 7 |
|---|--:|--:|--:|--:|--:|--:|--:|
| ms a round, mean of code, JSON, conversation, prose | 3.80 | 5.08 | 5.36 | 5.95 | 6.32 | 6.69 | 7.16 |

A least-squares line over 1 to 7 drafts: 4.77 ms plus 0.362 ms a draft (0.076 of the line's base). A round with one
draft costs 1.34 times a plain one: the drafter's append and proposal ride every round whatever it verifies. At two
requests (rows 4, 6 and 8: 1, 2 and 3 drafts a lane) a round took 6.44, 7.42 and 8.18 ms, 0.87 ms a draft a lane
over a base of 5.6 ms (0.156, twice the one-request share: a column costs every lane of the round).

**The drafts by position, 7 a round** (rows 8, one request; of the rounds that verified a draft at a position, the
share that committed it), and the speed of each fixed number of drafts:

| written | tokens a round | 1 | 2 | 3 | 4 | 5 | 6 | 7 | tok/s at 1, 2, 3, 4, 5, 7 drafts | `off` |
|---|--:|--:|--:|--:|--:|--:|--:|--:|---|--:|
| code | 5.45 | 0.91 | 0.81 | 0.72 | 0.64 | 0.54 | 0.49 | 0.41 | 388, 507, 587, 640, 690, **754** | 263 |
| JSON | 5.05 | 0.80 | 0.70 | 0.62 | 0.56 | 0.52 | 0.49 | 0.45 | 376, 498, 562, 579, 623, **708** | 264 |
| conversation | 2.46 | 0.58 | 0.32 | 0.21 | 0.14 | 0.10 | 0.07 | 0.06 | 315, 371, 379, **391**, 366, 343 | 264 |
| prose | 1.89 | 0.53 | 0.22 | 0.10 | 0.03 | 0.01 | 0.00 | 0.00 | 304, **339**, 319, 296, 287, 266 | 262 |
| agent requests | 2.46 | 0.60 | 0.34 | 0.22 | 0.13 | 0.09 | 0.05 | 0.05 | 305, 357, **364**, 363, 340, 313 | 252 |

(6 drafts, rows 7, was not run; the agent requests' tok/s is the server clock's, temperature 0.)

**The drafter's stated chance.** Each draft's chance, the share its candidate holds of the selector's scores of its
column's 16 candidates after the draft before it (`draft_chance.cu`), read with the drafts on a DFlash2 load that
verified all 7 every round (`qwen4_dflash2_lengths`, the served draft vocabulary, greedy, hq-e8-2b, 256 tokens after
each of 16 texts: the G1 references' four chat prompts, four reference windows of code and prose and eight texts of
#813's dump, code, chat and English, two of which are reference windows again), 1,254 rounds. A draft is tested where
every draft before it was taken:

| stated chance | under 0.2 | 0.2-0.3 | 0.3-0.4 | 0.4-0.5 | 0.5-0.6 | 0.6-0.7 | 0.7-0.8 | 0.8-0.9 | 0.9-0.95 | 0.95-0.99 | 0.99 and up |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| drafts tested | 49 | 215 | 453 | 453 | 341 | 270 | 292 | 323 | 217 | 407 | 891 |
| taken | 0.04 | 0.22 | 0.45 | 0.53 | 0.63 | 0.69 | 0.73 | 0.80 | 0.89 | 0.94 | 0.99 |
| mean chance | 0.17 | 0.26 | 0.35 | 0.45 | 0.55 | 0.65 | 0.75 | 0.85 | 0.93 | 0.97 | 1.00 |

By position, a tested draft is taken 0.68 to 0.82 of the time: the position alone says little, the chance much more.

**A round's width moves its bits.** One lane, BF16 KV, the first G1 prompt, 160 greedy tokens with no drafts (extent
0, every column the anchor) on loads at windows 7, 3 and 1: the run at 3 parted from the run at 7 at token 29, where
the prefill route rates the two picks one BF16 ulp apart, and the run at 1 at token 3, an exact tie; the logits after
each run differed from window 7's in 247,791 and 247,769 of their 248,320 entries. At one width a drafted run and a
draft-free one are bit for bit the same at one lane (windows 1 to 7, the GPU tests of #829 and #815), and so at two
lanes at window 3 (#815's); at two lanes at window 1 (a row budget of 4) the text was the same but the state after
it was not (245,214 logits apart), and at two lanes at window 2 (6 rows, a row budget of 6) the text parted from the
draft-free run's too: the fault three lanes show at window 1, also 6 rows (#829's first part).

**What the narrower windows cost outside the plan.** The release servers before and after, the bench's DFlash2 flags,
eight lanes, `--spec-draft-rows` 8 and 32, `memory.used` 3 s after the load served, one start each: 30,719 against
30,729 MiB at 8 rows (12 verify graph pairs against 4), 30,733 against 30,912 MiB at 32 (43 against 8); the load served
after 14 s both at 8 rows, 13 and 15 s at 32.

## Finding

- **A verified draft column costs about 0.076 of a round's base** on the RTX 5090 at one request (0.36 ms of 4.77),
  and a column costs every lane of the round. The drafter's work rides every round, so a round of one draft is 1.34
  times a plain one.
- **The best number of drafts depends on the text by a factor of three**: all 7 on code and JSON, 4 on conversation,
  3 on the agent requests, 2 on prose, where 7 drafts were no faster than none (266 against 262 tok/s, the latter from starts a build ran
  beside).
- **The chance the drafter states is its draft's acceptance** within about 0.1 across the range (a little above it
  from 0.3 to 0.6, a little below from 0.8 to 0.95), so a joint chance prices a run of drafts before the verify.
- **A round's width is ADR 0056's numerical class**: every logit moves in its last bits with the columns a round
  carries, so a text written at varying widths is the fixed width's only up to near ties, as any drafted text is
  spec-off's.
- The rule built on them (ADR 0112): a lane alone verifies the `k` that gives the most `E(k) / (1 + 0.075 k)`, `E(k)` the
  tokens a round commits at the chances. Replayed over the 1,254 rounds at the measured cost it verifies 3.7 drafts a
  round in place of 7 and commits 3.05 tokens a round in place of 3.26: 12% more tokens a unit of time on those texts
  (code 14%, chat 13%, prose windows 5%); a rule parameter from 0.06 to 0.12 changes that by under 1%, and the bins
  above in place of the chance itself by under 1% overall.

## Implications

- DFlash2's column cost, not its acceptance, is what made it slow on conversation and prose: verifying the drafts
  that pay is worth at least what the best fixed number of drafts of each kind gives over 7, conversation 14%, the
  agent requests 16%, prose 27%, and code and JSON keep their 7 where the drafter is sure.
- The cost is a card's: another card measures its own (`spec.draft_column_cost`).

## Limits and unknowns

- The served gain is the before/after pair's (`829a-0-de9fbc3c` against the rule's build), not this replay's: a
  narrower round still proposes the whole block, which these arms proposed at their own width, so its rounds cost a
  little more than the line above at few drafts.
- The rule runs at one lane only: why two lanes at a narrower window (and three at theirs) leave a state the
  draft-free rounds do not is not known; the text was the same in every run.
- The chance's fit to acceptance is greedy's; a request that samples verifies the fixed draft, whose acceptance by
  stated chance is not measured.
- The chances were read on text continuations and chat prompts the model completes, not the bench's own requests.
- Measured at one and two requests on the RTX 5090 only; a 16 GB card, whose drafter memory comes out of the expert
  cache, is not measured.

## Follow-ups

- The MTP head: its chain would need a stated chance of its own and narrower rounds; not built.
