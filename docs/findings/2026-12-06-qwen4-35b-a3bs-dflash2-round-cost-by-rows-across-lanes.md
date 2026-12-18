# Qwen4-35B-A3B's DFlash2 verify round by its rows at one to four lanes: a column costs each lane's row up to 8 rows, and a round past 8 rows takes about twice a round of 8

- Kind: experiment
- Status: corrected
- Observed: 2026-12-06
- Last verified: 2026-12-06
- Scope: Flash-Next's program's DFlash2 verify round on Qwen4-35B-A3B (`flash_next/speculative.cu`) at one to four
  lanes and row budgets 4 to 20, and the draft length rule across lanes (`crates/core/src/draft_length.rs`)
- Topic: flash-next
- Related: [GitHub #834](https://github.com/gpillon/ignis/issues/834), [GitHub #829](https://github.com/gpillon/ignis/issues/829),
  [ADR 0112](../adr/0112-qwen4-35b-a3bs-dflash2-lanes-verify-the-drafts-that-pay-by-the-chance-the-drafter-states-and-the-measured-cost-of-a-column.md),
  [ADR 0056](../adr/0056-speculation-past-eight-verify-rows-is-numerically-equivalent.md),
  [ADR 0110](../adr/0110-qwen4-35b-a3b-has-two-drafters-its-mtp-head-by-default-which-the-recorded-agent-requests-chose.md),
  [the draft length at one lane](2026-12-05-qwen4-35b-a3bs-dflash2-draft-length.md)
- Superseded by: none
- Corrected by: [GitHub #838](https://github.com/gpillon/ignis/issues/838),
  [the rounds timed again with a round past 8 rows in one launch](2026-12-18-qwen4-35b-a3bs-dflash2-rounds-on-the-rtx-5090-timed-again-with-a-round-past-8-rows-in-one-launch.md)
- Summary: RTX 5090, Qwen4-35B-A3B, DFlash2: to 8 rows a draft column costs 0.071-0.076 of the base a lane; past 8 rows a round took about twice a round of 8, 1.16 to 1.29 times since #986; 3-4 lanes: one draft costs 1.72 plain rounds

## Question

#834: since #829 a DFlash2 lane alone verifies the drafts that pay, and lanes together keep the width's window. To
allot a round's rows across lanes by their chances, what does a verify round cost by its total rows at two to four
lanes, and does #829's cost of a column, measured at one lane, carry to several?

## Evidence

Release build of the `834` branch (223a79d4 plus the rule, whose round shapes are those of 223a79d4),
`qwen4_dflash2_round_costs` (`crates/core/examples/`), under the GPU lock: a DFlash2 load at 7 drafts, four lanes,
hq-e8-2b, the served draft vocabulary, at row budgets 4, 6, 8, 9, 10, 12, 15, 16 and 20; each width from one to
four lanes runs at the window its budget gives it, every lane writing 96 tokens after a 1,536-token reference
window (code, prose, code, prose), the first 4 rounds dropped; a round's wall time includes the host's n-gram
staging. The drafter hands no drafts, so every round commits one token a lane and the lanes keep together; a second
pass whose drafter hands speculation off's text (every round commits about its window) differs by at most 0.9 ms
a round (one lane at 7 drafts, 8.71 against 7.82 ms: the commit of 8 columns). One compiler process ran beside the
start, none at the end; not a declared quiet card. Raw record: `.scratch/834/costs/` of the 810-834 worktree.

Median ms a round, the none drafter (window in brackets):

| lanes | off | 4 rows | 6 rows | 8 rows | 9-10 rows | 12 rows | 14-16 rows | 18-20 rows |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | 3.65 | 6.26 (3) | 7.13 (5) | 7.82 (7) | | | | |
| 2 | 4.56 | 6.78 (1) | 8.30 (2) | 8.52 (3) | 20.00 (4) | 18.38 (5) | 19.15 (6), 19.46 (7) | |
| 3 | 4.99 | | 8.57 (1) | | 19.11 (2) | 19.11 (3) | 20.16 (4) | 22.17 (5) |
| 4 | 5.74 | | | 9.91 (1) | | 19.82 (2) | 20.96 (3) | 22.45 (4) |

- **Up to 8 rows a column costs each lane's row.** One lane: 5.12 ms plus 0.39 ms a draft (0.076 of the line's
  base, #829's 0.076 again). Two lanes at windows 1 to 3: 6.13 ms plus 0.87 ms a draft a lane, 0.142 of the base,
  twice a one-lane column's share (0.071 a row). The rule's `1 + cost * lanes * k` at the default 0.075 gives 0.15.
  Three and four lanes have one window within 8 rows (1), so nothing to price there.
- **Past 8 rows a round takes about twice a round of 8.** At two lanes 18.4 to 20.0 ms from window 4 (10 rows) up,
  against 8.52 at window 3; at three lanes 19.1 ms at window 2 (9 rows) against 8.57 at window 1; at four lanes
  19.8 to 22.5 against 9.91. Past 8 rows the linears take their tensor-core routes and the MoE its decode route in
  launches of 8 rows (ADR 0056); the step is about 10 ms a round, the rows after it about 0.15 to 0.3 ms each.

  > 2026-12-06, [GitHub #838](https://github.com/gpillon/ignis/issues/838): a round past 8 rows now runs in launches of
  > 8 rows, every row with speculation off's bits. The none drafter's 16-row rounds (MTP load, prompt 42, BF16 and
  > hq-e8-2b alike) at four, five and eight lanes took 15.2 to 16.7 ms against 20.7 to 22.1 before, and 8 rows at four
  > lanes 8.5 ms: about 1.8 times a round of 8, where the build before took 2.4 (3 interleaved passes, each 24 to 28%
  > faster). Taken under the GPU lock with no compiler at a run's start, not on a declared quiet card: from the
  > second pass every time of both builds rose about 20%, so each ratio is a pass's own pair. Whether a wider window
  > pays at that cost is not measured again here.

- **A one-draft round at three and four lanes costs 1.72 times a plain one** (8.57 against 4.99 ms, 9.91 against
  5.74): it commits at most two tokens a lane, so it is faster than no drafting only where a lane's first draft is
  taken more than 72% of the time (code 0.91 and JSON 0.80 at one lane, #829; conversation 0.58, prose 0.53).

**The rule across lanes, replayed.** #829's 1,254 recorded one-lane rounds (each round's 7 drafts, their stated
chances and how many were taken; text continuations and chat answers, `.scratch/834/replay/` of the 810-834
worktree), drawn at random into rounds of two to four lanes, 20,000 each, a lane committing `1 + min(taken, k)` at
window k, the round timed at the costs above: the width's window (today), the draft length across lanes (ADR 0112),
a threshold rule made uniform (each lane's leading drafts while their joint chance stays
above a threshold, 2 to 4, the round at the longest within the width's window) and plain rounds. At two lanes, with
#829's served costs (6.44, 7.42, 8.18 ms at windows 1 to 3), the rule commits 1.7% more tokens a ms than the width's
window (code 2.5%, chat 1.7%, the prose continuations 0.9% fewer), the other rule 0.7% more; with this run's costs,
whose window 2 sits close to window 3 (8.30 against 8.52 ms), 0.6% fewer and the same. At three and four lanes every
rule runs window 1, and plain rounds commit 2.2% and 2.7% more tokens a ms than drafting on these texts (whose first
draft is taken 0.68 of the time); on #829's served prose and conversation (0.53 and 0.58) about 12% and 9% more.

**The rule's rounds on the card** (`flash_next_speculative_gpu`, BF16, one prompt on every lane): at 8 rows two lanes
ran windows 1 to 3 as their chances chose; at 16 rows two, three and four lanes ran up to 3, 1 and 1. Each run's text
and the state after it were bit for bit those of draft-free rounds of the same shapes; against draft-free rounds at
the width's window the text parted at token 29 (8 rows) and 11 (16 rows, where the width's rounds are past 8 rows)
and the state by about 247,900 of 248,320 logits: the attention's split by a round's rows (#831), and past 8 rows the
wide routes (ADR 0056). With different prompts at two to four lanes the text held the near-tie rule against the width's
window and against speculation off, the same on a second run.

**Served, before and after.** #811's command (`ignis-bench qwen4-compare`, the 829a bench binary), release servers of
223a79d4 (`834-0-223a79d4`) and of the rule (`834-1-d4992734`), `--drafting dflash2,mtp --at-once 2,3,4 --starts 2
--no-kernels --longest-tokens 0`, the recorded agent requests; not VOID (no build beside it); raw record
`.scratch/834/pair/`. DFlash2, tok/s before and after, temperature 0: 2 requests at once 613.7 and 646.4 (+5.3%,
outside both spreads), 3 at once 660.1 and 680.1 (+3.0%), 4 at once 741.6 and 768.5 (+3.6%, inside the before's 5.8%
spread; +3.1% at temperature 1, outside it); one request code -0.2%, JSON -1.3%, conversation +2.5%, prose +1.2% (the
one-lane rule is unchanged: the spread), the agent requests +6.7% inside the before's 14% spread. The MTP head, whose
code did not change, moved by -3.3% to +2.3%, all inside their spreads. At three and four requests the gain comes from
the rounds two lanes run once the others finish, and from draft-free rounds, after a prompt is read, at one column
rather than the width's window. After the rule DFlash2 wrote 646, 680 and 769 tok/s at two, three and four requests
against the head's 528, 620 and 710, and the agent requests at 362 against the head's 353 (temperature 1: 341 against
324).

## Finding

- **#829's column cost carries to several lanes as a cost a row**: `1 + cost * lanes * k` in rounds of the same
  lanes' base, within 8 rows, at the measured 0.075.
- **No round past 8 rows pays on the RTX 5090**: going from the widest window within 8 rows to any wider one costs
  2.0 to 2.6 times the round. Even on code (#829's acceptance by position, 0.91, 0.81, 0.72, 0.64, 0.54) the wider
  windows commit at most 1.9 times the tokens; only three or four lanes taking every draft, at a budget of 15 rows
  or more, would come out ahead (by 6 to 16%), and two lanes never (7 drafts commit at most twice the tokens of 3
  for 2.3 times the round).

  > 2026-12-06, [GitHub #838](https://github.com/gpillon/ignis/issues/838): past 8 rows a round now costs about 1.8
  > times a round of 8 (above), so this holds for the routes measured here, not for today's.

  > 2026-12-18, [the rounds timed again](2026-12-18-qwen4-35b-a3bs-dflash2-rounds-on-the-rtx-5090-timed-again-with-a-round-past-8-rows-in-one-launch.md):
  > a round past 8 rows reads its dense matrices once (#983, #986) and costs 1.16 to 1.29 times a round of 8 (two lanes at
  > 10 rows to four at 16); served at a 16-row budget, four requests now write code about a fifth faster than at 8.

- **At the default 8 rows only two lanes have a window to choose** (1 to 3), where verifying the drafts that pay
  over all the lanes' chances gains a few percent on these texts and more where drafts are seldom taken: three and
  four lanes run one draft a lane whatever the rule, the cost that keeps DFlash2 slower than no drafting at three
  and four requests on conversation, prose and agent work.
- **Served, the rule is faster at two to four requests at once** (+5.3%, +3.0% and +3.6%) and level alone, the
  most at two requests, the only width with a window to choose at 8 rows.
- **A threshold rule needs rounds of its own shape**: with windows that give each request its own rows (dozens a
  round), its drafts go to the requests that use them; made uniform at 8 rows, it replays within 1% of the width's window.

## Implications

- The draft length across lanes (ADR 0112): a round takes the window that pays over all its lanes' chances at
  `1 + cost * lanes * k`, within the decode route's 8 rows; a row budget past 8 adds rounds no chance pays for.
- DFlash2 at three and four requests is decided by the row budget, as ADR 0110 says (a budget of 5 steps it aside
  from three): no draft length makes a one-draft round of three or four lanes cheaper. What would: rounds that give
  each lane its own rows, or a route past 8 rows that costs a row what it costs within them (each expert read once a
  round), both kernel work beyond the draft length.
- The measured price (ADR 0112, #882, #890): `qwen4_dflash2_round_costs --shaped` times a round at each window at one
  to four lanes under row budgets of 8 and 16, and `RoundCosts` holds the medians. At that time a round of one to
  four lanes goes past 8 rows only where its drafts pay for the step, and replayed on #829's recorded rounds it is
  faster at two to four lanes, so the row cap holds the column cost alone.

## Limits and unknowns

- Short reference windows (1,536 tokens) and the RTX 5090 only; a longer context makes the attention's share of a
  round larger and a column's relative cost smaller.
- The step past 8 rows is the wide routes' on this card and this model; the RTX PRO 6000 found budgets past 8 slower
  on Flash-Next too (ADR 0056), unmeasured here.
- Times taken under the GPU lock with no declared quiet card; one compiler process at the start.
