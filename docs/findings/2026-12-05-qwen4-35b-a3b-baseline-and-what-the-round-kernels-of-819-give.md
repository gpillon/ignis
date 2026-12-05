# Qwen4-35B-A3B on the RTX 5090: the baseline of #810, and what #819's round kernels give

- Kind: experiment
- Status: current
- Observed: 2026-12-05
- Last verified: 2026-12-05
- Scope: core / Qwen4-35B-A3B decode and first token on the RTX 5090 and on a simulated 16 GB budget, before and after
  #819's round kernels
- Topic: flash-next
- Related: [GitHub #810](https://github.com/gpillon/ignis/issues/810), [GitHub #811](https://github.com/gpillon/ignis/issues/811),
  [GitHub #819](https://github.com/gpillon/ignis/issues/819),
  [the model measured on the card](2026-12-05-qwen4-35b-a3b-measured-on-the-rtx-5090.md)
- Superseded by: none
- Summary: RTX 5090, 3-bit artifact, whole n-gram table: the build #796 ships writes 216 tok/s alone, 353-362 with MTP on code; #819's kernels give +31% off and +22% MTP (a token 3.29 to 2.69 ms), +16-23% off on a 16 GB budget

## Question

What does Qwen4-35B-A3B decode and prefill at on the build #796 ships, where does a token's time go, and what do #819's
round kernels change? The answer is the baseline every kernel ticket of #810 (#821 to #825) is measured against.

## Evidence

**The runs.** `ignis-bench qwen4-compare` (#811), three runs, each a pair of builds started twice in mirrored order, one
request at a time, on the whole card with a 262,144-token context, hq-e8-2b KV, the 3-bit artifact
`qwen4_35b_a3b_trellis_3p0-v2.ninfer` and the user's config file kept out. None is void: every start held the n-gram rows
below in RAM. The tables and the records are in `.scratch/810/`: `quiet-baseline/`, `quiet-819/` and `quiet-819-16gb/`
(`tables.md` and `qwen4-compare.json` each). The card was quiet: no build ran beside any start.

| Run | Baseline | Candidate | Card | N-gram rows in RAM |
|---|---|---|---|---|
| `quiet-baseline` | `a32b7191`, sha256 `6ab370c177a7` | `aa8fc41a`, `67b08bd42479` | whole | whole table, 11.52 GB |
| `quiet-819` | `aa8fc41a`, `67b08bd42479` | `8ba07ffd`, `3669abe6cc4f` | whole | whole table, 11.52 GB |
| `quiet-819-16gb` | `aa8fc41a`, `67b08bd42479` | `8ba07ffd`, `3669abe6cc4f` | a VRAM budget of 16 GB | 1.07 GB of the table |

**Which build is which.**

- `a32b7191` is the tip of #796's integration: the build #796 ships. Its text kernels are those it ships.
  It has no round clock, so it has no budget to split.
- `aa8fc41a` is the same kernels plus #811's clock (`IGNIS_ROUND_TIMING`). Its budget column is the shipped build's. The clock
  costs 1.3-1.7% of a round under MTP and nothing without drafting (the first run, below).
- `8ba07ffd` is #819's last piece (`aa8fc41a` to `8ba07ffd`), the switches at their default. The switches were removed
  afterwards (`0b27bdc0`) with the same bits, so these figures are the shipped code's.

**The shipped build** (`a32b7191`, from the first run's baseline column; the whole card, tok/s unless said):

| Measure | No drafting | MTP head |
|---|--:|--:|
| writing code, alone | 215.7 | 362.5 |
| writing JSON, alone | 217.4 | 352.9 |
| writing conversation, alone | 216.4 | 286.6 |
| writing prose, alone | 216.7 | 259.4 |
| writing, 4 requests at once | 561.3 | 604.9 |
| agent requests, temperature 0 | 207.5 | 310.1 |
| agent requests, temperature 1 | 207.3 | 285.5 |

The first token of a short prompt takes 0.062 s; of 8,192 tokens, 0.958 s alone and 2.437 s with four requests at once;
of 65,536 tokens, 7.84 s (MTP: 0.063, 0.993, 2.522 and 8.15 s). The recorded agent requests' first token takes 3.34 s,
and 0.214 s when they are sent again and their prompts are reused.

The agent rows are timed by the server's clock, from a request's first token to its end (an earlier version of this finding had
the client's figures, which count a tool call as no tokens and so were inflated). `a32b7191` has no clock, so its two agent
rows are those of `aa8fc41a` (the same kernels; two starts, spread 0.0-0.6%).

**The clock's cost** (`aa8fc41a` against `a32b7191`): with no drafting, +0.3% to +0.7% in the single-request writing rows
(the starts' spread is 0.2-0.5%), -0.2% at four lanes (the agent rows cannot be compared: `a32b7191` has no clock); under MTP, -1.3% to -1.7% on the four alone rows, and -0.7% at four lanes (inside the spread).

**What #819 gives** (`8ba07ffd` against `aa8fc41a`, whole card, whole n-gram table, tok/s):

| Measure | No drafting | MTP head |
|---|--:|--:|
| writing code, alone | 217.0 to 283.3 (+30.5%) | 356.7 to 434.2 (+21.7%) |
| writing JSON, alone | 218.7 to 287.2 (+31.3%) | 347.8 to 425.1 (+22.2%) |
| writing conversation, alone | 217.4 to 283.9 (+30.6%) | 282.6 to 345.6 (+22.3%) |
| writing prose, alone | 217.7 to 285.9 (+31.3%) | 254.8 to 311.2 (+22.1%) |
| writing, 4 requests at once | 561.7 to 703.5 (+25.2%) | 602.2 to 750.9 (+24.7%) |
| agent requests, temperature 0 | 207.6 to 269.2 (+29.7%) | 309.4 to 375.9 (+21.5%) |
| agent requests, temperature 1 | 206.9 to 269.2 (+30.2%) | 284.9 to 347.0 (+21.8%) |

Every first-token row is the same within the starts' spread (8,192 tokens 0.954 s, 65,536 tokens 7.83 s without drafting),
except three of MTP's: the 8,192-token ones are 0.2% and 0.6% faster (one request, four at once), and the agent requests sent again 3.5% slower (0.103 to 0.106 s,
the spread of the baseline's starts being 1.6%).

**A 16 GB budget** (same two builds, the n-gram hot rows at 1 GiB, one run): with no drafting #819 gives +16.1% (code, 195.3
to 226.8) to +22.7% (prose, 201.8 to 247.5) alone, +2.4% at four lanes (338.1 to 346.1) and +16.4% and +16.7% on the agent
rows (184.8 to 215.2, 185.2 to 216.1). Under MTP it gives +7.0% (code) to +16.3% (prose) alone, +1.7% at four lanes and +6.5% and +7.0% on the agent rows (231.1 to 246.1, 216.7 to 231.8). First tokens
are the same: 8,192 tokens 1.82 s, 65,536 tokens 14.2 s without drafting.

**Where the time goes** (the budget the clock gives; each row a share of the round measured from outside):

| Writing, a token | `aa8fc41a`, ms | `8ba07ffd`, ms | 16 GB, `8ba07ffd`, ms |
|---|--:|--:|--:|
| dense matrices in FP8 | 1.01 (31%) | 0.69 (26%) | 0.38 (11%) |
| experts | 0.56 (17%) | 0.61 (23%) | 0.36 (10%) |
| drafting and the commit it rides with | 0.53 (16%) | 0.49 (18%) | 0.33 (10%) |
| hyper-connections | 0.57 (17%) | 0.33 (12%) | 0.15 (4%) |
| experts: which are on the card | 0.17 (5%) | 0.19 (7%) | 1.80 (53%) |
| attention | 0.17 (5%) | 0.16 (6%) | 0.07 (2%) |
| GDN layers | 0.12 (4%) | 0.08 (3%) | 0.05 (1%) |
| KV cache, reading and encoding | 0.11 (3%) | 0.09 (4%) | 0.04 (1%) |
| n-gram rows read from disk | 0.00 | 0.00 | 0.17 (5%) |
| measured from outside | 3.29 | 2.69 | 3.41 |
| the GPU stands idle | 0.03 (1%) | 0.03 (1%) | 0.22 (7%) |

| First token of a long prompt | `8ba07ffd`, ms | 16 GB, `8ba07ffd`, ms |
|---|--:|--:|
| dense matrices in FP8 | 433 (44%) | 232 (12%) |
| experts | 307 (31%) | 199 (11%) |
| attention | 118 (12%) | 83 (4%) |
| hyper-connections | 54 (5%) | 36 (2%) |
| GDN layers | 31 (3%) | 18 (1%) |
| n-gram rows read from disk | 0 | 553 (30%) |
| experts: which are on the card | 3 | 518 (28%) |
| n-gram rows read from RAM | 11 (1%) | 192 (10%) |
| the CPU's work before and between rounds | 17 (2%) | 17 (1%) |
| measured from outside | 992 | 1,871 |
| the GPU stands idle | 40 (4%) | 778 (42%) |

The long prompt's budget is the same before #819 (dense FP8 432 ms, experts 308, attention 118, 994 ms in all): #819's pieces
act on decode and verify rounds of 1 to 8 tokens.

## Finding

Observed:

- The shipped build writes 216-217 tok/s alone without drafting and 353-363 on code and JSON under MTP.
- #819's round kernels take a token's round from 3.29 to 2.69 ms: +30.5% to +31.3% alone without drafting, +21.7% to +22.3%
  under MTP, +25% at four lanes. Prefill is unchanged.
- On the whole card a token's time is dense FP8 matrices 0.69 ms, experts 0.61, drafting 0.49, hyper-connections 0.33, then
  residency, attention, GDN and KV below 0.2 each; the GPU stands idle 1%. A long prompt's first token is dense FP8 44%, experts
  31%, attention 12%.
- On the 16 GB budget the time is elsewhere: 53% of a token is the expert cache's residency (1.80 ms), and 42% of a long
  prompt's first token the GPU stands idle, waiting on n-gram rows from disk (30%) and on residency (28%).

Ranked as the tables give them: for decode on the whole card, dense FP8 first, experts (with the residency bookkeeping)
second, drafting third, hyper-connections fourth; for the first token of a long prompt, dense FP8, then experts, then attention.

Inferred:

- The kernel tickets pay on the whole card in that order (decode #821, #824, then #823; prefill #822, then #825). On a 16 GB
  card the first lever is residency and the n-gram reads, not a kernel: #819 gives 16 GB less (+2% at four lanes) because
  its time is not in the kernels.
- Drafting's 0.49 ms (18%) is the MTP head's round, which no kernel ticket of #810 owns.

## Implications

- `quiet-819` is the number a #821 to #825 candidate must beat: build it against `8ba07ffd` (or the tip that holds it) with
  `ignis-bench qwen4-compare`, the whole table in RAM on every start (the bench voids a run whose starts held different rows).
- Compare a new build with `aa8fc41a`'s budget column, not with `a32b7191`, which has none; keep the clock's 1.3-1.7% under MTP in mind
  when a ticket compares a clocked build with an unclocked one.
- The 16 GB rows say where #820 matters.

## Limits and unknowns

- DFlash2 is not served yet: every table skips it by name.
- The 1M context is not measured here: both builds load at 262,144 tokens.
- The card's temperature was not recorded; the runs ran back to back (14, 14 and 21 minutes), and the spread between a build's
  starts, in brackets in the tables, is the only check on drift (at most 2.0% in the decode rows above; the first token of a short
  prompt and of a reused one reach 8.0%).
- Each figure is two starts of each build, one request at a time but for the rows said to be at once: a spread under 1% says
  the starts agree, not that the figure holds on another day.
- A first pass of this comparison (`.scratch/810/compare-*`) was void or taken with a compiler beside it and is not used. A run of
  `--ngram-hot-bytes auto` once sized two starts at 1.17 GB and the others at the whole 11.5 GB table, from the free RAM at that
  moment; the bench now voids such a run, and these three did not differ.
- The 16 GB rows are a budget on the 5090, behind its own link and memory, not a 16 GB card.

## Follow-ups

- [GitHub #821](https://github.com/gpillon/ignis/issues/821) to [#825](https://github.com/gpillon/ignis/issues/825): the
  kernel tickets, in the order above.
- [GitHub #820](https://github.com/gpillon/ignis/issues/820): the idle time on a 16 GB budget.
