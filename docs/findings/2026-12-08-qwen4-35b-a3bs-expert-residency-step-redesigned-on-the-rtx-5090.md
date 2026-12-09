# Qwen4-35B-A3B's expert residency step redesigned, offloaded, on the RTX 5090

- Kind: experiment
- Status: current
- Observed: 2026-12-08
- Last verified: 2026-12-08
- Scope: kernel: the expert residency's step in a decode round (the lookahead's ranking, the prefetch's placement, the
  next layer's join of the lookahead's branch), Qwen4-35B-A3B under a simulated 16 GB budget against the whole card
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/860, https://github.com/gpillon/ignis/issues/853,
  https://github.com/gpillon/ignis/issues/854, https://github.com/gpillon/ignis/issues/857
- Superseded by: none
- Summary: RTX 5090, Qwen4-35B-A3B at a simulated 16 GB, undrafted: the expert residency's step falls from 0.92 to 0.60 ms a token at 1 request and from 1.10 to 0.95 at 4, writing 8.8% and 6.9% faster, the same tokens

## Question

#854 found the round waiting on the previous layer's prefetch copy the largest part of the offloaded step, and the
lookahead's ranking and the prefetch's placement ahead of that copy on its branch. Re-measured on #857's residency,
what can a step that ranks and places faster, and whose next resolve does not wait for the copy, save at most, and
what does it save?

## Evidence

**The change** (`3f70b34`):

- **The next layer's join, split.** The next layer's resolve waits for the previous layer's prefetch placement only
  (the tables it reads), and runs while that layer's prefetch copy still runs; its relocation and demand copies, and
  the expert op after them, wait for the copy. The prefetch count is cleared by the placement that writes it, no longer
  by the next resolve, which may now run before the copy has read it.
- **The ranking, one block a row.** Each expert's thread counts the experts ahead of it and writes itself at that
  place, in place of a warp a row selecting the best once per place: the same ranking by BF16 value with ties to the
  lower id. In this build a NaN logit ranked after every number (the selection left its place to the order it met it
  in); spec #853's fix pass ranks it as -inf, as the router does, so the lookahead ranks as the router again
  (`rank_key`, `kernel/src/residency.cu`; not yet run on the card).
- **The placement, fewer serial loads.** The free-or-oldest slot's scan loads its slots' owners and stamps four at a
  time and keeps the slot of the block's minimum (no `slot_of` read); a placement loads before it stores; the lookahead
  rows are read eight ids at a time, each candidate's class kept beside it; a dropped candidate takes no barrier.

The prefetch budget is unchanged. The GPU replay that holds the step's slots, hits, misses, evictions and prefetches
to the policy model (`crates/core/tests/expert_residency_gpu.rs`) has not run on this change: it is owed to the
spec's end. What was observed of the policy is the counters below.

**Builds.** BEFORE: the CI build of `bb4dd6c` (#857's residency on the spec's integration branch); AFTER: the CI build
of `3f70b34`, that commit and nothing else on it. Their release `ignis-server`, alone on the card under the GPU lock,
the sessions' quiet window up, an empty config file. #854's loads and requests: arm **A** the simulated 16 GB budget
(offloaded), arm **C** the whole card as served (#856: no step), each started twice in mirrored order (A C, then C A);
per start an untraced load writing three passes at 1 and at 4 requests, and a traced load per count for A (C traced in
the first start).

ms a token, the mean of 2 starts x 3 passes; the step is A - C, the writing speed A's tokens a second (1000 / ms a
token, all lanes together):

| | BEFORE 1 request | AFTER 1 request | BEFORE 4 at once | AFTER 4 at once |
|---|--:|--:|--:|--:|
| A, offloaded | 4.271 | 3.926 | 2.406 | 2.251 |
| C, the whole card | 3.349 | 3.323 | 1.305 | 1.301 |
| **the step, A - C** | **0.922** | **0.603** | **1.100** | **0.950** |
| the writing speed, A, tokens a second | 234.2 | 254.7 | 415.7 | 444.3 |

A's passes spread 4.16-4.43 BEFORE and 3.84-4.03 AFTER at one request, 2.37-2.46 and 2.24-2.28 at four: the two
builds' passes do not overlap. C has no step, and moves by 0.03 and 0.004. At one request A's counters a token are the
same in both builds, pass for pass (misses 6.39, 5.44, 4.93; prefetches issued and used 33.3/13.7, 28.5/10.1,
26.6/9.7; 16.30, 14.70, 13.54 MB moved); at four they move between passes and starts in either build, as the lanes'
rows meet differently. AFTER, A wrote the same text as C in every pass of both starts, at one and four requests.

The parts, ms a token of device time, traced, the mean of the two starts (BEFORE / AFTER):

| part | 1 request | 4 at once |
|---|--:|--:|
| the resolve, the router's selection with it | 0.211 / 0.199 | 0.073 / 0.077 |
| the demand copy | 0.324 / 0.320 | 0.269 / 0.270 |
| the lookahead's ranking (`rank_lookahead`) | 0.365 / 0.154 | 0.087 / 0.052 |
| the prefetch's placement (`resolve_prefetch`) | 0.565 / 0.308 | 0.313 / 0.237 |
| the prefetch's copy (`copy_jobs`) | 1.222 / 1.154 | 1.336 / 1.344 |
| **the round waiting on the previous layer's prefetch copy** | **0.631 / 0.273** | **0.866 / 0.762** |

A layer's ranking takes 4.0 us against 9.4 at one request (5.2 against 8.8 at four rows), its placement 8.0 against
14.6 (24.7 against 31.9). AFTER, a resolve runs beside the previous layer's still-running copy for 0.063 / 0.053 ms a
token (none BEFORE), the resolve itself 0.012 shorter / 0.004 longer.

**What it could save at most** (written before the change, from the BEFORE traces; #854's what-if: each layer's wait
shortened by the time removed ahead of its copy, the rest unmoved), two scenarios: with the ranking at 1.5 us, the
placement at 4 us and the resolve beside the copy, the traced wait 0.627 / 0.864 would be 0.193 / 0.541, at most
about 0.43 / 0.32 ms a token saved; with nothing ahead of the copy at all, 0.174 / 0.533, about 0.45 / 0.33; of the
0.92 / 1.10 the step costs. The floor is the prefetch copy itself, over the link, which this change does not touch.

**Commands.** #854's legs and requests on each build, arms A and C
(`tools/expert-residency-step/leg.sh` with `ARMS="A C" C_TRACED=first`, its README giving the command); the wait by
`ignis-bench step-parts`, whose rule reads it under either join (`docs/agents/testing/bench.md`, "The expert
residency's step in its parts"); the counters a pass by `py/passes.py`, the per-layer times and the what-ifs by
`py/layers.py`, the resolve beside the copy by `py/hidden.py`, and A's text against C's by `py/same_text.py`, in the
same directory.

## Finding

Observed, one request / four at once:

- **The step costs 0.60 ms a token instead of 0.92 at one request, 0.95 instead of 1.10 at four: 0.32 and 0.15 ms
  less, 35% and 14% of it. The writing speed is 254.7 tokens a second instead of 234.2 (+8.8%), and 444.3 instead
  of 415.7 at four (+6.9%).** That is 74% and 47% of the most the change could save in the scenario written for it
  (the ranking at 1.5 us, the placement at 4 us, the resolve beside the copy: 0.43 and 0.32, traced), and 71% and 45%
  of the most with nothing ahead of the copy (0.45 and 0.33).
- The saving is the round's wait on the previous layer's prefetch copy, 0.63 to 0.27 ms a token traced at one
  request (0.36 less, for a step 0.32 shorter) and 0.87 to 0.76 at four (0.10 less, for a step 0.15 shorter); the
  parts on the round's path keep their time (the resolve within 0.012, the demand copy within 0.004). At four the other
  0.05 ms a token is not in the traced wait: noise (A's passes at four spread over 0.09 ms a token BEFORE) or a part
  the trace does not show, not established.
- At four the copy is what is left: 1.34 ms a token of copy, of which 0.76 still holds the round, near the 0.53 floor
  with nothing ahead of it.
- The tokens are unchanged, and at one request so are the policy's counters: the same misses, prefetches and bytes
  pass for pass, and the offloaded load writes the whole card's text. That every decision of the policy is the same
  is the GPU replay's to show, owed.

Inferred, from each part's device time (the parts were not run on and off one at a time; only the whole change was
measured on the round):

- Each part pays by itself: the ranking takes 58% / 40% less device time, the placement 46% / 24% less, and the
  split join lets the resolve run beside the copy for 0.06 / 0.05 ms a token at a cost of at most 0.004. Nothing was
  reverted.

## Implications

Inferred:

- At four requests the round waits mostly on the prefetch copy itself: of its 0.76 ms a token traced, about 0.53
  would stay with nothing ahead of the copy (BEFORE's what-if). Below that, only fewer or smaller copy bytes, or a
  copy started earlier, shorten it; a faster ranking or placement gives at most the difference.
- At one request the 0.60 ms a token the step still costs is about the traced wait (0.27) and the demand copy (0.32)
  together: copies, not the step's own kernels.

## Limits and unknowns

- A profiler's node trace lengthens a token (#854); the parts are read from the kernels' device time and the one wait,
  and the what-if waits assume the main path unmoved: they bound a change's gain, they do not predict it.
- The parts were not switched on and off one at a time: each part's share of the round's saving is inferred from its
  device time.
- Drafting off, as in #854: a verify round's step was not measured.
- What a NaN router logit does to the lookahead was not measured on a served load: this build ranked it after every
  number; the spec's fix pass ranks it as -inf, as the router does, and has not run on the card.

## Follow-ups

- The GPU replay against the policy model and the kernel's residency tests, owed to spec #853's end:
  `make gpu-run CMD='cargo test -p ignis-core --features cuda --test expert_residency_gpu -- --ignored'` and
  `make gpu-run CMD='ctest --test-dir kernel/build -R ignis_kernel_residency_ --output-on-failure'`.
- Flash-Next on the `rtx5090` profile at 1 and 4 requests: not done, by owner decision.
