# Qwen4-35B-A3B's routed experts in decode are per-unit work, not bytes, and most of it was for rows that did not select the expert

- Kind: experiment
- Status: current
- Observed: 2026-12-05
- Last verified: 2026-12-05
- Scope: kernel / the routed-expert decode routes (`kernel/src/moe_decode.cu`) at Qwen4-35B-A3B's and Flash-Next's
  sizes on the RTX 5090, alone and served
- Topic: flash-next
- Related: [GitHub #824](https://github.com/gpillon/ignis/issues/824), [GitHub #810](https://github.com/gpillon/ignis/issues/810),
  [GitHub #580](https://github.com/gpillon/ignis/issues/580),
  [the baseline of #810](2026-12-05-qwen4-35b-a3b-baseline-and-what-the-round-kernels-of-819-give.md),
  [the staged kernel](2026-10-08-flash-next-routed-experts-staged.md)
- Superseded by: none
- Summary: RTX 5090, Qwen4-35B-A3B: the experts' decode kernel keeps 80-89% of its time with every expert in the L2; each expert on its selecting rows only, same bits, takes 8 rows from 67.5 to 50.7 us a layer and a served DFlash2 launch 13% less

## Question

Where does the routed experts' decode time go on Qwen4-35B-A3B, how much of a written token could a faster kernel save
at most, and what makes the kernel faster while its experts stay in trellis?

## Evidence

The microbenchmark `ignis_kernel_moe_bench_qwen4` (`kernel/tests/bench_moe.cu` at Qwen4's sizes) times the decode
routes on one layer's real expert records (`dump_expert_pool`, layer 20 of `qwen4_35b_a3b_trellis_3p0-v2.ninfer`, mean
K 2.98), each call routed to experts the calls before it did not touch, the rows of a call sharing 30% of their experts
(`--shared 0.3`), graph-timed, three runs a route; `--trace` stamps each work unit, and Nsight Compute profiled one
launch. Served, Nsight Systems traced (`--trace=cuda --cuda-graph-trace=node`) the release server answering three code
and JSON requests of 600 tokens on the whole card; each expert launch is set against the next mix of its layer, which
also waits for the shared expert's branch and the lookahead router, so its time past their end is what a faster kernel
could save. Raw output: `.scratch/824/` of the #824 worktree.

The register kernel, the route both models loaded, and the selected route (us a layer, the median of three runs):

| rows (distinct experts) | register, from DRAM | register, every expert in the L2 | selected, from DRAM | DRAM floor at 1,792 GB/s |
|---|--:|--:|--:|--:|
| 1 (8) | 19.7 | 15.8 | 19.7 (the register kernel) | 5.3 |
| 2 (11) | 21.9 | 18.0 | 21.9 (the register kernel) | 7.2 |
| 3 (17) | 30.1 | 25.4 | 28.5 | 11.2 |
| 4 (22) | 35.1 | 30.2 | 32.0 | 14.4 |
| 8 (45) | 67.5 | 59.9 | 50.7 | 29.5 |

Flash-Next's sizes, synthetic records: 8 rows (56 distinct) 122.2 to 88.1 us, 3 rows 40.7 to 40.5.

Served (an expert launch at work / on the critical path, us), before #824 (`d8faed85`) and after it: the final build
(`60bde481`, the register kernel below 3 tokens) for DFlash2 and without drafting, and the selected route at every width
(`956cd1f6`, the same code from 3 rows) for the MTP head and the simulated 16 GB card, those two traced while a kernel
build ran on the host:

| drafting, rows a launch | before | after | rounds, before and after |
|---|--:|--:|--:|
| DFlash2, 8 | 52.7 / 48.6 | 45.7 / 42.4 | 504, 504 |
| MTP head, 3 | 32.3 / 30.7 | 31.1 / 29.6 | 1,537, 1,537 |
| none, 1 | 21.2 / 20.1 | 21.0 / 20.0 | 1,801, 1,800 |
| DFlash2, 8, simulated 16 GB | 53.7 / 51.1 | 46.9 / 44.5 | 504, 504 |

With drafting the same requests took the same number of rounds before and after, as the same bits would; without it
one more round graph was traced before. With the selected instantiation at one row too (`956cd1f6`) a launch without
drafting took 22.8 us, which is why the route launches the register kernel below 3 tokens: its own instantiation read
2-3% slower there in the bench as well. The staged kernel (`IGNIS_FN_MOE_STAGED=1`) takes 26.4 us a launch at 3 rows
served, and its round 3% less a token.

## Finding

Observed:

- The kernel is not memory-bound at any width: with every expert in the L2 it keeps 80% (1 row) to 89% (8 rows) of its
  time. The time is its units' work: the operand's rotation, the multiply's latency chain, the gate/up sums (int64
  atomics, one per row and column), the eighth arrival's SwiGLU and down's rotation.
- The register kernel runs every distinct expert on every row of the call, and down keeps the selecting rows' share at
  the end. At 8 rows and 45 distinct experts an expert has 1.4 selecting rows on average: about 80% of the rotations,
  atomics, SwiGLU rows and h rows are for rows nobody reads. Carrying only the selecting rows, compacted, keeps every
  value that is read bit for bit (an MMA output element depends on its own row of A only, each row keeps its own scale)
  and takes the 8-row call from 67.5 to 50.7 us; served, a DFlash2 launch from 52.7 to 45.7 us (the round 4.6% less a
  token where the selected route was the only change, `956cd1f6` against `d8faed85`).
- At 90% of the time on the critical path (0.92 under DFlash2, 0.95 under the MTP head and without drafting), the
  experts' critical-path share of a written token was 0.69 ms of 2.66 under DFlash2 and 0.58 of 2.69 under the MTP head,
  on #811's untraced budget; the selected route takes the DFlash2 figure to about 0.60 ms.
- Dead, recorded: the multiply rolled and fed from shared memory by per-warp `cp.async`, aimed at the instruction-fetch
  stalls (21% of the issue cycles at one row): bit-identical but slower everywhere, 1 row 19.7 to 21.5 us, 3 rows 30.2
  to 33.3, 8 rows 67.3 to 76.4, Flash-Next 8 rows 122 to 177 at one CTA an SM. #580's two attempts on this kernel
  (overlapping the next unit's fetch; trims on a grouped schedule) are dead too.

Inferred: a served round's rows share more experts than the bench's (its 8-row launch takes 52.7 us where the bench's
takes 67.5), so fewer of its rows are wasted and the served gain (13%) is below the bench's (25%).

## Implications

- The selected route is the default for both models; it computes the register kernel's bits, so Flash-Next takes it at
  once and its references stand.
- What is left at 8 rows (43 us with every expert in the L2 against a 29.5 us DRAM floor) is still per-unit work: the
  gate/up rotation redone by each of the eight column blocks of an (expert, split), the split-K's atomics, and the
  eighth arrival's serial SwiGLU; at one row the latency chain of a single wave (15.8 us in the L2 against 5.3 us of bytes).

## Limits and unknowns

- One routing per width in the bench, with 30% of experts shared; the served figures are single traced runs of three
  requests. The served comparison of builds is #810's bench, not this finding's.
- The 16 GB line ran with most of a round in residency's copies (3.3 ms a token), where the kernel's gain is noise.

## The staged route, tried after

The staged kernel beat the selected route at one to four rows in the bench (25.5 against 28.5 us a layer at three rows) and moves the output bits, so
it was tried under #810's gates, on 2026-12-05, as a route for every width the decode takes (launches of at most four rows past four), held to the
register kernel's results within float rounding (worst relative L2 3.4e-05 at one to four tokens). It fails the first gate, ADR 0056's: with the
MTP head, two lanes of four columns at a budget of eight rows keep only 16 teacher-forced rows where the test needs them, because the text with
drafting leaves the text without it; the selected route passes the same test with 44 rows. So it is dropped before its quality and speed gates,
and no product code changes (branch `824-staged`, not merged). A decode kernel that moves bits must keep a lane's answer independent of how many
rows its rounds carry, which neither this route nor #821's tensor cores do.

## Follow-ups

- [GitHub #824](https://github.com/gpillon/ignis/issues/824): the served table of the builds.
