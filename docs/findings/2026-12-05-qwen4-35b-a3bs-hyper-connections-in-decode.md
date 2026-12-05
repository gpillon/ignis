# Qwen4-35B-A3B's hyper-connections in decode on the RTX 5090: 479 to 1,130 us a round with nothing running beside them, two and a half to six times their bytes' floor, and past one row fewer launches take 1 to 3 us off a mix with the same bits

- Kind: experiment
- Status: current
- Observed: 2026-12-05
- Last verified: 2026-12-05
- Scope: kernel / the hyper-connection mix, inject and MoE combine of Flash-Next's and Qwen4-35B-A3B's decode and
  verify rounds (`flash_next/hc.cu`), at 1 to 8 rows a call
- Topic: flash-next
- Related: [GitHub #823](https://github.com/gpillon/ignis/issues/823), [GitHub #810](https://github.com/gpillon/ignis/issues/810),
  [GitHub #580](https://github.com/gpillon/ignis/issues/580), [GitHub #819](https://github.com/gpillon/ignis/issues/819),
  [the dense FP8 matrices in decode](2026-12-05-qwen4-35b-a3bs-dense-fp8-matrices-in-decode.md),
  [the baseline of #810 and its time budget](2026-12-05-qwen4-35b-a3b-baseline-and-what-the-round-kernels-of-819-give.md)
- Superseded by: none
- Summary: RTX 5090, Qwen4-35B-A3B decode: the HC mixes run alone, 479/714/1,130 us a 1/3/8-row round (floor 193); L2 warming and row splits fail; one combine+inject launch, the inject folded and a wider PDL take 1-3 us a mix at 2-8 rows

## Question

Spec #810 ranks the hyper-connections third in Qwen4-35B-A3B's decode round after #819: 0.33 ms of a 2.69 ms token
with the MTP head. How much of a round could a change of these kernels take off at most, where does a mix's time go,
and which change, keeping the bits or holding #810's quality rule, makes the round faster?

## Evidence

**In the round.** #821's captures of the release server at 810-integration 549b9265 (`nsys profile --trace=cuda
--cuda-graph-trace=node`, one request at a time then four, greedy; `hc.cu` is byte-identical to d59a8240, where this
work started), the median over the graph launches of a round kind, every kernel whose name holds `::hc_`:

| rows | round, us | HC kernels' sum | HC at work | HC alone (nothing else running) | per mix |
|--:|--:|--:|--:|--:|--:|
| 1 | 3,311 | 790 | 485 | 479 (14.5%) | 5.9: down 3.3-5.3, the up a dependent, its tail ~1.4 |
| 3 | 4,507 | 714 | 714 | 714 (15.8%) | 8.7: inject 1.0 + down 3.7 + up 4.1 |
| 8 | 6,804 | 1,130 | 1,130 | 1,130 (16.6%) | 13.8: inject 1.1 + down 5.9 + up 7.0 |

Nothing runs beside a mix: its time at work is its critical-path time (where #821's dense family overlapped side
branches). The launch gap inside a graph is 0.06-0.13 us. A mix reads 4.27 MB (mix_down and mix_up 2 MiB each, already
FP8 row-scale in the artifact, block_inject 64 KiB and hc_norm 16 KiB in BF16), 82 mixes a round: about 346 MB, a
floor of 193 us at 1,792 GB/s; the mixes run at 2.5, 3.7 and 5.8 times it. Past one row the MoE combine (`combine_kernel`,
3.9-4.8 us, counted under the experts) and the inject (1.0-1.1 us) each take a launch before the mix; at one row both
ride the mix's down launch (#306).

**A mix in sequence.** `ignis_kernel_flash_next_hc_qwen4_bench` (this work: the HC bench at Qwen4-35B-A3B's 4 x 2048,
rank 256), 48 mixes a graph over 24 weight sets (no L2 reuse), 25 replays, the median; it reproduces the trace (8.04
against 8.0 us at three rows, 12.95 against 13.1 at eight). us a mix:

| rows | today | weights hot in L2 (1 set) | the up launch a dependent at every width | rows split over CTA groups (best) |
|--:|--:|--:|--:|--:|
| 1 | 4.78 | 3.84 | 4.78 | - |
| 2 | 7.02 | 5.30 | 6.11 | 6.55 |
| 3 | 8.04 | 6.31 | 7.40 | 7.9 |
| 4 | 9.12 | 7.78 | 9.42 | 8.75 |
| 8 | 12.95 | 11.89 | 14.83 | 12.9 |

Flash-Next's build (2560, rank 320): 6.75 / 8.99 / 10.10 / 11.42 / 17.24 us today at 1 / 2 / 3 / 4 / 8 rows; the
dependent up 8.05 at two rows, 11.06 at three. Nsight Compute (`--cache-control all`, one cold call, unmodified clocks,
so its durations are not times): the down launch 132 CTAs of 256 threads on 170 SMs (54 / 91 / 120 registers at 1 / 3 /
8 rows, 2 / 2 / 1 CTA a SM), the up launch 128 CTAs; about two warps a scheduler, the top stall a long scoreboard on
global loads.

**The candidates** (the design was written before #580 was read; `.scratch/823`). The gates of the first three were
written before their runs; the rule that decided (a), (b) and (c), faster at each width where taken, was set after the
first batch had measured them, and their product code was written while that batch waited for the card. The design's
rule for a one-launch mix, 10% a mix at one row and 20% at three and eight, is not met by them: 0% at one row, 9-16%
at three, 0-8% at eight (the table below). The binding gate for them is #811's served table:

| candidate | the same bits | gate | measured | verdict |
|---|---|---|---|---|
| the next mix's weights warmed into L2 | yes | >= 1.0 us a mix at one row, 1.5 at three | ceiling 0.94 / 1.73 / 1.06 at 1 / 3 / 8 rows (hot against cold, before any prefetch cost); #580 measured the real thing a loss | dropped |
| a call's rows split over row groups of CTAs | yes | faster at the widths it takes | +-0.3 us, slower at 6-8 rows (one compiler ran beside this batch) | dropped |
| one launch a mix, a counter hand-off | yes | >= 10% at one row, 20% at three and eight | not built: its gain over the dependent up is the hand-off; the dependent up loses from four rows, the hot ceiling bounds its fetch, #580 rejected a single-launch mix | not built |
| (a) the combine and its inject in one launch past one row | yes | faster at every width 2-8 | 1.0-2.1 us a mix after a combine, every width 2-8, both models | kept |
| (b) the inject folded into the overlap down past one row | yes | faster where taken | 0.5-0.8 us at 2-4 rows (Qwen4), 0.5 at 2 (Flash-Next), level at 3 (-0.12 and +0.09 in two runs); 0.2-1.0 and 0.2-2.1 us slower past them | kept up to 4 rows (Qwen4), 2 (Flash-Next) |
| (c) the up launch a dependent past one row | yes | faster where taken | 0.6-0.9 us at 2-3 rows (Qwen4), 1.0 at 2 (Flash-Next); slower past them | kept up to 3 rows (Qwen4), 2 (Flash-Next) |
| fewer bits for mix_down / mix_up | no | #810's quality rule | not run: the matrices are FP8 already; their DRAM time is the 0.94-1.73 us ceiling above | not a candidate |
| tensor cores for the up at eight rows | no | width invariance (ADR 0056) | not run: #821 showed a route that changes with the round's width changes DFlash2's text | not a candidate |

**Kept, against today's.** The committed build (538eb717: (b) up to four rows on Qwen4-35B-A3B) against d59a8240, the
same bench, two interleaved passes, the median, no compiler running; us a mix, after an inject, after a combine and
its inject:

| rows | mix, today | with them | after an inject, today | with them | after a combine, today | with them |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | 4.75 | 4.75 | 5.19 | 5.20 | 6.02 | 6.02 |
| 2 | 7.04 | 6.12 | 8.14 | 6.05 | 11.48 | 8.37 |
| 3 | 8.09 | 7.39 | 9.15 | 8.07 | 11.48 | 9.63 |
| 4 | 9.18 | 9.27 | 10.77 | 9.86 | 12.73 | 11.52 |
| 8 | 12.87 | 12.89 | 14.03 | 14.00 | 16.55 | 15.25 |

From five rows a mix after an inject runs today's route in both builds (their spread there reached 0.6 us). The build
before it, with (b) at every width, in three passes: after an inject 11.15 to 11.38 us at five rows and 14.03 to 15.00
at eight, so (b) stops at four; on Flash-Next it read 10.08 to 8.25 at two rows and 11.24 to 11.13, then 11.21 to 11.30
in two more passes, at three, so it stops at two there (55a0ef4f). Flash-Next, the committed build: a mix 8.91 to 8.00
at two rows, unchanged from three; after a combine 12.66 to 10.41 at two rows, 13.99 to 12.75 at three, 21.27 to 19.80
at eight. The prototype of (a) against a combine left alone and its inject folded (the other way to save the launch)
won at every width from three rows.

**In the round again, at the end.** The same capture of the release servers before (d59a8240) and after (538eb717),
one after the other on the same card (a compiler ran beside part of the first), the HC kernels together with the MoE
combine (which (a) takes into an `hc_` launch), the time nothing else runs, us a round:

| rows | before: round | HC + combine alone | after: round | HC + combine alone |
|--:|--:|--:|--:|--:|
| 1 | 4,161 | 499 | 4,077 | 489 |
| 3 (MTP) | 5,562 | 853 | 5,340 | 760 |
| 4 (four lanes) | 5,810 | 906 | 5,610 | 847 |
| 8 (MTP, four lanes) | 8,054 | 1,256 | 7,919 | 1,207 |

The one-row round, which runs the same kernels in both builds, moved 2% between them: the rounds' totals carry that much
noise in this session, their HC parts less. The MoE combine took 4.0 us a call at three rows before (`combine_kernel`,
then a 1.0 us inject); the joint launch takes 3.9 (`hc_combine_inject`, 38 a round), against about 2.3 us for a combine
in the bench.

`test_flash_next_hc.cu` holds every output of (a), (b) and (c) (x, the injection weights, the residual, the combined
y, the zeroed accumulator) to the route each replaces, bit for bit, eager and from a captured graph, at 1 to 8 rows,
at both models' geometries, and at every width with the up launch forced plain as a card below compute capability 9.0
runs it; hc.cu compiles for compute_86 with no programmatic-dependency instruction.

## Finding

Observed: in Qwen4-35B-A3B's decode round no other kernel runs while a hyper-connection mix does, so the mixes'
479, 714 and 1,130 us a round at one, three and eight rows (14.5-16.6% of it) are what a change of them could take off
at most, less a floor of about 193 us for their 346 MB. With their weights already in the L2 a mix is only 0.9-1.7 us
faster; splitting a call's rows over more CTAs gains nothing. Three changes that keep every bit are faster where they
are taken: past one row a combine and its
inject in one launch (1.0-2.1 us a mix after a combine at 2-8 rows), the inject folded into the mix (0.5-0.8 us at 2-4
rows) and the up launch as its down launch's dependent (0.6-0.9 us at 2-3 rows); at one row nothing changes.

Observed in the round: the HC kernels and the MoE combine, the time nothing else runs, 853 to 760 us a three-row round
(-93 us, 1.7% of it), 906 to 847 at four rows (-59), 1,256 to 1,207 at eight (-49), one row unchanged (499 and 489).

Inferred: from the bench, at three rows these take about 115 us off a round (40 mixes after a combine at 1.8 us, 40
after an inject at 1.05), at four about 64, at eight about 52; the captures measured 93, 59 and 49. What grows with a
call's rows is then the work every CTA does for each row, spread over SMs the launches already fill, not a CTA's own
serial chain (the row split, which shortens that chain, gained nothing); this was not profiled. What a served round
gains is #811's command's to say: the rounds with drafting and several lanes, not one lane without drafting.

## Implications

- #823 keeps (a), (b) and (c) in `hc.cu` with no switch of their own (fusion.h's Inject turns (a) and (b) off with the
  rest of the fold); Flash-Next takes them at once, since they move no bit; the 27B does not run this file.
- A served gain from these is expected with drafting and several lanes only, about 1-3% of a round; drafting off at
  one lane is unchanged. The command's table (#811) decides it, by the coordinator.
- Inferred, not profiled: what is left of a mix keeping the bits is the norm every down CTA computes again, the
  activation every up CTA rebuilds and one hand-off between two launches, so a larger step would need other
  arithmetic (a mix whose rank-256 projections take tensor cores at every width 1-8, so that width invariance holds),
  held to #810's quality rule; it is not built here.

## Limits and unknowns

- The served speed is the coordinator's: release servers `823-0-d59a8240` and `823-1-538eb717` (sha256 in
  `.scratch/810/exes/sha256.txt`) compared by #811's command on a quiet card. Served greedy on Qwen4-35B-A3B, two
  requests alone and four at once, drafting off and with the MTP head, the two builds wrote the same text, 12 of 12. The figures here are kernel times under
  the GPU lock on a host where other worktrees built at times (each batch counted the compilers running).
- The round's HC times before any change are #821's capture of 549b9265, whose hc.cu is this work's starting point;
  the end captures ran on a busier card (a one-row round 4,161 us against 3,311 there), with one compiler beside part
  of the first build's: compare them with each other, not with #821's.
- Why the MoE combine takes about 4 us a call in the served round and about 2.3 in the bench is not known: its 24
  CTAs at three rows recompute their row's gate, and the round's accumulator and the shared expert's output come from
  other streams. Nsight Compute gave no usable split of a mix's time (its cold single calls ran at idle clocks).
- The combine and the inject past one row move from the experts' group of #811's budget to the HC group, since
  `hc_combine_inject` holds `::hc_`: compare the two groups together across this change.
