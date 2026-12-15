# Prompt kernels of Qwen4-35B-A3B: the designs that lost in spec #954, and what would reopen each

- Kind: experiment
- Status: current
- Observed: 2026-12-12
- Last verified: 2026-12-12
- Scope: Qwen4-35B-A3B's prompt (prefill) kernels on the RTX 5090 alone: the hyper-connection mixes, the trellis experts' 8-bit route, the dense FP8 products, the sparse attend and the indexer; the code that holds each design that lost
- Topic: prefill
- Related: https://github.com/gpillon/ignis/issues/954, [ADR 0082](../adr/0082-the-gate-is-kld-against-bf16-dflash2-on-against-off-and-the-loop-rate.md), [the read after spec #926](2026-12-10-qwen4-35b-a3b-prompt-read-before-and-after-926.md)
- Superseded by: none
- Summary: RTX 5090 alone: ten prompt-kernel designs of spec #954 lost to the route that won (up to 1.6x slower, or no gain beyond the noise); each has its numbers, its cause, the premise that would reopen it and the commits and switch that hold it.

## Question

Spec #954 built faster prompt kernels for Qwen4-35B-A3B's prompt (prefill) and tried several designs that
did not pay. Which were they, what did each cost against the route that won, why did it lose, what would
have to change for it to win, and where does its code live?

## Evidence

**Everything below was measured on an RTX 5090 alone.** No other card ran any of these designs. Where a section says a
card of another size would differ, that is a projection, not a measurement. Times are medians of three starts
unless a section says otherwise; the spread of the starts is given where the sources give it. "SM" is a
streaming multiprocessor, "IMMA" the integer tensor-core multiply instruction of the 8-bit routes, "bank" the
text bank the spec's served measurements read (ignis's own source and documentation), and "limit" the time the
card's bandwidth or its multiplication rate allows for the same work. A switch named in a section is read at
load, or is a function the tests and benches call, as each section says.

### 1. Hyper-connection norm: the normed rows not written (#958)

- **Tried.** On the 8-bit route, the hyper-connection (HC) row norm does not write its normed rows. The up product
  rebuilds them from the residual, the inverse RMS and the norm weights.
- **Numbers.** Per 1,024-row wave the rebuild saves the norm 3.5 us after an inject and 6.6 us after a combine.
  It costs the up product 4.7-4.9 us (+25%, +16% instructions; L2 traffic 71 to 88 MB). Over a 2,048-token FP8
  chunk it measured 12.64 ms against 12.57 ms for the route that won (+0.5%). After a combine alone it is 0.5-1.5%
  faster.
- **Why it lost.** The up product's epilogue issues the extra instructions at the register file's occupancy (two
  CTAs of 128 registers). An L1 prefetch did not move it.
- **Reopens if** the up product's epilogue has registers or issue slots to spare (a different tile or a card
  with more registers an SM), so that the rebuild's +16% instructions no longer sit on its critical path.
- **Code.** Commit 7ab77ca83, switch `fn_hc_set_row_norm_rebuild(true)` (a function the tests and the bench call;
  default off). Planned: deleted after 0.12.0's release; the commit keeps it.

### 2. Hyper-connection norm: the row look-ahead variants (#958)

- **Tried.** The norm loops over the rows of a wave on one CTA an SM. Two ways to hide the DRAM wait: `ahead = 1`
  loads the next row into registers before the current row's reductions; `ahead = 2` copies the next row's residual
  into shared memory while the current row finishes.
- **Numbers.** Per kernel, a 1,024-row wave, FP8: after an inject 27.54 us without look-ahead against 33.39 with
  `ahead = 1`; after a combine 40.16 against 48.11; plain 24.48 against 29.52. That is 1.7-2.4 us slower plain and
  after an inject and about 6 us after a combine, on every 8-bit form (BF16: level or small). `ahead = 2` with an
  inject or a combine pending is 1-5% slower in the call; with nothing pending it is 1-9% faster and stays the
  default.
- **Why it lost.** The registers and shared memory an SM holds are already in use (the loop's CTA holds 100 KB of
  shared memory); the wait the look-ahead removes comes back as a load/store-queue throttle (6.5-7.0 on the combine
  form) or as fewer resident warps.
- **Reopens if** a card has registers and shared memory to spare beyond this loop's footprint.
- **Code.** Commits 2ab8faedb and f33488691, switch `fn_hc_set_row_norm_loop(on, ctas, ahead)` with `ahead = 1`, or
  `ahead = 2` with an inject or a combine pending. The rest of `ahead = 2`, and the first round's norm (the tests'
  oracle and Flash-Next's route), stay. Planned: the losing variants deleted after 0.12.0's release.
- **The route they are measured against changed at `46a05386e`.** Beside the expert copies the norm launches 128 CTAs
  where it launched 170, and the up product 304 where it launched 336: the same busiest share of rows, the copy's 8
  SMs left free. The numbers above are the loop's own, from before that commit; the 65,536-token read gained 0.8% in
  both orders of the runs, inside their 1.5-1.7% spread. A cap of 112 registers on the loop's CTA lost: at 8,192 rows the
  hyper-connection stage took 2.2% more time alone and 3.5% less beside the copies, where the grids that shipped took
  0.1% less alone and 14.4% less beside them (bench, FP8).

### 3. Hyper-connection up product: three levers (#958, round 4)

- **Tried.** The up product's activation codes written once by the down product; a 128-row up tile; the inject
  weight spread over a row tile's CTAs.
- **Numbers.** Against the route before each (2,048-token FP8 chunks, spread 0.5%): inject spread +1.2-1.6% (INT8
  +0.2-0.6%), codes written once +0.9-1.8% (INT8 +0.5-0.7%), 128-row tile +2.1-2.5% (INT8 +2.4-2.6%). The codes add
  1.0-2.3 us a wave to the down product, while the up product alone gains nothing on FP8 and about 0.9 us on INT8.
  The whole HC stage over #958 went from 461 to 354 ms (-23%) in a cold 65,536-token read,
  same bits.
- **Why it lost.** Not isolated; see the hypothesis below.
- **Reopens if** the up product's epilogue latency chains are isolated and shortened. That is a hypothesis, not
  a measurement: long-scoreboard stalls are 23-32% of the stall samples, and about 2.1 ms a 2,048-token chunk of the
  stage's 1.83x distance from its limit stays there (353.6 against 193.2 ms in a cold 65,536-token read in the bench;
  about 67 ms of the 65,536-token read, about 2.4% of a whole-card read by estimate). The rest of the stage's distance
  is the down product, about 1.6 ms a chunk (128 CTAs on 170 SMs; the work run once a CTA is 41.5% of its samples), and
  the norm, about 0.7 ms.
- **Code.** Commits 6d8b44435 (the levers) and 185d8daf1 (round 3's route default again). The seam is
  `hc_prompt8::set_up_form`; there is no environment switch, since no bits move. Planned: the three variants deleted
  after 0.12.0's release, with `UpForm` and its cases in the tests and the bench; a ticket after it opens the up
  product with a probe that isolates the cause and measures the most the direction can recover, and a round of code
  only if that most is above the served spread.

### 4. Trellis experts: the warp-specialised split on 64-row items (#959, round 1)

- **Tried.** The design the spec named: gate/up's producer warps decode the trellis weights into shared memory and
  consumer warps run the IMMAs.
- **Numbers.** Microseconds a layer at 2,048 / 4,096 / 16,384 tokens, on a bank prompt's routing: the route that
  won 485 / 838 / 3,238; the split 655 / 1,105 / 4,256 (31-35% slower). That route's limit is 162 / 246 / 984.
  Nsight: about half of the split's samples wait on the hand-over.
- **Why it lost.** The decode's issue rate binds, not the phasing. A producer warp and the IMMAs of its consumers share
  one sub-partition's issue slots, so decode and IMMA share the same issue rate, and the fused loop is already at
  their joint limit.
- **Reopens if** decode and IMMA stop sharing issue slots (a card or an instruction form that decodes outside the
  issue stream), or the trellis decode needs fewer instructions. It never ran on an RTX 30 or 40 card. To try it
  there, start from section 5's version, not from this one.
- **Code.** Commits 71b09fad7 and ea9fbdafd, switch `IGNIS_MOE_PREFILL=w8a8-split`. Planned: deleted after
  0.12.0's release, with the switch and its line in the contributor testing guide.

### 5. Trellis experts: the split on 128-row items, its hybrid and the 128-ahead form (#959, rounds 3 and 4)

- **Tried.** The same split rebuilt on 128-row items: `128-split` (four producer warps decode for every column
  tile), `128-hybrid` (the producers decode half, the consumers the rest) and `128-ahead` (each warp decodes the
  next k-block between this one's MMAs).
- **Numbers.** Microseconds a layer at 1,024 / 2,048 / 4,096 / 16,384 tokens against the 128-row tile that won
  (2,754-2,807 at 16,384): `128-split` 1.218 / 1.160 / 1.130 / 1.081 times, `128-hybrid` 1.215 / 1.164 / 1.151 /
  1.136 times. Gate/up alone 309.1 against 239.6 us at 2,048 tokens (29%); 20% at 16,384. `128-ahead` is 4-7.5%
  slower (+19% instructions). Over the whole build the route that won went 485 / 838 / 3,238 to 451 / 747 / 2,739 us
  a layer at 2,048 / 4,096 / 16,384 tokens, and stands 2.6-3.6 times from its limit.
- **Why it lost.** Nsight: the producers deliver 4.0 weights a clock an SM where 4.6 are needed to tie. Probe
  `ignis_kernel_moe_split_producer_bench` (commit e3d3e9235): one producer warp decodes 3.90 weights a clock alone
  and 2.51 beside consumers issuing IMMAs flat out; the consumers' IMMA rate falls from 0.198 to 0.137 a clock an SM
  beside it. The kernel's own main loop runs 1.36 (m = 8) and 1.64 (m = 4), where the two rates meet. Undoing the
  hand-over alone, as an idealisation, ties at 2,048 tokens and has no headroom at 16,384 (call about 3,030 us).
- **Reopens if** one producer warp stops sharing issue with its four IMMA consumers. An sm_120a form with per-role
  register counts (`setmaxnreg`) is estimated at 250-300 us at 16,384 tokens; that is an unmeasured estimate.
  The portable kernel holds four producers at most (96 registers x 640
  threads).
- **Code.** Commits 8eef08c68 (the split forms), cc843d172 (`128-ahead`) and e3d3e9235 (the probe), switch
  `IGNIS_MOE_W8A8_TILES=128-split|128-hybrid|128-ahead`. Planned: the three values, their kernels and their lines in
  the guide deleted after 0.12.0's release; `64`, `down`, `128` and `128-barrier` stay. If this is tried on an RTX 30 or
  40 card, it starts from the commits above and the probe's premise.
- **Also here: the down product's token waves** (commit 0dbcae238, switch `IGNIS_MOE_W8A8_DOWN_WAVE=<tokens>`). Sized
  by the card's L2, they cut DRAM from 721 to 562 MB at 16,384 tokens, yet on the RTX 5090 two waves equal one (1,106
  against 1,112 us) and four are slower (1,160 us); two at 4,096 tokens are 5% slower. The plan's default is on for a
  card under about 85 MiB of L2, with no measured gain on any card (a projection for a 36-SM card:
  -0.5 to +0.5 ms a layer at 16,384 tokens, never measured). Planned: it is measured on a real 16 GB card, and taken
  out if it wins nothing there; the switch stays until then, for that measurement.

### 6. Dense FP8 products: six-bit codes decoded in the persistent GEMM's loader (#957, round 3)

- **Tried.** The persistent W8A8 GEMM's loader decodes a six-bit matrix's codes (the 101 matrices with no free
  bytes to hold them staged once) as it fills the stages, in place of the per-call staging kernels.
- **Numbers.** A 2,048-row chunk of the five dense products: 14.9 ms (14.908 / 14.800 with an fp32 and an FP16
  decode) against 10.6 ms with the codes staged per call (10.633 / 10.601): 1.4 times. At best it gains the staging's
  real cost in the chunk, +0.17 ms (1.6%) at 2,048 rows and nothing at 4,096, where staging is faster.
- **Why it lost.** One loader warp a sub-partition is latency-bound (about 0.27 IPC over about 860 instructions a
  stage); more loader warps or more records in flight need registers the multipliers hold; a decoding loader cannot
  use the TMA copies that won (their +74 loader instructions cost +2-4%). Round 1's 0.94 ms of staging does not hold in the chunk.
- **Reopens if** the loader gets registers beyond the multipliers' (a different warp split), or the staging's cost
  in the chunk grows beyond the 0.17 ms.
- **What staging costs, and what it would take to avoid it.** The 101 matrices that are staged for each chunk hold
  1.19 GB. Keeping them staged would take that from the KV pool (whole card) or from the expert cache (16 GB plan), to
  save about 0.17 ms a 2,048-token chunk (about 5 ms of a 65,536-token read) and nothing at 4,096. Nothing is
  preallocated for them, and the tensor-map descriptors the host prepares are left as they are.
- **Code.** Commits 3d66fb12f and d84a88b47, switch `IGNIS_FP8_W8A8_F6_LOADER=1` (off by default; the six-bit matrices
  without free bytes stay staged per call). Planned: the loader and its switch deleted after 0.12.0's release.

### 7. Producer-written FP8 codes of the up product (#960)

- **Tried.** The HC mixes' up product writes the FP8 codes of x (the up's output) for the products after it:
  `gdn` for the mix before each gated delta net layer, `all` for every mix.
- **Numbers.** The up codes cost 2.7-3.4 us a wave against the 2.8-3.3 us of the quantize pass they remove. At 4,096
  rows `gdn` beat the default 3 of 3 times by 0.09 ms of 32; at 2,048 rows the default was better by 0.04 ms. The
  default (the gated norm's and the gate's codes) took a 2,048-row chunk from 16.18 to 16.07 ms (inside the before's
  16.00-16.30) and 4,096 rows from 32.38 to 32.00 ms (-1.2%); a 4-CTA arm was 5.8 us a wave slower.
- **Why it lost.** The pass the codes remove costs about what the codes cost; there is no net.
- **Reopens if** the up kernel changes structure so that the codes are written at a lower cost.
- **Code.** Commits 7b21f51ed and 24dfbf1cd, switch `IGNIS_PREFILL_PRODUCER_CODES=gdn|all` (`1` is the default,
  `0` the tests' oracle). Planned: `gdn` and `all` deleted after 0.12.0's release.

### 8. Sparse attend: groups of 4 and 8 rows in the Union form (#949, round 1)

- **Tried.** Gather each listed key block once for a group of rows: the Union form (a bitmap merge of the rows'
  lists) with groups of 2 (the pairs, which won), 4 and 8.
- **Numbers.** Real selection lists of a 65,536-token bank prompt, the sum over the call's layers, ms, against the
  per-row form and the pairs. 2,048 rows ending 8,192: per-row 13.42, pairs 9.90, groups of 4 and 8 13.27 and 12.01.
  Ending 32,768: 13.59, 11.39, 17.54, 18.48. Ending 65,536: 13.61, 10.89, 16.60, 16.44. 16,384 rows ending 65,536:
  32.89, 24.52, 33.84, 35.14. Against the pairs the groups of 4 and 8 are 1.21 to 1.62 times slower in every cell
  (computed from this table); against the per-row form they are +22% and +21% at 2,048 rows ending 65,536 and +3% and
  +7% at 16,384 rows. The pairs are 16-26% under the per-row form in all four cells.
- **Why it lost.** The MMAs run on the keys a pair does not list; the form is MMA-bound there. A variant with each
  pair's entries compacted was worse.
- **Reopens if** a card's L2 is so small that the gathers, not the MMAs, bind (the round's plan picked 8 only on a
  2 MiB L2, a projection).
- **Code.** Commit b50633450 (`union_prompt_attend_kernel<4|8>`, reachable from the tests and the bench only). Planned:
  deleted after 0.12.0's release.

### 9. Sparse attend: the Rows form (#949, rounds 2 and 3)

- **Tried.** Each row's own MMAs over a group's union of keys held in shared memory, two producer warps filling the
  ring in order.
- **Numbers.** 16,384 rows ending 65,536, ms a layer: pairs 8.17 (8.09 in round 3), Rows of 8 10.38 (1.27 times). At
  2,048 rows Rows of 8 is 1.11, 1.39 and 1.48 times the pairs ending 8,192, 32,768 and 65,536; Rows of 4 is worse
  everywhere. The limit at 16,384 rows is 3.82 ms (the gathers at the L2's rate).
- **Why it lost.** Four causes in our code: 32-byte copies drive the L2 request rate to 61.5%; the collect loop is
  about 20% of the samples; a 100 KiB ring leaves room for two row warps a sub-partition; the producers reload
  candidates inside each window.
- **Reopens, and it is open but narrow.** The round 3 probe built the lists on the host: with the four causes removed
  the Rows direction measured 7.50 ms (-7.3% against the pairs) with four row warps a sub-partition and 7.15 ms
  (-11.6%) with one warp a row. That holds only if the union and the per-row lists can be built on the card in under
  about 0.59 ms a layer (0.94 for the best arm); that build was not measured. At 2,048 rows no correct arm beats the
  pairs. The net is at most about 1% of a 65,536-token read, inside the served spread.
- **Code.** Commits 5d3298b74 and 04e697e8a (the form), db8af7398 and c56ba8528 (the probe, with
  `kernel/tests/flash_next_rows_ideal.cuh`), switch `IGNIS_FN_PROMPT_UNION=4|8` (the Rows form; `2` is the pairs and
  `0` the per-row oracle). Planned: the Rows code and the values `4` and `8` deleted after 0.12.0's release, `0` and
  `2` kept; the direction stays open on the premise above, with no round now.

### 10. Indexer: the two levers not built (#950)

- **Not built.** Two levers in our code were estimated and left unbuilt: the late score copy (issued late; same bits,
  one site), and the select kernel's two rows a CTA pipelined.
- **Numbers.** Ten layers of the QSA indexer's stage went from about 1,100 to 594-595 ms at about 254,000 tokens, and
  from 88 to 52 ms at 65,536 tokens, with the same bits. The score stays 436-438 ms against a 328 ms limit at about
  254,000 tokens (about 109 ms above it; about 11 ms at 65,536), and the select's serial phases take 66.8 ms of its 120-130 (10.0 ms
  at 65,536). Levers: the late copy 0-19 ms at about 254,000 tokens (0-1.5 at 65,536); the select's two-row pipeline
  about 25-35 ms (2-3 at 65,536). The cut line is at most about 0.3% of a 254,000-token read.
- **Why not built.** The levers are below the spec's cut line and below the served spread; the wave's L2 share (7/8)
  stays a launch-plan constant (twice the share timed the same at 64K and 2.5% slower at 254K).
- **Reopens if** contexts of 256K tokens change the weights of the stages in a read.
- **Code.** None; the commit that attributes the score stage's cycles is 05be6d8b1 (the bench's pipe ladder).

### 11. Persistent FP8 GEMM: the narrower store of the stage release (#957), not built

- **The lever.** The persistent GEMM frees a stage only after its last `ldmatrix`; the race that order allowed in the
  twin kernel of #956 was fixed there by a one-word store, and the same form here would be narrower than the safe
  form that was kept.
- **Its price.** The safe form costs about 2% of the product (9.83 to 10.02 ms at 2,048 rows), about 6 ms of a 65K
  NVFP4 read (0.3%), and the stage stays under main's (472 to 398 ms at the 16 GB plan). The narrower store would
  win that back, and would need the bit tests of the NVFP4 widths run again.
- **Why not built.** 0 errors in 21,000 iterations of the unsafe order is no guarantee, since the PTX memory model does
  not order it, so the safe form stays; the gain is under the cut line.
- **Reopens if** the 2% is worth a rerun of the NVFP4 width bit tests, under the round criterion.
- **Code.** None beyond the kept safe form.

## Finding

The designs above lost for causes the measurements name: issue slots shared by decode and IMMA (sections 4 and 5),
latency in a kernel that cannot hide more without registers (sections 2, 3, 6), and a pass whose removal costs what
the pass cost (sections 1 and 7). That is observed. That the same holds on an RTX 30 or 40 card, or on a card with
more registers an SM or a smaller L2, is an inference, and no section measured it.

## Implications

A premise in a section is what has to change for the design to be worth another probe. Before a new round on any of
them, name that premise, measure the idealised ceiling of the direction first, and open a round only if the ceiling
beats the served bench's spread on at least one class of cards.

## Limits and unknowns

- Every number is the RTX 5090's; projections for a 36-SM card are named as projections.
- The sources gave no number for: the on-card build time of section 9's union and lists, and the speed of an sm_120a
  form with per-role registers in section 5 beyond its estimate.
- The expert prefetch copy as a cluster of 8 CTAs (#956, `copy_blocks` in `ResidencyDesc`, a launch-plan constant) was
  never measured behind a PCIe Gen 5 host, which none of these runs had; it is measured when one is available.
- Section 8's groups are slower than the pairs by 1.21 to 1.62 times; the percentages the build's reports gave
  (+5 to +22%) are against the per-row form, not the pairs.

## Follow-ups

After 0.12.0's release, three issues carry them:

- [#966](https://github.com/gpillon/ignis/issues/966), the cleanup: the deletions marked Planned above, in one pass. Deleted:
  the code and switches marked Planned in sections 1 to 9, the `atoms` value of `IGNIS_FP8_LINEAR_PERSISTENT` (`0` and `1` stay),
  and the probe tools `bench_moe_split_producer.cu`, `bench_bf16_persistent_probe.cu` and `flash_next_rows_ideal.cuh` with
  its Ideal arms of `bench_flash_next_sparse.cu`. Kept: `bench_prefill_graph_launch.cu`, which measures how the driver
  treats CUDA graphs, on which rules of the code in use rest, and `fp8_gemm_persistent_probe.cuh`, which a test and a
  bench in use take.
- [#967](https://github.com/gpillon/ignis/issues/967), the up product: a probe of the hyper-connection up product (section 3).
- [#968](https://github.com/gpillon/ignis/issues/968), the loan and the down waves: measured on a real 16 GB card (section 5).
