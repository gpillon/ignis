# Qwen4-35B-A3B's dense FP8 GEMVs at 4 to 8 rows on the RTX 5090: two warps sharing a pair of rows, and a cheaper BF16 conversion, take 12% off the round's matrices at 8 rows with the same bits

- Kind: experiment
- Status: current
- Observed: 2026-12-16
- Last verified: 2026-12-16
- Scope: kernel / the sized paired FP8 GEMV (`fp8_gemv_paired_sized_kernel`, `kernel/src/fp8_linear.cu`), its launch
  plan (`launch_plan.h` `paired_gemv_shape`) and its products (`kernel/src/fp8_gemv_rows.cuh`)
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/980, https://github.com/gpillon/ignis/issues/975,
  [the dense FP8 matrices in decode](2026-12-05-qwen4-35b-a3bs-dense-fp8-matrices-in-decode.md),
  [the GEMVs as programmatic dependents](2026-12-07-qwen4-35b-a3bs-dense-fp8-gemvs-as-programmatic-dependents.md)
- Superseded by: none
- Summary: RTX 5090: from 4 rows on, two warps each summing half of a row pair's tokens, and BF16 pairs made fp32 in 2 instructions, take Qwen4's dense GEMV chains 12% down at 8 rows and 7-8% at 4, same bits; Flash-Next 7% and 4%

## Question

At 8 rows the dense FP8 matrices of Qwen4-35B-A3B's written round reach about 57% of the card's bandwidth, 81% at one
row. Which part of the kernel's arithmetic holds them back at 4 to 8 rows, and can it change with the same bits?

## Evidence

RTX 5090, driver 610.88, sm_120a, under the GPU lock, other agents compiling on the host. `ignis_kernel_fp8_decode_bench
<model> <rows> <replays>`: each kind's calls back to back in one graph, distinct weights, every call the dependent of the
one before. Microseconds for the round's count of calls, the lower of two or more passes, the builds alternated. Raw logs
in `.scratch/980/` of the ticket's worktree.

**The shape**, a sweep in one build ("all": the eight kinds together), R output rows and T tokens a warp, W warps a CTA:

| rows | one warp a pair (R2, all tokens) | R2 T half, W4 | R2 T half, W2 | R2 T quarter, W4 | R4 T half | R4 T quarter, W4 | R1, all tokens | R1 T half |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| 8 | 1,863.5 | 1,662.1 | 1,712.6 | 1,798.6 | 1,705.5 | 1,666.8 | 1,954.1 | 1,952.8 |
| 4 | 1,504.9 | 1,405.1 | 1,440.5 | not run | not run | 1,433.0 | 1,572.7 | not run |

W is the plan's one or two where none is named. At 8 rows the second column wins on every kind but the head (323.7
against 319.1), which keeps one warp a pair.

**The conversion.** In the 8-row kernel's SASS for 2,048 columns an activation word's two BF16 values took three
instructions, a byte permute and two shifts, 960 of its 2,928. A shift and a mask give the same two fp32 values. Alone it
takes 1,861.7 to 1,845.7 at 8 rows, 1,508.6 to 1,486.2 at 4 and 1,326.0 to 1,320.1 at one; with the split, 1,658.7 to
1,614.6 at 8.

**Both, every call of 4 tokens or more but the head split, against the build before**:

| rows | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Qwen4-35B-A3B, before | 1,323.0 | 1,375.0 | 1,452.5 | 1,523.8 | 1,564.8 | 1,667.7 | 1,814.4 | 1,841.7 |
| after | 1,318.4 | 1,369.8 | 1,443.9 | 1,396.6 | 1,450.9 | 1,508.9 | 1,611.9 | 1,622.1 |
| | -0.3% | -0.4% | -0.6% | -8.3% | -7.3% | -9.5% | -11.2% | -11.9% |
| Flash-Next, before | 2,440.8 | 2,533.9 | 2,667.1 | 2,786.1 | 2,831.2 | 2,935.2 | 3,061.6 | 3,187.6 |
| after | 2,438.5 | 2,525.3 | 2,656.0 | 2,678.4 | 2,759.5 | 2,829.5 | 2,872.6 | 2,978.6 |
| | -0.1% | -0.3% | -0.4% | -3.9% | -2.5% | -3.6% | -6.2% | -6.6% |

Qwen4-35B-A3B's kinds at 8 and 4 rows, before / after:

| rows | GDN in | GDN out | q\|k\|v | o_proj | indexer | gate\|up | down | head |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| 8 | 570.3 / 532.7 | 312.9 / 245.9 | 153.3 / 137.7 | 104.2 / 81.6 | 50.7 / 43.2 | 229.5 / 164.6 | 102.2 / 96.0 | 318.4 / 316.2 |
| 4 | 527.9 / 495.1 | 242.2 / 208.3 | 134.2 / 125.7 | 80.7 / 69.4 | 29.7 / 22.9 | 115.7 / 94.8 | 80.4 / 67.6 | 313.1 / 312.7 |

Two cells of the 128 were more than 1% slower, and stayed so over four more passes: Qwen4-35B-A3B's shared down at 7
rows (92.5 to 96.7) and Flash-Next's q|k|v at 5 rows (276.6 to 281.7). As committed those two calls keep one warp a
pair: 92.2 to 92.8 and 276.9 to 273.8, the totals 1,813.6 to 1,610.9 and 2,828.3 to 2,747.0, and Qwen4-35B-A3B at 8 rows
1,842.5 to 1,620.5 (three passes).

**Bits.** On the committed kernel `ignis_kernel_fp8_linear_test` and `_qwen4_test` hold every call of 1 to 8 tokens to the
one-row form's bytes; the GDN and QSA half tests at both models' dimensions and the draft vocabulary's test, whose kernels
share the conversion, pass.

**Served**, the server at `bd303c932` (the kernels of `main`) against this change's, alternated A B B A on a quiet host,
the MTP head drafting, one request at a time, medians. The fixtures are 8 runs of each text a build, the structured one at
temperature 0, conversation and prose at 0.6, the same text by hash; the agent requests are 12 of the recorded ones (the
two that write a few tokens left out), twice a build:

| text | before, tok/s | after | a round before, ms | after |
|---|--:|--:|--:|--:|
| structured (7.6 tokens a round) | 905.8 | 939.8 | 8.41 | 8.10 |
| conversation | 507.9 | 515.2 | 5.12 | 5.04 |
| prose | 405.9 | 410.1 | 4.72 | 4.67 |
| agent requests, temperature 0 | 710.4 | 727.7 | 5.29 | 5.17 |
| agent requests, temperature 1 | 569.2 | 588.5 | 5.11 | 5.01 |

At temperature 1 the tokens a round moved too, 2.91 to 2.95, which is the draws; the round is 2% shorter. The 27B's NVFP4
file wrote three texts of 1,024 tokens at 251.5 to 301.6 tok/s before and 252.9 to 301.5 after, with the same text.

## Finding

- Observed: the split and the conversion take 11.9% off Qwen4-35B-A3B's chains of dense GEMVs at 8 rows, 7 to 11% at 4
  to 7 and under 1% below, with the same bits; Flash-Next's 2.5 to 6.6% from 4 rows on.
- Observed: half the output rows a warp (R1) is slower than today's at both widths, since each activation is then loaded
  and converted for one row; a quarter of the tokens is slower than half.
- Inferred: what held the kernel at 8 rows is one warp's instructions running one after another, not the card's
  arithmetic rate. o_proj has 1,024 pairs of rows for 170 SMs, 6 warps an SM; two warps a pair halve each chain, and both
  ask for the same codes in the same SM. No stamps were taken to show it directly.

## Implications

- From 4 tokens on, a call of at most 64 pairs of rows an SM takes two warps a pair, four warps a CTA; the head (730) and
  every call of 1 to 3 tokens keep one, and so do the two calls named above. The bound was measured on one card between 48 (Flash-Next's in-projection) and
  730 pairs an SM: a card of 36 SMs takes Qwen4-35B-A3B's in-projection (171) unsplit.
- The conversion reaches every user of `fp8_gemv_rows.cuh`: the GDN chain, the draft vocabulary's score and the 27B's
  12-chunk kernel, which Flash-Next's o_proj runs too (200.4 to 198.3 at 8 rows).

## Limits and unknowns

- A chain of equal calls overlaps its ramps and tails as the round does not: served, the round is 1 to 4% shorter.
- The two exceptions are measured cells, named by their shape; why they lose is not known.
- Flash-Next was not timed served, only on the bench.
- One card. The 4-row row before the change was noisy in this table's run (a pass 22% slower); the sweeps' pairs read
  -7.1% there.
- Another form of the E4M3 conversion was not tried: at 8 rows it is 240 of the 2,928 instructions.

## Follow-ups

Left out of #980 by its narrowed scope, none of them measured:

- Fused chains in the captured graph (gate|up then down, the gated delta net's projections) against separate launches.
- The one-row calls of the MTP head's chain, where the ramp and the tail weigh most: q|k|v 12.8 µs, o_proj 6.6, gate|up
  3.6 in the round's trace.
- One form for every width on 8-bit activations with integer dot products after the rotation the prompt's INT8 route
  uses: it moves bits, so it would be an option held to ADR 0082's rule.
