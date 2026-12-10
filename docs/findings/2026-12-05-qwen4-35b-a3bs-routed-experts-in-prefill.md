# Qwen4-35B-A3B's routed experts in prefill were latency-bound at a quarter of the card's issue rate; on the integer MMA, weights and inputs in 8 bits, a 2,048-token call takes less than half the time within #810's quality rule, but two of ADR 0056's tests fail on it

- Kind: experiment
- Status: superseded
- Observed: 2026-12-05
- Last verified: 2026-12-05
- Scope: kernel / the routed experts' prefill (`kernel/src/moe_prefill.cu`, and the W8A8 route of #825, whose kernels were not
  merged) at Qwen4-35B-A3B's and Flash-Next's sizes on the RTX 5090; served, the first token of an 8K prompt
- Topic: flash-next
- Related: [GitHub #825](https://github.com/gpillon/ignis/issues/825), [GitHub #810](https://github.com/gpillon/ignis/issues/810),
  [ADR 0080](../adr/0080-on-sm8x-the-trellis-prefill-decodes-each-matrix-once-per-chunk-and-multiplies-on-the-integer-mma.md),
  [the routed experts in decode](2026-12-05-qwen4-35b-a3bs-routed-experts-in-decode.md),
  [the baseline of #810](2026-12-05-qwen4-35b-a3b-baseline-and-what-the-round-kernels-of-819-give.md),
  [the experts' prompt operand prepared once](2026-12-06-qwen4-35b-a3bs-routed-experts-prompt-operand-prepared-once.md)
- Superseded by: [the prompt products at 8 bits after #937](2026-12-10-qwen4-35b-a3b-prompt-products-at-8-bits-after-937.md)
- Summary: RTX 5090, Qwen4-35B-A3B: experts took 259 of 976 GPU ms of an 8K prompt; on s8 x u8 MMA a 2,048-token call 1,757 -> 759 us, served 258 -> 126 ms, KLD 1.0028x; two ADR 0056 tests fail on it, so it was not merged

## Question

How much of a long prompt's first token do Qwen4-35B-A3B's routed experts take, what binds their prefill kernels, and
how much faster are they on the integer MMA with each trellis weight and each rotated input in 8 bits, within #810's
quality rule?

## Evidence

**The budget.** The release server of the 810 integration branch before #825 (rtx5090 profile, a context of 262,144,
hq-e8-2b, a prefill chunk of 2,048, no drafting), traced by Nsight Systems (`--trace=cuda`) on two cold prompts of 8,101
and 8,115 tokens. A prompt's GPU span is 976 ms; each layer runs three calls of 2,048 tokens, one of about 1,957 and
one of one token. The experts family (the `ignis_moe` kernels but the FP8 ones, as #811 groups them) took 286.0 ms on
the main stream and 21.6 ms beside it, the 307 ms of #811's quiet table. Of it the routed experts' gate/up took
140.0 ms and down 117.7 ms, the grouping 1.5 ms, on the main stream; the router 20.9 ms there and 21.6 ms as the next
layer's lookahead beside it, the combine 5.5 ms. The routed windows (grouping, both kernels and the gaps between them)
add up to 272.8 ms a prompt, and the shared expert and the lookahead router overlap 38.6 ms of them: what a faster
kernel can save is between 234 and 273 ms of the 976 (24-28%). A 2,048-token call: gate/up 879 us (6.87e10 FLOP,
78 TFLOP/s, 37% of the 209.5 FP16 peak with an fp32 accumulator), down 743 us (46 TFLOP/s); its weights, 300 MB at
mean K 2.98, read at 185 GB/s, 10% of the 1,792 GB/s roofline.

**What binds the kernels before #825.** Nsight Compute, one launch each at 2,048 tokens: gate/up issues on 26% of its
cycles, and in 72% no warp is eligible; down 25% and 74%. One CTA of 8 warps per SM (67 KB of shared memory): 16.7%
occupancy. Neither the tensor pipe nor the DRAM is near its limit: the kernels wait on their own latencies. From the
code, gate/up and down each redo the input rotation once per output block (down 16 times for an input of 512),
and the wide warp grid decodes each weight tile once per two m16 blocks.

**The microbenchmark.** `ignis_kernel_moe_bench_qwen4 --prefill-only --pool <layer 20> --chunks 1,8,64,512,2048,8192
--skew 0.8`: layer 20's real records (mean K 2.98), each token's 8 experts drawn in proportion to a log-normal
popularity (coefficient of variation of an expert's rows 0.95), a graph of 8 calls replayed 3 times; three runs,
medians, us a call:

| tokens a call | f16 route (before #825) | W8A8 route | W8A8 against f16 |
|--:|--:|--:|--:|
| 1 | 37 | 36 | 1.03x |
| 8 | 89 | 71 | 1.25x |
| 64 | 284 | 218 | 1.30x |
| 512 | 705 | 380 | 1.86x |
| 2,048 | 1,757 | 759 | 2.31x |
| 8,192 | 6,432 | 2,630 | 2.45x |

At 2,048 the W8A8 route runs at 136 TFLOP/s (equivalent, 2 x tokens x 8 x 3 x 2048 x 512) and reads its weights at 398 GB/s; with
uniform routing 1,820 against 708 us. At Flash-Next's sizes (synthetic records, the same skew): 3,238 against 1,415 us at
2,048 tokens, 12,209 against 4,960 at 8,192. Nsight Compute at 2,048: gate/up issues on 42% of its cycles with no warp
eligible in 54%, down 37% and 61%, 33% occupancy (one CTA of 16 warps per SM). A first version with 8 warps of two tiles
each took 936 us at 2,048: the same figures against fp64 at every width, so the same arithmetic.

On the way, the f16 arithmetic on the new tiling (one CTA an item x 256 columns, down's input rotated once in gate/up's
epilogue) was measured as the control: 1,569 us at 2,048, 5,080 at 8,192, but twice as slow below 512 tokens (half the CTAs
on down), and not the f16 kernels' bits (about 95% of the accumulator differed, all inside their fp64 bound): moved into
the epilogue, the suh products and the Hadamard's first sums contract into FMAs differently. Dropped.

**Served again.** The same trace on the release server of #825 (`825-1-f16b61f5`, W8A8 on Qwen4-35B-A3B), the second cold
prompt of 8,115 tokens, kernel times under the tracer: the routed gate/up 140.0 -> 88.5 ms and down 118.3 -> 37.1 ms
(258.3 -> 125.6 ms, 2.06x; a 2,048-token call 879 -> 556 us and 743 -> 225 us); the experts family 286.7 -> 155.7 ms on the
main stream; the prompt's GPU span 972.0 -> 861.5 ms (-11.4%). What remains of the routed windows is 145.3 ms, of which
the shared expert and the lookahead router overlap 36.1 ms. The router's logits (20.9-22.3 ms on the main stream and as much
beside it, a BF16 2048 -> 256 product at about 20 TFLOP/s) are now as large as down. With part of the experts in host RAM
(a simulated 16 GB card: a 9.2 GB expert cache on the card, 12.1 GB of experts in host RAM) the route read two cold prompts
of about 8,100 tokens and answered.

**Quality.** #810's quality rule on #825's final build, each route named by a measurement switch on the same binary (#804's set, the
scratch runner of the gate): on hq-e8-2b, over all 197,440 positions of both sets, the KLD against the original 0.058271
against the f16 route's 0.058110 (1.0028x, the limit 1.05x) and top-1 91.018% against 91.064% (-0.046 points, the limit
-0.5); the worst domain test2048 zh at 1.027x, none above 1.10x; the f16 route's figures are those of the build #821
measured, to the digit. On BF16 KV (#796's rule): the teacher-forced agreement 0.9706 (0.9804 on the f16 route; the floor
0.95) and every domain under its limit (the whole set 1.0048x the f16 route's KLD, top-1 -0.05 points). The probes' teacher-forced mismatches went from 2 to 3 of 102 positions:
rust-hello's one went, math-greedy gained two (its first position among them), explain-reverse kept its first position
with another wrong token.

**ADR 0056's tests.** Its eight speculative tests on Qwen4-35B-A3B (`flash_next_speculative_gpu`, the GPU profile's
rules) and the reuse test against a split cold prefill, on the same binary: on W8A8 six pass and two fail, on f16 both of
those pass. Both failures are one event: four lanes, lane 0, at text index 32-33 a verify round's row picks 332 where the
plain decode row picks 10. `the_default_budgets_rounds_keep_the_wide_budgets_rules`, which holds verify rows to the plain
decode rows at the same text (both on the decode kernels), finds 10 ahead by 22 ulps in the plain row (past 16), and
refuses three more figures of that cell: a logit moved 7.17 (114.75 ulps, past 64) at lane 3, the teacher-forced mean
log-probability -0.155 against spec-off's -0.129 (past 0.02), and on hq-e8-2b a first-draft acceptance of 0.800 against 8
rows' 0.686 (past 0.1). `the_dflash2_drafter_drafts_and_the_text_is_kept_as_lanes_share_the_verify_rows` judges spec-on's
divergence there by the prefill's logits, which agree with plain decode: 10 ahead by 2.44 (19.5 ulps of 0.125). The cells'
drift figures do not widen throughout: the 4-lane BF16 cell's median 3.4 ulps against f16's 0, its p99 49 against 34 and its
maximum 115 against 55, while the 2-lane hq-e8-2b cell's maximum is 16 against f16's 52. So the texts the W8A8 prompts lead
to meet a rare decode-route divergence the f16 texts did not; its cause is not established. The reuse test passes: a
token's prefill bits do not depend on where the prompt is cut. The route was not merged: both models keep the f16 kernels,
and the route is the owner's to decide (#825).

**Tests.** On #825's build, `ignis_kernel_moe_experts_test` at both sizes holds the W8A8 route to its own bound against the fp64 product of the
exactly decoded weights at 1, 3, 64, 257, 2,048 and 4,096 tokens (worst relative L2 1.8-2.5% per token, max 6.7% of the
token's largest output: the weights' and inputs' 8-bit roundings, about 2% at two projections), the same 257 tokens in one
call and in calls of 1, 63 and 193 to the same bits, and a rerun, other slot addresses and two graph replays to the same
bits; the slot traps hold it to trapping on an absent record, an id past the experts and a NaN input (which as an int8 code
would be a finite wrong number). The sm_86 build of the two kernels holds only `IMMA.16832.S8.U8` at 127 and 128 registers
for 512 threads, no spill.

## Finding

Observed:

- Before #825 the routed experts took 259 ms of an 8K prompt's 976 ms on the GPU (24-28% of the critical path), their
  2,048-token calls at 37% (gate/up) and 22% (down) of the FP16 tensor peak with an fp32 accumulator and 10% of the DRAM
  roofline: bound by their own latencies (8 warps a SM, most cycles with no eligible warp) and by work done twice (each
  output block rotates its rows' inputs again, each weight tile is decoded once per two m16 blocks).
- With the trellis decoded straight into u8 MMA fragments (u = round(s / 4) of the codebook's byte sum, one DP4A and three
  PRMTs a four), the rotated inputs in int8 per row and 128 inputs, and an expert's rows x 256 columns a CTA of 16 warps
  that decodes each weight tile once, a 2,048-token call takes 759 us against 1,757 (2.31x) and an 8,192-token one 2,630
  against 6,432 (2.45x), slower at no width from 1 token; Flash-Next's sizes gain as much (2.29x, 2.46x).
- The weights' and inputs' 8-bit roundings add about 2% relative error per token against the exact decoded weights on the
  test's inputs; on the model the KLD against the original moves by 1.0028x over the whole reference set on hq-e8-2b (no
  domain above 1.03x) and top-1 by -0.05 points, and BF16 KV holds #796's rule.
- On W8A8 two of ADR 0056's eight speculative tests fail on Qwen4-35B-A3B and pass on f16, both on one event: on the
  texts the W8A8 prompts lead to, a four-lane verify round's row parts from the plain decode row past the policy, a cause
  not established (the cells' drift medians do not widen). The route was therefore not merged: both models keep the f16
  kernels.
- Served (#825's build, W8A8), an 8K prompt's routed experts went from 258 to 126 ms of its GPU time and its GPU span from 972 to 862 ms
  (-11%): 110 of the 133 ms the kernels saved, the shared expert's and the lookahead router's branch now partly exposed;
  the router is now as large as down.

Not observed: a real RTX 30 or RTX 40 card (the sm_86 SASS only), Flash-Next's own quality checks on the route (it keeps
the f16 kernels), the route at a chunk of 8,192 served, and the served speed (the first token's own measurement is the
coordinator's compare of the two builds).

The f16 route measured here is the one before #837, which since prepares each prompt row's operand once and runs the
routed experts' prompt GEMMs two CTAs an SM, with the same bits
([finding](2026-12-06-qwen4-35b-a3bs-routed-experts-prompt-operand-prepared-once.md)): the W8A8 route's gain over
today's f16 route is not measured.
