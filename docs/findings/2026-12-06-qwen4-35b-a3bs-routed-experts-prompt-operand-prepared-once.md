# Qwen4-35B-A3B's routed experts' prompt kernel with each row's operand prepared once, on the RTX 5090

- Kind: experiment
- Status: current
- Observed: 2026-12-06
- Last verified: 2026-12-06
- Scope: kernel / MoE: the routed experts' prefill (ignis_moe_experts_prefill) at Qwen4-35B-A3B's geometry
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/837, https://github.com/gpillon/ignis/issues/811,
  https://github.com/gpillon/ignis/issues/810
- Superseded by: none
- Summary: RTX 5090, Qwen4-35B-A3B: each prompt row's expert operand prepared once, two GEMM CTAs an SM: routed experts 1.75 -> 0.98 ms a 2,048-token layer chunk, a long prompt's first token 10-15% sooner, same output bits

## Question

The routed experts' prompt kernel was the first cost of a long prompt's first token on Qwen4-35B-A3B (#837). Its
64-row tiles prepared their operand (a row's inputs times the expert's sign vector, rotated by the 128-point Hadamard,
scaled by a power of two and rounded to FP16) in every column CTA of the tile: 4 times for gate/up, 16 times for down.
What does preparing each row's operand once, a GEMM that streams it with the weights, and then a deeper pipeline or more
warps an SM save, without moving a bit of the output?

## Evidence

- Builds: the column route as it was (7628e226), and the prepared route (6e4e316c, 851604f9, 04c59f0b on branch
  `837-experts`): a launch where one warp prepares each sorted row's operand and scale into the MoE workspace (64 MiB
  more at the 2,048-token chunk), then GEMM CTAs that stream operand and weight tiles through a three-stage `cp.async`
  pipeline, an item's output blocks side by side. Flash-Next keeps the column route.
- Bits, five checks:
  - `kernel/tests/test_moe_prefill_route.cu` runs both routes on the same inputs, 1 to 4,096 tokens, four routings
    (random, three experts shared with the token before, every token on the same experts, one expert in every token),
    inputs whose magnitude changes from token to token and an all-zero token, at both models' geometries, and compares
    the fixed-point accumulators bit for bit.
  - The microbenchmark below compares the routes' accumulators bit for bit before it times them: 1 to 4,096 tokens,
    layer 20's, ideal and uniform routing.
  - A digest at 7628e226, 6e4e316c (it differed) and 04c59f0b, on the real artifact, BF16 and hq-e8-2b KV: every row's
    prefill logits over a 4,500-token span, every layer's attention input over 2,300 tokens, greedy texts and round
    logits with speculation off, the MTP head and DFlash2, one lane and four.
  - Every speculative GPU test of `flash_next_speculative_gpu.rs` on Qwen4-35B-A3B, its printed texts compared line by
    line with 7628e226's.
  - The column kernels' SASS at both models' geometries, 7628e226 against the branch.
- Kernel time: a microbenchmark of the routes on the same expert pool (`.scratch/837e/mb/xb.cu` of the #837
  worktree), the routing of layer 20 recorded from a served 8,192-token prompt, ideal routing (each expert 64 rows of a
  2,048-token chunk) and uniform routing; 30 calls a cell, the median; three runs on a quiet host under the GPU lock (no
  compiler running), the medians within 1% of each other unless a range is given.
- Served: #811's comparison bench (`ignis-bench qwen4-compare`, drafting off, three starts a build, mirrored) against a
  release build of 7628e226, on a host with no compiler running. Logs: `.scratch/837e/pair-2-t1/`, `pair-3-t1/`.

Microseconds a layer's 2,048-token chunk (gate/up and down, the grouping and the preparing launches included):

| routing | column route | prepared, one CTA an SM | prepared, two CTAs an SM (04c59f0b) |
|---|--:|--:|--:|
| layer 20's | 1,752 | 1,058 (0.60) | 984 (0.56) |
| ideal | 1,608 | 968 (0.60) | 873-880 (0.54) |
| uniform | 1,713 | 984 (0.57) | 902-919 (0.53) |
| layer 20's, 16 tokens | 156 | 136 (0.87) | 139-142 (0.90) |
| layer 20's, 64 tokens | 281 | 225 (0.80) | 203-210 (0.73) |
| layer 20's, 257 tokens | 510 | 314 (0.62) | 274-300 (0.54-0.58) |

Variants of the prepared GEMM, the ratio of their time to the one-CTA build's at 2,048 tokens, layer 20's / ideal (the
last three also compared bit for bit with the column route, 1 to 4,096 tokens, three routings: the same):

| variant | ratio |
|---|--:|
| two stages, or four stages of 4 k-tiles, against three of 8 | 0.98-1.00 / 1.00-1.02 |
| down's CTA 256 columns wide against 128 | 0.99-1.00 / 1.00 |
| two CTAs an SM (4 k-tiles a stage, the accumulators through shared memory 32 rows at a time) | 0.94-0.95 / 0.91-0.92 |
| every warp on all 64 rows (a weight fragment decoded once a CTA, not twice), one CTA an SM | 0.99 / 0.96-0.98 |
| both of the last two | 0.93 / 0.88 |

Served, seconds (in brackets how far apart a build's starts were):

| first token | 7628e226 | one CTA an SM (851604f9) | 7628e226 | two CTAs an SM (04c59f0b) |
|---|--:|--:|--:|--:|
| 8,192 tokens, one request | 0.815 (1.1%) | 0.727 (1.7%), -10.9% | 0.831 (6.1%) | 0.721 (5.8%), -13.2% |
| 8,192 tokens, 4 at once | 2.053 (0.8%) | 1.825 (0.6%), -11.1% | 2.128 (10.5%) | 1.811 (3.4%), -14.9% |
| 65,536 tokens, one request | 6.654 (0.6%) | 5.932 (0.7%), -10.9% | 6.673 (1.0%) | 5.969 (8.0%), -10.5% |
| the agent requests | 1.635 (0.1%) | 1.443 (1.0%), -11.8% | 1.641 (1.6%) | 1.417 (0.9%), -13.6% |

Decode speed, the short prompt's first token and a re-sent prompt's are the same within the spreads in both pairs.

## Finding

- Observed: the prepared route computes the column route's accumulators bit for bit (the route test at both
  geometries, and the microbenchmark's comparison at each configuration timed), and the digests and the speculative
  tests' texts at 04c59f0b are 7628e226's. The column kernels compile
  to the same SASS as at 7628e226 but for register names and the order of independent integer instructions in one
  weight-decode block of down.
- Observed: preparing the operand once takes the kernel to 0.57-0.60 of the column route at 2,048 tokens, more than
  phase 1's knock-out of the row scales and the rotation (-21.5%) predicted. Inferred, with no profiler pass on the new
  kernels: the column CTAs also loaded the inputs again, 4 and 16 times, and the GEMM now waits on `cp.async` copies of
  FP16 rows rather than on the preparation's loads and barriers.
- Observed: once the operand is prepared, the pipeline's depth and the stage's width do not matter (under 1-2%);
  two CTAs an SM do (5-10%), except at 16 tokens, where they cost 2-7% of the one-CTA build's time (still 0.90 of the
  column route's). Every warp on all 64 rows, which decodes each weight fragment once a CTA instead of twice,
  gains 1-4% alone and 1-4% on top of two CTAs an SM.
- Observed, the trap: the first prepared build's accumulators differed from the column route's in 48-70% of their
  values at 2,048 tokens. The column route's compiled code fuses the even element's product into the rotation's first
  sum and difference (`fma(x0, s0, x1 * s1)`, `fma(x0, s0, -(x1 * s1))`); the preparing kernel, whose loop kept the
  products for the norm, rounded each product first. The same C++ expression compiles to different roundings in
  different code shapes. The preparing kernel now spells the fused form out, and the route test holds the two to each
  other.
- Inferred: much of what is left is set by the number of items (64-row tiles), not by the rows. A fit of the one-CTA
  build's layer-20 and ideal times (the same 16,384 rows in 394 and 256 items) gives about 0.66 us an item and 0.049 us
  a row: layer 20's 394 items, 41.6 rows on average, carry about 260 us of per-item work (the weight tiles' copy and
  decode, the padding rows' MMAs, the pipeline's fill) that full tiles would not.

## Implications

- A long prompt's first token on Qwen4-35B-A3B is 10-15% shorter with the same bits, at 64 MiB more workspace at the
  2,048-token chunk (the KV pool's share of the plan shrinks by that much).
- The bar #837 set for this step, our dense kernel at ideal routing (632 us), is not reached: 876 us at ideal routing,
  56% of the FP16 MMA rate there (50% at layer 20's routing) against the 60-70% aimed at. Much of what is left is per
  item: larger tiles for the experts with many rows, or a cheaper weight decode per fragment, would cut it; the
  pipeline's depth would not.
- Any kernel that must reproduce another's rounding has to reproduce its fused multiply-adds, which the compiler
  chooses by code shape: check the compiled code, or spell the fusion out, and hold the two with a bit-for-bit test.

## Limits and unknowns

- One card (RTX 5090), one artifact (trellis 3.0), CUDA 13.1. Another compiler could fuse the column route differently;
  the route test would then fail rather than let the bits move.
- #811's bench has no cell for 65,536 tokens at 4 requests at once; the second served pair's spreads were wider
  (up to 10.5%) than the first's, and the two builds' served first tokens are within each other's spreads: the
  two-CTA step's 5-10% of the kernel is about 1-2% of the first token.
- No profiler pass on the prepared kernels: the per-item split above is a two-point fit, not a measurement.

## Follow-ups

- #837: the remaining rows of the bit-keeping plan, and the per-item cost above.
