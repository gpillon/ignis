# Qwen4-35B-A3B's dense FP8 matrices in prefill on the RTX 5090: 42% of their time was one launch shape that filled 16 of 170 SMs, and a tile sized to the call takes them from 310 to 164 ms of a 6,749-token prompt with the same bits

- Kind: experiment
- Status: current
- Observed: 2026-12-05
- Last verified: 2026-12-05
- Scope: kernel / the FP8 row-scale linear's tensor-core route past 8 tokens (`fp8_linear.cu`, `fp8_linear_tiled.cu`),
  every dense FP8 product of a Flash-Next or Qwen4-35B-A3B prefill chunk and the 27B's FP8 calls on that route
- Topic: prefill
- Related: [GitHub #822](https://github.com/gpillon/ignis/issues/822), [GitHub #810](https://github.com/gpillon/ignis/issues/810),
  [GitHub #580](https://github.com/gpillon/ignis/issues/580), [GitHub #811](https://github.com/gpillon/ignis/issues/811),
  [the dense FP8 matrices in decode](2026-12-05-qwen4-35b-a3bs-dense-fp8-matrices-in-decode.md),
  [the baseline of #810 and its time budget](2026-12-05-qwen4-35b-a3b-baseline-and-what-the-round-kernels-of-819-give.md),
  [the image model's kernels on the 5090](2026-10-13-image-model-kernels-on-the-5090.md)
- Superseded by: none
- Summary: RTX 5090, Qwen4-35B-A3B prefill at chunk 2,048: dense FP8 alone 310 of 808 ms (6,749 tokens), 42% of it a 16-CTA launch; tiles sized to the call, same bits, take it to 164 ms and a chunk's bench 92 to 51 ms

## Question

#811's time budget puts the dense FP8 matrices first in Qwen4-35B-A3B's prompt reading: 432 of 992 ms for the first
token of 8,192 tokens. How much of a prompt could a new kernel for them save at most, where does their time go, and
which kernel, keeping the bits or holding #810's quality rule, reads a prompt faster?

## Evidence

**In the served prefill.** The release server of 810-integration 5d38fc3b's product code (820c-3-e6840d51), the
rtx5090 profile's flags of the bench (hq-e8-2b, chunk 2,048, the whole n-gram table, drafting off), under `nsys profile
--trace=cuda`; a warm-up prompt, then a cold prompt of 6,749 tokens (three chunks of 2,048 and one of 605), its
kernels read off the trace (`.scratch/822/trace_fp8.py`, the capture deleted). The kernels' times are valid under the
GPU lock; the window is indicative only: the second capture started with nine compilers at work on the host and its
idle gaps grew (73 to 100 ms), and a served speed is the coordinator's bench's to measure.

| | before (5d38fc3b) | after (53a4a13e) |
|---|--:|--:|
| dense FP8 kernels at work, ms | 330.0 | 182.7 |
| of it alone, nothing else on the card (the critical path), ms | **309.8** | **164.3** |
| the hyper-connection mix's down product, ms | 138.5 | 31.2 |
| GPU busy, ms | 734.6 | 583.5 |
| the prompt's GPU window, ms (indicative) | 807.7 | 683.7 |

Everything runs on one stream but the shared expert, on a side stream beside the router and the routed experts. Before,
the one largest item was the hyper-connection mix's down product, `[rank 256][4 x 2,048]` over a wave of at most 1,024
rows: grid (2, 8), 16 CTAs on 170 SMs, 480 launches, 42% of the family. The mix's two products are about half of what
the budget files under the dense FP8 matrices, none of it under the hyper-connections. Then GDN qkv and QSA q (53.6 ms),
the out projections (30.5), the mix's up product (26.6), GDN z (23.3), GDN a and b (15.2, a 32-row output, 16 CTAs). The
routed experts' and the attention's kernels take the same time in both captures.

**Kind by kind** (`ignis_kernel_fp8_prefill_bench`, kernel/tests/bench_fp8_prefill.cu: each kind at its count a chunk,
a weight a layer, synthetic codes, one graph a kind, median of 10 replays). At chunk 2,048 before: 92.0 ms a chunk,
78.5 TFLOPS, 37% of the card's BF16 tensor rate (209.5; the route's instruction): qkv and q at 154 TFLOPS (74%), z,
out, o 133-135 (64%), the mix's up 107, SwiGLU 126, but the mix's down 17.5 TFLOPS (8%, 39.8 of the 92 ms), a and b 4.3
(2%), k and v 66, the indexer 82. ncu: every launch one CTA an SM (the portable kernel's 66 KB of shared memory are its
SwiGLU epilogue's, sized for the plain form too), 16.7% theoretical occupancy, 0.18 eligible warps a scheduler, the
big shapes at 62% SM throughput with DRAM at 3-6%.

**The other engine** (a design reference, nothing taken): it dequantizes each dense matrix to FP16 on every call and
runs the vendor library's FP16 GEMM with FP32 accumulation, one algorithm pinned per weight shape so a row's bits do
not depend on the chunk; a library GEMM runs near the tensor rate on every shape, the narrow ones included.

**The route built.** The tensor-core route's tiled form (`fp8_linear_tiled.cu`, compiled for the sm_120a set only):
each output's m16n8k16 chain, its operands, its K order and its epilogue are the portable kernel's, only the tiling
changes: 128 x 128 at two CTAs an SM (48 KB), 64 x 64, 32 x 64. Single calls and residual adds past 8 tokens take it
wherever the device holds the image; the SwiGLU form and every other card keep the portable kernel, whose PTX is
byte-identical at sm_120a and sm_86 against the base. The pick: the largest tile no taller than twice the call's
tokens whose grid gives at least 0.6 CTA an SM, else 32 x 64; a sweep of every tile at Qwen4 chunks of 16, 48, 512,
2,048 and 8,192 and Flash-Next's of 2,048 (`.scratch/822/m2`, `m4`) set it, and it picks the fastest tile of every kind
there within noise. A first rule (the largest tile that filled every resident slot) sent 2,048-row outputs to the 64
x 64 tile, whose inner loop runs about 0.6 times the 128 x 128 one's rate, and left four kinds 8-47% slower than the
portable route: dropped.

**Bits.** The FP8 linear CTests hold the call and each of the three tiles to `ignis_fp8_linear_portable` byte for byte
at Qwen4-35B-A3B's and Flash-Next's prefill shapes (GDN qkv, z, a, b, out; QSA q, k; the indexer; the shared expert's
down; the mix's down and up) and the 27B's ([5120][6144] residual add, [6144][5120]), at 9 to 4,100 tokens, in BF16,
fp32 and residual-add outputs: green on both models; with the dispatch held off the same tests fail 18 checks each
(the tiled form not taken), every byte equal. Served, greedy, the base build and a build of the route with its first tile rule
(775fbb93) answer a 40-token prompt and two cold 6,749-token prompts with the same text; the tile does not enter an
output's bits, as the tests above hold at every tile.

**Speed, kind by kind** (the bench, portable route against the served route, three passes interleaved, the median
of each, `.scratch/822/m6`; no compiler on the host in two of the three passes), us a chunk:

| kind (count a chunk) | Qwen4 2,048 portable | tiled | Qwen4 8,192 portable | tiled | Flash-Next 2,048 portable | tiled |
|---|--:|--:|--:|--:|--:|--:|
| GDN qkv (30 / 36) | 13,349 | 11,127 | 48,264 | 41,329 | 23,118 | 19,943 |
| GDN z | 7,705 | 6,530 | 25,165 | 21,469 | 14,506 | 12,432 |
| GDN a, b (each) | 1,842 | 425 | 1,863 | 741 | 2,751 | 639 |
| GDN out | 7,609 | 6,649 | 26,481 | 22,607 | 13,661 | 12,117 |
| QSA q (10 / 12) | 4,464 | 3,728 | 16,034 | 13,698 | 9,610 | 8,152 |
| QSA k, v (each) | 644 | 426 | 1,307 | 1,146 | 970 | 605 |
| QSA o | 2,550 | 2,229 | 8,906 | 7,621 | 4,562 | 4,073 |
| indexer qk | 655 | 508 | 1,330 | 1,166 | 972 | 738 |
| shared gate, up (SwiGLU, portable on both) | 2,699 | 2,698 | 10,710 | 10,676 | 4,047 | 4,047 |
| shared down | 1,519 | 1,282 | 4,891 | 4,080 | 2,297 | 2,020 |
| HC mix down (81 / 97 a wave) | 39,810 | **9,175** | 160,140 | **36,488** | 59,960 | **18,666** |
| HC mix up | 6,491 | 5,213 | 25,728 | 20,866 | 10,485 | 9,085 |
| **a chunk** | **91,869** | **50,828** | **334,003** | **183,705** | **150,585** | **93,942** |
| the head at 16 tokens (aside) | 868 | 854 | 862 | 856 | 1,126 | 1,119 |

No kind is slower at any width measured: Qwen4 chunks of 16 and 48 tokens (37.3 and 37.5 ms to 11.2 and 11.5, the
narrow calls of a wide verify round or a prompt's last chunk) and of 512 (43.1 to 20.1, every kind within +0.4%) are
in `.scratch/822/m5`, one pass each.

## Finding

- Observed: the family's critical path in a 6,749-token prompt read at chunk 2,048 was 309.8 ms of 807.7 (38%);
  with the tiled route it is 164.3 ms, 145.5 ms less, the rest of the GPU's work unchanged.
- Observed: the time was not the tensor cores' rate. 42% of it was one launch shape that filled 16 of 170 SMs, and the
  big shapes lost a quarter of their rate to one CTA an SM.
- Inferred: the gain grows as the chunk shrinks (the narrow shapes' grids shrink with it, and a call of 9 to 48 tokens,
  a wide verify round or a prompt's last chunk, is 3.3 times faster in the bench) and is smallest at 8,192, where the
  big shapes already ran at 78-82% of the rate; the mix's down product stays capped by its 1,024-row wave whatever the
  chunk.
- Inferred: no output bit moves, so #810's quality rule, ADR 0056's wide-round constants and the decode-agrees-with-
  prefill tests read the same logits as before, and Flash-Next and the 27B's FP8 calls on this route take it at once.

## Implications

- The next item of the family is the mix's down product, now 59 us a 1,024-row call on 128 CTAs (0.19 waves, 8%
  achieved occupancy): a tile of 16 tokens would double its warps.
- Past it, the big shapes run at 64-78% of the BF16 rate; only another rate shrinks them further. The 27B's W8A8 GEMM
  (activations to E4M3 per token, block-scaled FP8 MMA) runs a Qwen4 chunk's big shapes 2.5-2.8 times faster in the
  same bench (qkv 4.5 against 11.2 ms, out 2.4 against 6.7), about 20 ms of a 2,048 chunk's 51, but moves every dense
  output's bits: #810's quality rule, Flash-Next off until #826, the owner's call.

## Limits and unknowns

- The served table of the coordinator's bench (`822-1-53a4a13e` against `820c-3-e6840d51`) is the measure of record;
  the captures above are one start each, under nsys.
- The portable route on an RTX 30 or 40 is unchanged and unmeasured here; the tiled route never runs there, and the
  fallback (a build or card with no image of it) has not run on a real card.
- Flash-Next is timed at a chunk of 2,048 only; its 512 and 8,192 chunks, and the served identity on the build with the
  final tile rule (53a4a13e), are left to run (`.scratch/822/gpu-7.sh`).
- The bench's codes are synthetic; the kernels' time does not depend on the values.

## Follow-ups

- A 16-token tile for the mix's down product; the W8A8 route for the big shapes as an owner decision under #810's rule.
