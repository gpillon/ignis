# Qwen4-35B-A3B's dense prompt matrices on FP8 activations: the five wide projections of a 2,048-token chunk take 12.4 ms instead of 33.3 ms on the RTX 5090, at 1.046x the prompt's KLD on hq-e8-2b, within the quality rule, and 1.053x on BF16 KV, just past it

- Kind: experiment
- Status: corrected
- Observed: 2026-12-07
- Last verified: 2026-12-07
- Scope: kernel / Qwen4-35B-A3B's dense FP8 row-scale matrices in a prompt chunk (`kernel/src/flash_next/linear.cu`,
  `model.prefill_dense_activations`) on the RTX 5090; the prompt route's KLD against BF16
- Topic: flash-next
- Related: [GitHub #880](https://github.com/gpillon/ignis/issues/880), [GitHub #866](https://github.com/gpillon/ignis/issues/866),
  [the dense FP8 matrices in prefill](2026-12-05-qwen4-35b-a3bs-dense-fp8-matrices-in-prefill.md),
  [the prompt by stage on the 0.11.3 beta](2026-12-07-qwen4-35b-a3bs-written-token-and-prompt-by-stage-on-the-0-11-3-beta.md),
  [the routed experts in prefill](2026-12-05-qwen4-35b-a3bs-routed-experts-in-prefill.md)
- Superseded by: none
- Corrected by: [#891's finding](2026-12-08-qwen4-35b-a3bs-prompt-rows-read-as-decode-rows-on-hq-e8-2b.md)
- Summary: RTX 5090, Qwen4-35B-A3B, off by default: FP8 activations on 5 dense matrices, a 2,048-token chunk 33.3 -> 12.4 ms; prompt KLD 1.047x on hq-e8-2b from #891 (passes), 1.053x on BF16 KV (past 1.05x)

## Question

A long prompt's dense FP8 matrices take a quarter of its GPU time on the 0.11.3 beta (#867: 146 ms of an 8K prompt, 1.17 s
of a 65K one, at 75% of the BF16 MMA's peak): they multiply FP8 weights by BF16 activations. How much faster are they
with the activations in FP8 too, on the FP8 tensor cores, which matrices gain, and what does it cost the model's
output under #866's quality rule for an option that moves bits?

## Evidence

**The route.** With `model.prefill_dense_activations: fp8` a prompt chunk's FP8 row-scale matrix runs the 27B's
exception route (ADR 0065): the chunk's activations quantized per token to E4M3 (scale amax / 448, codes rounded to
nearest even; `ignis_image_quantize_tokens`), then the W8A8 GEMM on the block-scaled FP8 MMA (`ignis_image_gemm_w8a8`,
tiles of 256 outputs by 128 tokens), its codes and scales in the prefill scratch, which grows by a chunk's codes at the
widest input (4,096) and its scales: 33,587,200 bytes at an 8,192-token chunk. A decode round, a verify round, the MTP
head's entries and the shared expert keep BF16 activations; with the option off (the default) the program is the one
before it: the new branch is taken only on a call that asks for it, which only a prompt chunk of an FP8 load does, and
the plan, the load and every kernel are unchanged (the PTX of `linear.cu`, `gdn.cu` and `qsa.cu` for sm_120a is the one before, byte for byte but the anonymous namespace's hash).

**Which matrices.** `ignis_kernel_fp8_prefill_bench qwen4-35b-a3b <tokens> 10 served|w8a8` on the RTX 5090, each matrix
kind's calls of one chunk (30 GDN layers, 10 attention layers, 81 hyper-connection mixes, 40 shared experts), the
`w8a8` arm quantizing its activations in every call; three passes interleaved at 2,048 tokens, their mean, ms a chunk:

| matrix | outputs x inputs | BF16 activations | FP8 activations | taken |
|---|--:|--:|--:|---|
| GDN qkv | 8,192 x 2,048 | 12.55 | 4.93 | yes |
| GDN z | 4,096 x 2,048 | 7.33 | 2.58 | yes |
| GDN out | 2,048 x 4,096 | 7.18 | 2.54 | yes |
| attention q | 8,192 x 2,048 | 3.97 | 1.54 | yes |
| attention o | 2,048 x 4,096 | 2.23 | 0.83 | yes |
| GDN a, b | 32 x 2,048 | 0.44, 0.42 | 1.06, 1.06 | no: 32 outputs |
| attention k, v | 512 x 2,048 | 0.43, 0.43 | 0.42, 0.42 | no: even, 512 outputs |
| indexer qk | 640 x 2,048 | 0.52 | 0.45 | no: 640 outputs (0.07 ms) |
| hyper-connection mix down | 256 x 8,192 | 9.90 | 23.42 | no: 256 outputs |
| hyper-connection mix up | 8,192 x 256 | 5.44 | 4.81 | no: not wired (`hc.cu`) |
| shared expert gate/up, down | 1,024 x 2,048, 2,048 x 512 | 2.79, 1.29 | 1.68, 0.82 | no: the expert module is another ticket's |

The five taken: 33.27 -> 12.43 ms a 2,048-token chunk (-20.8 ms). The GEMM's tile holds 256 outputs: a narrower matrix
fills too few of the card's SMs, so the rule takes a matrix of 1,024 outputs or more. A shorter call fills fewer, too:

| tokens a call | 16 | 48 | 128 | 512 | 2,048 | 8,192 |
|---|--:|--:|--:|--:|--:|--:|
| the five, BF16 activations (ms) | 2.61 | 2.76 | 3.81 | 9.55 | 33.27 | 107.45 |
| the five, FP8 activations (ms) | 4.88 | 5.33 | 5.76 | 5.88 | 12.43 | 45.94 |

At 128 tokens the GDN's z and out run 1.6x and 2.3x slower, at 512 every one of the five even or faster: the rule takes a
call of 512 rows or more (`kFp8ActivationsMinOutputs`, `kFp8ActivationsMinRows` in `flash_next_internal.h`). A prompt's
last chunk shorter than 512 tokens, a verify round and a decode round keep BF16: where a prompt's chunks are cut decides
which of its tokens take FP8 (a prefix reused from the cache and the rest after it, or a chunk cut narrower while a lane
decodes, are cut otherwise than the cold prompt). Not measured: whether a token's FP8 product has the same bits in every
call of 512 rows or more; the GEMM splits no sum along the inputs and each token is quantized alone. By the bench alone, a prompt in 2,048-token
chunks saves about 83 ms at 8K (4 chunks) and 0.67 s at 65K (32): what the served first token gains is the pair's below.

Since the review of #866 the rule takes every call past the GEMV's 8 rows (`kFp8ActivationsMinOutputs` alone), so a prompt's
cuts move its bits no more than under BF16 activations: the test holds a row's bytes equal in calls of 9 to 2,048 rows.
On the model (`crates/core/tests/qwen4_prompt_cuts_gpu.rs`, 2026-12-07, a 6,464-token prompt against its 2,048-token
chunks): on BF16 KV a reused prefix of 1,408 tokens then chunks of 640, 128 and 1,920 tokens ends on the same last
logits and state under either activations; 256-token spans, and any cut off the GDN's 64-token steps, move them under
either. On `hq-e8-2b` KV every cut moves them under either: a chunk reads its own rows' keys as computed and an earlier
chunk's quantized. A call of 16 to 128 rows pays the table's difference, 1.9-2.6 ms a chunk; the KLD below is unchanged,
its windows being whole 2,048-token chunks (by reading, not rerun).

**The kernel's numerics.** `ignis_kernel_flash_next_prompt_fp8_test` holds `fn_linear` with FP8 activations, at the five
matrices' shapes and 512, 700 and 2,048 rows, to an fp64 product of the activations quantized on the host by the
quantizer's definition and the payload's codes and BF16 row scales, within the W8A8 GEMM's mechanics bound
(`test_image_gemm.cu`): the worst output 0.98 of the bound with a BF16 output (the BF16 rounding's half ulp) and 0.044 of
it in fp32. Against the BF16 activations' product, the error the activations' quantization adds is 2.5-2.7% relative RMS
on its random activations, an outlier every 97 inputs. Without the flag, and with it on a call of fewer than 512 rows or a
matrix the rule does not take, the output is `ignis_fp8_linear`'s bit for bit; a flagged call captured into a graph and
replayed writes its eager bytes.

**Quality.** #866's quality rule on the prompt route (#872's runner, `qwen4_kld --route prompt`: every window of #804's
two sets prefilled in 2,048-token chunks, the top-64 KLD and the top-1 against the BF16 original), on one build, the option
off (#872's figures) and on. A window of the 2,048-token set is one chunk, whose attention reads the chunk's own keys: its
figures are the same on both KV formats.

| set | domain | positions | KLD off | KLD on | on / off | top-1 off | top-1 on | points |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| 2,048 | chat | 4,094 | 0.018333 | 0.019187 | 1.047x | 95.677% | 95.383% | -0.29 |
| 2,048 | code | 8,188 | 0.033008 | 0.035385 | 1.072x | 93.454% | 93.002% | -0.45 |
| 2,048 | de | 8,188 | 0.159442 | 0.163171 | 1.023x | 84.270% | 84.135% | -0.14 |
| 2,048 | en | 8,188 | 0.066542 | 0.069729 | 1.048x | 88.935% | 88.727% | -0.21 |
| 2,048 | it | 8,188 | 0.067620 | 0.069729 | 1.031x | 90.034% | 89.692% | -0.34 |
| 2,048 | ja | 8,188 | 0.201999 | 0.208550 | 1.032x | 79.641% | 79.580% | -0.06 |
| 2,048 | math | 8,188 | 0.069728 | 0.069370 | 0.995x | 92.978% | 92.782% | -0.20 |
| 2,048 | mmlu | 58,220 | 0.041325 | 0.043417 | 1.051x | 93.011% | 92.832% | -0.18 |
| 2,048 | prose | 4,094 | 0.048607 | 0.053715 | **1.105x** | 88.617% | 87.763% | -0.85 |
| 2,048 | py | 8,188 | 0.036334 | 0.039435 | 1.085x | 97.069% | 96.776% | -0.29 |
| 2,048 | zh | 8,188 | 0.067453 | 0.069866 | 1.036x | 86.700% | 85.918% | -0.78 |
| 8,192, hq-e8-2b | code | 32,764 | 0.040306 | 0.043202 | 1.072x | 92.098% | 91.881% | -0.22 |
| 8,192, hq-e8-2b | prose | 32,764 | 0.052610 | 0.055623 | 1.057x | 90.154% | 89.751% | -0.40 |
| 8,192, BF16 KV | code | 32,764 | 0.028184 | 0.031478 | **1.117x** | 93.499% | 93.163% | -0.34 |
| 8,192, BF16 KV | prose | 32,764 | 0.038931 | 0.042649 | 1.096x | 91.375% | 90.819% | -0.56 |
| **all, hq-e8-2b** | | 197,440 | 0.058110 | 0.060790 | **1.046x** | 91.064% | 90.782% | **-0.28** |
| **all, BF16 KV** | | 197,440 | 0.053829 | 0.056691 | **1.053x** | 91.499% | 91.172% | **-0.33** |

On hq-e8-2b, the serving format, the option is within the rule (1.05x, -0.5 points); on BF16 KV the KLD is just past it, the
top-1 within. The option adds about the same KLD on both (0.0027 and 0.0029): the ratio is larger on BF16 KV, whose own is
lower. Two domains are past 1.10x: the 2,048-token prose (1.105x, both formats) and, on BF16 KV, the 8,192-token code
(1.117x). Both runs gave every line again to the digit on the branch merged with #866's integration branch, its kernel rebuilt
from clean.

(Corrected 2026-12-08, [#891's finding](2026-12-08-qwen4-35b-a3bs-prompt-rows-read-as-decode-rows-on-hq-e8-2b.md): from #891 a prompt's rows on hq-e8-2b read the cache as a written token's do, and
the option measured again against that prompt route reads 1.047x on hq-e8-2b (0.063446 to 0.066413), top-1 -0.22
points, no domain past 1.10x (the 2,048-token code highest, 1.094x; prose 1.007x). BF16 KV's figures hold.)

**Served.** Measured by the coordinator's pair (#811's `qwen4-compare`, the first token at 8K and 65K, option on against
off on one build).

## Conclusion

On the RTX 5090 FP8 activations take 20.8 ms off a 2,048-token chunk's five wide dense matrices, by the kernels about 83 ms
of an 8K prompt and 0.67 s of a 65K one, at 1.046x the prompt's KLD on hq-e8-2b, within #866's rule, and 1.053x on BF16 KV,
just past it. The option ships off: whether it becomes the default is the owner's decision, on the served first token of
the coordinator's pair and on ADR 0056's drafting suite with it on, both still to run. Left on BF16 activations: the shared
expert (its module is another ticket's; 1.6 ms a chunk to take), the hyper-connection mix up (its call has no batch to carry
the flag; 0.6 ms) and every matrix under 1,024 outputs, which the W8A8 GEMM's 256-output tile runs slower.

## Reproduce

```sh
# The bench (kernel/tests/bench_fp8_prefill.cu), each arm under the GPU lock:
make gpu-run CMD='kernel/build/tests/ignis_kernel_fp8_prefill_bench.exe qwen4-35b-a3b 2048 10 served'
make gpu-run CMD='kernel/build/tests/ignis_kernel_fp8_prefill_bench.exe qwen4-35b-a3b 2048 10 w8a8'
# The kernel's test:
make gpu-run CMD='kernel/build/tests/ignis_kernel_flash_next_prompt_fp8_test.exe'
# The quality rule (crates/server/examples/qwen4_kld.rs), the prompt route:
make gpu-run CMD='target/x86_64-pc-windows-msvc/release/examples/qwen4_kld.exe --route prompt --kv hq-e8-2b --prefill-dense-activations fp8'
make gpu-run CMD='target/x86_64-pc-windows-msvc/release/examples/qwen4_kld.exe --route prompt --kv bf16 --prefill-dense-activations fp8'
```
