# Qwen4-35B-A3B's dense INT8 prompt products rotated in their kernels, on copies each call converts: every piece on INT8 inside the quality rule, and no copy held by the load

- Kind: experiment
- Status: current
- Observed: 2026-12-15
- Last verified: 2026-12-15
- Scope: Qwen4-35B-A3B's trellis file (hub `db0157b1`, hq-e8-2b, 2,048-token chunks) on the RTX 5090, an RTX 30 card's
  routes named: the prompt's and the after-prompt's KLD with the dense matrices' and the shared expert's INT8 operands
  rotated in `kernel/src/dense_prefill.cu`, and the time of the copies each prompt call converts
- Topic: prefill
- Related: https://github.com/gpillon/ignis/issues/971,
  [ADR 0082](../adr/0082-the-gate-is-kld-against-bf16-dflash2-on-against-off-and-the-loop-rate.md),
  [where the INT8 pieces lose their quality](2026-12-15-qwen4-35b-a3bs-int8-prompt-pieces-lose-their-quality-in-codes-of-the-values-themselves-a-128-wide-hadamard-first-holds-it.md),
  [the copies made by a call, timed between syncs](2026-12-15-qwen4-35b-a3bs-dense-int8-copies-made-when-a-call-needs-them-the-same-bits-7-ms-a-chunk-on-the-rtx-5090-for-1-39-gb.md),
  [the rented RTX 3090's read](2026-12-15-qwen4-35b-a3bs-prompt-read-on-an-rtx-3090-the-portable-products-tiles-and-each-int8-piece.md)
- Superseded by: none
- Summary: Rotated in their kernels, on copies each call converts, every INT8 piece beside the W8A8 experts reads the trellis file's prompt at 1.038x (RTX 5090, RTX 30 routes); the copies cost 2.6 ms a 2,048-token chunk and no fixed VRAM.

## Question

An emulation placed the dense INT8 products' loss half in their activations and half in their weights' copies and said
a 128-wide Hadamard before the codes would bring every piece on INT8 inside the rule (1.044x); an experiment said a
call could convert its own copy for 7 ms a chunk in place of 1.39 GB held from load. Built into the kernels, what does
the prompt read, and what do the conversions cost?

## Evidence

**The change** (branch `971-prompt-read-rtx30`). `ignis_dense_prefill.h`'s row-scale rule codes both operands of a row
with each 128 inputs rotated (`warp_hadamard128`, the matrix over the square root of 128, so the rotated operands'
product is the operands'): `dense_rowscale_a8_kernel` a token's row, `dense_rowscale_convert_kernel` each output row of
a matrix, both keeping the rotated values in registers between the amax and the codes. The integer GEMM and its
epilogue are as they were. A prompt call converts its matrix's copy into its own scratch before its product
(`flash_next/linear.cu`, the shared expert's three in `flash_next/int8_prompt.cu`), from the FP8 codes or a six-bit
matrix's staged ones; the load converts the mixes' copies alone. `ignis_kernel_dense_rowscale_test` holds every code
and scale of both kernels to a host restatement of the rotated rule, bit for bit, and the call's bytes to those of the
ops on a copy converted once.

**The KLD** (`qwen4_kld`, `.scratch/971/exp/kld3.log` and `kld4.log`; each figure the pooled KLD over #926's baseline,
0.063607 on the prompt's 197,440 positions and 0.062315 on the 98,767 after it, and the top-1 points against it),
beside the kernels before: the dense matrices and the shared expert coded as they are, the mixes rotated in the last
two rows and at BF16 in the first two.

| on INT8, beside the W8A8 experts | prompt | after the prompt | before: prompt, after |
|---|--:|--:|--:|
| the dense matrices | 1.0213x, +0.016 | 1.0035x, -0.075 | 1.0410x, -0.149; 0.9940x, +0.036 |
| the dense matrices and the shared expert | 1.0189x, -0.009 | 0.9942x, -0.021 | 1.0487x, -0.192; 1.0031x, -0.018 |
| the mixes and the dense matrices | 1.0410x, -0.054 | 0.9980x, +0.178 | 1.0495x, -0.126; 0.9997x, -0.050 |
| every piece | 1.0378x, -0.121 | 0.9963x, -0.005 | 1.0550x, -0.195; 1.0004x, -0.099 |

The mixes alone read 1.0180x and 1.0074x (the finding of their rotation).

**The conversions' time on the RTX 5090** (`ignis_kernel_fp8_prefill_bench qwen4-35b-a3b <tokens> 10`, route
`int8-held`, the copies converted before the timing, against `int8`, each call converting its own;
`.scratch/971/exp/bench-int8-*.log`). A chunk's calls of a kind are captured in one graph and replayed; microseconds a
chunk.

| a chunk's products | calls | 2,048 tokens: held, by the call | 64 tokens: held, by the call |
|---|--:|--:|--:|
| GDN qkv, 8,192 by 2,048 | 30 | 3,299, 4,410 | 561, 1,226 |
| GDN z, 4,096 by 2,048 | 30 | 1,877, 2,225 | 477, 722 |
| GDN out, 2,048 by 4,096 | 30 | 1,930, 2,398 | 555, 811 |
| attention q, 8,192 by 2,048 | 10 | 1,144, 1,390 | 191, 376 |
| attention o, 2,048 by 4,096 | 10 | 682, 799 | 168, 264 |
| shared gate and up, 1,024 by 2,048 | 40 | 990, 1,226 | 786, 1,045 |
| shared down, 2,048 by 512 | 40 | 686, 811 | 389, 423 |
| the seven | 190 | 10,608, 13,258 | 3,128, 4,867 |

So the conversions are 2.65 ms of a 2,048-token chunk and 1.74 ms of a 64-token one. The held route's five dense
matrices take 8.93 ms at 2,048 tokens with the rotation in the activations' codes, where the guide's figure before it
was 8.6 ms; converted by the call 11.2 ms, beside 11.8 ms on FP8 and 24.2 ms on BF16 activations there.

**The plan** (`ignis_kernel_flash_next_bind_test`, Qwen4-35B-A3B's shapes at an 8,192-token chunk): the dense prefill's
line holds 338,247,680 bytes, the mixes' copies, where it held 1,724,989,440; the prefill scratch grows by the largest
matrix's copy, 16,809,984 bytes, and the shared expert's workspace by its three matrices', 3,158,016.

## Finding

Observed: rotated in their kernels, the dense matrices with the shared expert read the prompt at 1.019x where they
read 1.049x, and every piece on INT8 at 1.038x where it read 1.055x: inside the rule on both routes.

Observed: the dense matrices alone read 1.021x where they read 1.041x, and the shared expert beside them is not told
apart from them (1.019x).

Observed: the pieces' prices do not add. The mixes alone cost 0.011 over the W8A8 experts' own 1.007x and the dense
matrices with the shared expert 0.012; together 0.031.

Observed: the kernels' 1.041x for the mixes and the dense matrices is above the emulation's 1.029x, and their 1.038x
with the shared expert below its 1.044x, where the emulated shared expert was not rotated.

Observed: a call's conversions cost the RTX 5090 2.65 ms a 2,048-token chunk, a quarter of the products they feed, and
1.74 ms a 64-token one, over half of them: the cost follows the matrices, not the chunk's rows.

Inferred: the 7.0 ms a chunk of the experiment before was mostly its two stream syncs a call; the conversion there had
no rotation, so the kernels' own share is below 2.65 ms.

## Implications

- `--model-prefill-dense-format int8` holds no copy of the dense matrices and the shared experts: 1.39 GB less on the
  plan's `trellis_dense` line, 20 MB more of scratch. On a 24 GB card that 1.39 GB was what moved 5.5 GB of experts
  out of their fixed places (the rented RTX 3090's read).
- Every piece on INT8 is inside the rule beside the W8A8 experts, so the dense matrices could join an RTX 30 or RTX 40
  card's default on the trellis file once they are timed there; they stay a named option until then.
- A short chunk pays the conversions in full: a prompt of a few tokens after a reused prefix converts every matrix it
  multiplies by.

## Limits and unknowns

- The RTX 5090's KLD and times with an RTX 30 card's routes named, not a run on such a card. On the rented RTX 3090 the
  copies were held from load and nothing was rotated.
- The bench's `int8` route converts for kinds the program does not run on it (the attention's k and v, the indexer,
  the mixes): the table's seven are the program's.
- What a short turn's first token pays on a card below compute capability 12.0 is not measured, nor whether INT8 is
  faster than BF16 activations there at such a chunk.
- Differences below about 0.004 between two KLD figures are not told apart (the finding of the pieces' losses).

## Follow-ups

- [#971](https://github.com/gpillon/ignis/issues/971): the dense matrices and the shared expert on INT8 timed on an
  RTX 30 card as they are now, a long prompt's first token, a short turn's after a reused prefix, and the writing with
  every expert in its place: [timed on a rented RTX 3090](2026-12-15-qwen4-35b-a3b-on-an-rtx-3090-with-every-int8-prompt-piece-rotated-and-the-dense-copies-made-by-each-call-the-first-token-47-percent-sooner-the-writing-held.md), and
  the default there since.
