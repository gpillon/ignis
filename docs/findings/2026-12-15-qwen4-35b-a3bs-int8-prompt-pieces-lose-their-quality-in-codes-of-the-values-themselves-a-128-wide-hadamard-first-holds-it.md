# Qwen4-35B-A3B's INT8 prompt pieces lose their quality where linear codes are taken of the values themselves: the mixes' in the up product's activations, the dense matrices' half in their activations and half in their weights' copies; a 128-wide Hadamard before the codes holds each inside the rule

- Kind: experiment
- Status: current
- Observed: 2026-12-15
- Last verified: 2026-12-15
- Scope: Qwen4-35B-A3B's trellis file (hub `db0157b1`, hq-e8-2b, 2,048-token chunks) on the RTX 5090, an RTX 30 card's
  routes named: the prompt's and the after-prompt's KLD of each INT8 piece's activations and weights apart, by an
  emulation on branch `971-int8-quality` (not for main), and of the mixes' rotated codes on their own kernels
- Topic: prefill
- Related: https://github.com/gpillon/ignis/issues/971,
  [ADR 0082](../adr/0082-the-gate-is-kld-against-bf16-dflash2-on-against-off-and-the-loop-rate.md),
  [the rented RTX 3090's read and each piece's KLD](2026-12-15-qwen4-35b-a3bs-prompt-read-on-an-rtx-3090-the-portable-products-tiles-and-each-int8-piece.md)
- Superseded by: none
- Summary: The INT8 mixes' prompt KLD, 1.090x, is the up product's activations (1.068x alone); coded after a 128-wide Hadamard, the mixes read 1.018x on their kernels. The dense matrices' 1.041x emulates to 1.022x the same way.

## Question

Beside the W8A8 experts, the mixes on INT8 read the trellis file's prompt at 1.090x the original's KLD and the dense
matrices at 1.041x, where the rule is 1.05x for the set (the finding beside this one). Which operand of which product
loses it, and does another 8-bit coding of that operand keep it?

## Evidence

**The emulation** (`971-int8-quality`, `kernel/src/flash_next/hc.cu` and `linear.cu`; legs and logs in
`.scratch/971/exp/`). An INT8 call runs the BF16 route's products, the FP8 weights as they are, on activations
quantized and dequantized by a named rule; or on weights taken from W8's codes, each code times its row's scale rounded
to BF16. So one operand of one product is coded at a time. `qwen4_kld`, the prompt route unless said; each figure is the
pooled KLD over #926's baseline (0.063607, 197,440 positions) and the top-1 points against it. With nothing coded the
emulation prints the BF16 mixes' line exactly (0.064039, 1.0068x: the W8A8 experts' own price); with every operand of
the mixes coded as the INT8 kernels code it, 0.069331 where the kernels print 0.069326; and the dense matrices'
activations and weights apart sum to their kernels' figure (below).

**The mixes** (the down product: 4 streams of 2,048 normed values to 256; the up product: those 256, after SiLU, to
8,192).

| coded on INT8, one scale a row | prompt | top-1 |
|---|--:|--:|
| nothing | 1.0068x | -0.003 |
| the down product's activations | 1.0041x | +0.002 |
| the up product's activations | 1.0682x | -0.309 |
| both products' activations | 1.0698x | -0.306 |
| the down product's weights | 1.0102x | +0.008 |
| the up product's weights | 1.0093x | -0.008 |
| both products' weights | 1.0125x | -0.004 |
| every operand (the kernels: 1.0899x) | 1.0900x | -0.383 |

**Codings of the up product's activations**, nothing else coded. The row's amax is 8.4 times its RMS on average.

| coding | prompt | top-1 | signal over noise |
|---|--:|--:|--:|
| INT8, one scale a row | 1.0682x | -0.309 | 35.3 dB |
| INT8, a scale every 64 values | 1.0131x | -0.075 | 38.6 dB |
| INT8, a scale every 32 | 1.0120x | -0.060 | 40.6 dB |
| INT8, a scale every 16 | 1.0056x | +0.048 | 42.9 dB |
| 255 steps from the row's least value to its greatest | 1.0275x | -0.059 | 40.5 dB |
| INT8, the amax held at 5 times the RMS | 7.62x | -13.6 | 12.3 dB |
| E4M3 | 1.0068x | +0.026 | 32.8 dB |
| INT8, then the remainder on INT8 (two planes) | 1.0076x | -0.057 | 86.4 dB |
| INT8 of each half of 128 times the Hadamard matrix | 1.0021x | +0.039 | 41.6 dB |
| the same, fixed signs first | 1.0100x | +0.056 | 43.7 dB |

Rotated, a row's amax is 3.2 times its RMS. E4M3 on the down product's activations alone reads 1.0091x, on both
products' 1.0211x; the FP8 kernels themselves 1.0122x.

**The mixes' proposal emulated**: the down product on INT8 as it is, the up product's activations rotated, its weights'
copy taken from its rows rotated the same way. Prompt 1.0189x (+0.008); after the prompt 1.0053x of that route's
baseline (-0.022). The weights alone, the up product's rotated: 1.0157x. With two planes in place of the rotation and
the weights' copies as they are: 1.0108x.

**The same on the mixes' own kernels** (the rotation in the three places the up product's codes are written and in its
copy, the integer product and its epilogue untouched; `.scratch/971/exp/kld2.log`), beside the kernels before it. The
dense matrices and the shared expert of the second and third rows are on their INT8 kernels as they are, not rotated,
the second row's shared expert at BF16:

| on INT8, beside the W8A8 experts | prompt | after the prompt | before: prompt, after |
|---|--:|--:|--:|
| the mixes | 1.0180x, +0.003 | 1.0074x, +0.005 | 1.0899x, -0.395; 0.9978x, +0.005 |
| the dense matrices and the mixes | 1.0495x, -0.126 | 0.9997x, -0.050 | 1.1192x, -0.517; 1.0037x, -0.084 |
| every piece | 1.0550x, -0.195 | 1.0004x, -0.099 | 1.1297x, -0.605; 1.0146x, -0.220 |

**The rotation's time on the RTX 5090** (`ignis_kernel_flash_next_hc_qwen4_bench`, the lower of 3 passes;
`.scratch/971/exp/bench-plain.log`, `bench-rot.log`, `bench-stage-rot.log`). `--prompt8 1`, the kernels before and
after: the INT8 up product on a wave of 1,024 rows 18.6 and 24.4 us, the down product 14.7 and 14.7, a mix of 2,048
rows 98.3 and 109.6 us, of 8,192 rows 406 and 455 us. `--stage 1`, with the rotation, a 2,048-row chunk's mixes: 12.24
ms on the default route, where each of the up product's CTAs codes its rows, and 11.38 ms on the route where the down
product writes those codes once a row (`UpForm::Codes64`); the up product alone 24.3 and 17.4 us.

**The dense matrices** (2,048 inputs by 8,192 and by 4,096 outputs, 4,096 by 2,048; a scale a token; the shared expert
and the mixes at BF16).

| coded | prompt | top-1 |
|---|--:|--:|
| nothing | 1.0068x | -0.003 |
| the activations on INT8 | 1.0212x | -0.071 |
| the activations on E4M3 | 1.0410x | -0.126 |
| the activations on INT8, rotated | 1.0113x | +0.020 |
| the activations on two planes of INT8 | 1.0045x | +0.019 |
| the weights' INT8 copies | 1.0269x | -0.024 |
| the weights' copies of their rows rotated | 1.0151x | -0.021 |
| both, rotated | 1.0220x | -0.092 |
| both as the kernels code them (the kernels) | 1.0410x | -0.149 |

The activations' and the weights' shares over the uncoded line, 0.0144 and 0.0201, sum to 0.0345; the kernels' is
0.0342.

**Everything on the emulated proposal at once** (the mixes and the dense matrices rotated): with the shared expert at
BF16, prompt 1.0288x (-0.041) and after the prompt 0.9968x (-0.045); with the shared expert on its INT8 kernels as they
are, 1.0437x (-0.136) and 1.0068x (+0.045).

## Finding

Observed: the INT8 mixes' loss is the up product's activations, 0.061 of the 0.083 over the BF16 mixes; the down
product's activations cost nothing and both weights' copies 0.006.

Observed: the dense matrices' loss is 0.014 in their activations and 0.020 in their weights' copies.

Observed: how much noise a coding adds does not tell what it costs. On the up product's activations, 255 steps over the
row's range are 5 dB quieter than one INT8 scale and still cost 0.021; E4M3, 2.5 dB louder, costs nothing; and holding
the amax at 5 times the RMS ends the model.

Observed: a 128-wide Hadamard before the codes removes the up product's loss (1.0682x to 1.0021x) and cuts the dense
activations' by two thirds and their weights' by more than half. On the mixes' own kernels the prompt reads 1.018x.

Inferred: linear codes of the values themselves err the same way on the same inputs of every token, the many values
near zero rounding together, and that error does not average out through the product; rotated, each code's error
spreads over 128 inputs with no pattern. The routed experts' W8A8 inputs have been coded rotated since #825, at 0.007.

## Implications

- The mixes on INT8 with the rotation are inside the rule beside the W8A8 experts, and are an RTX 30 or RTX 40 card's
  default from this (`--model-prefill-hc-activations auto`); the rotation is where the codes are written and in the
  copy made at load, not in the product.
- Every piece on INT8 emulates inside the rule (1.044x) once the dense matrices are rotated too, where the kernels
  with the mixes alone rotated do not; that is kernel work in `dense_prefill.cu` (the activations' codes and the
  copies), not done here.
- The shared expert, not rotated here, is 0.015 of that 1.044x: its inputs are a SiLU's output too.
- An emulation of this kind (the BF16 route on dequantized operands) places a loss in an afternoon and matched the
  kernels to the sixth digit on the one case that could be checked.

## Limits and unknowns

- The RTX 5090's KLD with an RTX 30 card's routes named, not a run on such a card.
- The dense matrices' and the combined figures are emulated: dequantized values rounded to BF16, products in fp32, the
  shared expert as its kernels are.
- Differences below about 0.004 between two codings are not told apart: the same operand coded two harmless ways moves
  the figure by that much (the down product's activations -0.003, the rotated up product's -0.005).
- The emulated E4M3 mixes read 1.0211x where the FP8 kernels read 1.0122x; why was not looked for.
- What the rotation costs in time on a card below compute capability 12.0 is not measured: the up product's CTAs each
  rotate their rows, 11% of a mix on the RTX 5090. On the rented RTX 3090 the INT8 mixes were 155 ms of a 3.47 s read.
- The 16 and 12 GB classes' plans with the mixes' 0.34 GB of copies are not measured.

## Follow-ups

- [#971](https://github.com/gpillon/ignis/issues/971): the rotated mixes timed on an RTX 30 card, on the default
  route and on the one where the down product writes the up's codes; the dense matrices' and the shared expert's
  rotation in their kernels, on copies made when a chunk needs them
  ([timed on the RTX 5090](2026-12-15-qwen4-35b-a3bs-dense-int8-copies-made-when-a-call-needs-them-the-same-bits-7-ms-a-chunk-on-the-rtx-5090-for-1-39-gb.md),
  then [built](2026-12-15-qwen4-35b-a3bs-dense-int8-prompt-products-rotated-on-copies-each-call-converts-every-piece-on-int8-inside-the-rule-no-copy-held.md): every piece on INT8 reads 1.038x on the kernels).
