# Qwen4-35B-A3B's dense INT8 copies made when a call needs them: the same bits, 7 ms a 2,048-token chunk on the RTX 5090 in place of 1.39 GB of VRAM

- Kind: experiment
- Status: corrected
- Observed: 2026-12-15
- Last verified: 2026-12-15
- Scope: Qwen4-35B-A3B's trellis file (hub `db0157b1`, hq-e8-2b, 2,048-token chunks) on the RTX 5090, every prompt
  piece on INT8: the dense matrices' and the shared expert's INT8 copies converted before each product instead of
  once at load, on local branch `971-onfly-exp` (`e857014d9`, not for main), each conversion and product timed
- Topic: prefill
- Related: https://github.com/gpillon/ignis/issues/971,
  [the rented RTX 3090's read](2026-12-15-qwen4-35b-a3bs-prompt-read-on-an-rtx-3090-the-portable-products-tiles-and-each-int8-piece.md),
  [the INT8 pieces' quality](2026-12-15-qwen4-35b-a3bs-int8-prompt-pieces-lose-their-quality-in-codes-of-the-values-themselves-a-128-wide-hadamard-first-holds-it.md)
- Superseded by: none
- Corrected by: [the route as built](2026-12-15-qwen4-35b-a3bs-dense-int8-prompt-products-rotated-on-copies-each-call-converts-every-piece-on-int8-inside-the-rule-no-copy-held.md)
- Summary: A dense INT8 copy converted before its product gives the load's bits; between syncs it timed 7.0 ms a 2,048-token chunk on the RTX 5090, by graph replay 2.6 ms with the rotation; 1.39 GB of copies become 20 MB of scratch.

## Question

On a rented RTX 3090 the dense matrices and the shared expert on INT8 brought the first token 25 to 28% sooner and
wrote 5% slower: their copies, 1.39 GB made once at load, took the fixed places of 5.5 GB of experts. Can a copy be
made when its product needs it, as the 27B's dense prefill decodes each matrix into one buffer, and at what time?

## Evidence

**The change** (`IGNIS_EXP_ONFLY`, `kernel/src/flash_next/linear.cu`, `int8_prompt.cu`). An INT8 call converts its
matrix's FP8 payload into a buffer of the call's scratch with the kernel the load uses (`ignis_dense_rowscale_convert`:
each output row's amax, then its codes), and multiplies against that. The shared expert's three matrices go into one
buffer the same way. The copies made at load are left where they are and not read. `=2` converts in one pass, a row's
scale read from the load's copy.

**The bits.** `qwen4_kld`, the prompt route, the mixes on INT8 too: `RESULT all positions 197440 kld 0.067105 top1
0.90358` with the copies of the load, with `=1` and with `=2` (`.scratch/971/exp/kld2.log`, `onfly-prompt-1.log`,
`onfly-prompt-2.log`).

**The times**, calls of 2,048 rows, microseconds a call, each between two syncs of the stream:

| piece | calls a chunk | its copy | convert, two passes | convert, one pass | product |
|---|--:|--:|--:|--:|--:|
| 2,048 inputs by 8,192 outputs | 40 | 16.8 MB | 50.8 | 49.0 | 138.4 |
| 2,048 by 4,096 | 30 | 8.4 MB | 31.4 | 29.2 | 116.3 |
| 4,096 by 2,048 | 40 | 8.4 MB | 31.3 | 32.9 | 99.5 |
| the shared expert, three matrices | 40 | 3.2 MB | 68.0 | 54.2 | 88.7 |
| a chunk | 150 | | 6.95 ms | 6.32 ms | 16.5 ms |

Those calls' copies are 34.7 MB a layer, the 1.39 GB of the load's 40 layers.

## Finding

Observed: a copy made before its product gives the load's copy's bits: the KLD line is the same to its last digit.

Observed: on the RTX 5090 the conversions are 7.0 ms of a 2,048-token chunk, 42% of what the products they feed take
timed the same way. Knowing the rows' scales saves a tenth of it: the conversion is not bound by its second read.

Note of 2026-12-15: built into the route and timed by replaying a chunk's calls as one graph, with no sync between
them, the conversions are 2.65 ms of a 2,048-token chunk, a quarter of their products, with each row's rotation in
them ([the route as built](2026-12-15-qwen4-35b-a3bs-dense-int8-prompt-products-rotated-on-copies-each-call-converts-every-piece-on-int8-inside-the-rule-no-copy-held.md)): the 7.0 ms here are mostly the two syncs a call.

Observed: the buffers are the largest copy's 16.8 MB and the shared expert's 3.2 MB, where the load holds 1.39 GB.

Inferred: on the RTX 3090 the conversion leaves most of the dense set's gain. That set saved 1.09 s of a 16,395-token
prompt's read, 136 ms a chunk; the conversion at three times the RTX 5090's time is 21 ms a chunk.

Inferred: without the 1.39 GB the RTX 3090 keeps every expert in its fixed place, as it did beside the mixes' 0.34 GB
of copies, and writing does not pay for the prompt.

## Implications

- The dense matrices on INT8 need no fixed VRAM: a line of scratch the size of the largest copy, and the plan's
  `trellis_dense` line keeps the mixes' copies alone.
- A row's amax is one E4M3 magnitude, so a byte a row at load would make the one-pass conversion exact; it buys a
  tenth here.
- With the dense matrices' rotation (the quality finding), the conversion is where a row is rotated: it adds to these
  times and is not measured.

## Limits and unknowns

- The RTX 5090's times, not a card's below compute capability 12.0; the RTX 3090's figure is an estimate.
- A sync before and after each call adds to both columns and keeps the conversion from overlapping the launches
  around it; a chunk's conversions without them were not timed.
- The plan was not changed: the load's copies were still on the card, so the VRAM and the experts' places are
  arithmetic from the plan's lines, not a run.
- Six-bit dense matrices (`--model-dense-six-bit`), staged as E4M3 first, were not converted this way.
- The one-pass codes are taken with the BF16 scale over the stored scale, 127 over the amax up to a rounding: the KLD
  line did not move, the codes were not compared.

## Follow-ups

- [#971](https://github.com/gpillon/ignis/issues/971): the conversion as the INT8 route's own, with the plan's line
  and the rotation ([built](2026-12-15-qwen4-35b-a3bs-dense-int8-prompt-products-rotated-on-copies-each-call-converts-every-piece-on-int8-inside-the-rule-no-copy-held.md)), and its read and writing timed on an RTX 30 card.
