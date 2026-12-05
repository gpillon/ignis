# Qwen4-35B-A3B's dense FP8 matrices in decode on the RTX 5090: 1,953 MB a round, a call streams them at 66-93% of the card's bandwidth, and no kernel shape that keeps the bits is faster

- Kind: experiment
- Status: current
- Observed: 2026-12-05
- Last verified: 2026-12-05
- Scope: kernel / the FP8 row-scale GEMV of Qwen4-35B-A3B's and Flash-Next's decode rounds (`fp8_linear.cu`,
  `fp8_gemv_rows.cuh`, the GDN chain's projections in `flash_next/gdn_decode.cu`), at 1 to 8 rows a call
- Topic: flash-next
- Related: [GitHub #821](https://github.com/gpillon/ignis/issues/821), [GitHub #810](https://github.com/gpillon/ignis/issues/810),
  [GitHub #580](https://github.com/gpillon/ignis/issues/580), [GitHub #819](https://github.com/gpillon/ignis/issues/819),
  [Qwen4-35B-A3B measured on the RTX 5090](2026-12-05-qwen4-35b-a3b-measured-on-the-rtx-5090.md),
  [the baseline of #810 and its time budget](2026-12-05-qwen4-35b-a3b-baseline-and-what-the-round-kernels-of-819-give.md)
- Superseded by: none
- Summary: RTX 5090, Qwen4-35B-A3B decode: 1,953 MB of dense FP8 a round (floor 1,090 us); a 25 MB call streams at 82% of peak, the head at 93%; no form that keeps the bits is 2% faster; tensor cores win at 8 rows only

## Question

Spec #810 ranks the dense FP8 matrices first in Qwen4-35B-A3B's decode round after #819: 0.69 ms of a 2.69 ms token
with the MTP head. How close are today's kernels to what the card can stream, and can a new kernel, keeping the bits or
not, make the round faster?

## Evidence

**The bytes.** Read from the artifact's tensor headers (`qwen4_35b_a3b_trellis_3p0-v2.ninfer`, FP8 row-scale payloads):
GDN in-projection q|k|v|z|a|b 30 x 25.3 MB, GDN out-projection 30 x 8.4 MB, attention q|k|v 10 x 18.9 MB, o-projection
10 x 8.4 MB, indexer q|k 10 x 1.3 MB, shared expert gate|up 40 x 2.1 MB and down 40 x 1.05 MB, the head 509 MB, the
PLE key and value 21 MB: 1,953 MB a round, 1,090 us at the card's 1,792 GB/s. The MTP head's own matrices are not
counted (they run in the drafting graph).

**In the round.** The release server of 810-integration 549b9265 (sha256 `329b67dd93fb`) under
`nsys profile --trace=cuda --cuda-graph-trace=node`, the flags of `make bench-qwen4-compare`, one request at a time,
greedy, 256 tokens, then four at once. Median over the rounds of the graph launches that hold no drafting kernel:

| Kernel | rows | us a round | of peak | 3 rows (MTP verify) | of peak |
|---|--:|--:|--:|--:|--:|
| GDN chain's in-projection (fused epilogue) | 1 | 577 | 73% | 638 | 66% |
| head | 1 | 302 | 94% | 302 | 94% |
| GDN chain's out-projection | 1 | 280 | 50% | 388 | 36% |
| attention q\|k\|v | 1 | 143 | 74% | 157 | 67% |
| indexer q\|k | 1 | 139 | 5% | 126 | 6% |
| shared expert gate\|up, down | 1 | 242 | 22-34% | 290 | 20-28% |
| o-projection | 1 | 68 | 69% | 76 | 62% |
| PLE key, value | 1 | 16 | 55-78% | 19 | 48-68% |

The kernels at work cover 1,569 us of a 3,313 us round at one row and 1,816 us of 4,511 at three rows; with nothing
else running beside them, 1,055 and 1,180 us. Several rows above are not what they cost: the out-projection starts during
the recurrence and loads its weights there (it ends 3 to 4.5 us after it); the indexer runs beside q|k|v; the shared
expert runs beside the router and ends before the routed experts start; at three rows the projections' time includes the
record kernel, which starts while they still run.

**A call in sequence.** `ignis_kernel_fp8_decode_bench qwen4-35b-a3b <rows> 20` (kernel/tests/bench_fp8_decode.cu): each
kind's calls on at least 36 distinct weights (no L2 reuse), in one graph, through today's entry points (the GDN
in-projection through the grouped paired GEMV, not the chain's fused kernel):

| Kind | 1 row: us a round | of peak | 3 rows | of peak | 8 rows | of peak |
|---|--:|--:|--:|--:|--:|--:|
| GDN in-projection | 529 | 80% | 555 | 76% | 625 | 68% |
| GDN out-projection | 212 | 66% | 233 | 60% | 304 | 46% |
| q\|k\|v | 131 | 80% | 146 | 72% | 174 | 61% |
| o-projection | 71 | 66% | 78 | 60% | 102 | 46% |
| head | 305 | 93% | 312 | 91% | 321 | 88% |
| all eight kinds | 1,513 | 71% | 1,623 | 66% | 1,921 | 56% |

At Flash-Next's dimensions the same tool reads 77% / 71% / 60% of peak over all kinds (3,577 MB a round).

**One cold call** (Nsight Compute, `--cache-control all`, unmodified clocks): the grouped paired GEMV at the
in-projection's shape reads 68% of peak at one row and 64% at three, issue slots 11% and 19% busy, no tensor-core use,
1.14 and 1.82 waves; the GDN chain's own projection kernel 68% and 58%, its out-projection 53% and 46%; the head 94%.
A single call stands alone there, so the ramp and the tail weigh more than in the sequence above.

**The candidates.** The decode GEMV bench of #580 (`kernel/tests/bench_flash_next_gemv.cu` at commit 6505226b of
`research/flash-next-speed`), its shapes set to Qwen4-35B-A3B's GDN layer, with two more candidates: a persistent grid
whose warps copy the next units' codes into a ring in shared memory (cp.async, two or three stages) while they multiply
the current one (`cs-*`). 36 layers of distinct weights, 25 interleaved replays, no compiler running. us a layer for the
in-projection and the out-projection together (floor 18.83):

| Candidate | same bits | 1 row | 3 rows | 8 rows |
|---|---|--:|--:|--:|
| one row a warp (the form before #819) | yes | 32.96 | 40.17 | 55.69 |
| paired, today's product | yes | 24.09 | 26.04 | 31.18 |
| all loads up front, one row a warp | yes | 24.10 | 27.45 | 38.41 |
| two rows a warp, BF16-operand FMA | yes | 23.68 | 25.92 | 34.09 |
| the same, persistent grid | yes | 23.70 | 25.56 | 33.63 |
| persistent, copy-ahead ring, 2 stages | yes | 25.07 | 28.44 | 45.36 |
| persistent, copy-ahead ring, 3 stages | yes | 25.99 | 29.66 | 48.31 |
| BF16 tensor cores (codes widened exactly) | no | 25.01 | 25.60 | 24.42 |
| E4M3 tensor cores, activations to E4M3 | no | 27.13 | 27.52 | 27.09 |

The BF16 tensor-core forms move 0.01-0.05% of a projection's BF16 outputs by up to 48 ulp, 84-96% of its fp32 outputs
are not bit-equal to today's, and the GDN layer's output (the out-projection on the gated norm of the moved z) differs
on 0.01-0.70% of its values; the E4M3 forms move 92% of the BF16 outputs.

## Finding

Observed: a call of the 25 MB in-projection streams at 80-82% of the card's peak in sequence and the 509 MB head at
93%; the loss is the ramp and the tail of each call, which grow with the call's rows. No candidate that keeps the
bits, the persistent grid and the copy-ahead ring among them, is more than 2% faster than today's paired GEMV at one or
three rows, and all are slower at eight; the copy-ahead ring is 4-8% slower already at one row. Only the BF16
tensor-core form is faster, and only at eight rows (24.4 against 31.2 us a GDN layer).

Inferred: with the FP8 row-scale bytes, no kernel of this family that keeps the bits can take more than a few percent
off the dense matrices' time in a round, short of starting a call's weight loads during the kernel before it. The
1,090 us floor itself moves only with fewer bytes.

## Implications

- #821 builds no new kernel for these matrices: no candidate cleared its rule (4% at one row and 8% at three, the same
  bits). Nothing changes on Qwen4-35B-A3B, Flash-Next or the 27B.
- What is left, each an owner's decision: fewer bytes made at load from the published FP8 (the only way under the
  floor; a 4.5-bit form would take about 450 us off a round, but every logit moves and #810's quality rule must run);
  tensor cores at eight rows (about 7 us a GDN layer at eight rows, the bits move, and a lane's dense projections would
  then depend on how many rows share its round, where today they are the same bits at 1 to 8 rows); and the GDN
  in-projection's ramp started
  during the hyper-connection launch before it, which today releases nothing early (#580's a3a575eb), a change of the
  hyper-connection kernels rather than of these.
- The time budget's 0.69 ms a token for this family counts instants it shares with work beside it: at one row the
  dense kernels are at work 1,569 us of a round and alone 1,055 us.

## Limits and unknowns

- The served speed was not measured: nothing changed.
- The candidates run on synthetic weights of Qwen4-35B-A3B's shapes only (Flash-Next's are in #580's own runs); the GDN
  chain's fused projection kernel is not among them. Alone, its decode form took 21.1 us at one lane and 24.9 at three
  lanes; the verify form an MTP round runs was not profiled alone.
- No compiler ran during the candidates run (counted); the server captures and the per-kind runs did not record it.
- Only the RTX 5090 was measured; the tensor-core and BF16-operand forms are not portable as they stand (the latter needs
  sm_100 and up).

## Follow-ups

- [GitHub #810](https://github.com/gpillon/ignis/issues/810): the three options above for the owner.
- [Phase 2](2026-12-05-qwen4-35b-a3bs-dense-fp8-matrices-on-fewer-bits-each-candidate-gated.md): fewer bytes, a
  screened head and tensor cores at eight rows, each against its gate.
- Raw captures and logs: `.scratch/821/` in the worktree that ran them (`nsys-off`, `nsys-mtp`, `ncu`, `cands-qwen4.txt`,
  `kinds.txt`).
