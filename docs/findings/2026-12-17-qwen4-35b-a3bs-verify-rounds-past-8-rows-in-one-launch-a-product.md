# Qwen4-35B-A3B's verify rounds past 8 rows on the RTX 5090: one launch a dense product and one for the routed experts, in place of launches of 8 rows, take a round of 32 rows 20% down

- Kind: experiment
- Status: current
- Observed: 2026-12-17
- Last verified: 2026-12-17
- Scope: kernel / the dense FP8 verify route (`kernel/src/fp8_linear_verify.cu`), the NVFP4 experts' verify route
  (`kernel/src/moe_nvfp4_verify.cu`), and where a verify round takes them (`takes_verify_launch`,
  `kernel/src/flash_next/linear.cu`, `program.cu`)
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/983,
  [ADR 0056](../adr/0056-speculation-past-eight-verify-rows-is-numerically-equivalent.md),
  [DFlash2's round cost by rows across lanes](2026-12-06-qwen4-35b-a3bs-dflash2-round-cost-by-rows-across-lanes.md),
  [the dense GEMVs at 4 to 8 rows](2026-12-16-qwen4-35b-a3bs-dense-fp8-gemvs-at-4-to-8-rows-two-warps-for-a-pair-of-rows.md)
- Superseded by: none
- Summary: RTX 5090, NVFP4 file: a 32-row verify round falls 24.3 to 19.3 ms with the MTP head and 23.8 to 19.0 with DFlash2 at 8 requests, tok/s 22 to 26% up, the KLD 1.001 times the launches of 8; 16 rows 10%, 8 rows unchanged

## Question

A verify round past 8 rows ran its dense matrices and its routed experts in launches of 8 rows, so it read every
weight again for every 8. What do kernels that read a weight once for all the round's rows save, and what do they
cost in bits and in quality?

## Evidence

RTX 5090 (170 SMs, PCIe Gen 3 host), sm_120a, the NVFP4 file, hq-e8-2b, under the GPU lock. Raw logs
in `.scratch/983/` of the main checkout.

**The dense products alone**, `ignis_kernel_fp8_decode_bench` on the prototype's kernel (branch
`prototype/wide-verify-rounds`, the same warp: 16 output rows by 16 tokens), every product of a round in one graph, µs,
three passes within 1% of each other but the 64-row launches of 8 (2%):

| | 8 rows, GEMV | 16, launches of 8 | 16, one launch | 32, launches of 8 | 32, one launch | 64, launches of 8 | 64, one launch |
|---|--:|--:|--:|--:|--:|--:|--:|
| GDN in-projection, 12,352 rows | 538 | 1,065 | 756 | 2,041 | 610 | 4,191 | 961 |
| GDN out-projection, 2,048 rows of 4,096 columns | 245 | 422 | 599 | 775 | 622 | 1,428 | 843 |
| attention q, k, v | 139 | 266 | 205 | 499 | 192 | 993 | 206 |
| attention out, 2,048 rows of 4,096 columns | 81 | 141 | 200 | 258 | 207 | 476 | 283 |
| indexer | 43 | 89 | 89 | 172 | 91 | 277 | 93 |
| shared expert, gate and up | 167 | 330 | 364 | 646 | 374 | 1,032 | 403 |
| shared expert, down | 96 | 228 | 113 | 438 | 125 | 816 | 182 |
| head | 318 | 631 | 318 | 1,252 | 324 | 2,498 | 462 |
| **all together** | 1,628 | 3,174 | 2,643 | 6,082 | 2,547 | 11,779 | 3,434 |

**The experts alone**, a layer of real experts on selections drawn from the routing of written text, µs, median of 7,
byte-identical accumulators throughout:

| lanes x columns | rows | distinct experts | launches of 8 | one launch | the bytes alone at the card's bandwidth |
|---|--:|--:|--:|--:|--:|
| 8 x 2 | 16 | 71 | 101 | 88 to 92 | 70 |
| 8 x 4 | 32 | 94 | 143 | 113 | 93 |
| 4 x 8 | 32 | 75 | 112 | 90 | 74 |
| 8 x 8 | 64 | 120 | 214 | 147 | 119 |

**Served**, the 0.12.0 server against the change's, the same flags, 7 drafts, the whole window verified
(`--spec-draft-column-cost 0`) at 16 and 32 rows and the defaults at 8, requests of 900 tokens at temperature 0 over
21,000 characters of source, each with a fresh nonce; the round is the median gap between two chunks of a stream, the
speed the median request's. At 32 rows before, after, after, before, each cell the mean of two; one run an arm
elsewhere.

| drafter, row budget | requests | round before, ms | after | tok/s a request, before | after |
|---|--:|--:|--:|--:|--:|
| MTP head, 32 | 8 | 24.31 | 19.28 | 143.6 | 175.8 |
| MTP head, 32 | 4 | 23.76 | 18.97 | 230 | 281 |
| DFlash2, 32 | 8 | 23.77 | 18.95 | 124.9 | 157.2 |
| DFlash2, 32 | 4 | 22.63 | 17.94 | 169 | 207 |
| MTP head, 16 | 8 | 13.75 | 12.35 | 142.6 | 160.7 |
| MTP head, 16 | 4 | 13.02 | 11.71 | 276.0 | 302.5 |
| MTP head, 8 (the default) | 8 | 7.20 | 7.19 | 141.5 | 141.7 |
| MTP head, 8 (the default) | 4 | 7.31 | 7.30 | 267.5 | 273.6 |

The speed of one arm moves with its texts' acceptance (4 requests at 32 rows, the MTP head: 219 and 242 before, 315
and 248 after); the round does not (within 1%).

**Quality**, `qwen4_kld --route verify --lanes 8 --drafts 3 --rows 32`, 197,440 positions, KL divergence from the BF16
reference: 0.053489 in launches of 8, 0.053544 as it ships, 1.001 times, top-1 91.20% and 91.16%.

**Bits.** `ignis_kernel_moe_nvfp4_decode_test` holds the experts' accumulators to the 8-row kernel's at 1 to 64 rows,
byte for byte; that kernel's PTX is the one before the change. `ignis_kernel_fp8_linear_test` holds the dense route
within the fp32 accumulation bound of fp64, and a token to the same bits in calls of 9 to 64 tokens, at any place and
beside any segments. At the attention's output the largest change of a row is 0.5% of its largest value.

## Finding

- Observed: with both kernels a round of 32 rows is 20 to 21% shorter with either drafter at 4 and at 8 requests, and
  a round of 16 rows 10%. Rounds of 8 rows, the default, do not change.
- Observed: the MTP head's own layer, past 8 rows, takes the same kernels (its projections and its NVFP4 experts):
  its figures hold both.
- Observed: at 8 requests the MTP head writes the most at 32 rows (176 tok/s a request, against 161 at 16 and 142 at
  8); at 4 requests 16 rows (303) are no worse than 32 (281), one run against two.
- Observed: the experts keep their bits; the dense products do not, and the quality does not move with them.
- Inferred: past 8 rows a dense product is bound by how fast its weights arrive and by how many warps it has. The
  in-projection, which has 772 warps at 16 tokens, costs at 32 rows what it costs at 8; the two projections of 4,096
  columns have 128, under one an SM, and at 16 rows lose to the launches of 8 (599 µs against 422).

## Implications

- A budget of 32 rows is worth naming from eight requests on, and at 16 to 32 rows from four. The default stays at 8,
  where one request alone loses nothing.
- The round times the `rtx5090` profile prices DFlash2 rounds at (`RoundCosts`) are of launches of 8: they price a
  round past 8 rows above its cost.

## Limits and unknowns

- One card. The route runs on every card of compute capability 12.0 and up; an RTX 50 of fewer SMs has more warps an
  SM and proportionally less bandwidth, and was not timed. RTX 30 and RTX 40 cards kept the launches of 8 here, their
  tensor cores summing in fp32 at half rate; #986 timed the one launch on both and they take it too
  ([finding](2026-12-17-qwen4-35b-a3bs-mtp-head-at-32-rows-by-default.md)).
- One kind of text, written code documentation.
- The shared gate and up and the two 4,096-column projections are slower in one launch at 9 to 16 rows than in
  launches of 8, about 0.27 ms of a round; every product takes one launch all the same, so that a row's bits do not
  follow its round's width.

## Follow-ups

- More warps for the products of few output rows at 9 to 16 tokens.
- The round times by width and window, timed again: https://github.com/gpillon/ignis/issues/984.
- What a round past 8 rows still runs row by row or in launches of 8: the attention, the hyper-connection mixes.
