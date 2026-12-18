# Qwen4-35B-A3B's MTP head at 32 rows by default: eight requests write code 72% faster on the RTX 5090, 92% on an RTX 4090 and twice as fast on an RTX 3090, one request unchanged

- Kind: experiment
- Status: current
- Observed: 2026-12-17
- Last verified: 2026-12-17
- Scope: kernel / a verify round past 8 rows (`hc_verify.cu`, `indexer.cu`, `qsa_sparse.cu`, `kernel/src/flash_next/`),
  and the MTP head's draft length (`mtp_length.h`, `crates/core/src/draft_length.rs`)
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/986,
  [ADR 0056](../adr/0056-speculation-past-eight-verify-rows-is-numerically-equivalent.md),
  [ADR 0112](../adr/0112-qwen4-35b-a3bs-dflash2-lanes-verify-the-drafts-that-pay-by-the-chance-the-drafter-states-and-the-measured-cost-of-a-column.md),
  [the dense products and the experts in one launch](2026-12-17-qwen4-35b-a3bs-verify-rounds-past-8-rows-in-one-launch-a-product.md)
- Superseded by: none
- Summary: MTP head, 8 to 32 rows by default, 8 requests on code: RTX 5090 1,149 to 1,981 tok/s (trellis 1,152 to 1,928), RTX 3090 301 to 604, RTX 4090 454 to 870 at the 8.x price of a round; sampled +29 to +87%; KLD 1.004 times (NVFP4), 0.996

## Question

With the dense products and the NVFP4 experts of a round past 8 rows in one launch each (#983), what do the stages
left in launches of 8 give, can the draft length choose such rounds without a table of one card's times, and is a wider
row budget then the better default?

## Evidence

RTX 5090 (170 SMs, PCIe Gen 3 host), sm_120a, hq-e8-2b, under the GPU lock. Raw logs in `.scratch/986/` of the main
checkout.

**What changed.** Past 8 rows the hyper-connection mixes take one launch a product on the tensor cores and the combine
one launch, and the trellis experts one launch after one that lists them, each expert read once for up to eight of the
rows that selected it; a call's lanes are scored and selected in one launch a stage; a lane's later columns read the
keys and values its first column decoded; the head runs on each lane's last row alone. All but the mixes' products give
the same bits. The
draft length corrects the chance the head states, prices a round by its rows (`1 + 0.2 (r - 1)` of a round of one row
up to 8 rows, `2.3 + 0.07 r` past them, 0.073 a step of the chain), and stops the chain for a round's requests together.

**Served**, `main` at #983 against this change, the default settings with the MTP head at 7 drafts, 8 decode lanes, a
context of 131,072, requests of 900 tokens, each with a fresh nonce, all requests' tok/s over the window where every
one writes. Code: documentation of 21,000 characters of source at temperature 0. Sampled: prose, conversation and code
at temperature 1. Each cell the mean of two runs, of five for one
sampled request.

| file, text | requests | before | after | |
|---|--:|--:|--:|--:|
| NVFP4, code | 8 | 1,149 | 1,981 | +72% |
| | 4 | 1,078 | 1,502 | +39% |
| | 2 | 1,014 | 1,173 | +16% |
| | 1 | 768 | 778 | +1% |
| NVFP4, sampled | 8 | 1,116 | 1,498 | +34% |
| | 4 | 934 | 935 | 0 |
| | 2 | 699 | 691 | -1% |
| | 1 | 392 | 399 | +2% |
| trellis, code | 8 | 1,152 | 1,928 | +67% |
| | 4 | 1,081 | 1,406 | +30% |
| | 2 | 1,042 | 1,151 | +10% |
| trellis, sampled | 8 | 1,098 | 1,416 | +29% |
| | 4 | 929 | 898 | -3% |
| | 2 | 678 | 678 | 0 |

One request's speed moves by 10 to 20% from run to run with the text it writes. At eight requests the round of 32 rows
takes 13.5 ms with the NVFP4 file (19.3 after #983) and 14.2 with the trellis file, 16.4 while its experts took 8 rows a
launch. DFlash2 keeps its 8 rows and its speed (eight requests: rounds of 7.1 ms before and after).

**RTX 3090 and RTX 4090**, rented for this, the trellis file, Linux, 8 decode lanes, a context of 131,072, the requests
above, one run a cell; all requests' tok/s. The costs a card of compute capability 8.x takes are a base of 0.96 and
0.058 a row:

| card, text | requests | 8 rows | 32 rows, the RTX 5090's costs | 32 rows, the 8.x costs | |
|---|--:|--:|--:|--:|--:|
| RTX 3090, code | 8 | 301 | 610 | 604 | +101% |
| | 4 | 282 | 276 | 450 | +60% |
| | 2 | 214 | 214 | 267 | +25% |
| RTX 3090, sampled | 8 | 293 | 542 | 548 | +87% |
| | 4 | 254 | 249 | 368 | +45% |
| RTX 4090, code | 8 | 454 | 905 | 870 | +92% |
| | 4 | 432 | 419 | 630 | +46% |
| | 2 | 329 | 330 | 368 | +12% |
| RTX 4090, sampled | 8 | 444 | 821 | 793 | +79% |
| | 4 | 389 | 382 | 503 | +29% |

The 3090 at 8 rows and at 32 with the RTX 5090's costs is the mean of two runs, at most 4% apart. On it 32 rows in launches of 8
(`IGNIS_FP8_VERIFY=0`) give 297, 267 and 213 on code and 260 and 248 on sampled text: the gain is the one launch's.
There the greedy texts are those of 8 rows, 14 of 14; in one launch 3 of 14 on the 3090 and 4 of 14 on the 4090, as
ADR 0056 expects past 8 rows.

The time of a round by its rows, ms, up to 8 with speculation off, past them with 3 drafts a lane, the chain's three
steps in it:

| rows | 1 | 2 | 4 | 8 | 12 | 16 | 24 | 32 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| RTX 3090 | 12.3 | 14.1 | 18.3 | 26.4 | 21.3 | 24.6 | 30.3 | 35.5 |
| RTX 4090 | 7.7 | 9.0 | 11.6 | 17.2 | 15.3 | 17.0 | 19.9 | 22.7 |

0.96 and 0.058 are the 3090's line from 12 to 32 rows, the chain's three steps taken off it at the 0.35 ms, 0.03 of a
round of one row, each takes there. The 4090's own is 1.31 and 0.048, and it writes within 4% of the same at it: 901,
618 and 366 on code, 793 and 507 on sampled text. A load still prices a step at 0.073, so a round of 32 rows 5% over its
time; at 0.03 nothing moves on the 3090.

**The trellis experts**, `ignis_kernel_moe_bench_qwen4 --verify`, a layer's call in launches of 8 and in one, the rows
sharing experts so that 32 of them select 95 distinct ones; a row's bits are the same (`test_flash_next_moe_rows`, up
to 64 rows):

| rows | 8 | 12 | 16 | 24 | 32 | 48 | 64 |
|---|--:|--:|--:|--:|--:|--:|--:|
| launches of 8, µs | 34.7 | 59.9 | 70.1 | 107.0 | 143.5 | 215.7 | 297.2 |
| one launch, µs | 35.9 | 44.0 | 53.9 | 78.0 | 107.2 | 159.6 | 213.1 |

**Quality**, `qwen4_kld --route verify --lanes 8 --drafts 3 --rows 32`, 197,440 positions, KL divergence from the BF16
reference:

| file | launches of 8 for the mixes | as it ships | | top-1 before | after |
|---|--:|--:|--:|--:|--:|
| NVFP4 | 0.053489 (and for the dense products) | 0.053717 | 1.004x | 91.20% | 91.18% |
| trellis | 0.064033 | 0.063786 | 0.996x | 90.55% | 90.55% |

**The text a row is read on.** The mean log-probability of the wide rounds against speculation off's, on speculation
off's greedy text, -0.025 to -0.018 (trellis, 8 requests, 312 tokens); on the text the wide rounds write themselves,
+0.015 to +0.006. The launches of 8 of `main` behave the same (NVFP4, BF16 KV: -0.002 and +0.032).

**A length that reads a later draft.** In exact arithmetic, a toy target and drafter, two lanes: choosing the best
window under the price above takes a sampled text up to 0.0012 (total variation over six tokens) off the target's
distribution; leaving out the last draft or none, 0 (`sampled_chain_length.rs`).

**Memory**, the WDDM dedicated counter of a started server, two starts each: 28,504 and 28,504 MiB at 32 rows, 28,468
and 28,480 at 8: 24 to 36 MiB more, where the plan's line for the narrower rounds' graphs grows by 82. On the RTX 3090,
the driver's count after the load, one or two starts each: 23,050 MiB at 32 rows, 22,766 at 8, 284 more.

## Finding

- Observed: past 8 rows the round of 32 rows costs 30% less than after #983, and the head at 32 rows writes faster than
  at 8 from two requests on code and at eight on sampled text; at two and four requests that sample it writes the same.
- Observed: the price by rows, two costs past 8 rows, chooses rounds within 8 rows where the drafts do not pay: four
  requests that sample run rounds of 8.4 ms, not 13.5.
- Observed: on an RTX 3090 and an RTX 4090 the one launch pays more than on the RTX 5090, though their tensor cores sum
  in fp32 at half rate. With the RTX 5090's costs four requests and two stay within 8 rows there and gain nothing; with
  their own they gain 12 to 60%.
- Observed: on both, a round of 12 rows in one launch takes less time than one of 8 rows on the scalar kernels.
- Observed: the quality does not move with either file.
- Inferred: a greedy text is its own route's likeliest, so a mean log-probability read on one route's text alone shows
  any other route as worse. Read on both texts it says which route reads worse; how far apart the two read is bounded
  beside it.
- Inferred: past 8 rows a round's price steps up, so the best window can turn on a later draft's chance, which an
  earlier draft's draw moved. A length on a lane that samples may read only the chances up to the draft it decides on.

## Implications

- The MTP head takes 32 rows by default on every card, with the dense matrices in FP8, on the trellis
  file too; `spec.draft_rows: 8` gives back speculation off's greedy text at every request count.
- The costs are shares of a round of one row, not times, so they carry to a card whose memory and cores scale together.
  They do not carry across compute capabilities: a card of 8.x takes the ones measured on it.
  `spec.draft_wide_round_cost` and `spec.draft_wide_row_cost` move them.

## Limits and unknowns

- Three cards. The other cards take the default and their capability's costs untimed; the 12 and 16 GB profiles keep
  8 rows.
- The KL divergence was read on the RTX 5090 alone. The 8.x builds run the same products in the same order on their own
  tensor cores, whose rounding was not read. The NVFP4 file does not load on them.
- The head's correction and the costs past 8 rows were fitted on the NVFP4 file's rounds; the trellis file's cost about
  0.7 ms more at 32 rows. The KL divergence of the trellis file was read before its experts took one launch, which moves
  no bit.
- 64 rows: no gain on the prototype, a round being bound by its bytes there.
- Not built here: on RTX 30 and RTX 40 the one launch within 8 rows too. By the line above a round of 8 rows would take about
  17 ms in place of 26 on the 3090 and 13 in place of 17 on the 4090, for bits that are speculation off's today. Built
  since (#987): on the 3090 a round of 8 rows of one request, its chain's seven steps included, 27.8 to 19.4 ms:
  [finding](2026-12-18-on-an-rtx-3090-a-qwen4-35b-a3b-verify-round-within-8-rows-is-faster-in-one-launch.md).

## Follow-ups

- DFlash2's price past 8 rows: https://github.com/gpillon/ignis/issues/984.
