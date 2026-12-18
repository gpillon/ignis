# On an RTX 3090 a Qwen4-35B-A3B verify round within 8 rows is faster in one launch: 8 rows 27.8 to 19.4 ms, one request writes code 16% faster; on the RTX 5090 it is slower, so the card decides

- Kind: experiment
- Status: current
- Observed: 2026-12-18
- Last verified: 2026-12-18
- Scope: kernel / a verify round within 8 rows (`fp8_linear_verify.cu`, `hc_verify.cu`, `heads.h`,
  `kernel/src/flash_next/`), and the setting that names its rows (`spec.draft_launch_rows`)
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/987,
  [ADR 0056](../adr/0056-speculation-past-eight-verify-rows-is-numerically-equivalent.md),
  [the MTP head at 32 rows by default](2026-12-17-qwen4-35b-a3bs-mtp-head-at-32-rows-by-default.md)
- Superseded by: none
- Summary: Verify round within 8 rows, dense matrices and mixes in one launch: RTX 3090 2/4/8 rows 14.6/19.3/27.8 to 12.6/16.8/19.4 ms, one request code +16%, sampled +12%; RTX 5090 slower (8 rows 7.8 to 10.0 ms); KLD 0.994 times

## Question

Since #986 a Qwen4-35B-A3B verify round past 8 rows takes its dense FP8 matrices and its hyper-connection mixes in one
launch a product on the tensor cores. A round within 8 rows takes them a row at a time on the CUDA cores, with the bits
of the same rows decoded without speculation. Does the one launch pay within 8 rows too, and on which cards?

## Evidence

A prototype read the rows from which a verify call takes the one launch from the environment (9, what `main` did, or
2), with nothing else changed. MTP head, trellis file, context 131,072, 8 lanes loaded; a round's time is the median of
the rounds of 900-token answers about source files.

**RTX 3090** (rented, 24 GB, driver 620.73, the machine of the #986 runs), one request with a fixed window of 1, 3 and
7 drafts, and two requests with 3:

| Round | A row at a time | One launch |
|---|--:|--:|
| 1 row, speculation off | 12.24 ms | – |
| 2 rows (1 request, 1 draft) | 14.60 ms | 12.60 ms |
| 4 rows (1 request, 3 drafts) | 19.32 ms | 16.80 ms |
| 8 rows (1 request, 7 drafts) | 27.77 ms | 19.36 ms |
| 8 rows (2 requests, 3 drafts) | 27.31 ms | 22.71 ms |

Served with the default draft length (32 rows, `spec.draft_column_cost` 0.2 a row within 8), tokens a second over all
requests:

| Requests | Text | A row at a time | One launch |
|--:|---|--:|--:|
| 1 | code | 143.9 | 166.6 |
| 1 | sampled | 111.5 | 125.4 |
| 2 | code | 267.9 | 265.9 |
| 2 | sampled | 208.4 | 206.1 |
| 4 | code | 447.8 | 447.8 |
| 4 | sampled | 363.9 | 368.3 |

With the one launch, a cost a row within 8 of 0.058, 0.1 and 0.14 in place of 0.2 wrote one request's code at 173.0,
172.1 and 167.8 tokens a second, and two and four requests' within 5% either way: no price beats the default's beyond
the noise of a 5-second window. The loaded server holds the same memory within 4 MiB either way.

**RTX 5090**, same file, windows of about one second, the one launch read twice at 3 drafts:

| Round | A row at a time | One launch |
|---|--:|--:|
| 2 rows (1 request, 1 draft) | 4.53 ms | 5.17 ms |
| 4 rows (1 request, 3 drafts) | 5.88 ms | 6.09 and 6.27 ms |
| 8 rows (1 request, 7 drafts) | 7.75 ms | 10.03 ms |
| 8 rows (2 requests, 3 drafts) | 7.95 ms | 8.05 and 8.53 ms |

**Quality.** KL divergence against the BF16 reference on the verify route, 2 lanes of 4 columns (8 rows), trellis
file, 197,440 positions, RTX 5090: 0.064092 a row at a time, 0.063729 in one launch (0.994 times); top-1 agreement
90.520% and 90.573%. Forced along speculation off's text on the RTX 5090, one, two and four lanes at 8 rows, at a
short prompt and past the dense threshold, every one of the 546 rows of rounds in one launch moved some bit, and 2 of
them sat outside ADR 0056's row bounds, within the share of isolated rows it allows; the mean log-probability stayed
within its bound
(`a_qwen4_round_within_eight_rows_in_one_launch_is_numerically_equivalent_to_speculation_off`).

## Finding

On an RTX 3090 the CUDA cores take a round's rows one after another, so one request's round grows by about 2.2 ms for
each draft more, the head's chain step of about 0.35 ms included, where the one launch reads each weight once for all
the rows and grows by about 1.1 ms. From 2 rows the one launch wins, by 30% at 8 rows. One request, whose rounds never pass 8 rows, writes code 16% faster and sampled text 12%. From two requests
on nothing moves: the draft length already takes those rounds past 8 rows, where they were in one launch.

On the RTX 5090 a row at a time is the faster way within 8 rows: one request's round is 14% slower in one launch at 2
rows and 29% at 8.

So the rows a round takes the one launch from are a setting, `spec.draft_launch_rows`, 9 by default, and a card of
compute capability 8.x decides 2 where no one names it.

## Implications

- On an RTX 30 or RTX 40 card a round of 2 to 8 rows no longer has speculation off's bits, so one request's greedy text
  can differ from speculation off's where two tokens are nearly tied (ADR 0056). `spec.draft_launch_rows: 9` keeps them.
- The 16 GB and 12 GB profiles, whose rounds stay within 8 rows at every number of requests, take the one launch on
  those cards for all of them.
- The draft length's price within 8 rows stays `spec.draft_column_cost`.

## Limits and unknowns

- One card of capability 8.x, one file, 5-second windows a cell. An RTX 4090 was not timed: by the costs of #986 its
  round of 8 rows would take about 13 ms in place of 17.
- The 16 GB and 12 GB profiles on an 8.x card were not timed.
- DFlash2's rounds take the same kernels and were not timed, and the card decides 2 for them too.
- Capability 8.x is one card here, an RTX 3090 (8.6); cards of 8.0, 8.7 and 8.9 take 2 untimed.
- The KL divergence was read on the RTX 5090 alone, as for #986.
- A round of one row with speculation on is a decode round's and was left as it is.
- In a round of 2 to 4 rows the mix before the MoE keeps the decode route, where its pending inject rides the mix's own
  launch (#823); that mix in one launch was not tried, so those rounds' numbers above are with it as it is.

## Follow-ups

- None filed.
