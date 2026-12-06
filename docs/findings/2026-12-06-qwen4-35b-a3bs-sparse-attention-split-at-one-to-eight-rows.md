# Qwen4-35B-A3B's sparse attention split at one to eight rows, on the RTX 5090

- Kind: experiment
- Status: current
- Observed: 2026-12-06
- Last verified: 2026-12-06
- Scope: kernel / Flash-Next program: the QSA sparse attention of a decode or verify call
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/831, https://github.com/gpillon/ignis/issues/826,
  [ADR 0056](../adr/0056-speculation-past-eight-verify-rows-is-numerically-equivalent.md)
- Superseded by: none
- Summary: RTX 5090, Qwen4-35B-A3B's sparse attention: splitting a call of up to 8 rows as one row costs nothing at 1-3 rows, 0.91-1.00x at 6, up to +21% (6 us a call) at 4-8; fixed wider chunks lose 1.11-1.56x at one row

## Question

A decode or verify call's sparse attention spreads each row's list of up to 2,051 tokens over splits of a chunk of
tokens, merged by a combine, and until #831 the chunk followed the call's row count: 32 tokens at 1 to 3 rows, 64 at 4
to 7, 96 at 8 (`splits_of`, `kernel/src/flash_next/qsa_sparse.cu`). A lane's attention then rounds differently when
its round changes width, which breaks ADR 0056's promise that drafting leaves a draft-free run's state. What does each
rule whose split no longer follows the rows cost against today's, at 1, 3 and 8 rows over 1 to 4 lanes, at 2K to 128K
tokens of context?

## Evidence

- Tool: `ignis_kernel_flash_next_sparse_bench qwen4-35b-a3b 200` (`kernel/tests/bench_flash_next_sparse.cu`): one
  `sparse::attend` call, its combine included, after a 256 MiB L2 flush, from BF16 pages (the BF16 KV route) or by list
  index from rows written again after the flush (the hq-e8-2b route, whose decode leaves them hot); each row's list the
  checkpoint's selection shape at its position; the median of 200 calls a cell.
- The candidates ran from one binary built on `409f78fe` with a scratch override of the split (a fixed chunk of 1, 2 or
  3 tiles of 32 tokens for every call of up to 8 rows, never committed), today's rule and the three interleaved, two
  passes, under the GPU lock on 2026-12-06 with no compiler running on the host before or after any run (checked). The
  two passes' medians agree to 1 us, most of them exactly. The card's event clock steps about 2.05 us, so a difference
  below that is not resolved. The build of #831 (`25e9c9a7`) reproduces the chunk-32 column.
- Microseconds a call (splits in brackets for today's; the one-row split is always 65, chunk 64 33, chunk 96 22):

| source, context | lanes x columns | today | one-row split (chunk 32) | chunk 64 | chunk 96 |
|---|---|--:|--:|--:|--:|
| pages, 2K | 1 x 1 | 25.5 (65) | 25.5 | 31.7 | 37.8 |
| pages, 2K | 1 x 3 / 3 x 1 | 31.7 / 37.8 (65) | 31.7 / 37.9 | 33.7 / 35.8 | 39.7 / 41.9 |
| pages, 2K | 2 x 3 / 3 x 2 | 44.0 / 46.0 (43) | 44.0 / 44.0 | 44.0 / 45.8 | 41.9 / 42.3 |
| pages, 2K | 4 x 1 | 40.1 (64) | 42.0 | 37.8 | 42.7 |
| pages, 2K | 1 x 8 / 2 x 4 / 4 x 2 | 39.9 / 42.0 / 46.0 (32) | 43.4 / 48.0 / 52.1 | 44.1 / 46.0 / 55.6 | 39.9 / 41.9 / 44.0 |
| pages, 128K | 1 x 1 | 25.6 (65) | 25.6 | 33.7 | 39.9 |
| pages, 128K | 1 x 3 / 3 x 1 | 39.8 / 39.9 (65) | 39.9 / 39.9 | 35.8 / 37.8 | 42.5 / 44.4 |
| pages, 128K | 2 x 3 / 3 x 2 | 58.3 / 59.3 (43) | 54.2 / 54.2 | 58.4 / 58.5 | 48.1 / 48.3 |
| pages, 128K | 4 x 1 | 41.9 (64) | 44.0 | 39.9 | 46.0 |
| pages, 128K | 1 x 8 / 2 x 4 / 4 x 2 | 60.3 / 60.4 / 62.4 (32) | 62.4 / 64.3 / 64.5 | 60.5 / 61.6 / 62.4 | 59.4 / 60.4 / 60.6 |
| by index, 8K-128K | 1 x 1 | 18.4 (65) | 18.4 | 20.5 | 22.5 |
| by index, 8K-128K | 1 x 3 / 3 x 1 | 24.4 / 24.3 (65) | 24.5 / 24.4 | 20.5 / 20.5 | 22.5 / 22.5 |
| by index, 8K-128K | 2 x 3 / 3 x 2 | 30.7 / 30.7 (43) | 30.7 / 30.7 | 30.7 / 30.7 | 24.6 / 24.6 |
| by index, 8K-128K | 4 x 1 | 23.4 (64) | 24.6 | 21.6 | 23.6 |
| by index, 8K-128K | 1 x 8 / 2 x 4 / 4 x 2 | 30.7 (32) | 34.8 | 32.8 | 30.7 |

  By index at 2K the 8-row calls take 28.7 us today and 34.8 at the one-row split; the 8K and 32K pages rows lie between
  the 2K and 128K ones.
- Flash-Next's geometry on the same tool and day, today against the one-row split: equal at 1 to 3 rows, 0.93-1.00x at
  6, +2-12% at 4 and 8 rows.
- ADR 0056's tests on Qwen4-35B-A3B (`flash_next_speculative_gpu.rs`, the default budget's cells teacher-forced on
  speculation off's text): in BF16 KV the verify rows of 2 lanes x 4 columns and 4 lanes x 2 sat at most 29.5 and 55.25
  BF16 ulps from speculation off's rows before the one-row split (#825's run, 2026-12-05) and 0 after it, every row bit
  for bit; under hq-e8-2b they still drift (23.75-27.5 ulps), where a verify row reads its window's own rows fresh and a
  later round reads them back from the ring.

## Finding

Observed: the one-row split (every call of up to 8 rows split as a call of one row, 65 splits of one tile) runs the
same splits as today at 1 to 3 rows and takes the same time; at 6 rows it is 0.91-0.96x from the pages and equal by
index; at 4 rows it is 1.04-1.09x; at 8 rows 1.00-1.14x from the pages and 1.13-1.21x by index, at most about 6 us a
call (4.1 us past 2K tokens by index). A fixed chunk of 64 or 96 tokens also keeps a row's bits whatever its round
carries, and chunk 96 is the cheapest at 6 and 8 rows, but both cost 1.11-1.56x at one row, and both change the bits
of every call, a lone request's plain decode among them. Chunk 64 is faster than today at 3 rows by index (20.5 against
24.4 us).

Observed besides: with the attention no longer following the round's rows, a BF16 verify round of up to 8 rows gives
speculation off's rows bit for bit, so the attention split was the last part of such a round whose arithmetic followed
the round's width.

Inferred: a chunk from the visible length alone gives the same splits as a fixed chunk past about 2K visible tokens,
where a row's list holds 2,048 to 2,051 tokens whatever the context, so it was not built. #831 takes the one-row
split: it leaves the one-row and three-row calls, a lone request with or without MTP, and their bits as they were, and
its cost falls on rounds of 4 to 8 rows.

## Implications

- Qwen4-35B-A3B's rounds of 4 to 8 rows pay up to about 6 us per attention call; rounds of 1 to 3 rows pay nothing and
  rounds of 6 rows gain on BF16 KV. Whether a served round shows it is the served pair's to say (#811's command).
- Flash-Next keeps the split that follows the rows until #826; its numbers above are that decision's starting point.
- Chunk 64's 3-row gain is a candidate of its own, one that moves every call's bits and so meets #810's quality rule.

## Limits and unknowns

- One call at a time on a flushed L2; a round runs the call inside a CUDA graph among other kernels.
- The event clock's step (about 2 us) is a third of the largest difference.
- Not built: a kernel whose blocks walk several tiles each and still write one partial per tile, the one-row split's
  bits with fewer blocks, which might take back part of the 8-row cost.

## Follow-ups

- https://github.com/gpillon/ignis/issues/826 (Flash-Next's split).
