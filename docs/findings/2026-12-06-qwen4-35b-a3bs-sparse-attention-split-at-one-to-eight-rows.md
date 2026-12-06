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
- Summary: RTX 5090, Qwen4-35B-A3B's sparse attention: the one-row split costs nothing at 1-3 rows and +9-17% at 8; a fixed 64-token split in 8-warp blocks takes 0.81-0.95x at 1-6 rows, +2-9% at 8, but moves every decode bit

## Question

A decode or verify call's sparse attention spreads each row's list of up to 2,051 tokens over splits of a chunk of
tokens, merged by a combine, and until #831 the chunk followed the call's row count: 32 tokens at 1 to 3 rows, 64 at 4
to 7, 96 at 8 (`splits_of`, `kernel/src/flash_next/qsa_sparse.cu`). A lane's attention then rounds differently when
its round changes width, which breaks ADR 0056's promise that drafting leaves a draft-free run's state. What does each
rule whose split no longer follows the rows cost against today's, at 1, 3 and 8 rows over 1 to 4 lanes, at 2K to 128K
tokens of context?

## Evidence

- Tool: `ignis_kernel_flash_next_sparse_bench qwen4-35b-a3b 200` (`kernel/tests/bench_flash_next_sparse.cu`):
  `sparse::attend`, its combine included, from BF16 pages one call after a 256 MiB L2 flush (the BF16 KV route), or by
  list index from rows written again just before (the hq-e8-2b route, whose decode leaves them hot) as a captured graph
  of ten calls; each row's list the checkpoint's selection shape at its position; the mean of the middle 80% of 200
  samples. The card's event clock steps about 2 us, which the ten-call graph spreads over ten calls.
- The candidates ran from scratch builds of `fcc7d438` and `b7b88c08` whose split took an override (never committed),
  interleaved with today's rule, two passes each, under the GPU lock on 2026-12-06, the card not declared quiet. The
  table's runs and the first chunk runs had no compiler on the host (checked before and after each run); the
  block-taking-several-splits runs had one or two. Passes agree to 0.1 us but for a few cells at 1.3 us.
- Microseconds a call, today's rule, the one-row split (every call of up to 8 rows split as one row: 65 splits of one
  32-token tile, the 128-thread block of today) and a fixed split of one 64-token tile in a block of 8 warps (33 splits):

| source, context | lanes x columns | today | one-row split | 64-token tile, 8 warps |
|---|---|--:|--:|--:|
| by index, 8K-128K | 1 x 1 / 2 x 1 | 12.7 / 13.1 | 12.7 / 13.1 | 10.7 / 10.7 |
| by index, 8K-128K | 1 x 3 / 3 x 1 | 18.0 / 18.0 | 18.0 / 18.0 | 15.8 / 15.8 |
| by index, 8K-128K | 2 x 3 / 3 x 2 | 24.4 / 24.4 | 23.9 / 23.9 | 21.6 / 21.6 |
| by index, 8K-128K | 4 x 1 | 17.0 | 18.6 | 16.2 |
| by index, 8K-128K | 1 x 8 / 2 x 4 / 4 x 2 | 25.8 / 25.4 / 25.8 | 28.1 / 28.1 / 28.1 | 26.3 / 26.3 / 26.3 |
| by index, 2K | 1 x 8 / 2 x 4 / 4 x 2 | 24.0 / 24.2 / 24.2 | 28.0 / 28.0 / 28.0 | 26.2 / 26.2 / 26.2 |
| pages, 2K | 1 x 1 / 1 x 3 | 25.5 / 31.7 | 25.5 / 31.7 | 23.5 / 29.7 |
| pages, 2K | 2 x 3 / 3 x 2 | 44.5 / 46.0 | 44.4 / 44.1 | 42.0 / 42.1 |
| pages, 2K | 4 x 1 | 40.7 | 42.9 | 39.8 |
| pages, 2K | 1 x 8 / 2 x 4 / 4 x 2 | 40.9 / 42.9 / 46.1 | 43.7 / 48.0 / 52.2 | 42.0 / 44.1 / 48.4 |
| pages, 128K | 1 x 1 / 1 x 3 | 25.8 / 39.8 | 25.8 / 39.8 | 23.9 / 37.6 |
| pages, 128K | 2 x 3 / 3 x 2 | 58.6 / 59.8 | 54.7 / 54.7 | 52.2 / 52.2 |
| pages, 128K | 4 x 1 | 42.0 | 44.0 | 41.9 |
| pages, 128K | 1 x 8 / 2 x 4 / 4 x 2 | 60.3 / 60.5 / 61.8 | 62.8 / 63.9 / 64.4 | 61.1 / 61.5 / 62.4 |

  The 8K and 32K pages rows lie between the 2K and 128K ones.
- Two more rules, timed one call at a time (the coarser first form of the tool): a fixed chunk of 64 or 96 tokens
  walked as two or three 32-token tiles in today's block costs 1.11-1.56x of today at one row, and a block that takes
  two or three of the one-row split's splits in turn, each from fresh accumulators to its own partial (the one-row
  split's bits in fewer blocks), costs 1.01-1.77x of today at every width, more than the one-row split everywhere.
- Flash-Next's geometry, today against the one-row split, one call at a time: equal at 1 to 3 rows, 0.93-1.00x at 6,
  +2-12% at 4 and 8 rows.
- ADR 0056's tests on Qwen4-35B-A3B (`flash_next_speculative_gpu.rs`, the default budget's cells teacher-forced on
  speculation off's text): in BF16 KV the verify rows of 2 lanes x 4 columns and 4 lanes x 2 sat at most 29.5 and 55.25
  BF16 ulps from speculation off's rows before the one-row split (#825's run, 2026-12-05) and 0 after it, every row bit
  for bit; under hq-e8-2b they still drift (23.75-27.5 ulps), where a verify row reads its window's own rows fresh and a
  later round reads them back from the ring.

## Finding

Observed: the one-row split runs today's splits at 1 to 3 rows and takes today's time; at 6 rows it is 0.91-0.98x, at
4 rows 1.05-1.09x, at 8 rows 1.01-1.13x from the pages and 1.09-1.17x by index (2.3 us a call past 2K tokens, 4 us
at 2K). The fixed split of one 64-token tile in a block of 8 warps also keeps a row's arithmetic whatever its round
carries, and it is faster than today at 1 to 6 rows (by index 0.81-0.89x, from the pages 0.87-0.95x), even at 4 x 1
(0.95-1.00x), and costs 1.02-1.09x at 8 rows, less than the one-row split there; it moves the bits of every call, a
lone request's plain decode among them. Slower everywhere: fixed wider chunks in today's block, and today's block taking
several one-row splits in turn.

Observed besides: with the attention no longer following the round's rows, a BF16 verify round of up to 8 rows gives
speculation off's rows bit for bit, so the attention split was the last part of such a round whose arithmetic followed
the round's width.

Inferred: a chunk from the visible length alone gives the same splits as a fixed chunk past about 2K visible tokens,
where a row's list holds 2,048 to 2,051 tokens whatever the context, so it was not built. The 64-token tile wins where
the block count is small (two 32-token tiles in one step of 8 warps rather than two blocks or two steps) and loses at
8 rows, where its 528 blocks of 256 threads, by an estimate of its registers, no longer fit one wave.

## Implications

- #831 ships the one-row split: a lone request's rounds with or without MTP keep their bits and their time, rounds of
  6 rows gain, rounds of 4 and 8 rows pay up to 2.3 us an attention call past 2K tokens (4 us at 2K). Whether a served
  round shows it is the served pair's to say (#811's command).
- The 64-token tile is the faster rule at the widths a served Qwen4-35B-A3B runs most, but it changes every decode
  call's bits, which #810's quality rule, read on the prefill route, does not see, and on its own branch it fails one
  of ADR 0056's tests: the default budget's hq-e8-2b cell of 2 lanes x 4 columns keeps 16 rows on the teacher's text
  against a floor of 39 (44 with the one-row split), its picks moving earlier, while its BF16 cells keep speculation
  off's rows bit for bit. It stays off: the owner's to take.
- Flash-Next keeps the split that follows the rows until #826; its numbers above are that decision's starting point.

## Limits and unknowns

- One call at a time on a flushed L2 from the pages, ten hot calls in a graph by index; a round runs the call among
  other kernels.
- No served measurement here: the round's attention is 6% of a Qwen4-35B-A3B token alone (#811's budget), so a few us
  a call across the attention layers is within a served run's noise but for the widest rounds.
- Not tried: the 64-token tile with fewer registers a thread, so that 8 rows fit one wave.

## Follow-ups

- https://github.com/gpillon/ignis/issues/826 (Flash-Next's split).
