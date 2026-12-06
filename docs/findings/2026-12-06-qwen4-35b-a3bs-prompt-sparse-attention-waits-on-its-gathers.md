# Qwen4-35B-A3B's sparse attention in prompt reading waits on its gathers, on the RTX 5090

- Kind: experiment
- Status: current
- Observed: 2026-12-06
- Last verified: 2026-12-06
- Scope: kernel / Flash-Next program: the QSA sparse attention of a prefill call (`kernel/src/flash_next/qsa_sparse.cu`)
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/837, https://github.com/gpillon/ignis/issues/811,
  https://github.com/gpillon/ignis/issues/810
- Superseded by: none
- Summary: RTX 5090, Qwen4-35B-A3B's prompt sparse attention: bound by gathers waiting one after another, not by bytes or occupancy; the Staged walk takes 0.40-0.54x the time with the same bits, the first token 6.3-8.7% sooner

## Question

Reading a prompt, Qwen4-35B-A3B's sparse attention lists up to 2,051 tokens a row and gathers each listed token's K
and V rows (512 bytes each, two KV heads) for every one of a chunk's 2,048 rows: 8.6 GB a chunk and attention layer.
#837's first part put it second among the stages by time lost against the card's ceiling, at both 8,192 and 65,536
tokens, at 2.4-2.7 TB/s of gathered rows with DRAM idle and 16% of the card's warps in flight. Two causes fit that:
the bytes it gathers, or the wait for each gather at that occupancy. Which one is it, and what removes it while keeping
the output's bits?

## Evidence

- Tool: a scratch microbenchmark (not committed) at Qwen4-35B-A3B's geometry (8 query heads over 2 KV heads of 256):
  one call of 2,048 rows, a chunk, ending at token 8,192 or 65,536, each row's list the checkpoint's selection shape
  (2,049.5 tokens a row on average, 8.60 GB of K and V rows gathered a call), the rows read by position (the hq-e8-2b
  route's decoded scratch) or from BF16 pages through a permuted block table (the BF16 route). Arms: the library's
  `sparse::attend`; copies of its kernel with parts removed; an L2 read of a 16 MB buffer 32 times (the card's rate
  for rows already in L2); the hq-e8-2b decode of the listed rows. CUDA events around 3 calls, the median of 5;
  three runs, interleaved, under the GPU lock on 2026-12-06, no compiler on the host at any run's start or end. Every
  arm that keeps the arithmetic was compared with the library's output byte for byte.
- Milliseconds a call, the range over three runs (the knocked-out copies are the kernel as it was, the PerTile walk):

| arm | 8,192, by position | 8,192, pages | 65,536, by position | 65,536, pages |
|---|--:|--:|--:|--:|
| as it was (PerTile) | 3.43-3.44 | 3.72 | 4.27-4.36 | 4.70 |
| no gather: the tiles' MMAs and softmax only | 0.82-0.83 | 0.82-0.83 | 0.82-0.83 | 0.82-0.83 |
| gather only: no MMA, no softmax | 3.01-3.02 | 3.29-3.31 | 3.83-3.91 | 4.26 |
| neither (lists, barriers, launch) | 0.30-0.34 | 0.30 | 0.30 | 0.30 |
| the same gathers from a 64-token window | 3.30-3.31 | 3.54-3.55 | 3.24-3.33 | 3.44-3.45 |
| a thread's 8 gathers of a tile issued at once | 1.82-1.85 | 2.10-2.11 | 2.06-2.15 | 2.57-2.58 |
| Staged walk (the change) | 1.84-1.87 | 1.81-1.85 | 1.87 | 1.86 |
| Staged walk, gather only | 1.83-1.84 | 1.82-1.84 | 1.83-1.91 | 1.83 |

  The L2 read reaches 5.2-5.5 TB/s; the Staged walk gathers 4.6-4.7 TB/s. Every copy runs 2 blocks an SM (158
  registers a thread as it was, 236 with the gathers issued at once, 183 Staged; 37 KB of shared memory).
- Nsight Compute on the 8,192-token call (one launch each): as it was, L2 throughput 30-32% of its peak, 16.6%
  achieved occupancy, 1.12-1.22 G instructions, the top stall a long scoreboard (5.3 cycles an issue); Staged, L2
  throughput 94.5-96.5%, the same occupancy, 0.50 G instructions.
- Narrower prefill calls, by position and from the pages at 8,192 tokens, Staged against as it was: 9 rows 48-53 us
  against 67-69 (wide spreads, 24-96 us), 16 rows 33-47 against 54-58, 32 rows 47 against 89-96, 50 rows 62-80 against
  107-118.
- The hq-e8-2b decode of the listed rows (what gathering straight from the codec would decode): 0.55-0.57 ns a row,
  9.2-9.5 ms for a chunk's 16.8 M listed rows; decoding each visible row once a chunk, as the route does: 25 us at
  8,192 tokens, 154 us at 65,536.
- Served, #811's command (`ignis-bench qwen4-compare --drafting mtp --starts 3 --at-once 4 --samples 3
  --long-tokens 8192 --longest-tokens 65536`), the release builds of 7628e226 and of the change, Qwen4-35B-A3B trellis
  3.0 with the MTP head (the default drafting), hq-e8-2b, the `rtx5090` profile, chunks of 2,048, three starts each,
  under the GPU lock on 2026-12-06 with no compiler on the host; seconds, in brackets how far apart a build's starts
  were:

| first token | before | after | |
|---|--:|--:|--:|
| 8,192 tokens, one request | 0.845 (0.1%) | 0.786 (0.8%) | -6.9% |
| 8,192 tokens, 4 requests at once | 2.124 (0.4%) | 1.990 (0.9%) | -6.3% |
| 65,536 tokens, one request | 6.924 (0.3%) | 6.361 (0.5%) | -8.1% |
| 65,536 tokens, 4 requests at once (below) | 17.27-17.32 | 15.77-15.81 | -8.7% |

  #811's command times 65,536 tokens with one request only. The 4-at-once cell ran the same flags from a scratch
  harness: #811's prompt generator cut to 65,536 tokens by the server's tokenizer, four streaming requests sent
  together, the median of their first tokens (the bench's rule), two sets of four a start, none sharing a prefix and
  none reading a cached token. The four are read one after another (first tokens at 6.4-7.0, 12.6-13.9, 18.9-20.7 and
  25.2-27.6 s). The table's figures are one start each; a second start of each build had a compiler on the host at its
  end (VOID) and gave 17.25-17.29 and 15.77-15.87.

  The 8,192-token read's GPU work by the server's clock: 819.9 ms before, 748.6 after. Writing (code, JSON,
  conversation, prose) and the short prompt's first token are the same within their spreads; 4 requests at once write
  0.9% faster at temperature 0 and the same at temperature 1, a decode the change does not touch.
- Bits: CTests at both geometries (`kernel/tests/test_flash_next_sparse_attention.cu`, the `staged` arm) hold the
  Staged walk to the PerTile walk byte for byte from the pages, by position and by list index, one split a row (300
  rows) and several with the output gate in the combine (50 rows), with lists cut to 0, 1, 31, 32, 33 and 100 tokens;
  the prefill arm holds it to fp64 attention. The PerTile kernel, the combine and the hq row kernel compile to the
  same SASS as before the change. End to end on Qwen4-35B-A3B, BF16 and hq-e8-2b KV, prompts of 4,150 and 8,192
  tokens and four lanes of 2,600 to 5,000 in chunks of 2,048 (a scratch test, not committed): each chunk's prefill
  logits, 32 greedy tokens at 1 and 4 lanes, the MTP head's and DFlash2's rounds, drafts and logits hash the same
  before and after; so do the layers bench's digests (`ignis_kernel_flash_next_layers_bench`, its sparse prefill call
  among them) on Qwen4-35B-A3B and Flash-Next. ADR 0056's tests on Qwen4-35B-A3B print the same lines before and after,
  the one that fails before (the MTP head's draft length, hq-e8-2b at two lanes, a verify row's drift) failing the same
  way after.

## Finding

Observed: the PerTile walk spent 88-91% of its time gathering (gather only 3.01-4.26 ms of 3.43-4.70), against
0.82 ms for all of its arithmetic. The same gathers from a 64-token window, so that the bytes come from a few hot
lines, took 95-96% of the time at 8,192 tokens and 73-76% at 65,536; the same gathers issued 8 at a time by each thread,
with the bytes, the occupancy (2 blocks an SM) and the arithmetic unchanged, took 0.48-0.57x. The Staged walk takes
0.40-0.54x, 1.81-1.87 ms whatever the context and the source, the time of its own gathers alone, at 4.6-4.7 TB/s
against the 5.2-5.5 TB/s at which the card reads rows already in L2, with L2 throughput at 94-96% of its peak.

Inferred: the prompt's sparse attention was bound by the wait for each gather, a thread's loads of a tile going one
after the other, not by the bytes gathered and not by the occupancy, which did not change from one arm to another. The
Staged walk moves the wait off the critical path, and what is left is the L2's rate for the bytes gathered: from here
only fewer bytes make it faster. Decoding the hq-e8-2b codes in the attention instead of gathering decoded rows
decodes each listed row once a query row: 9.2-9.5 ms a chunk, five times the whole Staged walk, against the 25-154 us
of decoding each visible row once a chunk; it is not a route.

Observed served: the first token comes 6.3-8.7% sooner at 8,192 and 65,536 tokens, with one request and with four
at once, 71 ms of GPU work less in an 8,192-token read, with the same bits.

## Implications

- Prompt reading on Qwen4-35B-A3B, both KV formats, takes the Staged walk with the same bits.
- Flash-Next's prefill calls of more than 8 rows take it too, bit for bit (its CTest and its layers bench digests). The
  27B does not run this attention.
- The next lever on this stage is the bytes a row gathers: a narrower K/V format, or one gather shared by the rows
  that list the same tokens. Both change what is gathered; the first moves bits.

## Limits and unknowns

- One call at a time in a microbenchmark, the call's rows listing the checkpoint's selection shape over random K/V; a
  served chunk runs the call among other kernels: the served first token is the measure of what it gains.
- The knocked-out copies run fewer instructions than the kernel they copy: they bound a part's cost, they do not
  divide the total.
- Nsight Compute counts 13.0 GB through L2 for the Staged walk's 8.6 GB of gathered rows (8.6 GB for the PerTile
  walk); what the other 4.4 GB are was not looked into.
- Served on hq-e8-2b KV (the default) only; the BF16 route's gain is the microbenchmark's pages column.
- Calls of 9 to 32 rows are a few tens of microseconds with spreads as wide as the gain; the Staged walk's median was
  never slower.

## Follow-ups

- https://github.com/gpillon/ignis/issues/837 (the other stages of prompt reading).
