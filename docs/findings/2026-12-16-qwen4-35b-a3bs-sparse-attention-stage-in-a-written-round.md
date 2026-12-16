# Qwen4-35B-A3B's sparse attention stage in a written round on the RTX 5090: chained launches, one read of the scores and the lean row decoder take 12 to 26% off it with the same bits, and decoding the KV's rows inside the attention pays at one row only

- Kind: experiment
- Status: current
- Observed: 2026-12-16
- Last verified: 2026-12-16
- Scope: kernel / the decode half of a QSA layer (`kernel/src/flash_next/qsa_decode.cu`), its indexer (`indexer.cu`),
  its sparse attention on hq-e8-2b (`qsa_sparse.cu`) and the MTP chain's step (`mtp.cu`)
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/978, https://github.com/gpillon/ignis/issues/975,
  https://github.com/gpillon/ignis/issues/875,
  [the dense GEMVs as programmatic dependents](2026-12-07-qwen4-35b-a3bs-dense-fp8-gemvs-as-programmatic-dependents.md),
  [the attention's split](2026-12-06-qwen4-35b-a3bs-sparse-attention-split-at-one-to-eight-rows.md),
  [the hyper-connection read in one launch](2026-12-07-hyper-connection-read-in-one-launch-on-the-rtx-5090.md)
- Superseded by: none
- Summary: RTX 5090: Qwen4's sparse attention stage takes 12-26% less at 1-8 rows (8 rows, cold: 126 to 103 us at 4K, 147 to 115 at 64K), the MTP chain's step 25-31%, Flash-Next's 10-21%, same bits; rows decoded in the attention pay at one row only

## Question

A written round of Qwen4-35B-A3B runs its sparse attention and indexer 17.6 times (10 verify layers, the MTP head's
layer at each chain step), 13 launches each, about 0.85 ms busy of an eight-row round. Which launches hold the stage,
and what shortens it with the same bits at 1 to 8 rows?

## Evidence

RTX 5090, under the GPU lock, other agents compiling on the host.

**A served round before** (node trace of 178 eight-row rounds, MTP, short context; medians, us from the stage's start).
Eight rows, 87.3 us: q|k|v 0-18.3; the indexer's projection 14.4-18.8, behind q|k|v's CTAs; the raw keys' copy and
the block and tail appends to 25.4; queries to 27.2; score 27.3-39.3; select to 40.5; hq rows 40.6-58.7; attention
58.9-71.9; combine to 76.7; o_proj to 87.3. The chain's one-row step, 54.2 us, ran the same launches one after
another on one stream: 12.1 us of indexer before q|k|v started.

**The bench**: `ignis_kernel_flash_next_layers_bench <model> 24 stage` (`kernel/tests/bench_flash_next_layers.cu`): the
whole stage as a graph of 12 calls, warm, and with a 256 MiB read before each call whose own time is taken off (cold),
on block keys drawn at random and pages the codec wrote. Base (`8c0a577f2`, the same bench) and this build alternated
three times; medians, warm / cold us.

Qwen4-35B-A3B:

| context, lanes x columns | base | apart | **the program's** | change | rows decoded inside (Qwen4 only) | five-pass select |
|---|--:|--:|--:|--:|--:|--:|
| 4096, the MTP chain's step | 59.4 / 72.0 | - | **44.4 / 53.5** | -25% / -26% | | |
| 4096, 1 x 1 | 53.7 / 65.7 | 49.7 / 63.0 | **44.4 / 53.5** | -17% / -19% | 44.4 / 53.9 | 44.6 / 53.2 |
| 4096, 2 x 1 | - | 53.4 / 71.7 | **48.6 / 66.1** | - | 51.9 / 64.9 | 48.7 / 65.9 |
| 4096, 3 x 1 | 68.0 / 86.6 | 61.9 / 81.4 | **57.7 / 75.3** | -15% / -13% | 60.7 / 75.0 | 57.7 / 75.5 |
| 4096, 1 x 2 | - | 58.3 / 75.4 | **48.2 / 61.3** | - | 51.3 / 60.3 | 48.2 / 61.2 |
| 4096, 1 x 3 | 72.6 / 91.0 | 66.5 / 84.9 | **57.2 / 70.9** | -21% / -22% | 60.1 / 70.0 | 57.3 / 70.8 |
| 4096, 1 x 4 | 77.6 / 96.7 | 70.8 / 89.4 | **66.2 / 76.4** | -15% / -21% | 69.8 / 76.7 | 66.3 / 76.3 |
| 4096, 1 x 8 | 106.2 / 126.1 | 95.8 / 115.4 | **94.0 / 102.9** | -12% / -18% | 101.2 / 107.9 | 93.9 / 102.6 |
| 65536, the MTP chain's step | 74.3 / 86.1 | - | **51.1 / 60.4** | -31% / -30% | | |
| 65536, 1 x 1 | 68.5 / 80.8 | 65.1 / 77.1 | **51.1 / 60.4** | -25% / -25% | 51.1 / 60.6 | 59.0 / 67.2 |
| 65536, 2 x 1 | - | 69.6 / 87.8 | **56.6 / 74.2** | - | 60.0 / 73.8 | 66.3 / 82.3 |
| 65536, 3 x 1 | 85.3 / 106.6 | 79.1 / 99.9 | **65.7 / 86.1** | -23% / -19% | 69.2 / 86.5 | 75.3 / 94.4 |
| 65536, 1 x 2 | - | 76.8 / 93.1 | **59.0 / 73.4** | - | 62.2 / 73.0 | 68.1 / 80.3 |
| 65536, 1 x 3 | 91.8 / 110.0 | 85.2 / 103.6 | **68.0 / 83.3** | -26% / -24% | 71.5 / 83.7 | 77.5 / 91.1 |
| 65536, 1 x 4 | 97.2 / 116.3 | 89.3 / 107.4 | **72.7 / 88.0** | -25% / -24% | 79.2 / 92.4 | 82.1 / 95.6 |
| 65536, 1 x 8 | 127.1 / 147.4 | 115.2 / 134.1 | **101.3 / 115.1** | -20% / -22% | 111.0 / 125.6 | 110.5 / 122.4 |

Flash-Next:

| context, lanes x columns | base | apart | **the program's** | change | rows decoded inside (Qwen4 only) | five-pass select |
|---|--:|--:|--:|--:|--:|--:|
| 4096, the MTP chain's step | 75.6 / 86.8 | - | **58.2 / 72.3** | -23% / -17% | | |
| 4096, 1 x 1 | 66.1 / 81.1 | 62.9 / 77.9 | **58.2 / 72.3** | -12% / -11% |  | 58.3 / 72.0 |
| 4096, 2 x 1 | - | 68.5 / 87.2 | **64.9 / 81.4** | - |  | 64.8 / 81.2 |
| 4096, 3 x 1 | 83.6 / 103.5 | 77.8 / 98.4 | **75.3 / 92.1** | -10% / -11% |  | 75.4 / 92.1 |
| 4096, 1 x 2 | - | 73.4 / 90.7 | **67.5 / 77.1** | - |  | 67.2 / 76.7 |
| 4096, 1 x 3 | 88.3 / 106.8 | 82.5 / 101.2 | **77.9 / 88.2** | -12% / -17% |  | 77.8 / 87.8 |
| 4096, 1 x 4 | 92.9 / 113.4 | 87.6 / 107.7 | **83.2 / 93.6** | -10% / -17% |  | 83.1 / 93.7 |
| 4096, 1 x 8 | 123.9 / 146.5 | 114.8 / 137.4 | **110.9 / 124.8** | -11% / -15% |  | 110.8 / 124.8 |
| 65536, the MTP chain's step | 90.6 / 102.6 | - | **65.2 / 80.6** | -28% / -21% | | |
| 65536, 1 x 1 | 81.1 / 96.0 | 78.0 / 92.6 | **65.2 / 80.6** | -20% / -16% |  | 73.9 / 87.1 |
| 65536, 2 x 1 | - | 85.0 / 103.2 | **71.5 / 89.5** | - |  | 81.0 / 97.6 |
| 65536, 3 x 1 | 100.7 / 123.4 | 95.2 / 117.2 | **82.6 / 103.3** | -18% / -16% |  | 91.8 / 111.3 |
| 65536, 1 x 2 | - | 91.8 / 108.6 | **73.8 / 88.2** | - |  | 83.1 / 95.9 |
| 65536, 1 x 3 | 107.1 / 126.5 | 101.8 / 121.1 | **84.7 / 99.8** | -21% / -21% |  | 94.0 / 109.0 |
| 65536, 1 x 4 | 112.0 / 133.1 | 106.0 / 126.1 | **90.0 / 105.5** | -20% / -21% |  | 99.0 / 113.4 |
| 65536, 1 x 8 | 143.0 / 167.4 | 133.1 / 156.5 | **116.8 / 136.7** | -18% / -18% |  | 125.5 / 144.2 |

"Apart" is the half with the base's launches in the base's order on the kernels this change shares with it (the lean row decoder,
the combine); the last two columns are the program's route with one choice changed. A round's columns are one lane's
verify rows.

**A node trace of the bench** (eight rows, this build before the one-read select): at 65,536 tokens the five-pass select
ended 20.5 us after its scores; the hq rows took 29 us at eight rows against 6.2 at one, so their decode is bound by
its arithmetic there and not by its launch. Decoded inside the attention, the rows and the attention together took
51 us at eight rows against 49 in two launches, and 8.7 against 11 at one.

**Bits**: `ignis_kernel_flash_next_qsa_half_test` and `_qwen4_test`: the half's routes, chained and apart, the rows decoded
inside the attention at up to 8 rows, against the launches of before with their 4-byte score kernels, at fourteen
shapes of 1 to 8 rows, eager and from graphs, three rounds: outputs, selections, recorded keys and stores word for
word. The test prints a digest of the reference's outputs: the base build and this one print the same fourteen on each
model, which holds the kernels both sides share. The indexer, sparse attention (both KV formats), verify, MTP and QSA
tests pass at both geometries. On the real NVFP4 file,
`flash_next_speculative_gpu`'s `the_mtp_heads_default_window_keeps_the_text_and_the_state_as_lanes_finish_apart` passes
(two and three lanes, BF16 and hq-e8-2b): the chain's step on the decode half keeps the text and the state.

## Finding

Kept, each with the same bits:

- **The stage's launches chained.** The key appends, a verify call's raw keys and the queries are one launch
  (`indexer::round_keys`) where they were three and a copy; every stage after a kernel of its own stream is its
  programmatic dependent, the attention staging its queries and the combine its gate before they wait.
- **The verify round's score** looks a key's page up once and has its 16-byte loads in flight together, where each
  4-byte load waited behind a lookup of its own.
- **The select's one read** (#950's, until now a prompt's) in rounds: about 10 us of the stage at 65,536 tokens at
  every width, nothing at 4,096.
- **The hq rows by ignis's lean decoder** (`hq_decode_lean.cuh`, #571), and the combine's splits read together: with
  the stage's other launches as they were, 4 to 10% of it (the "apart" column).
- **The MTP chain's step on the decode half**, its indexer beside q|k|v: it ran `indexer::run` then `qsa::run`.
- **One row's listed keys decoded inside the attention**, where its 130 CTAs fit the card at once.

Dropped:

- **Decoding inside the attention from two rows on**: 3 to 10% slower warm at two to eight rows, cold
  within 1.5% up to three rows and 5 to 9% slower at eight. Inferred: its CTAs of
  256 threads hold the decode's and the matrix products' registers together, and from two or three rows no longer fit
  one wave.
- **The indexer's branch at the device's greatest stream priority** (two passes, before the one-read select): within
  4% either way in all cells but one pass of two, and 5% slower warm at eight rows and 65,536 tokens.

## Implications

- Flash-Next takes the same route (its rows never decode inside the attention) and is faster in every cell.
- The 27B reaches none of these kernels.
- At eight rows the hq rows' decode is the stage's longest step. A verify round's rows of one lane list many of the same
  keys, each decoded once a row: decoding a shared key once is the lever left, not tried.

## Served

**Served with the other** of the two changes to the round's launches (#978 and #981 together, not apart), one request at a
time, the two builds alternated A B B A, medians: 8 runs of each fixture a build (the
structured text at temperature 0, conversation and prose at 0.6) and recorded agent requests (temperature 0, and
temperature 1 at top-p 0.95 and top-k 20):

| text | before both, tok/s | after | a round, ms | after |
|---|--:|--:|--:|--:|
| structured | 979 | 1,025 | 7.78 | 7.43 |
| conversation | 537 | 563 | 5.30 | 5.05 |
| prose | 409 | 433 | 4.85 | 4.58 |
| agent requests, temperature 0 | 747 | 832 | 5.04 | 4.52 |
| agent requests, temperature 1 | 690 | 763 | 5.23 | 4.73 |

The fixtures' texts are the same by hash, and the first token of prompts of 8,192 to 250,000 tokens comes as before.

## Limits and unknowns

- The chain's step was timed with the indexer and the append on a side branch. A lane alone drafts in conditional nodes,
  and a branch forked and joined inside a conditional node's body made the driver (610.88) fault at the end of the next
  graph's capture, so a server of more than one lane did not start. That step runs every stage on the chain's own stream
  since, and its time without the branch was not measured apart. `qwen4_sampled_draft_gpu`, whose load captures the
  graphs of two lanes, dies with the branch and passes without.
- The bench's block keys are random, so its rows list other keys than a text's; the overlap of a served round's lists
  was not measured.
- Two-lane and two-column shapes have no base figure: the base build's bench did not hold them.
- The trace inflates each launch; its figures say what waits on what, the bench says how long.
- The raw logs, builds and the bench with the priority arm (commit `cdd566926`) are in the worktree's `.scratch/978/`.
