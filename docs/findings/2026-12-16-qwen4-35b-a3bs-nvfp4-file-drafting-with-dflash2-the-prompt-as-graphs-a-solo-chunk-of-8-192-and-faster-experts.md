# Qwen4-35B-A3B's NVFP4 file drafting with DFlash2 on the RTX 5090: the prompt's chunks as graphs bring the first token 21% sooner, a solo chunk of 8,192 up to 4% more for 17% of the KV pool, and faster experts write 2.5 to 4% faster

- Kind: experiment
- Status: current
- Observed: 2026-12-16
- Last verified: 2026-12-16
- Scope: Qwen4-35B-A3B's NVFP4 `.ignis` file on the RTX 5090 whole, Windows, one request at a time: the prompt read of a
  DFlash2 load (`kernel/src/flash_next/program.cu`, `crates/runtime/src/flash_next_leaf.rs`), `--model-prefill-chunk-solo`,
  and the routed experts' decode kernel (`kernel/src/moe_nvfp4_decode.cu`)
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/974,
  [the prompt chunk as one graph](2026-12-07-qwen4-35b-a3bs-prompt-chunk-as-one-captured-graph.md),
  [the NVFP4 decode experts per layer](2026-12-08-qwen4-35b-a3bs-nvfp4-decode-experts-a16-against-trellis-per-layer.md),
  [the prompt chunk of 2,048 against 4,096 and 8,192](2026-12-08-qwen4-35b-a3bs-prompt-chunk-of-2-048-against-4-096-and-8-192-on-the-nvfp4-file.md)
- Superseded by: none
- Summary: RTX 5090, NVFP4 file, DFlash2: prompt chunks as graphs below the drafter's floor bring a 65K prompt's first token from 2.79 to 2.21 s; a solo chunk of 8,192 takes 17% of the KV pool for up to 4% more; faster experts write 2.5-4% faster

## Question

A DFlash2 load of the NVFP4 file read a 65,536-token prompt 12 to 18% later than the same file with its MTP head, and
the routed experts were the largest single kernel of its rounds. What does each of three steps bring: running the
prompt's chunks as graphs where the drafter keeps nothing, a solo chunk of 8,192 tokens, and a faster experts' kernel?

## Evidence

Release servers of `874f8c99a` (before), `21c6498f6` (the graphs) and `bd303c932` (the graphs and the experts), the
`rtx5090` profile, 262,144 tokens of context, hq-e8-2b KV, DFlash2 or the MTP head at 7 drafts, one streamed request at a
time at temperature 0. Every prompt is read cold. Driver 610.88. The results are in `.scratch/974/`.

**The first token with DFlash2**, seconds, the median (the starts' range):

| prompt tokens | before (3 starts) | the graphs (5 starts) | |
|--:|--:|--:|--:|
| 8,364 | 0.408 (0.41-0.54) | 0.352 (0.33-0.39) | -14% |
| 33,334 | 1.479 (1.40-1.64) | 1.128 (1.11-1.21) | -24% |
| 66,628 | 2.788 (2.74-2.79) | 2.212 (2.19-2.27) | -21% |
| 133,216 | 5.637 (5.55-5.85) | 4.528 (4.47-4.54) | -20% |
| 254,053 | 11.322 (11.03-11.74) | 8.975 (8.88-9.16) | -21% |

Of the 254,053-token prompt's 126 chunks 119 to 123 ran as graphs (`ignis_prefill_chunks_total`, 119 in four of the five
starts), of the 66,628-token one's 34, 29 to 31. Three of a prompt's chunks keep rows for the drafter or are its short
last one; the others that ran eagerly did not find their graph ready, as on the MTP head's loads (5 or 6 of 126 eager).
The MTP head's load on the same build read 66,628 tokens in 2.21 to 2.32 s and 254,053 in 9.0 to 9.4 s. The state after
every span, the drafter's window and the drafts taken afterwards are those of the eager read, bit for bit
(`a_load_with_dflash2_graphs_the_chunks_below_its_drafter_floor`, `qwen4_dflash2_moves_gpu.rs`).

**`--model-prefill-chunk-solo 8192` with DFlash2**, two starts each, in the order 8,192, 2,048, 8,192, 2,048:

| | 2,048 (the default) | 8,192 | |
|---|--:|--:|--:|
| 8,364 tokens | 0.346 / 0.372 s | 0.361 / 0.320 s | -5%, inside the starts' spread |
| 33,334 tokens | 1.135 / 1.113 s | 1.127 / 1.151 s | +1% |
| 66,628 tokens | 2.27 / 2.20 s | 2.21 / 2.16 s | -2% |
| 133,216 tokens | 4.54 / 4.47 s | 4.36 / 4.31 s | -4% |
| 254,053 tokens | 9.04 / 8.88 s | 8.69 / 8.96 s | -2% |
| KV pool, tokens | 1,528,896 / 1,537,344 | 1,263,168 / 1,267,072 | -17% |

**The experts' kernel**, `bench_moe_nvfp4_decode.cu` on layer 20's 256 NVFP4 records and the trellis model's routing
traces, 96 calls a cell, each between two CUDA events; the median of three runs' medians, microseconds a layer. Cold is
after a 256 MB read that evicts the L2, warm right after the same call:

| rows | MB read | cold, before | cold, after | warm, before | warm, after |
|---|--:|--:|--:|--:|--:|
| 1 | 14.2 | 20.4 | 16.4 | 18.2 | 12.9 |
| 2 consecutive | 19.7 | 22.6 | 20.4 | 20.3 | 14.3 |
| 3 consecutive | 24.2 | 26.5 | 22.6 | 20.9 | 14.5 |
| 4 consecutive | 27.8 | 28.6 | 24.9 | 22.5 | 15.2 |
| 8 consecutive | 39.3 | 38.9 | 32.5 | 28.4 | 18.4 |
| 4 spread | 51.8 | 43.7 | 38.8 | 30.7 | 20.5 |
| 8 spread | 94.1 | 71.7 | 65.4 | 48.4 | 36.8 |

The events' clock moves in steps of about 2 µs, which the medians show; the calls' means agree with them cold (39.4 to
32.8 at 8 consecutive rows). The accumulators of 1,536 calls, widths 1 to 8, consecutive and spread, are the same bits
before and after.

Where the time went, from `%globaltimer` stamps in a copy of the kernel, 8 consecutive rows, cold, 36.6 µs in all: 4.0 µs
passed before the first unit (each of the call's 64 selections read every id before it from global memory), 9.9 µs more
until x was in shared memory, behind 12 MB of weights every CTA had already asked for, and 2.0 to 2.6 µs a unit went in
products whose code look-ups fell on the same banks of shared memory.

**Writing**, tokens a second, the graphs' build before and after the experts' kernel, two starts each in the order before,
after, before, after, four answers a start (the median, the range):

| | DFlash2, before | after | | MTP head, before | after | |
|---|--:|--:|--:|--:|--:|--:|
| conversation | 476 (451-476) | 492 (490-495) | +3.4% | 473 (452-484) | 498 (497-501) | +5.3% |
| structured text | 980 (956-984) | 1,009 (1,006-1,011) | +3.0% | 858 (829-878) | 898 (895-900) | +4.7% |
| prose | 378 (366-380) | 394 (392-395) | +4.2% | 377 (365-387) | 399 (398-401) | +5.8% |

Every answer is the same text on both builds. The first start before was slower than the second, most with the MTP head;
against the second alone the gains are 2.8 to 4.2% with DFlash2 and 2.5 to 3.6% with the head, the figures this finding
keeps.

## Finding

Observed:

- The graphs bring a DFlash2 load's first token 20 to 24% sooner from 32K tokens on, to the MTP head's.
- A solo chunk of 8,192 brings it 2 to 4% sooner still from 66,628 tokens on, inside what the starts move at 254,053, and
  no sooner at 33,334; it takes 17% of the KV pool for the whole load.
- The experts' kernel takes 2 to 6 µs less a layer cold, with the same bits, and one request writes at least 2.5% faster
  with either drafter.

Inferred: what is left in the kernel at 8 rows is mostly bytes. 39.3 MB in 32.5 µs is 1.21 TB/s of the card's 1.79, and
the events and the launch are in the 32.5.

## Implications

- The default solo width stays 2,048 on the whole card (the owner's decision is #974's); who reads long prompts alone and
  needs no more than 1.26 million tokens of KV can name 8,192.
- Three designs lost, on the same bench: asking the L2 for the units a round ahead (34.1 µs against 31.6 at 8 rows, in the
  same run), 3 or 4 CTAs an SM instead of 2 (the same, and 0.5 to 1 µs slower at one row), and all of a down unit's weights
  asked for before its wait for h (34.0 against 32.7), which takes the memory's time from the gate/up units it waits for.
- In a round of structured text the FP8 matrices' kernel (`fp8_gemv_paired_sized_kernel`, 2.1 ms of 7.9 in the trace of
  `874f8c99a`) is now the largest, ahead of the experts.

## Limits and unknowns

- One card, Windows, one request at a time; several requests at once, media prompts and the trellis file were not timed.
- The bench is one layer, 20, and its routing is the trellis model's.
- Two starts a width for 8,192, and in those runs some answers were slowed by other work on the desktop (structured text
  at 723 once, 980 the next time): the writing table is from later, quieter runs.

## Follow-ups

- None open beyond https://github.com/gpillon/ignis/issues/974.
