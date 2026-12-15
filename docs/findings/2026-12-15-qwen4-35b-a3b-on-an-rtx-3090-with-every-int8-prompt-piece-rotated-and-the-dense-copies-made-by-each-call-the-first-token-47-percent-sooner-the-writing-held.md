# Qwen4-35B-A3B on an RTX 3090 with every INT8 prompt piece rotated and the dense copies made by each call: the first token 47% sooner than with none of them, 35% sooner than the default, the writing held and every expert in its place

- Kind: experiment
- Status: current
- Observed: 2026-12-15
- Last verified: 2026-12-15
- Scope: Qwen4-35B-A3B's trellis file (`qwen4_35b_a3b.ignis`, hub `db0157b1`, hq-e8-2b) served on one rented RTX 3090 under
  `--profile auto`, `ci/971`'s builds at `6d184bf9f` and `5ccde9751`: first tokens of 16,395 to 65,547 tokens, turns of
  about 90 and 330 new tokens after a cached prefix, six writings, two traces; a replay of the turns on the RTX 5090
- Topic: prefill
- Related: https://github.com/gpillon/ignis/issues/971,
  [the route as built, its KLD](2026-12-15-qwen4-35b-a3bs-dense-int8-prompt-products-rotated-on-copies-each-call-converts-every-piece-on-int8-inside-the-rule-no-copy-held.md),
  [the first rented RTX 3090](2026-12-15-qwen4-35b-a3bs-prompt-read-on-an-rtx-3090-the-portable-products-tiles-and-each-int8-piece.md),
  [the mixes' rotation](2026-12-15-qwen4-35b-a3bs-int8-prompt-pieces-lose-their-quality-in-codes-of-the-values-themselves-a-128-wide-hadamard-first-holds-it.md)
- Superseded by: none
- Summary: RTX 3090, Qwen4-35B-A3B trellis: the rotated INT8 mixes read 16K tokens 18% sooner than BF16 mixes; the dense set on INT8 with per-call copies 35% sooner again (2.60 s against 4.00), writing +1%, every expert in its place.

## Question

The dense matrices and the shared expert on INT8 were inside the quality rule beside the INT8 mixes once rotated, and
held no copy once each call converted its own; neither had run on an RTX 30 card, nor the rotated mixes. What do they
give the first token there, what does a short turn pay for the conversions, and does the writing keep its rate with the
1.39 GB of copies gone?

## Evidence

**A rented RTX 3090** (2026-12-15: 82 SMs, 6 MiB of L2, compute capability 8.6, driver 595.99.02, power limit 320 W,
PCIe 4.0 x16). One request at a time, temperature 0, each arm one server start, a lone read's span pinned at 2,048
tokens (`--model-prefill-chunk-solo 2048`); prompts cut from the bench's text bank, read cold. Kit and results:
`.scratch/971/rental-3090-b/` (`kit/settle.py`, `turns.py`, `results/REPORT.md`, `results/out/SUMMARY.md`).

| arm | build | the prompt's products (dense, shared expert, mixes) |
|---|---|---|
| mixes at BF16 | `6d184bf9f`, `--model-prefill-hc-activations bf16` | BF16, BF16, BF16 |
| default | `6d184bf9f` | BF16, BF16, INT8 rotated |
| dense INT8 | `6d184bf9f`, `--model-prefill-dense-activations fp8` | INT8 rotated on copies the call converts, the same, INT8 rotated |
| dense INT8, copies held | `5ccde9751`, the same field | INT8 on copies a load holds, the same, INT8 rotated |

**The first token**, seconds. The four 16K reads are two texts of 16,395 tokens and one of them lengthened to 16,704 and
16,440, each read whole.

| arm | four reads of 16,395 to 16,704 tokens | their mean | 65,547 tokens |
|---|--:|--:|--:|
| mixes at BF16 | 4.755, 4.975, 4.944, 4.933 | 4.902 | 20.330 |
| default (a second start) | 3.838, 4.139, 4.031, 4.011 (3.802, 4.049, 4.061) | 4.005 | 16.700 (16.835) |
| dense INT8 (a second start) | 2.404, 2.581, 2.678, 2.735 (2.464, 2.590, 2.650) | 2.599 | 11.293 (11.386) |
| dense INT8, copies held | 2.507, 2.664, 2.777, 2.670 | 2.655 | 12.215 |

**Turns after a cached prefix** (`turns.py`): the conversation goes on after the first 16,395-token read, eight turns of
82 to 92 and 316 to 390 new tokens, 16 tokens written; seconds to the first token, the four of each size in order.

| arm | about 90 new tokens | median | about 330 new tokens | median |
|---|---|--:|---|--:|
| default | 0.127, 0.130, 0.133, 0.134 | 0.132 | 0.172, 0.173, 0.175, 0.199 | 0.174 |
| default, a second start | 0.117, 0.111, 0.127, 0.127 | 0.122 | 0.159, 0.171, 0.177, 0.195 | 0.174 |
| dense INT8 | 0.108, 0.097, 0.111, 0.266 | 0.110 | 0.154, 0.200, 0.169, 0.141 | 0.162 |
| dense INT8, a second start | 0.102, 0.092, 0.124, 0.092 | 0.097 | 0.140, 0.139, 0.153, 0.196 | 0.147 |
| dense INT8, copies held | 0.119, 0.113, 0.118, 0.114 | 0.116 | 0.143, 0.144, 0.161, 0.165 | 0.152 |

**Writing**, 512 tokens, tokens a second (conversation, code, JSON; then a second text of each); the default and the
dense INT8 arm are each the mean of two starts, which wrote the same text.

| arm | conversation | code | JSON | conversation | code | JSON | mean |
|---|--:|--:|--:|--:|--:|--:|--:|
| mixes at BF16 | 140.0 | 186.0 | 204.2 | 128.7 | 201.9 | 198.0 | 176.5 |
| default | 126.1 | 199.4 | 208.0 | 123.2 | 198.2 | 198.3 | 175.5 |
| dense INT8 | 135.2 | 193.2 | 196.3 | 139.6 | 202.4 | 197.9 | 177.4 |
| dense INT8, copies held | 124.4 | 185.9 | 194.5 | 120.9 | 185.2 | 187.1 | 166.3 |

**The plans** (each load's events). Every arm of `6d184bf9f` holds the experts whole on the card in their fixed places
(11.30 GiB, no pool); with the copies held, 5.89 GiB in fixed places, 5.40 GiB through the pool, 1.25 GiB off the card.
The dense prefill's line: 0.34 GB (none with the mixes at BF16), 1.72 GB with the copies held. The KV pool: 1,158,464
tokens by default, 1,142,080 with dense INT8, 1,049,088 with the copies held.

**Two traces** of one 16,395-token read (Nsight Systems, the kernels' own time):

| | default | dense INT8 |
|---|--:|--:|
| every kernel | 4,066 ms | 2,576 ms |
| `fp8_mma_kernel` on 128 by 128 tiles (the portable FP8 by BF16 product) | 1,929 ms | 59 ms |
| `dense_rowscale_split_kernel` (the integer product) | none | 252 ms, 880 launches |
| `dense_rowscale_convert_kernel` (the calls' copies) | none | 78 ms, 2,070 launches |
| the W8A8 experts' two | 643 ms | 656 ms |
| the mixes' two | 173 ms | 176 ms |

**The same text.** Two starts of an arm wrote the same text on every read. Each arm wrote its own; on the 65,547-token
read dense INT8 wrote the text of the mixes at BF16. In the turns, dense INT8 wrote one same 16 tokens in its last five
of eight, in both starts, where the other arms' eight differ; the rental kept hashes, not texts. Replayed on the RTX
5090 with the texts kept (`.scratch/971/exp/turns`, the turns being bank text cut mid-word with no question): dense
INT8 answered each turn by quoting its last words ("Your message is cut off again - it ends at `Result<Vec<Agr`"), and
the load with no INT8 piece wrote one same 16 tokens in four of its eight ("It looks like you're sharing a code
fragment from the **ignis** project").

## Finding

Observed: the rotated INT8 mixes, the default below compute capability 12.0, bring the first token 18% sooner than
BF16 mixes at 16K tokens (4.90 to 4.00 s) and at 65,547 (20.3 to 16.8 s), with the writing's mean within 1%.

Observed: the dense matrices and the shared expert on INT8, rotated, each call converting its copy, bring it 35% sooner
again at 16K (4.00 to 2.60 s) and 32% at 65,547 (16.8 to 11.3 s): 47% and 44% sooner than with no INT8 piece.

Observed: the writing does not pay. Dense INT8 writes 177.4 tokens a second on average against the default's 175.5,
from 6% slower to 13% faster by text (each arm writes its own text); with the copies held from load the same route wrote
166.3, 5% slower, part of its experts served through the pool.

Observed: the conversions are 78 ms of a 16,395-token read, 3% of its kernels' time, 9 ms a chunk. The read with them is
no slower than on held copies: 2% sooner at 16K, 7% at 65,547.

Observed: a turn of about 90 or 330 new tokens after a cached prefix is not later with dense INT8 (medians 0.097 to
0.110 s against 0.122 to 0.132, and 0.147 to 0.162 against 0.174).

Inferred: the same 16 tokens in five turns are the model's stock answer to a pasted fragment, not a fault of the
route: the load with no INT8 piece repeats one such answer on the RTX 5090, and dense INT8 there quotes each turn's own
last words. The RTX 3090's texts themselves were not read.

## Implications

- On an RTX 3090 the dense set on INT8 now costs no fixed VRAM and no writing, for a prompt KLD of 1.038x beside the
  default's 1.018x (the RTX 5090's measure with these routes named): what held it out of the default there, the
  writing's 5%, is gone.
- The conversions are not worth a route of their own for short chunks: a turn of 90 tokens is no later with them.

## Limits and unknowns

- One box, one or two starts an arm; its SM clock ran at 1,560 to 1,620 MHz under load where the first rental's ran at
  1,815 to 1,890, so seconds do not compare across the two (the BF16-mixes arm's route read 16K in 4.26 s there, 4.76 s
  here). Ratios within this run do.
- Writings differ by text between arms: the mean of six is a coarse measure, and a 1% difference is not told apart.
- The KLD is the RTX 5090's, not this card's.
- An RTX 40 card, and the 16 GB and 12 GB classes, are not measured.
- The turns' texts on the RTX 3090 were hashed, not kept.

## Follow-ups

- [#971](https://github.com/gpillon/ignis/issues/971): decided by the owner on 2026-12-15 on these figures: the dense
  matrices and the shared expert on INT8 are the trellis file's default on a card of compute capability 8.0 to 11
  (`model.prefill_dense_activations auto`; `bf16` named holds them off). Open: an RTX 40 card and the 16 GB and 12 GB
  classes measured with them.
