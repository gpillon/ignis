# Qwen4-35B-A3B's prompt read on an RTX 3090: the portable product's smaller tiles bring the first token 3.3% sooner with the same text, the mixes on INT8 alone 21% but past the quality rule, the dense matrices on INT8 inside it at 5% of the writing

- Kind: experiment
- Status: current
- Observed: 2026-12-15
- Last verified: 2026-12-15
- Scope: Qwen4-35B-A3B's trellis file (`qwen4_35b_a3b.ignis`, hub `db0157b1`, MTP head, hq-e8-2b) served on one rented RTX 3090
  under `rtx-24gb`, main (`c2fa8d082`) against #971's kernel change (`a7bba2634`); the KLD of each INT8 piece and a probe
  with SMs held, both on the RTX 5090
- Topic: prefill
- Related: https://github.com/gpillon/ignis/issues/971,
  [ADR 0082](../adr/0082-the-gate-is-kld-against-bf16-dflash2-on-against-off-and-the-loop-rate.md),
  [the read after spec #954](2026-12-12-qwen4-35b-a3b-prompt-read-before-and-after-954.md)
- Superseded by: none
- Summary: RTX 3090, Qwen4-35B-A3B trellis, 16,395-token first token: the portable product's smaller tiles 4.42 to 4.27 s, same text; mixes on INT8 alone 3.47 s but prompt KLD 1.090x; dense and shared expert on INT8 3.18 s at 1.049x, writing -5%.

## Question

#971 asks what brings an RTX 30 card's prompt read past 0.12.0-beta.1's: the hyper-connection mixes' down product on
tiles that give every SM work, with the same bits, and the INT8 pieces a load can already turn on, each alone. What does
each give on an RTX 3090, and at what price in quality, VRAM and writing?

## Evidence

**The change** (`a7bba2634`). Below compute capability 12.0 the portable FP8-by-BF16 product (`fp8_mma_kernel`) ran every
call on 128 tokens by 128 outputs a CTA. Its tile is now a template argument, and the launch plan
(`fp8_linear_portable_tile`) gives a single product the largest of 128 x 128, 64 x 64 and 32 x 64 whose grid has a CTA
for every SM, else the smallest. Each output's chain of operations is the same on every tile, so the bytes are
(`test_fp8_linear.cu` compares them on the RTX 5090). The mixes' wave of rows is counted on 128 x 128 as before.

**A rented RTX 3090** (2026-12-15: 82 SMs, 6 MiB of L2, compute capability 8.6, driver 595.71.05, power limit 315 W,
PCIe 4.0 x16). `--profile auto` took `rtx-24gb`; one request at a time, temperature 0; each arm one server
start; prompts cut from the bench's text bank, read cold. main is `c2fa8d082`'s CI build, tile `a7bba2634`'s. The INT8
arms pin a lone read's span at 2,048 tokens, the defaults' (`--model-prefill-chunk-solo 2048`). Kit and results:
`.scratch/971/rental-3090/` (`kit/settle.py`, `results/out/SUMMARY3.md`, the kernel tables).

| seconds to the first token | 16,395 tokens, two texts | 65,547 tokens |
|---|--:|--:|
| main | 4.412, 4.383; again 4.439, 4.431 | 17.815; 17.912 |
| tile | 4.255, 4.239; again 4.284, 4.299 | 17.362; 17.522 |
| tile, the mixes on INT8 (`--model-prefill-hc-activations int8`) | 3.474, 3.467 | 14.280 |
| main, the dense matrices and the shared expert on INT8 (`--model-prefill-dense-activations fp8`) | 3.316 | 13.523 |
| tile, the same | 3.179, 3.190 | 13.059 |
| main, all three on INT8 | 2.384 | 9.841 |
| tile, all three on INT8 | 2.369, 2.371 | 9.947 |

tile against main: 3.3% sooner at 16,395 tokens (the mean of four reads each, 4.416 to 4.269 s), 2.2-2.5% at 65,547.

**The same text.** Each read's text was hashed (16 tokens after a prompt, 512 in a writing). tile wrote main's text in
all nine reads, in both passes. Each INT8 set wrote its own, and main and tile wrote the same under the same set.

**Writing**, 512 tokens, tokens a second (conversation, code, JSON; then a second text of each):

| | conversation | code | JSON | conversation | code | JSON |
|---|--:|--:|--:|--:|--:|--:|
| main (again) | 155.5 (154.6) | 208.0 (206.6) | 230.1 (228.6) | 141.8 (140.9) | 227.4 (225.8) | 221.0 (219.6) |
| tile (again) | 155.8 (154.8) | 208.3 (206.9) | 230.3 (228.8) | 142.1 (141.1) | 227.9 (226.1) | 221.8 (220.0) |
| the mixes on INT8 | 145.1 | 215.0 | 231.7 | 136.1 | 220.7 | 227.7 |
| the dense matrices and the shared expert on INT8 | 138.0 | 210.8 | 218.5 | 129.6 | 211.5 | 218.2 |
| all three on INT8 | 138.9 | 214.9 | 225.9 | 143.1 | 211.3 | 217.6 |

Against the mean of main's and tile's four starts: the mixes on INT8 -0.9% on average (-6.5% to +3.6%), the dense set
-5.1% (-11.1% to +1.6%; main's build -5.6%), all three -2.6% (-10.5% to +3.6%). An INT8 arm writes another text, so its
rounds accept other drafts.

**The experts' places** (the load's host plan). Defaults and the mixes on INT8: all 12.13 GB of experts fixed on the
card. The dense set: 6.64 GB fixed and 5.49 GB in a pool served through 4.30 GB of cache on the card; all three: 6.34 GB
fixed, 5.79 GB in the pool. The dense copies are 1.39 GB and the mixes' 0.34 GB.

**Traced** (Nsight Systems, the first 16,395-token read of a start):

| | main | tile | tile, dense set on INT8 | tile, all three on INT8 |
|---|--:|--:|--:|--:|
| window, ms | 4,494 | 4,371 | 3,304 | 2,527 |
| the mix's down product, 1,296 launches | 861 (2 x 8 CTAs of 128 x 128) | 680 (4 x 32 of 32 x 64) | 700 | 66 (`hc8_down_kernel`) |
| the mix's up product, 1,296 launches | in the rest | 231 (64 x 8 of 128 x 128) | 237 | 89 (`hc8_up_kernel`) |
| `fp8_mma_kernel`, single products, all tiles | 2,861 | 2,723 | 1,218 | 266 |
| the experts' copies (`copy_jobs`) | - | - | 328 | 401 |

The grids the change left alone ran 3.2-3.4% longer in tile's trace than in main's (64 x 16: 699 and 723 ms; 16 x 16: 494
and 510), its busy samples at 1,845 MHz for main's 1,890. The products the change moved to a smaller tile, the down
product aside, took 246 ms in tile and about 260 ms in main (by subtraction, its up product taken at tile's time).

**The probe that came first** (RTX 5090, `.scratch/971/sm82/probe.cu`): a spinner kernel holds all but 82 or 34 SMs,
with a handshake that confirms it is resident, and the down product's 81 calls of a wave are timed (the median of 5
passes, as run again on 2026-12-15, `.scratch/971/sm82/probe-2026-12-15.log`; the run the launch plan's comment
quotes, of 3 passes, read 6.2 ms for 32 x 64 at 82 SMs and 7.2 at 34 SMs and 512 rows).

| free SMs, rows of the wave | 128 x 128 | 64 x 64 | 32 x 64 |
|---|--:|--:|--:|
| 170, 1,024 | 19.7 ms | 7.4 | 5.1 |
| 170, 512 | 19.7 | 7.5 | 4.6 |
| 82, 1,024 | 19.7 | 7.3 | 5.9 |
| 82, 512 | 19.8 | 7.3 | 4.8 |
| 34, 1,024 | 19.7 | 9.4 | 9.8 |
| 34, 512 | 19.7 | 7.5 | 5.8 |

At 82 free SMs, other shapes, microseconds a call: 2,048 outputs by 2,048 inputs at 600 tokens (80 tiles of 128 x 128)
68.8, 71.7 and 74.1; 1,152 outputs at 1,024 tokens (72 tiles) 66.7, 70.9 and 68.7; 2,048 outputs at 1,300 tokens (176
tiles, a short last wave) 183.2, 127.2 and 135.5.

**SM time for each tensor-core instruction of the down product** (a launch is 1.05 million of them; CTAs or SMs busy
times the launch's time): the RTX 3090 10.1 ns on 128 x 128 (16 SMs, 664 us) and 41 ns on 32 x 64 (82 SMs, 525 us); the
RTX 5090 with 82 SMs free 3.7 ns and 5.7 ns (244 and 73 us).

**The KLD of each INT8 piece** (RTX 5090, `c2fa8d082`, `qwen4_kld` on hq-e8-2b, 2,048-token chunks, the routes an RTX 30
card takes named; each leg against #926's baseline by ADR 0082's rule, 1.05x and -0.5 points of top-1;
`.scratch/971/kld/session.log`). The first row is an RTX 30 card's default set.

| pieces on, beside the W8A8 experts | prompt | after the prompt | within the rule |
|---|--:|--:|---|
| none (the mixes, the dense matrices and the shared expert at BF16) | 1.0068x, -0.003 | 0.9978x, -0.068 | yes |
| the dense matrices on INT8 | 1.0410x, -0.149 | 0.9940x, +0.036 | yes |
| the dense matrices and the shared expert on INT8 | 1.0487x, -0.192 | 1.0031x, -0.018 | yes |
| the mixes on INT8 | 1.0899x, -0.395 | 0.9978x, +0.005 | no |
| the dense matrices and the mixes on INT8 | 1.1192x, -0.517 | 1.0037x, -0.084 | no |
| all three on INT8 | 1.1297x, -0.605 | 1.0146x, -0.220 | no |

The build's old path (experts on f16, every piece BF16) read 1.0001x and 0.9962x of that baseline. All three on INT8
read 0.9999x of #937's own measure of that set. The mixes on FP8 read 1.010x on the same rule
([the speed options' table](../user/configuration/speed-options.md)).

## Finding

Observed: on the RTX 3090 the smaller tiles bring a 16,395-token prompt's first token 3.3% sooner and a 65,547-token
one's 2.2-2.5%, with the same text and the same writing speed. The down product is 21% shorter (861 to 680 ms), where the probe measured
3.3 times on the RTX 5090 with 82 SMs free.

Observed: the mixes on INT8 alone bring the first token 21% sooner (4.42 to 3.47 s), keep every expert fixed on the
card and cost 0.34 GB; their prompt KLD, 1.0899x, is past the rule. The dense matrices and the shared expert on INT8
bring it 25-28% sooner, inside the rule at 1.0487x, move 5.5 GB of experts from fixed places to a pool and write 5%
slower on average. All three bring it 46% sooner, past the rule at 1.1297x.

Observed: after the tile change the mixes' two BF16 products are still 911 ms of a 4.37 s read, and 155 ms on INT8.

Inferred: the RTX 3090 pays for a small tile what the RTX 5090 with SMs held does not. On 32 x 64 a warp widens each
pair of FP8 weights for one tensor-core instruction where on 128 x 128 it serves four, and a CTA loads and synchronizes
once for an eighth of the instructions; and a wave's input, 16.8 MB, does not fit the card's 6 MiB of L2 where the RTX
5090's 96 MiB hold it whole. The SM time for each instruction quadruples there and grows by half on the RTX 5090. Which of
the two binds was not separated.

Observed, the same day ([the experiment](2026-12-15-qwen4-35b-a3bs-int8-prompt-pieces-lose-their-quality-in-codes-of-the-values-themselves-a-128-wide-hadamard-first-holds-it.md)): the mixes' loss on INT8 is not 8 bits, the same products on FP8
reading 1.010x, and not the down product's scale for a token's stream of 2,048 values, which costs nothing: it is the
up product's 256 activations coded linearly, and coded after a 128-wide Hadamard, as the experts' INT8 inputs are, the
mixes read inside the rule.

## Implications

- A kernel change for cards below compute capability 12.0 is timed on such a card before its gain is quoted: holding
  SMs on the RTX 5090 keeps its L2 and its clock, and tripled this one.
- The tile change stays: the same bytes, no VRAM, 3.3%.
- No INT8 piece becomes a default on an RTX 30 or RTX 40 card from this evidence: the mixes are past the rule, and the
  dense set trades 5% of the writing and the experts' fixed places for the prompt.
- The mixes on INT8 are the lever worth a quality fix: 21% alone, 0.34 GB, every expert in its place. The experiment
  above found it, and they are those cards' default from it; the times here are the kernels' before it.

## Limits and unknowns

- One box, one start an arm (two for main and tile); the box ran at a 315 W limit, and its unchanged kernels varied
  by 3% between starts.
- Writing is compared between arms that write different texts.
- The KLD is the RTX 5090's with an RTX 30 card's routes named, not a run on a card of that capability.
- RTX 40 cards and the RTX 4060 Ti's 34 SMs are not measured; the probe's 34-SM rows are the RTX 5090's.
- The cause of the small tile's cost on the RTX 3090 is inferred from the traces' times, with no profiler counters.
- The chunk tails the probe found the rule wrong on (a 64 x 64 pick 4-6% slower just under a CTA an SM, 128 x 128 kept
  44% slower with a short last wave) were not timed on the RTX 3090.

## Follow-ups

- [#971](https://github.com/gpillon/ignis/issues/971): which of the mixes' two products loses the quality on INT8,
  weights or activations, and whether scales over groups of inputs bring them inside the rule: answered by
  [the experiment](2026-12-15-qwen4-35b-a3bs-int8-prompt-pieces-lose-their-quality-in-codes-of-the-values-themselves-a-128-wide-hadamard-first-holds-it.md). Open: the rotated mixes timed on a card of this capability.
- The dense matrices' and the shared expert's copies, held from load here, are each call's own since
  ([the route as built](2026-12-15-qwen4-35b-a3bs-dense-int8-prompt-products-rotated-on-copies-each-call-converts-every-piece-on-int8-inside-the-rule-no-copy-held.md)),
  and both operands rotated: open, that route timed on a card of this capability.
- A tile for the down product that widens a weight for more tokens, if a card of that capability can time it.
