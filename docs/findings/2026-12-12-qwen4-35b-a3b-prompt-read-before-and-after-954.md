# Qwen4-35B-A3B's prompt read after spec #954: the trellis file's whole card -18% (3.354 to 2.737 s at 65,536 tokens), the NVFP4 file's -17%, a 16 GB plan -10% and -1%, every stage's limit named

- Kind: experiment
- Status: current
- Observed: 2026-12-12
- Last verified: 2026-12-13
- Scope: Qwen4-35B-A3B, both files (`qwen4_35b_a3b.ignis` trellis, `qwen4_35b_a3b_nvfp4.ignis`, MTP head, hq-e8-2b) served on the RTX 5090 alone, main (`9dd6d52d`) against spec #954's tip (`834eba4e0`, see Evidence for four arms); the 16 GB plan is a VRAM budget; RTX 5060 Ti figures are projections; the trellis file on one RTX 3090 (`078ac060d`)
- Topic: prefill
- Related: https://github.com/gpillon/ignis/issues/954, https://github.com/gpillon/ignis/issues/961,
  [ADR 0082](../adr/0082-the-gate-is-kld-against-bf16-dflash2-on-against-off-and-the-loop-rate.md),
  [the read after spec #926](2026-12-10-qwen4-35b-a3b-prompt-read-before-and-after-926.md),
  [the designs that lost](2026-12-12-qwen4-35b-a3b-prompt-kernels-the-designs-that-lost-and-what-would-reopen-each.md)
- Superseded by: none
- Summary: RTX 5090, Qwen4-35B-A3B served, main vs spec #954's tip: cold 65,536-token first token, whole card 18% sooner (trellis) and 17% (NVFP4); 16 GB plan 10% and 1%; writing equal on the whole card; KLD inside ADR 0082's rule.

## Question

What does spec #954's work on the prompt path (the hyper-connection mixes, the dense FP8 products, the trellis
experts, the sparse attend in pairs, the indexer, the prompt graphs and the solo width) change in a served
Qwen4-35B-A3B, on both files, the whole card and a 16 GB card's plan, stage by stage? How far is each stage from its
limit now, what does the spec cost where it costs, and does it hold the quality rule?

## Evidence

Everything is the RTX 5090 alone (170 SMs, sm_120, PCIe Gen 3 x16 host), both files of Qwen4-35B-A3B, `ignis-bench
qwen4-compare` under the GPU lock on real text (the bench's bank: 260 files of ignis's source and documentation at
`9dd6d52d`, 821,595 tokens), the 6 recorded agent requests, MTP at 2 drafts, each build started twice in mirrored
order. "Main" is `9dd6d52d`; "tip" is spec #954's integration. The **16 GB plan** is the RTX 5090 held to a VRAM budget
(the RTX 5060 Ti 16 GB's under Linux less its CUDA context plus this host's, `rtx-16gb`, 262,144 tokens, 4 lanes),
not that card. Both builds ran `--model-prefill-chunk-solo auto` (A arms); F arms pin the tip at a fixed 16,384-token
solo width; S arms run both builds with `--speed-options on`. The four `A` and `F` arms at the 16 GB plan ran at
`46a05386e`, the other six at `834eba4e0`: the commit between them changes when the host fills a chunk's n-gram rows
(host code, no kernel). Raw tables, the exact commands and the logs are in the clone's untracked `.scratch/954/961/`
(`L2/tables.md` the served arms, `L1/tables.md` the KLD, `L3/` Flash-Next, `COMMANDS.md`).

**Served first tokens, untraced** (seconds, main to tip; the tip with `--speed-options on` last; each cell's spread of starts is in the
bench's tables):

| plan | 8,192 tokens | 65,536 tokens | agent requests |
|---|--:|--:|--:|
| trellis, whole card | 0.441 to 0.364 (-17.5%), 0.314 | 3.354 to 2.737 (-18.4%), 2.317 | 1.416 to 1.156 (-18.3%), 0.982 |
| NVFP4, whole card | 0.347 to 0.286 (-17.6%), 0.291 | 2.576 to 2.133 (-17.2%), 2.166 | 1.103 to 0.908 (-17.7%), 0.929 |
| trellis, 16 GB plan | 0.650 to 0.639 (-1.6%), 0.636 | 3.571 to 3.219 (-9.9%), 2.958 | 1.767 to 1.644 (-7.0%), 1.602 |
| NVFP4, 16 GB plan | 1.166 to 1.171 (+0.4%, same), 1.168 | 4.915 to 4.859 (-1.1%), 4.880 | 2.784 to 2.830 (+1.6%), 2.833 |

A short request's first token while a 65,536-token read runs (whole card 0.118 to 0.073 s NVFP4 and 0.132 to 0.102 s
trellis, starts 3-14% apart; 16 GB 0.859 to 0.885 s NVFP4, 1.045 to 0.954 s trellis) and its longest wait between
tokens (0.115 to 0.091 and 0.131 to 0.108 s whole card; 0.892 to 0.892 and 0.384 to 0.381 s at 16 GB) did not grow
except the NVFP4 16 GB first token (+3.0%, starts 1.0-1.6% apart). Agent requests sent again with their prompts
reused: unchanged or sooner (0.117-0.141 s whole card, 0.382-0.657 s at 16 GB); the one cell that grew, the trellis
whole card's +10.4% (0.128 to 0.141 s), is inside its 18% spread.

**Fixed solo width** (F arms: the tip at 16,384 from the first span, main at its own `auto` of 16,384 at this plan).
Trellis: 8,192 tokens 0.653 to 0.623 s (-4.6%), 65,536 tokens 3.557 to 3.155 s (-11.3%), agent requests 1.767 to
1.642 s (-7.1%). NVFP4: 8,192 tokens 1.189 to 1.165 s, 65,536 tokens 5.021 to 5.210 s (+3.8%, inside starts 4.7% and
10.6% apart), agent requests 2.841 to 2.874 s (+1.2%). Writing in these arms equals main's (all cells inside the
spread but the trellis JSON cell, -0.7%).

**Writing, main to tip, tokens a second, in percent** (one request: code, JSON, conversation, prose; four at once at
temperature 0 and 1; agent requests at temperature 0 and 1):

| plan | one request | four at once | agent requests |
|---|---|---|---|
| trellis, whole card | +0.6, 0.0, -0.1, +0.3 | +0.8, +0.8 | +0.8, +4.2 |
| NVFP4, whole card | -0.8, 0.0, -0.1, 0.0 | -0.1, +0.5 | +0.2, +2.5 |
| trellis, 16 GB plan | -0.7, -0.2, -0.7, +0.1 | 0.0, -1.6 | +3.5, +1.3 |
| NVFP4, 16 GB plan | -1.0, -1.1, -1.1, -1.7 | +0.2, -0.5 | +2.0, +2.3 |

On the whole card the kernels leave writing alone: at temperature 0 every cell is within -0.8% to +0.8%, the agent
requests +0.2% (NVFP4) and +0.8% (trellis). The agent requests' +2.5% and +4.2% at temperature 1 come with different
texts, not isolated.

**Stage tables, 65,536 tokens, cold, traced** (Nsight Systems; the read's ms, each instant split among the kernels at
work in it; the traced read is longer than the served one). Main to tip:

| stage | trellis, whole | trellis, 16 GB | NVFP4, whole | NVFP4, 16 GB (see Costs) |
|---|--:|--:|--:|--:|
| hyper-connections | 394 to 361 | 455 to 398 | 401 to 351 | 469 to 435 |
| dense matrices in FP8 | 1,155 to 902 | 1,011 to 891 | 543 to 422 | 472 to 398 |
| experts | 643 to 584 | 609 to 445 | 553 to 511 | 610 to 516 |
| QSA sparse attend | 457 to 374 | 443 to 335 | 456 to 373 | 437 to 333 |
| QSA indexer | 86 to 50 | 114 to 57 | 87 to 49 | 114 to 59 |
| router | 43 to 43 | 33 to 38 | 28 to 31 | 41 to 41 |
| GDN prefill | 122 to 121 | 124 to 123 | 121 to 122 | 123 to 123 |
| GDN layers | 55 to 61 | 79 to 78 | 59 to 62 | 78 to 70 |
| n-gram embedding | 33 to 33 | 35 to 35 | 33 to 33 | 38 to 39 |
| expert management | none | 60 to 60 | none | 69 to 98 |
| idle, waiting on the expert copies | 6 to 6 | 188 to 311 | 6 to 6 | not compared |
| idle, nothing in flight | 354 to 131 | 256 to 152 | 367 to 128 | 279 to 139 |
| **the read** | **3,365 to 2,684** | **3,427 to 2,943** | **2,672 to 2,106** | not compared |
| first token at the client, traced | 3,472 to 2,786 (-19.8%) | 3,522 to 3,040 (-13.7%) | 2,775 to 2,210 (-20.4%) | not compared |

Read the hyper-connections and the experts rows together: from #958 on the bench puts the experts' combine on the
hyper-connections row (the two rows sum to 1,037 to 945 ms on the trellis whole card, 1,064 to 843 at its 16 GB plan,
954 to 862 on the NVFP4 whole card, 1,079 to 951 at its 16 GB plan). The remaining stages (drafting, KV encoding,
sampling, the card's own copies in flight) sum to 17-20 ms in every column, the same on both builds. The tip with `--speed-options on` takes the trellis dense stage to 451 ms (whole
card) and 392 ms (16 GB), the 8-bit form the NVFP4 file already runs. At the trellis 16 GB plan the idle wait on
copies grows from 188 to 311 ms while the expert copies stay at 26.3 GB.

The same stages **projected onto the RTX 5060 Ti 16 GB (36 SMs)**, main to tip, ms. The bench projects each stage by
its class: a compute stage by its grid's waves over the card's SMs at its clock, a memory stage at its memory's
bandwidth, a fixed stage as it is, and the expert copies at the card's link. No such card ran this: it is a model of the
5090's captures, with no L2 term, and its whole-card columns scale a plan a 16 GB card could not hold.

| stage | trellis, whole | trellis, 16 GB | NVFP4, whole | NVFP4, 16 GB |
|---|--:|--:|--:|--:|
| hyper-connections (compute and memory) | 1,742 to 1,585 | 2,004 to 1,719 | 1,765 to 1,546 | 2,067 to 1,878 |
| dense matrices in FP8 (trellis: compute) | 4,391 to 4,437 | 4,405 to 4,400 | 2,007 to 1,779 | 1,970 to 1,900 |
| experts (compute) | 2,671 to 2,544 | 2,824 to 2,081 | 2,403 to 2,250 | 2,875 to 2,433 |
| QSA sparse attend (compute) | 2,031 to 1,578 | 2,113 to 1,578 | 2,027 to 1,576 | 2,085 to 1,554 |
| QSA indexer (compute) | 320 to 230 | 422 to 256 | 322 to 227 | 412 to 264 |
| router (compute and memory) | 114 to 116 | 126 to 142 | 82 to 94 | 155 to 156 |
| GDN prefill (compute) | 302 to 302 | 345 to 339 | 302 to 302 | 340 to 335 |
| idle, nothing in flight (fixed) | 354 to 131 | 256 to 152 | 367 to 128 | 279 to 139 |
| **the read, projected** | **12,280 to 11,299 (-8.0%)** | **13,110 to 11,279 (-14.0%)** | **9,644 to 8,268 (-14.3%)** | not compared |

The trellis file's dense stage does not move in this projection (4,391 to 4,437 ms) though it falls 22% on the 5090's
whole card; the tip with `--speed-options on` (the 8-bit form) is where its projected time falls.

**A prompt of 254,000 tokens, cold, first token at the client under the profiler** (main to tip; tip with speed
options in brackets): trellis whole card 14.521 to 11.442 s (-21.2%; 9.753 s), NVFP4 whole card 11.679 to 9.217 s
(-21.1%; 9.359 s), trellis 16 GB plan 14.410 to 12.044 s (-16.4%; 11.486 s), NVFP4 16 GB plan 19.837 to 18.840 s
(-5.0%; 18.959 s). At 8,192 tokens traced: 596 to 394 ms and 391 to 340 ms on the whole card; 674 to 637 ms at the
trellis 16 GB plan.

**Each stage's limit and the distance left.** A limit is on paper, for the right way on this card (the tensor pipe's
measured rate, memory or link bandwidth, whichever binds), read from the tickets' last round; where it is per layer or
per chunk it is given in that unit, not as a 65,536-token figure. Router, GDN prefill, GDN layers and the n-gram
embedding did not change in this spec; their limits are in [the 926 finding](2026-12-10-qwen4-35b-a3b-prompt-read-before-and-after-926.md).

| stage (ticket) | limit | now | ratio | what binds the distance left |
|---|---|---|--:|---|
| sparse attend, pairs (#949) | per layer of a 16,384-row call ending at 65,536: 3.82 ms (gathers at the L2's rate; MMA 2.80; each byte once 2.69) | 8.09 ms | 2.1x (3.0x of the read-once floor) | the pairs' gathers at the L2's rate (Nsight L2 84%); the Rows form that gathers less ran 1.27x slower, groups of 4 and 8 1.21-1.62x |
| indexer (#950) | 10 layers at 65,536 tokens: score 21.8 ms, select 5.0 ms | stage 52 ms (score 32.6-33.2, select 14.7-14.9), from 88 | 1.9x (score 1.5x, select 3.0x) | score: one 80 KiB CTA an SM, about 840 cycles per 32-block stage unattributed; select: serial phases are 68% of its time, the read is at its floor. At about 254,000 tokens 594 ms against 392 |
| dense matrices, 16-bit form (#956) | per 2,048-token chunk 21.8 ms, 4,096 45.6 (at the capped clock) | 25.17 and 49.51 ms | 1.15-1.19x and 1.13x (the ticket's, limit re-read at each clock) | not split by Nsight; at 16 GB the copies cost the forms 1-5% |
| dense matrices, 8-bit form (#957) | per 2,048-token chunk 5.88 ms, 4,096 12.06 (an upper bound: MMAs on real operands under the power cap) | 10.02 and 20.54 ms | 1.7x | the 575 W cap holds the clock at 2,520 MHz; fill 1.29x, stores 1.06x and loads 1.19x are outside our code |
| hyper-connections (#958) | 193.2 ms at 65,536 tokens (the bytes) | 353.6 ms (FP8, bench) | 1.83x | up product about 2.1 ms a 2,048-token chunk (epilogue latency chains, a hypothesis), down about 1.6 (128 CTAs on 170 SMs), norm about 0.7 |
| trellis experts (#959) | per layer at 2,048 / 4,096 / 16,384 tokens: 175 / 207 / 829 us | 451 / 747 / 2,739 us | 2.6x / 3.6x / 3.3x | gate/up: decode and IMMA share issue slots, the trellis decode is at its format's instruction floor; down's 64-bit L2 reductions at 58% of peak (set by the bits) |
| producer-written FP8 codes (#960) | 1.335 ms less quantizing a 2,048-token chunk | 0.11 ms less (16.18 to 16.07); 4,096 tokens 32.38 to 32.00 | 8% of the limit | the up codes cost 2.7-3.4 us a wave against 2.8-3.3 us for the pass they remove |
| idle, nothing in flight (#951) | about 1-41 ms at 65,536 tokens | 128-152 ms (the table above), from 256-367 | not a ratio | the shape changes of a read (about 25 ms each), the first span captured at its call, the 64-token eager tail, the loan |

Where the distance is not our code: the 8-bit dense form's three outside items and the experts' down reductions, as
the tickets' evidence reads. The experts' and the dense forms' limits assume the 5090's clock; the 36-SM figures of the
experts (about 3.0x) and of the dense forms are on paper.

**Quality** (`qwen4_kld --kv hq-e8-2b`, whole set pooled; the old path also has #937's default set off, so the third
column holds that set's price too; KLD new over base and top-1 points; rule: 1.05x and -0.5
points, [ADR 0082](../adr/0082-the-gate-is-kld-against-bf16-dflash2-on-against-off-and-the-loop-rate.md) read on the
whole set a route serves). The only piece of the spec that moves bits is the attention pairs (past 2,048 tokens on
hq-e8-2b KV):

| leg | pairs alone | pairs beside the default set | the whole change against the old path |
|---|--:|--:|--:|
| trellis, prompt | 1.0001x, +0.009 | 0.9989x, +0.093 | 1.0122x, -0.023 |
| trellis, after the prompt | 0.9962x, +0.028 | 0.9985x, +0.002 | 1.0038x, -0.084 |
| NVFP4, prompt | 0.9982x, +0.047 | 0.9977x, +0.021 | 1.0386x, -0.133 |
| NVFP4, after the prompt | 0.9950x, +0.007 | 1.0029x, -0.024 | 1.0002x, -0.103 |

Every pair passes; the trellis prompt at chunk 8,192 reads 0.9989x, +0.093 as at 2,048. With the speed options on, the
pairs read 1.0010x (prompt) and 0.9981x (after) on the trellis file. Beside the old path the NVFP4 prompt's 8,192-token windows pool to 1.0532x, and its 2,048-token German reads 1.1005x
(-1.01 points), prose 1.0856x and Italian 1.0527x (-0.78); the rule is read on the whole set, 1.0386x.

**Writing under the speed options on in both builds** (S arms): the cells in Costs.

**The prompt graphs' deadlock** (#951, commit `834eba4e0`). A prompt chunk's graph holds a host node that waits for
the n-gram rows the launching thread delivers after `cudaGraphLaunch` returns. A launch can itself wait for the card,
as one does under a profiler's trace of the graph's nodes, and then the card waits for the node and the host waits for
the launch: a deadlock, seen on a 254,000-token read of the whole-card load. The rule that replaced it: whoever comes
first does the work, the host after the launch or the node, and nobody waits for the launcher.

**Flash-Next** (Qwen3.8-Flash-Next, `rtx5090` profile, the legs ran at `46a05386e`). First token, cold, 3 samples, two
passes (ms): 8,192 tokens v0.11.3 2,027 and 2,011, main 1,989 and 1,998, tip 1,922 and 1,909, tip with ignis's own GDN
prefill 1,886 and 1,878; 65,536 tokens v0.11.3 16,187 and 16,131, main 15,766 and 15,764, tip 15,001 and 15,053, tip
with ignis's GDN 14,719 and 14,713. The tip is 5.1-5.2% under v0.11.3 at 8,192 and 6.7-7.3% at 65,536. Quality
(`flash_next_acceptance_gpu`): G1 102 of 102 on all three arms; the 2,048- and 8,192-token KLD windows pass on all
three; the MMLU-Pro proxy (281 questions, floor 71%): default routes 72.24% (against BF16 73.67%: lost 14, gained 10,
p 0.54), the old routes named (`IGNIS_FN_INDEXER_MMA=0 IGNIS_ROUTER_MMA=0 IGNIS_GDN_PREFILL=vendored`) 70.82% (p
0.17), ignis's own GDN prefill 69.75% (lost 17, gained 6, p 0.035 against BF16, the one arm of the three past 0.05; against the
quantized reference, 70.11%, it lost 6 and gained 5, p 1.0; 7 of the 281 questions separate it from the vendored kernels,
within the noise of one test). The 2,048-token
KLD windows average 0.09774 with ignis's GDN prefill and 0.09769 without, 7 of 15 rows better, 7 worse and 1 level, all under
the limit; the quiz's texts 0.1152 and 0.1146. With the old routes named
the tip gives the logits recorded before #926 bit for bit (0 of 2,560 rows differ), so the routes of #926 move
Flash-Next's bits, not this spec. With the MTP head, 72 varied prompts served one at a time at temperature 0 (200 tokens each,
`834eba4e0`) get main's answers, 72 of 72. The router's tensor-core route of #926 does not cost the head its drafts: the first
draft is accepted 78.7% of the time with it and 78.1% without (5,896 and 5,964 drafts; the difference -1.0 to +2.2 points,
95% bootstrap over the prompts). The graph oracle and the rope-capture tests pass.

**The full GPU profile** ran once at `834eba4e0` (375 tests, 4.7 hours): three failed, none by a kernel. Two replay
recorded routing on the CPU and were pointed at a smaller proxy of the traces their figures come from; on those traces both
pass. The third, Flash-Next at a budget of 16 verify rows, judged the head's first drafts cell by cell: one cell of six, 87
drafts against 65, sat 15.6 points from its 8-row reading, past ADR 0056's 10. It is the first run of that test since #926's
router route; the served reading above, on 70 times the drafts, shows no loss. The band is now read over a budget's cells
together, where every budget of that run sits within 5.1 points.

**An RTX 3090** (82 SMs, 6 MiB of L2, compute capability 8.6, 350 W, PCIe 4.0 x16, rented, 2026-12-13), the trellis
file under `rtx-24gb`, the bench's bank texts, one request at a time, each build one start; with the defaults every
expert is on the card. 0.12.0-beta.1 holds #926 and #937 and none of this spec. `512447238` holds the spec with the wave rule of
#958's round 3, which read the L2 alone: 64-row waves there, 16 launches for one, each of 2 CTAs in the down product.
`078ac060d` shortens a wave only where it fits the L2 and its down product still fills the card: 1,024 rows there.

| seconds to the first token | 0.12.0-beta.1 | `512447238` | `078ac060d` |
|---|--:|--:|--:|
| 16,395 tokens, two texts | 4.050, 4.027 | 15.608 | 3.981, 3.971 |
| 65,547 tokens | 16.841 | - | 16.576 |
| 262,155 tokens | 87.593 | - | 82.058 |

Writing 512 tokens, conversation, code and JSON: 129.2, 154.0 and 153.6 tokens a second on 0.12.0-beta.1, 130.7, 154.1
and 153.6 on `078ac060d`. The levers a load already has, on `078ac060d`, one start each (the INT8
copies and the wider spans' scratch take VRAM from the experts, so part of them comes from host memory there):

| the load | 16,395 tokens | 65,547 tokens |
|---|--:|--:|
| the defaults (2,048-token spans) | 3.981 s | 16.576 s |
| `--model-prefill-chunk-solo` 4096, 8192, 16384 | 3.980, 4.068, 4.237 s | 17.858, 16.560, 16.678 s |
| the dense matrices and the shared expert on INT8 | 3.153 s | 13.084 s |
| the same and the mixes on INT8 | 2.250 s | 9.564 s |
| the same at 8,192-token spans | 2.217 s | 9.083 s |
| the experts on their f16 kernels (`IGNIS_MOE_PREFILL=f16`) | 4.220 s | 17.211 s |
| the vendored gated delta net (`IGNIS_GDN_PREFILL=vendored`) | 4.174 s | 17.199 s |
| `--speed-options on` (there the six-bit dense matrices alone) | 4.461 s | 18.376 s |

With the speed options on it writes 206.0, 247.2 and 248.1 tokens a second. Traced on the 16,395 tokens, the kernels
sum to 4,060 ms: the portable FP8-by-BF16 product (`fp8_mma_kernel`) is 2,550 of them, the experts' two products
572, the sparse attend 253. The heaviest of its grids is the mixes' down product, 16 CTAs on 82 SMs.

## Finding

Observed: on the whole card the cold 65,536-token first token is 18.4% sooner on the trellis file (3.354 to 2.737 s)
and 17.2% on the NVFP4 file (2.576 to 2.133 s), the agent requests 18.3% and 17.7%, the 8,192-token one 17.5% and
17.6%, and a 254,000-token read 21% sooner on both; at the 16 GB plan the trellis file reads 9.9% sooner (3.571 to
3.219 s) and 16.4% at 254,000 tokens, the NVFP4 file 1.1% (4.915 to 4.859 s) and 5.0%. Writing on the whole card is
within -0.8% to +0.8% at temperature 0. Of the traced 65,536-token read's saving on the trellis whole card (681 ms)
the dense products are 253 ms, the sparse attend 83, the idle with nothing in flight 223, the hyper-connection mixes
and the experts together 92 and the indexer 36. The attention pairs are inside ADR 0082's rule on both files and both routes.

Observed: each stage with a ratio in the limits table is 1.1x to 3.6x from its limit, and the tickets assign the cause
to our code for all but the 8-bit dense form's three items and the experts' down reductions.

Inferred: the 5060 Ti figures follow from the stage-class model; the trellis dense stage's flat projection and the
whole-card gains on a 36-SM card are not measured.

### Costs, in full

No configuration is slower than main except the cells below; none is hidden.

- **NVFP4 at the 16 GB plan, adaptive width.** Writing one request -1.0% to -1.7% (code, JSON, conversation, prose),
  agent requests' first token +1.6% (2.784 to 2.830 s), a short request's first token during the 65,536-token read +3.0%
  (0.859 to 0.885 s), four at once at temperature 1 -0.5%. At the fixed width (F) writing equals main's. Main's own
  starts differ by 2-3% between runs there. The prompt gain is 1.1% (4.915 to 4.859 s) because the expert copies over
  PCIe bind the read.
- **NVFP4 at the 16 GB plan, the first long reads after a load climbed to the wide span; #969 ended it.** On the tip these
  tables were read on, the first 8,192-token read after a load took 2.24 s for main's 1.22 s, the 65,536-token read after
  it 6.89 s for 4.94 (both traced; 7 prefill calls for main's 4, 76.4 GB of experts copied for 51.6). Since #969 a load's
  first read starts at the widest span untimed: read again with main in one run (RTX 5090, PCIe Gen 3), main to #969's
  build, 1.32 to 1.35 s and 5.40 to 5.38 s, 51.6 GB of experts for the second in both; the trellis file 0.75 to 0.72 s and 3.85 to 3.31 s. One traced
  start a build a run; over three runs the first was 1.32-1.39 s on main and 1.22-1.35 s since, the second 5.40-5.53
  and 4.85-5.48 s. The host copied about 10% slower than on 2026-12-12, main's own reads included. **The other NVFP4
  cells of this plan, read again.** In the last run (two starts a build, spread in brackets) 65,536 tokens
  read 5.33 (0.3%) to 5.45 s (1.3%), and a short request sent one second into that read got its first token in 1.02 (2.0%) to
  1.09 s (2.1%), +6.8%. That one moment says little: the wait is a sawtooth, what is left of the span in flight. Over twelve
  arrivals spread along the read (0.25 to 4.4 s, two starts a build) the short request's first token is 1.42 s on main and
  1.34 s since (difference -0.08 s, standard error 0.11), at worst 1.97 and 1.93 s; its longest wait between tokens 0.886 and
  0.887 s on average; 65,536 tokens alone 5.74 and 5.75 s. With the width fixed at 16,384 it is 1.40 s: the adaptive width is
  not what moves it. Writing one request: -1.2% to -1.6% in the run before, whose
  starts were 0.1-0.6% apart (one of main's void by its budget check; the last run's main starts were 8-10% apart and say
  nothing); a short prompt is the same calls in both builds, so the width is not the cause, and the traced expert copies
  a token are 4.85 to 5.04 ms. Agent requests' first token: 3.10 (4.1%) to 3.09 s (0.5%), the run before +1.2%; they copy
  246 GB for main's 227, two of the six taking one more call, the narrow span that brings a read back to the 2,048-token
  grid after a cut (inferred from the calls' counts).
  The tables above are the tip's of 2026-12-12. That is why the traced 65,536-token read and the stage rows that hold the
  copies are not compared for this column.
- **Speed options on in both builds (S arms), 16 GB plan.** NVFP4: agent requests' writing -4.2% and -5.4% at
  temperature 0 and 1, a short request's first token during the 65,536-token read +5.2% (0.868 to 0.912 s, starts 0.9% and
  3.0%), agents' first token +1.5%, 8,192 tokens +0.8% and four at once +0.4%, JSON, conversation and prose -0.3% to
  -0.4%. Trellis: agent requests at temperature 1 -3.3%, code -0.6%. The two builds answer these requests with different
  texts (the attention pairs move bits), so the experts read differ; the cells are not isolated. Whole card: NVFP4 code,
  conversation, prose -0.5%, -0.6%, -0.4%; trellis prose -0.2% and agent requests at temperature 1 -2.0%.
- **Speed options on against off, tip (the A arms' third build).** On the NVFP4 whole card they make the prompt 1.5% to
  2.4% slower (8,192 tokens +2.0%, 65,536 tokens +1.5%, agent requests +2.4%) while writing runs +4.7% to +5.3% faster;
  on both files, four requests at once write 1.3% to 2.3% slower (trellis whole -1.8% and -1.3%, NVFP4 whole -1.5% and
  -2.3%; NVFP4 16 GB -3.3% at temperature 0, trellis 16 GB -0.7% at temperature 1). The other cells marked slower: NVFP4 at
  the 16 GB plan agent requests' writing -2.6% and -3.7%, a short prompt's first token +3.1% (0.213 to 0.219 s), the
  65,536-token first token +0.4% and a short request's longest wait +0.8%; trellis at the 16 GB plan agent requests'
  writing at temperature 1 -3.3%; trellis whole card a short prompt's first token +27.4% (0.027 to 0.034 s, starts 4.7%
  apart, 7 ms). On the trellis file the same switch makes the prompt 15.4% sooner on the whole card (2.737 to 2.317 s) and
  8.1% at the 16 GB plan (3.219 to 2.958 s).
- **Small cells beside main.** Trellis 16 GB: code -0.7% (A), JSON -0.7% (F); NVFP4 whole code -0.8%; trellis 16 GB
  writing four at once at temperature 1 -1.6% (inside its 2.3% spread). All sit at or below 1% but that one, and
  below the start-to-start spread of main's own runs.

### Why the answers differ from main's

Past 2,048 tokens on hq-e8-2b KV the attention pairs read two rows' keys together and move the logits in their last
places, so a served text can differ from main's after enough tokens (the bench says so before every timing). The KLD
rule above is read on the whole set a route serves, and holds on both files.

## Implications

- A rule that reads one property of a card (its L2) is checked on a record that has little of it: the plan test holds
  the wave on an RTX 3090's and an RTX 4060 Ti's records beside the RTX 5090's.
- On an RTX 30 card the prompt's time is in one kernel, not in the width of a span: wider spans gain nothing there. INT8
  products take 42-44% off it, at a quality measured only with every piece on INT8 (1.130x the prompt's KLD, past the
  rule: [the products at 8 bits](2026-12-10-qwen4-35b-a3b-prompt-products-at-8-bits-after-937.md)).
- The guide's first-token figures for Qwen4-35B-A3B come from the two tables above: whole card and 16 GB plan, both files,
  labelled as the RTX 5090 at the plan.
- `model.prefill_solo_wait_ms` = 2,000 keeps a short request's longest wait between tokens where main has it
  (0.892 to 0.892 s NVFP4, 0.384 to 0.381 s trellis at 16 GB).
- Where a card reads from host RAM (the 16 GB plan on the NVFP4 file) the prompt is bound by the copies, which this spec
  did not shorten. A load's first read starts at the widest span untimed (#969), so on a slow card one span a load may
  pass the wait bound.
- Each row of the limits table is the next ticket's start, with its limit first.
- Flash-Next's GDN default is ignis's own kernels (#539); the vendored ones stay selectable with
  `IGNIS_GDN_PREFILL=vendored`. They pass every check and are about 2% sooner (8,192 tokens 1.88 against 1.92 s, 65,536
  tokens 14.72 against 15.03 s), at a KLD that is the same (0.09774 against 0.09769 on the 2,048-token windows, 7 rows
  better, 7 worse, 1 level). The MMLU-Pro proxy reads 69.75% against 72.24%, 7 questions of 281, within noise, and 69.75%
  is the quantized reference's level (70.11%; lost 6, gained 5, p 1.0). Against BF16 it reads p 0.035: one test of
  281 questions, which a larger set could move either way.

## Limits and unknowns

- Every number but the RTX 3090's is the RTX 5090's on a PCIe Gen 3 host; the 16 GB plan is a budget on it. The RTX 3090's
  cells are one start each, and no RTX 40 card was read. The RTX 5060 Ti column is a
  projection by stage class with no L2 term, never a measurement.
- Main's own starts differ by 2-3% between runs on the NVFP4 16 GB cells; spreads are in the bench's tables.
- The speed-options cells with both builds on are not isolated (different texts).
- The ticket reports' limits for the 36-SM card are on paper.

## Follow-ups

- The levers in the limits table, one ticket per stage, each with its limit first; the up product after 0.12.0 starts with a
  probe that isolates its cause.
- Done in #969: the NVFP4 file's climb after a load at the 16 GB plan, its next-span hint naming the first read's widths.
- A question set larger than 281 for Flash-Next's GDN kernels.
- [#971](https://github.com/gpillon/ignis/issues/971), on an RTX 30 card: the mixes' down product on tiles that give every SM
  work, the same bits; and the KLD of each INT8 piece
  alone, which the RTX 5090 can measure:
  [measured on 2026-12-15](2026-12-15-qwen4-35b-a3bs-prompt-read-on-an-rtx-3090-the-portable-products-tiles-and-each-int8-piece.md).
