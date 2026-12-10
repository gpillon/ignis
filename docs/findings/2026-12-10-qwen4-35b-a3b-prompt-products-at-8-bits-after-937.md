# Qwen4-35B-A3B's prompt products at 8 bits after spec #937: the default set gets a cold 65,536-token first token 19-24% sooner on the RTX 5090 within #866's rule, the NVFP4 file at a 16 GB plan 5%, and most of every piece's distance to its limit is in our code

- Kind: experiment
- Status: current
- Observed: 2026-12-10
- Last verified: 2026-12-10
- Scope: Qwen4-35B-A3B's prompt route on both files (the trellis file `qwen4_35b_a3b.ignis`, the NVFP4 file
  `qwen4_35b_a3b_nvfp4.ignis`), MTP head, hq-e8-2b, on the RTX 5090: #926's final build (`4c1530a2`) against
  937-integration (KLD and guards at `36306d8c`, the served bench at `3ed02d65`); the 16 GB plan simulated by a VRAM
  budget; the RTX 5060 Ti numbers are projections
- Topic: prefill
- Related: https://github.com/gpillon/ignis/issues/937, https://github.com/gpillon/ignis/issues/944,
  [#926's finding, the baseline](2026-12-10-qwen4-35b-a3b-prompt-read-before-and-after-926.md),
  [the routed experts in prefill, which this supersedes](2026-12-05-qwen4-35b-a3bs-routed-experts-in-prefill.md),
  [the dense prompt matrices on FP8 activations](2026-12-07-qwen4-35b-a3bs-dense-prompt-matrices-on-fp8-activations.md),
  [the sparse attention split at one to eight rows](2026-12-06-qwen4-35b-a3bs-sparse-attention-split-at-one-to-eight-rows.md),
  [the two files on an RTX 5070 and an RTX 5080](2026-12-09-qwen4-35b-a3bs-trellis-and-nvfp4-files-on-an-rtx-5070-and-an-rtx-5080.md)
- Superseded by: none
- Summary: RTX 5090, Qwen4-35B-A3B: #937's default 8-bit prompt products get a cold 65,536-token first token 19-24% sooner (trellis 16 GB and whole card, NVFP4 whole card; NVFP4 at 16 GB 5%), within #866's KLD rule

## Question

Spec #937 moves Qwen4-35B-A3B's prompt products to fewer bits: the trellis file's routed experts with weights and
inputs in 8 bits on the integer tensor cores (W8A8, #940), the dense FP8 matrices and the shared expert on 8-bit
activations (#941, FP8 on compute capability 12; #942, INT8 by INT8), the hyper-connection mixes on 8-bit activations
(#943), and a per-token activation scale for the NVFP4 file's experts (#939), judged by `qwen4_kld`'s new
after-prompt measure beside the per-position one (#938). What does each piece cost in quality alone and together,
which set is on by default, what does that set give served on both files at a 16 GB card's plan and on the whole
card, the speed options both ways, how far is each piece's kernel time from its limit and why, and what are the
numbers for making the NVFP4 file the default on a 16 GB Blackwell card?

## Evidence

**How it was measured.** Every number below was taken once on the RTX 5090 (170 SMs, sm_120, PCIe Gen 3 host). Raw
tables, logs and the exact commands are in the clone's untracked `.scratch/937/final/` (`kld/table.md`,
`guards/session.log`, `bench/<plan>/tables.md`) and the pieces' notes.

- Quality: `qwen4_kld` against the BF16 references on hq-e8-2b, `--route prompt --prefill-chunk 2048` (197,440
  positions) and `--route after-prompt --lanes 4 --prefill-chunk 2048` (98,767 positions: each window's first half
  read by the prompt route, its second half scored through the writing route); the NVFP4 file with
  `--expert-cache-gib 17`. Each piece through its switch: `IGNIS_MOE_PREFILL=f16` holds the experts at f16,
  `IGNIS_PREFILL_HC_ACTIVATIONS=bf16|fp8` the mixes, `--prefill-dense-activations fp8` the dense matrices and the
  shared expert, `--prefill-dense-format int8` their INT8 form, `--dense-six-bit` the six-bit form. The baseline is
  #926's final KLD legs; the old path on this build (`IGNIS_MOE_PREFILL=f16`, everything else BF16) printed #926's
  trellis prompt line exactly (0.063607, top-1 90.553%), so the switches take.
- Speed: `ignis-bench qwen4-compare --drafting mtp --read-tokens 8192,65536,254000` under the GPU lock, both builds
  at `--model-prefill-chunk-solo auto`, the recorded agent requests, each build started twice in mirrored order and
  a third way with `--speed-options on`; `--16gb` for the 16 GB plan (the RTX 5060 Ti 16 GB's budget under Linux,
  `rtx-16gb`, 262,144 tokens, 4 lanes, solo width 4,096), none for the whole card (`rtx5090`, 8 lanes, 2,048).
  Baseline: #926's final server (`4c1530a2`); candidate: `3ed02d65`, its default set.
- Which code: the KLD legs and the guards ran at `36306d8c`, before the pieces' two rounds of levers and before the
  default-set commits; the bench ran after both. Every lever kept its piece's bytes, each held by its test to the
  piece's first kernels (the W8A8 digests at 1 to 4,096 tokens, the shared expert's route at 16 widths, the INT8
  row-scale test's 812 calls, the mixes' prompt8 test at every wave width), and the default-set commits choose which
  pieces run, not their bits. The default set's KLD is the switch legs below, not a run of the shipped `auto`.

**Quality** (mean KLD against BF16 and top-1 agreement, the leg against #926's final; #866's rule: at most 1.05x and
0.5 points, on both measures):

| leg | pieces on | prompt: ratio, top-1 | after the prompt: ratio, top-1 | rule |
|---|---|--:|--:|---|
| T1 | W8A8 experts | 1.0052x, +0.01 | 0.9993x, -0.05 | pass |
| T2 | dense matrices + shared expert on FP8 (experts f16) | 1.0495x, -0.23 (8,192-token prompts 1.0625x) | 1.0049x, -0.02 | pass |
| T3 | mixes on FP8 (experts f16) | 1.0103x, +0.03 | 1.0009x, +0.04 | pass |
| T6 | W8A8 + mixes on FP8: **the trellis default** | 1.0133x, -0.12 | 1.0053x, -0.09 | pass |
| T7 | W8A8 + dense + shared on FP8 (mixes BF16) | 1.0519x, -0.22 | 1.0025x, -0.05 | miss |
| T4 | W8A8 + dense + shared + mixes on FP8 | 1.0528x, -0.23 | 1.0017x, -0.07 | miss |
| T5 | every piece INT8 by INT8 | 1.1299x, -0.59 | 1.0097x, -0.15 | miss |
| T8 | T4 + six-bit dense (what `--speed-options on` gives the trellis file) | 1.0723x, -0.32 | 1.0197x, -0.19 | miss |
| N1 | NVFP4: dense + shared + mixes on FP8: **the NVFP4 default** | 1.0410x, -0.15 | 0.9973x, -0.08 | pass |
| N3 | NVFP4 per-token scale, reference kernels, against their static scale | not run | 1.0000x, +0.06 | no gain |

Absolute: trellis default 0.064455 (prompt) and 0.062645 (after); NVFP4 default 0.074552 and 0.053555. The NVFP4
reference kernels on their static scale print the MMA kernels' after-prompt line exactly in every domain (0.053700),
so N3 measures the scale alone. At ticket time, on #938's base, the per-token scale's prompt measure was 0.071540
against 0.071957 (-0.58%; English -5.8%, German -5.5%, chat +4.5%): the 4-bit activations, not their static scale,
make most of the NVFP4 prompt route's distance from its writing route. Domain outliers on the trellis default: Chinese
prompts 1.051x (-0.97 points), mmlu 1.025x. T2's 8,192-token prompts (1.0625x) and T7's code (1.088x) and Python
(1.133x) are where the dense piece's price shows.

**Guards** (at `36306d8c`, at that build's defaults: the W8A8 experts on, as #940 made them, and the mixes following
the dense route; the logs record the dense route alone):

- ADR 0056's speculative suite on Qwen4-35B-A3B (`flash_next_speculative_gpu`, 23 tests): 23 of 23 at those defaults
  (1,265 s), and 23 of 23 with the W8A8 experts plus the dense matrices, the shared expert and the mixes on FP8
  (`IGNIS_TEST_PREFILL_DENSE_ACTIVATIONS=fp8`, 1,254 s). The event that kept the W8A8 route off main on 2026-12-05
  (four lanes, lane 0, text index 32-33, a verify row picking 332 where plain decode picks 10) was the verify
  route's: the sparse attention set its split from the call's row count, so a 4-row plain call and an 8-row verify
  call summed attention past 64 keys in another order, and the f16 route drifted at the same rows (55 ulps, picks
  moved within 2-3 ulps). #831 and #838 had fixed it on main; the W8A8 branch had neither. The test support's
  near-tie rule now judges a pick on the prompt route the load chose.
- The reuse test (`qwen4_prompt_cuts_gpu`, `a_prompts_bits_do_not_depend_on_its_cuts`): passes with the dense route
  on BF16, FP8 and INT8 (`prefill_dense=bf16|fp8|int8` in its load lines), on BF16 and hq-e8-2b KV: 256-token spans,
  a reused prefix and a 64-token last chunk give 0 of 248,320 last logits different and 0 state bytes against the
  served cut on every route. A cut off the gated delta net's 64-token grid, a 5-token last chunk and a 1,029-token
  chunk differ on every route, BF16 included.
- `flash_next_writing_gpu::lanes_forced_through_verify_rounds_commit_the_text_every_round`: pass.

**Served first tokens, untraced** (seconds; the default set against #926's final, the speed options against the
default set):

| file, plan | build | 8,192 | 8,192, 4 at once | 65,536 | agent requests | short prompt | short request during the 65,536 read |
|---|---|--:|--:|--:|--:|--:|--:|
| trellis, 16 GB | #926's final | 0.627 | 1.651 | 4.382 | 2.837 | 0.095 | 0.394 |
| | default set | 0.543 (-13.3%) | 1.432 (-13.2%) | 3.563 (-18.7%) | 2.796 (-1.5%) | 0.089 (-6.4%) | 0.379 (same within 12.5%) |
| | speed options | 0.497 (-8.5%) | 1.320 (-7.9%) | 3.049 (-14.4%) | 2.791 (-0.2%) | 0.088 (same) | 0.222 (-41.4%) |
| trellis, whole card | #926's final | 0.538 | 1.338 | 4.144 | 1.779 | 0.039 | 0.154 |
| | default set | 0.431 (-19.8%) | 1.078 (-19.5%) | 3.296 (-20.5%) | 1.426 (-19.8%) | 0.032 (-19.8%) | 0.135 (-12.0%) |
| | speed options | 0.368 (-14.5%) | 0.930 (-13.7%) | 2.756 (-16.4%) | 1.203 (-15.7%) | 0.039 (+23.9%) | 0.129 (-4.9%) |
| NVFP4, whole card | #926's final | 0.431 | 1.092 | 3.283 | 1.443 | 0.035 | 0.152 |
| | default set | 0.335 (-22.2%) | 0.849 (-22.2%) | 2.494 (-24.0%) | 1.112 (-22.9%) | 0.031 (-8.9%) | 0.110 (same within 34.5%) |
| | speed options | 0.344 (+2.7%) | 0.874 (+2.9%) | 2.553 (+2.3%) | 1.136 (+2.2%) | 0.042 (+34.7%) | 0.140 (same within 27.6%) |
| NVFP4, 16 GB | #926's final | 0.907 | 2.616 | 5.291 | 6.361 | 0.211 | 0.670 |
| | default set | 0.911 (+0.4%) | 2.559 (-2.2%) | 5.035 (-4.8%) | 6.388 (+0.4%) | 0.208 (-1.4%) | 0.639 (-4.5%) |
| | speed options | 0.913 (+0.3%) | 2.614 (+2.1%) | 5.121 (+1.7%) | 6.401 (+0.2%) | 0.219 (+5.4%) | 0.671 (+4.9%) |

On the trellis file `--speed-options on` adds the dense matrices and the shared expert on FP8 and the six-bit dense
form; on the NVFP4 file, whose default already runs the dense matrices on FP8, the six-bit form alone, which costs
its long prompts 2-3% and a short prompt 35% on the whole card. A short request's longest wait between tokens during the 65,536 read:
0.185 to 0.161 s (trellis 16 GB), 0.154 to 0.132 s (trellis whole), 0.134 to 0.106 s (NVFP4 whole), 0.327 to
0.313 s (NVFP4 16 GB). The agent requests sent again with their prompts reused: 0.111-0.135 s, the same within the
starts' spread on every plan and build. The NVFP4 file against the trellis file on the whole card, both on their
default sets (two runs of one build): first token 22.3% sooner at 8,192 tokens, 24.3% at 65,536 and 22.0% on the
agent requests, writing -3.4% to +2.6%; before this spec's products the guide gave 15-18% sooner
([finding](2026-12-08-qwen4-35b-a3bs-nvfp4-file-served-on-the-rtx-5090-against-the-trellis-file.md)).

**Writing** (tokens a second, one request: code, JSON, conversation, prose; four at once at temperature 0 and 1; the
agent requests at temperature 0 and 1), the default set against #926's final: trellis 16 GB +2.8, +3.9, +2.2, -3.0;
+0.8, +0.5; -2.8, +3.7%. Trellis whole card +0.7, +2.4, +3.1, -0.9; +1.6, +1.3; -1.3, -2.2%. NVFP4 whole card -1.0,
-1.2, -0.6, -1.0; +1.2, +0.6; -0.1, -5.0%. NVFP4 16 GB +2.1, -2.1, -0.2, -1.2; -0.7, +3.5; +2.1, +8.3%. Writing runs
the same kernels in both builds; the answers differ (the prompt's bits moved), so these are other texts and their
drafts, not a kernel's cost. With the speed options, against the default set: writing alone +0.2% to +7.6% on every
plan, four at once -4.6% to +0.9%.

**The read, stage by stage: 65,536 tokens, cold, traced** (Nsight Systems; each instant split among the kernels at
work in it; #926's final, the default set, the speed options, ms). The FP8 dense products' GEMM
(`ignis_image::gemm_w8a8_kernel`) and their quantizers fall under the bench's "other kernels", which the dense row
below adds back:

| stage | trellis, 16 GB | trellis, whole card | NVFP4, whole card | NVFP4, 16 GB |
|---|--:|--:|--:|--:|
| experts | 1,256 / 602 / 600 | 1,190 / 569 / 579 | 380 / 402 / 400 | 431 / 431 / 430 |
| dense matrices and shared expert, with "other kernels" | 1,068 / 1,088 / 520 | 1,161 / 1,158 / 571 | 1,155 / 543 / 566 | 1,095 / 511 / 525 |
| hyper-connections | 622 / 427 / 429 | 617 / 401 / 400 | 614 / 396 / 396 | 632 / 440 / 439 |
| idle, waiting on the expert copies | 676 / 735 / 859 | 6 / 6 / 6 | 6 / 6 / 6 | 2,968 / 4,023 / 3,846 |
| idle, nothing in flight | 287 / 324 / 403 | 313 / 374 / 496 | 303 / 392 / 481 | 286 / 317 / 372 |
| **the read** | **4,805 / 4,086 / 3,729** | **4,104 / 3,319 / 2,841** | **3,267 / 2,537 / 2,639** | **6,372 / 6,673 / 6,564** |
| expert copies host to device | 29.4 / 30.1 / 30.3 GB | - | - | 69.8 / 75.4 / 73.0 GB |

At 65,536 tokens the FP8 dense route's "other kernels" are 418 ms on the NVFP4 file's whole card: the five dense
products' GEMM 365 ms in 3,520 launches, the shared expert's two tile shapes 41 and 22 ms, the two quantizers 21 and
19 ms. The other stages (router, indexer, sparse attend, the gated delta net, expert management) move by 15 ms or
less each between #926's final and the default set.

At about 254,000 tokens, traced only (the first token at the client under the profiler, s): trellis 16 GB 19.70 to
16.93 (-14.1%), 15.50 with the speed options; trellis whole card 17.56 to 14.49 (-17.5%), 12.59; NVFP4 whole card
14.30 to 11.40 (-20.3%), 11.87; NVFP4 16 GB 24.52 to 24.82 (+1.2%), 24.78. At 8,192 tokens traced: 828 to 792 and
766 ms, 733 to 527 and 533, 548 to 471 and 420, 1,180 to 1,189 and 1,231, in the same order.

The RTX 5060 Ti 16 GB projection (the bench's stage-class model: compute stages by their waves over 36 SMs at its
clock, memory stages at 448 GB/s, no L2 term; a projection, not a measurement) at 65,536 tokens: the trellis file
16.0 s on #926's final, 12.6 s on the default set, 9.1 s with the speed options; the NVFP4 file 12.7, 8.4 and 8.5 s.
At about 254,000 tokens: 65.6, 52.8 and 39.2 s; 53.6, 37.4 and 37.7 s.

**Room.** The default set leaves the KV pool as it was on both 16 GB plans (524,288 tokens) and within 0.2% on the
whole card (trellis 3,256,256 to 3,255,744 tokens; NVFP4 1,708,224 to 1,704,768, its FP8 scratch and shared
expert's workspace). The expert cache: trellis 16 GB 7.77 GB on both (7.75 GB with the speed options), NVFP4 16 GB
7.47 to 7.45 GB, whole card unchanged (12.13 GB, 18.12 GB). Host RAM pinned: unchanged (26.98 GB trellis, 32.98 GB
NVFP4 at 16 GB).

**Each piece's kernel time against its limit.** Limits on paper at a cold 65,536-token read on the RTX 5090 (838
TOPS dense INT8 and block-scaled FP8 at its rated clock, 1,792 GB/s), whichever of ops and bytes binds, the same at
the 16 GB plan and on the whole card (same SMs and chunk). Kernel times from each piece's timed sessions, the first
build to its first lever round to its second; the causes from the implementers' Nsight Compute captures as a separate
reviewer read them, shown the code and the captures, not the conclusions:

| piece | limit | measured | distance | cause | the reviewer |
|---|---|---|---|---|---|
| W8A8 experts, trellis (#940) | 214 ms (167 us a 2,048-row layer call: 300 MB of weights at bandwidth; ops 123 us) | 979, 611, 611 ms (765, 477, 477 us a call; the f16 route 1,233 ms); 528 ms at the 16 GB plan's 4,096 solo width against 157 ms | 2.9x | each warp decodes the trellis on the CUDA cores (58% of gate/up's instructions) and then runs its IMMA: tensor pipe 34-40%, issue 47-55%, no unit near peak; round 2 put one CTA over two items of an expert (decode -27 to -45%), but one CTA an SM then exposed its prologue and epilogue: no net gain, not shipped | the limit holds, but this design's own floor is above it: 435M warp instructions a layer take 266 us at full issue; outside our code only DRAM's 94% ceiling; warp-specialised decode (producer warps to shared memory, consumers on the IMMA) at most -27%, about 380 us a call |
| shared expert on FP8 (#941) | 19.7 ms (15.4 us a 2,048-row layer call; its fused bytes co-bind at about 14 us) | 82.7, 52.5, 44.9 ms (64.6, 41.0, 35.1 us a call; 8,192 rows 176.5 to 164.5 us) | 2.3x | fill: down's 256 CTAs on 340 slots, gate/up on 160 of 170 SMs (split-K would fill them and move bits); tensor pipe 52.6% and 35.8%; the two quantize passes about 6 us | fill and pipe rate supported; a mainloop gain is not evidenced on this shape; a 4-launch floor (8.3 us at 16 rows); x as codes from its producer saves at most its 3.2-6.4 us quantize pass, and needs a cross-CTA maximum in the mixes' up product |
| dense matrices INT8 by INT8, five + shared (#942, opt-in) | 216.5 ms (five 196.8, shared 19.7) | 350.7, 325.8, 325.8 ms (FP8 route about 423 ms, BF16 activations 1,100 ms) | 1.5x | the main loop at about 90% of the INT8 rate per clock (2.27K cycles a 256 x 128 x 64 stage against 2.05K); the epilogue 13-16% of a tile (a persistent schedule, round 2, did not move it); the last-wave split's slowest CTA about 25K cycles behind; the per-matrix INT8 quantize pass about 9% | the main loop's ~95% ceiling is outside; the epilogue is likely a store burst from tiles ending together (hypothesis); "bytes-bound by the fp32 output" is not supported (DRAM about 12%); the quantize fused into the RMSnorm and gated-norm producers at most -21 ms |
| mixes on FP8 (#943) | 53 ms (10.3 us a 1,024-row wave of both products; DRAM 12 ms) | 55.2, 41.2, 37.8 us a wave (a 2,048-token chunk's 80 mixes 17.2 ms on BF16 to 14.3, 12.1, 11.7 ms; about 174 ms less a 65,536-token read) | 3.7x | down: its 64 x 64 tile's re-reads and the last CTA's serial sum (about 19%); up: the act re-quantized by each of 21 CTAs (21.5% of its instructions) and an epilogue every instruction of which the bits pin; a 64 x 128 down tile ran slower | L2 traffic (about 34 MB, 6.5 us a wave) and up's pinned epilogue co-bind below the limit; up's 76% active SMs match its uneven column runs (3.05 of 4 tiles); down being L2-bound is not shown (the 64 x 128 build moved 20% fewer bytes and ran slower); half-width up runs about -2 us; down's 35% idle wants a capture first; a 10.9 us launch floor at 16 rows |
| NVFP4 per-token scale (#939) | - | the reference kernels only; the fast kernel not built | - | no quality gain on the final code (N3) | - |

The FP8 dense figure is the five products' 11.83 ms and the shared expert's 1.40 ms a 2,048-token chunk, 32 chunks;
the 458 ms the guide gave held the shared expert at its first build, 2.50 ms a chunk. The reviewer's verdict: the
limits hold; only #940 has a term above its limit (issue); nearly all the distance is in our code; outside it, DRAM's
94% streaming ceiling, the mma loop's ~95%, the launch floors, possibly the fill of 170 SMs. No piece met its
ticket's criterion that the distance left have a cause outside our code: each stopped at its time box.

**The NVFP4 file at the 16 GB plan, against the trellis file there** (both on their default sets, two runs of one
build on the RTX 5090 held to the budget): first token at 8,192 tokens 0.911 against 0.543 s (+68%), at 65,536
5.035 against 3.563 s (+41%), the agent requests 6.388 against 2.796 s; writing alone 157-180 against 290-391 tokens
a second (-40% to -55%), four at once 132 against 264 (-50%). The expert copies after #934's loan: 12.2 against
4.9 GB at 8,192 tokens, 75.4 against 30.1 GB at 65,536 (idle on them 4,023 against 735 ms), 258.9 against 103.3 GB
at 254,000; writing spends 80% of a token on copies against 59%. The expert cache 7.45 against 7.77 GB, host RAM
pinned 32.98 against 26.98 GB, the KV pool 524,288 tokens on both. Quality: the NVFP4 default's prompt KLD 1.157x
the trellis default's (0.074552 against 0.064455), after the prompt 0.855x (0.053555 against 0.062645); the
per-token scale recovers nothing of it on the final code. Projected onto the RTX 5060 Ti (its copies beside the
work at the card's link, no L2 term): 8.4 against 12.6 s at 65,536 tokens, the copies 4.8 against 1.9 s. Measured on a
real RTX 5060 Ti and RTX 5080 before this spec, the NVFP4 file wrote 23-27% slower alone with a first token between
9% sooner and 3% later ([finding](2026-12-09-qwen4-35b-a3bs-trellis-and-nvfp4-files-on-an-rtx-5070-and-an-rtx-5080.md)).

## Finding

Observed: the default set chosen from the measured legs is, on the trellis file on a card of compute capability 12,
the W8A8 experts and the mixes on FP8 (T6, 1.013x and 1.005x); on the trellis file below 12.0 the W8A8 experts
alone (T1, 1.005x and 0.999x; the mixes' FP8 needs the FP8 tensor cores and their INT8 form is measured only with
every piece INT8, 1.130x); on the NVFP4 file the dense matrices, the shared expert and the mixes on FP8 (N1, 1.041x
and 0.997x). The dense matrices with the shared expert on FP8 pass alone on the trellis file at the line (1.0495x,
8,192-token prompts 1.0625x) and every measured combination of them with the W8A8 experts misses (1.052x, 1.053x),
so on that file they stay a speed option, at 1.072x and 1.020x together with the six-bit form as the switch gives
them, for a cold 65,536-token first token 14-16% sooner than the default set. The INT8 format stays behind
`--model-prefill-dense-format int8` (1.130x with every piece INT8; 1.39 GB of copies, 0.34 GB more for the mixes) and
the per-token NVFP4 scale behind its measurement switches: no gain on the final code.

Observed: served against #926's final, the default set gets a cold 65,536-token first token 18.7% sooner on the
trellis file at the 16 GB plan (4.38 to 3.56 s), 20.5% on the whole card (4.14 to 3.30 s) and 24.0% on the NVFP4
file on the whole card (3.28 to 2.49 s); 8,192 tokens 13-22% sooner, the agent requests 20-23% sooner on the whole
card and 1.5% at the 16 GB plan. On the NVFP4 file at the 16 GB plan it is 4.8% sooner at 65,536
tokens and flat at 8,192: the copies bound that read, and the traced read is 4.7% longer (6,372 to 6,673 ms) as
75.4 GB of copies replace 69.8 GB and the idle wait on them grows from 2,968 to 4,023 ms. Writing is within -5% and
+8% everywhere, other texts on the same writing kernels.

Observed: each piece is 1.5x to 3.7x from its limit, and the cause each implementer and the reviewer name is in our
code's design (decode serial with the MMA, tile fill on 170 SMs, the epilogue, re-quantization) except DRAM's and the
mma loop's ceilings and the launch floors.

Inferred: the NVFP4 file at the 16 GB plan gains little because the copies bound its read; on a card with a faster
link than this host's PCIe Gen 3, or on the projection's 36 SMs, its compute savings would show more. The NVFP4
prompt route's distance from its writing route is the 4-bit activations', since the per-token scale did not move it.

## Implications

- The speed options page lists the default set per file and card, what each piece costs and gains, and the served
  figures above; its FP8 dense figure is about 423 ms, not 458 ms.
- The NVFP4 file as the default on a 16 GB Blackwell card is the owner's decision; the numbers for it are the
  paragraph above.
- This finding supersedes the 2026-12-05 finding on the routed experts in prefill: the W8A8 route is on main and on
  by default on the trellis file, and the two ADR 0056 failures that held it off were the verify route's, fixed.
- A short prompt's first token pays the six-bit form's widening under the speed options (+24% trellis, +35% NVFP4 on
  the whole card), as at 0.11.3.

## Limits and unknowns

- The KLD legs and the guards ran before the levers and the default-set commits; that the shipped build keeps their
  bits rests on each lever's byte-for-byte test, not on a second KLD run.
- Not run (owed to the owner's verification): ADR 0056's suite with the INT8 form and with the NVFP4 file's FP8 set,
  the reuse test at a 65,536-token prompt plus a remainder, the sm_86 SASS check, the GPU profile tier.
- No RTX 30 or RTX 40 card ran any piece: the INT8 form's quality there, the W8A8 route's speed there and the INT8
  split's constants (fitted on 170 SMs) are unmeasured.
- 254,000 tokens is a traced read only. The 16 GB plan is the RTX 5090 held to a budget on a PCIe Gen 3 host; the
  RTX 5060 Ti figures are a stage-class projection with no L2 term, which on the NVFP4 file disagrees with the real
  card's earlier measurement.
- Why the NVFP4 file's copies grew 8% at 65,536 tokens on the 16 GB plan is not attributed (its expert cache is 14 MB
  smaller; the routing follows the prompt's moved bits: unmeasured).
- "Idle, nothing in flight" grew 31-89 ms at 65,536 tokens with the default set and 86-183 ms with the speed
  options (more launches; not attributed).
- The short request during the 65,536 read spreads 12-35% between starts; those cells say little.
- Between runs: #926's final build read a cold 65,536-token prompt at the 16 GB plan in 4.445 s in #926's run and in
  4.382 s in this one, 8,192 tokens in 0.631 and 0.627 s; on the whole card 4.136 and 4.144 s, 0.530 and 0.538 s.
  Comparisons across this finding's runs (the two files against each other) carry that 1-2%.
- The six-bit form's own share under the speed options on the trellis file was not run apart.

## Follow-ups

- Each piece's next lever, from the reviewer's bounds: warp-specialised trellis decode for the W8A8 experts (at most
  -27%); x as FP8 codes from its producer for the shared expert (at most 3-6 us a call); the INT8 quantize fused into
  the RMSnorm and gated-norm producers (at most -21 ms a 65,536-token read); even-width up runs for the mixes (about
  -2 us a wave) and a capture of down's idle time.
- The bench's stage table groups the FP8 dense GEMM and its quantizers under the dense stage.
- The owner's decision on the NVFP4 file at 16 GB, and the verification legs above.
