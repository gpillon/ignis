# Qwen4-35B-A3B's prompt read after spec #926: 22-25% sooner at a 16 GB card's plan and 9-11% on a 12 GB card's plan and on the whole RTX 5090, every stage's limit named, and the distance left is in our code at all four

- Kind: experiment
- Status: current
- Observed: 2026-12-10
- Last verified: 2026-12-10
- Scope: Qwen4-35B-A3B's trellis file (`qwen4_35b_a3b.ignis`, MTP head, hq-e8-2b) served on the RTX 5090, main
  (`c8b221bc`) against 926-integration's code-final build (`4c1530a2`, plus comment-only kernel edits), the 16 GB and
  12 GB plans simulated by a VRAM budget; the RTX 5060 Ti numbers are projections
- Topic: prefill
- Related: https://github.com/gpillon/ignis/issues/926, https://github.com/gpillon/ignis/issues/936,
  [ADR 0113](../adr/0113-a-solo-read-borrows-the-scratch-its-width-adds-from-the-expert-caches-lru-and-gives-it-back.md),
  [the 12 and 16 GB budgets](2026-12-09-qwen4-35b-a3b-on-12-and-16-gb-budgets-on-the-rtx-5090.md)
- Superseded by: none
- Summary: On the RTX 5090 at a 16 GB plan Qwen4-35B-A3B's cold 65,536-token first token went 5.70 to 4.45 s (-21.9%), 12 GB plan -9.2%, whole card -11.1%; every stage sits 1.6-4.3x off its limit, in our code; KLD passes #866's rule.

## Question

What does spec #926's prompt-read work (router, indexer and sparse attend on tensor cores or a cheaper gather, the
gated delta net's prefill, the solo read's loan and the `auto` solo width) change in a served Qwen4-35B-A3B, stage by
stage, at a 16 GB card's plan, a 12 GB card's and the whole card? How far is each stage from its limit, and why?

## Evidence

Every number below comes from one scripted run, `ignis-bench qwen4-compare` under the GPU lock, on the RTX 5090
(170 SMs, sm_120, PCIe Gen 3 host), the artifact above, the 6 recorded agent requests, MTP at 2 drafts, each build
started twice in mirrored order. The candidate ran `--model-prefill-chunk-solo auto` (the bench pins both builds'
solo width otherwise) and a third way with `--speed-options on`. The two simulated plans are **the RTX 5090 held to
a VRAM budget**, not those cards: 16 GB is the RTX 5060 Ti 16 GB's under Linux less its CUDA context plus this host's
(`rtx-16gb`, 262,144 tokens, 4 lanes, chunk 2,048); 12 GB is 11.81 GB less the same context allowance (`rtx-12gb`,
4 lanes, chunk 4,096); the whole card is `rtx5090`, 8 lanes, chunk 2,048. Raw tables, the exact commands and the
logs are in the clone's untracked `.scratch/926/final/` (`COMMANDS.md`, `bench-<plan>/tables.md`).

**Served first tokens, untraced** (seconds, candidate against main; the speed options, candidate with
`--speed-options on`):

| plan | 8,192 tokens | 65,536 tokens | agent requests | short request during the 65,536 read |
|---|--:|--:|--:|--:|
| 16 GB, main | 0.817 | 5.695 | 4.577 | 0.307 |
| 16 GB, candidate | 0.631 (-22.7%) | 4.445 (-21.9%) | 2.860 (-37.5%) | 0.403 (+31%) |
| 16 GB, speed options | 0.581 | 3.934 | 2.840 | 0.257 |
| 12 GB, main | 0.776 | 5.505 | 4.021 | 0.427 |
| 12 GB, candidate | 0.720 (-7.2%) | 5.001 (-9.2%) | 4.025 (0%) | 0.366 (-14%) |
| 12 GB, speed options | 0.685 | 4.604 | 4.039 | 0.567 (+55% on the candidate) |
| whole card, main | 0.573 | 4.651 | 1.960 | 0.108 |
| whole card, candidate | 0.530 (-7.5%) | 4.136 (-11.1%) | 1.779 (-9.2%) | 0.156 (+45%, starts 9-15% apart) |
| whole card, speed options | 0.475 | 3.608 | 1.570 | 0.135 |

Writing: at one request and at four at once the candidate is within -3.3% to +1.5% of main on every plan, the
spread of the starts included (16 GB: code -1.5%, JSON -3.3%, four at once +0.5% and -0.1%; 12 GB: -1.1% to +1.4%,
four at once +0.5% and -0.2%; whole card: -0.9% to +1.0%, four at once -0.8% and -1.9%). The agent requests' writing
rate is 0.8-4.3% slower on the 16 GB and 12 GB plans (-0.8/-3.5% and -2.3/-4.3% at temperature 0/1) and +1.5/+2.6%
on the whole card. A short request's longest wait between tokens during the 65,536 read: 0.211 to 0.189 s (16 GB),
0.392 to 0.360 s (12 GB), 0.150 to 0.158 s (whole card). Agent requests sent again with their prompts reused:
unchanged within the spread (0.107-0.132 s) except the speed options at 16 GB, 0.107 to 0.606 s (+468%), and a
short prompt's first token under them at 12 GB (+7%) and the whole card (+32%): the speed options cost those.

**The stage table, 16 GB plan, 65,536 tokens, cold, traced** (Nsight Systems; the read's ms, each instant split
among the kernels at work in it; the traced read is longer than the served one):

| stage | main | candidate |
|---|--:|--:|
| router | 202 | 41 |
| attention: QSA indexer | 249 | 97 |
| attention: QSA sparse attend | 641 | 442 |
| GDN prefill | 194 | 122 |
| GDN layers | 58 | 71 |
| dense matrices in FP8 | 1,169 | 1,075 |
| experts | 1,297 | 1,247 |
| hyper-connections | 623 | 619 |
| expert management | 127 | 82 |
| idle, waiting on the expert copies | 1,396 | 679 |
| idle, nothing in flight | 378 | 289 |
| **the read** | **6,380** | **4,809** |
| expert copies host to device | 50.6 GB | 29.4 GB |

The same read on the other plans, main to candidate to speed options: 16 GB at 8,192 tokens 838, 662, 607 ms; at
254,000 tokens 26,714, 20,945, 18,075 ms. 12 GB at 8,192 927, 921, 856 ms; at 65,536 5,792, 5,322, 5,147 ms; at
254,000 24,365, 21,151, 20,028 ms. Whole card at 8,192 731, 712, 555 ms; at 65,536 4,625, 4,098, 3,652 ms; at
254,000 20,908, 17,095, 15,311 ms. The candidate's saving at the 16 GB plan is a smaller bill for copies (29.4 against 50.6 GB
at 65,536) and for the idle wait on them (1,396 to 679 ms), from the wider solo read, and the kernel stages: the
router (-161 ms), the indexer (-152), the sparse attend (-199) and the GDN prefill (-72). The speed options' extra
stage, `ignis_image::gemm_w8a8_kernel` (374 ms at 65,536, 16 GB), lands under "other kernels": a grouping gap in the
bench, not a new cost. Where each kernel is named: the router runs `router_logits_mma_kernel<64,128>` and `<32,32>`,
the indexer `score_mma_kernel`, the GDN prefill `gdn_prefill_prepare_kernel<1>` and
`gdn_prefill_recurrence_kernel<4>` on all three plans; `PromptForm::Pairs` is not the default.

**The RTX 5060 Ti 16 GB projection** (each stage by its class: compute stages by their grid's waves over the card's
36 SMs at its clock, memory stages at its bandwidth; a projection, not a measurement): the cold read at 65,536
tokens 18.7 s on main, 16.0 s on the candidate, 13.6 s with the speed options; at 254,000 tokens 85.0, 71.3 and
55.6 s; at 8,192 tokens 2.21, 2.02 and 1.60 s. The projection is a stage-class model with no L2 term: the indexer's
and the sparse attend's rows below say where it is optimistic.

**The solo read's loan** (ADR 0113): under `rtx-16gb` the load logs `solo_loan on`, `auto` taking 4,096, 302,794,752
bytes lent from the expert cache's LRU and 0 from the KV pages; under `rtx-12gb` the loan is off and `auto` stays at
its 4,096-token chunk (the bound there is 100); on the whole card it is off and `auto` is 2,048 (every expert fits).
On `rtx5090` at 15 GiB the loan is 1.12 GB between 2,048 and 8,192, and the cache a load plans is within 3.7 MB of a
load at the chunk (10,395,640,336 against 10,391,904,784 bytes, 9,237,842,192 on main). The loan costs about 1 ms
(RTX 5090) to 4 ms (RTX 5060 Ti, projected) per solo read on paper.

**Quality** (`qwen4_kld --kv hq-e8-2b`, the 14 GiB cache; the old path is the four switches off:
`IGNIS_ROUTER_MMA=0 IGNIS_FN_INDEXER_MMA=0 IGNIS_GDN_PREFILL=vendored IGNIS_SOLO_LOAN=0`). Mean KLD / top-1 agreement
in percent, the candidate against the old path (or main), and the ratio:

| leg | candidate | old path | ratio |
|---|--:|--:|--:|
| trellis, prompt, 2,048 | 0.063607 / 90.553 | 0.063446 / 90.626 | 1.0025, -0.073 pt |
| trellis, prompt, chunk 4,096 | identical to 2,048 (the cuts fall on the 64-token grid) | | |
| trellis, after prompt, 4 lanes | 0.062315 / 90.977 | 0.061930 / 91.013 | 1.0062, -0.036 pt |
| NVFP4, prompt | 0.071619 / 89.868 | 0.071957 / 89.874 | 0.9953 |
| NVFP4, after prompt | 0.053700 / 91.450 | 0.054186 / 91.399 | 0.9910 |

All seven legs pass [#866](https://github.com/gpillon/ignis/issues/866)'s rule, so no attribution leg ran. The old
path's prompt leg reproduces main's 2026-12-07 reading (0.063446), so the switches took. Domain outliers, not gates:
NVFP4 chat 1.058 and 1.057; trellis after-prompt Python 1.038, Japanese -0.66 pt and prose -0.64 pt (2-4K positions).
The retired G1 gate for the trellis file moved from 0.9902 to 0.9706 (101 to 99 of 102).

**Each stage's limit and the distance left.** Limits are on paper, for the right way on this card: the tensor
pipe's measured BF16 rate (251.7 TFLOPS), memory and link bandwidth, whichever binds. A separate reviewer, shown the
code and the captures but not the conclusions, read each stage against its limit; the distance is in our code for all
four. It also found `full_rate.h`'s premise wrong: the captures show FP32-accumulate HMMA at about half the
FP16-accumulate rate on sm_120 as well, so the comment now says the 32-bit accumulator is not full rate on 12.0
either; the gating is unchanged.

| stage | limit | measured | distance and cause | levers |
|---|---|---|---|---|
| router (+ lookahead), tensor cores | 21.6 ms at the 16 GB plan, 10.9 ms whole, 65,536 tokens | 44.5 ms (16 GB), 23.6 ms (whole) kernel sums, from 180.8 and 93.6 on the FP32 chain: 2.2x the limit | the 64x64 tiles give 128 CTAs at 2,048 and 4,096 rows, 256 at 8,192, one per SM: 75% of the card; within them 67-77% of the tile floor; a lone CTA per SM (ncu: tensor pipe throttle 35%, 1 warp per scheduler) | work units sized from the SM count (stream-K; bits depend on the card, so a KLD), up to 25%; the router and the lookahead as one 512-column launch (unmeasured) |
| indexer, `score_mma` | 21.8 ms at 65,536 tokens (1.34 ms at 16K, 328 ms at 254K) | 44.0 ms (199 before): 2.0x; 1.64x at 254K, 3.4x at 16K | tensor pipe 58% of elapsed: 60% HMMA, 10.5% prologue (64 KiB of Q per CTA, 13-stage spans from a 256-row wave), 8% the page table loaded after a barrier; grid efficiency 0.91 at 64K, 0.75 at 16K; about 4.5 us fixed per wave launch | page ids a stage early (up to 8%); a wave sized from the card's L2 (up to 10.5%); on 36 SMs at 254K the wave's scores (65 MB) overflow the 32 MB L2 and the projection has no term for it |
| sparse attend, prompt | 0.27-0.33 ms for a 2,048-row call ending at 65,536 tokens (0.55 ms own MMA floor of the per-row form, which pads 8 heads to 16) | 1.43 ms from 1.90-1.94 ms (-25%, same bits, rows gathered through L1): 4.3x | each key gathered about 64 times (8.6 GB a call, L2-bandwidth bound at 85% of peak, L1 hit 0.4%, 38.5M bank conflicts); 8 neighbouring rows list 2.7 rows' distinct blocks. `PromptForm::Pairs` moves 23% fewer bytes for 12% less time but moves bits (opt-in, `IGNIS_FN_PROMPT_PAIRS=1`) | a wider union of rows (moves bits); on 36 SMs each chunk re-decodes every far row to BF16, about 22 GB per 64K read, growing with the square of the length, about 49 ms at 448 GB/s |
| GDN prefill | 28-30 ms at 65,536 tokens (the scan is inherent) | 124-128 ms (vendored 208-257): 4.2x | the recurrence is about 3/4 of it: 64 CTAs and 256 warps on a card with 680 scheduler slots, 106 SMs idle, one dependent chain per 32-token chunk, 1,472 instructions per warp per chunk of which 108 HMMA; the prepare kernel solves on 2 of 8 warps and is latency-bound (20% occupancy); bytes do not bind (DRAM 18%) but the limit omits a ~25 KB per token round trip | the 16x128 state slice over 2 warps; the S.Q^T product and the output off the chain: up to about 60% of the recurrence (MMA floor 1,728 of 4,400 cycles per chunk) |

The GDN row is the 27B's design parallelism applied to Qwen4's shape; its 5060 Ti projected limit is 111-118 ms.

## Finding

Observed: at the 16 GB plan the cold first token at 65,536 tokens is 21.9% sooner (5.695 to 4.445 s) and the agent
requests 37.5% sooner (4.577 to 2.860 s), with writing within 3.5% of main; at the 12 GB plan 9.2% sooner at
65,536 and unchanged on agent requests; on the whole card 11.1% sooner and agent requests 9.2% sooner. At the 16 GB
plan the traced read's 1,571 ms saving is 717 ms less idle on copies (copies 50.6 to 29.4 GB, the wider solo read) and
584 ms the four stages' kernels (router 5x, indexer 2.6x, sparse attend 1.45x, GDN prefill 1.6x), the rest in expert
management and idle time. A short request arriving
during a 65,536-token read at the 16 GB plan waited 0.403 s against 0.307 s (+31%), well inside the
`model.prefill_chunk_solo_wait` default of 200% that ticket #935 chose provisionally; its longest gap between tokens
fell from 0.211 to 0.189 s. The seven KLD legs pass.

Observed: every stage is 1.6x to 4.3x from its limit and in each case the cause is in our code (tile counts and
waves, a lone CTA per SM, per-row gathers, a serial chain), not in the card.

Inferred: the 5060 Ti figures follow from the stage-class model, which is optimistic for the indexer and the sparse
attend at 254,000 tokens (no L2 term). The router's, indexer's and sparse attend's remaining levers each need a
card-aware work unit; the sparse attend's and the router's also move bits and need their own KLD.

## Implications

- The guide's first-token figures for a 16 GB and a 12 GB card come from this table, labelled as measured on the
  RTX 5090 at the class's plan.
- `model.prefill_chunk_solo_wait` = 200 holds with a served reading: at the 16 GB plan a short request's first token
  during the 65,536-token read is +31% on main's (0.307 to 0.403 s), its longest gap fell. The 12 GB class stays at 100 because 8,192's wait there was not measured.
- Each row of the distance table is the next ticket's start; none was taken under #926's one-fix sizing.
- A reader comparing the speed options both ways should read the agent requests sent again (+468% at 16 GB): the
  option is not free on the first token of a reused prompt.

## Limits and unknowns

- Not run, by the owner's decision (the card goes to the next spec): every Qwen3.8-Flash-Next leg except one
  first-token sample (one launch, 3 samples: 8,192 tokens 2,013 to 1,992 ms, 65,536 tokens 16,288 to 16,246 ms,
  main against the final build: no slowdown); its `IGNIS_GDN_PREFILL=ours` arm, both its KLD runs and
  `flash_next_rope_logits_gpu` were not run, so Flash-Next's GDN default stays the vendored route and its indexer
  route (which moves bits on prompts over 2,051 tokens) is unmeasured.
- The loan's KV-pages leg was not built: a page is cut over 44+ planes in pieces of about 29 MB against wide buffers
  of 134 MB and more; it takes a piecewise scratch or a remap of the pool. The loan comes from the LRU alone.
- The Pairs form's KLD was not run (it is opt-in); the loan's own KLD leg was not run (`qwen4_kld` does not read
  `IGNIS_SOLO_LOAN`); 254,000 tokens is a traced read only.
- The 12 GB plan's CUDA context is the RTX 5060 Ti's (the 5070's was never recorded) and its budget is 11.81 GB; a
  real 12 GB card's numbers may differ. The 16 GB and 12 GB plans run on the RTX 5090's 170 SMs and PCIe Gen 3 x16:
  copies and compute shift on the real cards, which the projection models only per stage class.
- The short request's first token spreads 9-25% with its place in the chunk (whole-card starts 9-15% apart), so the
  +45% there is inside what that cell can say.
- The sm_8x forms were not compiled or timed; GeForce RTX 30 and 40 cards take the FP16/BF16 forms with FP32
  accumulate, at the half rate the reviewer measured on sm_120.

## Follow-ups

- The levers in the distance table, one ticket per stage, each with its limit first.
- The loan's KV-pages leg, and the loan's cost per wide span (take and return, unmeasured).
- A ticket for the Flash-Next legs above, when the card is free.
