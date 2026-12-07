# Qwen4-35B-A3B's written token and long prompt, stage by stage, on the 0.11.3 beta, on the RTX 5090

- Kind: experiment
- Status: current
- Observed: 2026-12-07
- Last verified: 2026-12-07
- Scope: Flash-Next program on Qwen4-35B-A3B: the written token (no drafting, the MTP head, DFlash2), a drafted round,
  a prompt's 2,048-token chunks, and the decode kernels' knock-outs
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/867, https://github.com/gpillon/ignis/issues/866,
  https://github.com/gpillon/ignis/issues/839, https://github.com/gpillon/ignis/issues/811,
  [prompt sparse attention](2026-12-06-qwen4-35b-a3bs-prompt-sparse-attention-waits-on-its-gathers.md)
- Superseded by: none
- Summary: RTX 5090, Qwen4-35B-A3B, 0.11.3 beta: writing within 2% of #839 (3.276/2.230/1.911 ms a token off/MTP/DFlash2); a 65,536-token prompt's GPU time: dense FP8 23%, experts 23%, hyper-connections 17%, idle 10%

## Question

#866 starts from a measurement. On the 0.11.3 beta (`a7380f33`), where do a written token and a long prompt's first
token spend their time, stage by stage and against the card's ceiling? Which of #839's figures, taken on `7628e226`
before #838's verify rows and #837's prompt kernels landed, still hold? And what do the decode knock-outs that #839
planned but never ran (launch floor, hyper-connections fused and unfused, FP8 GEMV shapes) say about the stages that
#873 to #881 target?

## Evidence

**Build and card time.** The server was built at `a7380f33` with `make build CUDA=1`, sha256 `bc676aae7a5a…`. The
artifact was `qwen4_35b_a3b_trellis_3p0-v2.ninfer` with its MTP head and DFlash2 pack. Every run used #811's flags:
profile `rtx5090`, a 262,144-token context, hq-e8-2b KV, chunks of 2,048 and an empty `--config`. Writing was greedy,
512 tokens a request. The whole n-gram table was in RAM (11.52 GB) and every expert was resident, with 0 expert-cache
misses in every cell. The runs used two stretches under `make gpu-run` with the host's builds held off:
01:56:54-02:31:16Z and 02:32:02-02:33:54Z. One timed MTP start and its rerun were void because a compiler ran on the
host. A third clean MTP start replaced them in the second stretch. The raw outputs are in `.scratch/867/h1/`.

**Methods.**
- **Served time.** Nine timed starts in mirrored order (off/MTP/DFlash2/DFlash2/MTP/off/off/MTP/DFlash2), read from
  the server's own GPU clock (`IGNIS_ROUND_TIMING=1`). They used #839's driver, requests and phases (12 requests
  alone, then 2 × 4 at once), so every figure compares one to one with #839's.
- **#811's command.**
  `ignis-bench qwen4-compare --baseline <exe> --drafting off,mtp,dflash2 --starts 3 --samples 3 --at-once 4 --agent-requests 6 --long-tokens 8192 --longest-tokens 65536 --no-kernels`,
  with `bench/traces/reuse-191-trace.jsonl`. No start was void.
- **Shares by stage.** One node trace per arm and one prompt trace:
  `nsys profile --trace=cuda --cuda-graph-trace=node`, CSVs kept and captures deleted. Each instant is split between
  the stages at work and scaled to the served clock (#811's rule).
  - MTP is traced with `--spec-draft-column-cost 0` (two drafts every round), because the node trace stalls on the
    adaptive chain's conditional nodes.
  - The prompt trace is one 8,192-token and one 65,536-token request under MTP. The prompt route is the same for every
    arm apart from the MTP head's prompt pass, which is 0.1%.
  - In the prompt, `fn_linear`'s FP8 GEMM also runs the hyper-connections' `mix_down`/`mix_up` (`hc.cu`'s prefill
    route) and the MTP head's input projections. Those launches are filed with the stage of the kernel launched just
    before them.
- **Knock-outs.** These are the kernel benches at `a7380f33`, three runs each, medians. The launch floor is #839's
  scratch microbenchmark (`.scratch/867/mb/skel.cu`): chains of 800 dependent launches. The others are
  `ignis_kernel_flash_next_hc_qwen4_bench` (fused, and `--fused 0 --fold 0`), `ignis_kernel_fp8_decode_bench
  qwen4-35b-a3b 1|3|8 20`, `ignis_kernel_moe_bench_qwen4 --decode-only --tokens 1,3,8`, and
  `ignis_kernel_flash_next_layers_bench`, run once.
- **Ceilings** are #839's: time at peak = bytes / 1,792 GB/s at 1-8 rows, or operations / 209.5 TFLOPS (BF16 MMA,
  FP32 accumulate) where the operations dominate, as at 2,048 rows. Lost = Measured - time at peak. Lost is a ceiling,
  not a saving.

**Served writing, GPU ms a token, three starts each (measured again):**

| | one request | spread | #839 | four at once | spread | #839 |
|---|--:|--:|--:|--:|--:|--:|
| no drafting | 3.276 | 0.1% | 3.284 | 1.282 | 0.3% | 1.278 |
| MTP head | 2.230 | 0.1% | 2.224 | 1.131 | 1.1% | 1.110 |
| DFlash2 | 1.911 | 0.1% | 1.909 | 1.196 | 0.2% | 1.212 |

A request alone commits 2.16 tokens a round under MTP and 3.04 under DFlash2. The mean distinct experts a layer, D,
is 8.2 / 15.8 / 23.0 at one request and 30.1 / 43.3 / 43.8 at four. #811's command gives, in tok/s:

| | writing code | prose | four at once | agent requests |
|---|--:|--:|--:|--:|
| no drafting | 300.2 | 302.7 | 770.3 | 283.8 |
| MTP head | 511.8 | 372.9 | 873.8 | 443.7 |
| DFlash2 | 802.4 | 356.3 | 812.8 | 387.0 |

**Where a written token goes, ms a token: Measured / Lost.** The MTP and DFlash2 shares were measured again. No
drafting reuses #839's trace shares, and they hold: its served time moved by -0.3% and +0.3%, and neither #838 nor #837
changed a kernel of a plain one-row or four-lane step (they changed verify passes and the prompt). The bytes, peaks and
drafter sizes are #839's, for the same artifact and card. The four-request cells are one full pass, scaled by their
arm. The full tables are `.scratch/867/h1/ceil-867.md`.

| stage | off, 1 | off, 4 | MTP, 1 | MTP, 4 | DFlash2, 1 | DFlash2, 4 |
|---|--:|--:|--:|--:|--:|--:|
| dense FP8 matrices | 1.297 / +0.207 | 0.403 / +0.130 | 0.679 / +0.177 | 0.242 / +0.092 | 0.542 / +0.185 | 0.257 / +0.104 |
| routed experts | 0.583 / +0.335 | 0.352 / +0.125 | 0.450 / +0.230 | 0.263 / +0.083 | 0.405 / +0.177 | 0.277 / +0.091 |
| hyper-connections | 0.480 / +0.285 | 0.206 / +0.156 | 0.343 / +0.252 | 0.155 / +0.127 | 0.316 / +0.250 | 0.165 / +0.136 |
| experts: which are on the card | 0.386 / +0.386 | 0.100 / +0.100 | 0.184 / +0.184 | 0.061 / +0.061 | 0.135 / +0.135 | 0.063 / +0.063 |
| attention | 0.197 / +0.196 | 0.057 / +0.056 | 0.109 / +0.108 | 0.091 / +0.091 | 0.085 / +0.084 | 0.095 / +0.094 |
| drafter | | | 0.227 / +0.119 | 0.054 / +0.031 | 0.204 / +0.156 | 0.088 / +0.067 |
| GDN layers | 0.137 / +0.066 | 0.039 / -0.031 | 0.081 / +0.065 | 0.051 / +0.031 | 0.094 / +0.083 | 0.053 / +0.033 |
| router | 0.096 / +0.073 | 0.031 / +0.025 | 0.054 / +0.043 | 0.026 / +0.023 | 0.048 / +0.040 | 0.027 / +0.024 |
| KV cache, commit, other | 0.101 / +0.099 | 0.038 / +0.036 | 0.103 / +0.068 | 0.071 / +0.029 | 0.083 / +0.056 | 0.073 / +0.030 |
| all | 3.276 / +1.646 | 1.225 / +0.596 | 2.230 / +1.245 | 1.014 / +0.568 | 1.911 / +1.164 | 1.097 / +0.642 |

**A drafted round's cost over a plain step (3.269 ms), one request, ms a round (measured again; #839's in
brackets).** The plain step's split is #839's, and it holds for the reason above. The script is
`.scratch/867/extra2.py`.

| | MTP head | DFlash2 |
|---|--:|--:|
| round, served | 4.826 (4.822) | 5.805 (5.778) |
| extra over a plain step | +1.557 (+1.545) | +2.536 (+2.501) |
| verify columns: routed experts | +0.392 (+0.393) | +0.648 (+0.638) |
| verify columns: hyper-connections | +0.263 (+0.263) | +0.480 (+0.470) |
| verify columns: dense FP8 | +0.175 (+0.166) | +0.353 (+0.347) |
| verify columns: GDN layers | +0.038 (+0.037) | +0.150 (+0.144) |
| verify columns: attention, KV read and encode | +0.080 (+0.078) | +0.120 (+0.118) |
| verify columns: router, residency, other | +0.041 (+0.039) | +0.087 (+0.085) |
| verify columns, all | +0.990 (+0.976) | +1.836 (+1.802) |
| drafter: its own layers / vocabulary head / inputs | +0.268 / +0.223 / +0.015 | +0.470 / +0.151 / +0.009 |
| drafter, all | +0.506 (+0.505) | +0.630 (+0.630) |
| commit: GDN state fold, restores | +0.061 (+0.064) | +0.070 (+0.070) |

**First token (measured again).** Each arm had 3 starts of 3 samples; the spread is in brackets.

| | no drafting | MTP head | DFlash2 |
|---|--:|--:|--:|
| 8,192 tokens, one request, s | 0.645 (0.3%) | 0.643 (0.9%) | 0.652 (0.9%) |
| 8,192 tokens, four at once, s | 1.632 (0.4%) | 1.641 (0.8%) | 1.649 (1.5%) |
| 65,536 tokens, one request, s | 5.159 (0.3%) | 5.178 (0.3%) | 5.193 (0.5%) |

On the GPU clock, the 8,192 tokens take 614 ms and the 65,536 tokens 5,024 ms (MTP's medians, the trace's arm). That
is 75.0 and 76.7 µs a token. Of the 8,192-token request's 650 ms from outside, the command's own budget gives 619 ms to
GPU work, 16 ms to the CPU's work between rounds, 12 ms to the request's way in and 10 ms to n-gram rows.

**The prompt by stage, ms of GPU clock (measured again).** Trace splits are scaled to the served clock: 8,192 tokens
x0.964, 65,536 tokens x0.980. The "chunk" columns are one 2,048-token chunk: the mean of the 8,192-token prompt's
second to fourth chunks, and the 65,536-token prompt's last full chunk. The script is `.scratch/867/chunks.py`.

| stage | 8,192 tokens | 65,536 tokens | a chunk at 2-8K | a chunk at 63.5K |
|---|--:|--:|--:|--:|
| dense FP8 matrices | 145.6 (24%) | 1,165.6 (23%) | 36.1 | 37.2 |
| routed experts | 142.4 (23%) | 1,152.5 (23%) | 35.0 | 36.4 |
| hyper-connections | 106.9 (17%) | 863.2 (17%) | 26.6 | 27.1 |
| attention: sparse attend | 56.9 (9%) | 606.5 (12%) | 18.8 | 20.4 |
| attention: indexer | 5.8 (1%) | 235.5 (5%) | 1.9 | 13.7 |
| GDN layers | 30.0 (5%) | 236.9 (5%) | 7.5 | 8.3 |
| router | 21.3 (3%) | 172.6 (3%) | 5.2 | 5.4 |
| other (residency, KV encode, QSA other, MTP head's pass, rest) | 13.6 (2%) | 85.1 (2%) | 2.5 | 2.5 |
| the card idle between kernels | 91.7 (15%) | 506.0 (10%) | 18.2 | 15.6 |
| all | 614.1 | 5,023.8 | 151.9 | 166.8 |

The idle row has two caveats. Each prompt's last small call, which reads the few rows past the last full chunk, adds
about 23 ms of idle that is not a chunk's. The trace also runs 2-3.5% above the served clock, and that overhead sits
in the gaps. Read as the served clock minus the trace's busy time, a chunk is idle 12.6-13.3 ms (8-9%) rather than
15.6-18.2 ms (9-12%).

**The 63.5K chunk against its ceiling.**
- **Dense FP8, 37.2 ms.** 1,423 M weights (head excluded) × 2,048 rows on BF16 MMA take 27.8 ms at the peak: 75% is
  reached, and the chunk loses about 9 ms.
- **Hyper-connections, 27.1 ms.**
  - Their two GEMMs a read take 14.5 ms against 6.6 ms at the MMA peak. `mix_down` runs on 128 CTAs at about 56 µs a
    launch, `mix_up` on 512 CTAs at 32 µs.
  - Their elementwise kernels (norm, activation, reduce, inject) take 12.7 ms, close to their activations' bytes
    (`hc_inject` reaches about 56%).
  - Lost by #839's rule (operations floor): about 20 ms. Counting the activations' bytes as the floor: about 10 ms.
- **Sparse attend, 20.4 ms.** It stands at its L2 rate (the [prompt sparse attention
  finding](2026-12-06-qwen4-35b-a3bs-prompt-sparse-attention-waits-on-its-gathers.md): reused, and it holds because
  `a7380f33` runs that finding's Staged walk unchanged).
- **The indexer** is the only stage that grows with the context, from 1.9 to 13.7 ms a chunk. Its ceiling is not
  computed here.
- **Router, 5.4 ms**, against about 0.8 ms of MMA.
- **Routed experts, 36.4 ms**, against 19.7 ms of MMA.

**Knock-outs (measured; #839's planned run never ran):**
- **Launch floor.**
  - Dependent empty kernels cost 1.25-1.35 µs a launch without programmatic dependent launch (PDL), and 0.29-0.37
    µs with it, at grids of 1-170 CTAs. At 3,088 CTAs they cost 2.2 µs without and 3.0 µs with.
  - Streaming kernels of 64 KB-1 MB take 1.6-2.4 µs each without PDL and 0.40-0.62 µs with it.
  - From 2 MB a kernel with PDL, the card reaches 94-95% of 1,792 GB/s. One 1.6 GB kernel reaches 94%.
- **A hyper-connections read** on the decode route, µs, mix / mix + inject + combine:

  | rows | 1 | 3 | 5 | 8 |
  |---|--:|--:|--:|--:|
  | fused (served) | 4.58 / 6.05 | 7.42 / 9.62 | 9.95 / 12.33 | 12.91 / 15.22 |
  | unfused | 11.22 / 15.03 | 14.49 / 18.16 | 17.67 / 21.23 | 22.45 / 26.04 |

  A read's 4.2 MB cost 2.34 µs at 1,792 GB/s. 81 reads × 6.05 µs = 0.49 ms, against a served 0.480 ms a plain token.
  81 × 9.62 µs = 0.78 ms, against a served 0.744 ms a MTP round.
- **FP8 GEMV shapes**, µs a forward (reach):

  | matrix | 1 row | 3 rows | 8 rows |
  |---|--:|--:|--:|
  | GDN in-projection | 526.4 (81%) | 553.3 (77%) | 623.9 (68%) |
  | GDN out-projection | 210.6 (67%) | 231.4 (61%) | 304.4 (46%) |
  | QSA q/k/v | 130.8 (81%) | 145.9 (72%) | 173.1 (61%) |
  | QSA o-projection | 70.2 (67%) | 77.4 (60%) | 101.5 (46%) |
  | indexer q/k | 30.4 (24%) | 33.4 (22%) | 45.8 (16%) |
  | shared expert gate/up | 144.1 (33%) | 164.7 (28%) | 224.3 (21%) |
  | shared expert down | 90.6 (26%) | 97.1 (24%) | 122.9 (19%) |
  | head | 303.2 (94%) | 311.1 (91%) | 319.4 (89%) |
  | all | 1,506.9 (72%) | 1,614.7 (67%) | 1,914.2 (56%) |

- **Routed experts' decode**, on the selected route, µs a layer at 1/3/8 tokens: 19.2 / 30.5 / 62.8 from DRAM and
  15.5 / 25.4 / 55.1 with the experts in L2.
- **Layers bench digests**, kept for later bit checks: GDN `e1f44861a7c85ed0`, QSA BF16 `53914d477e65d06a`, QSA
  hq-e8-2b `628601bfa2b5409d`.

## Finding

**Observed:**
- **Writing.** The beta writes within 2% of #839's measurement in every cell. The MTP and DFlash2 stages, and the
  split of a drafted round, agree with #839's to within 0.01 ms a stage. #838's verify rows cost nothing measurable at
  up to 8 rows.
- **The drafted round's extra cost.** MTP adds 1.557 ms a round and DFlash2 2.536 ms. The verify columns are 64% and
  72% of it, led by the routed experts and the hyper-connections. The drafter is 0.506 and 0.630 ms; the commit is
  0.06-0.07 ms.
- **Prompt time per token** is the same at 8,192 and 65,536 tokens within 2%. A chunk costs 152 ms at 2-8K and 167 ms
  at 63.5K, and the indexer's growth (+11.8 ms) is most of that difference.
- **The prompt's GPU time** goes to:
  - dense FP8, routed experts and hyper-connections: 23-24%, 23% and 17%;
  - sparse attention: 9-12%;
  - the card idle between eager launches: 8-12% of a chunk.
- **Hyper-connections' decode route** follows the bench: the bench's time a read times 81 matches the served stage
  within 5%. At 1 row the read costs 2.6 times its bytes, at 3 rows 4.1 times and at 8 rows 6.5 times. The unfused
  route costs 2.5 times the fused one at 1 row.
- **The dense GEMVs.** At 1 row the large matrices reach 81-94% of the bandwidth. The indexer and the shared expert
  reach 24-33%. At 8 rows every shape falls, and the GDN out- and QSA o-projections reach 46%.
- **Launch boundaries.** A dependent kernel boundary costs about 1 µs more without PDL than with it.
- **Routed experts' decode** keeps 81-88% of its time when its bytes come from L2.

**Inferred:**
- **#879's stage is the hyper-connections' prompt route.** With the routed experts set aside, it is the 65K prompt's
  largest loss.
  - It takes 0.86 s of the 65K prompt (17%), and its GEMMs reach about 45% of the MMA peak. `mix_down`, the larger
    GEMM, runs on 128 CTAs, under the 170 SMs. Each read takes 5 launches.
  - Attention over a long context is not worth #879's work at 65K. The sparse attend is at its L2 rate, and the
    indexer is 4.7% (but it grows linearly a chunk).
  - The dense FP8 matrices come second, at 75% of the BF16 MMA peak, and #880's FP8 route targets them.
- **#878 can recover at most the idle between a chunk's kernels.** That is 8-12% of a chunk; #878's probe measured 8%.
- **For hyper-connections at 1-8 rows (#873)**, what remains is per-row work inside under-filled kernels, not bytes.
  A 4 MB read can run at 2.5 µs (skel's PDL stream), against today's 6.05 µs at 1 row and 15.22 µs at 8.

## Implications

The expected gain of #873-#881 on this build, from the stage Lost above and the knock-outs. These are estimates, not
measurements:
- **#880, FP8 activations for the dense prompt matrices** (moves bits, off by default). The dense prompt stage takes
  146 ms at 8K and 1.17 s at 65K. On FP8 MMA (2x the peak) at today's reach, the first token comes 11-12% sooner,
  close to the ticket's estimate of 84 ms and 670 ms.
- **#878, a chunk as one graph.** The first token comes 8-12% sooner at most (about 50-70 ms at 8K, 0.4-0.5 s at 65K).
  Writing does not change.
- **#873, one hyper-connections kernel a read.**
  - At one request, about 0.13-0.19 ms a token less: 4-6% with no drafting, 6-9% with either drafter.
  - At four at once, 0.07-0.10 ms, or 6-9%.
  - This is the largest same-bits gain for writing.
- **#881, 6-bit dense decode** (moves bits, off by default). About 5-8% of a plain token, because 40% of it is dense
  FP8 and the large matrices are byte-bound. Under drafting it is 3-5%, and less at 8 rows.
- **#879, the hyper-connections' prompt route.** About 5-6% of the first token, if a chunk's 27 ms comes down by a
  third.
- **#874, small dense GEMVs.** 2-4% of a written token. The stage's Lost bounds it: 0.21 ms plain, 0.18 under MTP,
  0.09-0.10 at four. Its small matrices lose 0.28-0.53 ms a forward in kernel sums, but the shared expert overlaps the
  routed experts.
- **#875, attention's small launches.** 1.5-3% at one request and 3-4% at four. Attention is latency, about 100
  launches a round at no bytes, and each boundary costs about 1 µs.
- **#877, DFlash2's launches.** 1-3% of DFlash2's token. Its drafting graph is 141 nodes, busy 692 of its 739 µs.
- **#876, the MTP head's dense matrices.** 0.5-2% of MTP's token. The drafter loses 0.119 ms a token, and its own
  layer's FP8 GEMVs are 88 of the drafter's 506 µs a round.

For #882, a third MTP draft on code adds about 0.42 tokens a round for about 0.75 ms: a verify column is about 0.5 ms
and a drafter step about 0.25. That nets about +0.7% on code and a loss on the agent requests, where a second draft is
taken 0.55 of the time. At today's costs the window stays at 2. Each hyper-connections µs a row that #873 removes cuts
a column by about 0.1 ms.

The residency's lookahead (#839's largest Lost at one request, 0.386 ms) is outside #873-#881.

## Limits and unknowns

- The prompt trace is one request each at 8,192 and 65,536 tokens, under MTP. Its shares rest on one trace, scaled to
  the served clock of nine starts.
- No drafting's shares are #839's trace. The four-request cells are one full 8-row pass, not the served phase with its
  partial passes.
- The ceilings of the indexer and the GDN prompt kernels are not computed. The hyper-connections' prompt floor
  depends on whether the activations' bytes are counted.
- The knock-outs time kernels alone. In the served graph, kernels overlap (the shared expert and the routed experts),
  so a kernel's sum overstates what its stage can give back.
- The expected gains above are arithmetic on these measurements. Each ticket's own run of #811's command is the
  measure.

## Follow-ups

- #873-#882 (sub-issues of #866), ranked above.
- #811's command splitting a drafted round's extra cost, and checking served tokens for identity: #867's report to
  #866's coordinator.
