# Qwen4-35B-A3B's routed experts start under the router on the RTX 5090: the mix, the router's logits and the NVFP4 experts as programmatic dependents take 4 to 11% off the MoE sublayer at one to eight rows, with the same bits

- Kind: experiment
- Status: current
- Observed: 2026-12-16
- Last verified: 2026-12-16
- Scope: kernel / the decode route's MoE sublayer: the mix's up launch (`kernel/src/flash_next/hc.cu`), the router
  (`kernel/src/moe_router.cu`) and the NVFP4 experts (`kernel/src/moe_nvfp4_decode.cu`)
- Topic: flash-next
- Related: https://github.com/gpillon/ignis/issues/981, https://github.com/gpillon/ignis/issues/975,
  [the experts' kernel made faster](2026-12-16-qwen4-35b-a3bs-nvfp4-file-drafting-with-dflash2-the-prompt-as-graphs-a-solo-chunk-of-8-192-and-faster-experts.md),
  [the GEMVs as programmatic dependents](2026-12-07-qwen4-35b-a3bs-dense-fp8-gemvs-as-programmatic-dependents.md)
- Superseded by: none
- Summary: RTX 5090, layer 20's records, cold: the mix, router and NVFP4 experts starting early as programmatic dependents take the MoE sublayer 5.5% down at one row, 11% at 2-3 and 4-8% at 4-8, same bits; not measured served

## Question

In a written round the NVFP4 experts take longer than their kernel does alone on the bench. What does the span from the
router's start to the combine's end lose, and can the experts' launch start, and its loads be asked for, earlier?

## Evidence

RTX 5090, sm_120a, under the GPU lock, other agents compiling on the host.

**The round as served, before the change**, from an Nsight Systems trace of an MTP load of the NVFP4 file, 7,365 MoE
sublayers, medians: the router's logits start 4.4 us after the mix ends, since the shared expert's GEMVs take the SMs
first; the experts start 7.0 us after the logits; they run 44.7 us (36 to 52 at the 10th and 90th percentile); the mix's
end to the combine's end is 60.1 us. The shared expert's GEMVs overlap the experts for 0.0 us.

**The bench**: `ignis_kernel_moe_nvfp4_decode_bench --nvfp4 <pool> --traces <dir> --mix --kind consecutive --tokens
1,2,3,4,5,6,7,8`. Layer 20's real records and 96 calls a width of real routing, in one CUDA graph, each call after a read
that evicts the L2: the real mix, the shared expert on its side branch, the router, the experts, and the next sublayer's
mix with this one's combine and inject pending. The mixes' and the shared expert's weights are synthetic. Microseconds a
call: the least of 7 chains less the least of the eviction alone. Two passes a build, alternated, their mean; they agree
within 0.3 us. Digests of the next mix's x are equal in every cell.

| rows | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| before | 31.8 | 43.1 | 50.0 | 53.2 | 59.6 | 63.8 | 68.0 | 71.4 |
| after | 30.1 | 38.5 | 44.6 | 49.6 | 55.0 | 60.8 | 65.0 | 68.8 |
| | -5.6% | -10.7% | -10.8% | -6.9% | -7.7% | -4.8% | -4.3% | -3.8% |
| no shared expert, before | 29.9 | 39.3 | 45.3 | 50.6 | 55.8 | 59.7 | 63.1 | 66.6 |
| after | 28.8 | 37.7 | 43.4 | 48.8 | 53.7 | 57.8 | 61.2 | 64.9 |

With `--kind spread` (each row another text, so more distinct experts), one pass: 2 rows 47.8 to 41.8, 4 rows 66.0 to
63.0, 8 rows 103.6 to 101.6.

**The experts' kernel alone**, cold, median of 96 calls between two events, consecutive rows, before / after: 1 row 16.3 /
16.3 to 18.2, 2 rows 20.4 / 20.4, 3 rows 24.2 / 24.3, 4 rows 25.2 to 26.2 / 25.7 to 26.4, 8 rows 32.6 / 32.6. The kernel
itself is no faster. One binary gave 18.2, 18.0 and 16.3 at one row in three passes (means 17.5, 17.4, 16.3), so this
measure does not settle whether a lone one-row call lost up to 1.9 us. `--bits`: the accumulators' digests at 1 to 8 rows,
both kinds, are the same before and after.

**Step by step**, an earlier form of the bench that ends at the combine, so its figures are lower:

| rows | before | the experts a dependent | and the logits | and the mix releases |
|--:|--:|--:|--:|--:|
| 1 | 28.5 | 28.3 | 27.3 | 27.1 |
| 2 | 37.0 | 35.8 | 33.0 | 32.1 |
| 3 | 42.8 | 40.9 | 39.2 | 36.3 |
| 4 | 44.4 | 42.2 | 42.5 | 40.6 |
| 8 | 59.5 | 57.8 | 58.9 | 56.4 |

**The shared expert's place**, the same bench and passes as the first table, after the change:

| rows | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| as served: launched before the router | 30.1 | 38.5 | 44.6 | 49.6 | 55.0 | 60.8 | 65.0 | 68.8 |
| launched after the router, forked before it | 30.0 | 38.4 | 44.5 | 49.7 | 55.0 | 60.8 | 65.0 | 68.7 |
| joined before the experts | 31.2 | 40.3 | 47.2 | 52.3 | 57.7 | 61.4 | 66.8 | 69.8 |
| forked after the router | 29.4 | 39.0 | 45.4 | 50.6 | 56.5 | 61.3 | 67.0 | 70.7 |

**The next mix's down launch as a dependent too** (its weights asked for before its wait, the inject and the
combine-and-inject launches releasing at their start), an earlier run of the same bench:

| rows | 1 | 2 | 3 | 4 | 8 |
|---|--:|--:|--:|--:|--:|
| before | 32.0 | 42.6 | 49.8 | 53.4 | 71.3 |
| what is kept | 30.1 | 38.1 | 44.0 | 49.5 | 68.2 |
| and the next mix's down | 30.7 | 39.0 | 44.9 | 49.7 | 71.6 |

**The list before x is staged**, after the wait, where the kept kernel stages x before it: 1 to 4 rows within 0.1 us, 8
rows 68.8 against 68.4. Dropped.

**The mix's release elsewhere**: `ignis_kernel_flash_next_hc_bench --gemv 1` and its Qwen4 build, the chain from the
attention's o_proj to the mix before the experts, two passes, before / after:

| rows | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Qwen4-35B-A3B | 11.7 / 11.0 | 13.2 / 11.8 | 15.5 / 12.8 | 17.0 / 15.6 | 18.8 / 17.0 | 19.9 / 18.4 | 21.4 / 19.9 | 22.5 / 21.3 |
| Flash-Next | 19.2 / 19.2 | 20.3 / 20.2 | 23.7 / 24.2 | 26.9 / 27.2 | 28.6 / 29.0 | 30.6 / 30.8 | 31.9 / 32.4 | 35.1 / 35.4 |

So the mix releases at Qwen4-35B-A3B's geometry alone; built that way, Flash-Next's chain is within 0.2% of before at
every row. Flash-Next's decode router, whose logits are now a dependent too (`ignis_kernel_moe_bench`, calls back to back,
two passes): 3.4 to 3.2 us at 1 row, 4.1 to 3.9 and 4.1 at 3.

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

## Finding

Observed:

- The experts' launch does its set-up before its wait: it asks for x, stages it, clears its list and takes its first
  ticket. The ids, the weights and the slot table are read after. With the logits' weights and the next launches' weights
  asked for while the launch ahead drains, the sublayer is faster at every width from 1 to 8.
- The logits as a dependent lost at 4 and 8 rows until the mix's up launch let its dependents start.
- Queueing the shared expert after the router changes nothing; joining it before the experts loses at every width; forking
  it after the router wins 0.7 us at one row and loses 0.5 to 2 at the others. The served order stays.
- Flash-Next's mix does not gain from the same release: it loses 1 to 2% at three to eight rows.
- At 8 rows the shared expert still costs the sublayer about 4 us, at one row 1.2.

Inferred:

- The order of the releases is what makes the early read of x safe: the logits release only after their own wait, so x is
  complete before the selection can start, and the experts are the selection's dependents. With the logits releasing before
  their wait the new test fails.
- A lone cold call is about 7 us plus its bytes at 1.6 TB/s: the line through the spread calls of 4 and 8 rows (51.8 MB in
  39.1 us, 94.1 MB in 65.2 us, means). One row's 14.2 MB then take 8.8 of its 16.3 us, the fixed part the rest.
- The trace's 44.7 us against the bench's lower figures is not the shared expert, which never runs beside the experts
  there. Other layers' distinct experts and the trace's own cost are candidates; neither was measured.

## Implications

A launch that reads x before its wait needs x complete before the launch ahead of it starts; `ignis_moe.h` states this for
`ignis_moe_nvfp4_experts_decode_mma`. A launch added between the mix and the experts keeps it by releasing after its wait.

A mutant of the experts without their wait can hang the card: its CTAs read different selections, and a down unit spins on
an h that nobody makes. Run one at few rows and under a timeout.

## Limits and unknowns

- Served, it was measured only together with #978.
- One layer's records and routing, and synthetic dense weights, on one card.
- At eight rows of eight different texts the gain is 1.9%, one pass.
- The lone one-row call above.
- Flash-Next was timed in parts, its layer not as a whole.

## Follow-ups

- Asked in #981 and not tried: gate/up and down as two launches, and a shorter start for a one-row call.
